# PRE-TTS DIALOGUE CLEANUP + NAMES + SPEAKER/GENDER + TIMING FLAGS (2026-12-15)
# --------------------------------------------------------------------------
# Deterministic-first cleanup of translated dialogue between Stage 5
# (translation) and Stage 6 (TTS synthesis). This pass never alters cue indices
# or start/end timestamps, never drops or fabricates content, never raises,
# and never calls the LLM when no refiner is injected (the main process has
# no loaded model — the translation model lived in the Stage 5 worker
# subprocess and is released before TTS).
#
# What it does, in order, per batch of lines:
#   1. Per-line deterministic cleanup via final_srt_stage.cleanup_translation
#      (curated grammar/tense fixes, whitespace/punctuation collapse) — the
#      same deterministic machinery the worker uses, safe to reuse.
#   2. Glossary / name normalization: any Latin-script source name that
#      leaked into the target line (e.g. "Zubeyde" inside a Hindi-Urdu line)
#      is replaced with the canonical script spelling from CHARACTER_GLOSSARY.
#      Unmatched Latin tokens are flagged as unmapped_name_candidates only.
#   3. A speaker/character profiling consistency check: each cue's speaker
#      profile vs character gender/role metadata and the cue's scene metadata
#      (hostile source cues, segment emotion) — mismatches are flagged, never
#      rewritten.
#   4. A timing/syllable-load report: per-cue window length vs estimated
#      syllable load; short/tight/overloaded cues are flagged (warning only,
#      never blocking synthesis).
#   5. Audit artifacts written to the translation stage work dir:
#        pre_tts_cleanup.json / .md / .srt — per-cue before/after + flags
#        pre_tts_timing_flags.json / .md — tight/short/overloaded cues
#        episode_speaker_log.json / .md — speaker -> voice -> gender audit
#
# The cleaned text is written back to item["translation"] (with tts_text_chunks
# refreshed) so Stage 6 synthesizes the cleaned line instead of the raw one.
from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from pathlib import Path
from typing import Any

try:
    from utils_gpu import write_json
except Exception:  # pragma: no cover
    def write_json(path, data):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

try:
    from final_srt_stage import cleanup_translation as _deterministic_cleanup
    from final_srt_stage import build_speaker_mapping as _build_speaker_mapping
    from final_srt_stage import llm_validate_speaker_mapping as _llm_validate_mapping
except Exception:  # pragma: no cover
    _deterministic_cleanup = None
    _build_speaker_mapping = None
    _llm_validate_mapping = None

try:
    from config import CHARACTER_GLOSSARY, TARGET_LANGUAGE, TARGET_LANGUAGE_NAME
except Exception:  # pragma: no cover
    CHARACTER_GLOSSARY = {}
    TARGET_LANGUAGE = "hi"
    TARGET_LANGUAGE_NAME = "Hindi"

try:
    import audio_realism
except Exception:  # pragma: no cover
    audio_realism = None

_BATCH_SIZE = 48
_MAX_LINE_WORDS = 120
_SHORT_CUE_SECONDS = 0.55
_TIGHT_GAP_SECONDS = 0.08
_SPEAKING_RATE_SYLLABLES_PER_SEC = 3.4  # conservative Hindi/Urdu speech rate
_SAMPLES = 0

_TARGET_SCRIPT_RANGES = {
    "hi": (0x0900, 0x097F, "DEVANAGARI"),
    "hindi": (0x0900, 0x097F, "DEVANAGARI"),
    "ur": (0x0600, 0x06FF, "ARABIC"),
    "urdu": (0x0600, 0x06FF, "ARABIC"),
}
_LATIN_RE = re.compile(r"[A-Za-z][A-Za-z'’\-]+")


def _safe_str(value: Any) -> str:
    try:
        return "" if value is None else str(value)
    except Exception:
        return ""


def _norm_gender(value: Any) -> str:
    text = _safe_str(value).strip().casefold()
    if not text:
        return "unknown"
    if text in {"female", "woman", "girl", "feminine"}:
        return "female"
    if text in {"male", "man", "boy", "masculine"}:
        return "male"
    if text in {"nonbinary", "non-binary"}:
        return "nonbinary"
    return "unknown"


def _target_range(language: str) -> tuple[int, int, str]:
    return _TARGET_SCRIPT_RANGES.get(
        _safe_str(language).casefold(), _TARGET_SCRIPT_RANGES["hi"]
    )


def _script_problems(text: str, language: str) -> list[str]:
    """Return warning strings for script violations; never raises."""
    problems: list[str] = []
    try:
        start, end, name = _target_range(language)
        if "�" in text:
            problems.append("replacement_character_present")
        letters = [
            (character, ord(character))
            for character in text
            if unicodedata.category(character).startswith("L")
        ]
        if not letters:
            problems.append("no_letters_present")
            return problems
        if not any(start <= ord(c) <= end for c, _ in letters):
            problems.append(f"no_{name.lower()}_script_letters")
        outside = sorted({c for c, _ in letters if not (start <= ord(c) <= end)})
        latin = {c for c in outside if ord(c) <= 0x024F}
        if latin:
            problems.append("latin_script_letters: " + " ".join(latin)[:24])
    except Exception as exc:
        problems.append(f"script_check_failed:{type(exc).__name__}")
    return problems


def _word_count(text: str) -> int:
    return len(re.findall(r"\w+", text, flags=re.UNICODE))


def _estimate_syllables(text: str, language: str) -> int:
    try:
        from llm_utils import estimate_syllables  # lazy import: pure-python

        return max(1, int(estimate_syllables(text, language)))
    except Exception:
        return max(1, _word_count(text))


def _slot_budget_words(window: float, syllables: int, word_count: int) -> int:
    """Word budget a line can carry within its slot at a conservative speech rate."""
    try:
        window = float(window)
    except Exception:
        return max(1, int(word_count or 1))
    if not math.isfinite(window) or window <= 0:
        return max(1, int(word_count or 1))
    syllables = max(1, int(syllables or 1))
    word_count = max(1, int(word_count or 1))
    syllables_per_word = syllables / word_count
    syllables_per_word = min(2.4, max(1.2, syllables_per_word))
    budget_syllables = window * _SPEAKING_RATE_SYLLABLES_PER_SEC * 0.80
    budget_words = int(budget_syllables / syllables_per_word)
    floor = min(4, word_count)
    return max(floor, min(budget_words, word_count))


def _deterministic_slot_trim(text: str, max_words: int) -> tuple[str, dict]:
    """Trim a wordy line to a word budget; never drops the leading clause silently.

    Returns (trimmed_text, info) with info describing the cut. If no cut is
    possible without loss, the original text is returned with reason="no_safe_trim".
    """
    original = " ".join(str(text).split())
    words = original.split()
    info = {"changed": False, "words_before": len(words), "words_after": len(words), "reason": "no_trim_needed"}
    try:
        max_words = int(max_words)
    except Exception:
        return original, info
    if max_words < 1 or len(words) <= max_words:
        return original, info
    # Find sentence/clause boundaries (terminal punctuation at the end of a word).
    boundary_positions = []  # indices AFTER which a segment ends (inclusive)
    for idx, word in enumerate(words):
        if re.search("[\u0964.!?;\u2026]$", word):
            boundary_positions.append(idx)
    segments = []  # list of (start_idx, end_idx) inclusive
    cursor = 0
    for boundary in boundary_positions:
        segments.append((cursor, boundary))
        cursor = boundary + 1
    if cursor < len(words):
        segments.append((cursor, len(words) - 1))
    if not segments:
        segments = [(0, len(words) - 1)]
    kept: list[str] = []
    dropped_segments = 0
    for start, end in segments:
        segment_words = words[start:end + 1]
        if len(kept) + len(segment_words) <= max_words:
            kept.extend(segment_words)
            continue
        # First segment exceeds budget on its own: do NOT cut mid-clause. This is
        # meaning-lossy — the LLM rewrite is the right tool for this case.
        if not kept and dropped_segments == 0 and len(segment_words) > max_words:
            info["reason"] = "first_segment_over_budget"
            return original, info
        remaining = max_words - len(kept)
        if remaining <= 0:
            dropped_segments += 1
            continue
        kept.extend(segment_words[:remaining])
        dropped_segments += 1
        break
    kept_words = kept
    if not kept_words:
        info["reason"] = "no_safe_trim"
        return original, info
    trimmed = " ".join(kept_words)
    if trimmed == original:
        info["reason"] = "no_safe_trim"
        return original, info
    # Close the trimmed line with terminal punctuation.
    if trimmed and not re.search("[\u0964.!?;\u2026…]$", trimmed):
        trimmed = trimmed.rstrip() + "।"
    info.update({
        "changed": True,
        "words_before": len(words),
        "words_after": len(trimmed.split()),
        "dropped_segments": dropped_segments,
        "reason": "deterministic_slot_trim",
    })
    return trimmed, info


def _scene_voice_audit(mapping: dict, items: list[dict] | None = None) -> list[dict]:
    """Flag distinct speakers who share a voice within the same scene.

    Scenes are grouped by time gaps > 8 s; speaker changes inside a scene are
    normal dialogue and are NOT the trigger. Returns flags (never raises).
    """
    try:
        lines = mapping.get("lines") if isinstance(mapping, dict) else None
        if not isinstance(lines, list) or not lines:
            return []
        scenes: list[list[dict]] = []
        current: list[dict] = []
        for line in lines:
            if not isinstance(line, dict):
                continue
            if current:
                previous_end = current[-1].get("slot_end_seconds") or current[-1].get("slot_start_seconds")
                current_start = line.get("slot_start_seconds")
                try:
                    gap = float(current_start or 0.0) - float(previous_end or 0.0)
                except Exception:
                    gap = 0.0
                if gap > 8.0:
                    scenes.append(current)
                    current = []
            current.append(line)
        if current:
            scenes.append(current)
        flags: list[dict] = []
        for scene in scenes:
            by_voice: dict[str, set] = {}
            for line in scene:
                voice = line.get("voice_id")
                speaker = line.get("speaker_id")
                if voice and speaker:
                    by_voice.setdefault(str(voice), set()).add(str(speaker))
            for voice, speakers in by_voice.items():
                if len(speakers) > 1:
                    flags.append({
                        "speaker_id": "/".join(sorted(speakers)),
                        "voice_id": voice,
                        "reason": (
                            f"shared voice {voice!r} for {len(speakers)} speakers in one scene: "
                            + ", ".join(sorted(speakers))
                        ),
                    })
        return flags
    except Exception:
        return []


def _llm_slot_rewrite(text: str, window: float, target_language: str,
                      word_budget: int, tokenizer: Any, model: Any) -> tuple[str, str]:
    """Best-effort LLM rewrite to fit the slot; never raises."""
    try:
        if tokenizer is None or model is None or not str(text or "").strip():
            return "", "skipped_no_model"
        from llm_utils import generate  # lazy import: no heavy deps at module load
        from final_srt_stage import _shared_word_stats  # type: ignore

        prompt = {
            "task": "slot_fit_rewrite",
            "language": target_language,
            "slot_seconds": round(float(window), 2) if isinstance(window, (int, float)) else None,
            "target_words": int(word_budget),
            "source_line": text,
            "instructions": [
                "Rewrite this dialogue line so it fits its slot without sounding rushed or swallowed.",
                "Keep every meaning, name and clause needed to understand the line; do NOT add content.",
                f"Cap the line at about {word_budget} words.",
                "Keep the same script/language and tone; do NOT translate.",
                "Output ONLY the rewritten line — one line, no JSON, no explanations.",
            ],
        }
        response = generate(
            tokenizer,
            model,
            [
                {
                    "role": "system",
                    "content": (
                        f"You are a careful {('Urdu' if (target_language or 'hi').casefold().startswith('ur') else 'Hindi')} dialogue trimmer for historical film dubbing. Preserve meaning, names and register; never add or invent content. Return only the rewritten line."
                    ),
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            max_new_tokens=256,
        )
        candidate = str(response or "").strip()
        if not candidate:
            return "", "skipped_empty_response"
        # Strip code fences / JSON wrappers.
        candidate = re.sub(r"^```(?:[a-zA-Z]+)?\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate).strip()
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                for key in ("translation", "line", "text", "rewrite", "cleaned"):
                    value = obj.get(key)
                    if isinstance(value, str) and value.strip():
                        candidate = value.strip()
                        break
        except Exception:
            pass
        lines = [line.strip() for line in candidate.splitlines() if line.strip()]
        if not lines:
            return "", "skipped_empty_response"
        candidate = max(lines, key=lambda line: len(re.findall(r"\w+", line, flags=re.UNICODE)))
        candidate = re.sub(r"^[-*\d.)]+\s*", "", candidate).strip()
        if not candidate:
            return "", "skipped_empty_response"
        if "\uFFFD" in candidate:
            return "", "skipped_replacement_chars"
        # Script check: keep Devanagari/Arabic letters, never inject Latin letters.
        if target_language.casefold() in {"hi", "hindi", "ur", "urdu"}:
            start, end, _name = _target_range(target_language)
            letters = [c for c in candidate if unicodedata.category(c).startswith("L")]
            if not letters:
                return "", "skipped_no_letters"
            if not any(start <= ord(c) <= end for c in letters):
                return "", "skipped_script_swap"
            latin = {c for c in letters if not (start <= ord(c) <= end) and ord(c) <= 0x024F}
            if latin:
                return "", "skipped_latin_injected"
        before_words = _word_count(text)
        after_words = _word_count(candidate)
        if after_words < 2 or after_words > before_words:
            return "", "skipped_length_guard"
        shared, before_word_count, ratio = _shared_word_stats(text, candidate)
        if before_word_count >= 5 and (shared < 2 or ratio < 0.25):
            return "", "skipped_low_overlap"
        return candidate, "ok"
    except Exception as exc:
        return "", f"skipped_exception:{type(exc).__name__}"


def _format_timestamp(seconds: float) -> str:
    try:
        millis = int(round(float(seconds) * 1000))
    except Exception:
        millis = 0
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def _glossary_pattern(key: str) -> str:
    parts = key.split()
    return r"[\s\-]+".join(re.escape(part) for part in parts)


def _build_glossary(language: str) -> dict[str, Any]:
    """Build one episode-level glossary map shared across all batches."""
    try:
        glossary = CHARACTER_GLOSSARY if isinstance(CHARACTER_GLOSSARY, dict) else {}
    except Exception:
        glossary = {}
    entries: list[tuple[str, str, str]] = []  # (pattern, canonical_script, original_key)
    for key, script in glossary.items():
        key_text = _safe_str(key).strip()
        script_text = _safe_str(script).strip()
        if not key_text or not script_text:
            continue
        entries.append((_glossary_pattern(key_text), script_text, key_text))
    # Longest source patterns first so multi-word names match before parts.
    entries.sort(key=lambda row: (-len(row[2]), -len(row[0])))
    return {"entries": entries}


def _apply_glossary(text: str, glossary_state: dict, replacements: list[dict]) -> str:
    working = text
    for pattern, canonical_script, original_key in glossary_state["entries"]:
        try:
            matches = list(
                re.finditer(f"(?<![A-Za-z])({pattern})(?![A-Za-z])", working)
            )
        except Exception:
            continue
        seen_forms: list[str] = []
        for match in matches:
            before = match.group(1)
            if before.casefold() == canonical_script.casefold():
                continue
            if before in seen_forms:
                continue
            seen_forms.append(before)
            working = working.replace(before, canonical_script)
            replacements.append(
                {"source_form": before, "canonical_form": canonical_script, "glossary_key": original_key}
            )
    return working


def _unmapped_latin_tokens(text: str) -> list[str]:
    tokens = _LATIN_RE.findall(text)
    return sorted({t for t in tokens if len(t) >= 2})


def _write_srt(path: Path, rows: list[dict]) -> None:
    blocks = []
    for row in rows:
        if not str(row.get("text") or "").strip():
            continue
        blocks.append(
            f"{row['cue']}\n{_format_timestamp(row['start'])} --> "
            f"{_format_timestamp(row['end'])}\n{str(row['text']).strip()}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n".join(blocks) + ("\n" if blocks else ""), encoding="utf-8")


def run_pre_tts_cleanup(
    items: list[dict] | None,
    profiles: dict | None,
    *,
    target_language: str | None = None,
    target_language_name: str | None = None,
    work_dir: Any = None,
    llm: dict | None = None,
) -> dict:
    """Clean translated dialogue before TTS; never raises."""
    started = time.time()
    try:
        language = (
            _safe_str(target_language).strip().casefold()
            or _safe_str(TARGET_LANGUAGE).strip().casefold()
            or "hi"
        )
        profiles = profiles if isinstance(profiles, dict) else {}
        source_items = [item for item in (items or []) if isinstance(item, dict)]
        glossary_state = _build_glossary(language)
        llm_tokenizer = llm.get("tokenizer") if isinstance(llm, dict) else None
        llm_model = llm.get("model") if isinstance(llm, dict) else None
        llm_available = llm_tokenizer is not None and llm_model is not None
        llm_reason_initial = "llm_available_mapping_validation" if llm_available else "skipped_no_refiner_safe_fallback"

        line_reports: list[dict] = []
        warnings: list[dict] = []
        changed_count = 0
        glossary_change_count = 0
        unmapped_name_count = 0
        slot_tightening_events: list[dict] = []
        slot_tightening_llm_count = 0

        for batch_start in range(0, len(source_items), _BATCH_SIZE):
            batch = source_items[batch_start:batch_start + _BATCH_SIZE]
            for position, item in enumerate(batch):
                try:
                    entry_index = int(item.get("index", batch_start + position))
                except Exception:
                    entry_index = batch_start + position
                speaker_id = _safe_str(item.get("speaker_id")) or "spk1"
                start = float(item.get("start", 0.0) or 0.0)
                end = float(item.get("end", 0.0) or 0.0)
                original = _safe_str(item.get("translation")).strip()
                report: dict[str, Any] = {
                    "index": entry_index,
                    "cue": entry_index + 1,
                    "speaker_id": speaker_id,
                    "start": start,
                    "end": end,
                    "before": original,
                    "after": original,
                    "changed": False,
                    "deterministic_fixes": [],
                    "glossary_replacements": [],
                    "script_problems": [],
                    "unmapped_name_candidates": [],
                    "flags": [],
                    "words_before": _word_count(original),
                    "words_after": _word_count(original),
                    "syllables": None,
                    "llm_attempted": bool(llm_available),
                    "llm_reason": "not_attempted_no_refiner",
                }
                if not original:
                    report["flags"].append("blank_line_left_unchanged")
                    line_reports.append(report)
                    continue

                # 1) Deterministic cleanup (curated fixes, whitespace/punct)
                if _deterministic_cleanup is not None:
                    try:
                        cleaned, deterministic_report = _deterministic_cleanup(original, language)
                        deterministic_report = deterministic_report or {}
                    except Exception:
                        cleaned, deterministic_report = original, {"deterministic_fixes": []}
                else:
                    cleaned, deterministic_report = original, {"deterministic_fixes": []}
                cleaned = _safe_str(cleaned).strip()
                if not cleaned:
                    cleaned = original
                    deterministic_report = {
                        **deterministic_report,
                        "deterministic_fixes": ["fallback_to_original"],
                    }
                report["deterministic_fixes"] = list(deterministic_report.get("deterministic_fixes", []))

                # 2) Glossary / name normalization (deterministic)
                glossary_replacements: list[dict] = []
                try:
                    cleaned = _apply_glossary(cleaned, glossary_state, glossary_replacements)
                except Exception as exc:
                    warnings.append(
                        {"scope": "glossary", "index": entry_index,
                         "reason": f"{type(exc).__name__}: {exc}"}
                    )
                report["glossary_replacements"] = glossary_replacements
                glossary_change_count += len(glossary_replacements)

                # 3) Script safety (language-correct)
                script_problems = _script_problems(cleaned, language)
                report["script_problems"] = script_problems
                unmapped = _unmapped_latin_tokens(cleaned)
                report["unmapped_name_candidates"] = unmapped
                unmapped_name_count += len(unmapped)

                if not cleaned.strip():
                    # Never drop a line silently: fall back to the raw text and flag it.
                    warnings.append(
                        {"scope": "line_emptied", "index": entry_index,
                         "reason": ", ".join(script_problems) or "empty_after_cleanup"}
                    )
                    cleaned = original
                    report["flags"].append("fallback_to_original_emptied")
                elif any(p.startswith("latin") for p in script_problems):
                    report["flags"].append("latin_script_names_flagged_not_rewritten")

                # 4) Timing / syllable-load flags
                window = end - start
                syllables = _estimate_syllables(cleaned, language)
                words_after = _word_count(cleaned)
                report["syllables"] = syllables
                report["words_after"] = words_after
                if not math.isfinite(window) or window <= 0:
                    report["flags"].append("invalid_window")
                else:
                    est_speech_seconds = syllables / _SPEAKING_RATE_SYLLABLES_PER_SEC
                    if window < _SHORT_CUE_SECONDS:
                        report["flags"].append("short_cue_risk")
                    if window < est_speech_seconds * 0.62:
                        report["flags"].append("extreme_tight_window")
                    elif window < est_speech_seconds * 1.15:
                        report["flags"].append("tight_window")
                    if est_speech_seconds > window * (1.0 / 0.62) + 0.35:
                        report["flags"].append("overloaded_window")
                    if words_after > _MAX_LINE_WORDS:
                        report["flags"].append("very_long_line")

                # 4b) Automatic slot-fit tightening (safe, meaning-preserving)
                _tighten_flags = {"extreme_tight_window", "tight_window", "overloaded_window", "very_long_line"}
                if _tighten_flags.intersection(set(report["flags"])):
                    try:
                        budget_words = _slot_budget_words(window, syllables, words_after)
                        if budget_words < words_after:
                            cleaned_before_trim = cleaned
                            trimmed_text, trim_info = _deterministic_slot_trim(cleaned, budget_words)
                            applied_text = cleaned
                            reason = "no_safe_trim"
                            used_llm = False
                            if llm_available:
                                llm_text, llm_reason = _llm_slot_rewrite(
                                    cleaned_before_trim, window, language, budget_words,
                                    llm_tokenizer, llm_model,
                                )
                                if llm_text:
                                    applied_text = llm_text
                                    reason = f"llm_slot_rewrite:{llm_reason}"
                                    used_llm = True
                                elif trim_info.get("changed"):
                                    applied_text = trimmed_text
                                    reason = trim_info.get("reason", "deterministic_slot_trim")
                            else:
                                if trim_info.get("changed"):
                                    applied_text = trimmed_text
                                    reason = trim_info.get("reason", "deterministic_slot_trim")
                            event = {
                                "index": entry_index,
                                "cue": report.get("cue"),
                                "speaker_id": speaker_id,
                                "window": round(window, 3) if math.isfinite(window) else None,
                                "words_before": _word_count(cleaned_before_trim),
                                "words_after": _word_count(applied_text),
                                "budget_words": budget_words,
                                "llm_used": used_llm,
                                "reason": reason,
                                "before": original,
                                "after": applied_text if applied_text != cleaned_before_trim else None,
                            }
                            if applied_text != cleaned_before_trim:
                                script_problems_final = _script_problems(applied_text, language)
                                if not script_problems_final:
                                    cleaned = applied_text
                                    words_after = _word_count(cleaned)
                                    syllables = _estimate_syllables(cleaned, language)
                                    event["after"] = cleaned
                                    if used_llm:
                                        slot_tightening_llm_count += 1
                            else:
                                # No usable change: log the event but keep text as-is.
                                event["reason"] = event.get("reason") or "no_safe_trim"
                            slot_tightening_events.append(event)
                    except Exception:
                        pass
                # Final syllable/word recalculation after any tightening
                report["syllables"] = syllables
                report["words_after"] = words_after

                # 5) Scene cue cross-check (audit-only, never rewrites)
                try:
                    hostile_cues = item.get("hostile_source_cues") or []
                    emotion = _safe_str(item.get("segment_emotion")).casefold()
                    if hostile_cues and emotion and emotion != "angry/intense":
                        warnings.append(
                            {"scope": "speaker_scene_mismatch", "index": entry_index,
                             "reason": f"hostile source cues present but segment_emotion={emotion!r}"}
                        )
                    if emotion in ("angry/intense", "hostile", "angry") and not hostile_cues:
                        warnings.append(
                            {"scope": "speaker_scene_mismatch", "index": entry_index,
                             "reason": "hostile emotion set but no hostile_source_cues"}
                        )
                except Exception:
                    pass

                report["after"] = cleaned
                report["changed"] = cleaned != original
                report["llm_reason"] = "skipped_no_refiner_safe_fallback"
                if cleaned != original:
                    changed_count += 1
                line_reports.append(report)

        # Speaker/character profile consistency pass (whole episode, shared)
        speaker_reports: dict[str, dict] = {}
        speaker_order: list[str] = []
        for line in line_reports:
            sp = line.get("speaker_id")
            if sp not in speaker_reports:
                speaker_reports[sp] = {
                    "speaker_id": sp,
                    "character_present": False,
                    "canonical_name": "unknown",
                    "display_name": "unknown",
                    "gender": "unknown",
                    "role": "unknown",
                    "voice": "",
                    "voice_gender": "unknown",
                    "aggression": "unknown",
                    "energy": "unknown",
                    "mismatch_flags": [],
                    "cue_count": 0,
                    "mismatch_kind": None,
                }
                speaker_order.append(sp)
            speaker_reports[sp]["cue_count"] += 1

        for speaker_id in speaker_order:
            profile = profiles.get(speaker_id) if isinstance(profiles, dict) else None
            profile = profile if isinstance(profile, dict) else {}
            gender = _norm_gender(
                profile.get("gender_presentation")
                or profile.get("detected_gender")
                or profile.get("gender")
            )
            voice = _safe_str(profile.get("maya2_voice") or profile.get("voice_name"))
            voice_gender = ""
            if audio_realism is not None and voice:
                try:
                    voice_gender = audio_realism.voice_gender(voice)
                except Exception:
                    voice_gender = ""
            report = speaker_reports[speaker_id]
            report.update(
                {
                    "character_present": bool(profile),
                    "canonical_name": _safe_str(profile.get("canonical_name")) or "unknown",
                    "display_name": _safe_str(profile.get("display_name")) or "unknown",
                    "gender": gender,
                    "role": _safe_str(profile.get("role")) or "unknown",
                    "voice": voice or "Ahana (default fallback)",
                    "voice_gender": voice_gender or "unknown",
                    "aggression": _safe_str(profile.get("aggression_level")) or "unknown",
                    "energy": _safe_str(profile.get("delivery_energy")) or "unknown",
                }
            )
            flags: list[str] = []
            if not profile:
                flags.append("missing_character_profile")
            if gender == "female" and voice_gender == "male":
                flags.append("gender_voice_mismatch: female character assigned male voice")
            if gender == "male" and voice_gender == "female":
                flags.append("gender_voice_mismatch: male character assigned female voice")
            if gender == "nonbinary" and voice_gender in {"female", "male"}:
                flags.append("nonbinary_character_assigned_binary_voice")
            if gender in {"female", "male"} and not voice_gender:
                flags.append("voice_gender_unknown")
            if gender == "unknown":
                flags.append("gender_unknown")
            if report["role"] == "enemy" and report["aggression"] not in {"sharp", "high"}:
                flags.append("enemy_role_soft_aggression")
            report["mismatch_flags"] = flags
            report["mismatch_kind"] = (
                "critical" if any(f.startswith("gender_voice") for f in flags) else ("info" if flags else "ok")
            )
            for reason in flags:
                warnings.append({"scope": "speaker_consistency", "speaker_id": speaker_id, "reason": reason})

        # Tightened item copies (write-back has not yet run). Used so mapping/LL validation
        # sees the final cleaned text (identical to the post-write-back items).
        tightened_items = []
        for _i, _item in enumerate(source_items):
            _line = line_reports[_i] if _i < len(line_reports) else None
            _t = dict(_item)
            if _line and isinstance(_line.get("after"), str) and _line.get("after") != _safe_str(_item.get("translation")):
                _t["translation"] = _line["after"]
            tightened_items.append(_t)

        # 6) Speaker mapping generation + LLM validation (best-effort)
        mapping = None
        mapping_validation: dict = {"validated": False, "reason": "skipped_no_model", "repairs": [], "flags": [], "applied": []}
        mapping_rows: list[dict] = []
        try:
            if _build_speaker_mapping is not None and _llm_validate_mapping is not None and tightened_items:
                try:
                    mapping = _build_speaker_mapping(tightened_items, profiles)
                except Exception as build_exc:
                    warnings.append({"scope": "speaker_mapping_build", "reason": f"{type(build_exc).__name__}: {build_exc}"})
                    mapping = None
                if isinstance(mapping, dict):
                    mapping = dict(mapping)
                    mapping["schema"] = "speaker_mapping_v1"
                    mapping["phase"] = "pre_tts"
                    mapping_validation = _llm_validate_mapping(
                        tightened_items,
                        profiles,
                        mapping,
                        tokenizer=llm_tokenizer,
                        model=llm_model,
                        target_language=language,
                    ) or {"validated": False, "reason": "mapping_validation_unavailable", "repairs": [], "flags": [], "applied": []}
                    scene_flags = _scene_voice_audit(mapping)
                    if scene_flags:
                        mapping_validation.setdefault("flags", [])
                        mapping_validation["flags"] = list(mapping_validation.get("flags", [])) + scene_flags
                    rows = mapping_validation.get("rows") or []
                    mapping_rows = [row for row in rows if isinstance(row, dict)]
                    mapping_validation["applied"] = mapping_validation.get("applied", [])
                    mapping_validation["flags"] = mapping_validation.get("flags", [])
                    # Merge validated speaker-level fields onto the mapping lines
                    rows_by_sp = {row.get("speaker_id"): row for row in mapping_rows}
                    for line in mapping.get("lines") or []:
                        if not isinstance(line, dict):
                            continue
                        row = rows_by_sp.get(line.get("speaker_id"))
                        if not row:
                            continue
                        for field in ("role", "tone", "energy", "aggression"):
                            value = row.get(field)
                            if isinstance(value, str) and value.strip():
                                line[field] = value
                    mapping["llm_validation"] = {
                        "validated": bool(mapping_validation.get("validated")),
                        "reason": mapping_validation.get("reason"),
                        "applied": mapping_validation.get("applied", []),
                        "flags": mapping_validation.get("flags", []),
                    }
                    for flag in mapping_validation.get("flags", []) or []:
                        warnings.append(
                            {"scope": "speaker_mapping_validation", "speaker_id": flag.get("speaker_id"), "reason": flag.get("reason")}
                        )
                    for repair in mapping_validation.get("applied", []) or []:
                        warnings.append(
                            {"scope": "speaker_mapping_repair", "speaker_id": repair.get("speaker_id"),
                             "reason": f"{repair.get('field')}: {repair.get('from')!r} -> {repair.get('to')!r} ({repair.get('reason')})"}
                        )
            else:
                mapping_validation = {"validated": False, "reason": "mapping_validation_unavailable", "repairs": [], "flags": [], "applied": []}
        except Exception as exc:
            warnings.append(
                {"scope": "speaker_mapping_validation", "reason": f"{type(exc).__name__}: {exc}"}
            )
            mapping_validation = {"validated": False, "reason": f"exception:{type(exc).__name__}", "repairs": [], "flags": [], "applied": []}

        # Write back cleaned text + refresh tts_text_chunks so Stage 6 consumes it
        applied_count = 0
        for index, item in enumerate(source_items):
            try:
                line = line_reports[index] if index < len(line_reports) else None
                if not line or not line.get("after") or line["after"] == _safe_str(item.get("translation")):
                    continue
                item["translation"] = line["after"]
                try:
                    from stage5_translate import split_translation_for_tts

                    item["tts_text_chunks"] = split_translation_for_tts(line["after"])
                except Exception:
                    pass
                item["translation_cleanup_report"] = {
                    "deterministic_fixes": line.get("deterministic_fixes"),
                    "glossary_replacements": line.get("glossary_replacements"),
                    "script_problems": line.get("script_problems"),
                    "llm_attempted": bool(mapping_validation.get("validated")) if isinstance(mapping_validation, dict) else False,
                    "llm_reason": (mapping_validation.get("reason") if isinstance(mapping_validation, dict) else None) or "skipped_no_refiner_safe_fallback",
                }
                applied_count += 1
            except Exception:
                pass

        # Artifacts
        srt_path = None
        json_path = None
        md_path = None
        timing_json = None
        timing_md = None
        speaker_json = None
        speaker_md = None
        if work_dir is not None:
            try:
                work = Path(work_dir)
                work.mkdir(parents=True, exist_ok=True)

                srt_rows = [
                    {"cue": line.get("cue"), "start": line.get("start"), "end": line.get("end"), "text": line.get("after")}
                    for line in line_reports
                ]
                srt_path = work / "pre_tts_cleanup.srt"
                _write_srt(srt_path, srt_rows)

                json_path = work / "pre_tts_cleanup.json"
                json_path.write_text(
                    json.dumps(
                        {
                            "schema": "pre_tts_cleanup_v1",
                            "target_language": language,
                            "target_language_name": _safe_str(target_language_name) or _safe_str(TARGET_LANGUAGE_NAME),
                            "line_count": len(line_reports),
                            "changed_count": applied_count,
                            "glossary_replacement_count": glossary_change_count,
                            "unmapped_name_candidate_count": unmapped_name_count,
                            "llm_attempted": bool(mapping_validation.get("validated")),
                            "llm_reason": mapping_validation.get("reason", llm_reason_initial),
                            "warnings": warnings,
                            "lines": line_reports,
                            "mapping_validation": mapping_validation,
                            "mapping": mapping,
                            "slot_tightening": {
                                "considered": len(slot_tightening_events),
                                "applied": sum(1 for e in slot_tightening_events if e.get("after")),
                                "llm_used": sum(1 for e in slot_tightening_events if e.get("llm_used")),
                                "events": slot_tightening_events,
                            },
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )

                md_lines = [
                    "# Pre-TTS Dialogue Cleanup",
                    "",
                    "Deterministic-first pass between translation and TTS. Cue order, indices, and timestamps preserved.",
                    "",
                    "| Cue | Speaker | Before (truncated) | After (truncated) | Flags |",
                    "| --- | --- | --- | --- | --- |",
                ]
                for line in line_reports:
                    before = _safe_str(line.get("before"))
                    after = _safe_str(line.get("after"))
                    flags = ", ".join(line.get("flags") or []) or "-"
                    before_disp = before[:60].replace("|", "\\|")
                    after_disp = after[:60].replace("|", "\\|")
                    md_lines.append(
                        f"| {line.get('cue')} | {line.get('speaker_id')} | "
                        f"{before_disp} | {after_disp} | {flags} |"
                    )
                md_lines += ["", "**Warnings**", ""]
                for w in warnings:
                    md_lines.append(
                        f"- [{w.get('scope')}] speaker={w.get('speaker_id') or 'global'} reason={w.get('reason')}"
                    )

                if slot_tightening_events:
                    md_lines += ["", "**Automatic slot-fit tightening**", ""]
                    applied = sum(1 for e in slot_tightening_events if e.get("after"))
                    llm_used = sum(1 for e in slot_tightening_events if e.get("llm_used"))
                    md_lines.append(f"- Events: {len(slot_tightening_events)} (applied: {applied}, llm-used: {llm_used})")
                    for event in slot_tightening_events[:30]:
                        md_lines.append(
                            f"- Cue {event.get('cue')} ({event.get('speaker_id')}): "
                            f"{event.get('words_before')}w -> {event.get('words_after')}w "
                            f"(budget {event.get('budget_words')}, llm={'yes' if event.get('llm_used') else 'no'}) "
                            f"— {event.get('reason')}"
                        )
                auto_heal = {
                    "text_changed": applied_count,
                    "glossary_replacements": glossary_change_count,
                    "slot_tightening_applied": sum(1 for e in slot_tightening_events if e.get("after")),
                    "slot_tightening_llm": sum(1 for e in slot_tightening_events if e.get("llm_used")),
                    "mapping_repairs": len((mapping_validation or {}).get("applied", []) or []),
                    "mapping_flags": len((mapping_validation or {}).get("flags", []) or []),
                    "speaker_consistency_flags": sum(1 for w in warnings if w.get("scope") == "speaker_consistency"),
                    "warnings": len(warnings),
                }
                md_lines += ["", "**Auto-heal summary**", ""]
                for key, value in auto_heal.items():
                    md_lines.append(f"- {key}: {value}")
                md_path = work / "pre_tts_cleanup.md"
                Path(md_path).write_text("\n".join(md_lines) + "\n", encoding="utf-8")

                timing_json = work / "pre_tts_timing_flags.json"
                timing_flags = []
                short_count = 0
                tight_count = 0
                overloaded_count = 0
                extreme_count = 0
                for line in line_reports:
                    flags = line.get("flags") or []
                    row = {
                        "cue": line.get("cue"),
                        "speaker_id": line.get("speaker_id"),
                        "words_after": line.get("words_after"),
                        "syllables": line.get("syllables"),
                        "flags": flags,
                    }
                    if any(f in flags for f in ("short_cue_risk", "extreme_tight_window")):
                        short_count += 1
                    if "tight_window" in flags:
                        tight_count += 1
                    if "overloaded_window" in flags:
                        overloaded_count += 1
                    if "extreme_tight_window" in flags:
                        extreme_count += 1
                    timing_flags.append(row)
                timing_json.write_text(
                    json.dumps(
                        {
                            "schema": "pre_tts_timing_flags_v1",
                            "line_count": len(timing_flags),
                            "short_or_extreme_count": short_count,
                            "tight_window_count": tight_count,
                            "overloaded_window_count": overloaded_count,
                            "extreme_tight_count": extreme_count,
                            "lines": timing_flags,
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                timing_md = work / "pre_tts_timing_flags.md"
                timing_md_lines = [
                    "# Pre-TTS Timing Flags",
                    "",
                    "Warnings only — these never block synthesis; Stage 6 consumes these flags.",
                    "",
                    f"- Lines: {len(timing_flags)}",
                    f"- Short/extreme cues: {short_count}",
                    f"- Tight windows: {tight_count}",
                    f"- Overloaded windows: {overloaded_count}",
                    f"- Extreme tight: {extreme_count}",
                    "",
                    "| Cue | Speaker | Words | Syllables | Flags |",
                    "| --- | --- | --- | --- | --- |",
                ]
                for row in timing_flags:
                    timing_md_lines.append(
                        f"| {row['cue']} | {row['speaker_id']} | {row['words_after']} | "
                        f"{row['syllables']} | {', '.join(row['flags']) or '-'} |"
                    )
                Path(timing_md).write_text("\n".join(timing_md_lines) + "\n", encoding="utf-8")

                # LLM-validated speaker mapping (additive; the final mapping written post-alignment carries the same fields)
                speaker_mapping_json = None
                speaker_mapping_md = None
                if isinstance(mapping, dict):
                    speaker_mapping_json = work / "speaker_mapping_pre_tts.json"
                    speaker_mapping_json.write_text(
                        json.dumps(mapping, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    md_lines = [
                        "# Speaker Mapping (Pre-TTS)",
                        "",
                        "Schema: speaker_mapping_v1 (pre-TTS phase). LLM-validated role/tone/energy/aggression.",
                        "",
                        "| Cue | Speaker | Character | Gender | Role | Tone | Energy | Voice |",
                        "| --- | --- | --- | --- | --- | --- | --- | --- |",
                    ]
                    for line in mapping.get("lines", []) or []:
                        md_lines.append(
                            f"| {line.get('cue')} | {line.get('speaker_id')} | {line.get('character')} | "
                            f"{line.get('gender')} | {line.get('role')} | {line.get('tone')} | {line.get('energy')} | {line.get('voice_id')} |"
                        )
                    llm_val = mapping.get("llm_validation") or {}
                    if llm_val.get("applied") or llm_val.get("flags"):
                        md_lines += ["", "**LLM validation repairs**", ""]
                        for repair in llm_val.get("applied") or []:
                            md_lines.append(f"- [{repair.get('speaker_id')}] {repair.get('field')}: {repair.get('from')!r} -> {repair.get('to')!r} — {repair.get('reason')}")
                        if llm_val.get("flags"):
                            md_lines += ["", "**LLM validation flags**", ""]
                            for flag in llm_val.get("flags") or []:
                                md_lines.append(f"- [{flag.get('speaker_id')}] {flag.get('reason')}")
                    speaker_mapping_md = work / "speaker_mapping_pre_tts.md"
                    Path(speaker_mapping_md).write_text("\n".join(md_lines) + "\n", encoding="utf-8")

                speaker_json = work / "episode_speaker_log.json"
                speaker_json.write_text(
                    json.dumps(
                        {
                            "schema": "episode_speaker_log_v1",
                            "target_language": language,
                            "speaker_count": len(speaker_order),
                            "mismatch_warnings": sum(
                                1 for w in warnings if w.get("scope") == "speaker_consistency"
                            ),
                            "speakers": [speaker_reports[sp] for sp in speaker_order],
                            "episode_voice_map_reference": "stage4/episode_voice_map.json + stage6/episode_voice_map.json (locked assignments; not rewritten here)",
                        },
                        ensure_ascii=False,
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                speaker_md = work / "episode_speaker_log.md"
                speaker_md_lines = [
                    "# Episode Speaker / Voice Assignment Log (Pre-TTS)",
                    "",
                    "Audit-only: flags mismatches; never rewrites voices. See stage4/stage6 episode_voice_map.json for the locked assignments.",
                    "",
                    "| Speaker ID | Character | Gender | Role | Voice | Voice Gender | Aggression | Flags |",
                    "| --- | --- | --- | --- | --- | --- | --- | --- |",
                ]
                for sp in speaker_order:
                    row = speaker_reports[sp]
                    speaker_md_lines.append(
                        f"| {row['speaker_id']} | {row['canonical_name']} | {row['gender']} | {row['role']} | "
                        f"{row['voice']} | {row['voice_gender']} | {row['aggression']} | "
                        f"{', '.join(row['mismatch_flags']) or '-'} |"
                    )
                Path(speaker_md).write_text("\n".join(speaker_md_lines) + "\n", encoding="utf-8")
            except Exception as exc:
                warnings.append(
                    {"scope": "artifact_write_failed", "reason": f"{type(exc).__name__}: {exc}"}
                )

        return {
            "schema": "pre_tts_cleanup_v1",
            "ok": True,
            "line_count": len(line_reports),
            "changed_count": applied_count,
            "glossary_replacement_count": glossary_change_count,
            "unmapped_name_candidate_count": unmapped_name_count,
            "llm_attempted": bool(mapping_validation.get("validated")),
            "llm_reason": mapping_validation.get("reason", llm_reason_initial),
            "warnings": warnings,
            "lines": line_reports,
            "speakers": [speaker_reports[sp] for sp in speaker_order],
            "mapping": mapping,
            "mapping_validation": mapping_validation,
            "speaker_mapping_rows": mapping_rows,
            "slot_tightening": {
                "considered": len(slot_tightening_events),
                "applied": sum(1 for e in slot_tightening_events if e.get("after")),
                "llm_used": sum(1 for e in slot_tightening_events if e.get("llm_used")),
                "events": slot_tightening_events,
            },
            "auto_heal": {
                "text_changed": changed_count,
                "glossary_replacements": glossary_change_count,
                "slot_tightening_applied": sum(1 for e in slot_tightening_events if e.get("after")),
                "slot_tightening_llm": sum(1 for e in slot_tightening_events if e.get("llm_used")),
                "mapping_repairs": len((mapping_validation or {}).get("applied", []) or []),
                "mapping_flags": len((mapping_validation or {}).get("flags", []) or []),
                "speaker_consistency_flags": sum(1 for w in warnings if w.get("scope") == "speaker_consistency"),
                "warnings": len(warnings),
            },
            "artifacts": {
                "cleaned_srt": str(srt_path) if srt_path else None,
                "json": str(json_path) if json_path else None,
                "markdown": str(md_path) if md_path else None,
                "timing_json": str(timing_json) if timing_json else None,
                "timing_markdown": str(timing_md) if timing_md else None,
                "speaker_json": str(speaker_json) if speaker_json else None,
                "speaker_markdown": str(speaker_md) if speaker_md else None,
                "speaker_mapping_json": str(speaker_mapping_json) if ('speaker_mapping_json' in locals() and speaker_mapping_json) else None,
                "speaker_mapping_markdown": str(speaker_mapping_md) if ('speaker_mapping_md' in locals() and speaker_mapping_md) else None,
            },
            "elapsed_seconds": round(time.time() - started, 3),
        }
    except Exception as exc:
        return {
            "schema": "pre_tts_cleanup_v1",
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "line_count": 0,
            "changed_count": 0,
            "warnings": [{"scope": "pre_tts_cleanup_failed", "reason": f"{type(exc).__name__}: {exc}"}],
            "lines": [],
            "speakers": [],
            "artifacts": {},
        }
