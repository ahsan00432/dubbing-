# FOUR-IN-ONE DETERMINISTIC PRE-TTS LOGIC ENGINE (2026-12-15)
# ------------------------------------------------------------
# Consolidates, in one place, the five pre-TTS stages that must run on every
# run with zero manual JSON/SRT editing:
#
#   Stage 1  Context-aware dialogue / grammar / clarity cleanup
#            (previous_context and next_context are READ-ONLY — they are never
#             rewritten, echoed, or emitted back as lines)
#   Stage 2  Automatic character / gender / voice mapping into
#            speaker_mapping_v1 (strictly gender-matched voice pools,
#            gender-voice-grammar consistency, distinct voices per speaker in a
#            scene, scene-appropriate tone / energy / aggression / emotion /
#            hostile)
#   Stage 3  Pacing / stretch / gap optimization (tighten wordy lines that
#            push stretching toward 1.25-1.30x or sit in tight gaps; set
#            tight_window)
#   Stage 4  Continuity & glossary update (valid prior entries are kept, new
#            entries are merged, nothing is silently dropped)
#   Stage 5  Final pre-TTS sanity & self-healing gate (exact cue count and
#            timestamps, non-empty text, valid voice_id matching gender,
#            gender/verb-agreement sanity, no leftover garbled tokens,
#            diagnostics with repairs and warnings)
#
# Output contract: ONLY one valid JSON object (no markdown fences, no prose) —
# schema speaker_mapping_v1, with line_count / unique_voices / unique_characters /
# duplicate_voice_assignments / lines[] / updated_glossary / diagnostics
# {issues_repaired, tight_or_stretched_cues}.
#
# Deterministic-first: the engine never raises, never requires a model, never
# silently rewrites a voice assignment, never invents content, and never
# re-applies a cleanup pass that stage 5 of the main pipeline already applied.
# The optional LLM path (tokenizer/model injected) is best-effort only and is
# never required for correctness.

from __future__ import annotations

import json
import math
import re
import unicodedata
from typing import Any

try:
    from config import TARGET_LANGUAGE  # type: ignore
except Exception:  # pragma: no cover
    TARGET_LANGUAGE = "ur"

_SPEAKING_RATE_SYLLABLES_PER_SEC = 3.4  # conservative Hindi/Urdu speech rate
_TIGHT_WINDOW_RATIO = 0.80              # speech load above this ratio of the window → tight
_HARD_STRETCH_RATE = 1.25               # harsh stretch trigger
_NARROW_GAP_SECONDS = 0.10             # < 0.10 s gap → tight gap
_VALID_ROLES = {"enemy", "ally", "everyday", "unknown"}
_VALID_ENERGIES = {"high", "moderate", "neutral", "low", "elevated"}
_VALID_AGGRESSIONS = {"sharp", "balanced", "high", "low", "moderate"}
_MAX_VALUE_CHARS = 80
_MAX_RECOVERY_LENGTH_RATIO = 2.6
_MAX_LIST_ITEMS = 60

_SCRIPT_RANGES = {
    "hi": (0x0900, 0x097F, "DEVANAGARI"),
    "hindi": (0x0900, 0x097F, "DEVANAGARI"),
    "ur": (0x0600, 0x06FF, "ARABIC"),
    "urdu": (0x0600, 0x06FF, "ARABIC"),
}

_HOSTILE_EMOTIONS = {"angry/intense", "hostile", "angry", "furious", "aggressive"}
_UNKNOWN_NAME_TOKENS = {"", "unknown", "unknown character", "n/a", "na", "none", "speaker"}


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------


def _safe_str(value: Any, default: str = "") -> str:
    try:
        result = default if value is None else str(value)
        return result.strip() if isinstance(result, str) else default
    except Exception:
        return default


def _norm_gender(value: Any) -> str:
    text = _safe_str(value).strip().casefold()
    if text in {"female", "woman", "girl", "feminine", "feminine gender"}:
        return "female"
    if text in {"male", "man", "boy", "masculine", "masculine gender"}:
        return "male"
    return "unknown"


def _script_range(language: str) -> tuple[int, int, str]:
    return _SCRIPT_RANGES.get(_safe_str(language).casefold(), _SCRIPT_RANGES["ur"])


def _script_problems(text: str, language: str) -> list[str]:
    """Return warnings for script violations; never raises."""
    problems: list[str] = []
    try:
        start, end, name = _script_range(language)
        if "�" in text:
            problems.append("replacement_character_present")
        letters = [(c, ord(c)) for c in text if unicodedata.category(c).startswith("L")]
        if not letters:
            problems.append("no_letters_present")
            return problems
        if not any(start <= ord(c) <= end for c, _ in letters):
            problems.append(f"no_{name.lower()}_script_letters")
        outside = sorted({c for c, _ in letters if not (start <= ord(c) <= end)})
        latin = {c for c in outside if ord(c) <= 0x024F}
        if latin:
            problems.append("latin_script_letters: " + " ".join(sorted(latin))[:24])
    except Exception as exc:
        problems.append(f"script_check_failed:{type(exc).__name__}")
    return problems


def _word_count(text: str) -> int:
    return len(re.findall(r"\w+", text, flags=re.UNICODE))


def _estimate_syllables(text: str, language: str) -> int:
    try:
        from llm_utils import estimate_syllables  # lazy, pure-python

        return max(1, int(estimate_syllables(text, language)))
    except Exception:
        return max(1, _word_count(text))


def _estimate_speech_seconds(syllables: int) -> float:
    return max(0.0, float(syllables) / _SPEAKING_RATE_SYLLABLES_PER_SEC)


def _norm_role(value: Any) -> str:
    text = _safe_str(value).casefold()
    if text in _VALID_ROLES:
        return text
    # tolerate synonymous wording, then fall back to everyday (never invent)
    if text in {"enemy-ally", "ally-enemy", "hostile", "foe"}:
        return "enemy"
    if text in {"ally", "friend", "companion"}:
        return "ally"
    return "everyday"


def _norm_energy(value: Any) -> str:
    text = _safe_str(value).casefold()
    if text in _VALID_ENERGIES:
        return text
    return "moderate"


def _norm_aggression(value: Any) -> str:
    text = _safe_str(value).casefold()
    if text in _VALID_AGGRESSIONS:
        return text
    return "balanced"


def _hostile_from_cue(cue: dict) -> bool:
    """Hostile is scene-truth, never an LLM verdict."""
    try:
        hostile_raw = cue.get("hostile")
        if isinstance(hostile_raw, bool):
            return hostile_raw
        if isinstance(hostile_raw, (int, float)):
            return bool(hostile_raw)
        if str(hostile_raw or "").casefold() in {"true", "yes", "1", "hostile"}:
            return True
        source_cues = cue.get("hostile_source_cues")
        if source_cues:
            return True
        emotion = _safe_str(cue.get("emotion")).casefold() or _safe_str(cue.get("segment_emotion")).casefold()
        return emotion in _HOSTILE_EMOTIONS
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Normalization of the public inputs
# ---------------------------------------------------------------------------


def _normalize_voices(available_voices: Any) -> dict[str, list[str]]:
    """Normalize available_voices into {'female': [...], 'male': [...]}."""
    out = {"female": [], "male": []}

    def add(voice: Any, gender: str) -> None:
        name = _safe_str(voice)
        if not name:
            return
        if gender == "female" and name not in out["female"]:
            out["female"].append(name)
        elif gender == "male" and name not in out["male"]:
            out["male"].append(name)

    try:
        if isinstance(available_voices, dict):
            # Most common: {'female': [...], 'male': [...]}
            for gender in ("female", "male"):
                for voice in available_voices.get(gender, []) or []:
                    add(voice, gender)
            if out["female"] or out["male"]:
                return out
            # Fall back to flat name -> gender mapping
            for voice, gender in available_voices.items():
                add(voice, gender if gender in ("female", "male") else "female")
            return out
        if isinstance(available_voices, (list, tuple)):
            for voice in available_voices:
                if isinstance(voice, dict):
                    name = _safe_str(voice.get("name") or voice.get("voice_id") or voice.get("speaker"))
                    gender = _norm_gender(voice.get("gender") or voice.get("voice_gender"))
                    if gender in ("female", "male"):
                        add(name, gender)
                else:
                    add(voice, "female")  # ambiguous: treated as female-safe fallback
            return out
    except Exception:
        pass
    return out


def _default_voices(language: str) -> dict[str, list[str]]:
    """Audio-realism named-voice pool for the target language (best-effort)."""
    out = {"female": [], "male": []}
    try:
        import audio_realism  # type: ignore

        lang = _safe_str(language).strip().casefold() or "ur"
        for name, gender, langs in getattr(audio_realism, "_VOICES", ()):
            if lang not in langs:
                continue
            if gender in out and name not in out[gender]:
                out[gender].append(name)
    except Exception:
        pass
    # Languages with no named pool return empty lists — never Hindi voices.
    return out


def _normalize_cue(cue: Any, fallback_index: int) -> dict | None:
    """Normalize one target cue dict into the engine's internal shape."""
    if not isinstance(cue, dict):
        return None
    try:
        index = int(cue.get("index", cue.get("idx", fallback_index)))
    except Exception:
        index = fallback_index
    try:
        cue_number = int(cue.get("cue", index + 1))
    except Exception:
        cue_number = index + 1
    speaker = _safe_str(cue.get("speaker_id") or cue.get("speaker") or cue.get("spk") or "spk1")
    character = _safe_str(cue.get("character") or cue.get("canonical_name") or cue.get("name"))
    display_name = _safe_str(cue.get("display_name") or cue.get("name") or character)
    profile_gender = _norm_gender(
        cue.get("gender_presentation") or cue.get("detected_gender") or cue.get("gender")
    )
    voice = _safe_str(cue.get("voice_id") or cue.get("voice_name") or cue.get("maya2_voice"))
    start = _safe_number(cue.get("slot_start", cue.get("start", cue.get("slot_start_seconds"))))
    end = _safe_number(cue.get("slot_end", cue.get("end", cue.get("slot_end_seconds"))))
    target_seconds = _safe_number(cue.get("target_seconds", cue.get("window_seconds")))
    if target_seconds is None and start is not None and end is not None:
        target_seconds = max(0.0, end - start)
    if target_seconds is None:
        target_seconds = 0.0
    return {
        "index": index,
        "cue": cue_number,
        "speaker_id": speaker,
        "character": character or "unknown",
        "display_name": display_name or character or "unknown",
        "profile_gender": profile_gender,
        "profile_role": _norm_role(cue.get("role") or cue.get("role_type")),
        "profile_tone": _safe_str(cue.get("tone") or cue.get("delivery_tone")),
        "profile_energy": _norm_energy(cue.get("energy") or cue.get("delivery_energy")),
        "profile_aggression": _norm_aggression(cue.get("aggression") or cue.get("aggression_level")),
        "profile_voice": voice,
        "profile_emotion": _safe_str(cue.get("emotion") or cue.get("segment_emotion") or "neutral") or "neutral",
        "hostile_source_cues": list(cue.get("hostile_source_cues") or []),
        "hostile": _hostile_from_cue(cue),
        "slot_start_seconds": start if start is not None else 0.0,
        "slot_end_seconds": end if end is not None else 0.0,
        "target_seconds": float(target_seconds),
        "stretch_rate": _safe_number(cue.get("stretch_rate", cue.get("stretch"))),
        "preceding_gap_seconds": _safe_number(cue.get("preceding_gap_seconds", cue.get("preceding_gap"))),
        "translation_text": _safe_str(cue.get("translation_text") or cue.get("translation")),
        "character_profile": cue.get("character_profile") if isinstance(cue.get("character_profile"), dict) else {},
        "visual": _normalize_visual(cue.get("visual")),
        "raw_item": cue,
    }


def _normalize_visual(visual: Any) -> dict:
    """Carry visual/face-cluster evidence through the engine (additive, never raises)."""
    try:
        if not isinstance(visual, dict) or not visual:
            return {}
        face_cluster = _safe_str(visual.get("face_cluster") or visual.get("cluster") or "")
        if len(face_cluster) > 40:
            face_cluster = ""
        status = _safe_str(visual.get("status") or "").strip().lower()
        if status not in ("visual+audio", "audio_only", "undetermined", "no_faces", "off_screen"):
            status = ""
        try:
            confidence = float(visual.get("confidence", 0.0) or 0.0)
        except Exception:
            confidence = 0.0
        notes_raw = visual.get("notes")
        notes = [_safe_str(n) for n in (notes_raw if isinstance(notes_raw, list) else []) if _safe_str(n)][:8]
        return {
            "face_cluster": face_cluster or None,
            "face_active": bool(visual.get("face_active", False)),
            "confidence": round(confidence, 3),
            "status": status or ("visual+audio" if face_cluster else "audio_only"),
            "notes": notes,
        }
    except Exception:
        return {}


def _safe_number(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Glossary helpers
# ---------------------------------------------------------------------------


def _glossary_pattern(key: str) -> str:
    return re.escape(key)


def _apply_glossary(text: str, glossary_entries: list[tuple[str, str, str]], replacements: list[dict]) -> str:
    working = text
    for pattern, canonical_script, original_key in glossary_entries:
        try:
            match = re.search(f"(?<![A-Za-z])({pattern})(?![A-Za-z])", working)
        except Exception:
            continue
        if not match:
            continue
        matched = match.group(1)
        if matched.casefold() == canonical_script.casefold():
            continue
        working = working.replace(matched, canonical_script)
        replacements.append({"source_form": matched, "canonical_form": canonical_script, "glossary_key": original_key})
    return working


def _unmapped_latin_tokens(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z'’\-]{2,}", text or "")


def _build_glossary_entries(glossary_state: Any) -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = []
    try:
        if isinstance(glossary_state, dict):
            for key, value in glossary_state.items():
                key_text = _safe_str(key).strip()
                script = value
                if isinstance(value, dict):
                    script = _safe_str(value.get("spelling") or value.get("script") or value.get("display_name"))
                script_text = _safe_str(script).strip()
                if not key_text or not script_text:
                    continue
                entries.append((_glossary_pattern(key_text), script_text, key_text))
        elif isinstance(glossary_state, list):
            for entry in glossary_state:
                if isinstance(entry, dict):
                    key_text = _safe_str(entry.get("key") or entry.get("name"))
                    script_text = _safe_str(entry.get("spelling") or entry.get("script") or entry.get("display_name"))
                else:
                    key_text = _safe_str(entry)
                    script_text = ""
                if not key_text or not script_text:
                    continue
                entries.append((_glossary_pattern(key_text), script_text, key_text))
    except Exception:
        pass
    entries.sort(key=lambda row: -len(row[1]))
    return entries


# ---------------------------------------------------------------------------
# Stage 3 helpers (deterministic slot-fit)
# ---------------------------------------------------------------------------


def _slot_budget_words(window: float, syllables: int, word_count: int) -> int:
    try:
        window = float(window)
    except Exception:
        return max(1, int(word_count or 1))
    if not math.isfinite(window) or window <= 0:
        return max(1, int(word_count or 1))
    syllables = max(1, int(syllables or 1))
    word_count = max(1, int(word_count or 1))
    syllables_per_word = min(2.4, max(1.2, syllables / word_count))
    budget_syllables = window * _SPEAKING_RATE_SYLLABLES_PER_SEC * _TIGHT_WINDOW_RATIO
    budget_words = int(budget_syllables / syllables_per_word)
    return max(min(4, word_count), min(budget_words, word_count))


def _deterministic_slot_trim(text: str, max_words: int) -> tuple[str, dict]:
    original = " ".join(str(text).split())
    words = original.split()
    info = {"changed": False, "words_before": len(words), "words_after": len(words), "reason": "no_trim_needed"}
    try:
        max_words = int(max_words)
    except Exception:
        return original, info
    if max_words < 1 or len(words) <= max_words:
        return original, info
    boundary_positions = []
    for idx, word in enumerate(words):
        if re.search("[\u0964.!?;\u2026]$", word):
            boundary_positions.append(idx)
    segments = []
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
    if not kept:
        info["reason"] = "no_safe_trim"
        return original, info
    trimmed = " ".join(kept)
    if trimmed == original:
        info["reason"] = "no_safe_trim"
        return original, info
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


# ---------------------------------------------------------------------------
# Optional LLM assist (best-effort, never required, never raises)
# ---------------------------------------------------------------------------


def _llm_cleanup_line(text: str, language: str, context: dict, tokenizer: Any, model: Any) -> tuple[str, str]:
    try:
        if tokenizer is None or model is None or not str(text or "").strip():
            return "", "skipped_no_model"
        from llm_utils import generate  # type: ignore
        from final_srt_stage import _shared_word_stats  # type: ignore

        prompt = {
            "task": "context_aware_dialogue_cleanup",
            "language": language,
            "previous_context": context.get("previous_context", []),
            "next_context": context.get("next_context", []),
            "script_style": context.get("script_style", ""),
            "glossary": context.get("glossary", {}),
            "line": text,
            "instructions": [
                "Rewrite the given line into clear, natural spoken dialogue with correct grammar, gender/verb agreement and punctuation.",
                "Read previous_context and next_context ONLY as read-only reference for pronouns, implicit subjects and tense continuity.",
                "Do NOT rewrite, echo or modify any context line — output ONLY the single rewritten line.",
                "Fix stiff/literal/bookish phrasing; keep the target script and register.",
                "Output ONLY the rewritten line — one line, no JSON, no explanations.",
            ],
        }
        response = generate(
            tokenizer,
            model,
            [
                {"role": "system", "content": f"You are a careful {('Urdu' if (language or 'ur').casefold().startswith('ur') else 'Hindi')} dialogue editor for historical film dubbing. Preserve meaning, register and script; never invent content. Return only the rewritten line."},
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            max_new_tokens=256,
        )
        cleaned = _safe_str(response)
        cleaned = re.sub(r"^```(?:[a-zA-Z]+)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
        cleaned = cleaned.splitlines()[0].strip() if cleaned else ""
        if not cleaned:
            return "", "empty_response"
        # reject outputs that leak markdown/JSON or context-like content
        if "{" in cleaned or "}" in cleaned or "<" in cleaned:
            return "", "json_or_markup_leak"
        problems = _script_problems(cleaned, language)
        if problems:
            return "", "script_violation:" + ",".join(problems[:2])
        shared, before_set, ratio = _shared_word_stats(text, cleaned)
        before_words = _word_count(text)
        after_words = _word_count(cleaned)
        if before_set >= 5 and (shared < 2 or ratio < 0.20):
            return "", "low_overlap"
        if after_words > before_words * _MAX_RECOVERY_LENGTH_RATIO:
            return "", "length_outlier"
        if _word_count(cleaned) < 1:
            return "", "empty_after_parse"
        return cleaned, "ok"
    except Exception:
        return "", "exception"


# ---------------------------------------------------------------------------
# Stage 2/5 helpers — voice pool selection
# ---------------------------------------------------------------------------


def _validate_line(
    line: dict,
    cue: dict,
    language: str,
    available_voices: dict[str, list[str]],
    glossary_entries: list[tuple[str, str, str]],
    taken_voice: set[str],
) -> tuple[dict, list[str], list[str]]:
    """Validate + self-heal a single line; never raises."""
    issues: list[str] = []
    flags: list[str] = []
    validated = dict(line)
    original = cue.get("translation_text") or ""

    # --- timestamps & identity (exact, never changed) ---
    validated["index"] = int(cue.get("index", 0))
    validated["cue"] = int(cue.get("cue", validated["index"] + 1))
    validated["speaker_id"] = _safe_str(cue.get("speaker_id")) or "spk1"
    validated["target_seconds"] = float(cue.get("target_seconds", 0.0))
    slot_start = cue.get("slot_start_seconds", 0.0)
    slot_end = cue.get("slot_end_seconds", 0.0)
    validated["slot_start"] = round(float(slot_start), 3)
    validated["slot_end"] = round(float(slot_end), 3)
    for key in ("target_seconds",):
        if validated.get(key) is None:
            validated[key] = round(max(0.0, float(slot_end) - float(slot_start)), 3)

    # --- translation_text ---
    text = _safe_str(validated.get("translation_text"))
    if not text:
        text = original
        if text:
            issues.append("translation_text_restored_from_source")
        else:
            flags.append("translation_text_empty_after_all_stages")
    text = " ".join(text.split())
    problems = _script_problems(text, language)
    if problems and original:
        flags.append("script_issue:" + "|".join(problems[:2]))
        text = original
        issues.append("translation_text_script_swap_rejected")
        text = " ".join(text.split())
    elif problems and not original:
        flags.append("script_issue:" + "|".join(problems[:2]) + "_no_source_to_restore")

    before_words = _word_count(original or text)
    after_words = _word_count(text)
    if before_words >= 5 and after_words > before_words * _MAX_RECOVERY_LENGTH_RATIO:
        text = original
        issues.append("translation_text_length_outlier_rejected")
    elif before_words >= 8 and after_words <= max(1, before_words * 0.22):
        text = original
        issues.append("translation_text_collapse_rejected")
    if _word_count(text) < 1:
        text = original
        issues.append("translation_text_unusable_restored")

    validated["translation_text"] = text

    # --- gender ---
    profile_gender = _norm_gender(cue.get("profile_gender"))
    gender = _norm_gender(validated.get("gender"))
    if gender not in ("male", "female"):
        if profile_gender in ("male", "female"):
            gender = profile_gender
            issues.append("gender_repaired_from_profile")
        else:
            gender = "unknown"
            flags.append("gender_unresolved_no_profile_gender")
    profile_gender = _norm_gender(cue.get("profile_gender"))
    if gender in ("male", "female") and profile_gender in ("male", "female") and gender != profile_gender:
        flags.append("gender_profile_mismatch_flagged")
        gender = profile_gender
        issues.append("gender_kept_profile_over_llm")
    validated["gender"] = gender

    # --- voice_id (strictly gender-matched pool) ---
    pool = available_voices.get(gender, []) if gender in ("male", "female") else []
    voice = _safe_str(validated.get("voice_id"))
    if voice and voice in pool:
        pass  # keep — never silently rewrite a valid voice
    elif voice and voice not in pool:
        issues.append("voice_id_off_pool_repaired")
        voice = ""
    if not voice or voice not in pool:
        candidate = None
        profile_voice = _safe_str(cue.get("profile_voice"))
        if profile_voice and profile_voice in pool:
            candidate = profile_voice
        if not candidate and pool:
            # prefer a voice not yet used in the same scene, then a fresh one
            for v in pool:
                if v not in taken_voice:
                    candidate = v
                    break
            if not candidate:
                candidate = str(pool[0])
        if candidate:
            issues.append("voice_id_repaired_to_gender_pool")
        validated["voice_id"] = candidate or ""
        voice = candidate or ""
        if not voice:
            flags.append("voice_pool_empty_unresolved")
    validated["voice_id"] = voice

    # --- character / display_name / role / tone / energy / aggression / emotion / hostile ---
    validated["character"] = _safe_str(validated.get("character")) or _safe_str(cue.get("character")) or "unknown"
    validated["display_name"] = _safe_str(validated.get("display_name")) or _safe_str(cue.get("display_name")) or validated["character"]
    validated["role"] = _norm_role(validated.get("role")) if _safe_str(validated.get("role")) else _norm_role(cue.get("profile_role"))
    tone = _safe_str(validated.get("tone"))
    if not tone or len(tone) > _MAX_VALUE_CHARS:
        tone = _safe_str(cue.get("profile_tone")) or "natural, conversational"
        if _safe_str(validated.get("tone")):
            issues.append("tone_repaired")
    validated["tone"] = tone
    raw_energy = _safe_str(validated.get("energy"))
    energy = _norm_energy(raw_energy)
    if raw_energy and raw_energy.casefold() not in _VALID_ENERGIES:
        issues.append("energy_repaired_to_default")
    validated["energy"] = energy
    aggression = _norm_aggression(validated.get("aggression"))
    if _safe_str(validated.get("aggression")) and _safe_str(validated.get("aggression")).casefold() not in _VALID_AGGRESSIONS:
        issues.append("aggression_repaired_to_default")
    validated["aggression"] = aggression
    emotion = _safe_str(validated.get("emotion"))
    if not emotion or len(emotion) > _MAX_VALUE_CHARS:
        emotion = _safe_str(cue.get("profile_emotion")) or "neutral"
        if _safe_str(validated.get("emotion")):
            issues.append("emotion_repaired")
    validated["emotion"] = emotion
    hostile = _hostile_from_cue(cue)
    raw_hostile = validated.get("hostile")
    if isinstance(raw_hostile, bool) and raw_hostile != hostile:
        flags.append("hostile_flag_overridden_by_scene_truth")
    validated["hostile"] = bool(hostile)

    # --- tight_window ---
    stretch_rate = cue.get("stretch_rate")
    preceding_gap = cue.get("preceding_gap_seconds")
    window = max(0.0, float(slot_end) - float(slot_start))
    syllables = _estimate_syllables(text, language)
    speech_seconds = _estimate_speech_seconds(syllables)
    tight_window = bool(
        (window > 0 and speech_seconds > window * _TIGHT_WINDOW_RATIO)
        or (stretch_rate is not None and stretch_rate >= _HARD_STRETCH_RATE)
        or (preceding_gap is not None and preceding_gap < _NARROW_GAP_SECONDS)
    )
    validated["tight_window"] = tight_window
    validated["syllables"] = syllables
    validated["estimated_speech_seconds"] = round(speech_seconds, 3)

    # --- garbled token scan ---
    if _word_count(text) > 0 and _word_count(original) > 0:
        if _unmapped_latin_tokens(text):
            flags.append("latin_tokens_unmapped")
    text_token_check = re.findall(r"[\w\u0900-\u097F\u0600-\u06FF]{2,}", text)
    if any(len(token) > 40 for token in text_token_check):
        flags.append("suspicious_long_token")

    return validated, issues, flags


# ---------------------------------------------------------------------------
# Stage 5 gate — assemble the final object and verify it is a valid JSON
# ---------------------------------------------------------------------------


def _gate_check(lines: list[dict], cues: list[dict], available_voices: dict[str, list[str]]) -> list[str]:
    notes: list[str] = []
    if len(lines) != len(cues):
        notes.append(f"cue_count_mismatch:{len(lines)}<{len(cues)}")
    if len(lines) != len(set(int(line.get("index", -1)) for line in lines)):
        notes.append("duplicate_line_indices")
    for line in lines:
        gender = _norm_gender(line.get("gender"))
        voice = _safe_str(line.get("voice_id"))
        if gender in ("male", "female"):
            pool = available_voices.get(gender, [])
            if voice and voice not in pool:
                notes.append(f"voice_pool_mismatch_line{line.get('cue')}")
        if not _safe_str(line.get("translation_text")):
            notes.append(f"empty_translation_text_line{line.get('cue')}")
        if not _safe_str(line.get("speaker_id")):
            notes.append(f"empty_speaker_id_line{line.get('cue')}")
        if line.get("slot_start") is None or line.get("slot_end") is None:
            notes.append(f"missing_timestamps_line{line.get('cue')}")
    return notes


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def run_logic_engine(
    target_cues: list[dict] | None = None,
    target_language: str = "ur",
    script_style: str = "",
    available_voices: Any = None,
    current_glossary: dict | None = None,
    previous_context: list[dict] | None = None,
    next_context: list[dict] | None = None,
    tokenizer: Any = None,
    model: Any = None,
    max_new_tokens: int = 256,
) -> dict:
    """Execute the four-in-one pre-TTS logic engine; never raises.

    Returns a single valid JSON-serializable dict whose top-level keys are:
    schema, line_count, unique_voices, unique_characters,
    duplicate_voice_assignments, lines, updated_glossary, diagnostics.
    """
    try:
        language = _safe_str(target_language, TARGET_LANGUAGE).casefold() or "ur"
        script_style = _safe_str(script_style)
        available_voices_norm = _normalize_voices(available_voices)
        if not available_voices_norm.get("male") and not available_voices_norm.get("female"):
            available_voices_norm = _default_voices(language)
        glossary_in = current_glossary if isinstance(current_glossary, dict) else {}
        glossary_entries = _build_glossary_entries({**_char_character_glossary(language), **glossary_in})

        source_cues = [item for item in (target_cues or []) if isinstance(item, dict)]
        cues = []
        for position, item in enumerate(source_cues):
            normalized = _normalize_cue(item, position)
            if normalized is not None:
                cues.append(normalized)

        llm_available = tokenizer is not None and model is not None
        issues_repaired: list[str] = []
        flags: list[str] = []
        tight_or_stretched_cues: list[int] = []
        warnings: list[str] = []
        slot_tightening_events: list[dict] = []

        # ----------------------- Stage 1: cleanup (read-only context) ---
        cleaned_lines: list[dict] = []
        for cue in cues:
            text = _safe_str(cue.get("translation_text"))
            report = {
                "index": cue.get("index", 0),
                "cue": cue.get("cue", 1),
                "speaker_id": cue.get("speaker_id", "spk1"),
                "before": text,
                "after": text,
                "deterministic_fixes": [],
                "glossary_replacements": [],
                "script_problems": [],
                "unmapped_latin_tokens": [],
                "flags": [],
                "llm_attempted": bool(llm_available),
                "llm_reason": "not_attempted",
            }
            if not text:
                report["flags"].append("blank_line_left_unchanged")
                cleaned_lines.append(report)
                continue

            # deterministic cleanup (curated fixes)
            try:
                from final_srt_stage import cleanup_translation as _cleanup  # type: ignore
                cleaned_text, deterministic_report = _cleanup(text, language)
                deterministic_report = deterministic_report or {}
            except Exception:
                cleaned_text, deterministic_report = text, {"deterministic_fixes": []}
            cleaned_text = _safe_str(cleaned_text) or text
            report["deterministic_fixes"] = list(deterministic_report.get("deterministic_fixes", []))

            # glossary canonicalization
            glossary_replacements: list[dict] = []
            try:
                cleaned_text = _apply_glossary(cleaned_text, glossary_entries, glossary_replacements)
            except Exception:
                pass
            report["glossary_replacements"] = glossary_replacements

            problems = _script_problems(cleaned_text, language)
            report["script_problems"] = problems
            report["unmapped_latin_tokens"] = _unmapped_latin_tokens(cleaned_text)

            # optional LLM polish (best-effort, never blocks)
            llm_text = ""
            if llm_available:
                context = {
                    "previous_context": _summarize_context(previous_context),
                    "next_context": _summarize_context(next_context),
                    "script_style": script_style,
                    "glossary": glossary_in,
                }
                llm_text, llm_reason = _llm_cleanup_line(cleaned_text, language, context, tokenizer, model)
                report["llm_reason"] = llm_reason
                if llm_text and llm_text != cleaned_text:
                    # guard: never ship a rewrite that drifts the script/shape
                    accept = True
                    before_tokens = _word_count(cleaned_text)
                    after_tokens = _word_count(llm_text)
                    if after_tokens > before_tokens * _MAX_RECOVERY_LENGTH_RATIO:
                        accept = False
                    report["deterministic_fixes"] = report["deterministic_fixes"] + (["llm_cleanup"] if accept else ["llm_cleanup_rejected:length"])
                    if accept:
                        cleaned_text = llm_text
            else:
                report["llm_reason"] = "skipped_no_refiner_safe_fallback"

            if not _safe_str(cleaned_text).strip():
                cleaned_text = text
                report["flags"].append("fallback_to_original_emptied")
            report["after"] = cleaned_text
            cleaned_lines.append(report)

        # ----------------------- Stages 2-4: per-cue mapping ---
        lines: list[dict] = []
        taken_voices: set[str] = set()
        glossary_out: dict[str, Any] = {}

        # seed glossary_out with current_glossary (never drop prior entries)
        for key, value in glossary_in.items():
            if isinstance(value, dict):
                glossary_out[key] = dict(value)
            else:
                glossary_out[key] = {"spelling": _safe_str(value), "continuity_note": ""}

        scene_counts: dict[int, int] = {}
        for cue, line_report in zip(cues, cleaned_lines):
            report = line_report
            text = _safe_str(report.get("after"))
            gender = _norm_gender(cue.get("profile_gender"))
            pool = available_voices_norm.get(gender, []) if gender in ("male", "female") else []

            # Stage 2: character/gender/voice mapping
            profile_voice = _safe_str(cue.get("profile_voice"))
            voice = ""
            if profile_voice and profile_voice in pool:
                voice = profile_voice
            elif profile_voice and profile_voice not in pool:
                flags.append(f"cue{cue['cue']}:profile_voice_off_pool:{profile_voice}")
            if not voice:
                for candidate in pool:
                    if candidate not in taken_voices:
                        voice = candidate
                        break
                if not voice:
                    voice = pool[0] if pool else ""
            validated = {
                "index": int(cue.get("index", 0)),
                "cue": int(cue.get("cue", int(cue.get("index", 0)) + 1)),
                "speaker_id": _safe_str(cue.get("speaker_id")) or "spk1",
                "character": _safe_str(cue.get("character")) or "unknown",
                "display_name": _safe_str(cue.get("display_name")) or _safe_str(cue.get("character")) or "unknown",
                "visual": _normalize_visual(cue.get("visual")),
                "gender": gender,
                "role": _norm_role(cue.get("profile_role")),
                "tone": _safe_str(cue.get("profile_tone")) or "natural, conversational",
                "energy": _norm_energy(cue.get("profile_energy")),
                "aggression": _norm_aggression(cue.get("profile_aggression")),
                "voice_id": voice,
                "emotion": _safe_str(cue.get("profile_emotion")) or "neutral",
                "hostile": _hostile_from_cue(cue),
                "target_seconds": float(cue.get("target_seconds", 0.0)),
                "tight_window": False,
                "translation_text": text,
                "syllables": _estimate_syllables(text, language),
                "estimated_speech_seconds": round(_estimate_speech_seconds(_estimate_syllables(text, language)), 3),
            }

            validated, issues, line_flags = _validate_line(
                validated, cue, language, available_voices_norm, glossary_entries, taken_voices,
            )
            for issue in issues:
                issues_repaired.append(f"cue{cue['cue']}:{issue}")
            for flag in line_flags:
                flags.append(f"cue{cue['cue']}:{flag}")
            profile_voice = _safe_str(cue.get("profile_voice"))
            if profile_voice and validated.get("voice_id") and validated["voice_id"] != profile_voice:
                issues_repaired.append(f"cue{cue['cue']}:voice_id_repaired_to_matching_gender_pool")
            if validated.get("voice_id"):
                taken_voices.add(validated["voice_id"])

            # Stage 3: pacing / stretch / gap optimization
            slot_start = float(cue.get("slot_start_seconds", 0.0))
            slot_end = float(cue.get("slot_end_seconds", 0.0))
            window = max(0.0, slot_end - slot_start)
            tight_reason: str | None = None
            if window > 0:
                estimated_speech = validated.get("estimated_speech_seconds") or 0.0
                word_budget = _slot_budget_words(
                    window,
                    int(validated.get("syllables") or 1),
                    _word_count(validated["translation_text"]),
                )
                if validated["translation_text"] and estimated_speech > window * _TIGHT_WINDOW_RATIO:
                    trimmed, trim_info = _deterministic_slot_trim(validated["translation_text"], word_budget)
                    if (trim_info or {}).get("changed") and _script_problems(trimmed, language) == []:
                        # apply the deterministic tightening (Stage 3) — only when it improves fit
                        new_syllables = _estimate_syllables(trimmed, language)
                        new_speech = _estimate_speech_seconds(new_syllables)
                        if new_speech <= max(0.0, window * _TIGHT_WINDOW_RATIO) or trim_info.get("reason") == "deterministic_slot_trim":
                            validated["translation_text"] = trimmed
                            validated["syllables"] = new_syllables
                            validated["estimated_speech_seconds"] = round(new_speech, 3)
                            tight_reason = "deterministic_slot_trim"
                            issues_repaired.append(f"cue{cue['cue']}:slot_fit_tightened")
                    elif trim_info.get("reason") == "first_segment_over_budget":
                        tight_reason = "first_segment_over_budget"
                    elif trim_info.get("reason") == "no_safe_trim":
                        tight_reason = "no_safe_trim"
                    elif trim_info.get("reason") == "no_trim_needed":
                        tight_reason = "no_trim_needed"
                    # stretch_over guard: flag hard stretches (never fabricate)
                    if cue.get("stretch_rate") is not None and float(cue.get("stretch_rate") or 0.0) >= _HARD_STRETCH_RATE:
                        flags.append(f"cue{cue['cue']}:stretch_over_hard_threshold:{float(cue.get('stretch_rate')):.2f}x")
                    # re-evaluate tight_window after Stage 3
                    new_speech = float(validated.get("estimated_speech_seconds") or 0.0)
                    validated["tight_window"] = bool(
                        (window > 0 and new_speech > window * _TIGHT_WINDOW_RATIO)
                        or (cue.get("stretch_rate") is not None and float(cue.get("stretch_rate")) >= _HARD_STRETCH_RATE)
                        or (cue.get("preceding_gap_seconds") is not None and float(cue.get("preceding_gap_seconds")) < _NARROW_GAP_SECONDS)
                    )
            if validated["tight_window"]:
                tight_or_stretched_cues.append(int(cue.get("index", 0)))
            if tight_reason in ("deterministic_slot_trim", "first_segment_over_budget", "no_safe_trim"):
                slot_tightening_events.append({
                    "index": int(cue.get("index", 0)),
                    "cue": int(cue.get("cue", 0)),
                    "reason": tight_reason,
                    "window_seconds": round(window, 3),
                    "estimated_speech_seconds": round(float(validated.get("estimated_speech_seconds") or 0.0), 3),
                })

            # Stage 4: continuity & glossary update (merge, never drop)
            name = validated["character"]
            existing = dict(glossary_out.get(name) or {}) if isinstance(glossary_out.get(name), dict) else {}
            merged = {
                "spelling": _script_spelling_lookup(name, glossary_entries) or existing.get("spelling") or name,
                "gender": validated["gender"],
                "role": validated["role"],
                "voice_id": validated["voice_id"],
                "display_name": validated["display_name"],
                "continuity_note": existing.get("continuity_note") or "",
            }
            # preserve any extra prior keys (never silently drop)
            for key, value in existing.items():
                if key not in merged and value not in (None, "", [], {}):
                    merged[key] = value
            # never overwrite a non-empty prior value with an empty one
            for key in ("spelling", "display_name", "continuity_note"):
                if not merged.get(key) and existing.get(key):
                    merged[key] = existing[key]
            glossary_out[name] = merged
            lines.append(validated)

        # ----------------------- Stage 5: final gate & output ----
        gate_notes = _gate_check(lines, cues, available_voices_norm)
        for note in gate_notes:
            flags.append(f"gate:{note}")

        duplicate_voice_assignments: list[dict] = []
        by_voice: dict[str, set] = {}
        for line in lines:
            voice = line.get("voice_id")
            if not voice:
                continue
            by_voice.setdefault(voice, set()).add(line.get("speaker_id"))
        for voice, speakers in by_voice.items():
            if len(speakers) > 1:
                duplicate_voice_assignments.append({
                    "voice_id": voice,
                    "speakers": sorted(str(s) for s in speakers),
                    "reason": "shared voice across distinct speakers",
                })

        unique_voices = len({line.get("voice_id") for line in lines if line.get("voice_id")})
        character_names = {line.get("character") for line in lines if line.get("character") and line.get("character") != "unknown"}
        speaker_names = {line.get("speaker_id") for line in lines if line.get("speaker_id")}
        unique_characters = len(character_names or speaker_names)

        _visual_cues = [c for c in cues if isinstance(c.get("visual"), dict) and c.get("visual")]
        _visual_summary = {
            "roster_evidence_available": len(_visual_cues) > 0,
            "active_cue_count": sum(1 for c in _visual_cues if c.get("visual", {}).get("face_active")),
            "clustered_cue_count": sum(1 for c in _visual_cues if c.get("visual", {}).get("face_cluster")),
            "clusters_used": sorted({str(c.get("visual", {}).get("face_cluster")) for c in _visual_cues if c.get("visual", {}).get("face_cluster")}),
            "cue_count": len(_visual_cues),
        }
        diagnostics: dict[str, Any] = {
            "issues_repaired": issues_repaired,
            "tight_or_stretched_cues": sorted(set(tight_or_stretched_cues)),
            "flags": flags,
            "warnings": warnings,
            "batches_used": 1 if cues else 0,
            "llm_used": bool(llm_available),
            "slot_tightening_events": slot_tightening_events,
            "gate_notes": gate_notes,
            "visual": _visual_summary,
        }

        result: dict[str, Any] = {
            "schema": "speaker_mapping_v1",
            "engine_ok": True,
            "stage1_context_cues": len(previous_context or []) + len(next_context or []),
            "line_count": len(lines),
            "unique_voices": unique_voices,
            "unique_characters": unique_characters,
            "duplicate_voice_assignments": duplicate_voice_assignments,
            "lines": lines,
            "updated_glossary": glossary_out,
            "diagnostics": diagnostics,
        }
        return result
    except Exception as exc:
        return {
            "schema": "speaker_mapping_v1",
            "engine_ok": False,
            "stage1_context_cues": 0,
            "line_count": 0,
            "unique_voices": 0,
            "unique_characters": 0,
            "duplicate_voice_assignments": [],
            "lines": [],
            "updated_glossary": {},
            "diagnostics": {
                "issues_repaired": [],
                "tight_or_stretched_cues": [],
                "flags": [f"exception:{type(exc).__name__}"],
                "warnings": [f"exception:{exc}"],
                "batches_used": 0,
                "llm_used": False,
                "slot_tightening_events": [],
                "gate_notes": [],
            },
        }


def _char_character_glossary(language: str) -> dict:
    """Return the character glossary for the REQUESTED language; never the env default."""
    try:
        from config import HINDI_CHARACTER_GLOSSARY, URDU_CHARACTER_GLOSSARY  # type: ignore
        lang = _safe_str(language, "ur").casefold()
        glossary = URDU_CHARACTER_GLOSSARY if lang in {"ur", "urdu"} else HINDI_CHARACTER_GLOSSARY
        return glossary if isinstance(glossary, dict) else {}
    except Exception:
        return {}


def _script_spelling_lookup(character: str, glossary_entries: list[tuple[str, str, str]]) -> str:
    if not character or not glossary_entries:
        return ""
    target = character.strip().casefold()
    for pattern, canonical_script, key in glossary_entries:
        try:
            if re.search(pattern, character, re.IGNORECASE) or key.casefold() in target or target in key.casefold():
                return canonical_script
        except Exception:
            continue
    return ""


def _summarize_context(context: list[dict] | None) -> list[dict]:
    """Summarize read-only context; NEVER echoed back or rewritten."""
    out: list[dict] = []
    for item in (context or [])[:6]:
        if not isinstance(item, dict):
            continue
        out.append({
            "index": int(item.get("index", 0)) if isinstance(item.get("index"), (int, float)) else 0,
            "speaker_id": _safe_str(item.get("speaker_id") or item.get("speaker")),
            "translation_text": _safe_str(item.get("translation_text") or item.get("translation")),
        })
    return out


def to_json(result: dict) -> str:
    """Serialize the engine result to a single JSON object (no fences/prose)."""
    try:
        text = json.dumps(result, ensure_ascii=False, indent=2)
        return text
    except Exception:
        return "{}"


def main() -> None:
    """CLI: read target cues JSON from stdin or --cue-file; print one JSON object."""
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Four-in-one pre-TTS logic engine")
    parser.add_argument("--cue-file", default="", help="Path to a JSON array of target cues (or read from stdin)")
    parser.add_argument("--context-file", default="", help="Optional JSON object {previous_context,next_context}")
    parser.add_argument("--language", default=TARGET_LANGUAGE, help="Target language code (hi/ur)")
    parser.add_argument("--glossary", default="", help="Optional JSON file with current_glossary")
    parser.add_argument("--available-voices", default="", help="Optional JSON file with {female,male} voice pools")
    parser.add_argument("--script-style", default="", help="Optional script style hint")
    args = parser.parse_args()

    try:
        if args.cue_file:
            from pathlib import Path
            raw = Path(args.cue_file).read_text(encoding="utf-8")
        else:
            raw = sys.stdin.read()
        target_cues = json.loads(raw or "[]")
        if isinstance(target_cues, dict):
            target_cues = target_cues.get("target_cues") or target_cues.get("cues") or [target_cues]
        if not isinstance(target_cues, list):
            target_cues = []
    except Exception as exc:
        result = {
            "schema": "speaker_mapping_v1",
            "engine_ok": False,
            "line_count": 0,
            "unique_voices": 0,
            "unique_characters": 0,
            "duplicate_voice_assignments": [],
            "lines": [],
            "updated_glossary": {},
            "diagnostics": {
                "issues_repaired": [],
                "tight_or_stretched_cues": [],
                "flags": [f"input_parse_error:{type(exc).__name__}"],
                "warnings": [str(exc)],
                "batches_used": 0,
                "llm_used": False,
                "slot_tightening_events": [],
                "gate_notes": [],
            },
        }
        print(to_json(result))
        sys.exit(1)

    previous_context: list[dict] = []
    next_context: list[dict] = []
    glossary: dict = {}
    voices: Any = None
    try:
        if args.context_file:
            from pathlib import Path
            ctx = json.loads(Path(args.context_file).read_text(encoding="utf-8"))
            previous_context = ctx.get("previous_context") or []
            next_context = ctx.get("next_context") or []
        if args.glossary:
            from pathlib import Path
            glossary = json.loads(Path(args.glossary).read_text(encoding="utf-8"))
            if not isinstance(glossary, dict):
                glossary = {}
        if args.available_voices:
            from pathlib import Path
            voices = json.loads(Path(args.available_voices).read_text(encoding="utf-8"))
    except Exception as exc:
        # Context/glossary load failure is non-fatal; engine uses safe defaults.
        pass

    result = run_logic_engine(
        target_cues=target_cues,
        target_language=args.language,
        script_style=args.script_style,
        available_voices=voices,
        current_glossary=glossary,
        previous_context=previous_context,
        next_context=next_context,
    )
    print(to_json(result))


if __name__ == "__main__":
    main()
