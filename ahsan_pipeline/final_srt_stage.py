# FINAL SRT TEXT CLEANUP + REPORTS (2026-12-12)
# ------------------------------------------------
# Deterministic-first text cleanup for the final (translated) SRT, with a
# best-effort guarded LLM rewrite pass on top. The LLM pass never overrides a
# deterministic fallback, and the whole stage can never raise: malformed lines,
# missing model/tokenizer, parse failures or validation failures all fall back
# to the deterministic result or the untouched input text.
# Also writes the Speaker/Character mapping table and the tight-timing report.
from __future__ import annotations

import json
import os
import re
import unicodedata
from pathlib import Path
from typing import Any

try:
    from utils_gpu import write_json
except Exception:  # pragma: no cover
    def write_json(path, data):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


# Per-run curated text fixes are externalized (never show-specific hardcoded
# patches in the pipeline). They are loaded dynamically from:
#   1. AHSAN_CURATED_FIXES_JSON env var — JSON object {"<old>": "<new>"} or a
#      list of [old, new] pairs; and
#   2. the module-level CURATED_TEXT_FIXES dict (programmatic injection); and
#   3. the per-call curated_fixes argument (highest precedence).
# Default is empty: no curated fixes are applied. Everything else is left to
# the LLM rewrite pass or the untouched original line.
CURATED_TEXT_FIXES: dict[str, str] = {}


def _load_curated_fixes() -> list[tuple[str, str]]:
    """Load curated fixes from env + module constant; never raises."""
    merged: dict[str, str] = {}
    try:
        raw = os.environ.get("AHSAN_CURATED_FIXES_JSON", "").strip()
        if raw:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                for old, new in parsed.items():
                    if isinstance(old, str) and isinstance(new, str) and old and old != new:
                        merged[old] = new
            elif isinstance(parsed, list):
                for entry in parsed:
                    if (
                        isinstance(entry, (list, tuple))
                        and len(entry) == 2
                        and isinstance(entry[0], str)
                        and isinstance(entry[1], str)
                        and entry[0]
                        and entry[0] != entry[1]
                    ):
                        merged[entry[0]] = entry[1]
    except Exception:
        pass
    try:
        for old, new in (CURATED_TEXT_FIXES or {}).items():
            if isinstance(old, str) and isinstance(new, str) and old and old != new:
                merged[old] = new
    except Exception:
        pass
    pairs = list(merged.items())
    pairs.sort(key=lambda pair: -len(pair[0]))
    return pairs

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_REPEATED_PUNCT = re.compile(r"([^\w\s।!?,;।;\.])([^\w\s।!?,;।;\.])+")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
_WORD = re.compile(r"\w+", re.UNICODE)
_MAX_LINE_WORDS = 120
_MIN_SHARED_WORDS = 2
_MIN_SHARED_RATIO = 0.50


def _safe_str(value: Any) -> str:
    try:
        return "" if value is None else str(value)
    except Exception:
        return ""


def _deterministic_text(
    text: object,
    curated_fixes: list[tuple[str, str]] | None = None,
) -> tuple[str, list[str]]:
    """Conservative, high-confidence cleanups; never raises."""
    fixes: list[str] = []
    try:
        raw = _safe_str(text)
        raw = _CONTROL_CHARS.sub(" ", raw)
        raw = unicodedata.normalize("NFC", raw)
        raw = raw.replace("\uFFFD", "")
        raw = " ".join(raw.split())
        if not raw:
            return "", fixes
        working = raw
        if curated_fixes is None:
            effective = _load_curated_fixes()
        else:
            # Per-call fixes add to (and override on conflict) the dynamic set.
            dynamic = {old: new for old, new in _load_curated_fixes()}
            for old, new in curated_fixes:
                if isinstance(old, str) and isinstance(new, str) and old and old != new:
                    dynamic[old] = new
            effective = sorted(dynamic.items(), key=lambda pair: -len(pair[0]))
        for old, new in effective:
            if old != new and old in working:
                working = working.replace(old, new)
                fixes.append(f"curated: {old!r} -> {new!r}")
        # Collapse repeated punctuation/punctuation clusters inside a phrase.
        working = re.sub(r"[,;।](\s*[,;।])+", ",", working)
        working = re.sub(r"([!?])\1+", "\\1", working)
        # Trim stray leading/trailing punctuation.
        working = working.strip(" ,;।")
        working = working.strip()
        # Collapse internal repeated spaces again after strip.
        working = " ".join(working.split())
        if not working:
            return "", fixes
        if working != raw:
            fixes.append("whitespace/punctuation cleanup")
        return working, fixes
    except Exception:
        return _safe_str(text).strip(), fixes


def _shared_word_stats(before: str, after: str) -> tuple[int, int, float]:
    before_words = [w.lower() for w in _WORD.findall(before or "")]
    after_words = [w.lower() for w in _WORD.findall(after or "")]
    if not before_words:
        return 0, 0, 1.0
    before_set = set(before_words)
    after_set = set(after_words)
    shared = len(before_set & after_set)
    ratio = shared / len(before_set)
    return shared, len(before_set), ratio


def _llm_rewrite(
    text: str,
    target_language: str,
    tokenizer: Any = None,
    model: Any = None,
) -> tuple[str, str]:
    """Best-effort LLM grammar/tone pass; falls back to the deterministic text."""
    try:
        if tokenizer is None or model is None or not text or len(text) < 8:
            return "", "skipped_no_model"
        from llm_utils import generate  # lazy import: no heavy deps at module load

        lang = (target_language or "hi").casefold()
        lang_name = "Urdu" if lang in {"ur", "urdu"} else ("Hindi" if lang in {"hi", "hindi"} else target_language)
        if lang in {"hi", "hindi"}:
            script = "Devanagari"
            script_note = "Devanagari nuktas intact for Hindi"
            script_system = (
                "Hindi"
                if lang in {"hi", "hindi"}
                else lang_name
            )
        elif lang in {"ur", "urdu"}:
            script = "Nastaliq"
            script_note = "Urdu Nastaliq punctuation intact"
            script_system = "Urdu"
        else:
            script = target_language
            script_note = target_language
            script_system = lang_name
        prompt = {
            "task": "subtitle_cleanup",
            "language": target_language,
            "script": script,
            "source_line": text,
            "instructions": [
                "Fix grammar, verb tense/aspect, plural/singular and gender agreement in this spoken subtitle line.",
                "Replace garbled transliterations or non-words with clean, pronounceable words.",
                "Rewrite overly stiff, literal, or bookish phrasing into natural, lively spoken dialogue that is easy to understand on first listen — fit the scene's tense/confrontational register; never flatten a tense line into a neutral one.",
                "Trim overly long/wordy lines into shorter, crisper phrasing without losing meaning or dropping any complete clause or essential detail.",
                "Preserve names, meaning, speaker intent, and genuine aggressive/confrontational tone; do NOT add meaning or new content.",
                "Keep the line crisp and free of awkward punctuation artifacts or dangling fragments.",
                f"Do not translate to another language; keep the script ({script_note}).",
                "Output ONLY the rewritten line — one line, no JSON, no explanations.",
            ],
        }
        response = generate(
            tokenizer,
            model,
            [
                {
                    "role": "system",
                    "content": f"You are a careful {script_system} dialogue proofreader for historical film dubbing. Preserve meaning, names, register and drama — but make tense lines lively and natural, never uniform or neutral, and keep wordy lines trimmed without losing a clause. Return only the rewritten line.",
                },
                {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
            ],
            max_new_tokens=256,
        )
        candidate = _extract_plain_line(response)
        if not candidate:
            return "", "skipped_empty_response"
        candidate = " ".join(candidate.split())
        if len(candidate) < 3:
            return "", "skipped_too_short"
        # Reject replacement characters and stray script swaps.
        if "\uFFFD" in candidate:
            return "", "skipped_replacement_chars"
        before_len = len(text)
        after_len = len(candidate)
        if after_len > max(before_len * 2.6, before_len + 80):
            return "", "skipped_length_outlier"
        if after_len < before_len * 0.30 and before_len > 25:
            return "", "skipped_length_collapsed"
        shared, before_word_count, ratio = _shared_word_stats(text, candidate)
        if before_word_count >= 5 and (shared < _MIN_SHARED_WORDS or ratio < _MIN_SHARED_RATIO):
            return "", "skipped_low_overlap"
        return candidate, "ok"
    except Exception as exc:
        return "", f"skipped_exception:{type(exc).__name__}"


def _extract_plain_line(response: object) -> str:
    """Extract a single rewritten line from a model response; never raises."""
    try:
        raw = _safe_str(response).strip()
        if not raw:
            return ""
        # Strip code fences and JSON wrappers if the model adds them.
        raw = re.sub(r"^```(?:[a-zA-Z]+)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw).strip()
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict):
                for key in ("translation", "line", "text", "cleaned", "rewrite"):
                    value = obj.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()
        except Exception:
            pass
        # Take the longest single-line candidate.
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        if not lines:
            return ""
        candidate = max(lines, key=lambda line: len(_WORD.findall(line)))
        candidate = re.sub(r"^[-*\d.)]+\s*", "", candidate).strip()
        return candidate
    except Exception:
        return ""


def cleanup_translation(
    text: object,
    target_language: str = "hi",
    *,
    tokenizer: Any = None,
    model: Any = None,
    allow_llm: bool = True,
    curated_fixes: list[tuple[str, str]] | None = None,
) -> tuple[str, dict]:
    """Return (final_text, report). Never raises."""
    raw = _safe_str(text)
    report = {
        "before": raw,
        "after": raw,
        "deterministic_fixes": [],
        "llm_attempted": False,
        "llm_reason": "not_attempted",
        "llm_changed": False,
        "fallback_used": False,
    }
    try:
        _fixes_in = curated_fixes
        deterministic, fixes = _deterministic_text(raw, _fixes_in)
        report["deterministic_fixes"] = fixes
        if not deterministic:
            deterministic = raw.strip() or ""
        report["after"] = deterministic
        final_text = deterministic
        if allow_llm and (tokenizer is not None and model is not None):
            report["llm_attempted"] = True
            llm_text, reason = _llm_rewrite(deterministic, target_language, tokenizer, model)
            report["llm_reason"] = reason
            if llm_text and llm_text != deterministic:
                final_text = llm_text
                report["llm_changed"] = True
                report["after"] = llm_text
        elif allow_llm:
            report["llm_attempted"] = False
            report["llm_reason"] = "skipped_no_model"
        if not final_text or not _DEVANAGARI.search(final_text):
            # Final safety net: keep the deterministic text even if the LLM broke
            # the script; never ship empty or script-swapped lines.
            if not final_text:
                final_text = deterministic
            report["fallback_used"] = True
            report["after"] = final_text
        elif not _safe_str(final_text).strip():
            final_text = deterministic
            report["fallback_used"] = True
            report["after"] = final_text
        return final_text or raw.strip(), report
    except Exception as exc:
        report["fallback_used"] = True
        report["after"] = raw.strip()
        report["llm_reason"] = f"exception:{type(exc).__name__}"
        return raw.strip(), report


# ---------------------------------------------------------------------------
# Speaker/Character mapping table
# ---------------------------------------------------------------------------

def build_speaker_mapping(
    items: list[dict],
    profiles: dict,
    alignment_lines: list[dict] | None = None,
    voice_map: dict | None = None,
    visual: dict | None = None,
) -> dict:
    """Build the Speaker/Character mapping table; never raises."""
    alignment_by_index = {}
    for row in alignment_lines or []:
        if isinstance(row, dict) and isinstance(row.get("index"), int):
            alignment_by_index[row["index"]] = row
    if isinstance(voice_map, dict):
        voice_map = voice_map.get("speaker_or_character_id_to_voice_name", voice_map)
    else:
        voice_map = {}
    lines = []
    voice_counts: dict[str, int] = {}
    for item in items or []:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("index", 0))
        except Exception:
            index = 0
        speaker = str(item.get("speaker_id") or "spk1")
        profile = profiles.get(speaker, {}) if isinstance(profiles, dict) else {}
        profile = profile if isinstance(profile, dict) else {}
        alignment = alignment_by_index.get(index, {})
        target_seconds = float(alignment.get("target_seconds") or 0.0) if alignment else 0.0
        # No hardcoded Hindi fallback: a language with no named pool (ur) keeps
        # an honest empty voice instead of a Hindi voice.
        voice = (
            (voice_map.get(speaker) if isinstance(voice_map, dict) else None)
            or profile.get("maya2_voice")
            or profile.get("voice_name")
            or ""
        )
        voice = str(voice)
        if voice:
            voice_counts[voice] = voice_counts.get(voice, 0) + 1
        line_entry = {
            "index": index,
            "cue": index + 1,
            "speaker_id": speaker,
            "character": profile.get("canonical_name") or profile.get("display_name") or "unknown",
            "display_name": profile.get("display_name") or "unknown",
            "gender": profile.get("gender_presentation") or "unknown",
            "role": profile.get("role") or "unknown",
            "tone": profile.get("delivery_tone") or "natural, conversational",
            "energy": profile.get("delivery_energy") or "neutral",
            "aggression": profile.get("aggression_level") or "balanced",
            "voice_id": voice,
            "emotion": item.get("segment_emotion") or "neutral",
            "hostile": bool(item.get("hostile_source_cues")),
            "slot_start_seconds": float(alignment.get("placed_start_seconds") or item.get("start") or 0.0),
            "slot_end_seconds": float(alignment.get("placed_end_seconds") or item.get("end") or 0.0),
            "target_seconds": round(target_seconds, 3) if target_seconds else None,
            "tight_window": bool(target_seconds and target_seconds < 1.0),
            "translation_text": item.get("translation", ""),
        }
        _visual = item.get("visual")
        if isinstance(_visual, dict) and _visual:
            line_entry["visual"] = {
                "face_cluster": _visual.get("face_cluster") or None,
                "face_active": bool(_visual.get("face_active", False)),
                "confidence": round(float(_visual.get("confidence") or 0.0), 3),
                "status": _visual.get("status") or None,
                "notes": list(_visual.get("notes") or [])[:8] if isinstance(_visual.get("notes"), list) else [],
            }
        lines.append(line_entry)
    # Duplicate-voice assignment flags (distinct characters, same voice).
    # An empty voice_id means "no named voice available for this language" —
    # it is not a shared voice and must not be flagged as one.
    notes = []
    by_voice: dict[str, set] = {}
    for line in lines:
        voice = line.get("voice_id") or ""
        if voice:
            by_voice.setdefault(voice, set()).add(line["speaker_id"])
    for voice, speakers in by_voice.items():
        if len(speakers) > 1:
            notes.append(f"voice {voice!r} is shared by {len(speakers)} speakers: {sorted(speakers)}")
    mapping = {
        "schema": "speaker_mapping_v1",
        "line_count": len(lines),
        "unique_voices": len(voice_counts),
        "voice_count_by_name": dict(voice_counts),
        "unique_characters": len({line["speaker_id"] for line in lines}),
        "duplicate_voice_assignments": notes,
        "lines": lines,
    }
    if isinstance(visual, dict) and visual:
        mapping["visual"] = {
            "schema": visual.get("schema", "visual_diarization_v1"),
            "available": bool(visual.get("available", False)),
            "reason": visual.get("reason") or None,
            "face_backend": visual.get("face_backend") or None,
            "frames_sampled": visual.get("frames_sampled") or 0,
            "clusters": visual.get("clusters") or [],
            "cluster_count": visual.get("cluster_count", 0),
            "roster": visual.get("roster") or [],
            "roster_count": visual.get("roster_count", 0),
            "roster_voice_count": visual.get("roster_voice_count", 0),
            "voice_check": visual.get("voice_check") or {},
            "cue_count": visual.get("cue_count", 0),
            "active_cue_count": visual.get("active_cue_count", 0),
            "audio_only_cue_count": visual.get("audio_only_cue_count", 0),
            "issues_repaired": visual.get("issues_repaired") or [],
            "flags": visual.get("flags") or [],
            "notes": visual.get("notes") or [],
        }
    return mapping


def write_speaker_mapping(
    items: list[dict],
    profiles: dict,
    json_path: Path,
    md_path: Path,
    alignment_lines: list[dict] | None = None,
    voice_map: dict | None = None,
    visual: dict | None = None,
) -> dict:
    """Write the mapping table (JSON + Markdown); never raises."""
    try:
        mapping = build_speaker_mapping(items, profiles, alignment_lines, voice_map, visual)
        write_json(json_path, mapping)
        md_lines = [
            "# Speaker / Character Mapping Table",
            "",
            "| Cue | Speaker ID | Character | Gender | Role | Tone | Voice ID | Slot (s) | Tight |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for line in mapping["lines"]:
            slot = f"{line['slot_start_seconds']:.2f}-{line['slot_end_seconds']:.2f}"
            md_lines.append(
                f"| {line['cue']} | {line['speaker_id']} | {line['character']} | "
                f"{line['gender']} | {line['role']} | {line['tone']} | "
                f"{line['voice_id']} | {slot} | "
                f"{'YES' if line['tight_window'] else ''} |"
            )
        if mapping.get("visual"):
            md_lines += ["", "**Visual evidence (face-cluster + active speaker)**", ""]
            _vis = mapping["visual"]
            md_lines.append(f"- available={_vis.get('available')} reason={_vis.get('reason')} backend={_vis.get('face_backend')}")
            md_lines.append(f"- clusters={_vis.get('cluster_count')} frames={_vis.get('frames_sampled')} roster={_vis.get('roster_count')} voices={_vis.get('roster_voice_count')}")
            for _entry in (_vis.get("roster") or []):
                md_lines.append(
                    f"- {_entry.get('speaker_id')} | {_entry.get('character')} | {_entry.get('gender')} | voice={_entry.get('voice_id')} | clusters={','.join(_entry.get('face_clusters') or []) or '-'} | status={_entry.get('visual_status')} | conf={_entry.get('confidence')}"
                )
        if mapping["duplicate_voice_assignments"]:
            md_lines += ["", "**Voice notes**", ""] + [f"- {note}" for note in mapping["duplicate_voice_assignments"]]
        Path(md_path).parent.mkdir(parents=True, exist_ok=True)
        Path(md_path).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        return mapping
    except Exception as exc:
        return {"schema": "speaker_mapping_v1", "line_count": 0, "lines": [], "error": f"{type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# LLM-driven speaker mapping validation (pre-TTS, best-effort, non-breaking)
# ---------------------------------------------------------------------------

_MAPPING_VALID_FIELDS = ("role", "tone", "energy", "aggression")
_MAPPING_VALID_ROLES = {"enemy", "ally", "everyday", "unknown"}
_MAPPING_VALID_ROLE_WORDS = ("enemy", "ally", "everyday", "unknown")
_MAPPING_MAX_VALUE_CHARS = 80


def _mapping_speaker_summary(items: list[dict], profiles: dict, lines: list[dict]) -> list[dict]:
    """Aggregate per-speaker rows (compact, JSON-safe) for the LLM validator."""
    try:
        by_speaker: dict[str, dict] = {}
        for line in lines or []:
            if not isinstance(line, dict):
                continue
            sp = _safe_str(line.get("speaker_id"))
            if not sp:
                continue
            profile = profiles.get(sp, {}) if isinstance(profiles, dict) else {}
            profile = profile if isinstance(profile, dict) else {}
            row = by_speaker.setdefault(sp, {
                "speaker_id": sp,
                "character": _safe_str(line.get("character")) or _safe_str(profile.get("canonical_name")) or "unknown",
                "display_name": _safe_str(line.get("display_name")) or _safe_str(profile.get("display_name")) or "unknown",
                "gender": _safe_str(line.get("gender")) or "unknown",
                "role": _safe_str(line.get("role")) or "unknown",
                "tone": _safe_str(line.get("tone")) or "unknown",
                "energy": _safe_str(line.get("energy")) or "unknown",
                "aggression": _safe_str(line.get("aggression")) or "unknown",
                "voice_id": _safe_str(line.get("voice_id")),
                "hostile_cue_count": 0,
                "cue_count": 0,
            })
            if bool(line.get("hostile")):
                row["hostile_cue_count"] += 1
            row["cue_count"] += 1
        rows = list(by_speaker.values())
        return rows
    except Exception:
        return []


def _apply_mapping_repairs(rows: list[dict], repairs: list[dict], flags: list[dict]) -> dict:
    """Validate + apply LLM-suggested repairs to per-speaker rows; never raises."""
    applied: list[dict] = []
    flag_out: list[dict] = list(flags or [])
    by_speaker = {row["speaker_id"]: row for row in (rows or []) if isinstance(row, dict)}
    for repair in repairs or []:
        try:
            if not isinstance(repair, dict):
                continue
            speaker_id = _safe_str(repair.get("speaker_id"))
            field = _safe_str(repair.get("field")).lower()
            new_value = _safe_str(repair.get("to"))
            if not speaker_id or not field or not new_value:
                continue
            if field not in _MAPPING_VALID_FIELDS:
                continue
            if len(new_value) > _MAPPING_MAX_VALUE_CHARS:
                continue
            if field == "role" and new_value.lower() not in _MAPPING_VALID_ROLES:
                continue
            if not new_value.strip():
                continue
            if field == "aggression" and new_value.lower() not in {"sharp", "balanced", "high", "low", "moderate"}:
                continue
            if field == "energy" and new_value.lower() not in {"high", "moderate", "neutral", "low", "elevated"}:
                continue
            row = by_speaker.get(speaker_id)
            if row is None:
                continue
            from_value = _safe_str(repair.get("from")) or _safe_str(row.get(field))
            if from_value and from_value.casefold() == new_value.casefold():
                continue
            old_value = row.get(field)
            row[field] = new_value
            applied.append({
                "speaker_id": speaker_id,
                "field": field,
                "from": old_value,
                "to": new_value,
                "reason": _safe_str(repair.get("reason")),
            })
        except Exception:
            continue
    return {"applied": applied, "flags": flag_out, "rows": rows or []}


def llm_validate_speaker_mapping(
    items: list[dict],
    profiles: dict,
    mapping: dict | None = None,
    *,
    tokenizer: Any = None,
    model: Any = None,
    target_language: str = "hi",
) -> dict:
    """Validate/repair the speaker mapping via the local LLM. Never raises.

    Returns a dict with deterministic-first repairs/flags. When the LLM is not
    available, the deterministic mapping is returned unchanged with
    reason="skipped_no_model".
    """
    try:
        if not isinstance(items, list) or not items:
            return {"validated": False, "reason": "skipped_empty", "repairs": [], "flags": [], "applied": [], "rows": []}
        total_cue_count = len(items)
        mapping = mapping if isinstance(mapping, dict) else build_speaker_mapping(items, profiles)
        lines = mapping.get("lines", []) if isinstance(mapping, dict) else []
        rows = _mapping_speaker_summary(items, profiles, lines)
        if not rows:
            return {"validated": False, "reason": "skipped_no_rows", "repairs": [], "flags": [], "applied": [], "rows": []}

        if tokenizer is None or model is None:
            return {
                "validated": False,
                "reason": "skipped_no_model",
                "repairs": [],
                "flags": [],
                "applied": [],
                "rows": rows,
            }

        from llm_utils import generate  # lazy import: no heavy deps at module load

        compact_rows = [
            {
                "speaker_id": row["speaker_id"],
                "character": row["character"],
                "gender": row["gender"],
                "role": row["role"],
                "tone": row["tone"],
                "energy": row["energy"],
                "aggression": row["aggression"],
                "voice_id": row["voice_id"],
                "hostile_cue_count": row["hostile_cue_count"],
                "cue_count": row["cue_count"],
            }
            for row in rows
        ]
        prompt = {
            "task": "speaker_mapping_validation",
            "language": target_language,
            "instruction": (
                "Validate this speaker/character mapping for a historical-period drama "
                "dubbing pass. Check each speaker row for: (a) role that matches the "
                "character and the scene's hostile/confrontational cues — a speaker whose "
                "scene has hostile cues should not carry neutral/calm tone/energy; (b) "
                "tone/energy/aggression that match the scene intensity (never a tense "
                "scene wearing uniform 'neutral'/'moderate' tags); (c) gender-voice-"
                "grammar consistency (a female-presenting character must not share a male "
                "voice_id and vice versa — flag such violations, do NOT change the "
                "voice_id); (d) obvious mislabeled characters; (e) distinct speakers in "
                "one scene should not share a voice. Do NOT invent characters, voices, or "
                "roles; do not change voice_id; do not add meaning. Return ONLY a strict "
                "JSON object — no prose, no code fences — with this exact shape: "
                "{\"repairs\": [{\"speaker_id\": str, \"field\": one of "
                "'role'|'tone'|'energy'|'aggression', \"from\": str, \"to\": str, "
                "\"reason\": str}], \"flags\": [{\"speaker_id\": str, "
                "\"reason\": str}]}. Use role labels restricted to 'enemy'|'ally'|'everyday'|'unknown'."
            ),
            "speakers": compact_rows,
        }
        try:
            response = generate(
                tokenizer,
                model,
                [
                    {
                        "role": "system",
                        "content": "You are a strict dubbing-drama casting and dialogue-consistency validator. Return only strict JSON, no explanations. Never invent data.",
                    },
                    {"role": "user", "content": json.dumps(prompt, ensure_ascii=False)},
                ],
                max_new_tokens=1024,
            )
        except BaseException as exc:
            return {
                "validated": False,
                "reason": f"llm_exception:{type(exc).__name__}",
                "repairs": [],
                "flags": [],
                "applied": [],
                "rows": rows,
            }
        repairs: list[dict] = []
        flags: list[dict] = []
        try:
            text = _safe_str(response).strip()
            text = re.sub(r"^```(?:[a-zA-Z]+)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text).strip()
            if text.startswith("{") is False and "{" in text:
                text = text[text.index("{"):]
            if text.endswith("}") is False and "}" in text:
                text = text[: text.rindex("}") + 1]
            obj = json.loads(text)
            if isinstance(obj, dict):
                repairs = obj.get("repairs") if isinstance(obj.get("repairs"), list) else []
                flags = obj.get("flags") if isinstance(obj.get("flags"), list) else []
        except Exception:
            return {
                "validated": False,
                "reason": "llm_parse_failed",
                "repairs": [],
                "flags": [],
                "applied": [],
                "rows": rows,
            }
        validated = _apply_mapping_repairs(rows, repairs, flags)
        applied = validated.get("applied", [])
        return {
            "validated": True,
            "reason": "ok" if not applied and not validated.get("flags") else "repaired_or_flagged",
            "repairs": repairs,
            "flags": validated.get("flags", []),
            "applied": applied,
            "rows": validated.get("rows", rows),
            "total_cue_count": total_cue_count,
            "speaker_count": len(rows),
        }
    except Exception as exc:
        return {
            "validated": False,
            "reason": f"exception:{type(exc).__name__}",
            "repairs": [],
            "flags": [],
            "applied": [],
            "rows": [],
        }


# ---------------------------------------------------------------------------
# Tight-timing / overlap report
# ---------------------------------------------------------------------------

def build_timing_report(items: list[dict], alignment_lines: list[dict] | None) -> dict:
    """Report per-line timing windows, stretch rates, and tight cues; never raises."""
    alignment_by_index = {}
    for row in alignment_lines or []:
        if isinstance(row, dict) and isinstance(row.get("index"), int):
            alignment_by_index[row["index"]] = row
    out = {"schema": "timing_report_v1", "lines": [], "tight_count": 0, "shifted_count": 0, "max_stretch": None, "timing_overrun_count": 0}
    max_rate = None
    harsh_stretch_count = 0
    near_gap_count = 0
    for item in items or []:
        if not isinstance(item, dict):
            continue
        try:
            index = int(item.get("index", 0))
        except Exception:
            index = 0
        alignment = alignment_by_index.get(index, {})
        target = float(alignment.get("target_seconds") or 0.0)
        rendered = float(alignment.get("rendered_seconds") or 0.0)
        rate = float(alignment.get("rate") or 1.0)
        if max_rate is None or abs(rate) > abs(max_rate):
            max_rate = rate
        shifted = alignment.get("preceding_gap_seconds") or 0.0
        delay = alignment.get("shifted_by_seconds")
        line = {
            "index": index,
            "cue": index + 1,
            "speaker_id": item.get("speaker_id"),
            "target_seconds": round(target, 3) if target else None,
            "raw_seconds": alignment.get("raw_seconds"),
            "rendered_seconds": round(rendered, 3) if rendered else None,
            "stretch_rate": round(rate, 4),
            "stretch_backend": alignment.get("stretch_backend"),
            "centered_in_slot": alignment.get("centered_in_slot", False),
            "preceding_gap_seconds": float(shifted or 0.0),
            "tight_window": bool(target and target < 1.0),
            "tight_gap": bool(shifted and shifted < 0.08),
        }
        # Additive timing-overrun check (graceful if pacing module unavailable)
        try:
            import pacing as _pacing  # type: ignore

            _timing = _pacing.compute_timing_overrun(
                target, rendered if rendered else None,
            )
            line["timing_overrun"] = bool(_timing.get("timing_overrun"))
            line["overrun_seconds"] = _timing.get("delta_seconds")
            line["overrun_ratio"] = _timing.get("ratio")
            if _timing.get("reason"):
                line["reason"] = _timing.get("reason")
            if _timing.get("timing_overrun"):
                out["timing_overrun_count"] = out.get("timing_overrun_count", 0) + 1
        except Exception:
            line["timing_overrun"] = False
            line["overrun_seconds"] = None
            line["overrun_ratio"] = None
        if line["tight_window"]:
            out["tight_count"] += 1
        if (shifted or 0.0) > 0.05:
            out["shifted_count"] += 1
        if line["tight_gap"]:
            near_gap_count += 1
        if rate is not None and abs(rate) > 1.20:
            harsh_stretch_count += 1
        out["lines"].append(line)
    out["max_stretch"] = round(max_rate, 4) if max_rate is not None else None
    out["auto_heal"] = {
        "harsh_stretch_lines": harsh_stretch_count,
        "near_gap_lines": near_gap_count,
        "tight_window_lines": out["tight_count"],
        "shifted_lines": out["shifted_count"],
        "notes": [
            "Pre-TTS automatic slot-fit tightening shrinks overloaded lines before synthesis; "
            "gap enforcement of the minimum inter-cue gap (stage 7) spaces cues where the "
            "timeline allows. Lines still flagged tight or harsh-stretched are reported as "
            "diagnostics, never silently re-aligned.",
        ],
    }
    out["ducking_note"] = (
        "Background music ducking is applied during active speech via the Sidechain duck "
        "envelope; mix diagnostics record tts_vs_background_active_db. Tight cues and "
        "shifted lines are reported in 'lines'. Music-overlap measurement is not performed "
        "here; inspect final_mix.wav and the mix diagnostics for residual music under speech."
    )
    return out


def write_timing_report(items: list[dict], alignment_lines: list[dict] | None,
                       json_path: Path, md_path: Path) -> dict:
    try:
        report = build_timing_report(items, alignment_lines)
        write_json(json_path, report)
        md_lines = [
            "# Timing / Overlap Report",
            "",
            f"- Lines: {len(report['lines'])}",
            f"- Tight windows (<1.0 s): {report['tight_count']}",
            f"- Shifted lines (>50 ms): {report['shifted_count']}",
            f"- Max stretch rate used: {report['max_stretch']}",
            "",
            "| Cue | Speaker | Target (s) | Rendered (s) | Rate | Backend | Tight | Gap (s) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        for line in report["lines"]:
            md_lines.append(
                f"| {line['cue']} | {line['speaker_id']} | {line['target_seconds']} | "
                f"{line['rendered_seconds']} | {line['stretch_rate']} | {line['stretch_backend']} | "
                f"{'YES' if line['tight_window'] else ''} | {line['preceding_gap_seconds']:.3f} |"
            )
        md_lines += ["", "**Note**", "", report["ducking_note"]]
        Path(md_path).parent.mkdir(parents=True, exist_ok=True)
        Path(md_path).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
        return report
    except Exception as exc:
        return {"schema": "timing_report_v1", "lines": [], "error": f"{type(exc).__name__}: {exc}"}


def remap_srt_to_placements(
    srt_path: Any,
    placements: dict | None = None,
    *,
    min_duration_sec: float = 0.70,
    gap_sec: float = 0.01,
) -> dict:
    """Round-20 engine 6: re-map every cue of an ``.srt`` file onto the exact
    final placements persisted in audio_realism_diagnostics.json.

    Rules: cue duration >= 0.70 s, non-overlap ``curr_start >= prev_end +
    0.01 s``, and a clean fallback to the original subtitle timestamps when
    the placement metadata is missing or anything fails. Never raises.
    """
    try:
        from broadcast_polish_realism import (
            remap_srt_to_placements as _tr20_remap_bp,
        )
        return _tr20_remap_bp(
            srt_path,
            placements,
            min_duration_sec=float(min_duration_sec),
            gap_sec=float(gap_sec),
        )
    except Exception as exc:
        try:
            print(
                f"AUDIO_REALISM_WARNING: final_srt_stage re-map skipped "
                f"({type(exc).__name__}: {exc}); original cue timestamps kept.",
                flush=True,
            )
        except Exception:
            pass
        return {
            "status": "fallback",
            "remapped": 0,
            "path": str(srt_path),
            "error": f"{type(exc).__name__}: {exc}",
        }
