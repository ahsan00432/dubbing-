"""Episode-level voice locking and non-breaking audio-realism diagnostics.

This module is deliberately dependency-light: it uses only the standard library at
import time. It is shared by Stage 4, Stage 6, Stage 7, and Stage 9 so the same
episode character map, audio-cleanup metrics, and fallback counters survive every
stage. Every public function catches broad exceptions and returns a safe value;
diagnostic writes never abort the dubbing job.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

_LOCK = threading.RLock()
_FALLBACK_VOICE = "Ahana"
_VOICES: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("Ahana", "female", ("hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te")),
    ("Vaidehi", "female", ("hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te")),
    ("Malini", "female", ("hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te")),
    ("Charvi", "female", ("hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te")),
    ("Jahnavi", "female", ("hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "ta", "te")),
    ("Nivedita", "female", ("hi", "en")),
    ("Ishwari", "female", ("hi",)),
    ("Vrinda", "female", ("hi",)),
    ("Tanushree", "female", ("hi", "en")),
    ("Anirban", "male", ("hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te")),
    ("Nakul", "male", ("hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te")),
    ("Vasant", "male", ("hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "ta", "te")),
    ("Siddhant", "male", ("hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te")),
    ("Satvik", "male", ("hi", "en", "bn", "gu", "kn", "ml", "mr", "or", "pa", "ta", "te")),
    ("Abhay", "male", ("hi", "en")),
    ("Ritvik", "male", ("hi",)),
    ("Sreekar", "male", ("hi", "en", "te")),
    ("Shaunak", "male", ("hi", "en")),
    ("Akshat", "male", ("hi", "en")),
)
_UNKNOWN_NAMES = {"", "unknown", "unknown character", "n/a", "na", "none", "speaker"}
_STATE: dict[str, Any] = {
    "run_id": "",
    "root": None,
    "language": "hi",
    "fallback_voice": "",
    "voice_cloning": False,
    "voice_map": {},          # canonical speaker/character key -> voice_name
    "speaker_map": {},         # original speaker id -> voice_name
    "aliases": {},            # original speaker id / alias -> canonical key
    "collisions": [],
    "configured": False,
    "run": {
        "provider": "",
        "tts_provider": "",
        "voice_cloning": False,
        "normalize_text": False,
        "sanitize_dialogue": True,
        "save_raw_output": True,
        "max_stretch": None,
        "min_stretch": None,
        "target_loudness_lufs": -16.0,
        "smoke_or_dry_run": False,
    },
    "lines": {},
    "audio": {},           # per-stage high-pass / limiting / mix diagnostics
    "counters": {
        "profile_fallbacks": 0,
        "voice_assignment_fallbacks": 0,
        "voice_collisions": 0,
        "tts_retries": 0,
        "tts_fallbacks": 0,
        "text_fallbacks": 0,
        "stretch_fallbacks": 0,
        "qa_fallbacks": 0,
        "mix_fallbacks": 0,
        "silent_or_nonfinite_clips": 0,
        "clipped_clips": 0,
        "highpass_applied": 0,
        "highpass_fallbacks": 0,
        "highpass_filter_failures": 0,
        "peak_limited_clips": 0,
        "peak_limit_fallbacks": 0,
        "ducking_fallbacks": 0,
        "loudness_fallbacks": 0,
        "audio_cleanup_fallbacks": 0,
        "per_line_exceptions": 0,
    },
    "warnings": [],
}


def _safe_str(value: Any, default: str = "") -> str:
    try:
        result = "" if value is None else str(value)
        return result.strip() or default
    except Exception:
        return default


def _canonical(value: Any) -> str:
    text = _safe_str(value).casefold()
    text = re.sub(r"\s+", " ", text)
    return text.strip(" \t\r\n:-_")


def supported_voices(language: str = "hi") -> tuple[str, ...]:
    # Languages with no named voices (e.g. ur via Indic Parler) return the empty
    # tuple — never a Hindi-only fallback. The provider is style-prompt based, so
    # there is no named voice to lock.
    code = _safe_str(language, "hi").lower()
    return tuple(name for name, _gender, langs in _VOICES if code in langs)


def _valid_voice(value: Any, language: str = "hi") -> str:
    candidate = _safe_str(value)
    return candidate if candidate in supported_voices(language) else ""


def _safe_fallback(language: str, default_voice: Any = None) -> str:
    voices = supported_voices(language)
    candidate = _valid_voice(default_voice, language)
    if candidate:
        return candidate
    if not voices:
        return ""
    return _FALLBACK_VOICE if _FALLBACK_VOICE in voices else voices[0]


def _profile_gender(profile: Any) -> str:
    if not isinstance(profile, dict):
        return ""
    for key in ("gender_presentation", "detected_gender", "gender"):
        value = _canonical(profile.get(key))
        if "female" in value or "woman" in value or "girl" in value:
            return "female"
        if "male" in value or "man" in value or "boy" in value:
            return "male"
    return ""


def _profile_identity(profile: Any) -> str:
    if not isinstance(profile, dict):
        return ""
    for key in ("voice_identity", "canonical_name", "display_name", "character_name"):
        value = _canonical(profile.get(key))
        if value and value not in _UNKNOWN_NAMES and not re.fullmatch(r"(?:speaker|spk|character)[\s_-]*\d+", value):
            return f"character:{value}"
    return ""


def _identity_keys(speaker_id: Any, profile: Any = None) -> list[str]:
    speaker = _safe_str(speaker_id, "spk1") or "spk1"
    keys = [f"speaker:{_canonical(speaker) or 'spk1'}"]
    identity = _profile_identity(profile)
    if identity:
        keys.append(identity)
    if isinstance(profile, dict):
        for alias in profile.get("aliases", []) or []:
            canonical_alias = _canonical(alias)
            if canonical_alias and canonical_alias not in _UNKNOWN_NAMES:
                keys.append(f"character:{canonical_alias}")
    # Preserve order while removing duplicates.
    return list(dict.fromkeys(keys))


def configure(
    run_root: str | Path | None = None,
    *,
    run_id: str = "",
    language: str = "hi",
    default_voice: str = _FALLBACK_VOICE,
    reset: bool = False,
) -> Path:
    """Load or create the episode voice-map artifact under the run root."""
    with _LOCK:
        try:
            root = Path(run_root) if run_root else Path(os.environ.get("AHSAN_WORK_ROOT") or f"/tmp/ahsan_dub_work/{_safe_str(language, 'hi').lower() or 'hi'}")
            root.mkdir(parents=True, exist_ok=True)
            path = root / "episode_voice_map.json"
            _STATE["root"] = root
            _STATE["run_id"] = _safe_str(run_id, _STATE["run_id"])
            _STATE["language"] = _safe_str(language, "hi").lower() or "hi"
            _STATE["fallback_voice"] = _safe_fallback(_STATE["language"], default_voice)
            _STATE["voice_cloning"] = False
            _STATE["configured"] = True
            if reset:
                _STATE["voice_map"] = {}
                _STATE["audio"] = {}
                _STATE["speaker_map"] = {}
                _STATE["aliases"] = {}
                _STATE["collisions"] = []
            elif path.is_file():
                _load_voice_map(path)
            os.environ["AHSAN_EPISODE_VOICE_MAP"] = str(path)
            _save_voice_map()
            return path
        except Exception as exc:
            warn(f"Could not configure episode voice map: {type(exc).__name__}: {exc}")
            fallback = Path("/tmp") / "episode_voice_map.json"
            _STATE["configured"] = True
            return fallback


def _load_voice_map(path: Path) -> None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return
        voices = supported_voices(_STATE["language"])
        voice_map = raw.get("canonical_key_to_voice_name") or raw.get("voice_map", {})
        speaker_map = (
            raw.get("speaker_or_character_id_to_voice_name")
            or raw.get("speaker_map", {})
        )
        aliases = raw.get("aliases", {})
        empty_pool = not voices
        if isinstance(voice_map, dict):
            _STATE["voice_map"] = {
                str(key): str(value)
                # Empty pool (ur): keep frozen locks regardless of pool membership;
                # otherwise only in-pool voices are loadable.
                for key, value in voice_map.items()
                if empty_pool or str(value) in voices
            }
        if isinstance(speaker_map, dict):
            _STATE["speaker_map"] = {
                str(key): str(value)
                for key, value in speaker_map.items()
                if empty_pool or str(value) in voices
            }
        if isinstance(aliases, dict):
            _STATE["aliases"] = {str(key): str(value) for key, value in aliases.items()}
        collisions = raw.get("collisions", [])
        _STATE["collisions"] = list(collisions) if isinstance(collisions, list) else []
    except Exception as exc:
        warn(f"Could not load episode voice map {path}: {type(exc).__name__}: {exc}")


def _save_voice_map() -> None:
    try:
        root = _STATE.get("root")
        if root is None:
            return
        path = Path(root) / "episode_voice_map.json"
        payload = {
            "schema": "episode_voice_map_v1",
            "run_id": _STATE.get("run_id", ""),
            "language": _STATE.get("language", "hi"),
            "voice_cloning": False,
            "fallback_voice": _STATE.get("fallback_voice", _FALLBACK_VOICE),
            "available_voices": list(supported_voices(_STATE.get("language", "hi"))),
            "speaker_or_character_id_to_voice_name": _STATE["speaker_map"],
            "canonical_key_to_voice_name": _STATE["voice_map"],
            "aliases": _STATE["aliases"],
            "collisions": _STATE["collisions"],
            "collision_check": collision_report(),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(path)
    except Exception as exc:
        warn(f"Could not save episode voice map: {type(exc).__name__}: {exc}")


def voice_for_speaker(
    speaker_id: Any,
    profile: Any = None,
    *,
    overrides: dict[str, Any] | None = None,
    default_voice: str = _FALLBACK_VOICE,
    language: str = "hi",
    auto_cast: bool = True,
) -> str:
    """Return a locked, supported named voice for one speaker/character.

    The same canonical key always returns the same voice for the episode. New
    distinct keys receive an unused voice when one is available; if the pool is
    exhausted, a deterministic reuse is logged as a collision rather than
    raising. Malformed profiles, unknown IDs, and bad overrides fall back to
    ``Ahana`` (or the configured supported fallback).
    """
    with _LOCK:
        try:
            if not _STATE["configured"]:
                configure(language=language, default_voice=default_voice)
            lang = _safe_str(language, _STATE["language"]).lower() or "hi"
            fallback = _safe_fallback(lang, default_voice)
            speaker = _safe_str(speaker_id, "spk1") or "spk1"
            keys = _identity_keys(speaker, profile)
            primary = keys[0]
            if isinstance(overrides, dict):
                for key in (speaker, _canonical(speaker), *(key.split(":", 1)[-1] for key in keys)):
                    override = _valid_voice(overrides.get(key), lang) or _valid_voice(
                        overrides.get(_canonical(key)), lang
                    )
                    if override:
                        _lock_voice(speaker, keys, override, lang)
                        return override
            for key in keys:
                existing = _valid_voice(_STATE["voice_map"].get(key), lang)
                if existing:
                    _lock_voice(speaker, keys, existing, lang)
                    return existing
            existing_speaker = _valid_voice(_STATE["speaker_map"].get(speaker), lang)
            if existing_speaker:
                _lock_voice(speaker, keys, existing_speaker, lang)
                return existing_speaker
            if not auto_cast:
                _lock_voice(speaker, keys, fallback, lang)
                return fallback
            gender = _profile_gender(profile)
            voices = [
                name for name, voice_gender, langs in _VOICES
                if lang in langs and (not gender or voice_gender == gender)
            ] or list(supported_voices(lang))
            used_values = list(_STATE["voice_map"].values()) + list(_STATE["speaker_map"].values())
            used = set(used_values)
            unused = [voice for voice in voices if voice not in used]
            candidates = unused or voices
            if not candidates:
                # Language with no named voice pool (e.g. ur via indic_parler):
                # no honest named voice exists — record the honest fallback.
                _lock_voice(speaker, keys, fallback, lang)
                return fallback
            digest = hashlib.sha256(primary.encode("utf-8")).hexdigest()
            if unused:
                selected = candidates[int(digest[:8], 16) % len(candidates)]
            else:
                # Pool exhausted: reuse the least-used voice (deterministic
                # tie-break) instead of piling every overflow character onto
                # one repeatedly hashed voice. Still logged as a collision.
                _counts = {voice: used_values.count(voice) for voice in voices}
                _min_count = min(_counts.values())
                _least = [voice for voice in voices if _counts[voice] == _min_count]
                selected = _least[int(digest[:8], 16) % len(_least)]
            if not unused:
                collision = {
                    "speaker_id": speaker,
                    "voice_name": selected,
                    "reason": "available_voice_pool_exhausted",
                    "action": "deterministic_reuse_with_warning",
                }
                _STATE["collisions"].append(collision)
                _STATE["counters"]["voice_collisions"] += 1
                warn(
                    f"Speaker {speaker!r} exceeded the {len(voices)} available "
                    f"{lang} voice(s); reusing {selected!r} deterministically."
                )
            _lock_voice(speaker, keys, selected, lang)
            return selected
        except Exception as exc:
            _STATE["counters"]["voice_assignment_fallbacks"] += 1
            warn(f"Voice assignment failed; using safe fallback: {type(exc).__name__}: {exc}")
            return _safe_fallback(language, default_voice)


def _lock_voice(speaker: str, keys: list[str], voice: str, language: str) -> None:
    # An empty voice is honest (no named voice for this language); do NOT
    # "fix" it into a fallback voice.
    _primary = next(
        (key for key in keys if key.startswith("character:")), keys[0] if keys else f"speaker:{speaker}"
    )
    if not _safe_str(voice):
        _STATE["speaker_map"][speaker] = ""
        for key in keys:
            _STATE["voice_map"][key] = ""
            _STATE["aliases"][key] = _primary
        _save_voice_map()
        return
    voice = _valid_voice(voice, language) or _safe_fallback(language)
    _STATE["speaker_map"][speaker] = voice
    for key in keys:
        _STATE["voice_map"][key] = voice
        _STATE["aliases"][key] = _primary
    _save_voice_map()


def set_speaker_voice(speaker_id: Any, voice_name: Any, profile: Any = None, language: str = "hi") -> str:
    """Explicitly lock an externally chosen voice after validation."""
    with _LOCK:
        try:
            selected = _valid_voice(voice_name, language) or _safe_fallback(language)
            _lock_voice(_safe_str(speaker_id, "spk1") or "spk1", _identity_keys(speaker_id, profile), selected, language)
            return selected
        except Exception as exc:
            warn(f"Could not lock speaker voice: {type(exc).__name__}: {exc}")
            return _safe_fallback(language)


def collision_report() -> dict[str, Any]:
    try:
        # Canonical-aware: the same voice for two diarization labels of ONE
        # character (split speaker ids sharing a character: lock) is correct
        # continuity, not a collision. A collision is one voice shared by
        # two distinct character identities. Empty voices (no named pool for
        # the language) are honest assignments, never collisions.
        aliases = _STATE.get("aliases", {}) if isinstance(_STATE.get("aliases", {}), dict) else {}

        def _identity_for_speaker(speaker: str) -> str:
            skey = f"speaker:{_canonical(speaker)}"
            primary = _safe_str(aliases.get(skey))
            if primary.startswith("character:"):
                return primary
            for _k, _v in aliases.items():
                if _safe_str(_v) == skey and _safe_str(_k).startswith("character:"):
                    return _safe_str(_k)
            return skey

        by_voice: dict[str, dict[str, list[str]]] = {}
        for speaker, voice in _STATE["speaker_map"].items():
            if not _safe_str(voice):
                continue
            by_voice.setdefault(voice, {}).setdefault(
                _identity_for_speaker(str(speaker)), []
            ).append(str(speaker))
        duplicates = {
            voice: sorted({spk for lst in ident_map.values() for spk in lst})
            for voice, ident_map in by_voice.items()
            if len(ident_map) > 1
        }
        return {
            "distinct_speakers": len(_STATE["speaker_map"]),
            "distinct_voices_used": len({_safe_str(v) for v in _STATE["speaker_map"].values() if _safe_str(v)}),
            "available_voices": len(supported_voices(_STATE["language"])),
            "duplicate_voice_assignments": duplicates,
            "collision_count": len(duplicates) + len(_STATE["collisions"]),
            "logged_collisions": list(_STATE["collisions"]),
            "passed": not duplicates and not _STATE["collisions"],
        }
    except Exception as exc:
        return {"passed": False, "error": f"{type(exc).__name__}: {exc}"}


def voice_map_snapshot() -> dict[str, Any]:
    with _LOCK:
        return {
            "run_id": _STATE.get("run_id", ""),
            "language": _STATE.get("language", "hi"),
            "voice_cloning": False,
            "speaker_or_character_id_to_voice_name": deepcopy(_STATE["speaker_map"]),
            "canonical_key_to_voice_name": deepcopy(_STATE["voice_map"]),
            "aliases": deepcopy(_STATE["aliases"]),
            "collision_check": collision_report(),
        }


def configure_run(**fields: Any) -> None:
    try:
        _STATE["run"].update({key: value for key, value in fields.items() if value is not None})
        _STATE["run"]["voice_cloning"] = False
    except Exception as exc:
        warn(f"Could not update run diagnostics: {type(exc).__name__}: {exc}")


def bump(key: str, amount: int = 1) -> None:
    try:
        with _LOCK:
            _STATE["counters"][key] = int(_STATE["counters"].get(key, 0)) + int(amount)
    except Exception:
        pass


def record_audio(stage: str, **fields: Any) -> dict[str, Any]:
    """Merge JSON-safe per-stage audio-cleanup diagnostics; never raises."""
    try:
        key = _safe_str(stage, "unknown")
        clean: dict[str, Any] = {}
        for name, value in fields.items():
            try:
                json.dumps(value)
            except (TypeError, ValueError):
                value = str(value)
            clean[str(name)] = value
        with _LOCK:
            bucket = _STATE["audio"].setdefault(key, {"events": []})
            event = {
                "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                **clean,
            }
            events = bucket.setdefault("events", [])
            if len(events) < 100:
                events.append(event)
            bucket.update(clean)
            bucket["last_updated"] = event["time"]
            return deepcopy(bucket)
    except Exception as exc:
        warn(f"Could not record audio diagnostics for {stage}: {type(exc).__name__}: {exc}")
        return {}


def _audio_cleanup_summary(audio: dict[str, Any]) -> dict[str, Any]:
    """Compact console view of before/after mix and cleanup metrics."""
    summary: dict[str, Any] = {}
    try:
        for stage, data in (audio or {}).items():
            if not isinstance(data, dict):
                continue
            keys = (
                "status",
                "fallback_used",
                "highpass_hz",
                "highpass_status",
                "limiter_status",
                "loudnorm_status",
                "target_loudness_lufs",
                "measured_loudness",
                "before_peak",
                "after_peak",
                "before_rms",
                "after_rms",
                "tts_vs_background_rms_db",
                "tts_vs_background_active_db",
                "clipped",
                "silent",
                "voice_cloning",
            )
            summary[str(stage)] = {
                key: data.get(key) for key in keys if key in data
            }
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
    return summary


def warn(message: str) -> None:
    try:
        text = _safe_str(message, "unknown warning")
        with _LOCK:
            if len(_STATE["warnings"]) < 200:
                _STATE["warnings"].append(text)
        print(f"AUDIO_REALISM_WARNING: {text}", flush=True)
    except Exception:
        pass


def record(index: Any, **fields: Any) -> None:
    """Merge one line's diagnostics; never raises on unusual values."""
    try:
        key = str(int(index))
    except Exception:
        key = _safe_str(index, "unknown")
    try:
        with _LOCK:
            row = _STATE["lines"].setdefault(key, {"index": key})
            for name, value in fields.items():
                if value is None:
                    continue
                try:
                    json.dumps(value)
                except (TypeError, ValueError):
                    value = str(value)
                row[name] = value
            if "raw_seconds" in row and "final_seconds" in row:
                try:
                    raw = float(row["raw_seconds"])
                    final = float(row["final_seconds"])
                    row["raw_to_final_ratio"] = round(final / raw, 4) if raw > 0 else None
                except Exception:
                    row["raw_to_final_ratio"] = None
            if "raw_text" in row and "prepared_text" in row:
                row["sanitizer_changed"] = str(row["raw_text"]) != str(row["prepared_text"])
    except Exception as exc:
        warn(f"Could not record diagnostics for line {key}: {type(exc).__name__}: {exc}")


def _line_summary(lines: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute a compact, JSON-safe per-line diagnostic summary."""
    try:
        durations_raw: list[float] = []
        durations_final: list[float] = []
        stretch_ratios: list[float] = []
        stretch_backends: set[str] = set()
        sanitizer_diffs: list[dict[str, Any]] = []
        active_speakers: set[str] = set()
        silent_or_nonfinite: list[dict[str, Any]] = []
        fallback_lines: list[Any] = []
        clipped_checks: list[dict[str, Any]] = []
        for row in lines:
            for key, bucket in (("raw_seconds", durations_raw), ("final_seconds", durations_final)):
                try:
                    value = float(row.get(key, 0.0))
                    if math.isfinite(value) and value > 0:
                        bucket.append(value)
                except Exception:
                    pass
            for key in ("effective_stretch_ratio", "raw_to_final_ratio"):
                try:
                    value = float(row.get(key, 0.0))
                    if math.isfinite(value) and value > 0:
                        stretch_ratios.append(value)
                except Exception:
                    pass
            backend = row.get("stretch_backend")
            if backend:
                stretch_backends.add(str(backend))
            if row.get("sanitizer_changed") or (
                "raw_text" in row and "prepared_text" in row
                and str(row.get("raw_text", "")) != str(row.get("prepared_text", ""))
            ):
                sanitizer_diffs.append({
                    "index": row.get("index"),
                    "raw_text": str(row.get("raw_text", ""))[:160],
                    "prepared_text": str(row.get("prepared_text", ""))[:160],
                    "chunk_raw": str(row.get("maya2_chunk_text_raw", ""))[:160],
                    "chunk_prepared": str(row.get("maya2_chunk_text_prepared", ""))[:160],
                })
            speaker = row.get("speaker_id")
            if speaker:
                active_speakers.add(str(speaker))
            for check_key in ("clip_check", "alignment_clip_check"):
                check = row.get(check_key)
                if not isinstance(check, dict):
                    continue
                if check.get("silent") or not check.get("finite", True):
                    silent_or_nonfinite.append({"index": row.get("index"), "check": check})
                if check.get("clipped"):
                    clipped_checks.append({"index": row.get("index"), "check": check})
            if row.get("fallback_used"):
                fallback_lines.append(row.get("index"))
        return {
            "raw_duration_seconds": round(sum(durations_raw), 3),
            "final_duration_seconds": round(sum(durations_final), 3),
            "duration_samples": len(durations_final),
            "stretch_ratio_min": round(min(stretch_ratios), 4) if stretch_ratios else None,
            "stretch_ratio_max": round(max(stretch_ratios), 4) if stretch_ratios else None,
            "stretch_backends": sorted(stretch_backends),
            "sanitizer_diff_count": len(sanitizer_diffs),
            "sanitizer_diffs": sanitizer_diffs[:25],
            "active_speaker_to_voice": {
                str(speaker): str(row.get("voice_name", ""))
                for row in lines
                for speaker in [row.get("speaker_id")]
                if speaker
            },
            "style_directive_lines": sum(1 for row in lines if row.get("tts_style_directive")),
            "hostile_style_lines": sum(1 for row in lines if row.get("tts_style_context") and isinstance(row.get("tts_style_context"), dict) and row.get("tts_style_context").get("hostile")),
            "style_directives": [
                {"index": row.get("index"), "directive": str(row.get("tts_style_directive", ""))[:200]}
                for row in lines
                if row.get("tts_style_directive")
            ][:25],
            "silent_or_nonfinite_clip_checks": silent_or_nonfinite[:50],
            "silent_or_nonfinite_clip_count": len(silent_or_nonfinite),
            "clipped_clip_checks": clipped_checks[:50],
            "clipped_clip_count": len(clipped_checks),
            "fallback_line_indexes": fallback_lines[:50],
        }
    except Exception as exc:
        return {"summary_error": f"{type(exc).__name__}: {exc}"}


def snapshot() -> dict[str, Any]:
    with _LOCK:
        try:
            lines = [_STATE["lines"][key] for key in sorted(_STATE["lines"], key=lambda value: (len(value), value))]
            return {
                "schema": "audio_realism_diagnostics_v1",
                "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "run": deepcopy(_STATE["run"]),
                "episode_voice_map": voice_map_snapshot(),
                "counters": deepcopy(_STATE["counters"]),
                "audio_cleanup": deepcopy(_STATE["audio"]),
                "warnings": list(_STATE["warnings"]),
                "lines": lines,
                "line_count": len(lines),
                "summary": _line_summary(lines),
            }
        except Exception as exc:
            return {
                "schema": "audio_realism_diagnostics_v1",
                "error": f"{type(exc).__name__}: {exc}",
                "voice_cloning": False,
            }


def write_report(path: str | Path, *, print_summary: bool = True) -> Path | None:
    """Write diagnostics and, for smoke/dry runs, a concise console summary."""
    try:
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        report = snapshot()
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(destination)
        if print_summary:
            run = report.get("run", {})
            voice_map = report.get("episode_voice_map", {})
            collision = voice_map.get("collision_check", {})
            counters = report.get("counters", {})
            print(
                "AUDIO_REALISM_SUMMARY "
                + json.dumps(
                    {
                        "report": str(destination),
                        "smoke_or_dry_run": bool(run.get("smoke_or_dry_run")),
                        "voice_cloning": False,
                        "provider": run.get("tts_provider", run.get("provider", "")),
                        "speaker_to_voice": voice_map.get("speaker_or_character_id_to_voice_name", {}),
                        "voice_collision_check": collision,
                        "active_speaker_to_voice": report.get("summary", {}).get("active_speaker_to_voice", {}),
                        "lines": report.get("line_count", 0),
                        "raw_final_durations": {
                            "raw_seconds": report.get("summary", {}).get("raw_duration_seconds"),
                            "final_seconds": report.get("summary", {}).get("final_duration_seconds"),
                        },
                        "stretch_ratios": {
                            "min": report.get("summary", {}).get("stretch_ratio_min"),
                            "max": report.get("summary", {}).get("stretch_ratio_max"),
                            "backends": report.get("summary", {}).get("stretch_backends", []),
                        },
                        "sanitizer_diff_count": report.get("summary", {}).get("sanitizer_diff_count", 0),
                        "sanitizer_diffs": report.get("summary", {}).get("sanitizer_diffs", [])[:5],
                        "silent_or_nonfinite_clip_count": report.get("summary", {}).get("silent_or_nonfinite_clip_count", 0),
                        "clipped_clip_count": report.get("summary", {}).get("clipped_clip_count", 0),
                        "audio_cleanup": _audio_cleanup_summary(report.get("audio_cleanup", {})),
                        "counters": counters,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                    default=str,
                ),
                flush=True,
            )
        return destination
    except Exception as exc:
        print(f"AUDIO_REALISM_WARNING: Could not write diagnostics: {type(exc).__name__}: {exc}", flush=True)
        return None


def audio_check(samples: Any, sample_rate: Any, label: str = "clip") -> dict[str, Any]:
    """Return finite/silence/peak/rms/duration flags without raising."""
    try:
        import numpy as np

        array = np.asarray(samples, dtype=np.float32)
        rate = int(sample_rate)
        finite = bool(array.size and np.isfinite(array).all())
        if not finite:
            array = np.nan_to_num(array, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
        peak = float(np.max(np.abs(array))) if array.size else 0.0
        rms = float(np.sqrt(np.mean(np.square(array, dtype=np.float64)))) if array.size else 0.0
        duration = float(array.shape[0] / rate) if rate > 0 and array.ndim >= 1 else 0.0
        silent = bool(array.size == 0 or peak < 1e-5 or rms < 1e-7)
        peak_dbfs = 20.0 * math.log10(max(peak, 1e-8))
        rms_dbfs = 20.0 * math.log10(max(rms, 1e-8))
        clipped = bool(peak >= 0.999)
        result = {
            "label": label,
            "sample_rate": rate,
            "shape": list(array.shape),
            "duration_seconds": round(duration, 4),
            "finite": finite,
            "silent": silent,
            "peak": round(peak, 6),
            "rms": round(rms, 8),
            "peak_dbfs": round(peak_dbfs, 2),
            "rms_dbfs": round(rms_dbfs, 2),
            "clipped": clipped,
        }
        if silent or not finite:
            bump("silent_or_nonfinite_clips")
        if clipped:
            bump("clipped_clips")
        return result
    except Exception as exc:
        return {
            "label": label,
            "finite": False,
            "silent": True,
            "clipped": False,
            "peak_dbfs": -160.0,
            "rms_dbfs": -160.0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def voice_gender(voice_name: Any) -> str:
    """Return 'female'/'male'/'' for a supported named voice; never raises."""
    try:
        candidate = _safe_str(voice_name)
        if not candidate:
            return ""
        for name, gender, _langs in _VOICES:
            if name == candidate:
                return gender
    except Exception:
        pass
    return ""
