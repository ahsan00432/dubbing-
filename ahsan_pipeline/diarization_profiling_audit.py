"""Diarization profiling audit (video / joint AV diagnostics).

Writes a JSON report next to episode_voice_map.json summarizing the audio-visual
diarization runs, per-speaker dialogue stats, emotion-tag usage, translation
status, and Maya2 clone settings observed during the run. Additive output:
every failure is logged and never breaks the pipeline.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "AUDIT_SCHEMA_VERSION",
    "build_audit",
    "write_audit",
]


AUDIT_SCHEMA_VERSION = 1


def _jsonable(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return _jsonable(value.item())
    except Exception:
        pass
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value][:200]
    if isinstance(value, float):
        return value if math.isfinite(value) else 0.0
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def _diag_summary(diag: Any) -> dict:
    """Keep only small, JSON-safe fields from a visual/joint diag structure."""
    try:
        if not isinstance(diag, dict):
            return {"status": "unavailable"}
        keep = {}
        for key in (
            "status",
            "method",
            "segments",
            "speakers",
            "speaker_count",
            "frames_scored",
            "events",
            "warning",
        ):
            if key in diag:
                keep[key] = _jsonable(diag[key])
        keep.setdefault("status", "present")
        return keep
    except Exception:
        return {"status": "unavailable"}


def build_audit(
    translated: list[dict] | None,
    visual_diag: Any = None,
    joint_diag: Any = None,
) -> dict:
    """Build the audit structure (pure; never raises)."""
    try:
        rows = [row for row in (translated or []) if isinstance(row, dict)]

        per_speaker: dict[str, dict] = {}
        emotion_histogram: dict[str, int] = {}
        translation_status: dict[str, int] = {}
        clone_settings_seen = 0
        cleanups: dict[str, int] = {}

        for row in rows:
            speaker = str(row.get("speaker_id") or "spk1")
            entry = per_speaker.setdefault(
                speaker,
                {"line_count": 0, "total_speech_sec": 0.0, "chars": 0},
            )
            entry["line_count"] += 1
            try:
                entry["total_speech_sec"] += max(
                    0.0,
                    float(row.get("end", 0.0)) - float(row.get("start", 0.0)),
                )
            except (TypeError, ValueError):
                pass
            entry["chars"] += len(str(row.get("translation") or ""))

            emotion = str(row.get("segment_emotion") or "").strip()
            if emotion:
                emotion_histogram[emotion] = emotion_histogram.get(emotion, 0) + 1

            cleanup = row.get("translation_cleanup")
            if isinstance(cleanup, dict):
                status = str(cleanup.get("status") or "unknown")
                cleanups[status] = cleanups.get(status, 0) + 1
            elif row.get("translation"):
                translation_status["translated"] = (
                    translation_status.get("translated", 0) + 1
                )
            else:
                translation_status["missing"] = (
                    translation_status.get("missing", 0) + 1
                )

            if isinstance(row.get("maya2_clone_settings"), dict):
                clone_settings_seen += 1

        for entry in per_speaker.values():
            entry["total_speech_sec"] = round(float(entry["total_speech_sec"]), 3)

        counters: dict[str, Any] = {}
        try:
            import audio_realism

            raw = getattr(audio_realism, "snapshot", None)
            counters = _jsonable(raw() if callable(raw) else {}) or {}
        except Exception:
            counters = {}

        return _jsonable(
            {
                "schema_version": AUDIT_SCHEMA_VERSION,
                "generated_at": datetime.now(timezone.utc).isoformat(),
                "line_count": len(rows),
                "per_speaker": per_speaker,
                "emotion_histogram": emotion_histogram,
                "translation_status": translation_status,
                "translation_cleanup_status": cleanups,
                "maya2_clone_settings_lines": clone_settings_seen,
                "visual_diagram": _diag_summary(visual_diag),
                "joint_diagram": _diag_summary(joint_diag),
                "audio_realism_counters": counters,
            }
        )
    except Exception as exc:
        return {
            "schema_version": AUDIT_SCHEMA_VERSION,
            "status": f"build_failed:{type(exc).__name__}",
        }


def write_audit(
    translated: list[dict] | None,
    path: str | Path,
    visual_diag: Any = None,
    joint_diag: Any = None,
) -> dict:
    """Atomically write the audit JSON. Returns the audit (never raises)."""
    try:
        audit = build_audit(translated, visual_diag, joint_diag)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(
            json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, target)
        print(
            f"Diarization profiling audit saved: {target} "
            f"({audit.get('line_count', 0)} lines).",
            flush=True,
        )
        return audit
    except Exception as exc:
        print(
            f"WARNING: diarization profiling audit write failed "
            f"({type(exc).__name__}: {exc}).",
            flush=True,
        )
        return build_audit(translated, visual_diag, joint_diag)
