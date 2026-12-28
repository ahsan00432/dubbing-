"""Per-episode review summary: segments, reviews, voice locks, overruns.

Deterministic, never raises, stdlib-only at import time. Consumes the pipeline's
existing artifacts (timing report, joint diarization output, voice map,
speaker mapping) and writes a concise ``episode_review_summary.json`` — the
only honest place to tally these numbers, so nothing is fabricated.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

SCHEMA = "episode_review_summary_v1"


def _safe_str(value: Any, default: str = "") -> str:
    try:
        result = "" if value is None else str(value)
        return result.strip() or default
    except Exception:
        return default


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except Exception:
        return default


def _load_json_safe(path: Any) -> dict:
    try:
        if path is None:
            return {}
        p = Path(path)
        if not p.is_file():
            return {}
        data = json.loads(p.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _voice_reused_segments(joint_output: dict) -> list[dict]:
    """Segments whose voice was reused (pool exhaustion) — never silent."""
    out: list[dict] = []
    for seg in (joint_output.get("diarized_segments") or []):
        if isinstance(seg, dict) and (seg.get("voice_reused") or seg.get("needs_review")):
            if seg.get("voice_reused"):
                out.append({
                    "segment_id": _safe_str(seg.get("segment_id")),
                    "character_id": _safe_str(seg.get("character_id")),
                    "reason": _safe_str(seg.get("reason")) or "voice_reused",
                })
    return out


def _timing_overrun_segments(timing_report: dict) -> list[dict]:
    out: list[dict] = []
    for line in (timing_report.get("lines") or []):
        if isinstance(line, dict) and line.get("timing_overrun"):
            out.append({
                "segment_id": _safe_str(line.get("index")) or "?",
                "speaker_id": _safe_str(line.get("speaker_id")),
                "delta_seconds": line.get("overrun_seconds"),
                "ratio": line.get("overrun_ratio"),
                "reason": _safe_str(line.get("reason")) or "timing_overrun",
            })
    return out


def _needs_review(joint_output: dict, timing_report: dict) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for seg in (joint_output.get("diarized_segments") or []):
        if not isinstance(seg, dict):
            continue
        sid = _safe_str(seg.get("segment_id")) or "?"
        if seg.get("needs_review"):
            key = f"{sid}:joint"
            if key in seen:
                continue
            seen.add(key)
            reason = _safe_str(seg.get("reason")) or "needs_review (unspecified)"
            out.append({"segment_id": sid, "source": "joint_diarization", "reason": reason})
    for line in (timing_report.get("lines") or []):
        if not isinstance(line, dict):
            continue
        if line.get("timing_overrun"):
            key = f"{_safe_str(line.get('index'), '?')}:timing"
            if key in seen:
                continue
            seen.add(key)
            reason = _safe_str(line.get("reason")) or "timing_overrun"
            out.append({"segment_id": _safe_str(line.get("index"), "?"), "source": "timing_report", "reason": reason})
    return out


def _active_voice_locks(joint_output: dict, voice_map_file: dict) -> dict[str, str]:
    locks: dict[str, str] = {}
    episode_map = joint_output.get("episode_voice_map")
    if isinstance(episode_map, dict):
        for cid, entry in episode_map.items():
            if isinstance(entry, dict) and entry.get("voice_name"):
                locks[_safe_str(cid)] = _safe_str(entry.get("voice_name"))
    if not locks and isinstance(voice_map_file, dict):
        for flat_key in (
            "speaker_or_character_id_to_voice_name",
            "canonical_key_to_voice_name",
        ):
            flat = voice_map_file.get(flat_key)
            if isinstance(flat, dict):
                for label, voice in flat.items():
                    name = _safe_str(voice)
                    if name:
                        locks[_safe_str(label)] = name
                if locks:
                    break
        if not locks:
            # legacy {character_id: voice_name} shapes
            for key, entry in voice_map_file.items():
                if isinstance(entry, dict) and entry.get("voice_name"):
                    locks[_safe_str(key)] = _safe_str(entry.get("voice_name"))
                elif isinstance(entry, str) and entry.strip():
                    locks[_safe_str(key)] = _safe_str(entry)
    return locks


def _overrides_and_fallbacks(joint_output: dict, voice_map_file: dict) -> list[dict]:
    events: list[dict] = []
    episode_map = joint_output.get("episode_voice_map")
    if isinstance(episode_map, dict):
        for cid, entry in episode_map.items():
            if isinstance(entry, dict) and entry.get("voice_reused"):
                events.append({"canonical_id": _safe_str(cid), "action": "voice_reused", "voice_name": _safe_str(entry.get("voice_name"))})
    for seg in (joint_output.get("diarized_segments") or []):
        if isinstance(seg, dict) and seg.get("voice_reused"):
            if not any(e.get("canonical_id") == _safe_str(seg.get("character_id")) and e.get("action") == "voice_reused" for e in events):
                events.append({"canonical_id": _safe_str(seg.get("character_id")), "action": "voice_reused", "voice_name": _safe_str(seg.get("voice_name"))})
    # explicit overrides/fallbacks are recorded by the pipeline diagnostics; if
    # none exist, record none (no fabrication).
    return events


def build_episode_review_summary(
    *,
    timing_report: dict | None = None,
    joint_output: dict | None = None,
    voice_map_file: dict | None = None,
    speaker_mapping: dict | None = None,
    language: str = "ur",
    generated_at: str = "",
) -> dict[str, Any]:
    """Aggregate the review summary. Never raises."""
    try:
        timing = timing_report or {}
        joint = joint_output or {}
        voice_map = voice_map_file or {}
        mapping = speaker_mapping or {}

        total_segments = len(joint.get("diarized_segments") or [])
        if total_segments <= 0:
            total_segments = len(mapping.get("lines") or [])
            if total_segments <= 0:
                total_segments = len(timing.get("lines") or [])

        needs_review_list = _needs_review(joint, timing)
        voice_reused = _voice_reused_segments(joint)
        timing_overruns = _timing_overrun_segments(timing)
        locks = _active_voice_locks(joint, voice_map)
        overrides = _overrides_and_fallbacks(joint, voice_map)

        # needs_review from explicit segments (deduped) + mapping flags
        explicit = sum(1 for seg in (joint.get("diarized_segments") or []) if isinstance(seg, dict) and seg.get("needs_review"))
        mapping_flags = len(mapping.get("duplicate_voice_assignments") or [])

        return {
            "schema": SCHEMA,
            "generated_at": generated_at or "",
            "language": _safe_str(language, "ur"),
            "total_segments": total_segments,
            "needs_review_count": len(needs_review_list),
            "needs_review": needs_review_list,
            "needs_review_explicit_count": explicit,
            "voice_locks": locks,
            "voice_reused_count": len(voice_reused),
            "voice_reused_segments": voice_reused,
            "timing_overrun_count": len(timing_overruns),
            "timing_overruns": timing_overruns,
            "overrides_and_fallbacks": overrides,
            "mapping_voice_notes": mapping_flags,
            "timing_stats": {
                "tight_count": timing.get("tight_count"),
                "shifted_count": timing.get("shifted_count"),
                "max_stretch": timing.get("max_stretch"),
                "auto_heal": timing.get("auto_heal") or {},
            },
        }
    except Exception:
        return {
            "schema": SCHEMA,
            "generated_at": generated_at or "",
            "language": _safe_str(language, "ur"),
            "total_segments": 0,
            "needs_review_count": 0,
            "needs_review": [],
            "voice_locks": {},
            "voice_reused_count": 0,
            "voice_reused_segments": [],
            "timing_overrun_count": 0,
            "timing_overruns": [],
            "overrides_and_fallbacks": [],
            "mapping_voice_notes": 0,
            "timing_stats": {},
        }


def write_episode_review_summary(
    *,
    timing_report: dict | None = None,
    joint_output: dict | None = None,
    voice_map_file: dict | None = None,
    speaker_mapping: dict | None = None,
    language: str = "ur",
    output_path: Any = None,
    generated_at: str = "",
) -> dict[str, Any]:
    """Build + write the summary (best-effort; never raises)."""
    try:
        summary = build_episode_review_summary(
            timing_report=timing_report,
            joint_output=joint_output,
            voice_map_file=voice_map_file,
            speaker_mapping=speaker_mapping,
            language=language,
            generated_at=generated_at,
        )
        if output_path:
            out = Path(output_path)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
    except Exception:
        return {"schema": SCHEMA, "total_segments": 0, "needs_review_count": 0, "needs_review": []}


def load_summary_artifacts(run_root: Any, *, stem: str = "episode") -> dict[str, dict]:
    """Load all available summary artifacts for one run. Never raises."""
    try:
        root = Path(run_root)
        timing_path = root / "timing_report.json"
        joint_path = root / "joint_episode_diarization.json"
        mapping_path = root / "speaker_mapping.json"
        voice_map_path = root / "episode_voice_map.json"
        return {
            "timing_report": _load_json_safe(timing_path),
            "joint_output": _load_json_safe(joint_path),
            "speaker_mapping": _load_json_safe(mapping_path),
            "voice_map_file": _load_json_safe(voice_map_path),
        }
    except Exception:
        return {}
