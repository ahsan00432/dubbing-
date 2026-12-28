"""Conservative multi-cue character discovery (studio upgrade feature).

A speaker becomes a *discovered character* only when independent cues agree:
  1. diarization presence (at least one speaker segment or assigned line), and
  2. a spoken line in the subtitle stream (or a nonverbal vocal cue when
     ENABLE_NONVERBAL_VOCAL_PASSTHROUGH is on), and
  3. a voice profile / reference when one exists (raises confidence, never
     required for discovery).

Discovery never raises: every cue group is computed inside its own guard so a
missing stage artifact degrades confidence instead of failing the run.
"""

from __future__ import annotations

import math
from typing import Any

__all__ = [
    "DISCOVERY_SCHEMA_VERSION",
    "discover_characters",
    "merge_with_registry",
]


DISCOVERY_SCHEMA_VERSION = 1

_CONFIDENCE_WEIGHTS = {
    "diarization": 0.40,
    "spoken_lines": 0.35,
    "profile": 0.15,
    "nonverbal": 0.10,
}


def _jsonable(value: Any) -> Any:
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return value.item()
    except Exception:
        pass
    if isinstance(value, float):
        if not math.isfinite(value):
            return 0.0
        return value
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


def discover_characters(
    *,
    items: list[dict] | None = None,
    segments: list[dict] | None = None,
    profiles: dict | None = None,
    references: dict | None = None,
    allow_nonverbal: bool = True,
) -> list[dict]:
    """Return conservative character candidates with per-cue confidence.

    Each entry: character_id, speaker_label, line_count, total_speech_sec,
    has_profile, has_reference, discovery_cues, confidence, status.
    """
    try:
        items = [row for row in (items or []) if isinstance(row, dict)]
        segments = [row for row in (segments or []) if isinstance(row, dict)]
        profiles = profiles if isinstance(profiles, dict) else {}
        references = references if isinstance(references, dict) else {}

        lines_by_speaker: dict[str, list[dict]] = {}
        for row in items:
            speaker = str(row.get("speaker_id") or "spk1")
            lines_by_speaker.setdefault(speaker, []).append(row)

        segs_by_speaker: dict[str, list[dict]] = {}
        for seg in segments:
            speaker = str(seg.get("speaker") or seg.get("speaker_label") or "")
            if speaker:
                segs_by_speaker.setdefault(speaker, []).append(seg)

        speaker_ids = sorted(
            set(lines_by_speaker) | set(segs_by_speaker) | set(profiles)
        )
        discovered: list[dict] = []
        for speaker_id in speaker_ids:
            cues: list[str] = []
            confidence = 0.0
            speaker_lines = lines_by_speaker.get(speaker_id, [])
            speaker_segs = segs_by_speaker.get(speaker_id, [])

            if speaker_segs or speaker_lines:
                cues.append("diarization")
                confidence += _CONFIDENCE_WEIGHTS["diarization"]

            spoken = [
                row
                for row in speaker_lines
                if str(row.get("translation") or row.get("text") or "").strip()
            ]
            nonverbal = [
                row
                for row in speaker_lines
                if str(row.get("segment_emotion") or "").strip()
                in {"laughs", "sighs", "whispers"}
            ]
            if spoken:
                cues.append("spoken_lines")
                confidence += _CONFIDENCE_WEIGHTS["spoken_lines"]
            elif nonverbal and allow_nonverbal:
                cues.append("nonverbal")
                confidence += _CONFIDENCE_WEIGHTS["nonverbal"]

            profile = profiles.get(speaker_id)
            has_profile = isinstance(profile, dict) and bool(profile)
            if has_profile:
                cues.append("profile")
                confidence += _CONFIDENCE_WEIGHTS["profile"]

            has_reference = isinstance(references.get(speaker_id), dict)
            if has_reference:
                cues.append("reference")

            total_speech = 0.0
            for row in speaker_lines:
                try:
                    total_speech += max(
                        0.0,
                        float(row.get("end", 0.0)) - float(row.get("start", 0.0)),
                    )
                except (TypeError, ValueError):
                    continue

            # Conservative rule: a real character needs diarization AND at
            # least one utterance cue (spoken or nonverbal).
            has_diar = "diarization" in cues
            has_utterance = "spoken_lines" in cues or "nonverbal" in cues
            if has_diar and has_utterance:
                status = "discovered"
            elif has_diar or has_utterance:
                status = "low_confidence"
            else:
                status = "rejected"

            confidence = round(min(1.0, max(0.0, confidence)), 3)
            if status == "rejected":
                confidence = 0.0

            discovered.append(
                _jsonable(
                    {
                        "character_id": speaker_id,
                        "speaker_label": speaker_id,
                        "line_count": len(speaker_lines),
                        "spoken_line_count": len(spoken),
                        "segment_count": len(speaker_segs),
                        "total_speech_sec": round(total_speech, 3),
                        "has_profile": has_profile,
                        "has_reference": has_reference,
                        "discovery_cues": cues,
                        "confidence": confidence,
                        "status": status,
                    }
                )
            )

        discovered.sort(
            key=lambda row: (-float(row.get("confidence", 0.0)), row["character_id"])
        )
        return discovered
    except Exception as exc:  # never raise: discovery is advisory
        try:
            print(
                f"WARNING: character discovery skipped "
                f"({type(exc).__name__}: {exc}).",
                flush=True,
            )
        except Exception:
            pass
        return []


def merge_with_registry(existing: dict, discovered: list[dict]) -> dict:
    """Merge discovery entries into a registry dict without losing entries."""
    try:
        merged = dict(existing) if isinstance(existing, dict) else {}
        characters = dict(merged.get("characters") or {})
        for entry in discovered or []:
            if not isinstance(entry, dict):
                continue
            if entry.get("status") == "rejected":
                continue
            cid = str(entry.get("character_id") or "").strip()
            if not cid:
                continue
            prior = dict(characters.get(cid) or {})
            prior.update(entry)
            prior["character_id"] = cid
            characters[cid] = prior
        merged["characters"] = characters
        merged["schema_version"] = DISCOVERY_SCHEMA_VERSION
        return merged
    except Exception:
        return dict(existing) if isinstance(existing, dict) else {}
