"""Frozen speaker -> character registry (diarization profiling feature).

Persists a stable view of which diarization speaker maps to which canonical
character after Stage 4 profiling, for downstream audits and rerun diffing.
Failures are logged, never raised: the registry is an additive artifact.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

__all__ = [
    "REGISTRY_SCHEMA_VERSION",
    "load_registry",
    "register_speaker",
    "save_registry",
]


REGISTRY_SCHEMA_VERSION = 1


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, float):
        import math

        return value if math.isfinite(value) else 0.0
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def build_registry(
    profiles: dict | None,
    items: list[dict] | None = None,
) -> dict:
    """Build the registry structure from profiles + subtitle items."""
    profiles = profiles if isinstance(profiles, dict) else {}
    items = [row for row in (items or []) if isinstance(row, dict)]
    lines_by_speaker: dict[str, int] = {}
    for row in items:
        speaker = str(row.get("speaker_id") or "spk1")
        lines_by_speaker[speaker] = lines_by_speaker.get(speaker, 0) + 1

    characters: dict[str, dict] = {}
    for speaker_id in sorted(set(profiles) | set(lines_by_speaker)):
        profile = profiles.get(speaker_id)
        profile = profile if isinstance(profile, dict) else {}
        characters[speaker_id] = _jsonable(
            {
                "speaker_id": speaker_id,
                "character_id": str(
                    profile.get("voice_identity") or speaker_id
                ),
                "canonical_name": str(profile.get("canonical_name") or ""),
                "profile_present": bool(profile),
                "line_count": int(lines_by_speaker.get(speaker_id, 0)),
                "voice_name": str(profile.get("voice_name") or ""),
            }
        )
    return {
        "schema_version": REGISTRY_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "characters": characters,
    }


def save_registry(
    profiles: dict | None,
    path: str | Path,
    items: list[dict] | None = None,
) -> dict:
    """Atomically write the registry JSON. Returns the registry (never raises)."""
    try:
        registry = build_registry(profiles, items)
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_name(target.name + ".tmp")
        tmp.write_text(
            json.dumps(registry, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, target)
        print(
            f"Character registry saved: {target} "
            f"({len(registry.get('characters', {}))} characters).",
            flush=True,
        )
        return registry
    except Exception as exc:
        print(
            f"WARNING: character registry save failed "
            f"({type(exc).__name__}: {exc}).",
            flush=True,
        )
        return build_registry(profiles, items)


def load_registry(path: str | Path) -> dict:
    """Load a registry JSON; missing/corrupt files yield an empty dict."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def register_speaker(
    registry: dict,
    speaker_id: str,
    character_id: str,
) -> dict:
    """Register or update one speaker mapping (returns the registry)."""
    try:
        if not isinstance(registry, dict):
            registry = {}
        characters = dict(registry.get("characters") or {})
        entry = dict(characters.get(str(speaker_id)) or {})
        entry["speaker_id"] = str(speaker_id)
        entry["character_id"] = str(character_id)
        characters[str(speaker_id)] = entry
        registry["characters"] = characters
        registry["schema_version"] = REGISTRY_SCHEMA_VERSION
    except Exception:
        pass
    return registry
