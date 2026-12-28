"""Frozen character voice map: load, validate, never silently reassign.

Implements the episode-voice lock contract:
  * load the existing ``episode_voice_map.json`` (or an in-memory map) at run start;
  * every locked ``character_id -> voice_name`` assignment is IMMUTABLE unless
    the same character is present in ``explicit_overrides``;
  * ``explicit_overrides`` is applied FIRST, before any assignment of new
    characters;
  * every ``voice_name`` is validated against ``available_voices`` before any
    TTS call — an invalid name is never passed downstream (the assignment is
    flagged + the reason recorded; the caller decides fallback/flag).

Never raises; all helpers return plain dicts / JSON-safe structures.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "frozen_voice_map_v1"

# Explicit roles that must never be merged into main-character voice IDs.
RESERVED_ROLES = {"narrator", "off-screen", "crowd"}


def _safe_text(value: Any, default: str = "") -> str:
    try:
        result = "" if value is None else str(value)
        return result.strip()
    except Exception:
        return default


def _safe_mapping(value: Any) -> dict:
    try:
        if isinstance(value, Mapping):
            return dict(value)
        return {}
    except Exception:
        return {}


def _is_speaker_label(value: Any) -> bool:
    """True for diarization speaker labels (spk1, SPEAKER_02, speaker 3)."""
    try:
        text = _safe_text(value).casefold()
        return bool(re.fullmatch(r"(?:spk|speaker)[-_ ]?\d+", text))
    except Exception:
        return False


def _norm_owner_id(value: Any) -> str:
    """Normalize an owner/character id for matching across artifacts.

    Stage 4 (audio_realism) locks voices under keys like
    ``character:ahmed sencer`` (casefolded) and ``speaker:spk1``, while the
    frozen resolver enumerates owners by the raw canonical name
    (``Ahmed Sencer``). Stripping the ``character:`` prefix and casefolding
    makes those two spellings match; ``speaker:`` keys stay in their own
    namespace and never match a character owner.
    """
    try:
        text = " ".join(_safe_text(value).casefold().split())
        if text.startswith("character:"):
            text = text[len("character:"):].strip()
        return text
    except Exception:
        return ""


def load_locked_map(path: Any) -> dict[str, str]:
    """Load locked character_id -> voice_name assignments from disk.

    Only *character* locks are returned as owners (``character:<name>`` keys
    are stripped to ``<name>``). Speaker-id locks (``speaker:spk1`` / ``spk1``)
    are redundant aliases of the same character lock and are skipped when
    character locks exist, so they cannot pollute distinctness/collision
    resolution downstream. Legacy flat maps keep working.
    """
    try:
        if path is None:
            return {}
        p = Path(path)
        if not p.is_file():
            return {}
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        flat: dict[str, str] = {}
        # Character locks from the canonical-key section are authoritative.
        character_locks: dict[str, str] = {}
        canonical = data.get("canonical_key_to_voice_name") or {}
        if isinstance(canonical, dict):
            for label, voice in canonical.items():
                name = _safe_text(voice)
                lab = _safe_text(label)
                if not name or not lab:
                    continue
                low = lab.casefold()
                if low.startswith("speaker:"):
                    continue
                key = lab.split(":", 1)[1].strip() if low.startswith("character:") else lab
                if key:
                    character_locks[key] = name
        # Speaker-keyed sections: keep non-speaker owner ids; skip diarization
        # speaker labels when character locks already cover those speakers.
        for key in (
            "speaker_or_character_id_to_voice_name",
            "voice_map",
            "speaker_map",
        ):
            nested = data.get(key)
            if isinstance(nested, dict):
                for label, voice in nested.items():
                    name = _safe_text(voice)
                    lab = _safe_text(label)
                    if not name or not lab:
                        continue
                    if lab.casefold().startswith("speaker:"):
                        continue
                    if character_locks and _is_speaker_label(lab):
                        continue
                    flat[lab] = name
        flat.update(character_locks)
        # flat {character_id: voice_name} or {canonical_character_id: {voice_name: ...}} shapes
        _META_KEYS = {
            "schema", "run_id", "language", "fallback_voice", "voice_cloning",
            "available_voices", "aliases", "collisions", "collision_check",
            "updated_at", "speaker_or_character_id_to_voice_name",
            "canonical_key_to_voice_name", "voice_map", "speaker_map",
        }
        for key, entry in data.items():
            if key in _META_KEYS:
                continue
            if isinstance(entry, dict) and entry.get("voice_name"):
                flat[_safe_text(key)] = _safe_text(entry["voice_name"])
            elif isinstance(entry, str) and entry.strip():
                flat[_safe_text(key)] = _safe_text(entry)
        return {k: v for k, v in flat.items() if k and v}
    except Exception:
        return {}


def normalize_voice_owner_ids(voice_id: Any) -> str:
    """Normalize an owner/character id to a stable comparison token."""
    try:
        raw = _safe_text(voice_id)
        raw = raw.replace(":", "_").lower()
        return raw
    except Exception:
        return ""


def separate_reserved_roles(
    owner_ids: list[str],
    roles_by_id: Mapping[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Split owner ids into (main_characters, reserved_role_ids).

    Reserved roles (narrator/off-screen/crowd) are never merged into main
    characters; they are returned separately for the caller to handle explicitly.
    """
    reserved_roles = RESERVED_ROLES
    try:
        roles = roles_by_id or {}
        characters: list[str] = []
        reserved: list[str] = []
        for owner in (owner_ids or []):
            key = _safe_text(owner)
            if not key:
                continue
            role = _safe_text(roles.get(key, "")).lower()
            if role in reserved_roles:
                reserved.append(key)
            elif role:
                # unknown role: keep as main character unless clearly reserved
                characters.append(key)
            else:
                # no role provided: keep as main character
                characters.append(key)
        return characters, reserved
    except Exception:
        return list(owner_ids or []), []


def validate_voice_name(voice_name: Any, available_voices: list[str] | set[str] | None) -> dict:
    """Validate a voice name against available voices. Never raises."""
    name = _safe_text(voice_name)
    try:
        pool = [_safe_text(v) for v in (available_voices or [])]
        pool = [v for v in pool if v]
        if name in pool:
            return {"voice_name": name, "valid": True, "reason": ""}
        return {"voice_name": name, "valid": False, "reason": f"voice_not_in_catalog:{name}"}
    except Exception:
        return {"voice_name": name, "valid": False, "reason": "validation_error"}


def apply_explicit_overrides(
    locked_map: Mapping[str, str],
    explicit_overrides: Mapping[str, str],
) -> dict[str, Any]:
    """Apply explicit_overrides FIRST; return a per-character resolution.

    locked_map: {character_id: voice_name}  (already validated at load)
    explicit_overrides: {character_id: voice_name}

    Returns {"resolved": {cid: voice_name}, "applied": [{"character_id", "voice_name", "kind"}], "frozen_kept": [cids...]}
    """
    try:
        locked = {_safe_text(k): _safe_text(v) for k, v in (locked_map or {}).items() if _safe_text(k) and _safe_text(v)}
        overrides = {_safe_text(k): _safe_text(v) for k, v in (explicit_overrides or {}).items() if _safe_text(k) and _safe_text(v)}
        resolved: dict[str, str] = dict(locked)
        applied: list[dict] = []
        frozen_kept: list[str] = []
        for cid, voice in overrides.items():
            was_locked = cid in locked
            resolved[cid] = voice
            applied.append({
                "character_id": cid,
                "voice_name": voice,
                "kind": "override-locked" if was_locked else "override-new",
            })
        for cid, voice in locked.items():
            if cid not in overrides:
                frozen_kept.append(cid)
        return {
            "resolved": resolved,
            "applied": applied,
            "frozen_kept": frozen_kept,
        }
    except Exception:
        return {"resolved": dict(locked_map or {}), "applied": [], "frozen_kept": list((locked_map or {}).keys())}


def distinct_voice_assignment(
    owner_ids: list[str],
    available_voices: list[str],
    existing_assignments: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Assign distinct voices to new characters; reuse only after exhaustion.

    ``existing_assignments`` = {character_id: voice_name} already taken (locked).
    Returns {"assignments": {cid: voice}, "reused": {cid: reason}, "available": [...]}.
    """
    try:
        pool = [_safe_text(v) for v in (available_voices or [])]
        pool = [v for v in pool if v]
        used = set(existing_assignments.values()) if existing_assignments else set()
        assignments: dict[str, str] = {}
        reused: dict[str, str] = {}
        for owner in owner_ids or []:
            cid = _safe_text(owner)
            if not cid:
                continue
            # locked / already-assigned voices are immutable
            locked = _safe_text((existing_assignments or {}).get(cid))
            if locked and locked in pool:
                assignments[cid] = locked
                continue
            # fresh voice for this character
            fresh = next((v for v in pool if v not in used), None)
            if fresh is not None:
                assignments[cid] = fresh
                used.add(fresh)
                continue
            # pool exhausted — reuse deterministically and mark it
            reused_voice = pool[0] if pool else ""
            assignments[cid] = reused_voice
            reused[cid] = f"voice_reused:{reused_voice}"
        return {"assignments": assignments, "reused": reused, "available": pool}
    except Exception:
        return {"assignments": {}, "reused": {}, "available": list(available_voices or [])}


def resolve_episode_voices(
    owner_ids: list[str],
    available_voices: list[str],
    existing_map: Mapping[str, str] | None = None,
    explicit_overrides: Mapping[str, str] | None = None,
    roles_by_id: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Resolve the episode voice map with frozen locks + explicit overrides.

    Matching is canonical-name aware: a Stage 4 lock stored as
    ``character:ahmed sencer`` matches owner ``Ahmed Sencer`` (and vice
    versa), so a locked voice is never silently replaced by a fresh one.
    Resolved keys are the owner ids exactly as passed in. Distinct owners
    receive distinct voices until the pool is exhausted (then reuse is
    flagged in ``voice_reused``/``collisions``, never silent).

    Returns:
      {
        "resolved": {character_id: voice_name},
        "applied_overrides": [{"character_id", "voice_name", "kind"}],
        "frozen_kept": [character_id, ...],
        "voice_reused": {character_id: reason},
        "reserved_roles": {character_id: role},
        "invalid": [{"character_id", "voice_name", "reason"}, ...],
        "collisions": [{"voice_name", "characters", "note"}],
        "characters": [character_id, ...],  # main characters only
      }
    Never raises.
    """
    try:
        characters, reserved = separate_reserved_roles(owner_ids, roles_by_id)
        reserved_map: dict[str, str] = {}
        if roles_by_id:
            for cid in reserved:
                reserved_map[cid] = _safe_text(roles_by_id.get(cid, "")).lower()

        pool = [_safe_text(v) for v in (available_voices or [])]
        pool = [v for v in pool if v]

        # Normalized lookups (character: prefix stripped, casefolded) so the
        # Stage 4 artifact spelling matches the raw canonical owner names.
        existing_norm: dict[str, str] = {}
        for k, v in (existing_map or {}).items():
            nk, nv = _norm_owner_id(k), _safe_text(v)
            if nk and nv:
                existing_norm.setdefault(nk, nv)
        override_norm: dict[str, str] = {}
        for k, v in (explicit_overrides or {}).items():
            nk, nv = _norm_owner_id(k), _safe_text(v)
            if nk and nv:
                override_norm.setdefault(nk, nv)

        reserved_norms = {_norm_owner_id(r) for r in reserved}
        character_norms = {_norm_owner_id(c) for c in characters}
        # Legacy override-new owners that are not in this run's character list
        # still resolve (previous behaviour), keyed by their original id.
        extra_override_owners: list[str] = []
        for k in (explicit_overrides or {}):
            nk = _norm_owner_id(k)
            if nk and nk not in character_norms and nk not in reserved_norms:
                extra_override_owners.append(_safe_text(k))
        resolution_owners: list[str] = []
        seen_norms: set[str] = set()
        for owner in list(characters) + extra_override_owners:
            nk = _norm_owner_id(owner)
            if nk and nk not in seen_norms:
                seen_norms.add(nk)
                resolution_owners.append(_safe_text(owner))

        resolved: dict[str, str] = {}
        applied: list[dict] = []
        frozen_kept: list[str] = []
        invalid: list[dict] = []
        invalid_ids: set[str] = set()

        for owner in resolution_owners:
            nk = _norm_owner_id(owner)
            locked_voice = existing_norm.get(nk, "")
            override_voice = override_norm.get(nk, "")
            if override_voice:
                applied.append({
                    "character_id": owner,
                    "voice_name": override_voice,
                    "kind": "override-locked" if locked_voice else "override-new",
                })
                chosen = override_voice
            elif locked_voice:
                chosen = locked_voice
                frozen_kept.append(owner)
            else:
                continue
            check = validate_voice_name(chosen, pool)
            if not check["valid"]:
                invalid.append({
                    "character_id": owner,
                    "voice_name": chosen,
                    "reason": check["reason"],
                })
                invalid_ids.add(owner)
                if owner in frozen_kept:
                    frozen_kept.remove(owner)
                continue
            resolved[owner] = chosen

        # Legacy extra locks whose owner is not in this run's character list:
        # keep valid ones under their original key (never sent to TTS under a
        # wrong owner), flag invalid ones. Speaker-alias duplicates of matched
        # owners are skipped so they cannot create false shared voices.
        matched_norms = {_norm_owner_id(o) for o in resolution_owners}
        for k, v in (existing_map or {}).items():
            nk, nv = _norm_owner_id(k), _safe_text(v)
            if not nk or not nv or nk in matched_norms:
                continue
            if _safe_text(k).casefold().startswith("speaker:"):
                continue
            check = validate_voice_name(nv, pool)
            if not check["valid"]:
                invalid.append({
                    "character_id": _safe_text(k),
                    "voice_name": nv,
                    "reason": check["reason"],
                })
                continue
            resolved.setdefault(_safe_text(k), nv)

        # Assign fresh DISTINCT voices only to truly new characters; a
        # character whose locked/override voice is invalid stays excluded
        # (flagged in `invalid`, never silently re-assigned).
        fresh_owner_ids = [
            c for c in characters
            if c not in resolved and c not in invalid_ids
        ]
        final_assign = distinct_voice_assignment(
            fresh_owner_ids,
            pool,
            resolved,
        )
        resolved.update(final_assign["assignments"])

        # Collisions: two distinct resolution owners sharing one voice.
        collision_map: dict[str, list[str]] = {}
        for owner in resolution_owners:
            voice = resolved.get(owner, "")
            if voice:
                collision_map.setdefault(voice, []).append(owner)
        collisions = [
            {"voice_name": voice, "characters": list(owners), "note": "shared_voice"}
            for voice, owners in collision_map.items()
            if len(owners) > 1
        ]

        return {
            "resolved": resolved,
            "applied_overrides": applied,
            "frozen_kept": frozen_kept,
            "voice_reused": final_assign["reused"],
            "reserved_roles": reserved_map,
            "invalid": invalid,
            "collisions": collisions,
            "characters": characters,
        }
    except Exception:
        return {"resolved": {}, "applied_overrides": [], "frozen_kept": [], "voice_reused": {}, "reserved_roles": {}, "invalid": [], "collisions": [], "characters": list(owner_ids or [])}
