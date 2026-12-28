"""Joint episode-wide audio+visual diarization with episode-level voice locking.

Stdlib at import time (consumes stage-3 audio-diarization labels and
visual-diarization artifacts as plain data; never re-implements face detection,
diarization or voice synthesis). Never raises; deterministic; every character,
voice, and segment derives from the provided items / visual cues / profiles —
nothing is fabricated.

Output contract (exactly two top-level keys, used both for the return value and
for the written artifact):

    episode_voice_map: {
      "<canonical_character_id>": {
        "voice_name": "<exact supported voice name>",
        "role_notes": "<gender/type/role/energy/lines summary>",
        "source_speaker_ids": ["<spk_ids>"],
        "visual_cues": ["<clusters / entity type>"]
      }, ...
    },
    diarized_segments: [
      {
        "segment_id": "<id or index>",
        "start_sec": 0.0,
        "end_sec": 0.0,
        "audio_speaker_label": "<raw diarization label>",
        "visual_speaker_cue": "<on_screen:<character> / off_screen / narrator / crowd / unknown>",
        "character_id": "<canonical_character_id>",
        "voice_name": "<locked voice_name>",
        "delivery_tone": "<calm|urgent|emotional|authoritative|whispered|neutral>",
        "needs_review": false,
        "reason": "<merge/split/conflict explanation>"
      }, ...
    ]

Policy (see audit doc):
  1. EXPLICIT ALIASES and PINNED voices are applied FIRST and are never altered
     (never split apart, never re-locked).
  2. Entity types are distinguished (on_screen / off_screen / narrator / crowd)
     and never merge across types.
  3. Identity resolution:
       - merge split audio labels whose segments resolve to the same
         (entity_type, character) or (entity_type, cluster) identity;
       - split a merged label whose visual evidence shows two characters
         (differing visual clusters or profile names or entity types);
       - explicit aliases take precedence and blocks the split.
  4. Episode-wide locking — one voice per canonical character, 100% of its
     lines, no drift. Distinct same-gender characters get distinct unused pool
     voices (stable order); pinned voice overrides everything; profile voice is
     kept only if in-pool and unused; pool exhaustion -> deterministic reuse
     (sha256 of canonical id) and a logged collision.
  5. Ambiguity: confirmed visual evidence wins (flag needs_review, keep the
     resolved character's locked voice); otherwise prior-turn continuity is kept
     and flagged needs_review; otherwise the resolved identity is kept as-is.
  6. Text is never rewritten; pinned assignments are never overwritten; lines
     are never dropped.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from pathlib import Path
from typing import Any

SCHEMA = "episode_diarization_v1"
_DEFAULT_VOICE = "Ahana"
_CONFIRM_CONFIDENCE = 0.3
_VALID_ENTITY_TYPES = ("on_screen", "off_screen", "narrator", "crowd")
_VALID_TONES = ("calm", "urgent", "emotional", "authoritative", "whispered", "neutral")

_NARRATOR_TOKENS = ("narrator", "voiceover", "voice-over", "voice over", "narration", "narrating")
_CROWD_TOKENS = ("crowd", "chorus", "background", "chatter", "bg")
_OFFSCREEN_TOKENS = ("off_screen", "offscreen", "off screen", "offstage", "off-stage")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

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


def _norm_gender(value: Any) -> str:
    try:
        result = str(value).strip().casefold()
        if not result:
            return "unknown"
        if result in {"m", "male", "man", "boy", "masculine"}:
            return "male"
        if result in {"f", "female", "woman", "girl", "feminine", "lady"}:
            return "female"
        if "male" in result or "man" in result:
            return "male"
        if "female" in result or "woman" in result:
            return "female"
        return "unknown"
    except Exception:
        return "unknown"


def _norm_index(value: Any, fallback: int = 0) -> int:
    try:
        result = int(value)
        return result if result >= 0 else fallback
    except Exception:
        return fallback


def _norm_label(value: Any) -> str:
    try:
        text = "" if value is None else str(value)
        text = re.sub(r"\s+", " ", text.strip())
        return text or "unknown"
    except Exception:
        return "unknown"


def _norm_tone(value: Any) -> str:
    text = _safe_str(value).casefold()
    if not text:
        return "neutral"
    for tone in _VALID_TONES:
        if tone in text:
            return tone
    for token, tone in (
        ("whisper", "whispered"),
        ("hush", "whispered"),
        ("shout", "urgent"),
        ("yell", "urgent"),
        ("shouting", "urgent"),
        ("angry", "urgent"),
        ("hostile", "urgent"),
        ("intense", "urgent"),
        ("aggressive", "urgent"),
        ("loud", "urgent"),
        ("command", "authoritative"),
        ("stern", "authoritative"),
        ("cold", "authoritative"),
        ("authoritative", "authoritative"),
        ("sad", "emotional"),
        ("cry", "emotional"),
        ("heartbreak", "emotional"),
        ("melanchol", "emotional"),
        ("soft", "emotional"),
        ("calm", "calm"),
        ("measured", "calm"),
        ("steady", "calm"),
        ("gentle", "calm"),
        ("quiet", "calm"),
        ("neutral", "neutral"),
    ):
        if token in text:
            return tone
    return "neutral"


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _entity_type_of(profile: dict | None, cue: dict | None) -> str:
    profile = profile if isinstance(profile, dict) else {}
    cue = cue if isinstance(cue, dict) else {}
    tokens = {
        _safe_str(profile.get("role")).casefold(),
        _safe_str(profile.get("delivery_tone")).casefold(),
        _safe_str(profile.get("segment_emotion")).casefold(),
        _safe_str(cue.get("entity_type")).casefold(),
        _safe_str(cue.get("status")).casefold(),
        _safe_str(cue.get("visual_speaker_cue")).casefold(),
    }
    for token in _NARRATOR_TOKENS:
        if any(token in t for t in tokens):
            return "narrator"
    for token in _CROWD_TOKENS:
        if any(token in t for t in tokens):
            return "crowd"
    cue_type = _safe_str(cue.get("status")).casefold()
    if cue_type == "off_screen":
        return "off_screen"
    explicit = _safe_str(cue.get("entity_type")).casefold()
    if explicit in _VALID_ENTITY_TYPES:
        return explicit
    face_active = bool(cue.get("face_active"))
    if face_active and cue_type in ("visual+audio", "visual_only", "visual+audio_only", "dominant_visual"):
        return "on_screen"
    for token in _OFFSCREEN_TOKENS:
        if any(token in t for t in tokens):
            return "off_screen"
    # absence of visual evidence is NOT evidence of off-screen: the entity is
    # still a character in the dialogue. off_screen is reserved for explicit
    # evidence (tokens / status / explicit entity_type).
    return "on_screen"


def _supported_voices(language: str) -> list[str]:
    try:
        import audio_realism  # type: ignore

        lang = _safe_str(language, "hi").casefold() or "hi"
        return [name for name, _gender, langs in audio_realism._VOICES if lang in langs]
    except Exception:
        return []


def _gender_pool(gender: str, language: str) -> list[str]:
    try:
        import audio_realism  # type: ignore

        lang = _safe_str(language, "hi").casefold() or "hi"
        norm = _norm_gender(gender)
        pool = [
            name
            for name, voice_gender, langs in audio_realism._VOICES
            if (norm == "unknown" or voice_gender == norm)
            and lang in langs
        ]
        return pool
    except Exception:
        return []


def _pinned_voice_map(raw: Any) -> dict[str, str]:
    """Flatten a locked episode_voice_map artifact into {label: voice_name}."""
    merged: dict[str, str] = {}
    if not isinstance(raw, dict):
        return merged
    for section in ("canonical_key_to_voice_name", "speaker_or_character_id_to_voice_name", "voice_map"):
        block = raw.get(section)
        if isinstance(block, dict):
            for key, value in block.items():
                name = _safe_str(value)
                if name:
                    merged[_canon_key(key)] = name
    episode = raw.get("episode_voice_map")
    if isinstance(episode, dict):
        for key, value in episode.items():
            name = _safe_str(value.get("voice_name") if isinstance(value, dict) else value)
            if name:
                merged[_canon_key(key)] = name
    return merged


def _canon_key(value: Any) -> str:
    """Normalize a pinned key/label for comparison (strip prefixes + casefold)."""
    text = _norm_label(value).casefold()
    text = re.sub(r"^(speaker|character|alias|identity)[\s_:.-]*", "", text)
    return text.strip()


def _norm_pinned_explicit(raw: Any) -> dict[str, str]:
    pinned: dict[str, str] = {}
    if not isinstance(raw, dict):
        return pinned
    for key, value in raw.items():
        name = _safe_str(value)
        label = _canon_key(key)
        if name and label and label != "unknown":
            pinned[label] = name
    return pinned


def _make_union_find(labels: list[str]):
    parent = {label: label for label in labels}

    def find(value: str) -> str:
        root = value
        while parent.get(root, value) != root:
            root = parent.get(root, root)
        while parent.get(value, value) != root:
            parent[value], value = root, parent[value]
        return root

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if (len(ra), ra) > (len(rb), rb):
            ra, rb = rb, ra
        parent[rb] = ra

    return find, union


# ---------------------------------------------------------------------------
# normalization
# ---------------------------------------------------------------------------

def _normalize_items(items: list[dict], profiles: dict, visual_cues: list[dict]) -> list[dict]:
    cues_by_index: dict[int, dict] = {}
    for cue in visual_cues or []:
        if isinstance(cue, dict):
            idx = _norm_index(cue.get("index"), -1)
            if idx >= 0 and idx not in cues_by_index:
                cues_by_index[idx] = cue

    segments: list[dict] = []
    for position, item in enumerate(items or []):
        if not isinstance(item, dict):
            continue
        index = _norm_index(item.get("index"), position)
        raw_label = _safe_str(item.get("speaker_id")) or "spk1"
        profile = profiles.get(raw_label) if isinstance(profiles, dict) else None
        profile = profile if isinstance(profile, dict) else {}
        cue = cues_by_index.get(index)
        if cue is None:
            for candidate in (visual_cues or []):
                if isinstance(candidate, dict) and _norm_label(candidate.get("speaker_id")) == _norm_label(raw_label):
                    cue = candidate
                    break
        start = _safe_float(item.get("start", item.get("slot_start", 0.0)), 0.0)
        end = _safe_float(item.get("end", item.get("slot_end", 0.0)), start)
        if end < start:
            end = start
        character = _safe_str(profile.get("canonical_name")) or _safe_str(profile.get("display_name"))
        gender_src = _safe_str((cue or {}).get("gender")) if isinstance(cue, dict) else ""
        gender = _norm_gender(
            gender_src
            or profile.get("gender_presentation")
            or profile.get("detected_gender")
            or profile.get("gender")
        )
        cluster = _safe_str((cue or {}).get("face_cluster")) if isinstance(cue, dict) else ""
        if not cluster and isinstance(cue, dict):
            clusters = cue.get("face_clusters")
            if isinstance(clusters, list) and clusters:
                cluster = _safe_str(clusters[0])
        segments.append({
            "index": index,
            "start": start,
            "end": end,
            "audio_speaker_label": _norm_label(raw_label),
            "raw_label": _norm_label(raw_label),
            "character": character,
            "entity_type": _entity_type_of(profile, cue),
            "gender": gender,
            "delivery_tone": _norm_tone(
                profile.get("delivery_tone")
                or profile.get("tone")
                or profile.get("segment_emotion")
                or item.get("segment_emotion")
                or item.get("tone")
            ),
            "visual_cluster": cluster,
            "visual_confidence": float((cue or {}).get("confidence", 0.0) or 0.0) if isinstance(cue, dict) else 0.0,
            "visual_face_active": bool((cue or {}).get("face_active")) if isinstance(cue, dict) else False,
            "profile_voice": _safe_str(profile.get("maya2_voice") or profile.get("voice_name")),
            "profile_role": _safe_str(profile.get("role")),
            "profile_energy": _safe_str(profile.get("delivery_energy") or profile.get("energy")),
            "pinned_voice": "",
            "_group_key": None,
            "_group_order_hint": 0,
            "_split_reason": "",
            "_merge_reason": "",
            "needs_review": False,
            "review_reason": "",
        })
    return segments


# ---------------------------------------------------------------------------
# identity resolution (aliases first, then merge/split)
# ---------------------------------------------------------------------------

def _resolve_identities(
    segments: list[dict],
    aliases: dict[str, str],
    pinned_voices: dict[str, str],
) -> dict[str, Any]:
    # --- explicit aliases: transitive, applied first, never reversed ---
    alias_map: dict[str, str] = {}
    for alias, target in sorted(aliases.items()):
        a = _norm_label(alias)
        b = _norm_label(target)
        if a and b and a != b and a != "unknown" and b != "unknown":
            alias_map[a] = b

    def _resolve(label: str) -> str:
        seen: set[str] = set()
        current = label
        while current in alias_map and current not in seen:
            seen.add(current)
            current = alias_map[current]
        return current

    def _resolved_alias_chain(label: str) -> str:
        return _resolve(label)

    # union-find over raw labels; explicit aliases are applied FIRST and are
    # never undone by any later step
    raw_labels = sorted({seg["raw_label"] for seg in segments})
    find, union = _make_union_find(raw_labels)
    for alias, target in sorted(alias_map.items()):
        union(alias, _resolve(target))

    # --- explicit pinned voices (never altered) ---
    def _pinned_for(seg: dict) -> str:
        candidates = [
            _norm_label(seg["raw_label"]),
            _resolve(seg["raw_label"]),
            _norm_label(seg["character"]),
            _safe_str(seg["character"]).casefold(),
        ]
        for key_value in candidates:
            if not key_value:
                continue
            canon = _canon_key(key_value)
            if not canon:
                continue
            for raw_key, value in pinned_voices.items():
                if _canon_key(raw_key) == canon:
                    return value
        return ""

    for seg in segments:
        seg["pinned_voice"] = _pinned_for(seg)
        seg["resolved_label"] = _resolve(seg["raw_label"])
        seg["canonical_label"] = find(seg["raw_label"])

    # --- merge/split by visual + vocal evidence ---
    merged_via_alias: set[str] = set()
    for raw in raw_labels:
        resolved = find(raw)
        if resolved != raw:
            merged_via_alias.add(resolved)

    # split a raw label whose segments show different visual/character evidence.
    # Never split a label that was explicitly aliased (explicit mappings win).
    split_labels: set[str] = set()
    for raw in raw_labels:
        indices = [i for i, seg in enumerate(segments) if seg["raw_label"] == raw]
        if len(indices) < 2:
            continue
        if find(raw) in merged_via_alias:
            continue
        clusters = {segments[i]["visual_cluster"] for i in indices if segments[i]["visual_cluster"]}
        names = {segments[i]["character"].casefold() for i in indices if segments[i]["character"]}
        entity_types = {segments[i]["entity_type"] for i in indices}
        if len(clusters) > 1 or len(names) > 1 or len(entity_types) > 1:
            split_labels.add(raw)
            reasons = []
            if len(entity_types) > 1:
                reasons.append(f"entity-type conflict ({', '.join(sorted(entity_types))})")
            if len(names) > 1:
                reasons.append(f"character-name conflict ({', '.join(sorted(names))})")
            if len(clusters) > 1:
                reasons.append(f"visual cluster conflict ({', '.join(sorted(clusters))})")
            reason_text = f"split: visual evidence shows multiple characters within label '{raw}' ({'; '.join(reasons)})"
            for i in indices:
                segments[i]["_split_reason"] = reason_text

    # assign group keys. Split labels are keyed by cluster/entity/name AFTER
    # the split, so the visual evidence is reflected in the identity — never
    # undone by the profile name.
    for i, seg in enumerate(segments):
        entity_type = seg["entity_type"]
        name_key = seg["character"].casefold() if seg["character"] else None
        if entity_type in ("narrator", "crowd"):
            group_key = "narrator" if entity_type == "narrator" else "crowd"
        elif seg["raw_label"] in split_labels:
            # split: identity = whatever evidence distinguishes the sub-groups
            if seg["visual_cluster"]:
                group_key = f"cluster:{entity_type}|{seg['visual_cluster']}"
            elif name_key:
                group_key = f"name:{entity_type}|{name_key}"
            else:
                group_key = f"label:{entity_type}|{seg['canonical_label']}"
        elif name_key:
            group_key = f"name:{entity_type}|{name_key}"
        elif seg["visual_cluster"]:
            group_key = f"cluster:{entity_type}|{seg['visual_cluster']}"
        else:
            group_key = f"label:{entity_type}|{seg['canonical_label']}"
        seg["_group_key"] = group_key
        # merge alias segments into the same canonical identity
        seg["_alias_merged_label"] = _resolve(seg["raw_label"]) if find(seg["raw_label"]) != seg["raw_label"] else ""
        if seg["_alias_merged_label"]:
            seg["_merge_reason"] = f"merged: alias '{seg['audio_speaker_label']}' -> '{seg['_alias_merged_label']}'"

    # --- canonical display id per group ---
    groups: dict[str, dict] = {}
    for i, seg in enumerate(segments):
        key = seg["_group_key"]
        group = groups.get(key)
        if group is None:
            entity_type = seg["entity_type"]
            if entity_type in ("narrator", "crowd"):
                canonical = entity_type
            elif seg["character"]:
                canonical = seg["character"]
            elif seg["visual_cluster"]:
                canonical = f"{seg['visual_cluster']}"
            else:
                canonical = f"{entity_type}:{seg['canonical_label']}"
            group = {
                "key": key,
                "canonical_id": canonical,
                "entity_type": entity_type,
                "character_name": seg["character"] or canonical,
                "gender": seg["gender"],
                "source_speaker_ids": set(),
                "alias_ids": set(),
                "visual_clusters": set(),
                "profile_voice": "",
                "profile_role": "",
                "profile_energy": "",
                "pinned_voice": seg["pinned_voice"],
                "_split_reason": seg["_split_reason"],
                "_first_seen": seg["start"],
                "_segments": [],
            }
            groups[key] = group
        group["_segments"].append(seg)
        group["source_speaker_ids"].add(seg["audio_speaker_label"])
        if seg["_alias_merged_label"]:
            group["alias_ids"].add(seg["raw_label"])
        if seg["gender"] != "unknown":
            group["gender"] = seg["gender"]
        if seg["profile_voice"] and not group["profile_voice"]:
            group["profile_voice"] = seg["profile_voice"]
        if seg["profile_role"] and not group["profile_role"]:
            group["profile_role"] = seg["profile_role"]
        if seg["profile_energy"] and not group["profile_energy"]:
            group["profile_energy"] = seg["profile_energy"]
        if seg["pinned_voice"] and not group["pinned_voice"]:
            group["pinned_voice"] = seg["pinned_voice"]
        if seg["visual_cluster"]:
            group["visual_clusters"].add(seg["visual_cluster"])
        if seg["_split_reason"] and not group["_split_reason"]:
            group["_split_reason"] = seg["_split_reason"]
        if seg["character"] and not group["character_name"]:
            group["character_name"] = seg["character"]
        group["_first_seen"] = min(group["_first_seen"], seg["start"])

    # --- canonical display ids must be unique across groups ---
    used_names: dict[str, int] = {}
    for key in sorted(groups.keys(), key=lambda k: groups[k]["_first_seen"]):
        group = groups[key]
        base = group["canonical_id"]
        count = used_names.get(base, 0) + 1
        used_names[base] = count
        group["canonical_id"] = base if count == 1 else f"{base}_{count}"
        group["character_name"] = group["canonical_id"]

    return {
        "segments": segments,
        "groups": groups,
        "alias_map": alias_map,
        "merged_via_alias": merged_via_alias,
    }


# ---------------------------------------------------------------------------
# voice assignment
# ---------------------------------------------------------------------------

def _voice_for_group(group: dict, language: str, used_voices: set, diagnostics: dict) -> str:
    try:
        lang = _safe_str(language, "hi").casefold() or "hi"
        supported = _supported_voices(lang)
        pinned = _safe_str(group.get("pinned_voice"))
        if pinned and pinned in supported:
            return pinned
        profile_voice = _safe_str(group.get("profile_voice"))
        gender = _norm_gender(group.get("gender")) or "unknown"
        pool = _gender_pool(gender, lang)
        if profile_voice and profile_voice in supported and profile_voice in pool and profile_voice not in used_voices:
            return profile_voice
        for voice in pool:
            if voice not in used_voices:
                return voice
        if pool:
            digest = hashlib.sha256(str(group.get("canonical_id") or "unknown").encode("utf-8")).hexdigest()
            recycled = pool[int(digest[:8], 16) % len(pool)]
            diagnostics.setdefault("collisions", []).append({
                "canonical_id": group.get("canonical_id"),
                "voice_name": recycled,
                "reason": "available_voice_pool_exhausted",
                "action": "deterministic_reuse_with_warning",
            })
            return recycled
        for voice in supported:
            if voice not in used_voices:
                return voice
        if not supported:
            # No named voices for this language (e.g. ur via indic_parler):
            # return an honest empty voice, never a Hindi voice.
            return ""
        diagnostics.setdefault("collisions", []).append({
            "canonical_id": group.get("canonical_id"),
            "voice_name": supported[0],
            "reason": "no_supported_voice_pool",
            "action": "deterministic_reuse_with_warning",
        })
        return supported[0]
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# main entry
# ---------------------------------------------------------------------------

def run(
    items: list[dict] | None = None,
    visual_cues: list[dict] | None = None,
    *,
    profiles: dict[str, dict] | None = None,
    aliases: dict[str, str] | None = None,
    pinned_voices: dict[str, str] | None = None,
    pinned_voice_map: dict | None = None,
    target_language: str | None = None,
    output_path: Any = None,
    diagnostics_path: Any = None,
) -> dict[str, Any]:
    try:
        language = _safe_str(target_language).casefold() or "hi"
        profiles = profiles if isinstance(profiles, dict) else {}
        visual_cues = visual_cues if isinstance(visual_cues, list) else []
        segments = _normalize_items(items if isinstance(items, list) else [], profiles, visual_cues)

        pinned_explicit = _norm_pinned_explicit(pinned_voices)
        pinned_map = dict(pinned_explicit)
        if pinned_voice_map:
            pinned_map.update(_pinned_voice_map(pinned_voice_map))

        resolution = _resolve_identities(segments, aliases or {}, pinned_map)
        segments = resolution["segments"]
        groups = resolution["groups"]
        alias_map = resolution["alias_map"]

        # canonical ids are already unique per group (deduped there)
        canonical_by_key = {key: group["canonical_id"] for key, group in groups.items()}

        # --- voice assignment (one locked voice per canonical character) ---
        used_voices: set[str] = set()
        diagnostics = {
            "merge_count": 0,
            "split_count": 0,
            "conflict_count": 0,
            "needs_review_count": 0,
            "collisions": [],
            "alias_merges": 0,
            "entity_types": {},
            "notes": [],
        }
        for key, group in sorted(groups.items(), key=lambda kv: kv[1]["_first_seen"]):
            group["voice_name"] = _voice_for_group({
                "canonical_id": group["canonical_id"],
                "gender": group["gender"],
                "pinned_voice": group["pinned_voice"],
                "profile_voice": group["profile_voice"],
                "entity_type": group["entity_type"],
            }, language, used_voices, diagnostics)
            used_voices.add(group["voice_name"])
            diagnostics["entity_types"][group["entity_type"]] = diagnostics["entity_types"].get(group["entity_type"], 0) + 1

        # --- per-segment conflict resolution + diarized segments ---
        # cluster ownership from the visual data: {cluster: set(raw_label)}
        cluster_to_labels: dict[str, set[str]] = {}
        for cue in visual_cues or []:
            if isinstance(cue, dict):
                cluster = _safe_str(cue.get("face_cluster"))
                label = _safe_str(cue.get("speaker_id"))
                if cluster and label:
                    cluster_to_labels.setdefault(cluster, set()).add(label)

        # canonical id for a raw label (from the group it resolved into)
        raw_label_to_character: dict[str, str] = {}
        for seg in segments:
            if seg["raw_label"] not in raw_label_to_character:
                raw_label_to_character[seg["raw_label"]] = canonical_by_key.get(seg["_group_key"], "")

        segments_in_order = sorted(segments, key=lambda s: s["index"])

        last_seen_character: dict[str, str] = {}
        diarized_segments: list[dict] = []
        for seg in segments_in_order:
            key = seg["_group_key"]
            character_id = canonical_by_key.get(key, _safe_str(seg["character"]) or seg["audio_speaker_label"])
            group = groups.get(key)
            group = group or {}

            faces_confirmed = bool(seg["visual_face_active"]) and seg["visual_confidence"] >= _CONFIRM_CONFIDENCE and bool(seg["visual_cluster"])
            conflict_reason = ""

            if faces_confirmed:
                own_raw = seg["raw_label"]
                cluster = seg["visual_cluster"]
                other_labels = cluster_to_labels.get(cluster, set()) - {own_raw}
                # other labels' resolved characters
                other_characters = {raw_label_to_character[label] for label in other_labels if label in raw_label_to_character}
                other_characters.discard("")
                other_characters.discard(character_id)
                if len(other_characters) == 1:
                    # visual evidence uniquely disambiguates the line
                    visual_character = sorted(other_characters)[0]
                    conflict_reason = f"visual_conflict_audio_label_mismatch: visual={visual_character} audio={character_id}"
                    character_id = visual_character
                    seg["needs_review"] = True
                    diagnostics["conflict_count"] += 1
                elif len(other_characters) > 1:
                    conflict_reason = "visual_conflict_ambiguous: multiple other identities own this cluster"
                    seg["needs_review"] = True
                    diagnostics["conflict_count"] += 1
                # else: cluster is owned only by this label -> clean, keep resolved identity
            elif seg["visual_face_active"] and seg["visual_cluster"] and seg["visual_confidence"] < _CONFIRM_CONFIDENCE:
                # weak visual evidence: keep prior-turn continuity, flag
                prev = last_seen_character.get(seg["raw_label"])
                if prev:
                    character_id = prev
                seg["needs_review"] = True
                conflict_reason = "visual_weak_kept_prior_continuity"
                diagnostics["conflict_count"] += 1

            # split segments are always flagged for review (never silently kept)
            if seg["_split_reason"] and not seg["needs_review"]:
                seg["needs_review"] = True
                conflict_reason = conflict_reason or seg["_split_reason"]
                diagnostics["split_count"] += 1

            # merge reason recorded for diagnostics only
            if seg["_merge_reason"]:
                diagnostics["alias_merges"] += 1

            # locked voice for the resolved character (pinned overrides)
            voice_name = "unknown"
            if seg["pinned_voice"]:
                voice_name = seg["pinned_voice"]
            else:
                for g_key, g in groups.items():
                    if canonical_by_key.get(g_key) == character_id:
                        voice_name = g.get("voice_name") or "unknown"
                        break
                if voice_name == "unknown":
                    voice_name = ""

            entity_type = group.get("entity_type") if group else seg["entity_type"]
            if entity_type == "narrator":
                cue_str = "narrator"
            elif entity_type == "crowd":
                cue_str = "crowd"
            elif entity_type == "off_screen":
                cue_str = "off_screen"
            elif faces_confirmed or seg["visual_face_active"]:
                cue_str = f"on_screen:{character_id}"
            else:
                cue_str = "unknown"

            reasons: list[str] = []
            if seg["_merge_reason"]:
                reasons.append(seg["_merge_reason"])
            if seg["_split_reason"]:
                reasons.append(seg["_split_reason"])
            if conflict_reason and conflict_reason not in reasons:
                reasons.append(conflict_reason)

            segment_row = {
                "segment_id": str(seg["index"]),
                "start_sec": round(float(seg["start"]), 3),
                "end_sec": round(float(seg["end"]), 3),
                "audio_speaker_label": seg["audio_speaker_label"],
                "visual_speaker_cue": cue_str,
                "character_id": character_id,
                "voice_name": voice_name,
                "delivery_tone": seg["delivery_tone"],
                "needs_review": bool(seg["needs_review"]),
                "reason": "; ".join(reasons),
            }
            diarized_segments.append(segment_row)
            if segment_row["needs_review"]:
                diagnostics["needs_review_count"] += 1
            last_seen_character[seg["raw_label"]] = character_id

        diagnostics["merge_count"] = diagnostics["alias_merges"]

        # --- build episode_voice_map (stable order by first appearance) ---
        ordered_groups = sorted(groups.items(), key=lambda kv: kv[1].get("_first_seen", 0.0))
        episode_voice_map: dict[str, dict] = {}
        for key, group in ordered_groups:
            canonical = group["canonical_id"]
            episode_voice_map[canonical] = {
                "voice_name": group.get("voice_name") or "",
                "role_notes": _role_notes(group),
                "source_speaker_ids": sorted(set(group["source_speaker_ids"])),
                "visual_cues": _visual_cues_for(group),
            }

        # --- voice fallback / reuse flagging (honest, additive) ---
        # voice_reused: two or more distinct characters share one voice.
        # voice_fallback: a character has no locked voice and fell back to the default.
        # Languages with no named voice pool (e.g. ur via indic_parler) are
        # expected — record the reason, never flag every character for review.
        language_without_voices = not _supported_voices(language)
        voice_to_owners: dict[str, list[str]] = {}
        for canonical, entry in episode_voice_map.items():
            voice_to_owners.setdefault(entry.get("voice_name") or "", []).append(canonical)
        fallback_characters = set()
        reused_characters = set()
        for canonical, entry in episode_voice_map.items():
            voice = entry.get("voice_name") or ""
            if not voice:
                # Expected for style-prompt-only providers — record the reason
                # but never cry needs_review for every character.
                if language_without_voices:
                    entry["voice_fallback"] = True
                    entry["voice_fallback_reason"] = "no_named_voice_for_language"
                    diagnostics["voice_pool_unavailable_for_language"] = True
                    continue
                entry["voice_fallback"] = True
                entry["voice_fallback_reason"] = "no_locked_voice"
                fallback_characters.add(canonical)
                continue
            if voice == _DEFAULT_VOICE:
                # no locked voice — fell back to the default
                entry["voice_fallback"] = True
                entry["voice_fallback_reason"] = "no_locked_voice_default_fallback"
                fallback_characters.add(canonical)
            owners = voice_to_owners.get(voice, [])
            if len(owners) > 1:
                entry["voice_reused"] = True
                entry["voice_reused_reason"] = f"voice_reused:{voice}_shared_by={','.join(sorted(owners))}"
                reused_characters.add(canonical)
        for canonical in fallback_characters | reused_characters:
            entry = episode_voice_map.get(canonical)
            if isinstance(entry, dict):
                entry["needs_review"] = True
                reasons: list[str] = []
                if canonical in fallback_characters:
                    reasons.append("voice_fallback")
                if canonical in reused_characters:
                    reasons.append("voice_reused")
                entry["reason"] = "; ".join(reasons)
        # flag segments whose character is in the fallback/reused sets
        for seg_row in diarized_segments:
            cid = seg_row.get("character_id")
            if cid not in (fallback_characters | reused_characters):
                continue
            reasons = []
            if cid in fallback_characters:
                reasons.append("voice_fallback")
                seg_row["voice_fallback"] = True
            if cid in reused_characters:
                reasons.append("voice_reused")
                seg_row["voice_reused"] = True
            note = "; ".join(reasons)
            existing = str(seg_row.get("reason") or "").strip()
            if note:
                existing = f"{existing}; {note}".strip("; ") if existing else note
                seg_row["reason"] = existing
            seg_row["needs_review"] = True

        # Recount honestly: segments flagged above were not counted earlier.
        diagnostics["needs_review_count"] = sum(
            1 for row in diarized_segments if isinstance(row, dict) and row.get("needs_review")
        )

        result = {
            "episode_voice_map": episode_voice_map,
            "diarized_segments": diarized_segments,
        }

        # --- write artifacts (best-effort; never raises) ---
        try:
            if output_path:
                out = Path(output_path)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass
        try:
            if diagnostics_path:
                dout = Path(diagnostics_path)
                dout.parent.mkdir(parents=True, exist_ok=True)
                payload = dict(diagnostics)
                payload["schema"] = "episode_diarization_diagnostics_v1"
                payload["generated_at"] = _now_iso()
                payload["language"] = language
                dout.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

        return result
    except Exception as exc:
        # absolute safety net — never raise, never fabricate
        return {
            "episode_voice_map": {},
            "diarized_segments": [],
        }


def _role_notes(group: dict) -> str:
    try:
        details: list[str] = []
        gender = _norm_gender(group.get("gender"))
        if gender and gender != "unknown":
            details.append(f"gender: {gender}")
        entity_type = group.get("entity_type")
        if entity_type:
            details.append(f"type: {entity_type}")
        if group.get("profile_role"):
            details.append(f"role: {group['profile_role']}")
        if group.get("profile_energy"):
            details.append(f"energy: {group['profile_energy']}")
        details.append(f"lines: {len(group.get('_segments') or [])}")
        return " | ".join(details)
    except Exception:
        return ""


def _visual_cues_for(group: dict) -> list[str]:
    try:
        cues: list[str] = []
        for cluster in sorted(group.get("visual_clusters") or []):
            if cluster:
                cues.append(str(cluster))
        entity_type = group.get("entity_type")
        if entity_type and not cues:
            cues.append(str(entity_type))
        return cues if cues else ["unknown"]
    except Exception:
        return ["unknown"]


# --- Micro-turn smoothing + overlap tracking (studio upgrade, cycle 2 stage 3) ---


def _turn_bounds(turn: Any) -> tuple[float, float, str] | None:
    if isinstance(turn, (tuple, list)) and len(turn) >= 2:
        start = _safe_float(turn[0], -1.0)
        end = _safe_float(turn[1], -1.0)
        speaker = _norm_label(turn[2]) if len(turn) > 2 else ""
        if start < 0.0 or end <= start:
            return None
        return start, end, speaker
    if not isinstance(turn, dict):
        return None
    start = _safe_float(turn.get("start"), -1.0)
    end = _safe_float(turn.get("end"), -1.0)
    if start < 0.0 or end <= start:
        return None
    speaker = _norm_label(turn.get("speaker")) or _norm_label(turn.get("speaker_id"))
    return start, end, speaker


def compute_overlap_intervals(turns: list[Any]) -> list[dict]:
    """Return the cross-turn overlap regions [{start, end, speakers}]."""
    bounded = [bounds for bounds in (_turn_bounds(t) for t in turns) if bounds]
    bounded.sort(key=lambda row: (row[0], row[1]))
    overlaps: list[dict] = []
    active: list[tuple[float, float, str]] = []
    for start, end, speaker in bounded:
        active = [row for row in active if row[1] > start]
        for prev_start, prev_end, prev_speaker in active:
            region_start = max(start, prev_start)
            region_end = min(end, prev_end)
            if region_end > region_start:
                speakers = sorted({prev_speaker, speaker} - {""})
                overlaps.append(
                    {
                        "start": round(region_start, 3),
                        "end": round(region_end, 3),
                        "speakers": speakers or [prev_speaker, speaker],
                    }
                )
        active.append((start, end, speaker))
    return overlaps


def is_interval_overlap_free(turns: list[Any]) -> bool:
    """True when no two bounded turns overlap (strict start >= prev.end)."""
    bounded = [bounds for bounds in (_turn_bounds(t) for t in turns) if bounds]
    bounded.sort(key=lambda row: (row[0], row[1]))
    previous_end = -1.0
    for start, _end, _speaker in bounded:
        if start < previous_end:
            return False
        previous_end = max(previous_end, _end)
    return True


def smooth_micro_turns(
    turns: list[Any],
    *,
    min_turn_sec: float = 0.45,
    bridge_gap_sec: float = 0.25,
) -> tuple[list[dict], dict]:
    """Drop sub-minimum turns (unless the speaker's sole turn) and bridge
    same-speaker gaps <= bridge_gap_sec. Additive, deterministic, never raises.

    Returns (smoothed_turns, report). Original dict fields are preserved;
    merged turns keep the first turn's payload with the extended end.
    """
    try:
        bounded = []
        for position, turn in enumerate(turns):
            bounds = _turn_bounds(turn)
            if bounds is None:
                continue
            bounded.append((bounds[0], bounds[1], bounds[2], position, dict(turn)))
        bounded.sort(key=lambda row: (row[0], row[1], row[3]))
        # Bridge same-speaker gaps first.
        bridged: list[list] = []
        for start, end, speaker, position, payload in bounded:
            if bridged:
                prev = bridged[-1]
                gap = start - prev[1]
                if prev[2] == speaker and speaker != "" and 0.0 <= gap <= bridge_gap_sec:
                    prev[1] = max(prev[1], end)
                    prev[4]["end"] = prev[1]
                    continue
            bridged.append([start, end, speaker, position, payload])
        # Drop micro-turns unless this speaker's sole surviving turn.
        speaker_counts: dict[str, int] = {}
        for _start, _end, speaker, _position, _payload in bridged:
            speaker_counts[speaker] = speaker_counts.get(speaker, 0) + 1
        kept: list[dict] = []
        dropped = 0
        for start, end, speaker, _position, payload in bridged:
            duration = end - start
            if duration < min_turn_sec and speaker_counts.get(speaker, 0) > 1:
                speaker_counts[speaker] -= 1
                dropped += 1
                continue
            kept.append(payload)
        report = {
            "status": "ok",
            "input_turns": len(turns),
            "output_turns": len(kept),
            "bridged_gaps": max(0, len(bounded) - len(bridged)),
            "dropped_micro_turns": dropped,
            "min_turn_sec": min_turn_sec,
            "bridge_gap_sec": bridge_gap_sec,
        }
        return kept, report
    except Exception as exc:
        return [dict(t) for t in turns if isinstance(t, dict)], {
            "status": f"fallback:{type(exc).__name__}",
            "input_turns": len(turns),
            "output_turns": len(turns),
            "bridged_gaps": 0,
            "dropped_micro_turns": 0,
        }
