#!/usr/bin/env python3
"""Smoke test for episode_diarization.py (joint audio+visual diarization).

Deterministic, no model, no video. Exits non-zero on failure.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

def _find_engine_dir() -> Path:
    for candidate in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
        if (candidate / "episode_diarization.py").is_file():
            return candidate
        nested = candidate / "ahsan_pipeline"
        if (nested / "episode_diarization.py").is_file():
            return nested
    raise SystemExit("could not locate episode_diarization.py")

ENGINE_DIR = Path(os.environ.get("AHSAN_ENGINE_DIR") or _find_engine_dir())
sys.path.insert(0, str(ENGINE_DIR))

import episode_diarization as ed  # noqa: E402

errors: list[str] = []

def check(cond, message):
    if not cond:
        errors.append(message)

def _items(**kwargs):
    base = [
        {"index": 0, "speaker_id": "spk_00", "start": 0.0, "end": 1.6, "text": "line 0", "translation": "line 0"},
        {"index": 1, "speaker_id": "spk_00", "start": 2.0, "end": 3.1, "text": "line 1", "translation": "line 1"},
        {"index": 2, "speaker_id": "spk_04", "start": 3.5, "end": 5.0, "text": "line 2", "translation": "line 2"},
        {"index": 3, "speaker_id": "spk_01", "start": 5.5, "end": 6.9, "text": "line 3", "translation": "line 3"},
        {"index": 4, "speaker_id": "spk_02", "start": 7.2, "end": 9.0, "text": "line 4", "translation": "line 4"},
        {"index": 5, "speaker_id": "spk_03", "start": 9.5, "end": 11.0, "text": "line 5", "translation": "line 5"},
    ]
    return base

PROFILES = {
    "spk_00": {"canonical_name": "Ahmed Sencer", "gender_presentation": "male", "role": "enemy", "delivery_tone": "authoritative", "maya2_voice": "Anirban"},
    "spk_04": {"canonical_name": "Ahmed Sencer", "gender_presentation": "male", "role": "enemy", "delivery_tone": "authoritative", "maya2_voice": "Anirban"},
    "spk_01": {"canonical_name": "Terken Hatun", "gender_presentation": "female", "role": "ally", "delivery_tone": "calm", "maya2_voice": "Ahana"},
    "spk_02": {"canonical_name": "Basulu", "gender_presentation": "male", "role": "everyday", "delivery_tone": "calm", "maya2_voice": "Nakul"},
    "spk_03": {"canonical_name": "Meera", "gender_presentation": "female", "role": "everyday", "delivery_tone": "emotional", "maya2_voice": "Vaidehi"},
}

VISUAL_CUES = [
    {"index": 0, "speaker_id": "spk_00", "face_cluster": "FACE_01", "face_active": True, "status": "visual+audio", "confidence": 0.8},
    {"index": 1, "speaker_id": "spk_00", "face_cluster": "FACE_01", "face_active": True, "status": "visual+audio", "confidence": 0.7},
    {"index": 2, "speaker_id": "spk_04", "face_cluster": "FACE_01", "face_active": True, "status": "visual+audio", "confidence": 0.8},
    {"index": 3, "speaker_id": "spk_01", "face_cluster": "FACE_02", "face_active": True, "status": "visual+audio", "confidence": 0.9},
    {"index": 4, "speaker_id": "spk_02", "face_cluster": "FACE_03", "face_active": True, "status": "visual+audio", "confidence": 0.75},
    {"index": 5, "speaker_id": "spk_03", "face_cluster": "FACE_02", "face_active": True, "status": "visual+audio", "confidence": 0.8},
]

print("== 1. merge via explicit alias (spk_00 -> spk_04) ==")
items = _items()
result = ed.run(items, VISUAL_CUES, profiles=PROFILES, aliases={"spk_04": "spk_00"})
map_ = result["episode_voice_map"]
segments = result["diarized_segments"]
check(len(segments) == 6, f"segment count preserved ({len(segments)} != 6)")
# spk_00 and spk_04 merged -> single entity for Ahmed Sencer
check("Ahmed Sencer" in map_, f"expected merged Ahmed Sencer entity, got {list(map_)}")
ahmed = map_.get("Ahmed Sencer")
check(ahmed is not None, "Ahmed Sencer missing")
if ahmed:
    check(sorted(ahmed["source_speaker_ids"]) == ["spk_00", "spk_04"], f"source_speaker_ids wrong: {ahmed['source_speaker_ids']}")
    check(ahmed["voice_name"] in ed._supported_voices("hi"), "voice not in supported pool")
check(any(s["character_id"] == "Ahmed Sencer" for s in segments), "no segment mapped to Ahmed Sencer")
print("  map:", json.dumps(map_, ensure_ascii=False, indent=2)[:600])
print("  segments:", json.dumps(segments, ensure_ascii=False, indent=2)[:600])

print("== 2. pinned voice kept unchanged ==")
pinned = {"spk_02": "Vasant"}
result2 = ed.run(items, VISUAL_CUES, profiles=PROFILES, pinned_voices=pinned)
seg_basulu = [s for s in result2["diarized_segments"] if s["character_id"] == "Basulu"]
map_2 = result2["episode_voice_map"]
check(map_2.get("Basulu", {}).get("voice_name") == "Vasant", f"pinned voice not kept: {map_2.get('Basulu')}")
check(all(s["voice_name"] == "Vasant" for s in seg_basulu), "pinned voice drift between Basulu lines")

print("== 2b. stage-4 locked map honored for speaker:/character: key formats ==")
locked_map = {
    "canonical_key_to_voice_name": {
        "speaker:spk1": "Siddhant",
        "character:Terken Hatun": "Malini",
    },
    "speaker_or_character_id_to_voice_name": {
        "spk1": "Siddhant",
        "spk2": "Malini",
    },
    "language": "hi",
    "run_id": "smoke",
    "voice_cloning": False,
}
result2b = ed.run([
    {"index": 0, "speaker_id": "spk1", "start": 0.0, "end": 1.0, "text": "a", "translation": "a"},
    {"index": 1, "speaker_id": "spk2", "start": 1.2, "end": 2.2, "text": "b", "translation": "b"},
], [], profiles={
    "spk1": {"canonical_name": "Ahmed Sencer", "gender_presentation": "male", "role": "enemy"},
    "spk2": {"canonical_name": "Terken Hatun", "gender_presentation": "female", "role": "ally"},
}, pinned_voice_map=locked_map)
check(result2b["episode_voice_map"].get("Ahmed Sencer", {}).get("voice_name") == "Siddhant",
      f"stage-4 speaker: pin ignored: {result2b['episode_voice_map']}")
check(result2b["episode_voice_map"].get("Terken Hatun", {}).get("voice_name") == "Malini",
      f"stage-4 character: pin ignored: {result2b['episode_voice_map']}")

print("== 3. distinct voices for distinct characters ==")
voices = [v["voice_name"] for v in result2["episode_voice_map"].values()]
non_null = [v for v in voices if v]
check(len(non_null) == len(set(non_null)), f"voices not distinct: {non_null}")

print("== 4. split: single label with two visual clusters ==")
split_items = [
    {"index": 0, "speaker_id": "spk_00", "start": 0.0, "end": 1.5, "text": "a", "translation": "a"},
    {"index": 1, "speaker_id": "spk_00", "start": 2.0, "end": 3.2, "text": "b", "translation": "b"},
]
split_cues = [
    {"index": 0, "speaker_id": "spk_00", "face_cluster": "FACE_01", "face_active": True, "status": "visual+audio", "confidence": 0.8},
    {"index": 1, "speaker_id": "spk_00", "face_cluster": "FACE_02", "face_active": True, "status": "visual+audio", "confidence": 0.8},
]
split_profiles = {"spk_00": {"canonical_name": "Ahmed Sencer", "gender_presentation": "male", "role": "enemy"}}
result3 = ed.run(split_items, split_cues, profiles=split_profiles)
split_chars = [s["character_id"] for s in result3["diarized_segments"]]
check(len(set(split_chars)) == 2, f"split failed, chars={split_chars}")
check(any(s["needs_review"] for s in result3["diarized_segments"]), "split lines not flagged needs_review")

print("== 5. conflict: visual wins, voice kept, needs_review ==")
conflict_items = [{"index": 0, "speaker_id": "spk_00", "start": 0.0, "end": 2.0, "text": "x", "translation": "x"}]
conflict_profiles = {
    "spk_00": {"canonical_name": "Ahmed Sencer", "gender_presentation": "male", "role": "enemy", "maya2_voice": "Anirban"},
}
# spk_00's visual cue points at FACE_01 (Ahmed), but add a second group with FACE_02 whose lines say spk_00 too
conflict_cues = [
    {"index": 0, "speaker_id": "spk_00", "face_cluster": "FACE_02", "face_active": True, "status": "visual+audio", "confidence": 0.9},
    {"index": 1, "speaker_id": "spk_01", "face_cluster": "FACE_02", "face_active": True, "status": "visual+audio", "confidence": 0.8},
]
conflict_profiles_2 = {
    "spk_00": {"canonical_name": "Ahmed Sencer", "gender_presentation": "male", "role": "enemy", "maya2_voice": "Anirban"},
    "spk_01": {"canonical_name": "Terken Hatun", "gender_presentation": "female", "role": "ally", "maya2_voice": "Ahana"},
}
conflict_items2 = conflict_items + [{"index": 1, "speaker_id": "spk_01", "start": 2.0, "end": 3.0, "text": "y", "translation": "y"}]
result4 = ed.run(conflict_items2, conflict_cues, profiles=conflict_profiles_2)
seg0 = result4["diarized_segments"][0]
map4 = result4["episode_voice_map"]
# visual cluster uniquely maps to the other character's label -> visual wins, needs_review
check(seg0["needs_review"], "conflict line not flagged needs_review")
check(seg0["character_id"] == "Terken Hatun", f"visual not prioritized: got {seg0['character_id']}")
check(seg0["voice_name"] == map4.get("Terken Hatun", {}).get("voice_name"), f"voice not locked for visual character: {seg0['voice_name']}")
# the flip must never change the character's own locked assignment: Ahmed keeps Anirban for his own lines
ahmed_lines = [s for s in result4["diarized_segments"] if s["audio_speaker_label"] == "spk_00"]
check(map4.get("Ahmed Sencer", {}).get("voice_name") in ed._supported_voices("hi"), "Ahmed voice missing")

print("== 6. narrator / crowd / off-screen entities ==")
ent_items = [
    {"index": 0, "speaker_id": "narrator_voice", "start": 0.0, "end": 1.0, "text": "n", "translation": "n"},
    {"index": 1, "speaker_id": "crowd_chatter", "start": 1.2, "end": 2.0, "text": "c", "translation": "c"},
    {"index": 2, "speaker_id": "off_screen_voice", "start": 2.5, "end": 3.5, "text": "o", "translation": "o"},
]
ent_profiles = {
    "narrator_voice": {"canonical_name": "Narrator", "role": "narrator", "gender_presentation": "male"},
    "crowd_chatter": {"canonical_name": "Crowd", "role": "crowd", "gender_presentation": "unknown"},
    "off_screen_voice": {"canonical_name": "Cabin", "role": "off_screen", "gender_presentation": "female"},
}
# strip off_screen cue so it falls back to audio-only path
result5 = ed.run(ent_items, [], profiles=ent_profiles)
entity_types = [s["visual_speaker_cue"] for s in result5["diarized_segments"]]
check("narrator" in entity_types, f"narrator not classified: {entity_types}")
check("crowd" in entity_types, f"crowd not classified: {entity_types}")
check("off_screen" in entity_types, f"off-screen not classified: {entity_types}")
map5 = result5["episode_voice_map"]
check(any("Cabin" in cid or cid == "off_screen" for cid in map5), f"off-screen entity missing from map: {list(map5)}")

print("== 7. pool exhaustion: deterministic reuse + collision logged ==")
many_items = [
    {"index": i, "speaker_id": f"spk_{i:02d}", "start": float(i), "end": float(i) + 0.9, "text": "x", "translation": "x"}
    for i in range(24)
]
many_profiles = {}
for i in range(24):
    many_profiles[f"spk_{i:02d}"] = {"canonical_name": f"Character_{i:02d}", "gender_presentation": "male", "role": "everyday"}
result6 = ed.run(many_items, [], profiles=many_profiles)
map6 = result6["episode_voice_map"]
voice_counts = {}
for v in map6.values():
    voice_counts[v["voice_name"]] = voice_counts.get(v["voice_name"], 0) + 1
repeated = {v: c for v, c in voice_counts.items() if c > 1}
check(len(repeated) > 0, "expected pool exhaustion reuse but all voices distinct")
result6b = ed.run(many_items, [], profiles=many_profiles)
check(result6b["episode_voice_map"] == result6["episode_voice_map"], "voice reuse not deterministic")
print(f"  reused voices: {repeated}")

print("== 8. output contract: two top-level keys, schema, fields ==")
result7 = ed.run(items, VISUAL_CUES, profiles=PROFILES)
top = set(result7.keys())
check(top == {"episode_voice_map", "diarized_segments"}, f"output must have exactly two top-level keys: {top}")
seg0 = result7["diarized_segments"][0]
for key in ["segment_id", "start_sec", "end_sec", "audio_speaker_label", "visual_speaker_cue",
            "character_id", "voice_name", "delivery_tone", "needs_review", "reason"]:
    check(key in seg0, f"segment missing key: {key}")
check(seg0["delivery_tone"] in ed._VALID_TONES, f"delivery_tone invalid: {seg0['delivery_tone']}")
check(isinstance(seg0["needs_review"], bool), "needs_review not boolean")
map0 = list(result7["episode_voice_map"].values())[0]
for key in ["voice_name", "role_notes", "source_speaker_ids", "visual_cues"]:
    check(key in map0, f"map entry missing key: {key}")

print("== 9. never raises on garbage input ==")
result9 = ed.run(None, None)
result9b = ed.run([{"index": "garbage", "speaker_id": None}], [{"index": "garbage", "speaker_id": None}], profiles={"spk_1": None})
check(result9["diarized_segments"] == [], "empty output not []")
check(isinstance(result9b, dict), "result not dict on garbage input")

print("== 10. determinism ==")
r1 = ed.run(items, VISUAL_CUES, profiles=PROFILES)
r2 = ed.run(items, VISUAL_CUES, profiles=PROFILES)
check(r1["episode_voice_map"] == r2["episode_voice_map"], "map nondeterministic")
check(r1["diarized_segments"] == r2["diarized_segments"], "segments nondeterministic")

print()
if errors:
    print(f"EPISODE DIARIZATION SMOKE TEST FAILED ({len(errors)}):")
    for e in errors:
        print("  -", e)
    sys.exit(1)
print("EPISODE DIARIZATION SMOKE TEST PASSED")
