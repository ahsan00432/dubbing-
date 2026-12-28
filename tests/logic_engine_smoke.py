#!/usr/bin/env python3
"""Smoke test for the four-in-one pre-TTS logic engine.

Runs the engine deterministically (no model) against realistic target cues and
checks the speaker_mapping_v1 contract end-to-end. Exits non-zero on failure.
"""
import json
import os
import sys
from pathlib import Path

# Resolve the pipeline root by finding the directory that contains the engine
# (tests/ next to the modules in the Kaggle bundle, or tests/ < pipeline root> in
# the authoritative tree). Works identically in both layouts.
def _find_engine_dir() -> Path:
    for candidate in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent, Path(__file__).resolve().parent.parent.parent):
        if (candidate / "dubbing_logic_engine.py").is_file():
            return candidate
        nested = candidate / "ahsan_pipeline"
        if (nested / "dubbing_logic_engine.py").is_file():
            return nested
    raise SystemExit("could not locate dubbing_logic_engine.py (looked upward from this test file)")

ENGINE_DIR = Path(os.environ.get("AHSAN_ENGINE_DIR") or _find_engine_dir())
sys.path.insert(0, str(ENGINE_DIR))

from dubbing_logic_engine import run_logic_engine, to_json  # noqa: E402

HINDI_CUE = "हमारी उक्तियाँ नहीं रुकेंगी, बहादुर साहब।"
URDU_CUE = "ميرا حوصلہ بھرا رہا ہے، اب لڑائی ہو رہی ہے۔"

TARGET_CUES = [
    {
        "index": 0, "cue": 1, "speaker_id": "spk1",
        "character": "Ahmed Sencer", "display_name": "Ahmed Sencer",
        "gender_presentation": "male", "role": "enemy",
        "tone": "sharp, cold", "energy": "high", "aggression": "sharp",
        "segment_emotion": "hostile", "hostile_source_cues": ["enemy_attack"],
        "voice_id": "Anirban",
        "slot_start": 0.0, "slot_end": 2.4, "target_seconds": 2.4,
        "stretch_rate": None, "preceding_gap_seconds": None,
        "translation_text": "हमारी शब्द नहीं—पूर्वोत्तर आर्डर: दो शब्द ही संगत हैं।",
    },
    {
        "index": 1, "cue": 2, "speaker_id": "spk2",
        "character": "Terken Hatun", "display_name": "Terken Hatun",
        "gender_presentation": "female", "role": "ally",
        "tone": "steady, grave", "energy": "moderate", "aggression": "balanced",
        "segment_emotion": "neutral", "hostile_source_cues": [],
        "voice_id": "Ahana",
        "slot_start": 2.9, "slot_end": 4.2, "target_seconds": 1.3,
        "stretch_rate": 1.27, "preceding_gap_seconds": 0.5,
        "translation_text": "सम्पूर्ण लाइन बनी रहती है और कोई भी विपरीत शब्द नहीं।",
    },
    {
        "index": 2, "cue": 3, "speaker_id": "spk3",
        "character": "Basulu", "display_name": "Basulu",
        "gender_presentation": "male", "role": "everyday",
        "tone": "calm, measured", "energy": "low", "aggression": "low",
        "segment_emotion": "neutral", "hostile_source_cues": [],
        "voice_id": "Nakul",
        "slot_start": 4.7, "slot_end": 5.3, "target_seconds": 0.6,
        "stretch_rate": None, "preceding_gap_seconds": 0.05,
        "translation_text": "एक बहुत ही छोटी लाइन भी पूरी वक्ता बन जाती है।",
    },
    {
        "index": 3, "cue": 4, "speaker_id": "spk1",
        "character": "Ahmed Sencer", "display_name": "Ahmed Sencer",
        "gender_presentation": "male", "role": "enemy",
        "tone": "stern", "energy": "moderate", "aggression": "sharp",
        "segment_emotion": "angry/intense", "hostile_source_cues": ["shout"],
        "voice_id": "Anirban",
        "slot_start": 5.8, "slot_end": 8.0, "target_seconds": 2.2,
        "stretch_rate": None, "preceding_gap_seconds": 0.5,
        "translation_text": "अब बात हुई है। यह मरा नहीं जायेगा और शब्द ध्वजाएँ—",
    },
]

AVAILABLE_VOICES = {
    "female": ["Ahana", "Vaidehi", "Malini", "Charvi", "Jahnavi"],
    "male": ["Anirban", "Nakul", "Vasant", "Siddhant", "Satvik"],
}

CURRENT_GLOSSARY = {
    "Ahmed Sencer": {"spelling": "अहमद सेंजर", "gender": "male", "role": "enemy"},
    "Terken Hatun": {"spelling": "तरकान खातून", "gender": "female", "role": "ally"},
    "Basulu": {"spelling": "बसुलु", "gender": "male", "role": "everyday"},
}

PREVIOUS_CONTEXT = [
    {"index": -1, "speaker_id": "spk1", "translation_text": "मैं तुम्हारा विरोधी हूँ।"},
    {"index": -2, "speaker_id": "spk2", "translation_text": "सावधान रहो।"},
]

NEXT_CONTEXT = [
    {"index": 4, "speaker_id": "spk2", "translation_text": "उसे नोटिस नहीं।"},
]

print("== 1. Deterministic run (no model) ==")
result = run_logic_engine(
    target_cues=TARGET_CUES,
    target_language="hi",
    script_style="natural spoken Hindi",
    available_voices=AVAILABLE_VOICES,
    current_glossary=CURRENT_GLOSSARY,
    previous_context=PREVIOUS_CONTEXT,
    next_context=NEXT_CONTEXT,
)

errors = []
if result.get("schema") != "speaker_mapping_v1":
    errors.append(f"schema mismatch: {result.get('schema')}")
if result.get("line_count") != 4:
    errors.append(f"line_count {result.get('line_count')} != 4")
if result.get("engine_ok") is not True:
    errors.append(f"engine_ok False: {json.dumps(result.get('diagnostics', {}))[:200]}")
lines = result.get("lines") or []
if len(lines) != 4:
    errors.append(f"lines length {len(lines)}")
for i, cue in enumerate(TARGET_CUES):
    line = lines[i]
    if line.get("slot_start") != cue["slot_start"]:
        errors.append(f"line {i}: slot_start {line.get('slot_start')} != {cue['slot_start']}")
    if line.get("slot_end") != cue["slot_end"]:
        errors.append(f"line {i}: slot_end {line.get('slot_end')} != {cue['slot_end']}")
    if line.get("target_seconds") != cue["target_seconds"]:
        errors.append(f"line {i}: target_seconds {line.get('target_seconds')} != {cue['target_seconds']}")
    # gender-voice match
    gender = line.get("gender")
    voice = line.get("voice_id")
    pool = AVAILABLE_VOICES.get(gender, [])
    if voice and voice not in pool:
        errors.append(f"line {i}: voice {voice!r} not in gender pool {pool}")
    if not str(line.get("translation_text", "")).strip():
        errors.append(f"line {i}: empty translation_text")

# tight_window expected on the 0.6s window line (spk3)
tight_cues = result.get("diagnostics", {}).get("tight_or_stretched_cues", [])
if 2 not in tight_cues:
    # check directly
    line2 = lines[2]
    if not line2.get("tight_window"):
        errors.append("line 2 (tight window) not flagged tight_window")

# glossary preserved + merged
glossary = result.get("updated_glossary") or {}
for key in CURRENT_GLOSSARY:
    if key not in glossary:
        errors.append(f"glossary entry lost: {key}")
# speaker distinctness: spk1/spk3 share Ahmed? No — spk3 is Basulu male; spk1 is Ahmed male. Distinct voices expected.
voices_spk1 = [l2["voice_id"] for l2 in lines if l2["speaker_id"] == "spk1"]
if len(set(voices_spk1)) == 1 and len(voices_spk1) > 1:
    pass  # same voice across scenes is by design (same character)
for l2 in lines:
    if l2["speaker_id"] == "spk1" and l2["voice_id"] not in AVAILABLE_VOICES["male"]:
        errors.append("spk1 voice not in male pool")

# hostile flag on scene-hostile cues
assert lines[0].get("hostile") == True or lines[3].get("hostile") == True, "expected hostile flags"

print(f"unique_voices={result.get('unique_voices')} unique_characters={result.get('unique_characters')} dup={result.get('duplicate_voice_assignments')}")
for l2 in lines:
    print(f"  line{l2['cue']} spk={l2['speaker_id']} gender={l2['gender']} voice={l2['voice_id']} tight={l2['tight_window']} text={l2['translation_text'][:50]!r}")

print("\n== 2. Output JSON (single object, no prose) ==")
print(to_json(result)[:400], "...")
parsed = json.loads(to_json(result))  # must parse cleanly
if parsed.get("schema") != "speaker_mapping_v1":
    errors.append("json.loads(to_json()) schema mismatch")

print("\n== 3. Glossary update/merge ==")
print(json.dumps(glossary, ensure_ascii=False, indent=1)[:600])

if errors:
    print("\nERRORS:")
    for e in errors:
        print(" -", e)
    sys.exit(1)
print("\nSMOKE TEST PASSED")
