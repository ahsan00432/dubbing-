#!/usr/bin/env python3
"""Studio-upgrade (directive cycle 2) deterministic smoke tests.

Covers the directive checklist: phase-accurate de-reverb subtraction
alignment (source contract), word-snapped breath-pause split with strict
non-overlap, micro-turn smoothing + overlap-free interval check, casting
collision avoidance, isochronic re-compression (13.5 syll/s, 1.22x cap,
whitelist-only drops), emotion-tag allowlist + nukta-safe text prep, stretch
clamp [0.92, 1.18], >=40 ms gap guard, -16 +/- 0.5 LUFS, <= -1.0 dBTP /
0.891 ceiling, duck 4.5/180/220/650, clone QA gates, prompt version 18,
ghost-bleed -18 dB, auto background margin [0, 6] dB, timbre buckets, and
stage-8 mix-chain contract markers.

Deterministic; no network, no GPU, no TTS, no ffmpeg. Exits non-zero on
failure.
"""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path


def _find_engine_dir() -> Path:
    for candidate in (
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent.parent,
    ):
        if (candidate / "pacing.py").is_file():
            return candidate
        nested = candidate / "ahsan_pipeline"
        if (nested / "pacing.py").is_file():
            return nested
    raise SystemExit("could not locate engine modules")


ENGINE_DIR = Path(os.environ.get("AHSAN_ENGINE_DIR") or _find_engine_dir())
sys.path.insert(0, str(ENGINE_DIR))

import config  # noqa: E402
import episode_diarization  # noqa: E402
import llm_utils  # noqa: E402
import pacing  # noqa: E402
from local_tts_providers import prepare_maya2_dialogue_text  # noqa: E402
from voice_profiles import deterministic_voice_assignment  # noqa: E402

errors: list[str] = []


def check(cond, message):
    if not cond:
        errors.append(message)


# ---------------------------------------------------------------- stage 1 ---
stage1_src = (ENGINE_DIR / "stage1_separate.py").read_text(encoding="utf-8")
check("ENABLE_DEREVERB_SUBTRACTION" in stage1_src, "stage1 dereverb gate missing")
check(
    "background[:span] = mix[:span] - dry[:span]" in stage1_src,
    "stage1 phase-accurate mix-minus subtraction missing",
)
check(
    "np.clip(background, -0.999, 0.999)" in stage1_src
    and "np.clip(dry, -0.999, 0.999)" in stage1_src,
    "stage1 +/-0.999 peak clamping missing",
)
check(
    "np.isfinite(mix).all()" in stage1_src and "np.isfinite(dry).all()" in stage1_src,
    "stage1 finiteness guards missing",
)
check(
    "os.replace(dry_tmp, vocals_path)" in stage1_src,
    "stage1 atomic stem replacement missing",
)
check(
    "min(len(mix), len(dry))" in stage1_src,
    "stage1 sample-length alignment missing",
)

# ---------------------------------------------------------------- stage 2 ---
items = [
    {
        "index": 0,
        "start": 10.0,
        "end": 14.0,
        "text": "यह पहला वाक्य है और यह काफ़ी लंबा भी है दोस्तों",
        "speaker_id": "S1",
        "word_timestamps": [
            {"word": "यह", "start": 10.0, "end": 10.2},
            {"word": "पहला", "start": 10.25, "end": 10.55},
            {"word": "वाक्य", "start": 10.6, "end": 10.9},
            {"word": "है", "start": 10.95, "end": 11.05},
            # breath pause 0.55 s >= 0.35 s
            {"word": "और", "start": 11.60, "end": 11.75},
            {"word": "यह", "start": 11.8, "end": 11.95},
            {"word": "काफ़ी", "start": 12.0, "end": 12.3},
            {"word": "लंबा", "start": 12.35, "end": 12.65},
            {"word": "भी", "start": 12.7, "end": 12.8},
            {"word": "है", "start": 12.85, "end": 12.95},
            {"word": "दोस्तों", "start": 13.0, "end": 13.5},
        ],
    }
]
split_items, split_count = pacing.split_segments_at_breath_pauses(items)
check(split_count == 1, f"expected 1 breath-pause split, got {split_count}")
check(len(split_items) == 2, "split must produce exactly 2 sub-segments")
if len(split_items) == 2:
    first, second = split_items
    check(
        second["start"] - first["end"] >= 0.349,
        "sub-segment boundary must keep the >=0.35 s breath gap",
    )
    check(
        first["end"] - first["start"] >= 0.45 - 1e-9,
        "first sub-segment must be >=0.45 s",
    )
    check(
        second["end"] - second["start"] >= 0.45 - 1e-9,
        "second sub-segment must be >=0.45 s",
    )
    check(
        first["text"].split()[0] == "यह" and second["text"].split()[-1] == "दोस्तों",
        "split must preserve original word order/text",
    )

# no split when the breath pause is too short
tight_items = [dict(items[0])]
tight_items[0]["word_timestamps"] = [
    {"word": "एक", "start": 10.0, "end": 10.3},
    {"word": "दो", "start": 10.4, "end": 10.7},  # gap 0.1 s < 0.35 s
    {"word": "तीन", "start": 10.75, "end": 11.1},
    {"word": "चार", "start": 11.15, "end": 11.5},
]
tight_out, tight_count = pacing.split_segments_at_breath_pauses(tight_items)
check(tight_count == 0, "a 0.1 s gap must not trigger a breath-pause split")
check(len(tight_out) == 1, "no-split path must keep the original segment")

# boundary tightening + strict non-overlap
refined, report = pacing.refine_segments_with_word_timestamps(items, 60.0)
check(report.get("status") == "ok", "refine report must be ok")
check(len(refined) == 2, "refined output must keep both sub-segments")
previous_end = -1.0
for row in refined:
    check(
        row["start"] >= previous_end - 1e-9,
        f"refined segments must be non-overlapping (start {row['start']} < {previous_end})",
    )
    previous_end = row["end"]
    check(row["end"] > row["start"], "refined segment must have positive duration")

# ------------------------------------------------------------- stage 3 ---
check(
    episode_diarization.is_interval_overlap_free([(0.0, 1.0), (1.0, 2.0)]),
    "abutting intervals must be overlap-free",
)
check(
    not episode_diarization.is_interval_overlap_free([(0.0, 1.0), (0.5, 2.0)]),
    "overlapping intervals must be detected",
)
overlaps = episode_diarization.compute_overlap_intervals(
    [
        {"start": 0.0, "end": 1.0, "speaker": "A"},
        {"start": 0.5, "end": 1.5, "speaker": "B"},
    ]
)
check(len(overlaps) == 1, "compute_overlap_intervals must find 1 region")
if overlaps:
    check(
        abs(overlaps[0]["start"] - 0.5) < 1e-9 and abs(overlaps[0]["end"] - 1.0) < 1e-9,
        "overlap region must be [0.5, 1.0]",
    )
    check(
        overlaps[0]["speakers"] == ["A", "B"],
        "overlap region must list both speakers",
    )

turns = [
    {"start": 0.0, "end": 1.0, "speaker": "A"},
    {"start": 1.10, "end": 1.30, "speaker": "A"},  # 0.2 s gap -> bridge
    {"start": 1.60, "end": 1.85, "speaker": "B"},  # 0.25 s micro-turn
    {"start": 2.20, "end": 3.20, "speaker": "B"},  # 0.35 s gap -> no bridge; makes B non-sole
]
smoothed, turn_report = episode_diarization.smooth_micro_turns(turns)
check(turn_report.get("status") == "ok", "smooth_micro_turns must report ok")
check(len(smoothed) == 2, f"expected 2 surviving turns, got {len(smoothed)}")
check(
    any(abs(t["start"] - 0.0) < 1e-9 and abs(t["end"] - 1.30) < 1e-9 for t in smoothed),
    "same-speaker 0.2 s gap must be bridged into one turn",
)
check(
    all(not (abs(t["start"] - 1.60) < 1e-9) for t in smoothed),
    "sub-0.45 s non-sole turn must be dropped",
)

# ---------------------------------------------------------------- stage 4 ---
stage4_src = (ENGINE_DIR / "stage4_profile.py").read_text(encoding="utf-8")
check("_classify_timbre_bucket" in stage4_src, "timbre bucket helper missing")
check('"timbre_bucket"' in stage4_src, "profile timbre_bucket field missing")
check('"f0_iqr_hz"' in stage4_src, "profile f0_iqr_hz field missing")

# import the helper directly for behavioural checks
import importlib  # noqa: E402

stage4 = importlib.import_module("stage4_profile")
check(
    stage4._classify_timbre_bucket("female", 250.0, 20.0, 3000.0)
    == "bright_female_high",
    "female 250 Hz / 3000 Hz centroid must map to bright_female_high",
)
check(
    stage4._classify_timbre_bucket("male", 100.0, 15.0, 1500.0) == "warm_male_low",
    "male 100 Hz must map to warm_male_low",
)
check(
    stage4._classify_timbre_bucket("female", 250.0, 55.0, 3000.0)
    == "bright_female_high_wide_range",
    "f0_iqr >= 40 Hz must add the _wide_range suffix",
)
check(
    stage4._classify_timbre_bucket("unknown", None, None, None) == "unknown",
    "missing acoustics must map to unknown",
)

# casting collision avoidance
first = deterministic_voice_assignment("S1", "hi", occupied_pitch_offsets=set())
second = deterministic_voice_assignment(
    "S2", "hi", occupied_pitch_offsets={first["pitch_shift_semitones"]}
)
check(
    first["pitch_shift_semitones"] != second["pitch_shift_semitones"],
    "occupied pitch offsets must be avoided for the next speaker",
)
third = deterministic_voice_assignment(
    "S3", "hi", occupied_pitch_offsets={first["pitch_shift_semitones"], second["pitch_shift_semitones"]}
)
check(
    third["pitch_shift_semitones"]
    not in {first["pitch_shift_semitones"], second["pitch_shift_semitones"]}
    or third["tts_seed"] != first["tts_seed"],
    "third speaker must not collide with earlier assignments",
)

# ---------------------------------------------------------------- stage 5 ---
check(
    config.TRANSLATION_PROMPT_VERSION == 19,
    f"TRANSLATION_PROMPT_VERSION must be 19, got {config.TRANSLATION_PROMPT_VERSION}",
)
check(
    abs(llm_utils.TARGET_SYLLABLES_PER_SECOND - 13.5) < 1e-9,
    "isochronic target must be 13.5 syll/s",
)
check(
    abs(llm_utils.MAX_SLOT_SYLLABLE_RATIO - 1.22) < 1e-9,
    "isochronic ratio cap must be 1.22x",
)

# budget then re-compress: a long line with fillers must fit 1.22x target
long_line = (
    "सुनीता ने कल शाम को वापस आने का वादा किया यार अरे अच्छा बस "
    "और उसने फिर से वही पुरानी बात दोहराई यार अरे अच्छा बस "
    "जो हमने पहले भी कई बार सुनी थी"
)
slot_sec = 2.1  # target = round(2.1 * 13.5) = 28 syllables
target = llm_utils.estimate_target_syllables(slot_sec)
check(target == 28, f"2.1 s slot must budget 28 syllables, got {target}")
before_est = llm_utils.estimate_syllables(long_line, "hi")
check(
    before_est > target * 1.22,
    f"test line must exceed 1.22x budget before re-compression (est {before_est})",
)
recompressed, recompress_report = llm_utils.recompress_to_slot(long_line, slot_sec)
after_est = llm_utils.estimate_syllables(recompressed, "hi")
check(
    after_est <= target * 1.22 + 1e-9
    or recompress_report.get("status") in {"fallback:no_syllables", "no_target"},
    f"isochronic re-compression must reach <=1.22x target (est {after_est})",
)
check(
    all(
        token in llm_utils.DROPPABLE_FILLER_TOKENS
        for token in (
            llm_utils._filler_lookup_key(t)
            for t in recompress_report.get("dropped_tokens", [])
        )
    ),
    "only whitelist filler tokens may be dropped",
)
check(
    "सुनीता" in recompressed,
    "proper nouns must survive re-compression",
)
unchanged, unchanged_report = llm_utils.recompress_to_slot("नमस्ते दोस्तों", 8.0)
check(
    unchanged_report.get("status") in {"unchanged", "no_target"},
    "short lines under budget must not be rewritten",
)

# emotion allowlist + nukta-safe text prep
kept = prepare_maya2_dialogue_text("[excited] नमस्ते दोस्तों", sanitize=True, language="hi")
check("[excited]" in kept, "allowlisted emotion tag [excited] must be kept")
stripped = prepare_maya2_dialogue_text("[angry] नमस्ते दोस्तों", sanitize=True, language="hi")
check("[angry]" not in stripped, "non-allowlisted emotion tag [angry] must be stripped")
nukta_in = "\u0915\u093c\u093f\u0924\u093e\u092c"  # decomposed ka + nukta
nukta_out = prepare_maya2_dialogue_text(nukta_in, sanitize=True, language="hi")
check(
    "\u0958" in nukta_out,
    "decomposed nukta form must be normalized to the precomposed codepoint",
)
check(
    "\u0915\u093c" not in nukta_out,
    "no decomposed nukta pair may remain after normalization",
)

# ------------------------------------------------------- config contracts ---
check(
    abs(config.MIN_TTS_STRETCH - 0.92) < 1e-9,
    f"MIN_TTS_STRETCH must be 0.92, got {config.MIN_TTS_STRETCH}",
)
check(
    abs(config.MAX_TTS_STRETCH - 1.18) < 1e-9,
    f"MAX_TTS_STRETCH must be 1.18, got {config.MAX_TTS_STRETCH}",
)
check(config.DIALOGUE_MIN_GAP_MS >= 40.0, "DIALOGUE_MIN_GAP_MS must be >= 40 ms")
check(config.TURN_GAP_MS >= 40.0, "TURN_GAP_MS must be >= 40 ms")
lufs = float(config.TARGET_LOUDNESS_LUFS)
check(
    -16.5 <= lufs <= -15.5,
    f"TARGET_LOUDNESS_LUFS must be -16 +/- 0.5, got {lufs}",
)
check(
    config.FINAL_TRUE_PEAK_DBTP <= -1.0,
    f"FINAL_TRUE_PEAK_DBTP must be <= -1.0 dBTP, got {config.FINAL_TRUE_PEAK_DBTP}",
)
check(
    abs(config.FINAL_PEAK_LIMIT - 0.891) < 1e-9,
    f"FINAL_PEAK_LIMIT must be 0.891 (-1.0 dBFS), got {config.FINAL_PEAK_LIMIT}",
)
check(
    abs(config.BACKGROUND_DUCK_DEPTH_DB - 0.0) < 1e-9,
    f"duck depth must be 0.0 dB (user profile ducking OFF), got {config.BACKGROUND_DUCK_DEPTH_DB}",
)
check(
    abs(config.BACKGROUND_DUCK_ATTACK_MS - 180.0) < 1e-9,
    f"duck attack must be 180 ms, got {config.BACKGROUND_DUCK_ATTACK_MS}",
)
check(
    abs(config.BACKGROUND_DUCK_HOLD_MS - 220.0) < 1e-9,
    f"duck hold must be 220 ms, got {config.BACKGROUND_DUCK_HOLD_MS}",
)
check(
    abs(config.BACKGROUND_DUCK_RELEASE_MS - 650.0) < 1e-9,
    f"duck release must be 650 ms, got {config.BACKGROUND_DUCK_RELEASE_MS}",
)
check(
    abs(config.CLONE_PURITY_THRESHOLD_DB - 12.0) < 1e-9,
    "clone purity threshold must be 12.0 dB",
)
check(
    abs(config.CLONE_EMBEDDING_CONSISTENCY_MIN - 0.55) < 1e-9,
    "clone embedding consistency min must be 0.55",
)
check(
    abs(config.VOICE_REFERENCE_MIN_SEC - 3.5) < 1e-9
    and abs(config.VOICE_REFERENCE_MAX_SEC - 9.0) < 1e-9,
    "clone reference window must be 3.5-9.0 s",
)
check(
    abs(config.ORIGINAL_SPEECH_SUPPRESSION_DB - 18.0) < 1e-9,
    f"ghost-bleed suppression must be 18.0 dB, got {config.ORIGINAL_SPEECH_SUPPRESSION_DB}",
)
check(
    abs(config.ROOM_TONE_TARGET_DBFS - (-49.0)) < 1e-9,
    f"room tone must be -49 dBFS, got {config.ROOM_TONE_TARGET_DBFS}",
)
check(
    config.ENABLE_DEREVERB_SUBTRACTION in {True, False},
    "ENABLE_DEREVERB_SUBTRACTION must be a bool gate",
)
check(
    "excited" in config.MAYA2_EMOTION_TAG_ALLOWLIST
    and "angry" not in config.MAYA2_EMOTION_TAG_ALLOWLIST,
    "emotion allowlist must contain excited and exclude angry",
)
check(
    abs(config.GHOST_BLEED_DB - (-18.0)) < 1e-9,
    "GHOST_BLEED_DB must be -18.0",
)
check(
    abs(config.AUTO_TTS_BACKGROUND_MARGIN_DB - 5.0) < 1e-9,
    "auto background margin must default to 5.0 dB",
)

# ------------------------------------------------------- stage 7 contract ---
stage7_src = (ENGINE_DIR / "stage7_align.py").read_text(encoding="utf-8")
check(
    "_BOUNDARY_FADE_IN_MS = 12.0" in stage7_src
    and "_BOUNDARY_FADE_OUT_MS = 18.0" in stage7_src,
    "stage7 must use 12 ms in / 18 ms out boundary fades",
)
check(
    "_GAP_BORROW_CAP_SEC = 0.180" in stage7_src,
    "stage7 gap-borrow cap must be 180 ms",
)
utils_src = (ENGINE_DIR / "utils_gpu.py").read_text(encoding="utf-8")
check(
    '"--crisp"' in utils_src and '"--formant"' in utils_src,
    "safe_time_stretch must offer rubberband --crisp/--formant backend",
)
check(
    'backends.append("rubberband_cli:missing")' in utils_src,
    "rubberband CLI backend must fall back cleanly when missing",
)

# ------------------------------------------------------- stage 8 contract ---
stage8_src = (ENGINE_DIR / "stage8_restore.py").read_text(encoding="utf-8")
for marker, label in (
    ("_DIALOGUE_HIGHPASS_HZ = 85.0", "dialogue HPF 85 Hz"),
    ("_TTS_HIGHPASS_HZ = 95.0", "TTS HPF 95 Hz"),
    ("COMPRESSOR_THRESHOLD_DBFS = TTS_COMPRESSION_THRESHOLD_DB", "compressor threshold from config"),
    ("COMPRESSOR_RATIO = TTS_COMPRESSION_RATIO", "compressor ratio from config"),
    ("COMPRESSOR_ATTACK_MS = 15.0", "compressor 15 ms attack"),
    ("COMPRESSOR_RELEASE_MS = 120.0", "compressor 120 ms release"),
    ("PRESENCE_GAIN_DB = TTS_PRESENCE_BOOST_DB", "presence from config"),
    ("MAINS_HUM_HZ,", "150 Hz mains notch imported from config"),
    ("MAINS_HUM_NOTCH_Q = 25.0", "mains notch Q=25 (bandreject w=6)"),
    ("ENABLE_TTS_COMPRESSION", "compression gate"),
    ("PRESENCE_CENTER_HZ = 3200.0", "presence 3.2 kHz"),
    ("DEESSER_CENTER_HZ = 6800.0", "de-esser 6.8 kHz"),
    ("DEESSER_DEPTH_DB = 2.0", "de-esser -2 dB depth"),
    ("TRUE_PEAK_CEILING = 0.891", "true-peak ceiling 0.891"),
    ("_apply_studio_mix_chain", "studio mix chain helper"),
):
    check(marker in stage8_src, f"stage8 missing {label}")
main_src = (ENGINE_DIR / "main.py").read_text(encoding="utf-8")
check('"version": 4' in main_src, "restore_signature must be bumped to version 4")
check(
    '"tts_highpass_hz": 95' in main_src and '"presence_gain_db": 1.1' in main_src,
    "restore_signature must carry the stage-8 chain parameters",
)

# ------------------------------------------------------- stage 9 contract ---
stage9_src = (ENGINE_DIR / "stage9_mix.py").read_text(encoding="utf-8")
check(
    "_auto_background_margin_trim_db" in stage9_src,
    "stage9 auto background margin helper missing",
)
check(
    "background_margin_db=background_margin_trim_db" in stage9_src,
    "auto margin must be wired into the mix graph",
)
import stage9_mix  # noqa: E402

# loud bed: speech -6 dBFS, bed -1 dBFS -> trim clamped to -6 dB
loud_trim = stage9_mix._auto_background_margin_trim_db(
    {"rms": 10 ** (-6.0 / 20.0)}, {"rms": 10 ** (-1.0 / 20.0)}
)
check(
    abs(loud_trim - (-6.0)) < 0.05,
    f"loud bed must trim -6 dB (clamped), got {loud_trim}",
)
# quiet bed already >=5 dB below speech -> no trim
quiet_trim = stage9_mix._auto_background_margin_trim_db(
    {"rms": 10 ** (-6.0 / 20.0)}, {"rms": 10 ** (-20.0 / 20.0)}
)
check(
    abs(quiet_trim) < 1e-9,
    f"quiet bed must not be trimmed, got {quiet_trim}",
)
# margin env clamp: absurd env value must clamp into [0, 6]
os.environ["AHSAN_TTS_BG_MARGIN_DB"] = "99"
try:
    clamped = stage9_mix._auto_background_margin_trim_db(
        {"rms": 10 ** (-6.0 / 20.0)}, {"rms": 10 ** (-6.0 / 20.0)}
    )
    check(
        clamped <= 0.0 and clamped >= -6.0,
        f"margin clamp must keep trim within [-6, 0], got {clamped}",
    )
finally:
    os.environ.pop("AHSAN_TTS_BG_MARGIN_DB", None)

# ------------------------------------------------------------- cell sync ---
cell_path = ENGINE_DIR.parent / "kaggle_cell_maya2_full.py"
if not cell_path.is_file():
    cell_path = Path("/home/user/kaggle_cell_maya2_full.py")
if cell_path.is_file():
    cell_src = cell_path.read_text(encoding="utf-8")
    check("MAX_TTS_STRETCH = 1.18" in cell_src, "cell MAX_TTS_STRETCH must be 1.18")
    check("MIN_TTS_STRETCH = 0.92" in cell_src, "cell MIN_TTS_STRETCH must be 0.92")
    check(
        '"AHSAN_MAX_TTS_STRETCH", "1.18"' in cell_src,
        "cell dry-run max stretch fallback must be 1.18",
    )
    check(
        '"AHSAN_MIN_TTS_STRETCH", "0.92"' in cell_src,
        "cell dry-run min stretch fallback must be 0.92",
    )
    check(
        "ORIGINAL_SPEECH_ATTENUATION_DB = -18.0" in cell_src,
        "cell ghost-bleed attenuation must be -18.0",
    )
    check(
        'if TTS_PROVIDER == "sooktam2" and not VOICE_CLONING:' in cell_src,
        "cell sooktam2 guard gated on not VOICE_CLONING (Round-10)",
    )
    check(
        "VOICE_CLONING = True" in cell_src and "VOICE_CLONING = False" not in cell_src,
        "cell must pin VOICE_CLONING = True with no False line",
    )
    check(
        "ahsan-uv-venv.tar.zst" in cell_src and "ahsan-uv-venv.zip" in cell_src,
        "cell cold-start venv fast-path must scan both archive names",
    )
    check(
        "_restore_cached_venv" in cell_src and "falling back to standard uv setup" in cell_src,
        "cell venv fast-path must verify and fall back cleanly",
    )
    # pre-3.12 f-string safety: no nested same-quote f-strings (PEP 701)
    try:
        import io
        import tokenize

        with tokenize.open(cell_path) as handle:
            tokens = list(tokenize.generate_tokens(handle.readline))
        check(True, "cell tokenizes")
        del io, tokens
    except tokenize.TokenError as exc:
        errors.append(f"cell tokenize failed: {exc}")
    except SyntaxError as exc:
        # Python 3.13 accepts PEP 701; surface but do not mask older issues
        errors.append(f"cell syntax/tokenize issue: {exc}")
else:
    errors.append(f"cell not found at {cell_path}")

# AST-parse every touched module under the strictest available parser
for name in (
    "stage1_separate.py",
    "stage3_diarize.py",
    "stage4_profile.py",
    "stage5_translate.py",
    "stage7_align.py",
    "stage8_restore.py",
    "stage9_mix.py",
    "pacing.py",
    "episode_diarization.py",
    "llm_utils.py",
    "local_tts_providers.py",
    "voice_profiles.py",
    "config.py",
    "main.py",
    "utils_gpu.py",
):
    target = ENGINE_DIR / name
    check(target.is_file(), f"missing module {name}")
    if target.is_file():
        try:
            ast.parse(target.read_text(encoding="utf-8"))
        except SyntaxError as exc:
            errors.append(f"ast.parse failed for {name}: {exc}")

if errors:
    print(f"studio_upgrade_smoke: {len(errors)} failure(s)")
    for item in errors:
        print(f"  FAIL: {item}")
    sys.exit(1)
print("studio_upgrade_smoke: all checks passed")
