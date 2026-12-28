#!/usr/bin/env python3
"""Round-11 verification: ten additive theatrical-realism engines.

Checks (deterministic; no network, no GPU, no TTS, no ffmpeg):
  * theatrical_realism.py exists, compiles, exposes every engine helper and
    the pure helpers behave (finite-safe fallbacks);
  * all ten ENABLE_* flags + DRAMATIC_RERANK_CANDIDATES exist in config.py,
    the outer cell (definition + os.environ export + RUN_CONFIG_SETTINGS +
    HTML summary section), and default ON;
  * every stage hook (1-9) is present and gated;
  * mandated fixes: line-79 comment 95/85 Hz, TTS_DRY_RUN fallback defaults
    95.0/85.0;
  * zero-deletion: base47 snapshot (if present) is a subset of the payload.
Exits non-zero on failure.
"""
from __future__ import annotations

import ast
import io
import subprocess
import sys
import zipfile
from pathlib import Path


def _engine_dir() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent, here.parent / "ahsan_pipeline"):
        if (candidate / "config.py").is_file() and (candidate / "main.py").is_file():
            return candidate
    raise SystemExit("engine tree not found")


ENGINE = _engine_dir()
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

FLAGS = [
    "ENABLE_ROOM_REVERB_MATCHING",
    "ENABLE_PROSODY_CONTOUR_TRANSFER",
    "ENABLE_HONORIFIC_LEDGER",
    "ENABLE_SPECTRAL_DUCKING",
    "ENABLE_BREATH_SYNTHESIS",
    "ENABLE_PERSPECTIVE_FILTERING",
    "ENABLE_MORAE_BUDGETING",
    "ENABLE_CROWD_PASSTHROUGH",
    "ENABLE_PHONETIC_LEXICON",
    "ENABLE_DRAMATIC_RERANKING",
]

FAILURES: list[str] = []


def check(ok: bool, label: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    if not ok:
        FAILURES.append(label)


def main() -> int:
    cell_path = ENGINE.parent / "kaggle_cell_maya2_full.py"
    cell = cell_path.read_text(encoding="utf-8") if cell_path.is_file() else ""
    check(bool(cell), f"cell file present ({cell_path.name})")

    # ---- module presence + engine helpers ----
    mod_path = ENGINE / "theatrical_realism.py"
    check(mod_path.is_file(), "theatrical_realism.py present in tree")
    mod_src = mod_path.read_text(encoding="utf-8") if mod_path.is_file() else ""
    try:
        ast.parse(mod_src)
        compile(mod_src, str(mod_path), "exec")
        mod_ok = True
    except SyntaxError:
        mod_ok = False
    check(mod_ok, "theatrical_realism.py parses + compiles")
    engine_helpers = [
        "estimate_rt60_proxy", "reverb_wet_pct", "build_aecho_send",
        "profile_room_reverb",
        "estimate_f0_series", "extract_prosody_features", "classify_energy_tag",
        "modulate_emotion_tags",
        "build_rolling_window", "register_for", "attach_honorific_context",
        "honorific_prompt_suffix",
        "build_spectral_duck_filter",
        "harvest_breath_clips", "synthesize_breath_fallback",
        "should_insert_breath", "prepend_breath",
        "spectral_roll_off_hz", "classify_perspective", "perspective_filter_spec",
        "apply_perspective_filter",
        "morae_weight", "duration_budget_ok",
        "detect_crowd_intervals", "crowd_route_spec", "build_crowd_filter",
        "extract_proper_nouns", "apply_phonetic_lexicon",
        "is_dramatic_line", "dramatic_take_count", "score_dramatic_take",
        "select_best_take",
    ]
    missing = [h for h in engine_helpers if f"def {h}" not in mod_src]
    check(not missing, f"all engine helpers present (missing={missing})")

    # ---- functional smokes (finite-safe) ----
    import theatrical_realism as tr

    check(0.08 <= tr.estimate_rt60_proxy([], 48000) <= 3.5, "rt60 fallback finite")
    check(5.0 <= tr.reverb_wet_pct(99.0) <= 16.0, "wet pct clamped 5-16")
    check(isinstance(tr.build_aecho_send(9.5, 1.2), str), "aecho send built")
    check(tr.build_aecho_send(float("nan"), 1.0) is not None, "aecho nan-safe")
    check(tr.classify_energy_tag(-12.0) == "whispers", "whispers below -8 dB")
    check(tr.classify_energy_tag(7.5, -20.0) == "frustrated",
          "frustrated above +6 dB with falling F0")
    check(tr.classify_energy_tag(7.5, 20.0) == "excited",
          "excited above +6 dB with rising F0")
    tags = tr.modulate_emotion_tags(["laughs"], -12.0, allowlist=["whispers"])
    check(tags == ["laughs", "whispers"], "tag modulation additive-only")
    window = tr.build_rolling_window([{"index": i} for i in range(9)], 4)
    check(len(window) == 5, "5-line rolling window")
    check(tr.register_for("senior") == "aap", "senior -> aap")
    ledger = tr.attach_honorific_context(
        [{"index": 0, "speaker_id": "a"}, {"index": 1, "speaker_id": "b"}],
        {"b": {"detected_gender": "female"}},
    )
    check(isinstance(ledger, dict) and ledger, "honorific ledger built")
    duck = tr.build_spectral_duck_filter(7.5)
    check(isinstance(duck, str) and "sidechaincompress" in duck
          and "highpass=f=300" in duck and "lowpass=f=4500" in duck,
          "spectral duck carves 300-4500 Hz")
    check(tr.build_spectral_duck_filter(float("nan")) is not None, "duck nan-safe")
    import numpy as np
    breath = tr.synthesize_breath_fallback(48000)
    check(breath.shape[0] >= 8 and breath.shape[1] == 2, "breath stereo shape")
    peak_db = 20 * np.log10(max(float(np.max(np.abs(breath))), 1e-9))
    check(abs(peak_db - (-34.0)) < 0.6, f"breath -34 dBFS (got {peak_db:.1f})")
    check(tr.should_insert_breath(0.3, 4.0, speech_sec=2.0) is True,
          "breath gate: long turn + gap")
    check(tr.should_insert_breath(0.05, 4.0, speech_sec=2.0) is False,
          "breath gate: no gap -> no breath")
    check(tr.classify_perspective(0.02, 1800.0) == "distant_offscreen",
          "distant classification")
    check(tr.perspective_filter_spec("distant_offscreen")["lowpass_hz"] == 5200.0,
          "distant LPF 5.2 kHz")
    check(tr.perspective_filter_spec("closeup") is None, "closeup has no filter")
    check(tr.morae_weight("", "hi") == 0.0, "morae empty-safe")
    hi_short = tr.morae_weight("कल", "hi")
    hi_long = tr.morae_weight("काल", "hi")
    check(hi_long > hi_short, "long matra weighs more than short")
    check(tr.morae_weight("हाँ।", "hi") >= tr.morae_weight("हाँ", "hi"),
          "clause pause adds 2.2")
    check(tr.duration_budget_ok(3.0, 3.0) is True, "budget 1.00x ok")
    check(tr.duration_budget_ok(2.0, 3.0) is False, "budget 0.67x rejected")
    crowd = tr.detect_crowd_intervals([
        {"start": 0, "end": 2, "speaker": "a"},
        {"start": 0, "end": 2, "speaker": "b"},
        {"start": 0, "end": 2, "speaker": "c"},
    ])
    check(len(crowd) == 1 and crowd[0]["reason"] == "simultaneous_speakers",
          "3-speaker crowd detected")
    spec = tr.crowd_route_spec()
    check(spec["trim_db"] == -9.5 and spec["lowpass_hz"] == 2800.0,
          "crowd route -9.5 dB / 2.8 kHz")
    check(isinstance(tr.build_crowd_filter(crowd), str), "crowd filter built")
    nouns = tr.extract_proper_nouns(["Aarav met Meera", "Aarav left", "Meera stayed"])
    check("Aarav" in nouns and "Meera" in nouns, "proper nouns extracted")
    check(tr.apply_phonetic_lexicon("Aarav", {"Aarav": "आरव"}) == "आरव",
          "lexicon substitution")
    check(tr.apply_phonetic_lexicon("Aarav", None) == "Aarav", "lexicon no-op safe")
    check(tr.is_dramatic_line("Run!") is True, "dramatic: exclamation")
    check(tr.is_dramatic_line("ok") is False, "not dramatic: plain")
    check(tr.dramatic_take_count(enabled=True, candidates=2, headroom_ok=True,
                                 dramatic=True) == 2, "2 takes when healthy")
    check(tr.dramatic_take_count(enabled=True, candidates=2, headroom_ok=False,
                                 dramatic=True) == 1, "1 take without headroom")
    score = tr.score_dramatic_take(0.9, 1.0, 0.7)
    check(0.0 < score <= 1.0, "take score in (0,1]")
    check(tr.select_best_take([0.5, 0.9, 0.7]) == 1, "argmax take")
    check(tr.select_best_take([]) == 0, "empty scores -> 0")

    # ---- flags in config.py (defaults ON) ----
    cfg_src = (ENGINE / "config.py").read_text(encoding="utf-8")
    missing_flags = [f for f in FLAGS if f not in cfg_src]
    check(not missing_flags, f"config.py carries all 10 flags (missing={missing_flags})")
    check("DRAMATIC_RERANK_CANDIDATES" in cfg_src, "config has rerank candidates")
    import config
    off = [f for f in FLAGS if not getattr(config, f, False)]
    check(off == ["ENABLE_SPECTRAL_DUCKING"], f"flags default ON except user-profile spectral ducking OFF (off={off})")
    check(getattr(config, "DRAMATIC_RERANK_CANDIDATES", 0) == 2,
          "candidates default 2")
    # env override functional (one flag)
    env = dict(__import__("os").environ)
    env["AHSAN_ENABLE_CROWD_PASSTHROUGH"] = "0"
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import config; "
        "assert config.ENABLE_CROWD_PASSTHROUGH is False; print('flag-off-ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code, str(ENGINE)],
                          capture_output=True, text=True, env=env, timeout=120)
    check(proc.returncode == 0 and "flag-off-ok" in proc.stdout,
          f"env override disables a flag ({proc.stderr.strip()[-140:]})")

    # ---- flags in outer cell: definition + env + RUN_CONFIG + card ----
    for f in FLAGS:
        if f"={f} =" in cell or f"{f} = " not in cell:
            pass
    def_missing = [f for f in FLAGS if f"{f} = _theatrical_flag" not in cell]
    check(not def_missing, f"cell defines all flags (missing={def_missing})")
    env_missing = [f for f in FLAGS
                   if f'os.environ["AHSAN_{f}"]' not in cell]
    check(not env_missing, f"cell exports all flags to os.environ (missing={env_missing})")
    rc_missing = [f for f in FLAGS
                  if f'"{f.lower()}": {f}' not in cell]
    check(not rc_missing, f"RUN_CONFIG_SETTINGS carries all flags (missing={rc_missing})")
    check('"dramatic_rerank_candidates": DRAMATIC_RERANK_CANDIDATES' in cell,
          "RUN_CONFIG carries rerank candidates")
    check("Theatrical realism (Round 11)" in cell,
          "HTML summary has Theatrical realism section")
    check("DRAMATIC_RERANK_CANDIDATES = int(" in cell,
          "cell defines DRAMATIC_RERANK_CANDIDATES")

    # ---- mandated fixes ----
    check("guarded 95/85 Hz TTS/dialogue high-pass" in cell,
          "line-79 comment fixed to 95/85 Hz")
    check('AHSAN_TTS_HIGHPASS_HZ", "95.0") or 95.0' in cell,
          "TTS dry-run fallback default 95.0")
    check('AHSAN_DIALOGUE_HIGHPASS_HZ", "85.0") or 85.0' in cell,
          "dialogue dry-run fallback default 85.0")
    check('80.0") or 80.0' not in cell and '75.0") or 75.0' not in cell,
          "stale 80/75 dry-run fallbacks removed")

    # ---- stage hooks (all gated) ----
    hooks = {
        "stage1_separate.py": [
            "Round-11 theatrical hooks",
            "room_reverb_profile.json",
            "breath_clips.json",
            "if ENABLE_ROOM_REVERB_MATCHING or ENABLE_BREATH_SYNTHESIS:",
        ],
        "stage4_profile.py": [
            "Round-11 theatrical hooks",
            "prosody_contour.json",
            "perspective_map.json",
            "crowd_intervals.json",
        ],
        "stage5_translate.py": [
            "relationship_honorific_map.json",
            'prompt["honorific_guidance"]',
            "morae_budget_report.json",
            "proper_nouns_phonetic.json",
        ],
        "stage6_tts.py": [
            "_theatrical_prepare_tts_text",
            "_theatrical_best_of_n",
            "_theatrical_should_rerank",
        ],
        "stage7_align.py": [
            "Round-11 theatrical hook",
            "_tr_should_breath",
            "_tr_prepend_breath",
        ],
        "stage8_restore.py": [
            "_theatrical_apply_perspective",
            "_theatrical_room_send",
            "ENABLE_PERSPECTIVE_FILTERING:",
            "ENABLE_ROOM_REVERB_MATCHING:",
        ],
        "stage9_mix.py": [
            "_theatrical_spectral_ducked_fragment",
            "spectral_duck",
            "crowd_alive",
            "variant_specs + tuple(_tr_extra_variants)",
        ],
    }
    for name, needles in hooks.items():
        text = (ENGINE / name).read_text(encoding="utf-8")
        missing = [nd for nd in needles if nd not in text]
        check(not missing, f"{name} hooks present (missing={missing})")
        try:
            ast.parse(text.replace("\r\n", "\n"))
            ok = True
        except SyntaxError:
            ok = False
        check(ok, f"{name} still parses")

    # ---- zero-deletion quick check (base47 snapshot vs tree) ----
    base_dir = ENGINE.parent / "base47_snapshot"
    if base_dir.is_dir():
        base_files = {
            p.name for p in base_dir.rglob("*.py")
            if p.name != "_base_cell.py"
        }
        tree_files = {p.name for p in ENGINE.rglob("*.py")}
        tree_files |= {p.name for p in (ENGINE.parent / "tests").rglob("*.py")}
        missing_files = sorted(base_files - tree_files)
        check(not missing_files, f"all base files survive (missing={missing_files})")
        # top-level def/class preservation on shared modules
        deleted = []
        for base_file in sorted(base_files):
            base_path = base_dir / base_file
            tree_path = ENGINE / base_file
            if not base_path.is_file() or not tree_path.is_file():
                continue
            try:
                base_tree = ast.parse(base_path.read_text(encoding="utf-8"))
                new_tree = ast.parse(tree_path.read_text(encoding="utf-8"))
            except SyntaxError:
                continue
            def names(tree):
                out = set()
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        out.add(node.name)
                return out
            gone = names(base_tree) - names(new_tree)
            if gone:
                deleted.append(f"{base_file}:{sorted(gone)}")
        check(not deleted, f"zero deleted top-level symbols (deleted={deleted})")
    else:
        check(True, "base47 snapshot absent (zero-deletion enforced by gate script)")

    # ---- zero-regression spot checks ----
    for needle in (
        "VOICE_CLONING = True",
        "Qwen/Qwen3-14B",
        "ENABLE_AV_DIARIZATION_MERGE = True",
        "ENABLE_NONVERBAL_VOCAL_PASSTHROUGH = True",
        "DUCK_LOOKAHEAD_MS = 0.0",
        "OVERRUN_LADDER = True",
        "_post_encode_tp_check",
        'if TTS_PROVIDER == "sooktam2" and not VOICE_CLONING:',
        "MAYA2_SAVE_RAW_OUTPUT = (RUN_MODE == 3)",
        'os.environ["AHSAN_LLM_GPU_RESERVE_GIB"] = "2.2"',
    ):
        check(needle in cell, f"no-regression: {needle}")

    if FAILURES:
        print(f"theatrical_realism_test: {len(FAILURES)} FAILURES")
        return 1
    print("theatrical_realism_test: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
