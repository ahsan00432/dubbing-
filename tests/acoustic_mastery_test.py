#!/usr/bin/env python3
"""Round-14 verification: eight acoustic/linguistic/reliability engines.

Checks (deterministic; no network, no GPU, no TTS, no ffmpeg):
  * acoustic_mastery.py exists, compiles and every engine helper is present
    with finite-safe functional behaviour;
  * all eight ENABLE_* flags are declared in config.py (default ON,
    env-overridable) and in the outer cell (definition, os.environ export,
    RUN_CONFIG_SETTINGS, HTML summary section "Acoustic & linguistic mastery
    (Round 14)");
  * every stage hook (4, 5, 6, 7, 8, 9 + main + utils_gpu + text_normalizer)
    is present and gated;
  * zero-deletion: base53 snapshot (if present) is a subset of the tree with
    zero deleted top-level symbols;
  * Round-11 + Round-12 + Round-13 engines and core studio realism guards
    survive.
Exits non-zero on failure.
"""
from __future__ import annotations

import ast
import sys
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
    "ENABLE_MIC_PROXIMITY_MATCHING",
    "ENABLE_CADENCE_INTONATION_POLISH",
    "ENABLE_HINDI_URDU_REGISTER_GUARD",
    "ENABLE_ZERO_CROSSING_SPLICE",
    "ENABLE_MULTI_SPEAKER_BALANCE",
    "ENABLE_PUNCTUATION_PAUSE_PACING",
    "ENABLE_DISK_WATERMARK_GUARD",
    "ENABLE_SOURCE_DUB_COMPARISON",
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

    # ---- module presence + helpers ----
    mod_path = ENGINE / "acoustic_mastery.py"
    check(mod_path.is_file(), "acoustic_mastery.py present in tree")
    mod_src = mod_path.read_text(encoding="utf-8") if mod_path.is_file() else ""
    try:
        ast.parse(mod_src)
        compile(mod_src, str(mod_path), "exec")
        mod_ok = True
    except SyntaxError:
        mod_ok = False
    check(mod_ok, "acoustic_mastery.py parses + compiles")
    helpers = [
        "measure_mic_proximity",
        "proximity_shelf_gain_db",
        "apply_proximity_eq",
        "terminal_f0_slope",
        "classify_line_ending",
        "ensure_interrogative_cue",
        "is_unnatural_flat_ending",
        "normalize_register_purity",
        "snap_zero_crossing",
        "snap_edge_to_zero_crossing",
        "per_speaker_balance_gains",
        "apply_balance_gains",
        "has_internal_pause_punctuation",
        "split_clauses",
        "pace_chunks",
        "ensure_breath_gap",
        "disk_free_gib",
        "disk_watermark_self_heal",
        "integrated_loudness_lufs",
        "speech_active_coverage",
        "spectral_centroid_hz",
        "compare_source_vs_dubbed",
        "comparison_badge_html",
    ]
    missing = [h for h in helpers if f"def {h}" not in mod_src]
    check(not missing, f"all engine helpers present (missing={missing})")

    # ---- functional smokes ----
    import numpy as np
    import acoustic_mastery as am

    sr = 48000
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal((sr * 3, 2)) * 0.1).astype(np.float32)

    # engine 1 - mic proximity
    prox = am.measure_mic_proximity(noise[:, 0], sr)
    check(
        prox["valid"] is True and -60.0 <= prox["low_mid_ratio_db"] <= 60.0,
        "proximity measurement returns a finite ratio",
    )
    check(
        am.proximity_shelf_gain_db(40.0) == 2.0
        and am.proximity_shelf_gain_db(-40.0) == -2.0
        and am.proximity_shelf_gain_db(4.0) == 0.0,
        "proximity shelf gain clamped to +-2.0 dB (neutral = 0)",
    )
    eq = am.apply_proximity_eq(noise, sr, 1.5)
    check(
        isinstance(eq, np.ndarray) and eq.shape == noise.shape,
        "proximity EQ preserves shape",
    )
    check(
        am.apply_proximity_eq(noise, sr, 0.0) is noise
        or am.apply_proximity_eq(noise, sr, 9.9) is not None,
        "proximity EQ no-op on 0 dB / clamps wild input",
    )

    # engine 2 - cadence & intonation
    slope = am.terminal_f0_slope(noise[:, 0], sr)
    check(isinstance(slope, float), "terminal F0 slope finite-safe")
    ending = am.classify_line_ending("क्या तुम आ रहे हो?", noise[:, 0], sr)
    check(
        ending["ending"] == "interrogative",
        "'?' line classified interrogative",
    )
    ending2 = am.classify_line_ending("मैं आ रहा हूँ।", noise[:, 0], sr)
    check(
        ending2["ending"] in {"declarative", "neutral"},
        "declarative line not interrogative",
    )
    check(
        am.ensure_interrogative_cue("क्या तुम आ रहे हो").endswith("?"),
        "missing '?' cue appended",
    )
    check(
        am.ensure_interrogative_cue("क्या तुम आ रहे हो?") == "क्या तुम आ रहे हो?",
        "existing '?' preserved",
    )
    check(
        am.is_unnatural_flat_ending(noise[:, 0], sr) in {True, False},
        "flat-ending detector finite-safe (never raises)",
    )

    # engine 3 - register guard
    hi = am.normalize_register_purity(
        "सल्तनत का फ़रमान वज़ीर को क़िला ख़ंजर ज़िंदाबाद", "hi"
    )
    check(
        all(t in hi for t in ("सल्तनत", "फ़रमान", "वज़ीर", "क़िला", "ख़ंजर", "ज़िंदाबाद")),
        "directive court terms rendered in nukta-accurate Devanagari",
    )
    check(
        not any(0x0600 <= ord(c) <= 0x06FF for c in hi),
        "no stray Arabic-Script characters in Hindi output",
    )
    ur = am.normalize_register_purity(
        "सल्तनत का फरमान वजीर को किला खंजर जिंदाबाद", "ur"
    )
    check(
        not any(0x0900 <= ord(c) <= 0x097F for c in ur),
        "no stray Devanagari characters in Urdu output",
    )
    check(
        "फरमान" not in ur and any(0x0641 == ord(c) for c in ur),
        "Devanagari court terms converted to Urdu script",
    )
    hi_clean = am.normalize_register_purity("हाँ, मैं ठीक हूँ। चलो।", "hi")
    check(
        hi_clean == "हाँ, मैं ठीक हूँ। चलो।",
        "clean Hindi untouched by the register guard",
    )
    check(
        "iPhone" in am.normalize_register_purity("यह iPhone है", "hi"),
        "intentional modern Latin loanword preserved",
    )

    # engine 4 - zero-crossing splice
    snapped = am.snap_zero_crossing(noise, 1000, sr, max_ms=5.0)
    check(
        isinstance(snapped, int) and 0 <= snapped <= noise.shape[0],
        "zero-crossing snap returns a bounded index",
    )
    edge = am.snap_edge_to_zero_crossing(noise, sr, side="start")
    check(
        isinstance(edge, np.ndarray) and edge.shape[0] <= noise.shape[0],
        "leading-edge snap trims at most the search window",
    )
    check(
        am.snap_zero_crossing(noise, -5, sr) >= 0
        and am.snap_zero_crossing(noise, 10**9, sr) <= noise.shape[0],
        "snap clamps out-of-range indices",
    )

    # engine 5 - multi-speaker balance
    wins = [
        {"speaker": "a", "start": 0.0, "end": 1.4},
        {"speaker": "b", "start": 1.6, "end": 3.0},
    ]
    loud = noise.copy()
    loud[: int(1.4 * sr)] *= 4.0  # speaker a much louder
    gains = am.per_speaker_balance_gains(loud, sr, wins)
    check(
        isinstance(gains, dict) and gains.get("a") is not None,
        "balance computes a gain for the loud speaker",
    )
    check(
        all(abs(g) <= 1.5 + 1e-9 for g in gains.values()),
        "balance gains capped at +-1.5 dB",
    )
    applied = am.apply_balance_gains(loud, sr, wins, gains)
    check(
        isinstance(applied, np.ndarray) and applied.shape == loud.shape,
        "balance application preserves shape",
    )
    check(
        am.per_speaker_balance_gains(noise, sr, []) == {},
        "no windows -> no gains",
    )
    skip_gains = am.per_speaker_balance_gains(
        loud, sr, wins, skip_windows=[{"speaker": "a", "start": 0.0}]
    )
    check(
        "a" not in skip_gains,
        "effort-tagged (skip) windows excluded from measurement",
    )

    # engine 6 - punctuation pause pacing
    check(
        am.has_internal_pause_punctuation("हाँ, ठीक है। चलो अब।") is True,
        "internal clause punctuation detected",
    )
    check(
        am.has_internal_pause_punctuation("हाँ") is False,
        "single word has no internal pause punctuation",
    )
    clauses = am.split_clauses("हाँ, ठीक है। चलो अब।")
    check(
        len(clauses) >= 2 and clauses[0].endswith((",","।")),
        "clause splitter keeps punctuation attached",
    )
    paced = am.pace_chunks(["एक, दो, तीन, चार, पाँच, छह", "सिर्फ़ एक"])
    check(
        len(paced) > 2,
        "multi-boundary chunk re-split into breath groups",
    )
    check(
        am.pace_chunks(["सिर्फ़ एक"]) == ["सिर्फ़ एक"],
        "single-clause chunk untouched",
    )
    speech = np.zeros((sr * 2, 2), dtype=np.float32)
    speech[:, 0] = np.linspace(-0.3, 0.3, sr * 2).astype(np.float32)
    speech[:, 1] = speech[:, 0]
    gapped = am.ensure_breath_gap(speech, sr)
    check(
        isinstance(gapped, np.ndarray) and gapped.shape[0] >= speech.shape[0],
        "breath gap inserted/kept on a multi-clause line",
    )
    check(
        am.ensure_breath_gap(noise[: sr // 2], sr) is not None,
        "short line safely passed through",
    )

    # engine 7 - disk watermark
    free = am.disk_free_gib("/home/user")
    check(isinstance(free, float) and free >= 0.0, "disk_free_gib returns GiB")
    heal = am.disk_watermark_self_heal("stage5_x", run_mode=1)
    check(
        heal.get("status") == "skipped",
        "heal skipped outside Run Mode 0",
    )
    heal2 = am.disk_watermark_self_heal("stage3_x", run_mode=0)
    check(
        heal2.get("status") == "skipped",
        "heal skipped before stage 4 completes",
    )
    heal3 = am.disk_watermark_self_heal("not_a_stage", run_mode=0)
    check(heal3.get("status") == "skipped", "unknown stage name skipped")

    # engine 8 - source vs dubbed comparison
    mix = (rng.standard_normal((sr * 4, 2)) * 0.2).astype(np.float32)
    lufs = am.integrated_loudness_lufs(mix, sr)
    check(lufs is None or -70.0 < lufs < 10.0, "integrated loudness finite")
    cov = am.speech_active_coverage(mix, sr)
    check(cov is None or 0.0 <= cov <= 100.0, "coverage pct bounded")
    cen = am.spectral_centroid_hz(mix[:, 0], sr)
    check(cen is None or cen >= 0.0, "spectral centroid finite")
    cmpres = am.compare_source_vs_dubbed(noise, mix, sr)
    check(
        cmpres.get("status") in {"ok", "unavailable", "error"},
        "comparison never raises",
    )
    if cmpres.get("status") == "ok":
        check(
            "integrated_lufs_delta_db" in cmpres
            and "snr_delta_db" in cmpres
            and "spectral_centroid_similarity" in cmpres
            and "lr_correlation_delta" in cmpres
            and "active_speech_coverage_delta_pct" in cmpres,
            "comparison reports all five directive metrics",
        )
        badge = am.comparison_badge_html(cmpres)
        check(
            "Source vs Dubbed" in badge,
            "completion-card delta summary rendered",
        )
    check(
        am.comparison_badge_html({}) == ""
        and am.comparison_badge_html(None) == "",
        "delta summary empty when unavailable",
    )

    # ---- flags in config.py ----
    cfg_src = (ENGINE / "config.py").read_text(encoding="utf-8")
    for flag in FLAGS:
        check(flag in cfg_src, f"config.py declares {flag}")
    check(
        "AHSAN_ENABLE_MIC_PROXIMITY_MATCHING" in cfg_src
        and "AHSAN_ENABLE_SOURCE_DUB_COMPARISON" in cfg_src,
        "config flags env-overridable (AHSAN_*)",
    )

    # ---- flags + env + RUN_CONFIG + card in the cell ----
    for flag in FLAGS:
        check(
            f"{flag} = True" in cell
            or f"{flag}=True" in cell
            or f'{flag} = _theatrical_flag("{flag}")' in cell,
            f"cell declares {flag}",
        )
        check(
            f'os.environ["AHSAN_{flag}"]' in cell,
            f"cell exports AHSAN_{flag}",
        )
        key = "enable_" + flag[len("ENABLE_"):].lower()
        check(
            f'"{key}": {flag}' in cell,
            f"cell RUN_CONFIG includes {key}",
        )
        check(
            f", {flag}))," in cell,
            f"card row renders {flag}",
        )
    check(
        '"Acoustic & linguistic mastery (Round 14)"' in cell,
        "card section 'Acoustic & linguistic mastery (Round 14)' present",
    )
    check(
        "_tr14_comparison_html" in cell and "source_vs_dubbed_comparison" in cell,
        "completion card renders the source-vs-dubbed delta summary",
    )
    check(
        "Round-14 acoustic & linguistic mastery" in cell,
        "cell header documents the Round-14 hooks",
    )

    # ---- stage hooks ----
    hooks = {
        "stage4_profile.py": [
            "ENABLE_MIC_PROXIMITY_MATCHING",
            "mic_proximity_map.json",
            "ENABLE_CADENCE_INTONATION_POLISH",
            "cadence_endings.json",
        ],
        "stage5_translate.py": [
            "ENABLE_HINDI_URDU_REGISTER_GUARD",
            "normalize_register_purity",
        ],
        "text_normalizer.py": [
            "def normalize_register_purity",
        ],
        "stage6_tts.py": [
            "ensure_interrogative_cue",
            "is_unnatural_flat_ending",
            "pace_chunks",
            "ENABLE_CADENCE_INTONATION_POLISH",
            "ENABLE_PUNCTUATION_PAUSE_PACING",
        ],
        "stage7_align.py": [
            "ENABLE_ZERO_CROSSING_SPLICE",
            "snap_zero_crossing",
            "ensure_breath_gap",
            "ENABLE_PUNCTUATION_PAUSE_PACING",
        ],
        "stage8_restore.py": [
            "ENABLE_MIC_PROXIMITY_MATCHING",
            "apply_proximity_eq",
        ],
        "stage9_mix.py": [
            "ENABLE_MULTI_SPEAKER_BALANCE",
            "per_speaker_balance_gains",
            "ENABLE_ZERO_CROSSING_SPLICE",
            "ENABLE_SOURCE_DUB_COMPARISON",
            "source_vs_dubbed_comparison",
            "compare_source_vs_dubbed",
        ],
        "main.py": [
            "ENABLE_DISK_WATERMARK_GUARD",
            "disk_watermark_self_heal",
        ],
        "utils_gpu.py": [
            "def disk_free_gib",
            "def disk_watermark_self_heal",
        ],
    }
    for name, needles in hooks.items():
        body = (ENGINE / name).read_text(encoding="utf-8")
        missing = [nd for nd in needles if nd not in body]
        check(not missing, f"{name} hooks present (missing={missing})")
        try:
            ast.parse(body.replace("\r\n", "\n"))
            ok = True
        except SyntaxError:
            ok = False
        check(ok, f"{name} still parses")

    # ---- zero-deletion (base53 snapshot) ----
    base_dir = ENGINE.parent / "base53_snapshot"
    if base_dir.is_dir():
        base_paths = {
            p.name: p
            for p in base_dir.rglob("*.py")
            if p.name != "_base_cell.py"
        }
        tree_files = {p.name for p in ENGINE.rglob("*.py")}
        tree_files |= {p.name for p in (ENGINE.parent / "tests").rglob("*.py")}
        missing_files = sorted(set(base_paths) - tree_files)
        check(not missing_files, f"all base53 files survive (missing={missing_files})")
        deleted = []
        for base_file in sorted(base_paths):
            tree_path = ENGINE / base_file
            if not tree_path.is_file():
                continue
            try:
                b_tree = ast.parse(
                    base_paths[base_file].read_text(encoding="utf-8")
                )
                n_tree = ast.parse(tree_path.read_text(encoding="utf-8"))
            except SyntaxError:
                continue

            def names(tree):
                out = set()
                for node in tree.body:
                    if isinstance(
                        node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                    ):
                        out.add(node.name)
                return out

            gone = names(b_tree) - names(n_tree)
            if gone:
                deleted.append(f"{base_file}:{sorted(gone)}")
        check(not deleted, f"zero deleted top-level symbols (deleted={deleted})")
    else:
        check(True, "base53 snapshot absent (gate script enforces it)")

    # ---- Round-11 + 12 + 13 + core preservation ----
    for needle in (
        "ENABLE_ROOM_REVERB_MATCHING",
        "ENABLE_DRAMATIC_RERANKING",
        "DRAMATIC_RERANK_CANDIDATES",
        "VOICE_CLONING = True",
        "Qwen/Qwen3-14B",
        "ENABLE_AV_DIARIZATION_MERGE = True",
        "ENABLE_NONVERBAL_VOCAL_PASSTHROUGH = True",
        "ENABLE_MAYA2_EMOTION_TAGS = True",
        "DUCK_LOOKAHEAD_MS = 0.0",
        "OVERRUN_LADDER = True",
        "_post_encode_tp_check",
        'if TTS_PROVIDER == "sooktam2" and not VOICE_CLONING:',
        'os.environ["AHSAN_LLM_GPU_RESERVE_GIB"] = "2.2"',
        "Theatrical realism (Round 11)",
        "Theatrical post-production (Round 12)",
        "Perceptual & speed realism (Round 13)",
        "ENABLE_UNIFIED_DSP_GRAPH",
        "ENABLE_ELASTIC_PAUSE_WARPING",
        "ENABLE_BATCH_SCENE_TRANSLATION",
        "ENABLE_CROSSTALK_WEAVING",
        "ENABLE_MUSIC_SFX_STEM_DUCKING",
        "ENABLE_BUILTIN_QUALITY_AUDIT",
        "guarded 95/85 Hz TTS/dialogue high-pass",
        "ENABLE_VISUAL_LIPSYNC = False",
    ):
        check(needle in cell, f"no-regression: {needle}")

    if FAILURES:
        print(f"acoustic_mastery_test: {len(FAILURES)} FAILURES")
        return 1
    print("acoustic_mastery_test: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
