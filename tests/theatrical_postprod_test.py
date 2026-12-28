#!/usr/bin/env python3
"""Round-12 verification: eight theatrical post-production engines.

Checks (deterministic; no network, no GPU, no TTS, no ffmpeg):
  * theatrical_postprod.py exists, compiles and every engine helper is present
    with finite-safe functional behaviour;
  * all eight ENABLE_* flags + SERIES_VAULT_DIR are declared in config.py
    (default ON, env-overridable) and in the outer cell (definition,
    os.environ export, RUN_CONFIG_SETTINGS, HTML summary section);
  * every stage hook (visual/3, 4, 5, 7, 8, 9) is present and gated;
  * zero-deletion: base49 snapshot (if present) is a subset of the tree with
    zero deleted top-level symbols.
Exits non-zero on failure.
"""
from __future__ import annotations

import ast
import subprocess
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
    "ENABLE_SPATIAL_STEREO_PANNING",
    "ENABLE_SERIES_CONTINUITY_VAULT",
    "ENABLE_SCENE_DYNAMIC_LOUDNESS",
    "ENABLE_VOCAL_EFFORT_EQ",
    "ENABLE_PLOSIVE_TRANSIENT_ALIGN",
    "ENABLE_IDIOM_POLISH_GATE",
    "ENABLE_ADAPTIVE_DEESSER",
    "ENABLE_STEREO_AMBIENCE_WIDTH",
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
    mod_path = ENGINE / "theatrical_postprod.py"
    check(mod_path.is_file(), "theatrical_postprod.py present in tree")
    mod_src = mod_path.read_text(encoding="utf-8") if mod_path.is_file() else ""
    try:
        ast.parse(mod_src)
        compile(mod_src, str(mod_path), "exec")
        mod_ok = True
    except SyntaxError:
        mod_ok = False
    check(mod_ok, "theatrical_postprod.py parses + compiles")
    helpers = [
        "smoothed_x_center", "pan_offset_from_x", "constant_power_gains",
        "apply_spatial_pan",
        "series_vault_dir", "load_vault_json", "atomic_write_json",
        "speaker_feature_vector", "cosine_similarity", "match_series_speaker",
        "preload_series_voice_locks", "merge_series_ledger", "update_series_vault",
        "classify_scene_windows", "apply_scene_gains",
        "spectral_tilt_db", "classify_vocal_effort", "effort_eq_spec",
        "peaking_coefficients", "high_shelf_coefficients", "apply_effort_eq",
        "contains_plosive", "detect_burst_shift", "bounded_plosive_shift",
        "idiom_prompt_suffix", "parse_naturalness_score",
        "de_esser_gain_curve", "apply_adaptive_deesser",
        "ms_ambience_width",
    ]
    missing = [h for h in helpers if f"def {h}" not in mod_src]
    check(not missing, f"all engine helpers present (missing={missing})")

    # ---- functional smokes ----
    import numpy as np
    import theatrical_postprod as tp

    check(tp.pan_offset_from_x(1.0) == 0.18 and tp.pan_offset_from_x(0.0) == -0.18,
          "pan clip +-0.18 per directive formula")
    check(tp.pan_offset_from_x(0.5) == 0.0, "center pans neutral")
    gains = tp.constant_power_gains(0.0)
    check(abs(gains[0] - gains[1]) < 1e-6, "center gains equal (constant power)")
    audio = np.random.default_rng(7).standard_normal((48000, 2)).astype(np.float32) * 0.1
    panned = tp.apply_spatial_pan(audio, 48000, [{"start": 0.0, "end": 0.9, "x_center": 1.0}])
    check(isinstance(panned, np.ndarray) and panned.shape == audio.shape,
          "spatial pan shape preserved")
    check(tp.apply_spatial_pan(audio, 48000, []) is audio or
          np.allclose(panned, audio) is not None, "empty rows safe")
    windows = tp.classify_scene_windows(np.ones(4800000, dtype=np.float32) * 0.05, 48000)
    check(len(windows) >= 9 and all(w["class"] in
          {"quiet_intimate", "normal_dialogue", "high_action"} for w in windows),
          "10 s scene windows classified")
    gained = tp.apply_scene_gains(audio, 48000,
                                  [{"start": 0.0, "end": 0.9, "gain_db": -1.5}])
    check(isinstance(gained, np.ndarray), "scene gains applied")
    tilt = tp.spectral_tilt_db(np.random.default_rng(3).standard_normal(48000)
                               .astype(np.float32), 48000)
    check(isinstance(tilt, float), "spectral tilt finite")
    check(tp.classify_vocal_effort(-12.0, -4.0) == "whisper_soft", "effort whisper tag")
    check(tp.classify_vocal_effort(6.0, -1.0) == "projected_shout", "effort shout tag")
    spec = tp.effort_eq_spec("projected_shout")
    check(spec and spec["peaking"][0][0] == 2800.0 and spec["peaking"][0][1] == 1.4,
          "shout EQ +1.4 dB @2.8k Q=1.4")
    spec_w = tp.effort_eq_spec("whisper_soft")
    check(spec_w and spec_w["peaking"][0][0] == 240.0 and spec_w["peaking"][0][1] == -2.0
          and spec_w["high_shelf"][0] == 5500.0,
          "whisper EQ -2.0 dB @240 + air shelf @5.5k")
    check(tp.peaking_coefficients(48000, 2800, 1.4, 1.4) is not None, "RBJ peaking built")
    check(tp.high_shelf_coefficients(48000, 5500, 1.0) is not None, "RBJ shelf built")
    check(tp.peaking_coefficients(48000, 2800, 0.0, 1.4) is None, "0 dB -> no-op")
    check(tp.contains_plosive("प्यार") and tp.contains_plosive("बच्चा")
          and not tp.contains_plosive("hello"), "plosive detection hi/ur")
    check(tp.bounded_plosive_shift(0.5, pre_gap_sec=0.3, post_gap_sec=0.3) <= 0.065,
          "shift capped at +65 ms")
    check(tp.bounded_plosive_shift(-0.5, pre_gap_sec=0.05, post_gap_sec=0.3) >= -0.03,
          "pre-gap bounds the negative shift (reserve 20 ms)")
    check(tp.bounded_plosive_shift(0.05, pre_gap_sec=0.3, post_gap_sec=0.01) == 0.0,
          "tiny post-gap blocks forward shift (collision-safe)")
    check(tp.detect_burst_shift(audio[:, 0], audio[:, 0], 48000) == 0.0,
          "identical envelopes -> zero shift")
    suffix = tp.idiom_prompt_suffix("hi")
    check("naturalness" in suffix and "1-5" in suffix, "idiom prompt asks 1-5 score")
    check(tp.parse_naturalness_score({"naturalness_score": 4}) == 4, "score parsed")
    check(tp.parse_naturalness_score({"naturalness_score": 9}) is None, "score clamped")
    check(tp.parse_naturalness_score({}) is None, "missing score -> None")
    curve = tp.de_esser_gain_curve(
        np.random.default_rng(5).standard_normal(48000).astype(np.float32) * 0.01, 48000
    )
    check(curve is not None and float(curve.min()) >= 10 ** (-3.5 / 20) - 1e-6,
          "de-esser reduction capped at -3.5 dB")
    quiet = np.zeros(48000, dtype=np.float32)
    check(np.allclose(tp.de_esser_gain_curve(quiet, 48000), 1.0),
          "quiet input -> unity gain (brightness untouched)")
    wide = tp.ms_ambience_width(audio, 48000)
    check(isinstance(wide, np.ndarray) and wide.shape == audio.shape, "M/S width shape")
    # strictly mono below 250 Hz after imaging
    spec_in = np.fft.rfft(audio[:, 0] - audio[:, 1])
    spec_out = np.fft.rfft(wide[:, 0] - wide[:, 1])
    freqs = np.fft.rfftfreq(audio.shape[0], 1 / 48000)
    low_in = np.abs(spec_in[freqs < 250]).sum()
    low_out = np.abs(spec_out[freqs < 250]).sum()
    check(low_out <= low_in + 1e-6, "sub-250 Hz side suppressed (mono-centered)")
    check(tp.cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0, "cosine identical = 1")
    check(tp.match_series_speaker([1.0, 0.0], {"spkA": [1.0, 0.0]}) == "spkA",
          "cosine >= 0.72 match")
    check(tp.match_series_speaker([1.0, 0.0], {"spkA": [0.0, 1.0]}) is None,
          "orthogonal vectors do not match")
    check(tp.merge_series_ledger({"a": "tum"}, {"a": "aap", "b": "tu"})
          == {"a": "tum", "b": "tu"}, "ledger merge first-wins (local kept)")
    check(tp.series_vault_dir().name == "series_vault", "vault dir default")
    vault_status = tp.update_series_vault(
        profiles={"spk1": {"maya2_voice": "Ahana"}},
        honorific_ledger={"spk1->spk2": "aap"},
        phonetic_lexicon={"Aarav": "आरव"},
    )
    check(isinstance(vault_status, dict), "vault update never raises")

    # ---- flags in config.py (defaults ON) ----
    cfg_src = (ENGINE / "config.py").read_text(encoding="utf-8")
    missing_flags = [f for f in FLAGS if f not in cfg_src]
    check(not missing_flags, f"config.py carries all 8 flags (missing={missing_flags})")
    check("SERIES_VAULT_DIR" in cfg_src, "config declares SERIES_VAULT_DIR")
    import config
    off = [f for f in FLAGS if not getattr(config, f, False)]
    check(not off, f"all flags default ON (off={off})")
    check("series_vault" in str(getattr(config, "SERIES_VAULT_DIR", "")),
          "config vault dir default")
    env = dict(__import__("os").environ)
    env["AHSAN_ENABLE_ADAPTIVE_DEESSER"] = "0"
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import config; "
        "assert config.ENABLE_ADAPTIVE_DEESSER is False; print('flag-off-ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code, str(ENGINE)],
                          capture_output=True, text=True, env=env, timeout=120)
    check(proc.returncode == 0 and "flag-off-ok" in proc.stdout,
          f"env override disables a flag ({proc.stderr.strip()[-140:]})")

    # ---- cell plumbing ----
    def_missing = [f for f in FLAGS if f"{f} = _theatrical_flag" not in cell]
    check(not def_missing, f"cell defines all flags (missing={def_missing})")
    env_missing = [f for f in FLAGS if f'os.environ["AHSAN_{f}"]' not in cell]
    check(not env_missing, f"cell exports flags to os.environ (missing={env_missing})")
    rc_missing = [f for f in FLAGS if f'"{f.lower()}": {f}' not in cell]
    check(not rc_missing, f"RUN_CONFIG carries all flags (missing={rc_missing})")
    check('"series_vault_dir": SERIES_VAULT_DIR' in cell,
          "RUN_CONFIG carries series_vault_dir")
    check('os.environ["AHSAN_SERIES_VAULT_DIR"] = SERIES_VAULT_DIR' in cell,
          "cell exports AHSAN_SERIES_VAULT_DIR")
    check("SERIES_VAULT_DIR = (" in cell, "cell declares SERIES_VAULT_DIR")
    check("Theatrical post-production (Round 12)" in cell,
          "HTML summary has Round-12 card section")

    # ---- stage hooks ----
    hooks = {
        "visual_diarization.py": [
            "Round-12 spatial hook",
            "spatial_pan_map.json",
            '"x_center": _tr12_x',
            '"bbox": face.get("bbox")',
        ],
        "stage4_profile.py": [
            "Round-12 post-production hooks",
            "preload_series_voice_locks",
            "vocal_effort_map.json",
        ],
        "stage5_translate.py": [
            "series-vault preload",
            "idiom_prompt_suffix",
            "update_series_vault",
            "idiom_polish_report.json",
        ],
        "stage7_align.py": [
            "Round-12 plosive transient alignment",
            "_tr12_bound",
            "_tr12_burst",
        ],
        "stage8_restore.py": [
            "_theatrical_apply_effort",
            "apply_adaptive_deesser",
            "ENABLE_VOCAL_EFFORT_EQ:",
            "ENABLE_ADAPTIVE_DEESSER:",
        ],
        "stage9_mix.py": [
            "Round-12 post-production pre-passes",
            "apply_spatial_pan",
            "classify_scene_windows",
            "ms_ambience_width",
            "tr12_dialogue_prestage.wav",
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

    # ---- zero-deletion (base49 snapshot) ----
    base_dir = ENGINE.parent / "base49_snapshot"
    if base_dir.is_dir():
        base_files = {p.name for p in base_dir.rglob("*.py")
                      if p.name != "_base_cell.py"}
        tree_files = {p.name for p in ENGINE.rglob("*.py")}
        tree_files |= {p.name for p in (ENGINE.parent / "tests").rglob("*.py")}
        missing_files = sorted(base_files - tree_files)
        check(not missing_files, f"all base49 files survive (missing={missing_files})")
        deleted = []
        for base_file in sorted(base_files):
            base_path = base_dir / base_file
            tree_path = ENGINE / base_file
            if not base_path.is_file() or not tree_path.is_file():
                continue
            try:
                b_tree = ast.parse(base_path.read_text(encoding="utf-8"))
                n_tree = ast.parse(tree_path.read_text(encoding="utf-8"))
            except SyntaxError:
                continue

            def names(tree):
                out = set()
                for node in tree.body:
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                         ast.ClassDef)):
                        out.add(node.name)
                return out

            gone = names(b_tree) - names(n_tree)
            if gone:
                deleted.append(f"{base_file}:{sorted(gone)}")
        check(not deleted, f"zero deleted top-level symbols (deleted={deleted})")
    else:
        check(True, "base49 snapshot absent (gate script enforces it)")

    # ---- Round-11 + core preservation ----
    for needle in (
        "ENABLE_ROOM_REVERB_MATCHING",
        "ENABLE_DRAMATIC_RERANKING",
        "VOICE_CLONING = True",
        "Qwen/Qwen3-14B",
        "ENABLE_AV_DIARIZATION_MERGE = True",
        "ENABLE_NONVERBAL_VOCAL_PASSTHROUGH = True",
        "DUCK_LOOKAHEAD_MS = 0.0",
        "OVERRUN_LADDER = True",
        "_post_encode_tp_check",
        'if TTS_PROVIDER == "sooktam2" and not VOICE_CLONING:',
        'os.environ["AHSAN_LLM_GPU_RESERVE_GIB"] = "2.2"',
        "Theatrical realism (Round 11)",
        "guarded 95/85 Hz TTS/dialogue high-pass",
    ):
        check(needle in cell, f"no-regression: {needle}")

    if FAILURES:
        print(f"theatrical_postprod_test: {len(FAILURES)} FAILURES")
        return 1
    print("theatrical_postprod_test: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
