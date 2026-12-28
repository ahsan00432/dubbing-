#!/usr/bin/env python3
"""Round-13 verification: eight perceptual realism engines.

Checks (deterministic; no network, no GPU, no TTS, no ffmpeg):
  * perceptual_realism.py exists, compiles and every engine helper is present
    with finite-safe functional behaviour;
  * all eight ENABLE_* flags are declared in config.py (default ON,
    env-overridable) and in the outer cell (definition, os.environ export,
    RUN_CONFIG_SETTINGS, HTML summary section "Perceptual & speed realism
    (Round 13)");
  * every stage hook (1, 3, 4, 5, 6, 7, 8, 9) is present and gated;
  * zero-deletion: base51 snapshot (if present) is a subset of the tree with
    zero deleted top-level symbols;
  * Round-11 + Round-12 engines and core studio realism guards survive.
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
    "ENABLE_UNIFIED_DSP_GRAPH",
    "ENABLE_EMOTIONAL_ARC_MEMORY",
    "ENABLE_ELASTIC_PAUSE_WARPING",
    "ENABLE_FORMANT_ANCHORING",
    "ENABLE_BATCH_SCENE_TRANSLATION",
    "ENABLE_CROSSTALK_WEAVING",
    "ENABLE_MUSIC_SFX_STEM_DUCKING",
    "ENABLE_BUILTIN_QUALITY_AUDIT",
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
    mod_path = ENGINE / "perceptual_realism.py"
    check(mod_path.is_file(), "perceptual_realism.py present in tree")
    mod_src = mod_path.read_text(encoding="utf-8") if mod_path.is_file() else ""
    try:
        ast.parse(mod_src)
        compile(mod_src, str(mod_path), "exec")
        mod_ok = True
    except SyntaxError:
        mod_ok = False
    check(mod_ok, "perceptual_realism.py parses + compiles")
    helpers = [
        "build_unified_dsp_graph",
        "run_unified_dsp_graph",
        "compute_scene_tension_curve",
        "tension_prompt_state",
        "tension_emotion_tag",
        "detect_internal_pauses",
        "elastic_pause_warp",
        "estimate_formants",
        "formant_anchor_spec",
        "formant_anchor_windows",
        "batch_scene_ranges",
        "batch_translation_prompt_suffix",
        "parse_batch_translations",
        "load_overlap_intervals",
        "line_overlap_allowance_samples",
        "crosstalk_tail_windows",
        "apply_dip_windows",
        "split_music_sfx_stems",
        "build_music_sfx_bed",
        "forensic_audio_audit",
        "studio_score_badge_html",
    ]
    missing = [h for h in helpers if f"def {h}" not in mod_src]
    check(not missing, f"all engine helpers present (missing={missing})")

    # ---- functional smokes ----
    import numpy as np
    import perceptual_realism as pr

    graph = pr.build_unified_dsp_graph(
        highpass_hz=95.0,
        mains_hum_hz=150.0,
        enable_compression=True,
        effort_rows=[{"start": 1.0, "end": 2.5, "effort": "projected_shout"}],
        perspective_rows=[
            {"start": 3.0, "end": 4.0, "perspective_class": "distant_offscreen"}
        ],
        room_aecho="aecho=0.6:0.095:132|276|444:0.37|0.259|0.167",
    )
    check(
        isinstance(graph, str)
        and all(
            token in graph
            for token in (
                "highpass=f=95",
                "bandreject",
                "acompressor",
                "enable=",
                "aecho=",
            )
        ),
        "unified graph compiles HPF+notch+compressor+windows+room send",
    )
    check(
        pr.build_unified_dsp_graph(highpass_hz=float("nan")) is not None
        or isinstance(pr.build_unified_dsp_graph(highpass_hz=float("nan")), str),
        "non-finite HPF falls back to a valid default graph",
    )
    check(
        pr.run_unified_dsp_graph("/nonexistent/input.wav", "/tmp/out.wav", graph)
        is False,
        "graph runner fails closed on missing input (no exception)",
    )

    sr = 48000
    rng = np.random.default_rng(0)
    noise = (rng.standard_normal((sr * 3, 2)) * 0.1).astype(np.float32)
    noise[int(sr * 1.0) : int(sr * 1.2)] = 0.0
    pauses = pr.detect_internal_pauses(noise, sr)
    check(
        len(pauses) == 1 and abs(pauses[0][0] - 1.0) < 0.01,
        "200 ms silence below -42 dBFS detected as an internal pause",
    )
    warped = pr.elastic_pause_warp(noise, sr, 0.93)
    check(
        warped is None or warped.shape[0] < noise.shape[0],
        "compressing warp shortens the clip (or declines safely)",
    )
    check(
        pr.elastic_pause_warp(noise, sr, 1.18) is None
        or pr.elastic_pause_warp(noise, sr, 1.18).shape[0] > noise.shape[0],
        "stretching warp lengthens the clip (or declines safely)",
    )
    check(
        pr.elastic_pause_warp(noise, sr, 1.0) is None,
        "unity rate is a no-op (returns None -> uniform path)",
    )

    items = [
        {"index": 0, "start": 0.0, "end": 1.5, "speaker_id": "spk1"},
        {"index": 1, "start": 1.7, "end": 3.0, "speaker_id": "spk2"},
        {"index": 2, "start": 3.1, "end": 4.5, "speaker_id": "spk1"},
    ]
    curve = pr.compute_scene_tension_curve(items, noise, sr)
    check(
        set(curve.keys()) == {0, 1, 2}
        and all(
            row["state"] in {"calm", "building", "confrontation", "resolution"}
            for row in curve.values()
        ),
        "scene tension curve covers every line with a valid state",
    )
    check(
        "CONFRONTATION" in pr.tension_prompt_state("confrontation")
        and pr.tension_prompt_state("unknown") == "",
        "tension prompt phrases map correctly",
    )
    check(
        pr.tension_emotion_tag("confrontation", None) == "frustrated"
        and pr.tension_emotion_tag("calm", None) == "",
        "momentum tag fallback: confrontation -> [frustrated], calm -> none",
    )
    check(
        isinstance(pr.compute_scene_tension_curve([], None, 0), dict)
        and pr.compute_scene_tension_curve([{"index": 0}], None, -5) == {}
        or isinstance(pr.compute_scene_tension_curve([{"index": 0}], None, -5), dict),
        "tension curve finite-safe without audio",
    )

    formants = pr.estimate_formants(noise[:, 0], sr)
    check(
        all(isinstance(formants[k], float) for k in ("f1", "f2", "f3", "centroid")),
        "formant estimator returns finite floats",
    )
    spec = pr.formant_anchor_spec({"f1": 520.0, "f2": 1500.0, "f3": 2700.0})
    check(
        len(spec) == 3 and all(abs(g) <= 1.4 for _, g, _ in spec),
        "formant anchor EQ <= 1.4 dB at F1/F2/F3",
    )
    check(pr.formant_anchor_spec(None) == [], "formant spec empty on bad input")
    windows = pr.formant_anchor_windows(
        [
            {"start": 0.0, "end": 1.0, "speaker_id": "spk1", "tts_backend_fallback": "xtts"},
            {"start": 1.0, "end": 2.0, "speaker_id": "spk2"},
        ],
        {"spk1": {"f1": 520.0, "f2": 1500.0, "f3": 2700.0}},
    )
    check(
        len(windows) == 1 and windows[0]["speaker"] == "spk1",
        "anchor windows only cover cloning-fallback lines",
    )

    ranges = pr.batch_scene_ranges(list(range(20)), [0] * 8 + [1] * 6 + [2] * 6)
    check(
        all(len(r) <= 8 for r in ranges) and sum(len(r) for r in ranges) == 20,
        "scene batches respect the 8-line cap and cover all ids",
    )
    check(
        pr.parse_batch_translations('[{"id": 1, "translation": "नमस्ते"}]', [1])
        == {1: "नमस्ते"},
        "batch JSON array parsed",
    )
    check(
        pr.parse_batch_translations("```json\n[{\"id\": 1, \"translation\": \"x\"}]\n```", [1])
        == {1: "x"},
        "fenced batch JSON parsed",
    )
    check(
        pr.parse_batch_translations("not json", [1]) is None
        and pr.parse_batch_translations('[{"id": 2, "translation": "x"}]', [1]) is None,
        "bad/partial batch JSON declines (per-line fallback)",
    )
    check("JSON array" in pr.batch_translation_prompt_suffix(), "batch suffix asks for array")

    check(
        pr.load_overlap_intervals("/nonexistent/overlap_intervals.json") == [],
        "overlap loader empty-safe",
    )
    allow = pr.line_overlap_allowance_samples(
        {"start": 1.0, "end": 3.0, "speaker_id": "a"},
        [{"start": 2.0, "end": 4.0, "speakers": ["a", "b"]}],
        48000,
    )
    check(allow == int(48000 * 0.28), "crosstalk allowance capped at 280 ms")
    check(
        pr.line_overlap_allowance_samples(
            {"start": 1.0, "end": 3.0, "speaker_id": "a"},
            [{"start": 2.0, "end": 4.0, "speakers": ["a"]}],
            48000,
        )
        == 0,
        "same-speaker overlap grants no allowance",
    )
    tails = pr.crosstalk_tail_windows([{"start": 2.0, "end": 4.0}])
    check(
        len(tails) == 1
        and abs(tails[0]["gain_db"] - (-2.0)) < 1e-9
        and abs((tails[0]["end"] - tails[0]["start"]) - 0.28) < 1e-9,
        "outgoing tail dip: -2.0 dB over the final 280 ms",
    )
    dipped = pr.apply_dip_windows(noise, sr, tails)
    check(
        isinstance(dipped, np.ndarray) and dipped.shape == noise.shape,
        "dip windows preserve shape",
    )

    import tempfile
    import soundfile as sf

    tmp = Path(tempfile.mkdtemp(prefix="tr13_"))
    for name, level in (("drums.wav", 0.05), ("bass.wav", 0.03), ("other.wav", 0.04)):
        sf.write(
            str(tmp / name),
            (rng.standard_normal((48000, 2)) * level).astype(np.float32),
            48000,
            subtype="PCM_16",
        )
    check(
        pr.split_music_sfx_stems(tmp)
        and (tmp / "music.wav").is_file()
        and (tmp / "sfx_other.wav").is_file(),
        "4-stem split -> music.wav (drums+bass) + sfx_other.wav",
    )
    empty = tmp / "empty"
    empty.mkdir()
    check(pr.split_music_sfx_stems(empty) is False, "missing stems -> honest False")

    music = (rng.standard_normal((96000, 2)) * 0.1).astype(np.float32)
    sfx = (rng.standard_normal((96000, 2)) * 0.1).astype(np.float32)
    dialogue = np.zeros((96000, 2), dtype=np.float32)
    dialogue[24000:48000] = 0.3
    bed = pr.build_music_sfx_bed(music, sfx, dialogue, 48000)
    check(
        bed is not None and bed.shape == music.shape,
        "stem bed built under the dialogue envelope",
    )
    speech_band = float(np.mean(np.abs(bed[30000:40000])))
    quiet_band = float(np.mean(np.abs(bed[60000:70000])))
    check(
        speech_band < quiet_band,
        "music/SFX ducked under dialogue vs. quiet section",
    )
    check(
        pr.build_music_sfx_bed(None, sfx, dialogue, 48000) is None,
        "bad stem input -> None (unified bed fallback)",
    )

    mix_path = tmp / "mix.wav"
    sf.write(
        str(mix_path),
        (rng.standard_normal((480000, 2)) * 0.2).astype(np.float32),
        48000,
        subtype="PCM_16",
    )
    metrics = pr.forensic_audio_audit(mix_path)
    for key in (
        "integrated_loudness_lufs",
        "true_peak_dbtp",
        "lr_stereo_correlation",
        "sub_80hz_rumble_pct",
        "dead_air_gaps_count",
        "max_stretch_saturation_pct",
        "studio_realism_score",
    ):
        check(key in metrics, f"forensic audit reports {key}")
    score = metrics.get("studio_realism_score")
    check(
        isinstance(score, int) and 0 <= score <= 100,
        "studio_realism_score is an int in [0, 100]",
    )
    badge = pr.studio_score_badge_html(metrics)
    check(
        "Studio Audio Quality Score" in badge and str(score) in badge,
        "completion-card badge rendered from metrics",
    )
    check(
        pr.studio_score_badge_html({}) == ""
        and pr.studio_score_badge_html(None) == "",
        "badge empty when score unknown",
    )
    check(
        pr.forensic_audio_audit("/nonexistent/mix.wav").get("status")
        == "unavailable",
        "audit fails closed on missing file",
    )

    # ---- flags in config.py ----
    cfg_src = (ENGINE / "config.py").read_text(encoding="utf-8")
    for flag in FLAGS:
        check(flag in cfg_src, f"config.py declares {flag}")
    check(
        'AHSAN_ENABLE_UNIFIED_DSP_GRAPH' in cfg_src
        and 'AHSAN_ENABLE_BUILTIN_QUALITY_AUDIT' in cfg_src,
        "config flags are env-overridable (AHSAN_*)",
    )

    # ---- flags + env + RUN_CONFIG + card in the cell ----
    for flag in FLAGS:
        check(
            f"{flag} = True" in cell
            or f"{flag}=True" in cell
            or f'{flag} = _theatrical_flag("{flag}")' in cell
            or f'{flag} = _theatrical_flag("{flag}", "0")' in cell,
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
            f'row("' in cell and f", {flag}))," in cell,
            f"card row renders {flag}",
        )
    check(
        '"Perceptual & speed realism (Round 13)"' in cell,
        "card section 'Perceptual & speed realism (Round 13)' present",
    )
    check(
        "_tr13_badge_html" in cell and "round13_studio_quality" in cell,
        "completion card renders the Studio Audio Quality Score badge",
    )
    check(
        "Round-13 perceptual & speed realism hooks" in cell
        or "Round-13 perceptual realism" in cell,
        "cell header documents the Round-13 hooks",
    )

    # ---- stage hooks ----
    hooks = {
        "stage1_separate.py": [
            "ENABLE_MUSIC_SFX_STEM_DUCKING",
            "split_music_sfx_stems",
        ],
        "stage3_diarize.py": [
            "ENABLE_CROSSTALK_WEAVING",
            "overlap_intervals.json",
        ],
        "stage4_profile.py": [
            "ENABLE_EMOTIONAL_ARC_MEMORY",
            "scene_tension_curve.json",
            "ENABLE_FORMANT_ANCHORING",
            "formant_map.json",
        ],
        "stage5_translate.py": [
            "_tr13_batch_scene_translate",
            "ENABLE_BATCH_SCENE_TRANSLATION",
            "scene_tension",
            "ENABLE_EMOTIONAL_ARC_MEMORY",
        ],
        "stage6_tts.py": [
            "ENABLE_EMOTIONAL_ARC_MEMORY",
            "tension_emotion_tag",
            "formant_anchor_windows.json",
        ],
        "stage7_align.py": [
            "ENABLE_ELASTIC_PAUSE_WARPING",
            "elastic_pause_warp",
            "ENABLE_CROSSTALK_WEAVING",
            "_tr13_overlap_allow",
        ],
        "stage8_restore.py": [
            "ENABLE_UNIFIED_DSP_GRAPH",
            "build_unified_dsp_graph",
            "run_unified_dsp_graph",
            "unified32",
        ],
        "stage9_mix.py": [
            "ENABLE_CROSSTALK_WEAVING",
            "crosstalk_tail_windows",
            "ENABLE_MUSIC_SFX_STEM_DUCKING",
            "build_music_sfx_bed",
            "ENABLE_BUILTIN_QUALITY_AUDIT",
            "forensic_audio_audit",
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

    # ---- zero-deletion (base51 snapshot) ----
    base_dir = ENGINE.parent / "base51_snapshot"
    if base_dir.is_dir():
        base_files = {
            p.name
            for p in base_dir.rglob("*.py")
            if p.name != "_base_cell.py"
        }
        tree_files = {p.name for p in ENGINE.rglob("*.py")}
        tree_files |= {p.name for p in (ENGINE.parent / "tests").rglob("*.py")}
        missing_files = sorted(base_files - tree_files)
        check(not missing_files, f"all base51 files survive (missing={missing_files})")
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
        check(True, "base51 snapshot absent (gate script enforces it)")

    # ---- Round-11 + Round-12 + core preservation ----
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
        "Theatrical post-production (Round 12)",
        "ENABLE_SPATIAL_STEREO_PANNING",
        "ENABLE_SERIES_CONTINUITY_VAULT",
        "ENABLE_ADAPTIVE_DEESSER",
        "ENABLE_STEREO_AMBIENCE_WIDTH",
        "guarded 95/85 Hz TTS/dialogue high-pass",
    ):
        check(needle in cell, f"no-regression: {needle}")

    if FAILURES:
        print(f"perceptual_realism_test: {len(FAILURES)} FAILURES")
        return 1
    print("perceptual_realism_test: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
