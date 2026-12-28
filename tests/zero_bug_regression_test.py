#!/usr/bin/env python3
"""Round-15 zero-bug convergence regression suite.

Locks in every Pass-1 / Pass-2 fix of the autonomous convergence loop:
  * Pass-1 bug 1: canonical AHSAN_WORK_ROOT / AHSAN_OUTPUT_ROOT diagnostics
    lookups + str(pipeline_dir) imports in _show_final_outputs();
  * Pass-1 bug 2: preview_10min run-mode output-name dictionary lookup;
  * Pass-1 bug 3: PTY output_fd try/finally close (no fd leak);
  * Pass-1 bug 4: deduplicated Round-13/14 header comment blocks;
  * Pass-2: zero silent bare-pass swallows inside Round-11..14 hook regions,
    structured audio_realism/print warnings on every R14 hook fallback,
    atomic tmp+replace persistence for source_vs_dubbed_comparison;
  * zero-deletion: every Round-11..14 flag and core realism guard survives.
Exits non-zero on failure.  Source-level assertions (the outer cell is not
importable outside Kaggle).
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path


def _workspace() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent):
        if (candidate / "kaggle_cell_maya2_full.py").is_file():
            return candidate
        if (candidate / "refreshed_ahsan_dub_zero_bug_cell.py").is_file():
            return candidate
    return here


WS = _workspace()


def _cell_source() -> str:
    for name in (
        "kaggle_cell_maya2_full.py",
        "refreshed_ahsan_dub_zero_bug_cell.py",
        "refreshed_ahsan_dub_round14_cell.py",
    ):
        p = WS / name
        if p.is_file():
            return p.read_text(encoding="utf-8")
    raise SystemExit("outer cell not found")


FAILURES: list[str] = []


def check(ok: bool, label: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    if not ok:
        FAILURES.append(label)


def main() -> int:
    cell = _cell_source()
    check(bool(cell), "outer cell loaded")

    # ---------- Pass-1 bug 2: run-mode dict ----------
    check(
        "_output_names_by_run_mode" in cell
        and '"preview_10min": "preview_10min_dubbed.mp4"' in cell
        and '"smoke_test": "smoke_test_1min_dubbed.mp4"' in cell
        and '"custom": "final_dubbed.mp4"' in cell
        and '"full": "final_dubbed.mp4"' in cell,
        "run-mode output-name lookup dict covers preview_10min",
    )
    chain = re.search(
        r"selected_run_mode == .smoke_test.:.+?"
        r"raise ValueError.+?"
        r"if selected_run_mode == .preview_10min.",
        cell,
        re.S,
    )
    check(chain is None, "old raise-before-preview_10min chain is gone")

    # ---------- Pass-1 bug 1: canonical paths + pipeline_dir import ----------
    check(
        'Path(os.environ.get("AHSAN_OUTPUT_ROOT", ""))' in cell,
        "diagnostics lookup uses AHSAN_OUTPUT_ROOT canonical path",
    )
    check(
        cell.count('Path(os.environ.get("AHSAN_WORK_ROOT", ""))') >= 2,
        "both badge loaders use AHSAN_WORK_ROOT canonical path",
    )
    check(
        "if str(pipeline_dir) not in _tr13_sys.path:" in cell
        and "if str(pipeline_dir) not in _tr14_sys.path:" in cell,
        "badge imports use str(pipeline_dir), not cwd-relative ahsan_pipeline",
    )
    check(
        "_tr13_sys.path.insert(0, str(pipeline_dir))" in cell
        and "_tr14_sys.path.insert(0, str(pipeline_dir))" in cell,
        "sys.path inserts use str(pipeline_dir)",
    )

    # ---------- Pass-1 bug 3: PTY fd leak ----------
    check(
        "if output_fd is not None:" in cell
        and "os.close(output_fd)" in cell
        and "output_fd = None" in cell,
        "PTY reader region wrapped with try/finally close",
    )
    check(
        "Round-15 Pass-1 fix: the PTY master descriptor" in cell,
        "finally-guard comment present at try head",
    )

    # ---------- Pass-1 bug 4: comment dedup ----------
    check(
        cell.count(
            "# Round-13 perceptual realism: eight additive engines "
            "(unified DSP graph,"
        )
        == 1,
        "Round-13 header comment appears exactly once",
    )
    check(
        cell.count("# Round-14 acoustic & linguistic mastery:") == 1,
        "exactly one canonical Round-14 header comment (dup removed)",
    )
    check(
        cell.count("# Round-14 acoustic, linguistic & runtime reliability:")
        == 1,
        "single flags-area Round-14 comment remains",
    )

    # ---------- Pass-2: no silent swallows in R11-14 hook regions ----------
    engine = WS / "ahsan_pipeline"
    if not engine.is_dir():
        engine = WS
    silent = []
    for f in [
        "stage4_profile.py",
        "stage5_translate.py",
        "stage6_tts.py",
        "stage7_align.py",
        "stage8_restore.py",
        "stage9_mix.py",
        "main.py",
    ]:
        p = engine / f
        if not p.is_file():
            continue
        lines = p.read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(lines):
            if re.match(r"\s*except Exception:\s*$", line) and i + 1 < len(
                lines
            ) and re.match(r"\s*pass\s*$", lines[i + 1]):
                ctx = "\n".join(lines[max(0, i - 30) : i])
                if re.search(r"Round-1[1-4]", ctx):
                    silent.append(f"{f}:{i + 1}")
    check(not silent, f"zero silent R11-14 excepts (found={silent})")

    # ---------- Pass-2: structured warnings present ----------
    stage6 = (engine / "stage6_tts.py").read_text(encoding="utf-8")
    stage9 = (engine / "stage9_mix.py").read_text(encoding="utf-8")
    stage7 = (engine / "stage7_align.py").read_text(encoding="utf-8")
    main_src = (engine / "main.py").read_text(encoding="utf-8")
    check(
        stage6.count("round14_hook_fallbacks") >= 3,
        "stage6 R14 fallbacks log via audio_realism",
    )
    check(
        stage7.count("round14_hook_fallbacks") >= 4,
        "stage7 R14 fallbacks log via audio_realism",
    )
    check(
        stage9.count("round14_hook_fallbacks") >= 3,
        "stage9 R14 fallbacks log via audio_realism",
    )
    check(
        "round14_hook_fallbacks" in main_src,
        "main disk-watermark fallback logs via audio_realism",
    )
    check(
        "_tr14_diag_tmp.replace(_tr14_diag_path)" in stage9,
        "source-vs-dubbed diagnostics persisted atomically (tmp+replace)",
    )

    # ---------- zero-deletion: flags, env, core guards ----------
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
        "ENABLE_SPATIAL_STEREO_PANNING",
        "ENABLE_SERIES_CONTINUITY_VAULT",
        "ENABLE_SCENE_DYNAMIC_LOUDNESS",
        "ENABLE_VOCAL_EFFORT_EQ",
        "ENABLE_PLOSIVE_TRANSIENT_ALIGN",
        "ENABLE_IDIOM_POLISH_GATE",
        "ENABLE_ADAPTIVE_DEESSER",
        "ENABLE_STEREO_AMBIENCE_WIDTH",
        "ENABLE_UNIFIED_DSP_GRAPH",
        "ENABLE_EMOTIONAL_ARC_MEMORY",
        "ENABLE_ELASTIC_PAUSE_WARPING",
        "ENABLE_FORMANT_ANCHORING",
        "ENABLE_BATCH_SCENE_TRANSLATION",
        "ENABLE_CROSSTALK_WEAVING",
        "ENABLE_MUSIC_SFX_STEM_DUCKING",
        "ENABLE_BUILTIN_QUALITY_AUDIT",
        "ENABLE_MIC_PROXIMITY_MATCHING",
        "ENABLE_CADENCE_INTONATION_POLISH",
        "ENABLE_HINDI_URDU_REGISTER_GUARD",
        "ENABLE_ZERO_CROSSING_SPLICE",
        "ENABLE_MULTI_SPEAKER_BALANCE",
        "ENABLE_PUNCTUATION_PAUSE_PACING",
        "ENABLE_DISK_WATERMARK_GUARD",
        "ENABLE_SOURCE_DUB_COMPARISON",
    ]
    missing = [f for f in FLAGS if f not in cell]
    check(not missing, f"all R11-R14 flags survive (missing={missing})")

    for needle in (
        "VOICE_CLONING = True",
        "Qwen/Qwen3-14B",
        "ENABLE_AV_DIARIZATION_MERGE = True",
        "ENABLE_NONVERBAL_VOCAL_PASSTHROUGH = True",
        "ENABLE_MAYA2_EMOTION_TAGS = True",
        "DUCK_LOOKAHEAD_MS = 0.0",
        "OVERRUN_LADDER",
        "_post_encode_tp_check",
        'if TTS_PROVIDER == "sooktam2" and not VOICE_CLONING:',
        'os.environ["AHSAN_LLM_GPU_RESERVE_GIB"] = "2.2"',
        "ENABLE_VISUAL_LIPSYNC = False",
        'os.environ["AHSAN_VISUAL_LIPSYNC"] = (',
        "release_stage_resources",
        "malloc_trim",
        ".venv",
        "Theatrical realism (Round 11)",
        "Theatrical post-production (Round 12)",
        "Perceptual & speed realism (Round 13)",
        "Acoustic & linguistic mastery (Round 14)",
    ):
        check(needle in cell, f"no-regression: {needle}")

    # ---------- payload compile ----------
    import importlib.util
    import io
    import zipfile

    bkc_path = WS / "build_kaggle_cell.py"
    if bkc_path.is_file():
        spec = importlib.util.spec_from_file_location("bkc_zb", bkc_path)
        bkc = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bkc)
        zf = zipfile.ZipFile(
            io.BytesIO(bkc.read_payload(WS / "kaggle_cell_maya2_full.py"))
        )
        bad = []
        for name in zf.namelist():
            txt = zf.read(name).decode("utf-8", "replace")
            try:
                ast.parse(txt)
                compile(txt, name, "exec")
            except SyntaxError:
                bad.append(name)
        check(not bad, f"payload 100% compile (bad={bad})")
        check(
            len(zf.namelist()) >= 55,
            f"payload >= 55 files ({len(zf.namelist())})",
        )

    try:
        ast.parse(cell)
        compile(cell, "cell", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        ok = True
    except SyntaxError:
        ok = False
    check(ok, "outer cell parses + compiles (top-level await allowed)")

    if FAILURES:
        print(f"zero_bug_regression_test: {len(FAILURES)} FAILURES")
        return 1
    print("zero_bug_regression_test: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
