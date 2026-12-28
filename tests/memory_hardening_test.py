#!/usr/bin/env python3
"""Round-10 verification: outer-cell fixes + dual-T4 VRAM/RAM hardening.

Covers: AHSAN_MAINS_HUM_HZ export + config read, the sooktam2 cloning guard
(`and not VOICE_CLONING`), RUN_CONFIG_SETTINGS/HTML-card sync, dynamic
MAYA2_SAVE_RAW_OUTPUT, header refresh, and the memory-hardening contract:
per-device torch.cuda.empty_cache()/ipc_collect(), gc.collect() x2,
ctypes malloc_trim(0), AHSAN_LLM_GPU_RESERVE_GIB=2.2, RAM/VRAM worker
throttling (14.0/6.0/9.0 GiB), device pinning, sub-phase teardown handoffs,
and post-write buffer dels.

Deterministic; no network, no GPU, no TTS, no ffmpeg. Exits non-zero on
failure.
"""
from __future__ import annotations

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

FAILURES: list[str] = []


def check(ok: bool, label: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    if not ok:
        FAILURES.append(label)


def main() -> int:
    cell_path = ENGINE.parent / "kaggle_cell_maya2_full.py"
    cell = cell_path.read_text(encoding="utf-8") if cell_path.is_file() else ""
    check(bool(cell), "cell file present")

    # ---- Item 3: AHSAN_MAINS_HUM_HZ export + config read ----
    check('os.environ["AHSAN_MAINS_HUM_HZ"] = str(MAINS_HUM_HZ)' in cell,
          "cell exports AHSAN_MAINS_HUM_HZ from MAINS_HUM_HZ")
    cfg_src = (ENGINE / "config.py").read_text(encoding="utf-8")
    check('"AHSAN_MAINS_HUM_HZ", 150.0' in cfg_src,
          "config reads AHSAN_MAINS_HUM_HZ with default 150.0")
    s8_src = (ENGINE / "stage8_restore.py").read_text(encoding="utf-8")
    check("MAINS_HUM_HZ," in s8_src and "MAINS_HUM_HZ = 150.0" not in s8_src,
          "stage8 imports MAINS_HUM_HZ from config (no local hardcode)")
    env = dict(__import__("os").environ)
    env["AHSAN_MAINS_HUM_HZ"] = "160.0"
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import config; "
        "assert abs(config.MAINS_HUM_HZ - 160.0) < 1e-9, config.MAINS_HUM_HZ; "
        "print('hz-ok')"
    )
    proc = subprocess.run([sys.executable, "-c", code, str(ENGINE)],
                          capture_output=True, text=True, env=env, timeout=120)
    check(proc.returncode == 0 and "hz-ok" in proc.stdout,
          f"config env override AHSAN_MAINS_HUM_HZ=160 works ({proc.stderr.strip()[-160:]})")

    # ---- Item 1: sooktam2 cloning guard ----
    check('if TTS_PROVIDER == "sooktam2" and not VOICE_CLONING:' in cell,
          "cell sooktam2 gate is `and not VOICE_CLONING`")

    # ---- Item 2: dynamic MAYA2_SAVE_RAW_OUTPUT ----
    check("MAYA2_SAVE_RAW_OUTPUT = (RUN_MODE == 3)" in cell,
          "MAYA2_SAVE_RAW_OUTPUT = (RUN_MODE == 3)")

    # ---- Item 4: RUN_CONFIG_SETTINGS + HTML card sync ----
    required_keys = [
        "translation_backend", "cross_cultural_model", "nllb_translation_model",
        "enable_dual_gpu_translation", "translation_load_in_4bit",
        "clone_fallback_to_named_voice", "clone_purity_threshold",
        "clone_embedding_consistency_min", "maya2_enable_cloning",
        "maya2_clone_conditioning_mode", "enable_maya2_emotion_tags",
        "enable_video_diarization", "enable_av_diarization_merge",
        "enable_nonverbal_vocal_passthrough", "enable_tts_compression",
        "tts_compression_threshold_db", "tts_compression_ratio",
        "tts_presence_boost_db", "enable_auto_tts_bg_gain",
        "tts_target_bg_margin_db", "tts_auto_gain_max_db", "mains_hum_hz",
        "duck_lookahead_ms", "overrun_ladder",
    ]
    missing = [k for k in required_keys if f'"{k}":' not in cell]
    check(not missing, f"RUN_CONFIG_SETTINGS carries all 24 keys (missing={missing})")
    check("Studio upgrade (run_config.json)" in cell,
          "HTML summary card has the Studio upgrade section")
    check(cell.splitlines()[0].startswith(
        "# READY-TO-PASTE KAGGLE CELL: Unified Studio Dubbing pipeline"),
        "header line 1 refreshed")

    # ---- Memory hardening: utils_gpu contract ----
    ug_src = (ENGINE / "utils_gpu.py").read_text(encoding="utf-8")
    check("def release_stage_resources" in ug_src, "release_stage_resources exists")
    rel = ug_src[ug_src.find("def release_stage_resources"):]
    rel = rel[:rel.find("\ndef ")] if "\ndef " in rel else rel
    check(rel.count("gc.collect()") >= 2, "release_stage_resources runs gc.collect() twice")
    check("release_gpu_memory(tag)" in rel and "_malloc_trim()" in rel,
          "release_stage_resources chains CUDA release + malloc_trim")
    check("def _malloc_trim" in ug_src and "malloc_trim(0)" in ug_src,
          "ctypes malloc_trim(0) helper present")
    check("device_count" in ug_src[ug_src.find("def safe_cuda_cleanup"):] and
          "for dev_id in range(device_count)" in ug_src,
          "safe_cuda_cleanup loops every visible CUDA device")
    cleanup = ug_src[ug_src.find("def safe_cuda_cleanup"):]
    check("cuda.empty_cache()" in cleanup and "ipc_collect()" in cleanup,
          "per-device empty_cache + ipc_collect")
    check("AHSAN_LLM_GPU_RESERVE_GIB" in ug_src and '"2.2"' in ug_src,
          "configure_t4_inference honors AHSAN_LLM_GPU_RESERVE_GIB default 2.2")
    check("def parallel_worker_capacity" in ug_src,
          "parallel_worker_capacity exists")
    check("14.0" in ug_src and "6.0" in ug_src and "9.0" in ug_src
          and "GPU_WORKER_THROTTLE" in ug_src,
          "throttle thresholds 14.0/6.0/9.0 + structured warning")
    rgi = ug_src[ug_src.find("def run_gpu_workers"):]
    check("parallel_worker_capacity(len(gpu_jobs))" in rgi,
          "run_gpu_workers consults the directive capacity")
    entry = ug_src[ug_src.find("def _gpu_worker_entry"):]
    check("torch.cuda.set_device(0)" in entry,
          "worker entry pins torch.cuda.set_device(0)")
    check('os.environ["AHSAN_LLM_GPU_RESERVE_GIB"] = "2.2"' in cell,
          "cell exports AHSAN_LLM_GPU_RESERVE_GIB=2.2")

    # Functional: helpers never raise in this sandbox (no GPU required).
    import utils_gpu
    check(utils_gpu.parallel_worker_capacity(1) == 1, "capacity(1) == 1")
    check(utils_gpu.parallel_worker_capacity(2) in (1, 2), "capacity(2) in {1,2}")
    check(isinstance(utils_gpu._malloc_trim(), bool), "_malloc_trim returns bool")
    released = utils_gpu.release_stage_resources("memory_hardening_test")
    check(isinstance(released, int), "release_stage_resources never raises")

    # ---- Sub-phase teardown wiring ----
    s1 = (ENGINE / "stage1_separate.py").read_text(encoding="utf-8")
    check('release_stage_resources("stage1 BS-RoFormer -> De-Reverb")' in s1,
          "stage1 BS-RoFormer -> De-Reverb teardown")
    s3 = (ENGINE / "stage3_diarize.py").read_text(encoding="utf-8")
    check('release_stage_resources("stage3 pre-diarization -> pyannote")' in s3,
          "stage3 -> pyannote teardown")
    s5 = (ENGINE / "stage5_translate.py").read_text(encoding="utf-8")
    check('release_stage_resources(f"stage5 NLLB-200 -> {TRANSLATION_MODEL}")' in s5,
          "stage5 NLLB -> selected Qwen teardown")
    check(s5.count("torch.cuda.set_device(0)") >= 1 and "configure_t4_inference(torch)" in s5,
          "stage5 worker pins device + T4 reserve")
    s6 = (ENGINE / "stage6_tts.py").read_text(encoding="utf-8")
    check(s6.count('release_stage_resources("stage6 TTS -> Whisper QA")') == 2,
          "stage6 TTS -> Whisper QA teardown at both QA loaders")
    check("torch.cuda.set_device(0)" in s6 and "configure_t4_inference(torch)" in s6,
          "stage6 worker pins device + T4 reserve")
    main_src = (ENGINE / "main.py").read_text(encoding="utf-8")
    check(main_src.count("release_stage_resources(stage)") >= 2,
          "every stage exit runs release_stage_resources via _run_stage")

    # ---- Buffer hygiene (post-write dels) ----
    check("del timeline" in (ENGINE / "stage7_align.py").read_text(encoding="utf-8"),
          "stage7 del timeline after PCM_16 write")
    s8 = s8_src
    check("del response" in s8 and "del restored" in s8,
          "stage8 del response/restored after writes")
    s9 = (ENGINE / "stage9_mix.py").read_text(encoding="utf-8")
    check("del output" in s9 and "del mixed" in s9,
          "stage9 del environment-match output + fallback mix")
    check("del dry, background, mix, vocals" in s1 and "del stereo, bg, mix, vocals" in s1,
          "stage1 del dereverb/true-stereo stems after writes")
    check("del samples" in s6, "stage6 del per-line clip after write")

    # ---- Zero-regression spot checks on the cell ----
    for needle in (
        "VOICE_CLONING = True",
        "Qwen/Qwen3-14B",
        "ENABLE_AV_DIARIZATION_MERGE = True",
        "ENABLE_NONVERBAL_VOCAL_PASSTHROUGH = True",
        "DUCK_LOOKAHEAD_MS = 0.0",
        "OVERRUN_LADDER = True",
        "_post_encode_tp_check",
    ):
        check(needle in cell, f"no-regression: {needle}")

    if FAILURES:
        print(f"memory_hardening_test: {len(FAILURES)} FAILURES")
        return 1
    print("memory_hardening_test: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
