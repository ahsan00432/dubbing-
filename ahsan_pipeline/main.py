from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import warnings
from pathlib import Path
from typing import Callable

from utils_gpu import safe_cuda_cleanup


def _cuda_is_available(torch_module: object) -> bool:
    """Return False on any CUDA query failure instead of raising."""
    try:
        return bool(torch_module.cuda.is_available())  # type: ignore[attr-defined]
    except Exception as exc:
        print(f"WARNING: CUDA availability check failed: {type(exc).__name__}: {exc}", flush=True)
        return False

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:128")


def _configure_cli_environment() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--dry-run", "--tts-dry-run", action="store_true")
    arguments, _unknown = parser.parse_known_args()
    if arguments.dry_run:
        os.environ["AHSAN_TTS_DRY_RUN"] = "1"
    if arguments.config:
        os.environ["AHSAN_RUN_CONFIG"] = arguments.config
    if arguments.resume:
        os.environ["AHSAN_RESUME"] = "1"
    elif arguments.fresh:
        os.environ["AHSAN_RESUME"] = "0"


_configure_cli_environment()

from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text
from tqdm.auto import tqdm

from config import (
    AUDIO_RATE,
    BASE_WORK_ROOT,
    BACKGROUND_DUCK_ATTACK_MS,
    BACKGROUND_DUCK_RELEASE_MS,
    BACKGROUND_DUCK_DEPTH_DB,
    EARLY_REFLECTION_MS,
    EARLY_REFLECTION_WET,
    ENABLE_ORIGINAL_SPEECH_SUPPRESSION,
    CHARACTER_ALIAS_MAP,
    CHARACTER_PROFILE_PROMPT_VERSION,
    CHECKPOINT_ROOT,
    CUSTOM_END_SEC,
    CUSTOM_START_SEC,
    DIARIZATION_MODEL,
    DIARIZATION_MODEL_REVISION,
    DIARIZATION_OVERLAP_SEC,
    DIALOGUE_BOUNDARY_FADE_MS,
    DIALOGUE_MIN_GAP_MS,
    ENABLE_VISUAL_LIPSYNC,
    FINAL_AUDIO_BITRATE,
    FINAL_LOUDNESS,
    MAX_CHARACTER_VOICES,
    INPUT_WORK_ROOT,
    INPUT_ROOT,
    MAX_WORKING_GB,
    MAX_OUTPUT_GB,
    MUSE_TALK_COMMIT,
    MUSE_TALK_VERSION,
    ACTIVE_SPEAKER_APERTURE_STD_MIN,
    ACTIVE_SPEAKER_SCORE_MARGIN,
    GFPGAN_MODEL_PATH,
    GFPGAN_RESTORE_WEIGHT,
    MUSE_TALK_FACE_EMA_ALPHA,
    MUSE_TALK_LOWER_FACE_MASK_SIGMA,
    MUSE_TALK_SPEECH_FADE_FRAMES,
    MUSE_TALK_SPEECH_PADDING_FRAMES,
    MUSE_TALK_SPEECH_THRESHOLD_DBFS,
    NLLB_TRANSLATION_MODEL,
    NLLB_TRANSLATION_REVISION,
    MAX_TTS_CHUNK_CHARACTERS,
    MAX_TTS_STRETCH,
    OUTPUT_ROOT,
    ORIGINAL_SPEECH_SUPPRESSION_DB,
    PROFILE_MODEL,
    PREVIEW_10_MIN,
    PREVIEW_DURATION_SEC,
    RANDOM_SMOKE_DURATION_SEC,
    RANDOM_SMOKE_TEST,
    RUN_MODE,
    ROOM_TONE_LOOP_CROSSFADE_MS,
    ROOM_TONE_TARGET_DBFS,
    ROOM_TONE_WINDOW_SEC,
    RESUME,
    SEPARATION_CHUNK_MINUTES,
    SEPARATION_OVERLAP_SEC,
    SOURCE_LANGUAGE,
    SILERO_VAD_MODEL_VERSION,
    SILERO_VAD_THRESHOLD,
    MIN_TTS_STRETCH,
    SPEECH_ACTIVITY_THRESHOLD_DBFS,
    STAGE_DIRS,
    STAGE_FEATURES,
    SUBTITLE_NAME,
    SUBTITLE_ALREADY_TRANSLATED,
    TARGET_LANGUAGE,
    TARGET_LANGUAGE_NAME,
    TRANSLATION_PROMPT_VERSION,
    TRANSLATION_MODEL,
    TRANSLATION_MODEL_REVISION,
    VOCAL_SEPARATION_MODEL,
    TTS_BACKEND,
    LOCAL_TTS_PROVIDERS,
    TTS_PROVIDER,
    TTS_LANGUAGE,
    TTS_DEVICE,
    MAYA2_VOICE,
    VEENA_4BIT,
    SOOKTAM2_DEFAULT_REF_WAV,
    SOOKTAM2_DEFAULT_REF_TEXT,
    PARLER_STYLE_PROMPT,
    TTS_FALLBACK_BACKEND,
    TTS_FALLBACK_MODEL,
    TTS_FALLBACK_MODEL_DIR,
    TTS_FALLBACK_MODEL_REVISION,
    TTS_USES_VOICE_CLONING,
    TTS_CHUNK_PAUSE_MS,
    TTS_GENERATION_STEPS,
    AUTO_REGENERATE_SILENT_TTS,
    TTS_SILENCE_REGENERATION_ATTEMPTS,
    ENABLE_TTS_SPEECH_QA,
    TTS_QA_REGENERATION_ATTEMPTS,
    TTS_QA_RETRY_STEP_INCREMENT,
    TTS_ASR_MAX_CHAR_ERROR_RATE,
    TTS_ASR_NEAR_MISS_MAX_CHAR_ERROR_RATE,
    TTS_ASR_MODEL,
    TTS_ASR_REVISION,
    TTS_MODEL,
    TTS_MODEL_DIR,
    TTS_MODEL_REVISION,
    VIDEO_NAME,
    AUTO_GENERATE_SUBTITLES,
    USE_VOCAL_SEPARATION,
    VOICE_REFERENCE_MAX_SEC,
    VOICE_REFERENCE_FALLBACK_MIN_SEC,
    STAGE_FEATURES,
    set_run_directory,
)
import config as pipeline_config
from stage1_separate import run as separate_audio
from stage2_prepare import run as prepare_vocals
from stage3_diarize import parse_srt, parse_srt_intervals, run as diarize
from stage4_profile import run as profile_characters
from stage5_translate import (
    run as translate,
    source_text_is_supported,
    validate_source_subtitles,
)
from stage6_tts import run as synthesize
from stage7_align import run as align_dialogue, write_srt
from final_srt_stage import write_speaker_mapping, write_timing_report
from stage8_restore import run as restore_audio
from stage9_mix import run as mix_audio
from utils_gpu import (
    checkpoint_is_done,
    checkpoint_path,
    gpu_preflight,
    input_signature,
    require_binary,
    run_ffmpeg_with_progress,
    release_stage_resources,
    release_vram,
    save_checkpoint,
    validate_ffmpeg_output,
    write_json,
)
CONSOLE = Console()


def _wait_for_musetalk_setup() -> None:
    import time

    if not ENABLE_VISUAL_LIPSYNC:
        return
    setup_status_value = os.environ.get(
        "AHSAN_MUSETALK_SETUP_STATUS_FILE", ""
    ).strip()
    if not setup_status_value:
        return
    setup_status_path = Path(setup_status_value)
    write_json(setup_status_path, {"status": "requested"})
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        try:
            status = json.loads(
                setup_status_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            status = {}
        if isinstance(status, dict):
            if status.get("status") == "ready":
                return
            if status.get("status") == "failed":
                raise RuntimeError(
                    "Deferred MuseTalk setup failed: "
                    + str(status.get("error", "unknown setup error"))
                )
        time.sleep(0.5)
    raise TimeoutError(
        "Timed out waiting for MuseTalk setup at Stage 10."
    )


warnings.filterwarnings(
    "ignore",
    message=r".*deprecated.*",
    category=Warning,
    module=r"torchaudio(\..*)?",
)
warnings.filterwarnings(
    "ignore",
    message=r".*TF32.*",
    category=UserWarning,
    module=r"pyannote(\..*)?",
)


def _input_files_with_suffix(suffix: str) -> list[Path]:
    return sorted(
        path
        for path in INPUT_ROOT.rglob("*")
        if path.is_file() and path.suffix.lower() == suffix.lower()
    )


def _paired_media_candidate(
    candidates: list[Path],
    suffix: str,
    partners: list[Path] | None = None,
) -> Path | None:
    partner_suffix = ".srt" if suffix.lower() == ".mp4" else ".mp4"
    if partners is None:
        partners = _input_files_with_suffix(partner_suffix)
    matching_stems = [
        candidate
        for candidate in candidates
        if any(partner.stem.casefold() == candidate.stem.casefold() for partner in partners)
    ]
    if len(matching_stems) == 1:
        return matching_stems[0]
    paired = [
        candidate
        for candidate in candidates
        if sum(partner.parent == candidate.parent for partner in partners) == 1
    ]
    return paired[0] if len(paired) == 1 else None


def _validate_pretranslated_subtitles(subtitle_path: Path) -> tuple[str, str]:
    """SRT already in TARGET_LANGUAGE: check its script, return the spoken language."""
    from stage3_diarize import parse_srt as _parse
    from stage5_translate import _script_problem

    names = {"tr": "Turkish", "ur": "Urdu", "en": "English", "ar": "Arabic"}
    configured = str(SOURCE_LANGUAGE).strip().lower()
    if configured not in names:
        raise RuntimeError(
            "SUBTITLE_ALREADY_TRANSLATED=True needs SOURCE_LANGUAGE set to 'tr', 'en', "
            "'ar' or 'ur' (the spoken language of the video), not 'auto'."
        )
    rows = _parse(subtitle_path)
    if not rows:
        raise RuntimeError(f"Pre-translated SRT has no cues: {subtitle_path.name}")
    for row in rows:
        problem = _script_problem(str(row.get("text", "")), TARGET_LANGUAGE)
        if problem:
            raise RuntimeError(
                f"Pre-translated SRT cue {row.get('index', '?')} is not valid "
                f"{TARGET_LANGUAGE} script: {problem}."
            )
    return configured, names[configured]


def _supported_subtitle_candidates() -> list[Path]:
    candidates = _input_files_with_suffix(".srt")
    if SUBTITLE_ALREADY_TRANSLATED:
        # Pre-translated SRT is in TARGET_LANGUAGE, so the source-script filter is skipped.
        return list(candidates)
    supported_candidates = []
    for candidate in candidates:
        text = candidate.read_text(encoding="utf-8-sig")
        if source_text_is_supported(text, SOURCE_LANGUAGE):
            supported_candidates.append(candidate)
    return supported_candidates


def _locate_input(
    filename: str,
    suffix: str,
    paired_with: Path | None = None,
) -> Path:
    if filename.strip():
        configured_path = Path(filename).expanduser()
        if configured_path.is_file():
            allowed = (
                {".mp4", ".mkv", ".mov"}
                if suffix.lower() == ".mp4"
                else ({".srt", ".vtt"} if suffix.lower() == ".srt" else {suffix.lower()})
            )
            if configured_path.suffix.lower() not in allowed:
                raise ValueError(
                    f"Configured input {filename!r} does not have an expected "
                    f"{', '.join(sorted(allowed))} extension."
                )
            return configured_path.resolve()
        if not INPUT_ROOT.is_dir():
            raise FileNotFoundError(f"Kaggle input mount is missing: {INPUT_ROOT}")
        named = [
            path
            for path in INPUT_ROOT.rglob("*")
            if path.is_file() and path.name.casefold() == filename.casefold()
        ]
        if len(named) == 1:
            if named[0].suffix.lower() != suffix.lower():
                raise ValueError(
                    f"Configured input {filename!r} does not have the expected {suffix} extension."
                )
            return named[0]
        if len(named) > 1:
            raise RuntimeError(
                f"Found multiple files named {filename!r} in Kaggle input:\n"
                + "\n".join(str(path) for path in named)
            )
        raise FileNotFoundError(
            f"Could not find the configured input file {filename!r} in {INPUT_ROOT}."
        )

    if not INPUT_ROOT.is_dir():
        raise FileNotFoundError(f"Kaggle input mount is missing: {INPUT_ROOT}")
    extensions = {suffix.lower()}
    if suffix.lower() == ".mp4":
        extensions.update({".mkv", ".mov"})
    candidates = [
        path
        for extension in extensions
        for path in (
            _supported_subtitle_candidates()
            if extension == ".srt"
            else _input_files_with_suffix(extension)
        )
    ]
    if not candidates and suffix.lower() == ".srt":
        available = _input_files_with_suffix(".srt")
        if available:
            raise RuntimeError(
                "No supported Turkish or Urdu SRT was found in Kaggle input. Set SUBTITLE_NAME "
                "to a Turkish or Urdu subtitle file."
            )
    if len(candidates) == 1:
        return candidates[0]

    if paired_with is not None:
        matching = [candidate for candidate in candidates if candidate.parent == paired_with.parent]
        if len(matching) == 1:
            return matching[0]

    partners = (
        _supported_subtitle_candidates()
        if suffix.lower() == ".mp4"
        else _input_files_with_suffix(".mp4")
    )
    paired_candidate = _paired_media_candidate(candidates, suffix, partners)
    if paired_candidate is not None:
        return paired_candidate
    raise FileNotFoundError(
        f"Could not automatically identify one input file ending in {suffix} in {INPUT_ROOT}; "
        f"found {len(candidates)} file(s) ending in {suffix}:\n"
        + "\n".join(str(path) for path in candidates)
    )


def _stage_smoke_clip_with_generated_subtitles() -> tuple[Path, Path]:
    """Smoke mode without subtitles: clip ONE 60s window first, then
    transcribe only that window — never the full episode.  The window
    choice is deterministic (seeded by video identity + duration) so
    restarts/resume reuse the same clip and cached subtitles."""
    video_source = _locate_input(VIDEO_NAME, ".mp4")
    duration = _probe_duration(video_source)
    if duration < RANDOM_SMOKE_DURATION_SEC:
        raise RuntimeError(
            f"Random smoke test needs at least {RANDOM_SMOKE_DURATION_SEC} seconds of video; "
            f"the selected video is {duration:.1f} seconds."
        )
    max_start = duration - RANDOM_SMOKE_DURATION_SEC
    try:
        _vsize = video_source.stat().st_size
    except Exception:
        _vsize = 0
    seed_material = (
        f"{video_source.name}|{_vsize}|{duration:.3f}"
    ).encode("utf-8")
    rng = random.Random(int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big"))
    candidates: list[float] = []

    def _add_candidate(value: float) -> None:
        rounded = round(min(max(0.0, float(value)), max_start), 3)
        if rounded not in candidates:
            candidates.append(rounded)

    _add_candidate(rng.uniform(0.0, max_start))
    _add_candidate(max_start * 0.25)
    _add_candidate(max_start * 0.5)
    _add_candidate(max_start * 0.75)
    _add_candidate(0.0)
    _add_candidate(max_start)
    input_dir = INPUT_WORK_ROOT
    input_dir.mkdir(parents=True, exist_ok=True)
    chosen_start: float | None = None
    chosen_srt: Path | None = None
    for attempt, start_sec in enumerate(candidates[:6], start=1):
        CONSOLE.print(
            f"[cyan]Smoke test without subtitles: trying 60s window at "
            f"{start_sec:.0f}s (attempt {attempt}) — transcribing only this window…[/]"
        )
        try:
            clip_srt = _generate_subtitles(
                video_source,
                start_sec=start_sec,
                duration_sec=float(RANDOM_SMOKE_DURATION_SEC),
            )
            cues = parse_srt(clip_srt)
        except Exception as exc:
            CONSOLE.print(
                f"[yellow]Smoke window at {start_sec:.0f}s failed "
                f"({type(exc).__name__}: {exc}); trying another window.[/]"
            )
            continue
        if cues:
            chosen_start, chosen_srt = start_sec, clip_srt
            break
        CONSOLE.print(
            f"[yellow]Smoke window at {start_sec:.0f}s has no dialogue; "
            "trying another window.[/]"
        )
    if chosen_start is None or chosen_srt is None:
        raise RuntimeError(
            "Random smoke test could not find a 60-second window with spoken "
            "dialogue (auto-generated subtitles)."
        )
    CONSOLE.print(
        f"[cyan]Smoke test: using auto-generated subtitles from window "
        f"at {chosen_start:.0f}s.[/]"
    )
    staged_srt = input_dir / f"{video_source.stem}.srt"
    shutil.copy2(chosen_srt, staged_srt)
    clip_sidecar = _word_timestamp_sidecar_path(chosen_srt)
    if clip_sidecar.is_file():
        shutil.copy2(clip_sidecar, _word_timestamp_sidecar_path(staged_srt))
    staged_video = input_dir / (
        f"{video_source.stem}_smoke_clip_{int(round(chosen_start))}.mp4"
    )
    reusable = False
    if staged_video.is_file():
        try:
            reusable = abs(
                _probe_duration(staged_video) - RANDOM_SMOKE_DURATION_SEC
            ) <= 2.0
        except Exception:
            reusable = False
    if reusable:
        CONSOLE.print(f"[cyan]Reusing cached smoke-test clip:[/] {staged_video}")
    else:
        if staged_video.exists() or staged_video.is_symlink():
            staged_video.unlink()
        run_ffmpeg_with_progress(
            [
                "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{chosen_start:.3f}",
                "-i", str(video_source),
                "-t", str(RANDOM_SMOKE_DURATION_SEC),
                "-map", "0:v:0",
                "-map", "0:a?",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "23",
                "-c:a", "aac",
                "-b:a", "192k",
                "-avoid_negative_ts", "make_zero",
                str(staged_video),
            ],
            duration_seconds=float(RANDOM_SMOKE_DURATION_SEC),
            description="Preparing smoke-test clip (auto-subtitles)",
        )
    return staged_video, staged_srt


def _stage_input_files() -> tuple[Path, Path]:
    CONSOLE.print("[cyan]Locating input video/subtitles in Kaggle input…[/]")
    if AUTO_GENERATE_SUBTITLES and RANDOM_SMOKE_TEST:
        return _stage_smoke_clip_with_generated_subtitles()
    if AUTO_GENERATE_SUBTITLES:
        video_source = _locate_input(VIDEO_NAME, ".mp4")
        if PREVIEW_10_MIN:
            CONSOLE.print(
                "[cyan]Auto-subtitles will be generated for the first "
                "10 minutes only (preview mode).[/]"
            )
            subtitle_source = _generate_subtitles(
                video_source,
                start_sec=0.0,
                duration_sec=float(PREVIEW_DURATION_SEC),
            )
        elif RUN_MODE == 4:
            CONSOLE.print(
                f"[cyan]Auto-subtitles will be generated for the custom "
                f"range {CUSTOM_START_SEC:.0f}s\u2013{CUSTOM_END_SEC:.0f}s only.[/]"
            )
            subtitle_source = _generate_subtitles(
                video_source,
                start_sec=float(CUSTOM_START_SEC),
                duration_sec=float(CUSTOM_END_SEC - CUSTOM_START_SEC),
                timestamp_offset=float(CUSTOM_START_SEC),
            )
        else:
            subtitle_source = _generate_subtitles(video_source)
    else:
        subtitle_source = _locate_input(SUBTITLE_NAME, ".srt")
        video_source = _locate_input(VIDEO_NAME, ".mp4", paired_with=subtitle_source)
    input_dir = INPUT_WORK_ROOT
    input_dir.mkdir(parents=True, exist_ok=True)
    staged_video = input_dir / video_source.name
    staged_srt = input_dir / f"{video_source.stem}.srt" if AUTO_GENERATE_SUBTITLES else input_dir / subtitle_source.name

    if staged_video.exists() or staged_video.is_symlink():
        staged_video.unlink()
    staged_video.symlink_to(video_source)
    if AUTO_GENERATE_SUBTITLES:
        shutil.copy2(subtitle_source, staged_srt)
        source_words = _word_timestamp_sidecar_path(subtitle_source)
        if source_words.is_file():
            shutil.copy2(
                source_words,
                _word_timestamp_sidecar_path(staged_srt),
            )
    elif subtitle_source.suffix.lower() == ".vtt":
        _convert_vtt_to_srt(subtitle_source, staged_srt)
        try:
            # Preserve the source mtime (as copy2 does for .srt) so the
            # input signature / run_id stays identical across restarts and
            # resume finds the previous run's checkpoints.
            _vtt_stat = subtitle_source.stat()
            os.utime(staged_srt, ns=(_vtt_stat.st_atime_ns, _vtt_stat.st_mtime_ns))
        except OSError:
            pass
    else:
        shutil.copy2(subtitle_source, staged_srt)
    return staged_video, staged_srt


def _format_srt_timestamp(seconds: float) -> str:
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02},{milliseconds:03}"


def _word_timestamp_sidecar_path(subtitles: Path) -> Path:
    return subtitles.with_name(f"{subtitles.stem}_words.json")


def _group_whisper_word_chunks(chunks: list[dict]) -> list[dict]:
    words = []
    for chunk in chunks:
        bounds = chunk.get("timestamp")
        text = str(chunk.get("text", "")).strip()
        if not bounds or len(bounds) != 2 or not text:
            continue
        start, end = bounds
        if start is None or end is None:
            continue
        start, end = float(start), float(end)
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            continue
        words.append({"text": text, "start": start, "end": end})

    cues = []
    current = []

    def finish_cue() -> None:
        if not current:
            return
        text = re.sub(
            r"\s+([,.;:!?…؟۔])",
            r"\1",
            " ".join(word["text"] for word in current),
        ).strip()
        if text:
            cues.append(
                {
                    "index": len(cues),
                    "start": current[0]["start"],
                    "end": current[-1]["end"],
                    "text": text,
                    "words": [dict(word) for word in current],
                }
            )
        current.clear()

    for word in words:
        if current:
            previous = current[-1]
            gap = word["start"] - previous["end"]
            duration = word["end"] - current[0]["start"]
            char_count = sum(len(part["text"]) for part in current)
            if (
                gap > 0.85
                or duration >= 5.5
                or char_count + len(word["text"]) > 72
                or re.search(r"[.!?…؟۔]$", previous["text"])
            ):
                finish_cue()
        current.append(word)
    finish_cue()
    return cues


def _clip_word_timestamp_sidecar(
    source_subtitles: Path,
    output_subtitles: Path,
    entries: list[dict],
    *,
    offset_seconds: float,
    duration_seconds: float,
) -> None:
    source_path = _word_timestamp_sidecar_path(source_subtitles)
    if not source_path.is_file():
        return
    try:
        source_data = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot read Whisper word-timestamp sidecar {source_path}: {exc}"
        ) from exc
    cues_by_index = {
        int(row["index"]): row
        for row in source_data.get("cues", [])
        if isinstance(row, dict) and "index" in row
    }
    range_end = offset_seconds + duration_seconds
    clipped = []
    for new_index, entry in enumerate(entries):
        source_cue = cues_by_index.get(int(entry["index"]))
        if source_cue is None:
            continue
        words = []
        for word in source_cue.get("words", []):
            start = max(offset_seconds, float(word["start"]))
            end = min(range_end, float(word["end"]))
            if end > start:
                words.append(
                    {
                        "text": str(word["text"]),
                        "start": start - offset_seconds,
                        "end": end - offset_seconds,
                    }
                )
        clipped.append(
            {
                "index": new_index,
                "start": max(0.0, float(entry["start"])),
                "end": min(duration_seconds, float(entry["end"])),
                "words": words,
            }
        )
    _word_timestamp_sidecar_path(output_subtitles).write_text(
        json.dumps({"version": 1, "cues": clipped}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _generate_subtitles(
    video_path: Path,
    *,
    start_sec: float = 0.0,
    duration_sec: float | None = None,
    timestamp_offset: float = 0.0,
) -> Path:
    import torch
    from transformers import pipeline

    start_sec = max(0.0, float(start_sec or 0.0))
    range_duration = None if duration_sec is None else max(0.0, float(duration_sec))
    try:
        _vstat = video_path.stat()
        _ver = hashlib.sha256(
            f"{video_path.name}|{_vstat.st_size}|{_vstat.st_mtime_ns}".encode("utf-8")
        ).hexdigest()[:10]
    except Exception:
        _ver = "noversion"
    if range_duration is None and start_sec == 0.0:
        suffix = f"_{_ver}"
    else:
        suffix = f"_{int(round(start_sec))}_{int(round(range_duration or 0.0))}_{_ver}"
    output = INPUT_WORK_ROOT / f"{video_path.stem}_whisper{suffix}.srt"
    output.parent.mkdir(parents=True, exist_ok=True)
    # Deterministic cache: never re-transcribe a range that already worked.
    if output.is_file() and output.stat().st_size > 0:
        try:
            if parse_srt(output):
                CONSOLE.print(
                    f"[cyan]Reusing cached auto-generated subtitles:[/] {output}"
                )
                return output
        except Exception:
            pass
    audio_path = INPUT_WORK_ROOT / f"{video_path.stem}_asr{suffix}.wav"
    try:
        total_duration = _probe_duration(video_path)
    except Exception:
        total_duration = 0.0
    if range_duration is not None:
        extract_span = range_duration
        CONSOLE.print(
            f"[cyan]Auto-subtitles: extracting {extract_span:.0f}s of audio from "
            f"{start_sec:.0f}s (range only, not the full video)…[/]"
        )
    else:
        extract_span = max(0.0, total_duration - start_sec)
        CONSOLE.print(
            f"[cyan]Auto-subtitles: extracting full audio "
            f"({total_duration / 60:.1f} min) — this can take a while; "
            "progress is shown below…[/]"
        )
    ffmpeg_args = ["-hide_banner", "-loglevel", "error", "-y"]
    if start_sec > 0:
        ffmpeg_args += ["-ss", f"{start_sec:.3f}"]
    ffmpeg_args += ["-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000"]
    if range_duration is not None:
        ffmpeg_args += ["-t", f"{range_duration:.3f}"]
    ffmpeg_args += ["-c:a", "pcm_s16le", str(audio_path)]
    if extract_span > 0:
        run_ffmpeg_with_progress(
            ffmpeg_args,
            duration_seconds=extract_span,
            description="Extracting audio for auto-subtitles",
        )
    else:
        subprocess.run(["ffmpeg"] + ffmpeg_args, check=True)
    validate_ffmpeg_output(audio_path)
    CONSOLE.print(
        "[cyan]Auto-subtitles: loading Whisper large-v3-turbo "
        "(first run downloads the model)…[/]"
    )
    transcriber = pipeline(
        "automatic-speech-recognition",
        model=str(
            getattr(pipeline_config, "WHISPER_ASR_MODEL", "openai/whisper-large-v3-turbo")
        ),
        revision=getattr(pipeline_config, "WHISPER_ASR_REVISION", None),
        device=0 if _cuda_is_available(torch) else -1,
    )
    CONSOLE.print(
        f"[cyan]Auto-subtitles: transcribing {extract_span / 60:.1f} min of audio "
        "with Whisper (word timestamps)…[/]"
    )
    language_names = {
        "tr": "turkish", "en": "english", "ar": "arabic", "es": "spanish",
    }
    language = language_names.get(SOURCE_LANGUAGE)
    options = {"return_timestamps": "word", "chunk_length_s": 30}
    if language:
        options["generate_kwargs"] = {"language": language}
    result = transcriber(str(audio_path), **options)
    cues = _group_whisper_word_chunks(result.get("chunks", []))
    if not cues:
        options["return_timestamps"] = True
        result = transcriber(str(audio_path), **options)
        legacy_cues = []
        for chunk in result.get("chunks", []):
            bounds = chunk.get("timestamp")
            text = str(chunk.get("text", "")).strip()
            if not bounds or len(bounds) != 2 or not text:
                continue
            start, end = bounds
            if start is None or end is None or end <= start:
                continue
            legacy_cues.append(
                {
                    "index": len(legacy_cues),
                    "start": float(start),
                    "end": float(end),
                    "text": text,
                    "words": [],
                }
            )
        cues = legacy_cues
    if not cues:
        raise RuntimeError("Whisper ASR returned no timestamped subtitle segments.")
    offset = float(timestamp_offset or 0.0)
    if offset:
        for cue in cues:
            cue["start"] = float(cue["start"]) + offset
            cue["end"] = float(cue["end"]) + offset
            for word in cue.get("words", []):
                word["start"] = float(word["start"]) + offset
                word["end"] = float(word["end"]) + offset
    entries = [
        f"{cue['index'] + 1}\n{_format_srt_timestamp(cue['start'])} --> "
        f"{_format_srt_timestamp(cue['end'])}\n{cue['text']}\n"
        for cue in cues
    ]
    output.write_text("\n".join(entries), encoding="utf-8")
    if any(cue["words"] for cue in cues):
        _word_timestamp_sidecar_path(output).write_text(
            json.dumps(
                {
                    "version": 1,
                    "cues": [
                        {
                            "index": cue["index"],
                            "start": cue["start"],
                            "end": cue["end"],
                            "words": cue["words"],
                        }
                        for cue in cues
                    ],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    CONSOLE.print(
        f"[cyan]Auto-subtitles ready:[/] {len(cues)} cue(s) -> {output}"
    )
    return output


def _convert_vtt_to_srt(source: Path, destination: Path) -> None:
    lines = source.read_text(encoding="utf-8-sig").splitlines()
    entries = []
    index = 0
    while index < len(lines):
        timing = lines[index].strip()
        index += 1
        if not timing or timing.upper().startswith(("WEBVTT", "NOTE")):
            continue
        if "-->" not in timing and index < len(lines) and "-->" in lines[index]:
            timing = lines[index].strip()
            index += 1
        if "-->" not in timing:
            continue
        timing = re.sub(r"(?<=\d)\.(?=\d{3})", ",", timing)
        text_lines = []
        while index < len(lines) and lines[index].strip():
            text_lines.append(lines[index].strip())
            index += 1
        if text_lines:
            entries.append(
                f"{len(entries) + 1}\n{timing}\n{' '.join(text_lines)}"
            )
    destination.write_text("\n\n".join(entries) + "\n", encoding="utf-8")


def _probe_duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    try:
        duration = float(result.stdout.strip())
    except ValueError as exc:
        raise RuntimeError(f"Unable to read video duration for {path}.") from exc
    if not math.isfinite(duration) or duration <= 0:
        raise RuntimeError(f"Video has invalid duration: {duration}.")
    return duration


def _bypass_vocal_separation(video_path: Path, duration: float) -> tuple[Path, Path]:
    stage_dir = STAGE_DIRS["separation"]
    stage_dir.mkdir(parents=True, exist_ok=True)
    vocals_path = stage_dir / "vocals.wav"
    background_path = stage_dir / "no_vocals.wav"
    run_ffmpeg_with_progress(
        [
            "-hide_banner", "-loglevel", "error", "-y", "-i", str(video_path),
            "-vn", "-ac", "2", "-ar", str(AUDIO_RATE), "-c:a", "pcm_s16le",
            str(vocals_path),
        ],
        duration_seconds=duration,
        description="Extracting source audio without vocal separation",
    )
    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", f"anullsrc=channel_layout=stereo:sample_rate={AUDIO_RATE}",
            "-t", f"{duration:.6f}", "-c:a", "pcm_s16le", str(background_path),
        ],
        check=True,
    )
    validate_ffmpeg_output(background_path)
    return vocals_path, background_path


def _choose_random_smoke_start(srt: Path, duration: float) -> float:
    if duration < RANDOM_SMOKE_DURATION_SEC:
        raise RuntimeError(
            f"Random smoke test needs at least {RANDOM_SMOKE_DURATION_SEC} seconds of video; "
            f"the selected video is {duration:.1f} seconds."
        )
    max_start = duration - RANDOM_SMOKE_DURATION_SEC
    candidates = []
    for item in parse_srt(srt):
        earliest = max(0.0, item["start"] - RANDOM_SMOKE_DURATION_SEC + 0.001)
        latest = min(max_start, item["end"] - 0.001)
        if earliest <= latest:
            candidates.append((earliest, latest))
    if not candidates:
        raise RuntimeError(
            "Random smoke test could not find a 60-second window overlapping dialogue subtitles."
        )
    seed_material = (
        f"{srt.resolve()}|{srt.stat().st_size}|{srt.stat().st_mtime_ns}|{duration:.3f}"
    ).encode("utf-8")
    rng = random.Random(int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "big"))
    earliest, latest = rng.choice(candidates)
    if latest <= earliest:
        return earliest
    return rng.uniform(earliest, latest)


def _prepared_preview(
    video: Path,
    srt: Path,
    duration: float,
    smoke_start_sec: float | None = None,
) -> tuple[Path, Path, float]:
    if RANDOM_SMOKE_TEST:
        if smoke_start_sec is None:
            if AUTO_GENERATE_SUBTITLES:
                # _stage_input_files already clipped one 60s window and
                # generated subtitles for exactly that window.
                return video, srt, duration
            raise RuntimeError("Random smoke-test start time was not selected.")
        preview_dir = pipeline_config.WORK_ROOT / "preview"
        preview_dir.mkdir(parents=True, exist_ok=True)
        preview_video = preview_dir / "input_random_smoke.mp4"
        preview_srt = preview_dir / "native_random_smoke.srt"
        run_ffmpeg_with_progress(
            [
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video),
                "-ss",
                f"{smoke_start_sec:.3f}",
                "-t",
                str(RANDOM_SMOKE_DURATION_SEC),
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                "23",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-avoid_negative_ts",
                "make_zero",
                str(preview_video),
            ],
            duration_seconds=float(RANDOM_SMOKE_DURATION_SEC),
            description="Preparing random 1-minute smoke test",
        )
        preview_duration = _probe_duration(preview_video)
        if preview_duration < RANDOM_SMOKE_DURATION_SEC - 1:
            raise RuntimeError(
                f"Smoke-test clip is only {preview_duration:.2f} seconds; "
                f"expected about {RANDOM_SMOKE_DURATION_SEC}."
            )
        smoke_end_sec = smoke_start_sec + preview_duration
        entries = []
        for item in parse_srt(srt):
            if item["start"] >= smoke_end_sec or item["end"] <= smoke_start_sec:
                continue
            entry = dict(item)
            entry["start"] = max(0.0, item["start"] - smoke_start_sec)
            entry["end"] = min(preview_duration, item["end"] - smoke_start_sec)
            if entry["end"] > entry["start"]:
                entries.append(entry)
        if not entries:
            raise RuntimeError("Random smoke-test segment contains no spoken subtitle dialogue.")
        write_srt(entries, preview_srt, translated=False)
        _clip_word_timestamp_sidecar(
            srt,
            preview_srt,
            entries,
            offset_seconds=smoke_start_sec,
            duration_seconds=preview_duration,
        )
        return preview_video, preview_srt, preview_duration

    if RUN_MODE == 4:
        if CUSTOM_START_SEC < 0 or CUSTOM_END_SEC <= CUSTOM_START_SEC:
            raise ValueError("Custom range requires end time after start time.")
        if CUSTOM_START_SEC >= duration:
            raise ValueError("Custom range starts beyond the end of the video.")
        preview_dir = pipeline_config.WORK_ROOT / "preview"
        preview_dir.mkdir(parents=True, exist_ok=True)
        preview_video = preview_dir / "input_custom_range.mp4"
        preview_srt = preview_dir / "native_custom_range.srt"
        preview_duration = min(CUSTOM_END_SEC, duration) - CUSTOM_START_SEC
        run_ffmpeg_with_progress(
            [
                "-hide_banner", "-loglevel", "error", "-y",
                "-ss", f"{CUSTOM_START_SEC:.3f}", "-i", str(video),
                "-t", f"{preview_duration:.3f}",
                "-map", "0:v:0", "-map", "0:a?",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23",
                "-c:a", "aac", "-b:a", "192k", "-avoid_negative_ts", "make_zero",
                str(preview_video),
            ],
            duration_seconds=preview_duration,
            description="Preparing custom time range",
        )
        entries = []
        range_end = CUSTOM_START_SEC + preview_duration
        for item in parse_srt(srt):
            if item["start"] >= range_end or item["end"] <= CUSTOM_START_SEC:
                continue
            entry = dict(item)
            entry["start"] = max(0.0, item["start"] - CUSTOM_START_SEC)
            entry["end"] = min(preview_duration, item["end"] - CUSTOM_START_SEC)
            if entry["end"] > entry["start"]:
                entries.append(entry)
        if not entries:
            raise RuntimeError("The selected time range contains no subtitle dialogue.")
        write_srt(entries, preview_srt, translated=False)
        _clip_word_timestamp_sidecar(
            srt,
            preview_srt,
            entries,
            offset_seconds=CUSTOM_START_SEC,
            duration_seconds=preview_duration,
        )
        return preview_video, preview_srt, preview_duration

    if not PREVIEW_10_MIN:
        return video, srt, duration
    preview_dir = pipeline_config.WORK_ROOT / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    preview_video = preview_dir / "input_preview_10min.mp4"
    preview_srt = preview_dir / "native_preview_10min.srt"
    if duration > PREVIEW_DURATION_SEC + 0.1:
        run_ffmpeg_with_progress(
            [
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(video),
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-c",
                "copy",
                "-t",
                str(PREVIEW_DURATION_SEC),
                str(preview_video),
            ],
            duration_seconds=min(duration, float(PREVIEW_DURATION_SEC)),
            description="Preparing 10-minute preview",
        )
        preview_duration = min(float(PREVIEW_DURATION_SEC), _probe_duration(preview_video))
    else:
        preview_video.unlink(missing_ok=True)
        preview_video.symlink_to(video)
        preview_duration = duration

    entries = [item for item in parse_srt(srt) if item["start"] < preview_duration]
    for item in entries:
        item["end"] = min(item["end"], preview_duration)
        if item["end"] <= item["start"]:
            raise RuntimeError(f"Preview clipping produced an empty subtitle at index {item['index']}.")
    if not entries:
        raise RuntimeError("No subtitle dialogue falls within the first ten minutes.")
    write_srt(entries, preview_srt, translated=False)
    _clip_word_timestamp_sidecar(
        srt,
        preview_srt,
        entries,
        offset_seconds=0.0,
        duration_seconds=preview_duration,
    )
    return preview_video, preview_srt, preview_duration


def _directory_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for current, _, names in os.walk(path):
        for name in names:
            file_path = Path(current, name)
            if file_path.is_symlink():
                continue
            try:
                total += file_path.stat().st_size
            except FileNotFoundError:
                continue
    return total


def _cleanup_stale_run_directories(active_run_id: str) -> None:
    runs_root = BASE_WORK_ROOT / "runs"
    if runs_root.is_symlink():
        raise RuntimeError(f"Refusing to clean symlinked run directory: {runs_root}")
    if not runs_root.exists():
        return
    if not runs_root.is_dir():
        raise RuntimeError(f"Run directory is not a directory: {runs_root}")

    removed_count = 0
    reclaimed_bytes = 0
    for candidate in runs_root.iterdir():
        if (
            candidate.name == active_run_id
            or candidate.is_symlink()
            or not candidate.is_dir()
            or len(candidate.name) != 16
            or any(character not in "0123456789abcdef" for character in candidate.name.lower())
        ):
            continue
        reclaimed_bytes += _directory_size(candidate)
        shutil.rmtree(candidate)
        removed_count += 1

    if removed_count:
        print(
            f"Removed {removed_count} stale run folder(s); "
            f"reclaimed {reclaimed_bytes / 1024**3:.2f} GiB.",
            flush=True,
        )


def _purge_recoverable_caches() -> int:
    """Delete regenerable pipeline-owned caches; return bytes reclaimed.

    Safe at startup (no models loaded yet): package-manager caches, torch
    hub checkpoints (already wiped before Stage 1), and incomplete HF
    download blobs. Model weights proper are never touched.
    """
    reclaimed = 0
    for cache_path in (
        Path("/tmp/uv_cache"),
        Path("/tmp/pip_build"),
        Path("/tmp/ai_cache/torch/hub/checkpoints"),
    ):
        try:
            if cache_path.exists():
                reclaimed += _directory_size(cache_path)
                shutil.rmtree(cache_path, ignore_errors=True)
        except Exception:
            continue
    roots = [Path("/tmp/huggingface")]
    _mcr = str(getattr(pipeline_config, "MODEL_CACHE_ROOT", "") or "")
    if _mcr:
        roots.append(Path(_mcr) / "huggingface")
    for root in roots:
        try:
            if not root.is_dir():
                continue
            for blob in root.rglob("*.incomplete"):
                try:
                    reclaimed += blob.stat().st_size
                    blob.unlink(missing_ok=True)
                except OSError:
                    continue
        except Exception:
            continue
    return reclaimed


def _enforce_storage_budget() -> None:
    tracked = (
        BASE_WORK_ROOT,
        Path("/tmp/ai_cache"),
        Path("/tmp/huggingface"),
        Path("/tmp/torch"),
        Path("/tmp/models"),
        Path("/tmp/musetalk-env"),
        Path("/tmp/uv_cache"),
        Path("/tmp/ahsan_venv_root"),
        Path("/tmp/pyvideotrans-main"),  # legacy fallback (pre-fastboot)
        Path("/tmp/pyvideotrans_source"),
        Path("/tmp/uv_python"),
        Path("/tmp/ahsan_pipeline"),
        OUTPUT_ROOT,
    )
    try:
        _prod_mcr = Path(str(getattr(pipeline_config, "MODEL_CACHE_ROOT", "") or ""))
        if str(_prod_mcr) and _prod_mcr not in tracked:
            tracked = tracked + (_prod_mcr,)
    except Exception:
        pass
    tracked_sizes = {
        path: _directory_size(path)
        for path in tracked
    }
    total = sum(tracked_sizes.values())
    limit = int(MAX_WORKING_GB * (1024**3))
    output_limit = int(MAX_OUTPUT_GB * (1024**3))
    disk_limit_gb = float(os.environ.get("AHSAN_MAX_DISK_GB", "45"))
    disk_reserve_gb = float(os.environ.get("AHSAN_DISK_RESERVE_GB", "4"))
    if not 0 < disk_limit_gb <= 60 or disk_reserve_gb < 1:
        raise ValueError(
            "Disk budget must be at most 60 GiB with at least 1 GiB reserved."
        )
    disk_limit = int(disk_limit_gb * (1024**3))
    disk_reserve = int(disk_reserve_gb * (1024**3))
    output_size = _directory_size(OUTPUT_ROOT)
    filesystems = {}
    for location in (Path("/tmp"), OUTPUT_ROOT):
        try:
            device = location.stat().st_dev
            usage = shutil.disk_usage(location)
        except OSError as exc:
            raise RuntimeError(f"Cannot inspect available disk space at {location}: {exc}") from exc
        filesystems[device] = (location, usage)
    free = min(usage.free for _, usage in filesystems.values())
    print(
        f"Pipeline storage: {total / 1024**3:.2f} GiB / "
        f"{disk_limit_gb:.0f} GiB total; scratch budget "
        f"{MAX_WORKING_GB:.0f} GiB; minimum free space "
        f"{free / 1024**3:.2f} GiB.",
        flush=True,
    )
    if total > min(limit, disk_limit - disk_reserve):
        stale_cache_paths = (
            Path("/tmp/uv_cache"),
            Path("/tmp/pip_build"),
        )
        reclaimed = 0
        for cache_path in stale_cache_paths:
            if not cache_path.exists():
                continue
            reclaimed += _directory_size(cache_path)
            shutil.rmtree(cache_path, ignore_errors=True)
        remaining_sizes = {
            path: _directory_size(path)
            for path in tracked
        }
        remaining = sum(remaining_sizes.values())
        if remaining > min(limit, disk_limit - disk_reserve):
            largest_paths = sorted(
                remaining_sizes.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:5]
            usage_details = "; ".join(
                f"{path}={size / 1024**3:.2f} GiB"
                for path, size in largest_paths
                if size
            )
            budget_gb = min(MAX_WORKING_GB, disk_limit_gb - disk_reserve_gb)
            try:
                free_after = min(
                    shutil.disk_usage(location).free
                    for location, _usage in filesystems.values()
                )
            except OSError:
                free_after = free
            # MAX_WORKING_GB is a housekeeping target, not a physical limit.
            # The real disk-full guard below (free < disk_reserve) is the
            # safety-critical check. Do not abort an otherwise successful
            # stage when the filesystem still has ample room: doing so also
            # skips the stage-6 model cleanup and leaves GBs behind.
            if free_after < disk_reserve * 2:
                raise RuntimeError(
                    f"Pipeline-owned files exceed the configured "
                    f"{budget_gb:.0f} GiB safe budget after cache cleanup "
                    f"({remaining / 1024**3:.2f} GiB used) and only "
                    f"{free_after / 1024**3:.2f} GiB is free. "
                    f"Largest tracked paths: {usage_details}. "
                    "Remove stale run outputs or lower model sizes."
                )
            print(
                f"WARNING: Scratch usage {remaining / 1024**3:.2f} GiB is above "
                f"the {budget_gb:.0f} GiB housekeeping budget, but "
                f"{free_after / 1024**3:.2f} GiB is free. Continuing. "
                f"Largest tracked paths: {usage_details}.",
                flush=True,
            )
        print(
            f"Cleaned stale cache data; reclaimed {reclaimed / 1024**3:.2f} GiB.",
            flush=True,
        )
    if output_size > output_limit:
        raise RuntimeError(
            f"Outputs exceed the configured {MAX_OUTPUT_GB:.0f} GiB Kaggle working "
            "directory budget. Remove stale rendered videos before continuing."
        )
    free = min(
        shutil.disk_usage(location).free
        for location, _usage in filesystems.values()
    )
    if free < disk_reserve:
        reclaimed = _purge_recoverable_caches()
        free = min(
            shutil.disk_usage(location).free
            for location, _usage in filesystems.values()
        )
        print(
            f"Storage recovery purge reclaimed {reclaimed / 1024**3:.2f} GiB; "
            f"free space now {free / 1024**3:.2f} GiB.",
            flush=True,
        )
    if free < disk_reserve:
        raise RuntimeError(
            f"Less than {disk_reserve_gb:.1f} GiB free on a pipeline filesystem "
            f"({free / 1024**3:.2f} GiB) even after purging recoverable caches; "
            "refusing to risk a disk-full crash. Restart the Kaggle session "
            "to clear ephemeral /tmp caches, or delete old model caches/run "
            "outputs under the working directory."
        )


def _require_free_space(required_gb: float, purpose: str) -> None:
    free_gb = shutil.disk_usage("/tmp").free / (1024**3)
    if free_gb < required_gb:
        raise RuntimeError(
            f"Need at least {required_gb:.1f} GiB free before {purpose}; "
            f"only {free_gb:.1f} GiB is available."
        )


def _hf_cache_dir(repo_id: str) -> Path:
    _root = getattr(pipeline_config, "MODEL_CACHE_ROOT", None)
    _hub = (
        Path(_root) / "huggingface" / "hub"
        if _root
        else Path("/tmp/ai_cache/huggingface/hub")
    )
    return _hub / ("models--" + repo_id.replace("/", "--"))


def _remove_model_cache(repo_id: str) -> None:
    _candidates = [
        _hf_cache_dir(repo_id),
        Path("/tmp/ai_cache/huggingface/hub") / ("models--" + repo_id.replace("/", "--")),
    ]
    for _candidate in _candidates:
        if _candidate.exists():
            shutil.rmtree(_candidate, ignore_errors=True)


_STAGE6_RELEASE_GLOBAL_NAMES = frozenset(
    {
        "translation_model",
        "translation_tokenizer",
        "nllb_model",
        "nllb_tokenizer",
        "asr_model",
        "asr_processor",
        "diarization_pipeline",
        "profile_model",
        "profile_tokenizer",
        "separator",
        "whisper_model",
        "whisper_processor",
        "tts_model",
        "tts_processor",
        "qa_model",
        "qa_processor",
    }
)


def _release_models_before_stage6() -> None:
    """Free ASR/translation model references before the local TTS load."""
    import gc

    try:
        import torch
    except ImportError:
        torch = None
    released = []
    for name in tuple(globals()):
        if name in _STAGE6_RELEASE_GLOBAL_NAMES:
            del globals()[name]
            released.append(name)
    collected = gc.collect()
    if torch is not None:
        safe_cuda_cleanup(torch, label=" [stage6 VRAM preflight]")
    CONSOLE.print(
        "[cyan]Stage 6 VRAM preflight:[/] released "
        f"{len(released)} stale model reference(s), collected {collected} "
        "objects, and cleared the CUDA cache."
    )


def _release_stage6_vram() -> None:
    """Give mixing / lip-sync a clean GPU allocator after all TTS segments."""
    import gc

    try:
        import torch
    except ImportError:
        torch = None
    for name in ("qa_model", "qa_processor", "tts_model", "tts_processor"):
        if name in globals():
            del globals()[name]
    collected = gc.collect()
    if torch is not None:
        safe_cuda_cleanup(torch, label=" [stage6 VRAM cleanup]")
    CONSOLE.print(
        "[cyan]Stage 6 VRAM cleanup:[/] collected "
        f"{collected} objects and cleared the CUDA cache."
    )


def _signature(paths: list[Path], settings: str) -> str:
    base = input_signature(paths)
    subtitle_hashes = []
    for path in paths:
        if path.suffix.lower() != ".srt":
            continue
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        subtitle_hashes.append(f"{path.name}:{digest.hexdigest()}")
    content_hashes = []
    if _prod_env_bool("AHSAN_CONTENT_HASH_INPUTS", False):
        # Opt-in production integrity mode: content-hash every input so
        # resume can never silently reuse checkpoints for changed media.
        # Off by default because hashing multi-GB video costs minutes.
        for path in paths:
            digest = hashlib.sha256()
            with path.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            content_hashes.append(f"{path.name}:{digest.hexdigest()}")
    signature_payload = (
        f"{base}|{'|'.join(subtitle_hashes)}|{settings}|"
        "pipeline-v7-subtitle-content-signature"
    )
    if content_hashes:
        signature_payload += f"|content:{'|'.join(content_hashes)}"
    return hashlib.sha256(signature_payload.encode("utf-8")).hexdigest()


def _derived_signature(parent: str, stage: str, settings: dict) -> str:
    encoded = json.dumps(settings, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(f"{parent}|{stage}|{encoded}".encode("utf-8")).hexdigest()


def _artifact_content_signature(paths) -> str:
    """Deterministic fingerprint of upstream artifacts for resume safety.

    Small text/JSON artifacts are content-hashed; large media files use
    name+size+mtime so full-episode WAV hashing stays cheap. This makes
    a rerun of an upstream stage (new diarization/profiles/TTS/mix)
    invalidate downstream checkpoints instead of silently reusing stale
    outputs whose derived settings signature did not change.
    """
    digest = hashlib.sha256()
    for raw_path in paths or []:
        try:
            path = Path(raw_path)
        except Exception:
            continue
        digest.update(f"{path.name}|".encode("utf-8"))
        try:
            if not path.is_file():
                digest.update(b"missing|")
                continue
            stat = path.stat()
            digest.update(f"size={stat.st_size}|".encode("utf-8"))
            if path.suffix.lower() in {".json", ".srt", ".md", ".txt"}:
                with path.open("rb") as source:
                    for chunk in iter(lambda: source.read(1024 * 1024), b""):
                        digest.update(chunk)
                digest.update(b"|")
            else:
                digest.update(f"mtime_ns={stat.st_mtime_ns}|".encode("utf-8"))
        except Exception:
            digest.update(b"unreadable|")
    return digest.hexdigest()


def _jsonable_input_signature(payload) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _audio_outputs_are_valid(
    paths: list[Path],
    *,
    sample_rate: int,
    channels: int,
) -> bool:
    import soundfile as sf

    try:
        infos = [sf.info(str(path)) for path in paths]
    except (OSError, RuntimeError, ValueError) as exc:
        CONSOLE.print(
            f"[yellow]Cached audio is invalid and will be regenerated: {exc}[/]"
        )
        return False
    valid = all(
        info.frames > 0
        and info.samplerate == sample_rate
        and info.channels == channels
        for info in infos
    )
    if not valid:
        CONSOLE.print(
            f"[yellow]Cached audio does not match {sample_rate} Hz/{channels} "
            "channels and will be regenerated.[/]"
        )
    return valid


# --- Production readiness (additive; report-only unless explicitly enforced) ---
# These helpers only observe/report: they never alter translation, TTS,
# alignment, mix or rendering behaviour.  Enforcement is opt-in via
# AHSAN_ENFORCE_QUALITY_GATE=1 / AHSAN_MAX_RUNTIME_SEC / AHSAN_CONTENT_HASH_INPUTS=1.
_PIPELINE_STARTED_AT: float | None = None


def _prod_env_float(name: str, default: float) -> float:
    try:
        value = float(os.environ.get(name, "") or default)
        return value if math.isfinite(value) else float(default)
    except Exception:
        return float(default)


def _prod_env_bool(name: str, default: bool = False) -> bool:
    try:
        raw = os.environ.get(name, "").strip().lower()
        if not raw:
            return bool(default)
        return raw in {"1", "true", "yes", "on"}
    except Exception:
        return bool(default)


def _estimate_runtime_minutes(duration_sec: float, dialogue_lines: int = 0) -> float:
    """Rough planning estimate only (never a gate): full-episode work
    scales with media minutes plus per-line translation/TTS time."""
    try:
        minutes = max(0.0, float(duration_sec or 0.0)) / 60.0
        lines = max(0, int(dialogue_lines or 0))
    except Exception:
        return 0.0
    return round(minutes * 4.0 + lines * 0.08, 1)


def _runtime_budget_exceeded(started_at: float | None, now: float, budget_sec: float) -> bool:
    try:
        if not budget_sec or float(budget_sec) <= 0 or started_at is None:
            return False
        return (float(now) - float(started_at)) > float(budget_sec)
    except Exception:
        return False


def _package_versions() -> dict:
    versions: dict[str, str] = {}
    try:
        versions["python"] = sys.version.split()[0] if sys.version else "unknown"
    except Exception:
        versions["python"] = "unknown"
    try:
        import platform as _platform

        versions["platform"] = _platform.platform()
    except Exception:
        versions["platform"] = "unknown"
    try:
        from importlib import metadata as _metadata

        for dist in (
            "torch",
            "torchaudio",
            "torchcodec",
            "transformers",
            "huggingface_hub",
            "tokenizers",
            "numpy",
            "scipy",
            "soundfile",
            "librosa",
            "pyannote-audio",
            "audio-separator",
            "faster-whisper",
            "speechbrain",
            "bitsandbytes",
            "accelerate",
            "sentencepiece",
            "tqdm",
            "rich",
        ):
            try:
                versions[dist] = _metadata.version(dist)
            except Exception:
                versions[dist] = "unknown"
    except Exception:
        pass
    return versions


def _unpinned_models() -> list[str]:
    unpinned: list[str] = []
    try:
        if not getattr(pipeline_config, "TRANSLATION_MODEL_REVISION", None):
            unpinned.append(str(getattr(pipeline_config, "TRANSLATION_MODEL", "translation")))
        if not getattr(pipeline_config, "NLLB_TRANSLATION_REVISION", None):
            unpinned.append(str(getattr(pipeline_config, "NLLB_TRANSLATION_MODEL", "nllb")))
        if not getattr(pipeline_config, "DIARIZATION_MODEL_REVISION", None):
            unpinned.append(
                str(getattr(pipeline_config, "DIARIZATION_MODEL", "pyannote diarization"))
                + " (revision unpinned)"
            )
        if not getattr(pipeline_config, "WHISPER_ASR_REVISION", None):
            unpinned.append(
                str(getattr(pipeline_config, "WHISPER_ASR_MODEL", "whisper (auto-subtitles)"))
                + " (revision unpinned)"
            )
    except Exception:
        pass
    return [entry for entry in unpinned if entry]


def _secret_env_values() -> list[str]:
    values: list[str] = []
    try:
        for key, value in os.environ.items():
            upper_key = str(key).upper()
            if not any(marker in upper_key for marker in ("TOKEN", "SECRET", "PASSWORD", "API_KEY", "APIKEY")):
                continue
            text = str(value or "").strip()
            if len(text) >= 12:
                values.append(text)
    except Exception:
        return []
    return sorted(set(values), key=len, reverse=True)


def _redact_secret_values(value):
    """Recursively replace exact secret env values in strings (report-only)."""
    secrets = _secret_env_values()
    if not secrets:
        return value

    def _redact_text(text: str) -> str:
        redacted = text
        for secret in secrets:
            if secret in redacted:
                redacted = redacted.replace(secret, "***REDACTED***")
        return redacted

    def _walk(item):
        if isinstance(item, str):
            return _redact_text(item)
        if isinstance(item, dict):
            return {_walk(k) if isinstance(k, str) else k: _walk(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [_walk(v) for v in item]
        return item

    try:
        return _walk(value)
    except Exception:
        return value


def _write_effective_config_dump(
    run_id: str,
    *,
    duration_sec: float = 0.0,
    dialogue_lines: int = 0,
    input_files: list | None = None,
) -> Path:
    """Fully-resolved effective configuration for reproducibility.

    Secrets are recorded as present/missing only — never their values.
    Unpinned models are listed so a run's behaviour can be audited later.
    """
    input_stats = []
    for _path in input_files or []:
        try:
            _p = Path(_path)
            _st = _p.stat()
            input_stats.append(
                {"name": _p.name, "size": _st.st_size, "mtime_ns": _st.st_mtime_ns}
            )
        except Exception:
            continue
    _sfs_dump = int(getattr(pipeline_config, "START_FROM_STAGE", 0) or 0)
    dump = {
        "schema": "effective_config_v1",
        "run_id": run_id,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_mode": RUN_MODE,
        "start_from_stage": _sfs_dump,
        "start_from_stage_key": (
            pipeline_config.STAGE_ORDER[_sfs_dump - 1]
            if 1 <= _sfs_dump <= 10
            else ""
        ),
        "source_language": SOURCE_LANGUAGE,
        "target_language": TARGET_LANGUAGE,
        "models": {
            "translation": TRANSLATION_MODEL,
            "translation_revision": TRANSLATION_MODEL_REVISION,
            "translation_qwen_size": getattr(pipeline_config, "TRANSLATION_QWEN_SIZE", ""),
            "nllb": NLLB_TRANSLATION_MODEL,
            "nllb_revision": NLLB_TRANSLATION_REVISION,
            "diarization": DIARIZATION_MODEL,
            "diarization_revision": getattr(pipeline_config, "DIARIZATION_MODEL_REVISION", None),
            "whisper_auto_subtitles": getattr(pipeline_config, "WHISPER_ASR_MODEL", ""),
            "whisper_revision": getattr(pipeline_config, "WHISPER_ASR_REVISION", None),
            "profile": PROFILE_MODEL,
            "tts_backend": TTS_BACKEND,
            "tts_provider": TTS_PROVIDER,
            "tts_model": TTS_MODEL,
            "tts_model_revision": TTS_MODEL_REVISION,
        },
        "unpinned_models": _unpinned_models(),
        "features": STAGE_FEATURES,
        "paths": {
            "work_root": str(BASE_WORK_ROOT),
            "output_root": str(OUTPUT_ROOT),
            "checkpoint_root": str(CHECKPOINT_ROOT),
            "model_cache_root": str(getattr(pipeline_config, "MODEL_CACHE_ROOT", "")),
            "input_root": str(getattr(pipeline_config, "INPUT_ROOT", "")),
        },
        "package_spec": {
            "fingerprint": os.environ.get("AHSAN_PACKAGE_SPEC_FINGERPRINT", ""),
            "count": os.environ.get("AHSAN_PACKAGE_SPEC_COUNT", ""),
        },
        "secrets": {"HF_TOKEN": "set" if os.environ.get("HF_TOKEN", "").strip() else "missing"},
        "packages": _package_versions(),
        "inputs": input_stats,
        "content_hash_inputs": _prod_env_bool("AHSAN_CONTENT_HASH_INPUTS", False),
        "runtime_budget_sec": _prod_env_float("AHSAN_MAX_RUNTIME_SEC", 0.0),
        "estimated_runtime_minutes": _estimate_runtime_minutes(duration_sec, dialogue_lines),
        "quality_gate": {
            "enforce": _prod_env_bool("AHSAN_ENFORCE_QUALITY_GATE", False),
            "loudness_tolerance_db": _prod_env_float("AHSAN_GATE_LOUDNESS_TOLERANCE_DB", 1.0),
            "require_pinned_models": _prod_env_bool("AHSAN_REQUIRE_PINNED_MODELS", False),
            "warning_budget": _prod_env_float("AHSAN_WARNING_BUDGET", 0.0),
            "max_stage_sec": _prod_env_float("AHSAN_MAX_STAGE_SEC", 0.0),
            "stage_timeout_sec": _prod_env_float("AHSAN_STAGE_TIMEOUT_SEC", 0.0),
            "heartbeat_interval_sec": _prod_env_float("AHSAN_HEARTBEAT_INTERVAL_SEC", 30.0),
            "strict_run_config": _prod_env_bool("AHSAN_STRICT_RUN_CONFIG", False),
        },
    }
    dump = _redact_secret_values(dump)
    path = OUTPUT_ROOT / f"effective_config_{run_id}.json"
    write_json(path, dump)
    CONSOLE.print(
        f"[cyan]Effective config dump:[/] {path} "
        f"(est. runtime ~{dump['estimated_runtime_minutes']} min for this segment)"
    )
    if dump["unpinned_models"]:
        CONSOLE.print(
            "[yellow]Unpinned model(s) this run (set a *_REVISION env to pin):[/] "
            + ", ".join(dump["unpinned_models"])
        )
    return path


def _evaluate_production_gate(metrics: dict) -> dict:
    """Pure threshold evaluation. Unknown (unavailable) metrics count as
    needs-review — a gate that cannot see a metric must not pass it."""
    metrics = metrics if isinstance(metrics, dict) else {}
    checks: list[dict] = []

    def _num(key: str):
        try:
            value = metrics.get(key)
            return None if value is None else float(value)
        except Exception:
            return None

    def _check(name: str, ok: bool, detail: str, threshold: object) -> None:
        checks.append(
            {
                "name": name,
                "status": "pass" if ok else "needs_review",
                "detail": detail,
                "threshold": threshold,
            }
        )

    scholar = _num("scholar_flagged_lines")
    if scholar is None:
        _check("scholar_audit", False, "translation_scholar_audit.json unavailable", 0)
    else:
        _check("scholar_audit", scholar <= 0, f"{int(scholar)} flagged line(s)", 0)
    needs = _num("needs_review_count")
    if needs is None:
        _check("episode_review", False, "episode_review_summary.json unavailable", 0)
    else:
        _check("episode_review", needs <= 0, f"{int(needs)} segment(s) need review", 0)
    tolerance = _prod_env_float("AHSAN_GATE_LOUDNESS_TOLERANCE_DB", 1.0)
    lufs = _num("final_integrated_lufs")
    target = _num("target_lufs")
    if lufs is None or target is None:
        _check("final_loudness", False, "integrated loudness unavailable", f"target ±{tolerance} LU")
    else:
        _check(
            "final_loudness",
            abs(lufs - target) <= tolerance,
            f"{lufs:.2f} LUFS vs target {target:.2f}",
            f"±{tolerance} LU",
        )
    coverage = _num("tts_coverage_ratio")
    if coverage is None:
        _check("tts_coverage", False, "TTS coverage unavailable", 1.0)
    else:
        _check("tts_coverage", coverage >= 1.0 - 1e-9, f"{coverage:.4f}", 1.0)
    # P1: pinning is a verdict check only when explicitly required; the
    # metrics always carry the unpinned list for audit either way.
    if _prod_env_bool("AHSAN_REQUIRE_PINNED_MODELS", False):
        _unpinned_metric = metrics.get("unpinned_models") if isinstance(metrics, dict) else None
        if isinstance(_unpinned_metric, (list, tuple, set)):
            _unpinned_count = len([entry for entry in _unpinned_metric if str(entry).strip()])
            _check(
                "model_pinning",
                _unpinned_count <= 0,
                f"{_unpinned_count} unpinned model(s)",
                0,
            )
        else:
            _unpinned_num = _num("unpinned_model_count")
            if _unpinned_num is None:
                _check("model_pinning", False, "unpinned-model metric unavailable", 0)
            else:
                _check(
                    "model_pinning",
                    _unpinned_num <= 0,
                    f"{int(_unpinned_num)} unpinned model(s)",
                    0,
                )
    else:
        _check("model_pinning", True, "not required (set AHSAN_REQUIRE_PINNED_MODELS=1)", "opt-in")
    # P1: warning budget over persisted diagnostics (warnings + fallback counters).
    _warning_budget = _prod_env_float("AHSAN_WARNING_BUDGET", 0.0)
    if _warning_budget > 0:
        _issue_count = _num("diagnostic_issue_count")
        if _issue_count is None:
            _check("warning_budget", False, "diagnostics unavailable", int(_warning_budget))
        else:
            _check(
                "warning_budget",
                _issue_count <= _warning_budget,
                f"{int(_issue_count)} diagnostic issue(s)",
                int(_warning_budget),
            )
    else:
        _check("warning_budget", True, "disabled (set AHSAN_WARNING_BUDGET)", 0)
    # P1: slowest-stage timing is report-only unless AHSAN_MAX_STAGE_SEC is set.
    _max_stage_sec = _prod_env_float("AHSAN_MAX_STAGE_SEC", 0.0)
    if _max_stage_sec > 0:
        _slowest = _num("slowest_stage_seconds")
        if _slowest is None:
            _check("stage_timing", False, "stage timings unavailable", _max_stage_sec)
        else:
            _check(
                "stage_timing",
                _slowest <= _max_stage_sec,
                f"slowest stage {_slowest:.1f}s",
                _max_stage_sec,
            )
    else:
        _check("stage_timing", True, "disabled (set AHSAN_MAX_STAGE_SEC)", 0)
    # P2: secret hygiene over persisted diagnostics text (value never stored).
    _secret_metric = _num("secret_in_diagnostics")
    if _secret_metric is None:
        _check("secret_hygiene", True, "diagnostics not scanned", 0)
    else:
        _check(
            "secret_hygiene",
            _secret_metric <= 0,
            "secret value found in diagnostics" if _secret_metric > 0 else "no secret value in diagnostics",
            0,
        )
    verdict = (
        "PASS"
        if all(entry["status"] == "pass" for entry in checks)
        else "NEEDS_REVIEW"
    )
    return {
        "schema": "production_gate_v1",
        "verdict": verdict,
        "enforce": _prod_env_bool("AHSAN_ENFORCE_QUALITY_GATE", False),
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checks": checks,
        "metrics": metrics,
    }


def _collect_production_metrics(run_id: str = "") -> dict:
    metrics: dict[str, object] = {}
    try:
        audit = _load_json(STAGE_DIRS["translation"] / "translation_scholar_audit.json")
        metrics["scholar_flagged_lines"] = (
            audit.get("flagged_lines") if isinstance(audit, dict) else None
        )
    except Exception:
        metrics["scholar_flagged_lines"] = None
    try:
        summary = _load_json(OUTPUT_ROOT / "episode_review_summary.json")
        metrics["needs_review_count"] = (
            summary.get("needs_review_count") if isinstance(summary, dict) else None
        )
    except Exception:
        metrics["needs_review_count"] = None
    try:
        diagnostics = _load_json(STAGE_DIRS["mix"] / "mix_loudness_diagnostics.json")
        mix_qa = diagnostics.get("mix_qa", {}) if isinstance(diagnostics, dict) else {}
        qa_checks = mix_qa.get("checks", {}) if isinstance(mix_qa, dict) else {}
        metrics["final_integrated_lufs"] = (
            qa_checks.get("integrated_lufs") if isinstance(qa_checks, dict) else None
        )
        metrics["target_lufs"] = FINAL_LOUDNESS
    except Exception:
        metrics["final_integrated_lufs"] = None
        metrics["target_lufs"] = None
    try:
        qa_report_data = _load_json(OUTPUT_ROOT / "dubbing_qa.json")
        source_lines = qa_report_data.get("source_dialogue_lines") if isinstance(qa_report_data, dict) else None
        synthesized = qa_report_data.get("synthesized_lines") if isinstance(qa_report_data, dict) else None
        metrics["tts_coverage_ratio"] = (
            float(synthesized) / float(source_lines)
            if source_lines and synthesized is not None
            else None
        )
    except Exception:
        metrics["tts_coverage_ratio"] = None
    try:
        _unpinned_now = _unpinned_models()
    except Exception:
        _unpinned_now = []
    metrics["unpinned_models"] = _unpinned_now
    metrics["unpinned_model_count"] = len(_unpinned_now)
    _diagnostics = None
    _diag_candidates = []
    for _candidate in (
        OUTPUT_ROOT / "audio_realism_diagnostics.json",
        BASE_WORK_ROOT / "audio_realism_diagnostics.json",
        STAGE_DIRS.get("tts", BASE_WORK_ROOT) / "audio_realism_diagnostics.json",
        STAGE_DIRS.get("mix", BASE_WORK_ROOT) / "audio_realism_diagnostics.json",
    ):
        try:
            _candidate_text = str(_candidate)
            if _candidate_text not in _diag_candidates:
                _diag_candidates.append(_candidate_text)
        except Exception:
            continue
    for _candidate_text in _diag_candidates:
        try:
            _loaded_diag = _load_json(Path(_candidate_text))
            if isinstance(_loaded_diag, dict) and (
                "warnings" in _loaded_diag or "counters" in _loaded_diag
            ):
                _diagnostics = _loaded_diag
                break
        except Exception:
            continue
    if isinstance(_diagnostics, dict):
        try:
            _warnings_list = _diagnostics.get("warnings")
            _warning_count = len(_warnings_list) if isinstance(_warnings_list, list) else 0
        except Exception:
            _warning_count = 0
        try:
            _counters = _diagnostics.get("counters") if isinstance(_diagnostics.get("counters"), dict) else {}
            _fallback_count = 0
            for _counter_key, _counter_value in _counters.items():
                if "fallback" not in str(_counter_key).casefold():
                    continue
                try:
                    _fallback_count += int(float(_counter_value))
                except Exception:
                    continue
        except Exception:
            _fallback_count = 0
        metrics["diagnostic_warning_count"] = _warning_count
        metrics["diagnostic_fallback_count"] = _fallback_count
        metrics["diagnostic_issue_count"] = _warning_count + _fallback_count
        try:
            _token_now = os.environ.get("HF_TOKEN", "").strip()
            _diag_text = json.dumps(_diagnostics, ensure_ascii=False, default=str)
            metrics["secret_in_diagnostics"] = 1 if _token_now and _token_now in _diag_text else 0
        except Exception:
            metrics["secret_in_diagnostics"] = None
    else:
        metrics["diagnostic_warning_count"] = None
        metrics["diagnostic_fallback_count"] = None
        metrics["diagnostic_issue_count"] = None
        metrics["secret_in_diagnostics"] = None
    metrics["slowest_stage_seconds"] = None
    metrics["stage_count"] = 0
    if run_id:
        try:
            _timings = _load_json(OUTPUT_ROOT / f"stage_timings_{run_id}.json")
            _stages = _timings.get("stages") if isinstance(_timings, dict) else None
            if isinstance(_stages, dict) and _stages:
                metrics["stage_count"] = len(_stages)
                _stage_seconds = []
                for _stage_entry in _stages.values():
                    if isinstance(_stage_entry, dict):
                        try:
                            _sec = float(_stage_entry.get("seconds"))
                            if math.isfinite(_sec):
                                _stage_seconds.append(_sec)
                        except Exception:
                            continue
                if _stage_seconds:
                    metrics["slowest_stage_seconds"] = max(_stage_seconds)
        except Exception:
            pass
    return metrics


def _record_production_gate(run_id: str) -> dict:
    verdict = _evaluate_production_gate(_collect_production_metrics(run_id))
    verdict["run_id"] = run_id
    path = OUTPUT_ROOT / f"production_gate_{run_id}.json"
    try:
        write_json(path, verdict)
    except Exception:
        pass
    style = "bold green" if verdict["verdict"] == "PASS" else "bold yellow"
    CONSOLE.print(f"[{style}]Production quality gate: {verdict['verdict']}[/] (report: {path})")
    if verdict.get("enforce") and verdict["verdict"] != "PASS":
        raise RuntimeError(
            "Production quality gate is NEEDS_REVIEW and "
            "AHSAN_ENFORCE_QUALITY_GATE=1; see the production_gate report. "
            "Completed stages remain checkpointed for resume."
        )
    return verdict


class _StageTimeoutError(TimeoutError):
    """Raised only when AHSAN_STAGE_TIMEOUT_SEC is explicitly set."""

    pass


_STAGE_TIMINGS: dict[str, dict[str, dict]] = {}


def _record_stage_timing(run_id: str, stage: str, seconds: float, status: str) -> dict:
    try:
        elapsed = max(0.0, float(seconds))
    except Exception:
        elapsed = 0.0
    entry = {
        "seconds": round(elapsed, 3),
        "status": str(status or "unknown"),
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        bucket = _STAGE_TIMINGS.setdefault(str(run_id), {})
        bucket[str(stage)] = entry
        write_json(
            OUTPUT_ROOT / f"stage_timings_{run_id}.json",
            {"schema": "stage_timings_v1", "run_id": str(run_id), "stages": dict(bucket)},
        )
    except Exception:
        pass
    return entry


def _write_stage_heartbeat(run_id: str, stage: str, status: str, started_at: float) -> Path:
    return write_json(
        OUTPUT_ROOT / f"stage_heartbeat_{run_id}.json",
        {
            "schema": "stage_heartbeat_v1",
            "run_id": str(run_id),
            "stage": str(stage),
            "status": str(status),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(max(0.0, time.time() - max(0.0, time.monotonic() - started_at)))),
            "elapsed_seconds": round(max(0.0, time.monotonic() - started_at), 3),
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )


def _start_stage_heartbeat(run_id: str, stage: str, started_at: float):
    interval = _prod_env_float("AHSAN_HEARTBEAT_INTERVAL_SEC", 30.0)
    if interval <= 0:
        return None
    stop_event = threading.Event()

    def _loop() -> None:
        while not stop_event.is_set():
            try:
                _write_stage_heartbeat(run_id, stage, "running", started_at)
            except Exception:
                pass
            stop_event.wait(interval)

    try:
        thread = threading.Thread(target=_loop, daemon=True, name="ahsan-stage-heartbeat")
        thread.start()
        return (stop_event, thread)
    except Exception:
        return None


def _finish_stage_heartbeat(handle, run_id: str, stage: str, status: str, started_at: float) -> None:
    elapsed = max(0.0, time.monotonic() - started_at) if started_at else 0.0
    try:
        if handle is not None:
            stop_event, thread = handle
            stop_event.set()
            try:
                thread.join(timeout=1.0)
            except Exception:
                pass
    except Exception:
        pass
    try:
        _write_stage_heartbeat(run_id, stage, status, started_at)
    except Exception:
        pass
    _record_stage_timing(run_id, stage, elapsed, status)


def _call_stage_operation(stage: str, operation):
    timeout_sec = _prod_env_float("AHSAN_STAGE_TIMEOUT_SEC", 0.0)
    if timeout_sec <= 0:
        return operation()
    try:
        if threading.current_thread() is not threading.main_thread():
            return operation()
        if not hasattr(signal, "setitimer") or not hasattr(signal, "SIGALRM"):
            return operation()
    except Exception:
        return operation()

    def _handler(signum, frame):
        raise _StageTimeoutError(f"Stage {stage} exceeded AHSAN_STAGE_TIMEOUT_SEC={timeout_sec:.1f}s")

    try:
        old_handler = signal.signal(signal.SIGALRM, _handler)
    except Exception:
        return operation()
    try:
        signal.setitimer(signal.ITIMER_REAL, timeout_sec)
        return operation()
    finally:
        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
        except Exception:
            pass
        try:
            signal.signal(signal.SIGALRM, old_handler)
        except Exception:
            pass


def _run_stage(
    stage: str,
    run_id: str,
    signature: str,
    outputs: list[Path],
    operation: Callable[[], object],
    progress=None,
    cache_validator: Callable[[], bool] | None = None,
) -> bool:
    checkpoint = checkpoint_path(CHECKPOINT_ROOT, run_id, stage)
    # Start-from-stage override: stages before the target reuse their
    # on-disk outputs untouched; the target onward always rerun even when
    # a checkpoint looks valid (the "Stage 7 mixed silence" case, where
    # the buggy run checkpointed successfully).
    _sfs_decision = pipeline_config.start_from_stage_decision(stage)
    _sfs_target = int(getattr(pipeline_config, "START_FROM_STAGE", 0) or 0)
    if _sfs_decision == "skip":
        _sfs_missing = [Path(_p) for _p in outputs if not Path(_p).exists()]
        if _sfs_missing:
            # Fresh run (or a new random smoke-test window): there is
            # nothing reusable yet, so run this stage normally instead of
            # failing. The override only ever skips work whose outputs
            # actually exist under this run.
            CONSOLE.print(
                f"[yellow]START_FROM_STAGE={_sfs_target}[/] {stage}: outputs "
                "are missing ("
                + ", ".join(str(_p) for _p in _sfs_missing)
                + "); running this stage instead of skipping."
            )
            _sfs_decision = "off"
    if _sfs_decision == "skip":
        if not checkpoint_is_done(checkpoint, signature, outputs):
            CONSOLE.print(
                f"[yellow]WARNING[/] {stage}: START_FROM_STAGE={_sfs_target} "
                "reuses existing outputs even though the checkpoint does "
                "not match the current input signature (different or older "
                "run). Downstream artifact signatures still reflect the "
                "reused files."
            )
        CONSOLE.print(
            f"[yellow]SKIPPED[/] {stage}: START_FROM_STAGE={_sfs_target} "
            "reuses outputs from a previous run."
        )
        if progress is not None:
            progress.set_postfix_str(f"{stage} skipped (start-from-stage)")
            progress.update(1)
        _record_stage_timing(run_id, stage, 0.0, "skipped_start_from_stage")
        release_stage_resources(stage)
        return False
    checkpoint_valid = RESUME and checkpoint_is_done(checkpoint, signature, outputs)
    if _sfs_decision == "run":
        if checkpoint_valid:
            CONSOLE.print(
                f"[yellow]FORCED RERUN[/] {stage}: "
                f"START_FROM_STAGE={_sfs_target} overrides the valid checkpoint."
            )
        checkpoint_valid = False
    if checkpoint_valid and cache_validator is not None and not cache_validator():
        CONSOLE.print(
            f"[yellow]Cached outputs for {stage} are incomplete; rerunning the stage.[/]"
        )
        checkpoint_valid = False
    if checkpoint_valid:
        CONSOLE.print(f"[yellow]SKIPPED[/] {stage}: checkpoint and outputs are valid.")
        if progress is not None:
            progress.set_postfix_str(f"{stage} skipped")
            progress.update(1)
        _record_stage_timing(run_id, stage, 0.0, "skipped")
        release_stage_resources(stage)
        return False
    _budget_sec = _prod_env_float("AHSAN_MAX_RUNTIME_SEC", 0.0)
    if _budget_sec > 0 and _runtime_budget_exceeded(
        _PIPELINE_STARTED_AT, time.monotonic(), _budget_sec
    ):
        raise RuntimeError(
            f"Runtime budget {_budget_sec:.0f}s exceeded before stage {stage}; "
            "completed stages are checkpointed \u2014 rerun/resume to continue."
        )
    write_json(
        checkpoint,
        {"stage": stage, "status": "running", "input_signature": signature},
    )
    CONSOLE.print(Rule(f"[bold cyan]{stage.replace('_', ' ').title()}[/]"))
    if progress is not None:
        progress.set_postfix_str(stage)
    _hb_started = time.monotonic()
    _hb_handle = _start_stage_heartbeat(run_id, stage, _hb_started)
    _hb_status = "done"
    try:
        result = _call_stage_operation(stage, operation)
        save_checkpoint(checkpoint, stage, signature, outputs, {"result": str(result)[:1000]})
        _enforce_storage_budget()
    except Exception as exc:
        _hb_status = "failed"
        failure = {
            "stage": stage,
            "status": "failed",
            "input_signature": signature,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        try:
            write_json(checkpoint, failure)
        except OSError as checkpoint_error:
            CONSOLE.print(
                f"[bold red]Could not save failure details to {checkpoint}: "
                f"{checkpoint_error}[/]"
            )
        CONSOLE.print(
            f"[bold red]FAILED[/] {stage} ({type(exc).__name__}): {exc}\n"
            f"Failure details: {checkpoint}"
        )
        if progress is not None:
            progress.set_postfix_str(f"{stage} failed")
        raise
    finally:
        _finish_stage_heartbeat(_hb_handle, run_id, stage, _hb_status, _hb_started)
        release_stage_resources(stage)
    CONSOLE.print(f"[bold green]DONE[/] {stage}")
    if progress is not None:
        progress.update(1)
    # Round-14 disk-watermark self-healing (additive, gated): between-stage
    # /tmp + work-root watermark check on full-episode renders (RUN_MODE 0);
    # purges only superseded intermediate stage WAV scratch - never
    # checkpoints, final_dubbed.mp4, audio_realism_diagnostics.json,
    # episode_voice_map.json, series_vault/ or Stage 1 separated stems.
    try:
        from config import ENABLE_DISK_WATERMARK_GUARD as _tr14_disk_on
        if _tr14_disk_on:
            from utils_gpu import disk_watermark_self_heal as _tr14_heal
            _tr14_heal(stage, run_mode=RUN_MODE)
    except Exception as _tr14_exc:
        try:
            import audio_realism as _tr14_ar
            _tr14_ar.bump("round14_hook_fallbacks")
            _tr14_ar.warn(
                f"Round-14 disk-watermark self-heal fallback "
                f"({type(_tr14_exc).__name__}: {_tr14_exc})."
            )
        except Exception:
            print(
                f"WARNING: Round-14 disk-watermark self-heal fallback "
                f"({type(_tr14_exc).__name__}: {_tr14_exc}).",
                flush=True,
            )
    return True


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _speaker_references_are_valid(path: Path) -> bool:
    try:
        references = _load_json(path)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(references, dict) or not references:
        return False
    for reference in references.values():
        if not isinstance(reference, dict):
            return False
        if (
            reference.get("instruct_only") is True
            or reference.get("use_instruct_fallback") is True
        ):
            if (
                not isinstance(reference.get("text"), str)
                or not reference["text"].strip()
                or reference.get("reference_tier") != "instruct_only"
            ):
                return False
            continue
        audio = reference.get("audio")
        text = reference.get("text")
        if (
            not isinstance(audio, str)
            or not audio
            or not isinstance(text, str)
            or not text.strip()
        ):
            return False
        audio_path = Path(audio)
        try:
            if not audio_path.is_file() or audio_path.stat().st_size <= 44:
                return False
            energy_references = reference.get("energy_references", {})
            if (
                not isinstance(energy_references, dict)
                or not energy_references
                or len(energy_references) > 3
                or not set(energy_references).issubset(
                    {"calm", "neutral", "expressive"}
                )
            ):
                return False
            import soundfile as sf

            for variant in energy_references.values():
                if not isinstance(variant, dict):
                    return False
                variant_audio = variant.get("audio")
                try:
                    snr_db = float(variant.get("snr_score_db"))
                    rms_dbfs = float(variant.get("rms_dbfs"))
                except (TypeError, ValueError):
                    return False
                if (
                    not isinstance(variant_audio, str)
                    or not variant_audio
                    or not math.isfinite(snr_db)
                    or not -120.0 <= rms_dbfs <= 0.0
                    or not Path(variant_audio).is_file()
                    or Path(variant_audio).stat().st_size <= 44
                ):
                    return False
                try:
                    audio_info = sf.info(variant_audio)
                except (OSError, RuntimeError):
                    return False
                if (
                    audio_info.samplerate != pipeline_config.TTS_SAMPLE_RATE
                    or audio_info.channels != 1
                    or not (
                        VOICE_REFERENCE_FALLBACK_MIN_SEC
                        <= audio_info.duration
                        <= VOICE_REFERENCE_MAX_SEC
                    )
                ):
                    return False
        except OSError:
            return False
    return True


def _tts_manifest_is_valid(path: Path, expected_indices: list[int], expected_items=None) -> bool:
    try:
        rows = _load_json(path)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(rows, list) or len(rows) != len(expected_indices):
        return False
    if [row.get("index") for row in rows if isinstance(row, dict)] != expected_indices:
        return False
    _expected_by_index: dict = {}
    if isinstance(expected_items, list):
        for _expected_item in expected_items:
            if not isinstance(_expected_item, dict):
                continue
            try:
                _expected_by_index[int(_expected_item.get("index"))] = _expected_item
            except Exception:
                continue

    def _manifest_voice_name(value) -> str:
        text = str(value or "").strip()
        if ":" in text:
            return text.split(":", 1)[-1].strip()
        return text

    for row in rows:
        if not isinstance(row, dict):
            return False
        audio = row.get("tts_audio")
        if not isinstance(audio, str) or not audio:
            return False
        audio_path = Path(audio)
        try:
            if not audio_path.is_file() or audio_path.stat().st_size <= 44:
                return False
        except OSError:
            return False
        _expected_row = _expected_by_index.get(row.get("index")) if _expected_by_index else None
        if isinstance(_expected_row, dict):
            _exp_speaker = str(_expected_row.get("speaker_id") or "").strip()
            _row_speaker = str(row.get("speaker_id") or "").strip()
            if _exp_speaker and _row_speaker and _exp_speaker != _row_speaker:
                return False
            _exp_voice = _manifest_voice_name(
                _expected_row.get("locked_voice")
                or _expected_row.get("maya2_voice")
                or _expected_row.get("local_tts_voice")
                or _expected_row.get("tts_voice")
                or _expected_row.get("voice_name")
                or ""
            )
            if _exp_voice:
                _row_voices = {
                    _manifest_voice_name(row.get(_voice_key))
                    for _voice_key in ("locked_voice", "maya2_voice", "local_tts_voice", "tts_voice", "tts_speaker", "voice_name", "voice")
                }
                _row_voices.discard("")
                if _row_voices and _exp_voice not in _row_voices:
                    return False
        _raw_translation = row.get("translation")
        if isinstance(_raw_translation, (list, tuple)) and _raw_translation:
            _raw_translation = _raw_translation[0]
        if not isinstance(_raw_translation, str):
            _raw_translation = ""
        if _raw_translation.lstrip().startswith(("('", '("', "['", '["')):
            return False
        _speakable = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", _raw_translation)
        _speakable = re.sub(r"[^0-9A-Za-z\u0900-\u097F\u0600-\u06FF]", " ", _speakable)
        if _speakable.strip() and (
            row.get("tts_silence_status") == "unresolved_silent"
            or row.get("tts_generation_status") == "untranslated_silence"
            or row.get("tts_qa_status") == "silent_audio_continued"
        ):
            # Cached clip is silent/garbage despite speakable text (the
            # pre-auto-qa-fix failure mode): invalid on resume, so Stage 6
            # regenerates with recovered text instead of reusing it.
            return False
    return True


def _persist_tts_quality_report(path: Path, run_id: str) -> Path | None:
    if not path.is_file():
        return None
    destination = OUTPUT_ROOT / "diagnostics" / f"tts_quality_report_{run_id}.json"
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    except OSError as exc:
        CONSOLE.print(
            f"[yellow]WARNING: Could not persist the TTS QA report to {destination}: "
            f"{exc}[/]"
        )
        return None
    CONSOLE.print(f"[cyan]TTS QA report saved to {destination}[/]")
    return destination


def _audit_line_coverage(items: list[dict], tts_items: list[dict], aligned_rows: list[dict], report_path: Path) -> dict:
    """Content-level guarantee: every dialogue line has real, placed, untruncated audio.

    Count checks alone cannot see silent clips, unplaced rows or truncated tails.
    Writes line_coverage_audit.json and fails the run listing every bad line.
    """
    import numpy as _np
    import soundfile as _sf

    by_tts = {int(row["index"]): row for row in tts_items}
    by_align = {int(row["index"]): row for row in aligned_rows}
    missing, silent, unplaced, truncated, rows_out = [], [], [], [], []
    for item in items:
        idx = int(item["index"])
        line_no = idx + 1
        tts_row = by_tts.get(idx)
        status = "ok"
        tts_path = Path(str((tts_row or {}).get("tts_audio", "") or ""))
        if tts_row is None or not tts_path.is_file():
            missing.append(line_no)
            status = "missing_tts"
        else:
            try:
                audio, _rate = _sf.read(str(tts_path), dtype="float32", always_2d=True)
                finite = audio.size > 0 and bool(_np.isfinite(audio).all())
                peak = float(_np.max(_np.abs(audio))) if finite else 0.0
            except Exception:
                finite, peak = False, 0.0
            if not finite or peak < 1e-4:
                silent.append(line_no)
                status = "silent_tts"
        align_row = by_align.get(idx)
        if align_row is None or float(align_row.get("placed_end_seconds", 0.0) or 0.0) <= float(
            align_row.get("placed_start_seconds", 0.0) or 0.0
        ):
            unplaced.append(line_no)
            if status == "ok":
                status = "unplaced"
        elif align_row.get("overrun_truncated"):
            # Accepted by the user: the tail past the video end is cut and reported.
            truncated.append(line_no)
            if status == "ok":
                status = "truncated_accepted"
        rows_out.append({"line": line_no, "start": item.get("start"), "end": item.get("end"), "status": status})
    report = {
        "source_lines": len(items),
        "missing_tts": missing,
        "silent_tts": silent,
        "unplaced": unplaced,
        "truncated": truncated,
        "lines": rows_out,
        "ok": not (missing or silent or unplaced),
        "accepted_truncated": truncated,
    }
    write_json(report_path, report)
    if not report["ok"]:
        raise RuntimeError(
            "Line coverage audit failed (no subtitle line may be dropped): "
            f"missing_tts={missing} silent_tts={silent} unplaced={unplaced}. "
            f"Details: {report_path}"
        )
    print(
        f"[line-coverage] all {len(items)} dialogue line(s) have placed, audible audio"
        + (f"; accepted end-of-video cut on line(s) {truncated}" if truncated else "")
        + ".",
        flush=True,
    )
    return report


def _original_speech_intervals(
    subtitles: Path,
    video_duration: float,
    *,
    smoke_start_sec: float | None = None,
) -> list[dict[str, float]]:
    intervals = parse_srt_intervals(subtitles)
    adjusted = []
    for interval in intervals:
        start = float(interval["start"])
        end = float(interval["end"])
        if smoke_start_sec is not None:
            start -= smoke_start_sec
            end -= smoke_start_sec
        start = max(0.0, start)
        end = min(video_duration, end)
        if end > start:
            adjusted.append({"start": start, "end": end})
    return adjusted


def _attach_word_timestamps(items: list[dict], subtitles: Path) -> None:
    sidecar_path = _word_timestamp_sidecar_path(subtitles)
    if not sidecar_path.is_file():
        return
    try:
        data = json.loads(sidecar_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Cannot load Whisper word-timestamp sidecar {sidecar_path}: {exc}"
        ) from exc
    cues = {
        int(row["index"]): row
        for row in data.get("cues", [])
        if isinstance(row, dict) and "index" in row
    }
    for item in items:
        cue = cues.get(int(item["index"]))
        if cue is not None:
            item["word_timestamps"] = cue.get("words", [])


def _stage9_duck_lookahead_ms() -> float:
    """Spec (audio_mixing_logic_spec.md section 5.2) duck look-ahead in ms.

    Clamped to 0-200; malformed env values fall back to 0 (legacy graph).
    """
    try:
        value = float(str(os.environ.get("AHSAN_DUCK_LOOKAHEAD_MS", "0") or 0))
    except (TypeError, ValueError):
        return 0.0
    return max(0.0, min(200.0, value))


def _main_impl() -> None:
    global _PIPELINE_STARTED_AT
    _PIPELINE_STARTED_AT = time.monotonic()
    if os.environ.get("AHSAN_TTS_DRY_RUN", "0").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        from local_tts_providers import (
            LocalTTSConfig,
            run_single_segment_sanity_check,
        )

        report = run_single_segment_sanity_check(LocalTTSConfig.from_env())
        CONSOLE.print(
            "[bold green]Local TTS single-segment dry run complete[/]"
        )
        print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        return
    require_binary("ffmpeg")
    require_binary("ffprobe")
    required_features = (
        "speaker_diarization",
        "acoustic_character_profiling",
        "translation",
    )
    disabled_required = [
        feature
        for feature in required_features
        if not STAGE_FEATURES.get(feature, True)
    ]
    if disabled_required:
        raise ValueError(
            "These stages are required for a valid dubbed output and cannot be disabled: "
            + ", ".join(disabled_required)
        )
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError(
            "HF_TOKEN is not set. Add it as a Kaggle Secret and expose it in the notebook environment."
        )

    INPUT_WORK_ROOT.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_ROOT.mkdir(parents=True, exist_ok=True)
    source_video, source_subtitles = _stage_input_files()
    CONSOLE.print(f"[cyan]Selected video:[/] {source_video}")
    subtitle_text = source_subtitles.read_text(encoding="utf-8-sig")
    if SUBTITLE_ALREADY_TRANSLATED:
        source_language, source_language_name = _validate_pretranslated_subtitles(
            source_subtitles
        )
    else:
        source_language, source_language_name = validate_source_subtitles(
            subtitle_text,
            source_subtitles,
            SOURCE_LANGUAGE,
        )
    CONSOLE.print(
        f"[cyan]Selected {source_language_name} source SRT:[/] {source_subtitles}"
    )
    source_dialogue = parse_srt(source_subtitles)
    source_duration = _probe_duration(source_video)
    if not source_dialogue:
        raise RuntimeError("The selected subtitle file contains no dialogue cues.")
    CONSOLE.print(
        f"[cyan]Full-input preflight:[/] {source_duration / 60:.1f} minutes, "
        f"{len(source_dialogue)} dialogue cues, maximum {MAX_CHARACTER_VOICES} character voices."
    )
    # Auto-generated smoke runs are already clipped to one 60s window in
    # _stage_input_files (transcribe-only-the-window fast path).
    smoke_start_sec = (
        None
        if AUTO_GENERATE_SUBTITLES
        else _choose_random_smoke_start(source_subtitles, source_duration)
        if RANDOM_SMOKE_TEST
        else None
    )
    subtitle_offset_sec = (
        smoke_start_sec
        if RANDOM_SMOKE_TEST
        else CUSTOM_START_SEC if RUN_MODE == 4 else None
    )
    signature_inputs = [source_video, source_subtitles]
    source_word_timestamps = _word_timestamp_sidecar_path(source_subtitles)
    if source_word_timestamps.is_file():
        signature_inputs.append(source_word_timestamps)
    CONSOLE.print("[cyan]Computing run signature…[/]")
    signature = _signature(
        signature_inputs,
        json.dumps(
            {
                "run_mode": RUN_MODE,
                "custom_start_sec": CUSTOM_START_SEC if RUN_MODE == 4 else None,
                "custom_end_sec": CUSTOM_END_SEC if RUN_MODE == 4 else None,
                "preview": PREVIEW_10_MIN,
                "random_smoke_test": RANDOM_SMOKE_TEST,
                "smoke_start_sec": (
                    round(smoke_start_sec, 3) if smoke_start_sec is not None else None
                ),
                "video_name": VIDEO_NAME,
                "subtitle_name": SUBTITLE_NAME,
                "source_language": source_language,
                "target_language": TARGET_LANGUAGE,
                "target_language_name": TARGET_LANGUAGE_NAME,
                "use_vocal_separation": os.environ.get("AHSAN_USE_VOCAL_SEPARATION", "1"),
                "features": STAGE_FEATURES,
                "vocal_separation_model": VOCAL_SEPARATION_MODEL,
                "profile_model": PROFILE_MODEL,
                "translation_model": TRANSLATION_MODEL,
                "character_aliases": CHARACTER_ALIAS_MAP,
            },
            ensure_ascii=False,
            sort_keys=True,
        ),
    )
    separation_signature = _derived_signature(
        signature,
        "stage1_separation",
        {
            "model": VOCAL_SEPARATION_MODEL,
            "chunk_duration_min": SEPARATION_CHUNK_MINUTES,
            "chunk_overlap_sec": SEPARATION_OVERLAP_SEC,
            "streaming_merge": True,
            "version": 5,
        },
    )
    prepare_signature = _derived_signature(separation_signature, "stage2_prepare", {})
    diarization_signature = _derived_signature(
        separation_signature,
        "stage3_diarization",
        {
            "model": DIARIZATION_MODEL,
            "overlap": DIARIZATION_OVERLAP_SEC,
            "cosine_threshold": pipeline_config.DIARIZATION_COSINE_THRESHOLD,
            "voice_reference_min_sec": pipeline_config.VOICE_REFERENCE_MIN_SEC,
            "voice_reference_max_sec": VOICE_REFERENCE_MAX_SEC,
            "voice_reference_fragment_min_sec": pipeline_config.VOICE_REFERENCE_FRAGMENT_MIN_SEC,
            "voice_reference_fallback_min_sec": VOICE_REFERENCE_FALLBACK_MIN_SEC,
            "voice_reference_stitch_max_sec": pipeline_config.VOICE_REFERENCE_STITCH_MAX_SEC,
            "voice_reference_crossfade_ms": pipeline_config.VOICE_REFERENCE_CROSSFADE_MS,
            "voice_reference_snr_warning_db": pipeline_config.VOICE_REFERENCE_SNR_WARNING_DB,
            "voice_reference_instruct_fallback_sec": pipeline_config.VOICE_REFERENCE_INSTRUCT_FALLBACK_SEC,
            "voice_reference_bandpass_low_hz": pipeline_config.VOICE_REFERENCE_BANDPASS_LOW_HZ,
            "voice_reference_max_background_dbfs": pipeline_config.VOICE_REFERENCE_MAX_BACKGROUND_DBFS,
            "reference_audio_version": 8,
            "max_character_voices": MAX_CHARACTER_VOICES,
        },
    )
    profile_signature = _derived_signature(
        diarization_signature,
        "stage4_character_profiles",
        {
            "model": PROFILE_MODEL,
            "prompt_version": CHARACTER_PROFILE_PROMPT_VERSION,
            "max_character_voices": MAX_CHARACTER_VOICES,
            "generated_character_labels_version": 1,
            "acoustic_profile_version": 1,
        },
    )
    translation_signature = _derived_signature(
        profile_signature,
        "stage5_context_translation",
        {
            "model": TRANSLATION_MODEL,
            "model_revision": TRANSLATION_MODEL_REVISION,
            "nllb_draft_model": NLLB_TRANSLATION_MODEL,
            "nllb_revision": NLLB_TRANSLATION_REVISION,
            "prompt_version": TRANSLATION_PROMPT_VERSION,
            "source_language": source_language,
        },
    )
    tts_signature = _derived_signature(
        translation_signature,
        "stage6_tts",
        {
            "backend": TTS_BACKEND,
            "provider": TTS_PROVIDER,
            "provider_language": TTS_LANGUAGE,
            "provider_device": TTS_DEVICE,
            "maya2_voice": MAYA2_VOICE,
            "veena_4bit": VEENA_4BIT,
            "sooktam2_default_ref_wav": SOOKTAM2_DEFAULT_REF_WAV,
            "sooktam2_default_ref_text": SOOKTAM2_DEFAULT_REF_TEXT,
            "parler_style_prompt": PARLER_STYLE_PROMPT,
            "local_provider_version": 1,
            "model": TTS_MODEL,
            "model_revision": TTS_MODEL_REVISION,
            "fallback_backend": TTS_FALLBACK_BACKEND,
            "fallback_model": TTS_FALLBACK_MODEL,
            "fallback_model_revision": TTS_FALLBACK_MODEL_REVISION,
            "voice_cloning": TTS_USES_VOICE_CLONING,
            "voice_clone_version": 8,
            "voice_assignment_version": 6,
            "voice_seed_scope": "per_character_voice_identity",
            "max_character_voices": MAX_CHARACTER_VOICES,
            "generation_steps": TTS_GENERATION_STEPS,
            "max_chunk_characters": MAX_TTS_CHUNK_CHARACTERS,
            "chunk_pause_ms": TTS_CHUNK_PAUSE_MS,
            "auto_regenerate_silent_tts": AUTO_REGENERATE_SILENT_TTS,
            "silent_tts_recovery_enabled": (
                AUTO_REGENERATE_SILENT_TTS or ENABLE_TTS_SPEECH_QA
            ),
            "silent_tts_regeneration_attempts": TTS_SILENCE_REGENERATION_ATTEMPTS,
            "speech_qa_enabled": ENABLE_TTS_SPEECH_QA,
            "qa_regeneration_attempts": TTS_QA_REGENERATION_ATTEMPTS,
            "qa_retry_step_increment": TTS_QA_RETRY_STEP_INCREMENT,
            "speech_qa_model": TTS_ASR_MODEL,
            "speech_qa_revision": TTS_ASR_REVISION,
            "speech_qa_max_character_error_rate": TTS_ASR_MAX_CHAR_ERROR_RATE,
            "speech_qa_near_miss_max_character_error_rate": TTS_ASR_NEAR_MISS_MAX_CHAR_ERROR_RATE,
            "speech_qa_best_effort_fallback": True,
            "speech_qa_version": 12,
        },
    )
    alignment_signature = _derived_signature(
        tts_signature,
        "stage7_alignment",
        {
            "dialogue_overlap_policy": "serialize_with_minimum_silence_gap",
            "minimum_tts_stretch": MIN_TTS_STRETCH,
            "maximum_tts_stretch": MAX_TTS_STRETCH,
            "minimum_gap_ms": DIALOGUE_MIN_GAP_MS,
            "boundary_fade_ms": DIALOGUE_BOUNDARY_FADE_MS,
            "alignment_version": 6,
            "pitch_preserving_stretch_version": 1,
        },
    )
    restore_signature = _derived_signature(
        alignment_signature,
        "stage8_resample_only",
        {
            "version": 4,
            "audio_rate": AUDIO_RATE,
            "highpass_hz": 75,
            "tts_highpass_hz": 95,
            "deesser_band_hz": [5900, 7700],
            "deesser_center_hz": 6800,
            "deesser_depth_db": 2.0,
            "compressor_threshold_dbfs": -22.0,
            "compressor_ratio": 2.2,
            "compressor_attack_ms": 15.0,
            "compressor_release_ms": 120.0,
            "presence_center_hz": 3200.0,
            "presence_gain_db": 1.1,
            "true_peak_ceiling": 0.891,
            "echo_room_reverb_wet": pipeline_config.ECHO_ROOM_REVERB_WET,
        },
    )
    mix_signature = _derived_signature(
        restore_signature,
        "stage9_dynamic_sidechain_mix",
        {
            "version": 6,
            "original_speech_suppression_db": ORIGINAL_SPEECH_SUPPRESSION_DB,
            "original_speech_suppression_enabled": ENABLE_ORIGINAL_SPEECH_SUPPRESSION,
            "original_speech_activity_threshold_dbfs": pipeline_config.ORIGINAL_SPEECH_ACTIVITY_THRESHOLD_DBFS,
            "speech_mask_dilation_ms": pipeline_config.ORIGINAL_SPEECH_MASK_DILATION_MS,
            "speech_vad_dilation_ms": pipeline_config.ORIGINAL_SPEECH_VAD_DILATION_MS,
            "enable_continuous_room_tone": pipeline_config.ENABLE_CONTINUOUS_ROOM_TONE,
            "enable_nonverbal_vocal_passthrough": pipeline_config.ENABLE_NONVERBAL_VOCAL_PASSTHROUGH,
            "echo_room_reverb_wet": pipeline_config.ECHO_ROOM_REVERB_WET,
            "silero_vad_model": SILERO_VAD_MODEL_VERSION,
            "silero_vad_threshold": SILERO_VAD_THRESHOLD,
            "background_duck_depth_db": BACKGROUND_DUCK_DEPTH_DB,
            "background_duck_attack_ms": BACKGROUND_DUCK_ATTACK_MS,
            "background_duck_release_ms": BACKGROUND_DUCK_RELEASE_MS,
            "duck_lookahead_ms": _stage9_duck_lookahead_ms(),
            "speech_activity_threshold_dbfs": SPEECH_ACTIVITY_THRESHOLD_DBFS,
            "room_tone_window_sec": ROOM_TONE_WINDOW_SEC,
            "room_tone_target_dbfs": ROOM_TONE_TARGET_DBFS,
            "room_tone_loop_crossfade_ms": ROOM_TONE_LOOP_CROSSFADE_MS,
            "early_reflection_ms": EARLY_REFLECTION_MS,
            "early_reflection_wet": EARLY_REFLECTION_WET,
            "dialogue_loudness": FINAL_LOUDNESS,
            "mix_loudness": FINAL_LOUDNESS,
        },
    )
    run_id = signature[:16]
    _cleanup_stale_run_directories(run_id)
    set_run_directory(run_id)
    pipeline_config.WORK_ROOT.mkdir(parents=True, exist_ok=True)
    _enforce_storage_budget()
    gpu_preflight()
    video, subtitles, video_duration = _prepared_preview(
        source_video, source_subtitles, source_duration, smoke_start_sec
    )
    checkpoint_root = CHECKPOINT_ROOT / run_id
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    run_details = Table.grid(padding=(0, 2))
    run_details.add_column(style="bold cyan", no_wrap=True)
    run_details.add_column(overflow="fold")
    run_details.add_row("Video", Text(video.name))
    run_details.add_row("Subtitles", Text(subtitles.name))
    run_details.add_row("Duration", f"{video_duration / 60:.2f} minutes")
    if RUN_MODE == 3:
        mode = f"Random {RANDOM_SMOKE_DURATION_SEC // 60}-minute smoke test"
    elif RUN_MODE == 2:
        mode = "First 10 minutes"
    elif RUN_MODE == 4:
        mode = f"Custom range {CUSTOM_START_SEC:.1f}–{CUSTOM_END_SEC:.1f}s"
    else:
        mode = "Full video"
    run_details.add_row("Mode", mode)
    run_details.add_row("Resume", "Enabled" if RESUME else "Disabled")
    _sfs_banner = int(getattr(pipeline_config, "START_FROM_STAGE", 0) or 0)
    run_details.add_row(
        "Start From Stage",
        (
            f"Stage {_sfs_banner} ({pipeline_config.STAGE_ORDER[_sfs_banner - 1]}): "
            "earlier stages reused from disk, this stage onward rerun"
            if _sfs_banner
            else "Off (normal resume)"
        ),
    )
    run_details.add_row(
        "Separation",
        f"{VOCAL_SEPARATION_MODEL}; chunk overlap={SEPARATION_OVERLAP_SEC:.1f}s",
    )
    run_details.add_row(
        "Local translation",
        f"Direct {source_language_name} → {TARGET_LANGUAGE_NAME}: "
        f"{NLLB_TRANSLATION_MODEL} draft + {TRANSLATION_MODEL} refinement",
    )
    run_details.add_row(
        f"{TARGET_LANGUAGE_NAME} TTS ({TTS_PROVIDER})",
        TTS_MODEL,
    )
    run_details.add_row(
        "Silent TTS recovery",
        (
            f"Enabled; retry up to {TTS_SILENCE_REGENERATION_ATTEMPTS} time(s)"
            if AUTO_REGENERATE_SILENT_TTS or ENABLE_TTS_SPEECH_QA
            else "Disabled; report silent output and continue"
        ),
    )
    run_details.add_row(
        "TTS speech QA",
        (
            "Enabled; recognition and bounded TTS retries"
            if ENABLE_TTS_SPEECH_QA
            else "Disabled; generated audio marked unverified"
        ),
    )
    run_details.add_row(
        "Speech QA",
        f"{TTS_ASR_MODEL}; max CER={TTS_ASR_MAX_CHAR_ERROR_RATE:.0%}, "
        f"near-miss after retries ≤{TTS_ASR_NEAR_MISS_MAX_CHAR_ERROR_RATE:.0%}; "
        "best audio selected by script, CER, and clipping; unresolved lines continue "
        "with an explicit best-effort warning; QA service failures continue only "
        "when the generated WAVs are valid",
    )
    run_details.add_row(
        "Dialogue overlap",
        f"Serialize speech with {DIALOGUE_MIN_GAP_MS} ms minimum gaps and "
        f"{DIALOGUE_BOUNDARY_FADE_MS} ms boundary fades; "
        f"mix target {FINAL_LOUDNESS} LUFS",
    )
    run_details.add_row(
        "Voice cloning",
        "Enabled" if TTS_USES_VOICE_CLONING else "Disabled for native prosody",
    )
    run_details.add_row(
        "Visual lip-sync",
        (
            f"MuseTalk {MUSE_TALK_VERSION}; ambiguous multi-face shots remain unchanged"
            if ENABLE_VISUAL_LIPSYNC
            else "Disabled"
        ),
    )
    run_details.add_row(
        "Character voices",
        f"Maximum {MAX_CHARACTER_VOICES}; do not reuse voices across distinct characters",
    )
    run_details.add_row("Output", Text(str(OUTPUT_ROOT)))
    CONSOLE.print(
        Panel.fit(
            run_details,
            title=f"[bold]Ahsan {TARGET_LANGUAGE_NAME} Dubbing[/]",
            border_style="cyan",
        )
    )
    try:
        _write_effective_config_dump(
            run_id,
            duration_sec=float(video_duration or 0.0),
            dialogue_lines=len(source_dialogue),
            input_files=signature_inputs,
        )
    except Exception as _dump_exc:
        print(
            f"AUDIO_REALISM_WARNING: effective config dump skipped: "
            f"{type(_dump_exc).__name__}: {_dump_exc}",
            flush=True,
        )
    stage_progress = tqdm(
        total=10,
        desc="Dubbing pipeline",
        unit="stage",
        position=0,
        dynamic_ncols=True,
    )

    CONSOLE.print("[cyan]Starting Stage 1 (vocal separation)…[/]")
    separation_outputs = [
        STAGE_DIRS["separation"] / "vocals.wav",
        STAGE_DIRS["separation"] / "no_vocals.wav",
    ]
    _run_stage(
        "stage1_separation",
        run_id,
        separation_signature,
        separation_outputs,
        lambda: (
            separate_audio(video, video_duration)
            if USE_VOCAL_SEPARATION
            else _bypass_vocal_separation(video, video_duration)
        ),
        progress=stage_progress,
        cache_validator=lambda: _audio_outputs_are_valid(
            separation_outputs,
            sample_rate=AUDIO_RATE,
            channels=2,
        ),
    )
    shutil.rmtree(Path("/tmp/ai_cache/torch/hub/checkpoints"), ignore_errors=True)
    vocals, no_vocals = separation_outputs

    dry_vocals = STAGE_DIRS["prepare"] / "dry_vocals.wav"
    _run_stage(
        "stage2_prepare",
        run_id,
        prepare_signature,
        [dry_vocals],
        lambda: prepare_vocals(vocals),
        progress=stage_progress,
        cache_validator=lambda: _audio_outputs_are_valid(
            [dry_vocals],
            sample_rate=AUDIO_RATE,
            channels=2,
        ),
    )

    diar_items = STAGE_DIRS["diarization"] / "speaker_lines.json"
    references_path = STAGE_DIRS["diarization"] / "speaker_references.json"
    speaker_segments_path = STAGE_DIRS["diarization"] / "speaker_segments.json"
    _run_stage(
        "stage3_diarization",
        run_id,
        diarization_signature,
        [diar_items, references_path, speaker_segments_path],
        lambda: diarize(
            subtitles,
            vocals,
            reference_vocals_path=vocals,
            background_path=no_vocals,
        ),
        progress=stage_progress,
        cache_validator=lambda: _speaker_references_are_valid(references_path),
    )
    _pyannote_hub_roots = [Path("/tmp/ai_cache/huggingface/hub")]
    _prod_cache_root = getattr(pipeline_config, "MODEL_CACHE_ROOT", None)
    if _prod_cache_root:
        _pyannote_hub_roots.append(Path(_prod_cache_root) / "huggingface" / "hub")
    for _hub_root in _pyannote_hub_roots:
        for cache_dir in _hub_root.glob("models--pyannote--*"):
            shutil.rmtree(cache_dir, ignore_errors=True)
    items = _load_json(diar_items)
    _attach_word_timestamps(items, subtitles)
    try:
        from pacing import refine_segments_with_word_timestamps

        _refined_items, _refine_report = refine_segments_with_word_timestamps(
            items,
            float(video_duration) if video_duration else None,
        )
        if isinstance(_refine_report, dict) and _refine_report.get("status") == "ok":
            items = _refined_items
            if _refine_report.get("breath_pause_splits"):
                print(
                    "Stage 2 word-snapped segmentation: split "
                    f"{_refine_report['breath_pause_splits']} segment(s) at breath "
                    f"pauses ({_refine_report['input_segments']} -> "
                    f"{_refine_report['output_segments']} segments).",
                    flush=True,
                )
    except Exception as exc:
        print(
            f"WARNING: Stage 2 word-snapped segmentation skipped "
            f"({type(exc).__name__}: {exc}); keeping original segments.",
            flush=True,
        )
    references = _load_json(references_path)
    diarization_segments = _load_json(speaker_segments_path)
    if not items or any(not item.get("text", "").strip() for item in items):
        raise RuntimeError("Source subtitle contains an empty dialogue entry after diarization.")
    if TTS_USES_VOICE_CLONING and any(
        not isinstance(item.get("source_vocal_rms_dbfs"), (int, float))
        for item in items
    ):
        raise RuntimeError(
            "Diarization output is missing source-vocal energy measurements required "
            "for energy-matched voice conditioning."
        )
    speaker_count = len({item.get("speaker_id") for item in items if item.get("speaker_id")})
    if speaker_count > MAX_CHARACTER_VOICES:
        raise RuntimeError(
            f"The episode contains {speaker_count} diarized speakers, exceeding the "
            f"maximum of {MAX_CHARACTER_VOICES} character voices."
        )
    CONSOLE.print(
        f"[cyan]Diarization complete:[/] {speaker_count}/{MAX_CHARACTER_VOICES} "
        "speaker voice slots."
    )

    profiles_path = STAGE_DIRS["profile"] / "character_bible.json"
    if not _hf_cache_dir(PROFILE_MODEL).exists():
        _require_free_space(16.0, "Qwen character profiling")
    profile_signature = _derived_signature(
        profile_signature,
        "stage4_diarization_artifact",
        {"sha256": _artifact_content_signature([diar_items, references_path, speaker_segments_path])},
    )
    _run_stage(
        "stage4_character_profiles",
        run_id,
        profile_signature,
        [profiles_path],
        lambda: profile_characters(
            items,
            vocals_path=vocals,
            references=references,
            diarization_segments=diarization_segments,
        ),
        progress=stage_progress,
    )
    profiles = _load_json(profiles_path)

    # Character registry snapshot (diarization profiling feature): frozen
    # speaker -> character view used by downstream audits. Additive output.
    if os.environ.get(
        "AHSAN_DIARIZATION_PROFILING_AUDIT", "1"
    ).strip().lower() not in {"0", "false", "no", "off"}:
        try:
            import character_registry as _creg

            _creg.save_registry(
                profiles,
                OUTPUT_ROOT / "character_registry.json",
                items=items,
            )
        except Exception as exc:
            print(
                f"WARNING: character registry snapshot skipped "
                f"({type(exc).__name__}: {exc}).",
                flush=True,
            )

    translations_path = STAGE_DIRS["translation"] / "translated_dub.json"
    translation_signature = _derived_signature(
        translation_signature,
        "stage5_profile_artifact",
        {"sha256": _artifact_content_signature([profiles_path])},
    )
    _run_stage(
        "stage5_context_translation",
        run_id,
        translation_signature,
        [translations_path],
        lambda: translate(items, profiles, source_language, source_language_name),
        progress=stage_progress,
    )
    translated = _load_json(translations_path)
    for translated_item in translated:
        translated_item.setdefault("source_language", source_language)
        translated_item.setdefault("ref_language", source_language)
        translated_item.setdefault("source_language_name", source_language_name)
    if len(translated) != len(items) or any(
        not entry.get("translation", "").strip() for entry in translated
    ):
        raise RuntimeError(
            f"Translation coverage failure: {len(translated)} translated entries for {len(items)} source lines."
        )

    # Pre-TTS cleanup pass: deterministic glossary/name normalization, speaker/character
    # profiling consistency, timing/syllable-load flags, plus an LLM-driven
    # speaker-mapping generation/validation (loaded here, released before TTS).
    # Runs between translation completion and Stage 6 TTS; cue order/indices and
    # start/end timestamps are preserved. The LLM is best-effort: any load/parse
    # failure falls back to the deterministic mapping.
    _pre_tts = None
    _pre_tts_llm_requested = (
        os.environ.get("AHSAN_PRE_TTS_LLM", "0").strip().casefold()
        not in {"0", "false", "no", "off"}
    )
    _pre_tts_tokenizer = None
    _pre_tts_model = None
    if _pre_tts_llm_requested:
        try:
            from llm_utils import load_model as _pre_tts_load_model

            _pre_tts_tokenizer, _pre_tts_model = _pre_tts_load_model(TRANSLATION_MODEL)
        except Exception as exc:
            print(
                f"AUDIO_REALISM_WARNING: pre-TTS LLM unavailable; using deterministic-only "
                f"speaker mapping: {type(exc).__name__}: {exc}",
                flush=True,
            )
            _pre_tts_tokenizer = None
            _pre_tts_model = None
        # Mirror the worker's globals so the Stage 6 VRAM preflight releases the
        # model before the TTS load (best-effort, no-op if unset).
        globals()["translation_model"] = _pre_tts_model
        globals()["translation_tokenizer"] = _pre_tts_tokenizer
    try:
        from pre_tts_cleanup import run_pre_tts_cleanup

        _pre_tts = run_pre_tts_cleanup(
            translated,
            profiles,
            target_language=TARGET_LANGUAGE,
            target_language_name=TARGET_LANGUAGE_NAME,
            work_dir=STAGE_DIRS["translation"],
            llm={"tokenizer": _pre_tts_tokenizer, "model": _pre_tts_model} if _pre_tts_model is not None else None,
        )
        _applied_repairs = (_pre_tts.get("mapping_validation") or {}).get("applied", []) or []
        _repair_field_map = {"role": "role", "tone": "delivery_tone", "energy": "delivery_energy", "aggression": "aggression_level"}
        _repaired_fields_by_speaker: dict[str, set[str]] = {}
        for _repair in _applied_repairs:
            if not isinstance(_repair, dict):
                continue
            _speaker = _repair.get("speaker_id")
            _field = _repair.get("field")
            if _speaker and _field in _repair_field_map:
                _repaired_fields_by_speaker.setdefault(_speaker, set()).add(_field)
        for _speaker, _fields in _repaired_fields_by_speaker.items():
            _prof = profiles.get(_speaker)
            if not isinstance(_prof, dict):
                continue
            for _repair in _applied_repairs:
                if not isinstance(_repair, dict) or _repair.get("speaker_id") != _speaker:
                    continue
                _field = _repair.get("field")
                _new_value = _repair.get("to")
                if _field in _repair_field_map and isinstance(_new_value, str) and _new_value.strip():
                    _prof[_repair_field_map[_field]] = _new_value.strip()
            if "role" in _fields:
                # Stale tone/energy/aggression must not survive a role change.
                try:
                    from stage4_profile import _role_delivery_tone, _role_energy

                    _new_role = _prof.get("role", "everyday")
                    if "tone" not in _fields:
                        _prof["delivery_tone"] = _role_delivery_tone(_new_role)
                    if "energy" not in _fields:
                        _prof["delivery_energy"] = _role_energy(_new_role)
                    if "aggression" not in _fields:
                        _prof["aggression_level"] = "sharp" if _new_role == "enemy" else "balanced"
                except Exception:
                    pass
        _auto_heal = _pre_tts.get("auto_heal") or {}
        _slot = _pre_tts.get("slot_tightening") or {}
        print(
            f"[pre-TTS cleanup] {_pre_tts.get('changed_count', 0)} line(s) cleaned; "
            f"{_pre_tts.get('glossary_replacement_count', 0)} glossary replacement(s); "
            f"{len(_applied_repairs)} mapping repair(s); "
            f"slot-fit tightening: {_slot.get('applied', 0)} applied / "
            f"{_slot.get('considered', 0)} considered ({_slot.get('llm_used', 0)} llm); "
            f"{len(_pre_tts.get('warnings', []))} warning(s); "
            f"cleaned SRT: {_pre_tts.get('artifacts', {}).get('cleaned_srt')}",
            flush=True,
        )
        if _auto_heal:
            print(
                f"[pre-TTS auto-heal] text_changed={_auto_heal.get('text_changed')} "
                f"glossary={_auto_heal.get('glossary_replacements')} "
                f"slot_tightening_applied={_auto_heal.get('slot_tightening_applied')} "
                f"mapping_repairs={_auto_heal.get('mapping_repairs')} "
                f"mapping_flags={_auto_heal.get('mapping_flags')} "
                f"speaker_consistency_flags={_auto_heal.get('speaker_consistency_flags')}",
                flush=True,
            )
        _artifact_map = _pre_tts.get("artifacts") or {}
        if _artifact_map.get("speaker_mapping_json"):
            print(
                f"[pre-TTS speaker mapping] validated rows: "
                f"{len(_pre_tts.get('speaker_mapping_rows') or [])} speaker(s); "
                f"LLM validated: {bool(_pre_tts.get('llm_attempted'))}; "
                f"mapping: {_artifact_map.get('speaker_mapping_json')}",
                flush=True,
            )
        if _pre_tts.get("ok") is False:
            print(
                f"AUDIO_REALISM_WARNING: pre-TTS cleanup failed safely: "
                f"{_pre_tts.get('error', 'unknown')}",
                flush=True,
            )
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: pre-TTS cleanup skipped: {type(exc).__name__}: {exc}",
            flush=True,
        )
    # =========================================================================
    # Pre-Stage-6 speaker/voice/pacing lock (moved BEFORE Stage 6 synthesis).
    # Visual diarization + joint episode diarization + frozen voice locking +
    # the four-in-one logic engine all run before Stage 6 so Stage 6 consumes
    # locked voices, character profiles and pacing/tight-window metadata.
    # Post-Stage-7/8 reporting (speaker mapping, timing report, episode review
    # summary) stays after Stage 7 and re-uses these pre-computed results.
    # =========================================================================
    # Visual / face-cluster + active-speaker diarization (guarded; never raises).
    # Runs BEFORE Stage 6 synthesis so Stage 6 + downstream reporting see a
    # consistent, injected per-cue visual evidence.
    # Skipped cleanly when AHSAN_VISUAL_DIARIZATION=0 (nothing else is disabled).
    _visual_diag = None
    try:
        _visual_env = os.environ.get("AHSAN_VISUAL_DIARIZATION", "1").strip().casefold()
        if _visual_env not in {"0", "false", "no", "off"}:
            import visual_diarization as _vd

            _visual_diag = _vd.run(
                video,
                translated,
                profiles=profiles,
                target_language=TARGET_LANGUAGE,
                output_path=OUTPUT_ROOT / "visual_diarization.json",
            )
            _visual_cues_by_index = {
                int(_cue_row.get("index", -1) or -1): _cue_row
                for _cue_row in (_visual_diag.get("cues") or [])
                if isinstance(_cue_row, dict)
            }
            _injected = 0
            for _item in translated:
                try:
                    _idx = int(_item.get("index", -1) or -1)
                except Exception:
                    continue
                _vis = _visual_cues_by_index.get(_idx)
                if not _vis:
                    continue
                _item["visual"] = {
                    "face_cluster": _vis.get("face_cluster"),
                    "face_active": bool(_vis.get("face_active", False)),
                    "confidence": float(_vis.get("confidence") or 0.0),
                    "status": _vis.get("status") or "audio_only",
                    "notes": list(_vis.get("notes") or [])[:8],
                }
                _injected += 1
            _reason = _visual_diag.get("reason", "unknown")
            _clusters = _visual_diag.get("clusters") or []
            _roster = _visual_diag.get("roster") or []
            print(
                f"[visual-diarization] available={_visual_diag.get('available')} "
                f"reason={_reason} faces={_visual_diag.get('faces_detected', 0)} "
                f"clusters={len(_clusters)} roster={_visual_diag.get('roster_count', 0)} "
                f"voice_count={_visual_diag.get('roster_voice_count', 0)} "
                f"active_cues={_visual_diag.get('active_cue_count', 0)} "
                f"injected={_injected}/{len(translated)} "
                f"artifact={OUTPUT_ROOT / 'visual_diarization.json'}",
                flush=True,
            )
            if _roster:
                print(
                    "[visual-diarization] roster: "
                    + "; ".join(
                        f"{e.get('speaker_id')}={e.get('character')!s}:{e.get('gender')}:{e.get('voice_id')}:{e.get('visual_status')}"
                        for e in _roster
                    ),
                    flush=True,
                )
    except Exception as _vis_exc:
        print(
            f"AUDIO_REALISM_WARNING: visual diarization skipped: {type(_vis_exc).__name__}: {_vis_exc}",
            flush=True,
        )

    # Joint episode-wide audio+visual diarization (guarded; never raises;
    # independently skippable via AHSAN_JOINT_DIARIZATION=0). Consumes the
    # visual-diarization cues + stage-3 audio labels + stage-4 locked voice map
    # and produces the episode-level diarized_segments + episode_voice_map JSON.
    # Distinct characters keep one locked voice for 100% of their lines; splits/
    # merges/conflicts are flagged via needs_review; pinned voices are never
    # altered by this pass. Runs BEFORE Stage 6 synthesis.
    _joint_diag = None
    try:
        _joint_env = os.environ.get("AHSAN_JOINT_DIARIZATION", "1").strip().casefold()
        if _joint_env not in {"0", "false", "no", "off"}:
            import episode_diarization as _ed

            _visual_cue_rows = list((_visual_diag or {}).get("cues") or []) if _visual_diag else []
            _pinned_map = {}
            try:
                _existing_voice_map = _load_json(STAGE_DIRS["profile"] / "episode_voice_map.json")
                if isinstance(_existing_voice_map, dict):
                    _pinned_map = _existing_voice_map
            except Exception:
                _pinned_map = {}
            _joint_diag = _ed.run(
                translated,
                _visual_cue_rows,
                profiles=profiles,
                pinned_voice_map=_pinned_map,
                target_language=TARGET_LANGUAGE,
                output_path=OUTPUT_ROOT / "joint_episode_diarization.json",
                diagnostics_path=OUTPUT_ROOT / "joint_episode_diarization.diagnostics.json",
            )
            _joint_map = _joint_diag.get("episode_voice_map") or {}
            _joint_segments = _joint_diag.get("diarized_segments") or []
            _needs_review = sum(1 for _row in _joint_segments if _row.get("needs_review"))
            print(
                f"[joint-diarization] characters={len(_joint_map)} "
                f"segments={len(_joint_segments)} "
                f"needs_review={_needs_review} "
                f"artifact={OUTPUT_ROOT / 'joint_episode_diarization.json'}",
                flush=True,
            )
            if _joint_map:
                print(
                    "[joint-diarization] map: "
                    + "; ".join(
                        f"{_cid}:{_entry.get('voice_name')}:{_entry.get('role_notes')}"
                        for _cid, _entry in _joint_map.items()
                        if isinstance(_entry, dict)
                    ),
                    flush=True,
                )
    except Exception as _joint_exc:
        _joint_diag = None
        print(
            f"AUDIO_REALISM_WARNING: joint diarization skipped: {type(_joint_exc).__name__}: {_joint_exc}",
            flush=True,
        )

    # Diarization profiling audit (video/joint AV diagnostics): JSON report
    # next to episode_voice_map.json. Additive, failures never break the run.
    if os.environ.get(
        "AHSAN_DIARIZATION_PROFILING_AUDIT", "1"
    ).strip().lower() not in {"0", "false", "no", "off"}:
        try:
            import diarization_profiling_audit as _dpa

            _dpa.write_audit(
                translated,
                OUTPUT_ROOT / "diarization_profiling_audit.json",
                visual_diag=_visual_diag,
                joint_diag=_joint_diag,
            )
        except Exception as exc:
            print(
                f"WARNING: diarization profiling audit skipped "
                f"({type(exc).__name__}: {exc}).",
                flush=True,
            )

    # Frozen voice locking (before Stage 6): resolve locked voices once, apply
    # explicit overrides first, and propagate locked-voice metadata into each
    # dialogue item BEFORE Stage 6 synthesis. Invalid/missing locks are never
    # passed to TTS (flagged + blanked; episode review flags needs_review).
    _summary_root = OUTPUT_ROOT
    _summary_voice_map = {}
    _cid_by_speaker = {}
    _frozen_locks = None
    try:
        import frozen_voice_map as _frozen_locks_mod  # type: ignore
        import audio_realism as _ar  # type: ignore

        _summary_voice_map = {}
        try:
            _summary_voice_map = _load_json(STAGE_DIRS["profile"] / "episode_voice_map.json")
            if not isinstance(_summary_voice_map, dict):
                _summary_voice_map = {}
        except Exception:
            _summary_voice_map = {}

        # Explicit overrides: env JSON map {character_id: voice_name}
        _explicit_overrides = {}
        try:
            _override_env = os.environ.get("AHSAN_EPISODE_VOICE_OVERRIDES", "").strip()
            if _override_env:
                import json as _override_json  # type: ignore

                _parsed = _override_json.loads(_override_env)
                if isinstance(_parsed, dict):
                    _explicit_overrides = {
                        str(k).strip(): str(v).strip()
                        for k, v in _parsed.items()
                        if str(k).strip() and str(v).strip()
                    }
        except Exception:
            _explicit_overrides = {}

        _available_voices = []
        try:
            _available_voices = list(_ar.supported_voices(TARGET_LANGUAGE) or [])
        except Exception:
            _available_voices = []

        _locked_map = _frozen_locks_mod.load_locked_map(
            STAGE_DIRS["profile"] / "episode_voice_map.json"
        )
        # Enumerate canonical character ids from translated lines + stage-4 profiles.
        # Reserved roles (narrator/off-screen/crowd) are recorded separately and
        # never merged into main character ids.
        _main_owner_ids = []
        _roles_by_id = {}
        _cid_by_speaker = {}
        try:
            for _row in (translated or []):
                if not isinstance(_row, dict):
                    continue
                _profile = (profiles or {}).get(_row.get("speaker_id"), {}) if isinstance(profiles, dict) else {}
                if not isinstance(_profile, dict):
                    _profile = {}
                _cid = (
                    _profile.get("canonical_name")
                    or _profile.get("display_name")
                    or _profile.get("character_name")
                )
                if not _cid:
                    continue
                # Canonicalize casing/whitespace so the same character named
                # "Ahmed" / "ahmed" by two speaker profiles resolves to ONE
                # owner id (and one locked voice) in the frozen map.
                _cid = " ".join(str(_cid).casefold().split())
                _speaker_key = str(_row.get("speaker_id") or "spk1")
                _roles_by_id[_cid] = str(_profile.get("role") or "").strip().lower()
                _main_owner_ids.append(_cid)
                _cid_by_speaker[_speaker_key] = _cid
        except Exception:
            _roles_by_id = {}
        _main_owner_ids = list(dict.fromkeys(_main_owner_ids))

        _frozen_locks = _frozen_locks_mod.resolve_episode_voices(
            _main_owner_ids,
            _available_voices,
            existing_map=_locked_map,
            explicit_overrides=_explicit_overrides,
            roles_by_id=_roles_by_id,
        )
        if _frozen_locks.get("invalid"):
            print(
                f"[frozen-voices] INVALID: {len(_frozen_locks['invalid'])} locked/overridden voice name(s) not in the catalog: "
                + "; ".join(f"{_e['character_id']}={_e['voice_name']}" for _e in _frozen_locks["invalid"]),
                flush=True,
            )
        if _frozen_locks.get("collisions"):
            print(
                f"[frozen-voices] SHARED VOICES: "
                + "; ".join(
                    f"{_c['voice_name']}->{','.join(_c['characters'])}"
                    for _c in _frozen_locks["collisions"]
                ),
                flush=True,
            )
        # --- Apply frozen locks to stage-4 profiles + propagate into items ---
        _resolved = _frozen_locks.get("resolved") or {}
        _reserved_cids = set((_frozen_locks.get("reserved_roles") or {}).keys())
        _applied_cids = {_e.get("character_id") for _e in (_frozen_locks.get("applied_overrides") or [])}
        _frozen_kept_cids = set(_frozen_locks.get("frozen_kept") or [])
        for _speaker_id, _cid in _cid_by_speaker.items():
            _profile = profiles.get(_speaker_id) if isinstance(profiles, dict) else None
            if not isinstance(_profile, dict):
                continue
            if _cid in _reserved_cids:
                # Reserved roles keep their (stage-4) lock; never merged into
                # main-character voice IDs.
                _profile["locked_voice"] = True
                _profile["locked_voice_source"] = "reserved_role_stage4_lock"
                _profile["locked_character_id"] = _cid
                continue
            _locked_voice = _resolved.get(_cid)
            if not _locked_voice:
                # Invalid or missing lock: never pass an unverified voice to TTS.
                _profile["maya2_voice"] = ""
                _profile["voice_name"] = ""
                _profile["locked_voice"] = False
                _profile["locked_voice_source"] = "invalid_or_missing_lock"
                _profile["locked_character_id"] = _cid
                continue
            if _cid in _applied_cids:
                _source = "explicit_override"
            elif _cid in _frozen_kept_cids:
                _source = "frozen_episode_lock"
            else:
                _source = "fresh_voice"
            _profile["maya2_voice"] = _locked_voice
            _profile["voice_name"] = _locked_voice
            _profile["locked_voice"] = True
            _profile["locked_voice_source"] = _source
            _profile["locked_character_id"] = _cid

        _applied_voices = 0
        _blanked_voices = 0
        for _item in (translated or []):
            if not isinstance(_item, dict):
                continue
            _speaker_id = str(_item.get("speaker_id") or "spk1")
            _profile = profiles.get(_speaker_id) if isinstance(profiles, dict) else None
            if isinstance(_profile, dict):
                _item["character_profile"] = _profile
            _item["character_id"] = _cid_by_speaker.get(_speaker_id, "")
            _item["maya2_voice"] = (_profile or {}).get("maya2_voice", "") if isinstance(_profile, dict) else ""
            if isinstance(_profile, dict) and _profile.get("locked_voice") and _profile.get("maya2_voice"):
                _item["locked_voice"] = _profile["maya2_voice"]
                _item["locked_voice_source"] = _profile.get("locked_voice_source") or "frozen_episode_lock"
                _item["locked_character_id"] = _profile.get("locked_character_id") or _item["character_id"]
                _applied_voices += 1
            else:
                _item["locked_voice"] = ""
                _item["locked_voice_source"] = "invalid_or_missing_lock"
                _item["locked_character_id"] = _item["character_id"]
                _blanked_voices += 1
        print(
            f"[frozen-voices] propagated locked voices: {_applied_voices} locked / "
            f"{_blanked_voices} invalid-or-missing (see INVALID/SHARED notes above)",
            flush=True,
        )
    except Exception as _frozen_exc:
        _frozen_locks = None
        print(
            f"AUDIO_REALISM_WARNING: frozen voice locking skipped: {type(_frozen_exc).__name__}: {_frozen_exc}",
            flush=True,
        )

    # Four-in-one logic engine (Stage 1-5) over the final cleaned cues.
    # Runs BEFORE Stage 6 synthesis. Read-only: never rewrites mappings,
    # never applies cleanup again, never raises.
    try:
        import dubbing_logic_engine as _logic_engine  # type: ignore

        _cues = []
        for _item in translated or []:
            try:
                _profile = (profiles or {}).get(_item.get("speaker_id"), {}) if isinstance(profiles, dict) else {}
                if not isinstance(_profile, dict):
                    _profile = {}
                _start = float(_item.get("start", 0.0) or 0.0)
                _end = float(_item.get("end", 0.0) or 0.0)
                _cues.append({
                    "index": int(_item.get("index", 0)),
                    "cue": int(_item.get("index", 0)) + 1,
                    "speaker_id": _item.get("speaker_id"),
                    "character": _profile.get("canonical_name") or _profile.get("display_name") or "unknown",
                    "display_name": _profile.get("display_name") or _profile.get("canonical_name") or "unknown",
                    "gender_presentation": _profile.get("gender_presentation"),
                    "role": _profile.get("role"),
                    "tone": _profile.get("delivery_tone"),
                    "energy": _profile.get("delivery_energy"),
                    "aggression": _profile.get("aggression_level"),
                    "voice_id": _profile.get("maya2_voice") or _profile.get("voice_name"),
                    "emotion": _item.get("segment_emotion"),
                    "hostile_source_cues": _item.get("hostile_source_cues"),
                    "slot_start": _start,
                    "slot_end": _end,
                    "target_seconds": max(0.0, _end - _start),
                    "translation_text": _item.get("translation", ""),
                    "visual": _item.get("visual") if isinstance(_item.get("visual"), dict) else None,
                })
            except Exception:
                continue
        _engine_result = _logic_engine.run_logic_engine(
            target_cues=_cues,
            target_language=TARGET_LANGUAGE,
        )
        import json as _engine_json

        _engine_json_str = _engine_json.dumps(_engine_result, ensure_ascii=False, indent=2)
        _engine_path = OUTPUT_ROOT / "logic_engine_output.json"
        _engine_path.parent.mkdir(parents=True, exist_ok=True)
        _engine_path.write_text(_engine_json_str, encoding="utf-8")
        _engine_diag = _engine_result.get("diagnostics") or {}
        print(
            f"[logic-engine] lines={_engine_result.get('line_count', 0)} "
            f"voices={_engine_result.get('unique_voices', 0)} "
            f"characters={_engine_result.get('unique_characters', 0)} "
            f"repaired={len(_engine_diag.get('issues_repaired') or [])} "
            f"tight={len(_engine_diag.get('tight_or_stretched_cues') or [])} "
            f"artifact={_engine_path}",
            flush=True,
        )
        # Propagate pacing / tight-window metadata into each dialogue item.
        _engine_by_index = {}
        try:
            for _line in (_engine_result.get("lines") or []):
                if isinstance(_line, dict):
                    try:
                        _engine_by_index[int(_line.get("index"))] = _line
                    except Exception:
                        continue
        except Exception:
            _engine_by_index = {}
        _propagated_lines = 0
        for _item in (translated or []):
            if not isinstance(_item, dict):
                continue
            try:
                _item_idx = int(_item.get("index", -1) or -1)
            except Exception:
                continue
            _line = _engine_by_index.get(_item_idx)
            if not isinstance(_line, dict):
                continue
            _item["tight_window"] = bool(_line.get("tight_window", False))
            if _line.get("estimated_speech_seconds") is not None:
                _item["estimated_speech_seconds"] = float(_line.get("estimated_speech_seconds") or 0.0)
            if _line.get("syllables") is not None:
                _item["syllables"] = int(_line.get("syllables") or 0)
            if _line.get("target_seconds") is not None:
                _item["target_seconds"] = float(_line.get("target_seconds") or 0.0)
            _propagated_lines += 1
        print(
            f"[logic-engine] propagated pacing/tight-window metadata into "
            f"{_propagated_lines}/{len(translated or [])} dialogue item(s)",
            flush=True,
        )
    except Exception as _engine_exc:
        print(f"AUDIO_REALISM_WARNING: Logic-engine validation skipped: {type(_engine_exc).__name__}: {_engine_exc}", flush=True)

    _remove_model_cache(PROFILE_MODEL)
    if TRANSLATION_MODEL != PROFILE_MODEL:
        _remove_model_cache(TRANSLATION_MODEL)
    _remove_model_cache(NLLB_TRANSLATION_MODEL)

    tts_manifest = STAGE_DIRS["tts"] / "tts_manifest.json"
    expected_tts_outputs = [
        tts_manifest,
        *[
            STAGE_DIRS["tts"] / "lines" / f"line_{item['index']:06d}.wav"
            for item in translated
        ],
    ]
    missing_primary_tts = not (TTS_MODEL_DIR / "model.safetensors").is_file()
    missing_fallback_tts = bool(
        TTS_FALLBACK_BACKEND
        and not (TTS_FALLBACK_MODEL_DIR / "model.safetensors").is_file()
    )
    if TTS_PROVIDER not in LOCAL_TTS_PROVIDERS and (
        missing_primary_tts or missing_fallback_tts
    ):
        if TTS_BACKEND == "indic_f5" and missing_fallback_tts:
            required_gb = 18.0 if missing_primary_tts else 6.0
        elif missing_primary_tts and TTS_BACKEND == "indic_f5":
            required_gb = 12.0
        elif TARGET_LANGUAGE == "hi":
            required_gb = 9.0
        else:
            required_gb = 4.0
        _require_free_space(required_gb, f"{TARGET_LANGUAGE_NAME} TTS model downloads")
    tts_signature = _derived_signature(
        tts_signature,
        "stage6_consumed_inputs",
        {
            "inputs_sha256": _jsonable_input_signature(
                {"translated": translated, "references": references, "profiles": profiles}
            )
        },
    )
    tts_quality_report = STAGE_DIRS["tts"] / "tts_quality_report.json"
    _release_models_before_stage6()
    try:
        _run_stage(
            "stage6_tts",
            run_id,
            tts_signature,
            expected_tts_outputs,
            lambda: synthesize(translated, references, profiles, run_id),
            progress=stage_progress,
            cache_validator=lambda: _tts_manifest_is_valid(
                tts_manifest, [item["index"] for item in translated], translated
            ),
        )
    finally:
        try:
            _persist_tts_quality_report(tts_quality_report, run_id)
        finally:
            _release_stage6_vram()
    shutil.rmtree(TTS_MODEL_DIR, ignore_errors=True)
    if TTS_FALLBACK_BACKEND:
        shutil.rmtree(TTS_FALLBACK_MODEL_DIR, ignore_errors=True)
    tts_items = _load_json(tts_manifest)
    if len(tts_items) != len(items) or any(not Path(row.get("tts_audio", "")).is_file() for row in tts_items):
        raise RuntimeError("TTS coverage failure: one or more subtitle lines have no audio file.")

    aligned_audio = STAGE_DIRS["alignment"] / "dubbed_vocals_24000.wav"
    translated_srt = STAGE_DIRS["alignment"] / "translated_dub.srt"
    alignment_report = STAGE_DIRS["alignment"] / "alignment_report.json"
    alignment_signature = _derived_signature(
        alignment_signature,
        "stage7_tts_artifact",
        {
            "tts_manifest_sha256": _artifact_content_signature([tts_manifest]),
            "translated_sha256": _jsonable_input_signature({"translated": translated, "tts_items": tts_items}),
        },
    )
    _run_stage(
        "stage7_alignment",
        run_id,
        alignment_signature,
        [aligned_audio, translated_srt, alignment_report],
        lambda: align_dialogue(tts_items, video_duration),
        progress=stage_progress,
    )

    # Fail here (right after Stage 7), not after Stages 8-10 have run.
    _audit_line_coverage(
        items,
        tts_items,
        _load_json(alignment_report).get("lines", []),
        STAGE_DIRS["alignment"] / "line_coverage_audit.json",
    )

    # Speaker/character mapping table + tight-timing/overlap report (guarded).
    try:
        _alignment_rows = _load_json(alignment_report).get("lines", [])
        _voice_map = {}
        try:
            _voice_map = _load_json(STAGE_DIRS["profile"] / "episode_voice_map.json")
        except Exception:
            _voice_map = {}
        _final_mapping = write_speaker_mapping(
            translated,
            profiles,
            OUTPUT_ROOT / "speaker_mapping.json",
            OUTPUT_ROOT / "speaker_mapping.md",
            alignment_lines=_alignment_rows,
            voice_map=_voice_map,
            visual=_visual_diag,
        )
        try:
            _pre_tts_validation = (
                _pre_tts.get("mapping_validation") if isinstance(_pre_tts, dict) else None
            )
            if isinstance(_pre_tts_validation, dict) and (
                _pre_tts_validation.get("applied") or _pre_tts_validation.get("flags")
            ):
                _final_mapping["pre_tts_validation"] = {
                    "validated": bool(_pre_tts_validation.get("validated")),
                    "reason": _pre_tts_validation.get("reason"),
                    "applied": _pre_tts_validation.get("applied", []),
                    "flags": _pre_tts_validation.get("flags", []),
                }
                import json as _final_json

                _final_mapping_path = OUTPUT_ROOT / "speaker_mapping.json"
                _final_mapping_path.parent.mkdir(parents=True, exist_ok=True)
                _final_mapping_path.write_text(
                    _final_json.dumps(_final_mapping, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
        except Exception as _aug_exc:
            print(
                f"AUDIO_REALISM_WARNING: speaker mapping audit merge skipped: "
                f"{type(_aug_exc).__name__}: {_aug_exc}",
                flush=True,
            )
        _timing_report = write_timing_report(
            translated,
            _alignment_rows,
            OUTPUT_ROOT / "timing_report.json",
            OUTPUT_ROOT / "timing_report.md",
        )
        _auto_heal_post = _timing_report.get("auto_heal") if isinstance(_timing_report, dict) else None
        if isinstance(_auto_heal_post, dict):
            print(
                f"[post-TTS pacing] tight_windows={_auto_heal_post.get('tight_window_lines')} "
                f"near_gap_lines={_auto_heal_post.get('near_gap_lines')} "
                f"harsh_stretch_lines={_auto_heal_post.get('harsh_stretch_lines')} "
                f"shifted_lines={_auto_heal_post.get('shifted_lines')} "
                f"(max_stretch={_timing_report.get('max_stretch')})",
                flush=True,
            )
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: Speaker mapping/timing reports skipped: {type(exc).__name__}: {exc}",
            flush=True,
        )

    # Episode review summary (guarded; never raises). Frozen voice resolution
    # ran pre-Stage 6 (see pre-TTS section); this block re-uses its results and
    # stays AFTER Stage 7 as the post-alignment reporting step.
    _episode_summary = None
    try:
        import episode_summary as _episode_summary_mod  # type: ignore

        _summary_root = OUTPUT_ROOT

        _summary_joint = _joint_diag if isinstance(_joint_diag, dict) else {}
        _summary_timing = {}
        try:
            _summary_timing = _load_json(OUTPUT_ROOT / "timing_report.json")
        except Exception:
            _summary_timing = {}
        _summary_mapping = {}
        try:
            _summary_mapping = _load_json(OUTPUT_ROOT / "speaker_mapping.json")
        except Exception:
            _summary_mapping = {}

        _episode_summary = _episode_summary_mod.write_episode_review_summary(
            timing_report=_summary_timing,
            joint_output=_summary_joint,
            voice_map_file=_summary_voice_map,
            speaker_mapping=_summary_mapping,
            language=TARGET_LANGUAGE,
            output_path=_summary_root / "episode_review_summary.json",
            generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        )
        _summary_needs = _episode_summary.get("needs_review_count", 0) if isinstance(_episode_summary, dict) else 0
        print(
            f"[episode-review] segments={_episode_summary.get('total_segments') if isinstance(_episode_summary, dict) else 0} "
            f"needs_review={_summary_needs} "
            f"timing_overruns={_episode_summary.get('timing_overrun_count') if isinstance(_episode_summary, dict) else 0} "
            f"artifact={_summary_root / 'episode_review_summary.json'}",
            flush=True,
        )
    except Exception as _summary_exc:
        _episode_summary = None
        print(
            f"AUDIO_REALISM_WARNING: episode review summary skipped: {type(_summary_exc).__name__}: {_summary_exc}",
            flush=True,
        )

    restored_audio = STAGE_DIRS["restore"] / "dubbed_vocals_48k.wav"
    restore_signature = _derived_signature(
        restore_signature,
        "stage8_alignment_artifact",
        {"sha256": _artifact_content_signature([alignment_report, aligned_audio])},
    )
    _run_stage(
        "stage8_resample",
        run_id,
        restore_signature,
        [restored_audio],
        lambda: restore_audio(aligned_audio),
        progress=stage_progress,
    )

    mixed_audio = STAGE_DIRS["mix"] / "final_mix.wav"
    mix_signature = _derived_signature(
        mix_signature,
        "stage9_restore_artifact",
        {"sha256": _artifact_content_signature([restored_audio, alignment_report])},
    )
    _run_stage(
        "stage9_sidechain_mix",
        run_id,
        mix_signature,
        [mixed_audio],
        lambda: mix_audio(
            no_vocals,
            restored_audio,
            video_duration,
            original_vocals_path=vocals,
            speech_intervals=_original_speech_intervals(
                source_subtitles,
                video_duration,
                smoke_start_sec=subtitle_offset_sec,
            ),
            spoken_word_intervals=[
                {
                    "start": float(word["start"]),
                    "end": float(word["end"]),
                }
                for item in items
                for word in item.get("word_timestamps", [])
            ]
            or None,
        ),
        progress=stage_progress,
    )

    final_video = OUTPUT_ROOT / (
        "smoke_test_1min_dubbed.mp4"
        if RUN_MODE == 3
        else "preview_10min_dubbed.mp4"
        if RUN_MODE == 2
        else "final_dubbed.mp4"
    )
    final_srt = OUTPUT_ROOT / "translated_dub.srt"
    lipsync_report_path = OUTPUT_ROOT / "lipsync_report.json"
    aligned_by_index = {
        row["index"]: row for row in _load_json(alignment_report).get("lines", [])
    }
    lipsync_segments = []
    for item in items:
        aligned = aligned_by_index.get(item["index"])
        if aligned is None:
            raise RuntimeError(
                f"Alignment report is missing subtitle {item['index'] + 1}; "
                "cannot safely map lip-sync frames."
            )
        lipsync_segments.append(
            {
                "index": item["index"],
                "start": aligned["placed_start_seconds"],
                "end": aligned["placed_end_seconds"],
                "speaker_id": item.get("speaker_id"),
            }
        )
    render_signature = _derived_signature(
        mix_signature,
        "stage10_musetalk_visual_lipsync",
        {
            "enabled": ENABLE_VISUAL_LIPSYNC,
            "mux_stream_policy_version": 4,
            "audio_mapping": "1:a:0_only",
            "mix_artifact_sha256": _artifact_content_signature([mixed_audio, alignment_report]),
            "shortest_output": False,
            "backend": pipeline_config.LIPSYNC_ENGINE,
            "model_version": MUSE_TALK_VERSION,
            "model_source_commit": MUSE_TALK_COMMIT,
            "active_speaker_aperture_std_min": ACTIVE_SPEAKER_APERTURE_STD_MIN,
            "active_speaker_score_margin": ACTIVE_SPEAKER_SCORE_MARGIN,
            "gfpgan_model": str(GFPGAN_MODEL_PATH),
            "gfpgan_enabled": pipeline_config.ENABLE_GFPGAN_RESTORATION,
            "gfpgan_restore_weight": GFPGAN_RESTORE_WEIGHT,
            "face_ema_alpha": MUSE_TALK_FACE_EMA_ALPHA,
            "lower_face_mask_sigma": MUSE_TALK_LOWER_FACE_MASK_SIGMA,
            "speech_threshold_dbfs": MUSE_TALK_SPEECH_THRESHOLD_DBFS,
            "speech_padding_frames": MUSE_TALK_SPEECH_PADDING_FRAMES,
            "speech_fade_frames": MUSE_TALK_SPEECH_FADE_FRAMES,
            "subtitle_codec": "mov_text",
            "subtitle_track_version": 1,
            "audio_codec": "aac",
            "audio_bitrate": FINAL_AUDIO_BITRATE,
            "video_codec": "libx264",
            "video_crf": 18,
            "video_preset": "fast",
        },
    )
    temp_render_root = STAGE_DIRS["render"] / "final_render"
    temp_render_root.mkdir(parents=True, exist_ok=True)

    def _render_and_publish() -> Path:
        # Defer the heavy lip-sync dependency chain (MuseTalk / GFPGAN / DWPose /
        # mediapipe) until Stage 10 actually runs. Audio-only runs skip the whole
        # import and stay fast and lightweight.
        from stage10_lipsync import run as render_video  # lazy import

        _wait_for_musetalk_setup()
        free_gib = shutil.disk_usage("/kaggle/working").free / (1024 ** 3)
        if free_gib < 3.0:
            stale_paths = [
                OUTPUT_ROOT / "smoke_test_1min_dubbed.mp4",
                OUTPUT_ROOT / "preview_10min_dubbed.mp4",
                OUTPUT_ROOT / "final_dubbed.mp4",
                OUTPUT_ROOT / "lipsync_report.json",
                OUTPUT_ROOT / "translated_dub.srt",
            ]
            for stale in stale_paths:
                stale.unlink(missing_ok=True)
            free_gib = shutil.disk_usage("/kaggle/working").free / (1024 ** 3)
            if free_gib < 3.0:
                raise RuntimeError(
                    f"/kaggle/working has only {free_gib:.2f} GiB free before Stage 10; "
                    "remove stale working-directory artifacts."
                )
        rendered = render_video(
            video,
            mixed_audio,
            translated_srt,
            video_duration,
            dialogue_audio=aligned_audio,
            segments=lipsync_segments,
            output_root_override=temp_render_root,
        )
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        shutil.copy2(rendered, final_video)
        shutil.copy2(temp_render_root / "translated_dub.srt", final_srt)
        shutil.copy2(temp_render_root / "lipsync_report.json", lipsync_report_path)
        shutil.rmtree(temp_render_root, ignore_errors=True)
        return final_video

    _run_stage(
        "stage10_musetalk_visual_lipsync",
        run_id,
        render_signature,
        [final_video, final_srt, lipsync_report_path],
        _render_and_publish,
        progress=stage_progress,
    )
    stage_progress.close()

    expected_indices = [item["index"] for item in translated]
    aligned_rows = _load_json(alignment_report).get("lines", [])
    if [row.get("index") for row in aligned_rows] != expected_indices:
        raise RuntimeError("Alignment QA failed: one or more translated lines were not placed on the audio timeline.")
    if [row["index"] for row in tts_items] != expected_indices:
        raise RuntimeError("TTS QA failed: synthesized dialogue IDs do not cover every translated line.")
    final_subtitles = parse_srt(final_srt)
    if len(final_subtitles) != len(expected_indices):
        raise RuntimeError(
            f"Final subtitle QA failed: {len(final_subtitles)} lines for {len(expected_indices)} source lines."
        )
    final_duration = _probe_duration(final_video)
    if abs(final_duration - video_duration) > 2.0:
        raise RuntimeError(
            f"Final video duration {final_duration:.2f}s differs from input duration "
            f"{video_duration:.2f}s by more than 2 seconds."
        )
    lipsync_report = _load_json(lipsync_report_path)
    qa_report = OUTPUT_ROOT / "dubbing_qa.json"
    write_json(
        qa_report,
        {
            "status": "passed",
            "run_mode": RUN_MODE,
            "target_language": TARGET_LANGUAGE_NAME,
            "translation_draft_model": NLLB_TRANSLATION_MODEL,
            "translation_draft_revision": NLLB_TRANSLATION_REVISION,
            "translation_route": "direct_to_target_language",
            "translation_model": TRANSLATION_MODEL,
            "translation_model_revision": TRANSLATION_MODEL_REVISION,
            "tts_backend": TTS_BACKEND,
            "tts_provider": TTS_PROVIDER,
            "tts_language": TTS_LANGUAGE,
            "tts_device": TTS_DEVICE,
            "maya2_voice": MAYA2_VOICE,
            "veena_4bit": VEENA_4BIT,
            "parler_style_prompt": PARLER_STYLE_PROMPT,
            "tts_model": TTS_MODEL,
            "tts_model_revision": TTS_MODEL_REVISION,
            "tts_fallback_backend": TTS_FALLBACK_BACKEND,
            "tts_fallback_model": TTS_FALLBACK_MODEL,
            "tts_backends_used": sorted(
                {
                    row.get("tts_backend_used", TTS_BACKEND)
                    for row in tts_items
                }
            ),
            "tts_speech_qa_enabled": ENABLE_TTS_SPEECH_QA,
            "tts_speech_qa_model": TTS_ASR_MODEL,
            "tts_speech_qa_revision": TTS_ASR_REVISION,
            "tts_speech_qa_max_character_error_rate": TTS_ASR_MAX_CHAR_ERROR_RATE,
            "tts_speech_qa_near_miss_max_character_error_rate": TTS_ASR_NEAR_MISS_MAX_CHAR_ERROR_RATE,
            "voice_cloning": TTS_USES_VOICE_CLONING,
            "original_speech_suppression_db": ORIGINAL_SPEECH_SUPPRESSION_DB,
            "silero_vad_model": SILERO_VAD_MODEL_VERSION,
            "vocal_separation_model": VOCAL_SEPARATION_MODEL,
            "preview_10_min": PREVIEW_10_MIN and not RANDOM_SMOKE_TEST,
            "random_smoke_test": RANDOM_SMOKE_TEST,
            "smoke_start_seconds": (
                round(smoke_start_sec, 3) if smoke_start_sec is not None else None
            ),
            "source_dialogue_lines": len(items),
            "translated_lines": len(translated),
            "synthesized_lines": len(tts_items),
            "aligned_lines": len(aligned_rows),
            "final_subtitle_lines": len(final_subtitles),
            "final_video_duration_seconds": round(final_duration, 3),
            "visual_lip_sync": bool(lipsync_report.get("visual_lip_sync")),
            "visual_lip_sync_backend": lipsync_report.get("backend"),
            "visual_lip_sync_status": lipsync_report.get("model_execution_status"),
            "visual_lip_sync_frames_modified": lipsync_report.get("frames_modified", 0),
            "visual_lip_sync_face_detection_rate": lipsync_report.get(
                "face_detection_rate", 0.0
            ),
        },
    )

    try:
        _record_production_gate(run_id)
    except RuntimeError:
        raise
    except Exception as _gate_exc:
        print(
            f"AUDIO_REALISM_WARNING: production quality gate skipped: "
            f"{type(_gate_exc).__name__}: {_gate_exc}",
            flush=True,
        )

    try:
        from pipeline_ui import show_coverage as _show_coverage

        _cov_text = _show_coverage(
            [CHECKPOINT_ROOT / run_id],
            alignment_report_path=alignment_report,
            tts_manifest_path=tts_manifest,
        )
        global _LAST_COVERAGE_UI
        _LAST_COVERAGE_UI = _cov_text
        CONSOLE.print(_cov_text)
    except Exception:
        pass

    results = Table.grid(padding=(0, 2))
    results.add_column(style="bold green", no_wrap=True)
    results.add_column(overflow="fold")
    results.add_row("Dubbed video", Text(str(final_video)))
    results.add_row("Translated subtitles", Text(str(final_srt)))
    results.add_row("Coverage report", Text(str(qa_report)))
    results.add_row(
        f"{TARGET_LANGUAGE_NAME} TTS ({TTS_PROVIDER})",
        Text(TTS_MODEL),
    )
    results.add_row("Checkpoints", Text(str(checkpoint_root)))
    CONSOLE.print(Panel.fit(results, title="[bold green]Dubbing complete[/]", border_style="green"))


_LAST_COVERAGE_UI: str = ""


def _live_coverage_loop(
    stop_event,
    real_stdout,
    log_path: Path,
    interval: float = 10.0,
) -> None:
    """Periodically render live coverage UI to the real console while logs go to file."""
    last_text = ""
    while not stop_event.is_set():
        try:
            from pipeline_ui import show_coverage as _show_coverage

            roots = sorted(
                (p for p in CHECKPOINT_ROOT.iterdir() if p.is_dir()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            ) if CHECKPOINT_ROOT.is_dir() else []
            text = _show_coverage(roots[:1]) if roots else "Coverage report\n  Waiting for first stage..."
            if text != last_text:
                last_text = text
                try:
                    from IPython.display import clear_output

                    clear_output(wait=True)
                except Exception:
                    pass
                print(
                    f"{text}\n\n[Live log: {log_path}]",
                    file=real_stdout,
                    flush=True,
                )
        except Exception:
            pass
        stop_event.wait(interval)


def main() -> None:
    """Run the pipeline with all logs saved to a .log file; show live coverage UI."""
    global _LAST_COVERAGE_UI
    _LAST_COVERAGE_UI = ""
    import threading
    from datetime import datetime, timezone

    work_dir = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path.cwd()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = work_dir / f"pipeline_{stamp}.log"
    real_stdout = sys.stdout
    real_stderr = sys.stderr
    real_console_file = getattr(CONSOLE, "_file", None)
    run_error: BaseException | None = None
    stop_event = threading.Event()
    live_thread = threading.Thread(
        target=_live_coverage_loop,
        args=(stop_event, real_stdout, log_path, 10.0),
        daemon=True,
    )
    with open(log_path, "w", encoding="utf-8", errors="replace") as log_fh:
        sys.stdout = log_fh
        sys.stderr = log_fh
        try:
            CONSOLE._file = log_fh
        except Exception:
            pass
        live_thread.start()
        try:
            _main_impl()
        except BaseException as exc:
            run_error = exc
            log_fh.write(f"\n[pipeline] RUN ERROR: {type(exc).__name__}: {exc}\n")
        finally:
            stop_event.set()
            live_thread.join(timeout=2.0)
            sys.stdout = real_stdout
            sys.stderr = real_stderr
            try:
                CONSOLE._file = real_console_file
            except Exception:
                pass
    try:
        from IPython.display import clear_output

        clear_output(wait=True)
    except Exception:
        pass
    if _LAST_COVERAGE_UI:
        print(_LAST_COVERAGE_UI, file=real_stdout, flush=True)
    elif run_error is not None:
        print(
            f"Pipeline failed: {type(run_error).__name__}: {run_error}",
            file=real_stdout,
            flush=True,
        )
    print(f"Full log saved to: {log_path}", file=real_stdout, flush=True)
    if run_error is not None:
        raise run_error


if __name__ == "__main__":
    main()

