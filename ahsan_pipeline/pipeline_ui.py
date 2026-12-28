from __future__ import annotations

"""Unattended configuration preparation + read-only coverage display.

There is intentionally NO interactive UI in this module: the Kaggle cell
runs unattended from its top-of-cell settings, and this module only
prepares run_config.json and renders coverage (stage checkpoints and
dub-line stats) for display/logs.
"""

import json
import os
import signal
import shutil
import subprocess
from pathlib import Path
from typing import Iterable


VIDEO_SUFFIXES = {".mp4", ".mkv", ".mov"}
SUBTITLE_SUFFIXES = {".srt", ".vtt"}
STAGE_NAMES = (
    "Vocal separation",
    "Audio preparation",
    "Speaker diarization",
    "Character and voice profiles",
    "Translation",
    "Speech generation and QA",
    "Dialogue alignment",
    "Audio restoration",
    "Audio mixing",
    "Video rendering",
)


def scan_media_files(roots: Iterable[str | Path]) -> tuple[list[str], list[str]]:
    # Round-21 fix: prune heavyweight trees (.venv/site-packages/caches)
    # during the walk - rglob over /kaggle/working otherwise spends a
    # minute crawling the venv before the run can even start.
    _PRUNE_DIRS = {
        '.venv', 'venv', 'site-packages', '__pycache__', '.git',
        'node_modules', '.cache', '.npm', '.local',
    }
    videos: set[str] = set()
    subtitles: set[str] = set()
    for root in roots:
        directory = Path(root)
        if not directory.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(directory):
            dirnames[:] = [d for d in dirnames if d not in _PRUNE_DIRS]
            for filename in filenames:
                suffix = Path(filename).suffix.lower()
                full = str(Path(dirpath) / filename)
                if suffix in VIDEO_SUFFIXES:
                    videos.add(full)
                elif suffix in SUBTITLE_SUFFIXES:
                    subtitles.add(full)
    return sorted(videos, key=str.casefold), sorted(subtitles, key=str.casefold)


def detect_gpu_summary() -> str:
    try:
        import torch

        gpu_count = torch.cuda.device_count()
        if gpu_count:
            names = [
                torch.cuda.get_device_name(index).replace("Tesla ", "")
                for index in range(gpu_count)
            ]
            unique_names = list(dict.fromkeys(names))
            return f"{gpu_count}x {' / '.join(unique_names)} Active"
    except Exception as exc:
        print(f"WARNING: GPU summary unavailable: {type(exc).__name__}: {exc}", flush=True)
    return "GPU hardware detected at runtime"


def detect_checkpoint_status(
    roots: Iterable[str | Path],
) -> list[dict[str, str]]:
    checkpoints: dict[str, tuple[float, str]] = {}
    for root in roots:
        directory = Path(root)
        if not directory.exists():
            continue
        for path in directory.rglob("stage*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            stage = payload.get("stage")
            status = payload.get("status")
            if not isinstance(stage, str) or not stage.startswith("stage"):
                continue
            timestamp = path.stat().st_mtime
            if timestamp > checkpoints.get(stage, (0.0, ""))[0]:
                checkpoints[stage] = (
                    timestamp,
                    status if isinstance(status, str) else "",
                )

    return [
        {
            "stage": f"Stage {index:02d}",
            "name": name,
            "status": _checkpoint_badge(
                _find_stage_status(checkpoints, index)
            ),
        }
        for index, name in enumerate(STAGE_NAMES, 1)
    ]


def _find_stage_status(
    checkpoints: dict[str, tuple[float, str]], index: int
) -> str:
    prefix = f"stage{index}_"
    matching = [
        (timestamp, status)
        for stage, (timestamp, status) in checkpoints.items()
        if stage.startswith(prefix)
    ]
    return max(matching, default=(0.0, ""))[1]


def _checkpoint_badge(status: str) -> str:
    if status == "done":
        return "Completed"
    if status == "failed":
        return "Failed"
    return "Pending"


def coverage_report(
    checkpoint_roots: Iterable[str | Path],
    *,
    alignment_report_path: str | Path | None = None,
    tts_manifest_path: str | Path | None = None,
) -> dict:
    """Read-only coverage snapshot (stage checkpoints + dub-line coverage).

    Display only: never raises and never mutates anything. Missing or
    unreadable artifacts report as None/unknown so the coverage panel is
    safe to render at any point of a run.
    """
    stages = detect_checkpoint_status(checkpoint_roots)
    report: dict = {
        "stages": stages,
        "stages_completed": sum(
            1 for stage in stages if stage.get("status") == "Completed"
        ),
        "stages_failed": sum(
            1 for stage in stages if stage.get("status") == "Failed"
        ),
        "lines_total": None,
        "lines_clean": None,
        "lines_fallback_silence": None,
        "lines_silent": None,
        "dub_coverage_pct": None,
        "tts_lines": None,
        "tts_lines_with_audio": None,
    }
    try:
        path = Path(alignment_report_path) if alignment_report_path else None
        if path is not None and path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            lines = payload.get("lines") if isinstance(payload, dict) else payload
            if isinstance(lines, list):

                def _is_fallback(row: object) -> bool:
                    return isinstance(row, dict) and (
                        bool(row.get("fallback_used"))
                        or str(row.get("stretch_backend") or "")
                        == "per_line_fallback_silence"
                    )

                def _is_silent(row: object) -> bool:
                    return isinstance(row, dict) and bool(row.get("silent"))

                total = len(lines)
                fallback = sum(1 for row in lines if _is_fallback(row))
                silent = sum(1 for row in lines if _is_silent(row))
                clean = sum(
                    1
                    for row in lines
                    if not _is_fallback(row) and not _is_silent(row)
                )
                report["lines_total"] = total
                report["lines_fallback_silence"] = fallback
                report["lines_silent"] = silent
                report["lines_clean"] = clean
                report["dub_coverage_pct"] = (
                    round(100.0 * clean / total, 1) if total else None
                )
    except Exception:
        pass
    try:
        path = Path(tts_manifest_path) if tts_manifest_path else None
        if path is not None and path.is_file():
            payload = json.loads(path.read_text(encoding="utf-8"))
            rows = payload
            if isinstance(payload, dict):
                rows = (
                    payload.get("lines")
                    or payload.get("items")
                    or payload.get("rows")
                    or []
                )
            if isinstance(rows, list):

                def _has_audio(row: object) -> bool:
                    if not isinstance(row, dict):
                        return False
                    audio = str(row.get("tts_audio") or "")
                    if not audio:
                        return False
                    try:
                        candidate = Path(audio)
                        return candidate.is_file() and candidate.stat().st_size > 0
                    except OSError:
                        return False

                report["tts_lines"] = len(rows)
                report["tts_lines_with_audio"] = sum(
                    1 for row in rows if _has_audio(row)
                )
    except Exception:
        pass
    return report


def show_coverage(
    checkpoint_roots: Iterable[str | Path],
    *,
    alignment_report_path: str | Path | None = None,
    tts_manifest_path: str | Path | None = None,
) -> str:
    """Render :func:`coverage_report` as plain text for logs/displays."""
    report = coverage_report(
        checkpoint_roots,
        alignment_report_path=alignment_report_path,
        tts_manifest_path=tts_manifest_path,
    )
    lines = [
        "Coverage report",
        f"  Stages: {report['stages_completed']}/10 completed"
        + (
            f", {report['stages_failed']} failed"
            if report["stages_failed"]
            else ""
        ),
    ]
    for stage in report["stages"]:
        lines.append(f"    {stage['stage']} {stage['name']}: {stage['status']}")
    if report["lines_total"] is not None:
        lines.append(
            f"  Dub lines: {report['lines_total']} total, "
            f"{report['lines_clean']} clean, "
            f"{report['lines_fallback_silence']} fallback-silence, "
            f"{report['lines_silent']} silent "
            f"-> dub coverage {report['dub_coverage_pct']}%"
        )
    else:
        lines.append("  Dub lines: unknown (no readable alignment report)")
    if report["tts_lines"] is not None:
        lines.append(
            f"  TTS clips: {report['tts_lines_with_audio']}/{report['tts_lines']} with audio"
        )
    return "\n".join(lines)


def _pipeline_owned_scan_roots(output_dir: Path) -> list[Path]:
    """Roots the pipeline itself owns under the media scan roots.

    Staged inputs (symlinks/copies), preview clips and rendered outputs live
    under the work/output trees; automatic input detection must never treat
    them as user media, or a blank VIDEO_NAME becomes ambiguous after the
    first run (the persistent work root shares /kaggle/working with user
    files). Env roots point at the per-language subdir
    (.../ahsan_dub_work/hi), so the whole ahsan_* container is owned.
    """
    roots: list[Path] = []

    def _add(raw) -> None:
        try:
            candidate = Path(str(raw)).expanduser()
            resolved = candidate.resolve()
        except Exception:
            return
        for item in (resolved, candidate):
            if item not in roots:
                roots.append(item)
        if candidate.name.casefold() in {"hi", "ur"} and candidate.parent.name.casefold().startswith("ahsan_dub"):
            for item in (candidate.parent, candidate.parent.resolve()):
                if item not in roots:
                    roots.append(item)

    _add(output_dir)
    _add(os.environ.get("AHSAN_OUTPUT_ROOT", "") or "/kaggle/working/ahsan_dub")
    _add(os.environ.get("AHSAN_WORK_ROOT", "") or "/tmp/ahsan_dub_work")
    _add("/tmp/ahsan_dub_work")
    _add("/kaggle/working/ahsan_dub_work")
    return roots


def _start_from_stage_default_value() -> str:
    """Unattended-run default for start_from_stage, derived from the env var.

    The unattended runner always writes a full run_config.json; a blank
    default there would override a deliberate AHSAN_START_FROM_STAGE env
    setting (config.py gives run_config precedence). Returns "" (off) or
    the canonical stage key; unparseable env values pass through untouched
    so config.py raises the authoritative error at startup.
    """
    raw = str(os.environ.get("AHSAN_START_FROM_STAGE", "") or "").strip()
    if not raw:
        return ""
    try:
        import config as _pipeline_config

        number = _pipeline_config.normalize_start_from_stage(raw)
    except Exception:
        return raw
    return _pipeline_config.STAGE_ORDER[number - 1] if number else ""


def prepare_unattended_run_config(
    config_path: str | Path,
    *,
    video_name: str = "",
    subtitle_name: str = "",
    target_language: str = "ur",
    settings: dict | None = None,
    scan_roots: Iterable[str | Path] = (
        "/kaggle/input",
        "/kaggle/working",
    ),
) -> dict:
    destination = Path(config_path)
    if settings is not None:
        configuration = {}
    elif destination.is_file():
        try:
            configuration = json.loads(
                destination.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Invalid saved run configuration: {destination}"
            ) from exc
    else:
        configuration = {}

    videos, subtitles = scan_media_files(scan_roots)
    output_dir = Path(
        str(
            (settings or {}).get(
                "output_dir",
                configuration.get("output_dir", "/kaggle/working/ahsan_dub"),
            )
        )
    )

    _excluded_roots = _pipeline_owned_scan_roots(output_dir)

    def _is_pipeline_owned(path: Path) -> bool:
        # Check BOTH the literal path and the resolved path: a staged-input
        # symlink inside the work root resolves to the real user video, so
        # a resolved-only check would leak it back in as a duplicate.
        variants = []
        try:
            variants.append(path.resolve())
        except Exception:
            pass
        try:
            literal = path if path.is_absolute() else (Path.cwd() / path)
            variants.append(Path(os.path.normpath(str(literal))))
        except Exception:
            pass
        return any(
            variant == root or root in variant.parents
            for variant in variants
            for root in _excluded_roots
        )

    def usable_media(paths: list[str]) -> list[str]:
        usable = []
        for item in paths:
            path = Path(item)
            if "styles" in {part.casefold() for part in path.parts}:
                continue
            if _is_pipeline_owned(path):
                continue
            usable.append(item)
        return usable

    videos = usable_media(videos)
    subtitles = usable_media(subtitles)

    def usable_existing(path: str) -> bool:
        candidate = Path(path)
        if not candidate.is_file():
            return False
        if "styles" in {part.casefold() for part in candidate.parts}:
            return False
        return not _is_pipeline_owned(candidate)

    def match(paths: list[str], name: str) -> str | None:
        if not name:
            return None
        requested = Path(name).name.casefold()
        return next(
            (item for item in paths if Path(item).name.casefold() == requested),
            None,
        )

    saved_video = (
        ""
        if settings is not None
        else str(configuration.get("video_file", "")).strip()
    )
    if video_name:
        selected_video = match(videos, video_name)
        if selected_video is None:
            raise FileNotFoundError(
                f"Configured video was not found: {video_name}"
            )
    elif saved_video and usable_existing(saved_video):
        selected_video = saved_video
    else:
        candidates = videos
        if len(candidates) != 1:
            suggestion = (
                "Set VIDEO_NAME or upload exactly one video."
                if settings is not None
                else "Set VIDEO_NAME or save a run configuration."
            )
            raise ValueError(
                "Automatic run needs one unambiguous video. "
                + suggestion
                + f" Found {len(candidates)}: "
                + ", ".join(candidates[:10])
                + ". Set VIDEO_NAME to the exact file name."
            )
        selected_video = candidates[0]

    saved_subtitle = (
        ""
        if settings is not None
        else str(configuration.get("subtitle_file", "")).strip()
    )
    if subtitle_name:
        selected_subtitle = match(subtitles, subtitle_name) or ""
    elif saved_subtitle and usable_existing(saved_subtitle):
        selected_subtitle = saved_subtitle
    else:
        matching_subtitles = [
            path
            for path in subtitles
            if Path(path).stem.casefold()
            == Path(selected_video).stem.casefold()
        ]
        selected_subtitle = (
            matching_subtitles[0]
            if matching_subtitles
            else subtitles[0] if len(subtitles) == 1 else ""
        )

    defaults = {
        "video_file": selected_video,
        "subtitle_file": selected_subtitle,
        "auto_generate_subtitles": not bool(selected_subtitle),
        "output_dir": str(output_dir),
        "source_language": "auto",
        "target_language": target_language,
        "run_mode": "full",
        "start_time_sec": 0.0,
        "end_time_sec": 0.0,
        "start_from_stage": _start_from_stage_default_value(),
        "separator_model": "BS-RoFormer",
        "original_speech_attenuation_db": -24.0,
        "target_loudness_lufs": -16.0,
        "max_speakers": 12,
        "llm_model": "Qwen/Qwen2.5-7B-Instruct",
        "tts_backend": "auto",
        "silent_tts_retries": 5,
        "lipsync_engine": "MuseTalk 1.5 + GFPGAN",
        "gpu_mode": "Dual-GPU Parallel (cuda:0 + cuda:1)",
        "features": {
            "vocal_separation": True,
            "ghost_bleed_suppression": True,
            "background_sidechain_ducking": True,
            "continuous_room_tone": True,
            "audio_restoration": True,
            "speaker_diarization": True,
            "acoustic_character_profiling": True,
            "translation": True,
            "voice_cloning": True,
            "tts_speech_qa": True,
            "visual_lipsync": True,
            "active_speaker_gating": True,
        },
    }
    defaults.update(configuration)
    if settings is not None:
        defaults.update(settings)
    defaults["video_file"] = selected_video
    defaults["subtitle_file"] = selected_subtitle
    defaults["auto_generate_subtitles"] = not bool(selected_subtitle)
    defaults["run_mode"] = (
        str(settings.get("run_mode", "full"))
        if settings is not None
        else "full"
    )
    defaults["target_language"] = str(
        defaults.get("target_language", target_language)
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(defaults, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)
    return defaults


def stop_process(process: subprocess.Popen | None) -> None:
    if process is None or process.poll() is not None:
        return
    try:
        if os.name == "nt" or not getattr(
            process, "_ahsan_new_session", False
        ):
            process.terminate()
        else:
            os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "nt" or not getattr(
                process, "_ahsan_new_session", False
            ):
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            return
        process.wait()
