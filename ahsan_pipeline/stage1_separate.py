from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from tqdm.auto import tqdm

from config import (
    AUDIO_RATE,
    SEPARATION_CHUNK_MINUTES,
    SEPARATION_OVERLAP_SEC,
    STAGE_DIRS,
    USE_VOCAL_SEPARATION,
    VOCAL_SEPARATION_MODEL,
    VOCAL_SEPARATION_MODEL_DIR,
    ENABLE_ROOM_REVERB_MATCHING,
    ENABLE_BREATH_SYNTHESIS,
)
from utils_gpu import (
    ffmpeg,
    release_stage_resources,
    run_ffmpeg_with_progress,
    run_gpu_workers,
    safe_cuda_cleanup,
    sanitize_audio_array,
)
import audio_realism

from config import (

    DEREVERB_MODEL_CANDIDATES,

    ENABLE_DEREVERB_SUBTRACTION,

)


def _soundfile_frames(reader, audio_path: Path | None = None) -> int:
    """Return a SoundFile frame count across soundfile versions.

    Newer soundfile releases expose SoundFile.frames, while older releases
    expose only len(SoundFile). sf.info() is a final fallback for real files.
    """
    try:
        return int(reader.frames)
    except (AttributeError, TypeError):
        try:
            return int(len(reader))
        except (AttributeError, TypeError):
            if audio_path is None:
                raise
            return int(sf.info(str(audio_path)).frames)


def _mixture_consistent_instrumental(
    source: np.ndarray,
    vocals: np.ndarray,
) -> np.ndarray:
    source = sanitize_audio_array(source, channels=2)
    vocals = sanitize_audio_array(vocals, channels=2)
    if source.shape != vocals.shape:
        print(
            "WARNING: Vocal-separation output length differs from source; "
            "trimming or zero-padding the vocal stem.",
            flush=True,
        )
        aligned = np.zeros_like(source, dtype=np.float32)
        copied = min(len(source), len(vocals))
        aligned[:copied] = vocals[:copied]
        vocals = aligned
    return source - vocals


def _validate_stereo_audio_file(path: Path, expected_rate: int) -> None:
    if not path.is_file() or path.stat().st_size <= 1024:
        raise RuntimeError(f"Audio stage produced an empty or missing WAV file: {path}")
    audio, sample_rate = sf.read(str(path), dtype="float32", always_2d=True)
    if sample_rate != expected_rate or audio.shape[1] != 2 or audio.shape[0] == 0:
        raise RuntimeError(
            f"Invalid stereo audio output {path}: rate={sample_rate}, shape={audio.shape}."
        )
    if not np.isfinite(audio).all():
        raise RuntimeError(f"Audio output contains non-finite samples: {path}")


def _temporary_wav_path(path: Path, suffix: str = "tmp") -> Path:
    """Return a process-unique temporary WAV path beside the destination."""
    return path.with_name(f"{path.name}.{os.getpid()}.{suffix}")


def _match_frame_count(audio: np.ndarray, frame_count: int) -> np.ndarray:
    """Pad/trim a stereo array to an exact frame count without non-finite values."""
    frames = max(1, int(frame_count))
    samples = sanitize_audio_array(audio, channels=2)
    if len(samples) < frames:
        samples = np.pad(
            samples,
            ((0, frames - len(samples)), (0, 0)),
            mode="constant",
        )
    elif len(samples) > frames:
        samples = samples[:frames]
    return np.ascontiguousarray(samples, dtype=np.float32)


def _atomic_write_pcm16(path: Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write a finite stereo PCM_16 WAV atomically so workers never see a partial file."""
    samples = np.clip(
        sanitize_audio_array(audio, channels=2), -0.999, 0.999
    ).astype(np.float32, copy=False)
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = _temporary_wav_path(destination)
    temporary.unlink(missing_ok=True)
    try:
        with sf.SoundFile(
            str(temporary),
            mode="w",
            samplerate=int(sample_rate),
            channels=2,
            subtype="PCM_16",
            format="WAV",
        ) as writer:
            if not len(samples):
                writer.write(np.zeros((1, 2), dtype=np.float32))
            else:
                for start in range(0, len(samples), 131_072):
                    writer.write(samples[start : start + 131_072])
        os.replace(str(temporary), str(destination))
    finally:
        temporary.unlink(missing_ok=True)


def _wav_probe(
    path: Path,
    expected_frames: int | None = None,
    expected_rate: int = AUDIO_RATE,
) -> tuple[bool, dict]:
    """Validate WAV metadata, size, exact length, and a readable tail frame."""
    wav_path = Path(path)
    try:
        if not wav_path.is_file():
            return False, {"reason": "missing", "path": str(wav_path)}
        size = int(wav_path.stat().st_size)
        if size <= 1024:
            return False, {"reason": "too_small", "size": size, "path": str(wav_path)}
        info = sf.info(str(wav_path))
        rate = int(info.samplerate)
        channels = int(info.channels)
        frames = int(info.frames)
        detail = {
            "path": str(wav_path),
            "size": size,
            "sample_rate": rate,
            "channels": channels,
            "frames": frames,
            "duration_seconds": round(frames / max(1, rate), 3),
        }
        if rate != int(expected_rate):
            return False, {**detail, "reason": "sample_rate_mismatch"}
        if channels != 2:
            return False, {**detail, "reason": "channel_mismatch"}
        if frames <= 0:
            return False, {**detail, "reason": "empty"}
        if expected_frames is not None and frames != int(expected_frames):
            return False, {
                **detail,
                "reason": "frame_count_mismatch",
                "expected_frames": int(expected_frames),
            }
        # A WAV header can claim frames that are not present in a truncated file.
        minimum_size = 44 + frames * channels * 2
        if size + 1024 < minimum_size:
            return False, {
                **detail,
                "reason": "truncated_wav",
                "minimum_expected_size": minimum_size,
            }
        with sf.SoundFile(str(wav_path), mode="r") as reader:
            reader.seek(max(0, frames - 1))
            tail = reader.read(1, dtype="float32", always_2d=True)
        if len(tail) != 1 or not np.isfinite(tail).all():
            return False, {**detail, "reason": "unreadable_or_nonfinite_tail"}
        return True, {**detail, "reason": "ok"}
    except Exception as exc:
        return False, {
            "reason": f"{type(exc).__name__}: {exc}",
            "path": str(wav_path),
        }


def _write_source_chunk(
    source_path: Path,
    chunk_path: Path,
    start_frame: int,
    end_frame: int,
    sample_rate: int,
) -> None:
    """Stream one source-audio slice into an atomically replaced chunk WAV."""
    expected_frames = max(1, int(end_frame) - int(start_frame))
    destination = Path(chunk_path)
    temporary = _temporary_wav_path(destination)
    temporary.unlink(missing_ok=True)
    try:
        with sf.SoundFile(str(source_path), mode="r") as source:
            if int(source.samplerate) != int(sample_rate) or int(source.channels) != 2:
                raise RuntimeError(
                    f"Source audio is {source.samplerate} Hz / {source.channels} ch; "
                    f"expected {sample_rate} Hz / 2 ch."
                )
            source.seek(max(0, int(start_frame)))
            remaining = expected_frames
            with sf.SoundFile(
                str(temporary),
                mode="w",
                samplerate=int(sample_rate),
                channels=2,
                subtype="PCM_16",
                format="WAV",
            ) as writer:
                while remaining > 0:
                    block = source.read(
                        min(131_072, remaining), dtype="float32", always_2d=True
                    )
                    if not len(block):
                        writer.write(np.zeros((remaining, 2), dtype=np.float32))
                        remaining = 0
                        break
                    writer.write(sanitize_audio_array(block, channels=2))
                    remaining -= len(block)
        os.replace(str(temporary), str(destination))
    finally:
        temporary.unlink(missing_ok=True)


def _write_silence_chunk(path: Path, frame_count: int, sample_rate: int) -> None:
    """Write an exact-length finite stereo silence WAV atomically."""
    frames = max(1, int(frame_count))
    destination = Path(path)
    temporary = _temporary_wav_path(destination)
    temporary.unlink(missing_ok=True)
    try:
        with sf.SoundFile(
            str(temporary),
            mode="w",
            samplerate=int(sample_rate),
            channels=2,
            subtype="PCM_16",
            format="WAV",
        ) as writer:
            remaining = frames
            while remaining > 0:
                count = min(131_072, remaining)
                writer.write(np.zeros((count, 2), dtype=np.float32))
                remaining -= count
        os.replace(str(temporary), str(destination))
    finally:
        temporary.unlink(missing_ok=True)


def _ensure_chunk_wav(
    source_path: Path,
    chunk_path: Path,
    start_frame: int,
    end_frame: int,
    sample_rate: int,
    *,
    force_rewrite: bool = False,
) -> dict:
    """Validate/repair a separation chunk; final fallback is finite timed silence."""
    expected_frames = max(1, int(end_frame) - int(start_frame))
    report = {
        "path": str(chunk_path),
        "start_frame": int(start_frame),
        "end_frame": int(end_frame),
        "expected_frames": expected_frames,
        "attempts": [],
        "fallback_used": False,
    }
    if force_rewrite:
        try:
            _write_source_chunk(
                source_path, chunk_path, start_frame, end_frame, sample_rate
            )
            report["attempts"].append("forced_rewrite_from_source")
        except Exception as exc:
            report["attempts"].append(
                f"forced_rewrite_failed:{type(exc).__name__}:{exc}"
            )
    for attempt in range(3):
        valid, detail = _wav_probe(chunk_path, expected_frames, sample_rate)
        if valid:
            report.update(detail)
            report["valid"] = True
            return report
        report["attempts"].append({"attempt": attempt, "probe": detail})
        try:
            _write_source_chunk(
                source_path, chunk_path, start_frame, end_frame, sample_rate
            )
            report["attempts"].append("rewritten_from_source")
        except Exception as exc:
            report["attempts"].append(
                f"source_rewrite_failed:{type(exc).__name__}:{exc}"
            )
        time.sleep(0.2 * (attempt + 1))
    try:
        _write_silence_chunk(chunk_path, expected_frames, sample_rate)
        valid, detail = _wav_probe(chunk_path, expected_frames, sample_rate)
        if not valid:
            raise RuntimeError(f"silence chunk failed validation: {detail}")
        report.update(detail)
        report["valid"] = True
        report["fallback_used"] = True
        report["warning"] = "finite_silence_chunk_after_unreadable_wav"
        print(
            f"WARNING: Could not repair separation chunk {chunk_path}; "
            "using finite timed silence for this chunk.",
            flush=True,
        )
        audio_realism.bump("mix_fallbacks")
        audio_realism.warn(
            f"Stage 1 chunk fallback used for {chunk_path}: "
            f"{report['warning']}"
        )
        return report
    except Exception as exc:
        raise RuntimeError(
            f"Could not prepare a readable separation chunk {chunk_path}: "
            f"{type(exc).__name__}: {exc}; attempts={report['attempts']}"
        ) from exc


def _read_source_slice(
    source_path: Path,
    start_frame: int,
    end_frame: int,
    sample_rate: int,
) -> np.ndarray:
    """Read a source slice for worker-side recovery; pad short input with silence."""
    expected_frames = max(1, int(end_frame) - int(start_frame))
    blocks = []
    with sf.SoundFile(str(source_path), mode="r") as source:
        if int(source.samplerate) != int(sample_rate):
            raise RuntimeError(
                f"Source audio rate {source.samplerate} != {sample_rate}."
            )
        source.seek(max(0, int(start_frame)))
        remaining = expected_frames
        while remaining > 0:
            block = source.read(
                min(131_072, remaining), dtype="float32", always_2d=True
            )
            if not len(block):
                break
            blocks.append(sanitize_audio_array(block, channels=2))
            remaining -= len(block)
    audio = (
        np.concatenate(blocks, axis=0)
        if blocks
        else np.zeros((expected_frames, 2), dtype=np.float32)
    )
    return _match_frame_count(audio, expected_frames)


def _read_chunk_audio_with_recovery(
    chunk_path: str,
    source_audio_path: str,
    start_frame: int,
    end_frame: int,
) -> tuple[np.ndarray, str]:
    """Retry a chunk read, reconstruct from source, then use finite silence."""
    try:
        expected_frames = max(1, int(end_frame) - int(start_frame))
    except Exception:
        expected_frames = 0
    if expected_frames <= 0:
        try:
            expected_frames = max(1, int(sf.info(str(chunk_path)).frames))
        except Exception:
            expected_frames = AUDIO_RATE
    last_error = "unknown read error"
    for attempt in range(6):
        try:
            audio, rate = sf.read(
                str(chunk_path), dtype="float32", always_2d=True
            )
            if int(rate) != AUDIO_RATE:
                raise RuntimeError(f"Expected {AUDIO_RATE} Hz chunk, got {rate} Hz.")
            audio = _match_frame_count(audio, expected_frames)
            if not np.isfinite(audio).all():
                raise RuntimeError("chunk contains non-finite samples")
            return audio, ""
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            print(
                f"WARNING: Separation chunk read failed for {chunk_path} "
                f"(attempt {attempt + 1}/6): {last_error}",
                flush=True,
            )
            time.sleep(min(2.0, 0.25 * (attempt + 1)))
    try:
        audio = _read_source_slice(
            Path(source_audio_path), start_frame, end_frame, AUDIO_RATE
        )
        _atomic_write_pcm16(Path(chunk_path), audio, AUDIO_RATE)
        print(
            f"WARNING: Reconstructed unreadable separation chunk {chunk_path} "
            "from the source WAV inside the GPU worker.",
            flush=True,
        )
        audio_realism.bump("mix_fallbacks")
        return audio, "reconstructed_from_source"
    except Exception as exc:
        print(
            f"WARNING: Could not reconstruct separation chunk {chunk_path} "
            f"({type(exc).__name__}: {exc}); using finite timed silence.",
            flush=True,
        )
    audio = np.zeros((expected_frames, 2), dtype=np.float32)
    try:
        _atomic_write_pcm16(Path(chunk_path), audio, AUDIO_RATE)
    except Exception:
        pass
    audio_realism.bump("mix_fallbacks")
    return audio, "finite_silence"


def _write_stem_pair(
    chunk_path: Path,
    output_root: Path,
    vocals: np.ndarray,
    instrumental: np.ndarray,
    sample_rate: int,
    expected_frames: int,
) -> None:
    """Write exact-length, finite, atomically replaced vocals/instrumental stems."""
    output_dir = Path(output_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    base = Path(chunk_path).stem
    vocals = _match_frame_count(vocals, expected_frames)
    instrumental = _match_frame_count(instrumental, expected_frames)
    _atomic_write_pcm16(
        output_dir / f"{base}_vocals.wav", vocals, sample_rate
    )
    _atomic_write_pcm16(
        output_dir / f"{base}_instrumental.wav", instrumental, sample_rate
    )


def _stem_pair_is_valid(
    chunk_path: Path,
    output_root: Path,
    expected_frames: int,
    sample_rate: int,
) -> tuple[bool, dict]:
    details = {}
    base = Path(chunk_path).stem
    for stem_name in ("vocals", "instrumental"):
        stem_path = Path(output_root) / f"{base}_{stem_name}.wav"
        valid, detail = _wav_probe(stem_path, expected_frames, sample_rate)
        details[stem_name] = detail
        if not valid:
            return False, details
    return True, details


def _ensure_stem_pair(
    source_path: Path,
    chunk_path: Path,
    output_root: Path,
    start_frame: int,
    end_frame: int,
    sample_rate: int,
) -> dict:
    """Repair missing/corrupt stem outputs with source-backed finite audio."""
    expected_frames = max(1, int(end_frame) - int(start_frame))
    valid, details = _stem_pair_is_valid(
        chunk_path, output_root, expected_frames, sample_rate
    )
    if valid:
        return {"path": str(chunk_path), "fallback_used": False, "details": details}
    try:
        audio = _read_source_slice(
            source_path, start_frame, end_frame, sample_rate
        )
        source = "source_audio"
    except Exception as exc:
        audio = np.zeros((expected_frames, 2), dtype=np.float32)
        source = f"finite_silence:{type(exc).__name__}:{exc}"
    _write_stem_pair(
        chunk_path,
        output_root,
        np.zeros_like(audio, dtype=np.float32),
        audio,
        sample_rate,
        expected_frames,
    )
    valid, final_details = _stem_pair_is_valid(
        chunk_path, output_root, expected_frames, sample_rate
    )
    report = {
        "path": str(chunk_path),
        "fallback_used": True,
        "source": source,
        "initial_details": details,
        "final_details": final_details,
        "valid": valid,
    }
    print(
        f"WARNING: Repaired missing/corrupt separation stems for {chunk_path} "
        f"using {source}; continuing.",
        flush=True,
    )
    audio_realism.bump("mix_fallbacks")
    return report


def _write_stream_copy(
    source_path: Path,
    destination: Path,
    frame_count: int,
    sample_rate: int,
) -> None:
    """Copy source audio to a full-length fallback stem without loading it all."""
    frames = max(1, int(frame_count))
    output = Path(destination)
    temporary = _temporary_wav_path(output)
    temporary.unlink(missing_ok=True)
    try:
        with sf.SoundFile(str(source_path), mode="r") as source, sf.SoundFile(
            str(temporary),
            mode="w",
            samplerate=int(sample_rate),
            channels=2,
            subtype="PCM_16",
            format="WAV",
        ) as writer:
            remaining = frames
            while remaining > 0:
                block = source.read(
                    min(131_072, remaining), dtype="float32", always_2d=True
                )
                if not len(block):
                    writer.write(np.zeros((remaining, 2), dtype=np.float32))
                    remaining = 0
                    break
                writer.write(sanitize_audio_array(block, channels=2))
                remaining -= len(block)
        os.replace(str(temporary), str(output))
    finally:
        temporary.unlink(missing_ok=True)


def _write_full_length_fallback_stems(
    source_path: Path,
    vocals_path: Path,
    no_vocals_path: Path,
    frame_count: int,
    sample_rate: int,
) -> None:
    """Last-resort Stage 1 outputs: silent vocals, source audio as background."""
    try:
        _write_stream_copy(source_path, no_vocals_path, frame_count, sample_rate)
    except Exception as exc:
        print(
            f"WARNING: Could not copy source audio into fallback background: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        _write_silence_chunk(no_vocals_path, frame_count, sample_rate)
    _write_silence_chunk(vocals_path, frame_count, sample_rate)


def _roformer_worker(
    gpu_id: str,
    chunk_path: str,
    output_root: str,
    model_dir: str,
    model_name: str,
    source_audio_path: str = "",
    start_frame: int = 0,
    end_frame: int = 0,
) -> None:
    """Separate one chunk; any read/model failure produces finite fallback stems."""
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    separator = None
    torch_module = None
    audio = None
    try:
        import torch

        torch_module = torch
        from audio_separator.separator import Separator

        try:
            cuda_available = bool(torch.cuda.is_available())
        except Exception as exc:
            raise RuntimeError(
                f"Vocal-separation worker CUDA check failed on GPU {gpu_id}: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        if not cuda_available:
            raise RuntimeError(
                f"Vocal-separation worker could not access GPU {gpu_id}."
            )
        try:
            torch.cuda.set_device(0)
        except Exception as exc:
            raise RuntimeError(
                f"Could not select GPU {gpu_id}: {type(exc).__name__}: {exc}"
            ) from exc

        separator = Separator(
            model_file_dir=model_dir,
            output_dir=output_root,
            output_format="WAV",
            normalization_threshold=1.0,
            sample_rate=AUDIO_RATE,
            use_native_fp16=True,
        )
        separator.load_model(model_filename=model_name)
        audio, fallback_kind = _read_chunk_audio_with_recovery(
            chunk_path,
            source_audio_path,
            int(start_frame),
            int(end_frame),
        )
        expected_frames = len(audio)
        if fallback_kind == "finite_silence":
            _write_stem_pair(
                Path(chunk_path),
                Path(output_root),
                np.zeros_like(audio, dtype=np.float32),
                audio,
                AUDIO_RATE,
                expected_frames,
            )
            print(
                f"WARNING: GPU {gpu_id} wrote finite silence stems for unreadable "
                f"chunk {chunk_path}; the episode continues.",
                flush=True,
            )
            return
        try:
            stems = separator.separate_numpy(audio, sample_rate=AUDIO_RATE)
            vocals = sanitize_audio_array(stems["Vocals"], channels=2)
            vocals = _match_frame_count(vocals, expected_frames)
        except Exception as exc:
            print(
                f"WARNING: {model_name} separation failed for {chunk_path} "
                f"({type(exc).__name__}: {exc}); using source-backed "
                "instrumental fallback.",
                flush=True,
            )
            vocals = np.zeros_like(audio, dtype=np.float32)
            fallback_kind = fallback_kind or "separation_fallback"
        instrumental = _mixture_consistent_instrumental(audio, vocals)
        instrumental = _match_frame_count(instrumental, expected_frames)
        if (
            not np.isfinite(vocals).all()
            or not np.isfinite(instrumental).all()
            or len(vocals) != expected_frames
            or len(instrumental) != expected_frames
        ):
            print(
                f"WARNING: {model_name} returned invalid stems for {chunk_path}; "
                "using source-backed instrumental fallback.",
                flush=True,
            )
            vocals = np.zeros_like(audio, dtype=np.float32)
            instrumental = audio
            fallback_kind = fallback_kind or "invalid_stems_fallback"
        _write_stem_pair(
            Path(chunk_path),
            Path(output_root),
            vocals,
            instrumental,
            AUDIO_RATE,
            expected_frames,
        )
        if fallback_kind:
            print(
                f"WARNING: GPU {gpu_id} completed {chunk_path} with fallback "
                f"{fallback_kind}; audio remains finite and frame-exact.",
                flush=True,
            )
    except Exception as exc:
        print(
            f"WARNING: Vocal-separation worker on GPU {gpu_id} failed for "
            f"{chunk_path} ({type(exc).__name__}: {exc}); writing finite "
            "fallback stems and continuing.",
            flush=True,
        )
        try:
            if audio is None:
                audio, _ = _read_chunk_audio_with_recovery(
                    chunk_path,
                    source_audio_path,
                    int(start_frame),
                    int(end_frame),
                )
            _write_stem_pair(
                Path(chunk_path),
                Path(output_root),
                np.zeros_like(audio, dtype=np.float32),
                audio,
                AUDIO_RATE,
                len(audio),
            )
        except Exception as fallback_exc:
            print(
                f"WARNING: Worker fallback stems could not be written normally: "
                f"{type(fallback_exc).__name__}: {fallback_exc}",
                flush=True,
            )
            try:
                expected_frames = max(1, int(end_frame) - int(start_frame))
            except Exception:
                expected_frames = AUDIO_RATE
            silence = np.zeros((expected_frames, 2), dtype=np.float32)
            _write_stem_pair(
                Path(chunk_path),
                Path(output_root),
                silence,
                silence,
                AUDIO_RATE,
                expected_frames,
            )
    finally:
        try:
            if separator is not None:
                del separator
        except Exception:
            pass
        try:
            import gc

            gc.collect()
            if torch_module is not None:
                safe_cuda_cleanup(
                    torch_module, label=" [stage1 separation worker]"
                )
        except Exception:
            pass


def _crossfade_join(left: np.ndarray, right: np.ndarray, overlap_samples: int) -> np.ndarray:
    left = sanitize_audio_array(left, channels=2)
    right = sanitize_audio_array(right, channels=2)
    overlap_samples = min(overlap_samples, len(left), len(right))
    if overlap_samples < 1:
        return np.concatenate((left, right), axis=0)
    fade = np.linspace(0.0, 1.0, overlap_samples, dtype=np.float32)[:, None]
    middle = left[-overlap_samples:] * (1.0 - fade) + right[:overlap_samples] * fade
    return np.concatenate((left[:-overlap_samples], middle, right[overlap_samples:]), axis=0)


def _separation_chunk_bounds(
    total_frames: int,
    sample_rate: int,
    chunk_minutes: float,
    overlap_seconds: float,
) -> list[tuple[int, int]]:
    if total_frames <= 0 or sample_rate <= 0:
        raise ValueError("Separation requires a positive duration and sample rate.")
    if not 0.1 <= chunk_minutes <= 60:
        raise ValueError("Separation chunk size must be between 0.1 and 60 minutes.")
    if overlap_seconds <= 0:
        raise ValueError("Separation chunk overlap must be positive.")
    chunk_frames = max(1, int(round(chunk_minutes * 60 * sample_rate)))
    overlap_frames = max(1, int(round(overlap_seconds * sample_rate)))
    bounds = []
    core_start = 0
    while core_start < total_frames:
        core_end = min(total_frames, core_start + chunk_frames)
        read_start = max(0, core_start - overlap_frames)
        read_end = min(total_frames, core_end + overlap_frames)
        bounds.append((read_start, read_end))
        core_start = core_end
    return bounds


def _combine_separated_chunks(
    chunk_paths: list[Path],
    bounds: list[tuple[int, int]],
    output_root: Path,
    output_paths: tuple[Path, Path],
    sample_rate: int,
    total_frames: int,
) -> None:
    if len(chunk_paths) != len(bounds) or not chunk_paths:
        raise ValueError("Separation chunk paths and bounds must be non-empty and match.")

    stem_names = ("vocals", "instrumental")
    for stem_index, stem_name in enumerate(stem_names):
        destination = output_paths[stem_index]
        temporary = destination.with_suffix(".streaming.wav")
        previous_tail = None
        written_frames = 0
        with sf.SoundFile(
            str(temporary),
            mode="w",
            samplerate=sample_rate,
            channels=2,
            subtype="PCM_16",
            format="WAV",
        ) as writer:
            for index, (chunk_path, (chunk_start, chunk_end)) in enumerate(
                zip(chunk_paths, bounds)
            ):
                stem_path = output_root / f"{chunk_path.stem}_{stem_name}.wav"
                if not stem_path.is_file() or stem_path.stat().st_size <= 44:
                    raise RuntimeError(f"Separation stem is missing or empty: {stem_path}")
                with sf.SoundFile(str(stem_path), mode="r") as reader:
                    frame_count = _soundfile_frames(reader, stem_path)
                    if reader.samplerate != sample_rate or reader.channels != 2:
                        raise RuntimeError(
                            f"Separation stem has invalid format: {stem_path}"
                        )
                    if frame_count != chunk_end - chunk_start:
                        raise RuntimeError(
                            f"Separation stem length does not match its input chunk: "
                            f"{stem_path}"
                        )

                    overlap_previous = (
                        max(0, bounds[index - 1][1] - chunk_start)
                        if index
                        else 0
                    )
                    overlap_next = (
                        max(0, chunk_end - bounds[index + 1][0])
                        if index + 1 < len(bounds)
                        else 0
                    )
                    if overlap_previous > frame_count or overlap_next > frame_count:
                        raise RuntimeError(
                            f"Invalid overlap geometry for separation chunk {index}."
                        )
                    if previous_tail is not None:
                        if len(previous_tail) != overlap_previous:
                            raise RuntimeError(
                                "Adjacent separation chunks have inconsistent overlap."
                            )
                        current_head = reader.read(
                            overlap_previous,
                            dtype="float32",
                            always_2d=True,
                        )
                        if len(current_head) != overlap_previous:
                            raise RuntimeError(
                                f"Could not read the overlap for separation chunk {index}."
                            )
                        fade = np.linspace(
                            0.0,
                            1.0,
                            overlap_previous,
                            dtype=np.float32,
                        )[:, None]
                        blended = (
                            previous_tail * (1.0 - fade)
                            + current_head * fade
                        )
                        writer.write(sanitize_audio_array(blended, channels=2))
                        written_frames += overlap_previous

                    middle_start = overlap_previous
                    middle_end = frame_count - overlap_next
                    reader.seek(middle_start)
                    remaining = max(0, middle_end - middle_start)
                    while remaining:
                        block = reader.read(
                            min(131_072, remaining),
                            dtype="float32",
                            always_2d=True,
                        )
                        if not len(block):
                            raise RuntimeError(
                                f"Unexpected end of separation stem: {stem_path}"
                            )
                        writer.write(sanitize_audio_array(block, channels=2))
                        written_frames += len(block)
                        remaining -= len(block)

                    if overlap_next:
                        reader.seek(frame_count - overlap_next)
                        previous_tail = reader.read(
                            overlap_next,
                            dtype="float32",
                            always_2d=True,
                        )
                        if len(previous_tail) != overlap_next:
                            raise RuntimeError(
                                f"Could not read the trailing overlap: {stem_path}"
                            )
                    else:
                        previous_tail = None
        if written_frames != total_frames:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(
                f"Reconstructed {stem_name} has {written_frames} frames; "
                f"expected {total_frames}."
            )
        temporary.replace(destination)


def _limit_audio_peak(path: Path, ceiling: float = 0.98) -> None:
    with sf.SoundFile(str(path), mode="r") as reader:
        peak = 0.0
        while True:
            block = reader.read(131_072, dtype="float32", always_2d=True)
            if not len(block):
                break
            peak = max(peak, float(np.max(np.abs(block))))
        if peak <= ceiling:
            return
        samplerate = reader.samplerate
        channels = reader.channels
        gain = ceiling / peak

    temporary = path.with_suffix(".limited.wav")
    with (
        sf.SoundFile(str(path), mode="r") as reader,
        sf.SoundFile(
            str(temporary),
            mode="w",
            samplerate=samplerate,
            channels=channels,
            subtype="PCM_16",
            format="WAV",
        ) as writer,
    ):
        while True:
            block = reader.read(131_072, dtype="float32", always_2d=True)
            if not len(block):
                break
            writer.write(sanitize_audio_array(block * gain, channels=channels))
    temporary.replace(path)


def _find_dereverb_model() -> Path | None:
    """Locate UVR-DeEcho-DeReverb.pth in the known model caches, if present."""
    search_roots = []
    for env_key in ("AUDIO_SEPARATOR_MODEL_DIR", "AHSAN_DEREVERB_MODEL_DIR"):
        value = os.environ.get(env_key)
        if value:
            search_roots.append(Path(value))
    search_roots.extend((Path("/tmp/models"), Path("/tmp/ai_cache")))
    for root in search_roots:
        for name in DEREVERB_MODEL_CANDIDATES:
            try:
                candidate = root / name
                if candidate.is_file() and candidate.stat().st_size > 1024:
                    return candidate
                for nested in root.rglob(name):
                    if nested.is_file() and nested.stat().st_size > 1024:
                        return nested
            except OSError:
                continue
    return None


def _run_dereverb_model(model_path: Path, vocals_path: Path, output_dir: Path) -> Path | None:
    """Run the secondary de-reverb pass; returns the dry-vocal WAV or None."""
    try:
        from audio_separator.separator import Separator
    except Exception as exc:
        print(
            f"WARNING: audio-separator unavailable for de-reverb "
            f"({type(exc).__name__}: {exc}); keeping primary stems.",
            flush=True,
        )
        return None
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        separator = Separator(output_dir=str(output_dir))
        separator.load_model(
            model_filename=model_path.name, model_file_dir=str(model_path.parent)
        )
        generated = separator.separate(str(vocals_path))
        candidates = [Path(item) for item in (generated or []) if item]
        if not candidates:
            return None
        preferred = [
            item
            for item in candidates
            if any(tag in item.name.lower() for tag in ("vocal", "dry", "dried"))
        ]
        chosen = preferred[0] if preferred else candidates[0]
        if chosen.is_file() and chosen.stat().st_size > 1024:
            return chosen
        return None
    except Exception as exc:
        print(
            f"WARNING: De-reverb model run failed "
            f"({type(exc).__name__}: {exc}); keeping primary stems.",
            flush=True,
        )
        return None


def _cascaded_dereverb_subtraction(
    source_mix_path: Path,
    vocals_path: Path,
    no_vocals_path: Path,
    sample_rate: int,
) -> bool:
    """Studio upgrade (cycle 2, stage 1): phase-accurate dry-vocal reconstruction.

    dry = de-reverb(raw vocals); background = clamp(mix - dry) so natural room
    ambience stays in the background bed instead of a hollow echo. Enforces
    finiteness, sample-length alignment and [-0.999, 0.999] peak clamping.
    Any failure returns False and leaves the primary stems untouched.
    """
    if not source_mix_path.is_file():
        return False
    model_path = _find_dereverb_model()
    if model_path is None:
        print(
            "De-reverb subtraction: model UVR-DeEcho-DeReverb.pth not found in "
            "model caches; keeping primary separation stems.",
            flush=True,
        )
        return False
    stage_dir = vocals_path.parent
    dry_path = _run_dereverb_model(model_path, vocals_path, stage_dir / "dereverb_out")
    if dry_path is None or not dry_path.is_file():
        return False
    try:
        mix, mix_rate = sf.read(str(source_mix_path), dtype="float32", always_2d=True)
        dry, dry_rate = sf.read(str(dry_path), dtype="float32", always_2d=True)
        vocals, vocals_rate = sf.read(str(vocals_path), dtype="float32", always_2d=True)
        if mix_rate != sample_rate or dry_rate != sample_rate or vocals_rate != sample_rate:
            raise RuntimeError("sample-rate mismatch in de-reverb inputs")
        if mix.ndim != 2 or dry.ndim != 2 or vocals.ndim != 2:
            raise RuntimeError("expected stereo arrays in de-reverb inputs")
        if dry.shape[1] != mix.shape[1]:
            dry = np.repeat(dry[:, :1], mix.shape[1], axis=1)
        if not np.isfinite(mix).all() or not np.isfinite(dry).all():
            raise RuntimeError("non-finite samples in de-reverb inputs")
        span = min(len(mix), len(dry))
        if span < sample_rate // 2:
            raise RuntimeError("de-reverb output too short")
        background = np.zeros_like(mix)
        background[:span] = mix[:span] - dry[:span]
        background[span:] = mix[span:]
        if len(dry) < len(vocals):
            dry = np.vstack(
                [dry, np.zeros((len(vocals) - len(dry), dry.shape[1]), dtype=np.float32)]
            )
        elif len(dry) > len(vocals):
            dry = dry[: len(vocals)]
        background = np.nan_to_num(background, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        dry = np.nan_to_num(dry, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        background = np.clip(background, -0.999, 0.999)
        dry = np.clip(dry, -0.999, 0.999)
        dry_tmp = vocals_path.with_name(vocals_path.name + ".dereverb.tmp")
        bg_tmp = no_vocals_path.with_name(no_vocals_path.name + ".dereverb.tmp")
        sf.write(str(dry_tmp), dry, sample_rate, format="WAV", subtype="PCM_16")
        sf.write(str(bg_tmp), background, sample_rate, format="WAV", subtype="PCM_16")
        os.replace(dry_tmp, vocals_path)
        os.replace(bg_tmp, no_vocals_path)
        dry_path.unlink(missing_ok=True)
        # Buffer hygiene: multi-minute float32 stems are on disk now.
        del dry, background, mix, vocals
        print(
            "De-reverb subtraction applied: dry vocals reconstructed, background "
            "rebuilt via phase-accurate mix-minus (peaks clamped to +/-0.999).",
            flush=True,
        )
        return True
    except Exception as exc:
        print(
            f"WARNING: De-reverb subtraction failed "
            f"({type(exc).__name__}: {exc}); keeping primary stems.",
            flush=True,
        )
        return False


def _ensure_true_stereo_background(
    no_vocals_path: Path,
    source_mix_path: Path,
    vocals_path: Path,
    sample_rate: int,
) -> bool:
    """Dual-mono fix (audit lr_correlation=1.0): rebuild the background as
    true stereo via phase-accurate mix-minus against the stereo source mix.

    Handles both a literal mono file and a 2-channel file whose L/R are
    bit-identical. Falls back to a stereo copy of the source mix (original
    speech then reduced by the Stage 9 suppression envelope). Never raises;
    returns True when the background was rewritten.
    """
    try:
        with sf.SoundFile(str(no_vocals_path)) as reader:
            bg_channels = reader.channels
            bg_rate = reader.samplerate
        if bg_rate != sample_rate:
            return False
        bg, _ = sf.read(str(no_vocals_path), dtype="float32", always_2d=True)
        dual_mono = False
        if bg_channels < 2:
            dual_mono = True
        elif len(bg) > sample_rate:
            probe = bg[: sample_rate * 30]
            if probe.shape[1] >= 2:
                left = probe[:, 0].astype(np.float64)
                right = probe[:, 1].astype(np.float64)
                if float(np.std(left)) > 1e-9 and float(np.std(right)) > 1e-9:
                    corr = float(np.corrcoef(left, right)[0, 1])
                    dual_mono = bool(np.isfinite(corr) and corr >= 0.999)
                else:
                    dual_mono = True
        if not dual_mono:
            return False
        mix, mix_rate = sf.read(
            str(source_mix_path), dtype="float32", always_2d=True
        )
        if mix_rate != sample_rate or mix.shape[1] < 2:
            print(
                "True-stereo guard: source mix is not stereo; keeping background "
                "as-is (mono source is faithful).",
                flush=True,
            )
            return False
        vocals = None
        try:
            vocals, vocals_rate = sf.read(
                str(vocals_path), dtype="float32", always_2d=True
            )
            if vocals_rate != sample_rate:
                vocals = None
        except Exception:
            vocals = None
        if vocals is not None:
            if vocals.shape[1] == 1:
                vocals = np.repeat(vocals, mix.shape[1], axis=1)
            elif vocals.shape[1] != mix.shape[1]:
                vocals = vocals[:, : mix.shape[1]]
            span = min(len(mix), len(vocals))
            if span < sample_rate // 2:
                vocals = None
            else:
                stereo = np.zeros_like(mix)
                stereo[:span] = mix[:span] - vocals[:span]
                stereo[span:] = mix[span:]
                method = "mix-minus"
        if vocals is None:
            stereo = mix.copy()
            method = "stereo source copy (vocals unusable)"
        stereo = np.nan_to_num(stereo, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        stereo = np.clip(stereo, -0.999, 0.999)
        tmp = no_vocals_path.with_name(no_vocals_path.name + ".stereo.tmp")
        sf.write(str(tmp), stereo, sample_rate, format="WAV", subtype="PCM_16")
        os.replace(tmp, no_vocals_path)
        # Buffer hygiene: the rebuilt stereo bed is on disk now.
        del stereo, bg, mix, vocals
        print(
            f"True-stereo guard: rebuilt dual-mono background as 2-channel "
            f"({method}); lr_correlation restored below 1.0.",
            flush=True,
        )
        return True
    except Exception as exc:
        print(
            f"WARNING: True-stereo background restoration failed "
            f"({type(exc).__name__}: {exc}); keeping original background.",
            flush=True,
        )
        return False


def run(video_path: Path, duration_seconds: float | None = None) -> tuple[Path, Path]:
    stage_dir = STAGE_DIRS["separation"]
    stage_dir.mkdir(parents=True, exist_ok=True)
    audio_path = stage_dir / "source_48k.wav"
    vocals_path = stage_dir / "vocals.wav"
    no_vocals_path = stage_dir / "no_vocals.wav"

    audio_extract_args = [
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "2",
        "-ar",
        str(AUDIO_RATE),
        "-c:a",
        "pcm_s16le",
        str(audio_path),
    ]
    if duration_seconds is None:
        ffmpeg(*audio_extract_args)
    else:
        run_ffmpeg_with_progress(
            audio_extract_args,
            duration_seconds=duration_seconds,
            description="Extracting source audio",
        )

    if not USE_VOCAL_SEPARATION:
        raise RuntimeError(
            "Vocal separation is required to preserve background audio; disabling separation is unsupported."
        )

    audio_info = sf.info(str(audio_path))
    sample_rate = int(audio_info.samplerate)
    if sample_rate != AUDIO_RATE or audio_info.channels != 2:
        raise RuntimeError(
            f"Expected stereo {AUDIO_RATE} Hz extracted audio, got "
            f"{sample_rate} Hz and {audio_info.channels} channels."
        )
    total_frames = int(audio_info.frames)
    if total_frames <= 0:
        raise RuntimeError(f"Extracted source audio contains no samples: {audio_path}")
    bounds = _separation_chunk_bounds(
        total_frames,
        sample_rate,
        SEPARATION_CHUNK_MINUTES,
        SEPARATION_OVERLAP_SEC,
    )
    chunk_paths: list[Path] = []
    chunk_specs: list[dict] = []
    chunk_reports: list[dict] = []
    for index, (start, end) in enumerate(
        tqdm(
            bounds,
            desc="Preparing separation chunks",
            unit="chunk",
            position=1,
            leave=False,
        )
    ):
        chunk_path = stage_dir / f"chunk_{index:05d}.wav"
        report = _ensure_chunk_wav(
            audio_path, chunk_path, start, end, sample_rate
        )
        chunk_paths.append(chunk_path)
        chunk_specs.append(
            {
                "path": chunk_path,
                "start": int(start),
                "end": int(end),
                "expected_frames": int(end) - int(start),
            }
        )
        chunk_reports.append(report)
    try:
        disk_free_gib = shutil.disk_usage(str(stage_dir)).free / (1024**3)
    except Exception:
        disk_free_gib = None
    chunk_validation_report = {
        "source_audio": str(audio_path),
        "sample_rate": sample_rate,
        "total_frames": total_frames,
        "chunk_count": len(chunk_paths),
        "disk_free_gib": round(disk_free_gib, 3) if disk_free_gib is not None else None,
        "chunks": chunk_reports,
        "fallback_count": sum(
            1 for report in chunk_reports if report.get("fallback_used")
        ),
    }
    (stage_dir / "chunk_validation_report.json").write_text(
        json.dumps(chunk_validation_report, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    try:
        audio_realism.record(
            "stage1_chunks",
            chunk_count=len(chunk_paths),
            chunk_fallbacks=chunk_validation_report["fallback_count"],
            disk_free_gib=chunk_validation_report["disk_free_gib"],
        )
    except Exception:
        pass

    output_root = stage_dir / "roformer"
    VOCAL_SEPARATION_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    separator_cli = Path(sys.executable).with_name("audio-separator")
    if not separator_cli.is_file():
        raise FileNotFoundError(
            f"audio-separator CLI not found at {separator_cli}; install the pinned "
            "audio-separator package in the Kaggle environment."
        )
    subprocess.run(
        [
            str(separator_cli),
            "--download_model_only",
            "--model_filename",
            VOCAL_SEPARATION_MODEL,
            "--model_file_dir",
            str(VOCAL_SEPARATION_MODEL_DIR),
        ],
        check=True,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    batch_size = 2
    start_index = 0
    chunk_io_recovery_attempts = 0
    oom_recovery_attempts = 0
    recovery_reports: list[dict] = []
    while start_index < len(chunk_paths):
        batch_specs = chunk_specs[start_index : start_index + batch_size]
        batch_paths = [spec["path"] for spec in batch_specs]
        jobs = tuple(
            (
                index % 2,
                str(spec["path"]),
                str(output_root),
                str(VOCAL_SEPARATION_MODEL_DIR),
                VOCAL_SEPARATION_MODEL,
                str(audio_path),
                int(spec["start"]),
                int(spec["end"]),
            )
            for index, spec in enumerate(batch_specs, start=start_index)
        )
        try:
            run_gpu_workers(
                _roformer_worker,
                jobs,
                description="BS-RoFormer GPU workers",
            )
        except Exception as exc:
            message = str(exc).casefold()
            is_oom = "out of memory" in message or "cuda oom" in message
            is_chunk_io = (
                "libsndfileerror" in message
                or ("error opening" in message and "chunk_" in message)
                or ("system error" in message and "chunk_" in message)
                or "separation stem is missing" in message
                or "separation stem length" in message
            )
            if is_oom and oom_recovery_attempts < 3:
                print(
                    f"WARNING: BS-RoFormer OOM; clearing CUDA caches and retrying "
                    f"{len(batch_paths)} chunk(s) serially.",
                    flush=True,
                )
                batch_size = 1
                try:
                    import gc
                    import torch

                    gc.collect()
                    safe_cuda_cleanup(torch, label=" [stage1 chunk cleanup]")
                except Exception:
                    pass
                oom_recovery_attempts += 1
                continue
            if is_oom:
                print(
                    "WARNING: BS-RoFormer OOM persisted after three recoveries; "
                    "using source-backed finite stems for this batch.",
                    flush=True,
                )
                for spec in batch_specs:
                    recovery_reports.append(
                        _ensure_stem_pair(
                            audio_path,
                            spec["path"],
                            output_root,
                            spec["start"],
                            spec["end"],
                            sample_rate,
                        )
                    )
                start_index += len(batch_paths)
                oom_recovery_attempts = 0
                continue
            if is_chunk_io and chunk_io_recovery_attempts < 2:
                print(
                    "WARNING: A GPU worker could not open/read a separation chunk; "
                    f"atomically rebuilding {len(batch_paths)} chunk(s) from "
                    f"source audio and retrying (attempt "
                    f"{chunk_io_recovery_attempts + 1}/2).",
                    flush=True,
                )
                for spec in batch_specs:
                    _ensure_chunk_wav(
                        audio_path,
                        spec["path"],
                        spec["start"],
                        spec["end"],
                        sample_rate,
                        force_rewrite=True,
                    )
                time.sleep(1.0)
                chunk_io_recovery_attempts += 1
                continue
            if is_chunk_io:
                print(
                    "WARNING: Separation chunk I/O failures persisted; writing "
                    "finite source-backed stems for this batch and continuing.",
                    flush=True,
                )
                for spec in batch_specs:
                    recovery_reports.append(
                        _ensure_stem_pair(
                            audio_path,
                            spec["path"],
                            output_root,
                            spec["start"],
                            spec["end"],
                            sample_rate,
                        )
                    )
                start_index += len(batch_paths)
                chunk_io_recovery_attempts = 0
                continue
            raise
        for spec in batch_specs:
            recovery_reports.append(
                _ensure_stem_pair(
                    audio_path,
                    spec["path"],
                    output_root,
                    spec["start"],
                    spec["end"],
                    sample_rate,
                )
            )
        start_index += len(batch_paths)
        chunk_io_recovery_attempts = 0
        oom_recovery_attempts = 0

    (stage_dir / "chunk_recovery_report.json").write_text(
        json.dumps(
            {
                "batch_size_final": batch_size,
                "stems_checked": len(recovery_reports),
                "stem_fallbacks": sum(
                    1 for report in recovery_reports if report.get("fallback_used")
                ),
                "reports": recovery_reports,
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )

    try:
        _combine_separated_chunks(
            chunk_paths,
            bounds,
            output_root,
            (vocals_path, no_vocals_path),
            sample_rate,
            total_frames,
        )
    except Exception as exc:
        print(
            f"WARNING: Could not combine separation stems normally "
            f"({type(exc).__name__}: {exc}); writing full-length finite "
            "fallback stems from source audio.",
            flush=True,
        )
        _write_full_length_fallback_stems(
            audio_path,
            vocals_path,
            no_vocals_path,
            total_frames,
            sample_rate,
        )
    try:
        _limit_audio_peak(no_vocals_path)
    except Exception as exc:
        print(
            f"WARNING: Could not limit background peak normally "
            f"({type(exc).__name__}: {exc}); rewriting fallback background.",
            flush=True,
        )
        _write_full_length_fallback_stems(
            audio_path,
            vocals_path,
            no_vocals_path,
            total_frames,
            sample_rate,
        )
    try:
        _validate_stereo_audio_file(vocals_path, AUDIO_RATE)
        _validate_stereo_audio_file(no_vocals_path, AUDIO_RATE)
    except Exception as exc:
        print(
            f"WARNING: Final Stage 1 WAV validation failed "
            f"({type(exc).__name__}: {exc}); rewriting full-length fallback stems.",
            flush=True,
        )
        _write_full_length_fallback_stems(
            audio_path,
            vocals_path,
            no_vocals_path,
            total_frames,
            sample_rate,
        )
        _validate_stereo_audio_file(vocals_path, AUDIO_RATE)
        _validate_stereo_audio_file(no_vocals_path, AUDIO_RATE)

    try:
        _ensure_true_stereo_background(
            no_vocals_path, audio_path, vocals_path, sample_rate
        )
    except Exception as exc:
        print(
            f"WARNING: True-stereo guard raised "
            f"({type(exc).__name__}: {exc}); keeping original background.",
            flush=True,
        )

    # Round-10 directive: heavy sub-phase teardown between the separation
    # model (BS-RoFormer/Demucs-class GPU work) and De-Reverb subtraction.
    release_stage_resources("stage1 BS-RoFormer -> De-Reverb")

    if ENABLE_DEREVERB_SUBTRACTION:
        try:
            dereverb_applied = _cascaded_dereverb_subtraction(
                audio_path, vocals_path, no_vocals_path, sample_rate
            )
        except Exception as exc:
            dereverb_applied = False
            print(
                f"WARNING: De-reverb subtraction raised "
                f"({type(exc).__name__}: {exc}); keeping primary stems.",
                flush=True,
            )
        if dereverb_applied:
            _validate_stereo_audio_file(vocals_path, AUDIO_RATE)
            _validate_stereo_audio_file(no_vocals_path, AUDIO_RATE)

    # Round-11 theatrical hooks (additive, gated): measure the room tail
    # (raw vs dry) for Stage 8's wet send and harvest clean breath-inhale
    # clips for Stage 7.  Any failure keeps the exact pre-Round-11 behaviour.
    if ENABLE_ROOM_REVERB_MATCHING or ENABLE_BREATH_SYNTHESIS:
        try:
            from utils_gpu import write_json as _tr_write_json
            from theatrical_realism import (
                harvest_breath_clips as _tr_harvest_breaths,
                profile_room_reverb as _tr_profile_room,
            )

            if ENABLE_ROOM_REVERB_MATCHING and audio_path.is_file() and vocals_path.is_file():
                _raw_audio, _raw_rate = sf.read(
                    str(audio_path), dtype="float32", always_2d=True
                )
                _dry_audio, _dry_rate = sf.read(
                    str(vocals_path), dtype="float32", always_2d=True
                )
                _tr_profile = _tr_profile_room(
                    _raw_audio, _dry_audio, int(_raw_rate or sample_rate)
                )
                _tr_write_json(stage_dir / "room_reverb_profile.json", _tr_profile)
            if ENABLE_BREATH_SYNTHESIS and vocals_path.is_file():
                _breath_audio, _breath_rate = sf.read(
                    str(vocals_path), dtype="float32", always_2d=True
                )
                _tr_breaths = _tr_harvest_breaths(
                    _breath_audio, int(_breath_rate or sample_rate)
                )
                _tr_write_json(
                    stage_dir / "breath_clips.json",
                    {"sample_rate": int(_breath_rate or sample_rate), "clips": _tr_breaths},
                )
        except Exception as exc:
            print(
                f"WARNING: theatrical stage1 hook failed "
                f"({type(exc).__name__}: {exc}); continuing with "
                "pre-Round-11 behaviour.",
                flush=True,
            )

    for chunk_path in chunk_paths:
        chunk_path.unlink(missing_ok=True)
    for temporary_chunk in stage_dir.glob("chunk_*.wav.*.tmp"):
        temporary_chunk.unlink(missing_ok=True)
    for path in stage_dir.glob("resampled_*.wav"):
        path.unlink(missing_ok=True)
    shutil.rmtree(output_root, ignore_errors=True)
    audio_path.unlink(missing_ok=True)
    # Round-13 music/SFX stem split (additive, gated): when the 4-stem
    # separator produced drums/bass/other beside no_vocals.wav, combine them
    # into music.wav + sfx_other.wav for separated ducking; absent stems are
    # an honest no-op (the unified no_vocals bed remains authoritative).
    try:
        from config import ENABLE_MUSIC_SFX_STEM_DUCKING as _tr13_stems_on
        if _tr13_stems_on:
            from perceptual_realism import split_music_sfx_stems as _tr13_split
            if (stage_dir / "other.wav").is_file() or (
                stage_dir / "drums.wav"
            ).is_file():
                _tr13_split(stage_dir)
    except Exception as exc:
        print(
            f"WARNING: Round-13 music/SFX stem split skipped "
            f"({type(exc).__name__}: {exc}); unified no_vocals bed stays.",
            flush=True,
        )
    # Round-21 engine 1 (additive, gated): phase-aware harmonic bleed
    # guard on the finished no_vocals bed - residual vocal harmonics in
    # 300-3200 Hz outside the vocal-stem speech intervals are attenuated
    # by at most -6 dB (percussive frames protected); passthrough on any
    # failure keeps the exact separation output.
    try:
        from config import ENABLE_HARMONIC_BLEED_GUARD as _tr21_bleed_on

        if _tr21_bleed_on and no_vocals_path.is_file():
            from deep_research_realism import (
                apply_harmonic_bleed_guard_file as _tr21_bleed_fn,
            )

            _tr21_bleed_rep = _tr21_bleed_fn(
                no_vocals_path,
                vocals_path if vocals_path.is_file() else None,
                stage_dir / "harmonic_bleed_guard.json",
            )
            print(
                f"Round-21 harmonic bleed guard: "
                f"{_tr21_bleed_rep.get('status')} "
                f"({_tr21_bleed_rep.get('attenuated_frames', 0)} frame(s) "
                f"attenuated, speech intervals "
                f"{_tr21_bleed_rep.get('speech_intervals', 0)}).",
                flush=True,
            )
    except Exception as exc:
        print(
            f"WARNING: Round-21 harmonic bleed guard failed "
            f"({type(exc).__name__}: {exc}); no_vocals bed kept as separated.",
            flush=True,
        )
    return vocals_path, no_vocals_path
