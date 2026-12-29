from __future__ import annotations

import json
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from config import (
    AUDIO_RATE,
    LOUDNESS_TWO_PASS,
    LOUDNESS_MAX_REBOOST_DB,
    BACKGROUND_DUCK_ATTACK_MS,
    BACKGROUND_DUCK_DEPTH_DB,
    BACKGROUND_DUCK_ATTACK_MS,
    BACKGROUND_DUCK_RELEASE_MS,
    DIALOGUE_HIGHPASS_HZ,
    ECHO_ROOM_REVERB_WET,
    ENABLE_BACKGROUND_SIDECHAIN_DUCKING,
    ENABLE_CONTINUOUS_ROOM_TONE,
    ENABLE_NONVERBAL_VOCAL_PASSTHROUGH,
    ENABLE_ORIGINAL_SPEECH_SUPPRESSION,
    BACKGROUND_DUCK_RELEASE_MS,
    FINAL_LOUDNESS,
    FINAL_TRUE_PEAK_DBTP,
    FINAL_PEAK_LIMIT,
    TARGET_LOUDNESS_LUFS,
    TTS_HIGHPASS_HZ,
    TTS_PRESENCE_GAIN,
    TTS_PRESENCE_TREBLE_DB,
    ROOM_TONE_LOOP_CROSSFADE_MS,
    ROOM_TONE_TARGET_DBFS,
    ROOM_TONE_WINDOW_SEC,
    ORIGINAL_SPEECH_SUPPRESSION_DB,
    ORIGINAL_SPEECH_SUPPRESSION_ATTACK_MS,
    ORIGINAL_SPEECH_SUPPRESSION_HOLD_MS,
    ORIGINAL_SPEECH_SUPPRESSION_RELEASE_MS,
    BACKGROUND_DUCK_HOLD_MS,
    ORIGINAL_SPEECH_ACTIVITY_THRESHOLD_DBFS,
    ORIGINAL_SPEECH_MASK_DILATION_MS,
    ORIGINAL_SPEECH_VAD_DILATION_MS,
    SILERO_VAD_THRESHOLD,
    SPEECH_ACTIVITY_THRESHOLD_DBFS,
    STAGE_DIRS,

    ENABLE_AUTO_TTS_BG_GAIN,
    TTS_AUTO_GAIN_MAX_DB,
    TTS_TARGET_BG_MARGIN_DB,
    TTS_VOCAL_GAIN_DB,    ENABLE_SPECTRAL_DUCKING,
    ENABLE_CROWD_PASSTHROUGH,
    ENABLE_SPATIAL_STEREO_PANNING,
    ENABLE_SCENE_DYNAMIC_LOUDNESS,
    ENABLE_STEREO_AMBIENCE_WIDTH,
)
from stage8_restore import (
    apply_acoustic_matching,
    analyze_source_acoustics,
    write_synthetic_room_impulse_response,
)
from utils_gpu import (
    read_audio_cached,
    run_ffmpeg_with_progress,
    sanitize_audio_array,
    soft_limit_audio,
    write_json,
)
import audio_realism


# AUDIO CLEANUP / MIX AUDIT FINDINGS
# The old graph used volume=0.89 on dialogue, no dialogue high-pass, 3 dB of
# ducking, a room-tone loop that could boost a low-level noise floor to -48 dBFS,
# and a single loudnorm/limiter chain with no per-filter fallback. This version
# adds a conditional single-pole 75 Hz FFmpeg dialogue HPF fallback (used only
# when upstream Stage 6/7 HPF did not run), mild presence gain, 5 dB smooth
# ducking, linear -16 LUFS normalization, explicit peak safety, three FFmpeg
# filter-graph fallbacks, and a finite CPU fallback mix. All new DSP paths are
# wrapped in availability checks and broad exception guards.
def _safe_mix_float(value: object, default: float, minimum: float, maximum: float) -> float:
    """Clamp one audio setting; malformed values never abort Stage 9."""
    try:
        candidate = float(value)  # type: ignore[arg-type]
        if not math.isfinite(candidate):
            raise ValueError("non-finite value")
        return float(min(maximum, max(minimum, candidate)))
    except Exception:
        return float(default)


def _safe_duration(value: object) -> float:
    """Return a positive finite duration, or 1 second for malformed input."""
    try:
        candidate = float(value)  # type: ignore[arg-type]
        if math.isfinite(candidate) and candidate > 0:
            return candidate
    except Exception:
        pass
    return 1.0


def _dbfs(value: float) -> float:
    """Convert a linear amplitude to dBFS with a finite floor."""
    try:
        return float(round(20.0 * math.log10(max(float(value), 1e-8)), 2))
    except Exception:
        return -160.0


def _relative_db(numerator: float, denominator: float) -> float | None:
    """Relative level in dB, or None when the denominator is unusable."""
    try:
        top = float(numerator)
        bottom = float(denominator)
        if not math.isfinite(top) or not math.isfinite(bottom) or bottom <= 1e-12:
            return None
        return float(round(20.0 * math.log10(max(top, 1e-12) / bottom), 2))
    except Exception:
        return None


def _streaming_audio_metrics(audio_path: Path, label: str) -> dict:
    """Compute finite peak/RMS metrics in bounded blocks; never raises."""
    try:
        wav_path = Path(audio_path)
        if not wav_path.is_file():
            return {
                "label": label,
                "status": "missing",
                "finite": False,
                "silent": True,
                "clipped": False,
                "peak": 0.0,
                "rms": 0.0,
                "peak_dbfs": -160.0,
                "rms_dbfs": -160.0,
                "error": "file_not_found",
            }
        sum_squares = 0.0
        peak = 0.0
        frames = 0
        finite = True
        sample_rate = AUDIO_RATE
        channels = 2
        with sf.SoundFile(str(wav_path), mode="r") as source:
            sample_rate = max(1, int(source.samplerate))
            channels = max(1, int(source.channels))
            while True:
                block = source.read(
                    262_144, dtype="float32", always_2d=True
                )
                if len(block) == 0:
                    break
                block = sanitize_audio_array(block, channels=channels)
                finite = finite and bool(np.isfinite(block).all())
                sum_squares += float(np.sum(np.square(block, dtype=np.float64)))
                peak = max(peak, float(np.max(np.abs(block))))
                frames += int(len(block))
        rms = math.sqrt(sum_squares / max(1, frames * channels))
        silent = bool(frames == 0 or peak < 1e-5 or rms < 1e-7)
        clipped = bool(peak >= 0.999)
        return {
            "label": label,
            "status": "ok",
            "path": str(wav_path),
            "sample_rate": sample_rate,
            "channels": channels,
            "frames": frames,
            "duration_seconds": float(round(frames / sample_rate, 4)),
            "finite": bool(finite),
            "silent": silent,
            "clipped": clipped,
            "peak": float(round(peak, 6)),
            "rms": float(round(rms, 8)),
            "peak_dbfs": _dbfs(peak),
            "rms_dbfs": _dbfs(rms),
        }
    except Exception as exc:
        return {
            "label": label,
            "status": "unavailable",
            "path": str(audio_path),
            "finite": False,
            "silent": True,
            "clipped": False,
            "peak": 0.0,
            "rms": 0.0,
            "peak_dbfs": -160.0,
            "rms_dbfs": -160.0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _gain_envelope_metrics(envelope_path: Path) -> dict:
    """Summarize a duck-gain envelope without loading the whole WAV."""
    try:
        path_value = Path(envelope_path)
        if not path_value.is_file():
            return {"status": "missing", "fallback_used": True}
        minimum = math.inf
        maximum = -math.inf
        total = 0.0
        frames = 0
        active_frames = 0
        with sf.SoundFile(str(path_value), mode="r") as source:
            while True:
                block = source.read(262_144, dtype="float32", always_2d=True)
                if len(block) == 0:
                    break
                block = sanitize_audio_array(block, channels=max(1, int(source.channels)))
                values = np.mean(block, axis=1)
                minimum = min(minimum, float(np.min(values)))
                maximum = max(maximum, float(np.max(values)))
                total += float(np.sum(values, dtype=np.float64))
                active_frames += int(np.count_nonzero(values < 0.999))
                frames += int(len(values))
        if frames == 0:
            return {"status": "empty", "fallback_used": True}
        return {
            "status": "ok",
            "frames": frames,
            "gain_min": float(round(minimum, 6)),
            "gain_max": float(round(maximum, 6)),
            "gain_mean": float(round(total / frames, 6)),
            "active_fraction": float(round(active_frames / frames, 4)),
            "fallback_used": False,
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "fallback_used": True,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _lowest_energy_room_tone_unsafe(
    background_path: Path,
    sample_rate: int,
    channels: int,
) -> tuple[np.ndarray, float]:
    window_samples = int(round(ROOM_TONE_WINDOW_SEC * sample_rate))
    stride_samples = max(1, sample_rate // 2)
    best_start = None
    best_energy = math.inf
    background, source_rate = read_audio_cached(background_path)
    if source_rate != sample_rate or background.shape[1] != channels:
        raise RuntimeError(
            "Background stem must be stereo at the configured audio sample rate."
        )
    if len(background) == 0:
        raise RuntimeError("Background stem contains no audio samples.")
    if len(background) < window_samples:
        print(
            f"WARNING: Background stem is shorter than the "
            f"{ROOM_TONE_WINDOW_SEC:.1f}s room-tone window; using its full "
            "available duration.",
            flush=True,
        )
        window_samples = len(background)
    for start in range(0, len(background) - window_samples + 1, stride_samples):
        samples = sanitize_audio_array(
            background[start : start + window_samples],
            channels=channels,
        )
        energy = float(np.mean(np.square(samples, dtype=np.float64)))
        if energy < best_energy:
            best_energy = energy
            best_start = start
    if best_start is None:
        raise RuntimeError("Could not read an ambient window from no_vocals.wav.")
    # Round-14 zero-crossing splice (additive, gated): snap the room-tone
    # loop splice point to a waveform zero crossing within +-5 ms.
    try:
        from config import ENABLE_ZERO_CROSSING_SPLICE as _tr14_zc_on
        if _tr14_zc_on:
            from acoustic_mastery import snap_zero_crossing as _tr14_snap
            _tr14_bg_mono = (
                background.mean(axis=1)
                if getattr(background, "ndim", 1) > 1
                else background
            )
            best_start = int(
                _tr14_snap(
                    _tr14_bg_mono,
                    int(best_start),
                    int(sample_rate) or 48000,
                    max_ms=5.0,
                )
            )
    except Exception as _tr14_exc:
        audio_realism.bump("round14_hook_fallbacks")
        audio_realism.warn(
            f"Round-14 room-tone splice snap fallback "
            f"({type(_tr14_exc).__name__}: {_tr14_exc})."
        )
    room_tone = sanitize_audio_array(
        background[best_start : best_start + window_samples],
        channels=channels,
    )

    crossfade_samples = min(
        int(round(ROOM_TONE_LOOP_CROSSFADE_MS * sample_rate / 1000)),
        len(room_tone) // 4,
    )
    if crossfade_samples:
        phase = np.linspace(
            0.0,
            np.pi / 2.0,
            crossfade_samples,
            endpoint=True,
            dtype=np.float32,
        )[:, None]
        loop = np.concatenate(
            (
                room_tone[:-crossfade_samples],
                room_tone[-crossfade_samples:] * np.cos(phase)
                + room_tone[:crossfade_samples] * np.sin(phase),
            ),
            axis=0,
        )
    else:
        loop = room_tone
    rms = float(np.sqrt(np.mean(np.square(loop, dtype=np.float64))))
    if rms <= 1e-8:
        print(
            "WARNING: No measurable room tone was found; continuing without an "
            "ambient floor.",
            flush=True,
        )
        return np.zeros_like(loop, dtype=np.float32), best_start / sample_rate
    target_rms = 10 ** (
        _safe_mix_float(ROOM_TONE_TARGET_DBFS, -54.0, -70.0, -30.0) / 20.0
    )
    # Never apply upward gain: a quiet room-tone/noise-floor window must stay
    # quiet. Only attenuate an unexpectedly loud window toward the target.
    gain = min(1.0, target_rms / rms)
    peak_after_gain = float(np.max(np.abs(loop))) * gain
    if peak_after_gain >= 0.98:
        gain *= 0.98 / peak_after_gain
        print(
            "WARNING: Room-tone gain was capped to avoid clipping its transient peak.",
            flush=True,
        )
    try:
        audio_realism.record_audio(
            "stage9_room_tone",
            status="ok",
            target_dbfs=float(ROOM_TONE_TARGET_DBFS),
            source_rms_dbfs=_dbfs(rms),
            gain=float(round(gain, 6)),
            upward_gain_applied=False,
            fallback_used=False,
            voice_cloning=False,
        )
    except Exception:
        pass
    return (loop * gain).astype(np.float32), best_start / sample_rate


def _lowest_energy_room_tone(
    background_path: Path,
    sample_rate: int,
    channels: int,
) -> tuple[np.ndarray, float]:
    """Return finite room tone or a silent floor; never abort the mix."""
    try:
        return _lowest_energy_room_tone_unsafe(background_path, sample_rate, channels)
    except Exception as exc:
        audio_realism.bump("mix_fallbacks")
        audio_realism.warn(
            f"Room-tone extraction failed; using a silent ambient floor: "
            f"{type(exc).__name__}: {exc}"
        )
        frames = max(1, int(sample_rate))
        return np.zeros((frames, max(1, channels)), dtype=np.float32), 0.0


def _write_unity_gain_envelope(
    envelope_path: Path,
    sample_rate: int,
    channels: int,
    duration_seconds: float,
) -> None:
    """Write a finite all-ones gain envelope when ducking cannot be computed."""
    try:
        frames = max(1, int(float(duration_seconds) * sample_rate))
        block_samples = max(1, sample_rate)
        with sf.SoundFile(
            str(envelope_path),
            mode="w",
            samplerate=sample_rate,
            channels=max(1, channels),
            subtype="PCM_16",
        ) as output:
            remaining = frames
            while remaining > 0:
                count = min(block_samples, remaining)
                output.write(np.ones((count, max(1, channels)), dtype=np.float32))
                remaining -= count
    except Exception as exc:
        audio_realism.warn(f"Could not write unity gain envelope: {type(exc).__name__}: {exc}")


def _suppression_ramp_gain(
    positions: np.ndarray,
    anchor: int,
    length: int,
    depth_db: float,
    fade_in: bool,
) -> np.ndarray:
    """Constant-dB ramp (exponential amplitude). Linear amplitude ramps spend
    most of their time near silence and then shoot up at the very end, which is
    heard as a sudden swell. Equal dB per sample is perceptually even.
    """
    t = np.clip((positions - anchor + 1.0) / max(1.0, float(length)), 0.0, 1.0)
    db = -float(depth_db) * (t if fade_in else (1.0 - t))
    return np.power(10.0, db / 20.0).astype(np.float32)


def _write_duck_gain_envelope_unsafe(
    voice_path: Path,
    envelope_path: Path,
    sample_rate: int,
    channels: int,
) -> dict:
    """Write a smooth, bounded sidechain gain envelope; never divide by zero.

    During loud, dramatic dialogue swells the duck goes a little deeper (bounded
    by +2 dB) so speech stays intelligible; it never explodes past the clamp.
    Smooth attack/release/hold keeps the music from pumping.
    """
    frame_samples = max(1, int(round(sample_rate * 0.01)))
    frame_seconds = frame_samples / sample_rate
    attack_ms = _safe_mix_float(BACKGROUND_DUCK_ATTACK_MS, 180.0, 1.0, 5000.0)
    release_ms = _safe_mix_float(BACKGROUND_DUCK_RELEASE_MS, 650.0, 1.0, 5000.0)
    depth_db = _safe_mix_float(BACKGROUND_DUCK_DEPTH_DB, 4.5, 0.0, 10.0)
    max_swell_extra_db = _safe_mix_float(
        os.environ.get("AHSAN_DUCK_SWELL_EXTRA_DB", "2.0"), 2.0, 0.0, 4.0
    )
    hold_ms = _safe_mix_float(BACKGROUND_DUCK_HOLD_MS, 220.0, 0.0, 5000.0)
    threshold_dbfs = _safe_mix_float(
        SPEECH_ACTIVITY_THRESHOLD_DBFS, -45.0, -80.0, -10.0
    )
    attack_alpha = math.exp(-frame_seconds / (attack_ms / 1000.0))
    release_alpha = math.exp(-frame_seconds / (release_ms / 1000.0))
    threshold = 10 ** (threshold_dbfs / 20.0)
    swell_threshold = threshold * 1.9
    duck_gain = 10 ** (-depth_db / 20.0)
    hold_frames = max(0, int(round(hold_ms / 1000.0 / frame_seconds)))
    state = 0.0
    active_frames = 0
    swell_frame_count = 0
    # Round-20 engine 1 (additive, gated): fast 90 ms duck release inside
    # placed backchannel windows (flag OFF = release_alpha untouched).
    _tr20_bc_windows: list = []
    _tr20_bc_release_ms = 90.0
    _tr20_total_samples = 0
    try:
        from config import ENABLE_BACKCHANNEL_REACTIONS as _tr20_bc_rel
        if _tr20_bc_rel:
            from broadcast_polish_realism import (
                BACKCHANNEL_DUCK_RELEASE_MS as _tr20_rel90,
                load_backchannel_windows as _tr20_lbw9,
            )
            _tr20_bc_release_ms = float(_tr20_rel90)
            _tr20_bc_windows = _tr20_lbw9()
            if _tr20_bc_windows:
                print(
                    f"Round-20 engine 1: fast {_tr20_bc_release_ms:.0f} ms duck "
                    f"release on {len(_tr20_bc_windows)} backchannel window(s).",
                    flush=True,
                )
    except Exception as _tr20_bc_rel_exc:
        _tr20_bc_windows = []
        print(
            "WARNING: Round-20 backchannel duck windows failed "
            f"({type(_tr20_bc_rel_exc).__name__}: {_tr20_bc_rel_exc}); base "
            "release timing kept.",
            flush=True,
        )
    with sf.SoundFile(str(voice_path), mode="r") as source:
        if source.samplerate != sample_rate or source.channels != channels:
            raise RuntimeError(
                "Dialogue track must match the background stem's sample rate and channels."
            )
        with sf.SoundFile(
            str(envelope_path),
            mode="w",
            samplerate=sample_rate,
            channels=channels,
            subtype="PCM_16",
        ) as output:
            block_samples = frame_samples * 1000
            while True:
                block = source.read(
                    block_samples,
                    dtype="float32",
                    always_2d=True,
                )
                if len(block) == 0:
                    break
                block = sanitize_audio_array(block, channels=channels)
                _tr20_block_start = _tr20_total_samples
                _tr20_total_samples += len(block)
                frame_count = int(math.ceil(len(block) / frame_samples))
                gains = np.empty(frame_count, dtype=np.float32)
                for frame_index in range(frame_count):
                    start = frame_index * frame_samples
                    frame = block[start : min(start + frame_samples, len(block))]
                    rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
                    if rms >= threshold:
                        active_frames = hold_frames
                    target = 1.0 if active_frames > 0 else 0.0
                    if active_frames > 0:
                        active_frames -= 1
                    _tr20_release_alpha = release_alpha
                    if _tr20_bc_windows:
                        try:
                            _tr20_t_frame = (
                                _tr20_block_start + start
                            ) / float(sample_rate)
                            for _tr20_w0, _tr20_w1 in _tr20_bc_windows:
                                if _tr20_w0 <= _tr20_t_frame <= _tr20_w1:
                                    _tr20_release_alpha = math.exp(
                                        -frame_seconds
                                        / (_tr20_bc_release_ms / 1000.0)
                                    )
                                    break
                        except Exception:
                            _tr20_release_alpha = release_alpha
                    alpha = attack_alpha if target > state else _tr20_release_alpha
                    state = target + (state - target) * alpha
                    # Dramatic swell: duck a little deeper on very loud frames
                    frame_depth = depth_db
                    if rms >= swell_threshold and max_swell_extra_db > 0.0:
                        frame_depth = min(depth_db + max_swell_extra_db, 10.0)
                        swell_frame_count += 1
                    frame_duck_gain = 10 ** (-frame_depth / 20.0)
                    gains[frame_index] = (
                        1.0 - state * (1.0 - frame_duck_gain)
                        if ENABLE_BACKGROUND_SIDECHAIN_DUCKING
                        else 1.0
                    )
                sample_gains = np.interp(
                    np.arange(len(block), dtype=np.float64),
                    np.arange(frame_count, dtype=np.float64) * frame_samples,
                    gains.astype(np.float64),
                ).astype(np.float32)[:, None]
                output.write(np.repeat(sample_gains, channels, axis=1))
    return {
        "depth_db": float(depth_db),
        "attack_ms": float(attack_ms),
        "release_ms": float(release_ms),
        "hold_ms": float(hold_ms),
        "threshold_dbfs": float(threshold_dbfs),
        "duck_gain_min": float(round(duck_gain, 6)),
        "swell_extra_db": float(max_swell_extra_db),
        "swell_frames": int(swell_frame_count),
        "swell_threshold_dbfs": float(threshold_dbfs + 20.0 * math.log10(1.9)),
    }


def _write_duck_gain_envelope(
    voice_path: Path,
    envelope_path: Path,
    sample_rate: int,
    channels: int,
    duration_seconds: float | None = None,
) -> dict:
    """Guarded ducking setup: any failure yields a finite unity-gain envelope."""
    settings = {
        "depth_db": _safe_mix_float(BACKGROUND_DUCK_DEPTH_DB, 4.5, 0.0, 10.0),
        "attack_ms": _safe_mix_float(BACKGROUND_DUCK_ATTACK_MS, 180.0, 1.0, 5000.0),
        "release_ms": _safe_mix_float(BACKGROUND_DUCK_RELEASE_MS, 650.0, 1.0, 5000.0),
        "hold_ms": _safe_mix_float(BACKGROUND_DUCK_HOLD_MS, 220.0, 0.0, 5000.0),
        "enabled": bool(ENABLE_BACKGROUND_SIDECHAIN_DUCKING),
    }
    try:
        computed = _write_duck_gain_envelope_unsafe(
            voice_path, envelope_path, sample_rate, channels
        )
        settings.update(computed)
        metrics = _gain_envelope_metrics(envelope_path)
        report = {
            "status": "ok",
            "fallback_used": False,
            "settings": settings,
            "metrics": metrics,
        }
    except Exception as exc:
        audio_realism.bump("ducking_fallbacks")
        audio_realism.bump("audio_cleanup_fallbacks")
        audio_realism.warn(
            f"Sidechain duck envelope failed; using unity gain: "
            f"{type(exc).__name__}: {exc}"
        )
        try:
            duration = duration_seconds
            if duration is None:
                info = sf.info(str(voice_path))
                duration = float(info.duration)
        except Exception:
            duration = 1.0
        try:
            _write_unity_gain_envelope(
                envelope_path, sample_rate, channels, _safe_duration(duration)
            )
        except Exception as unity_exc:
            audio_realism.warn(
                f"Could not write unity gain envelope: "
                f"{type(unity_exc).__name__}: {unity_exc}"
            )
        metrics = _gain_envelope_metrics(envelope_path)
        report = {
            "status": "unity_gain_fallback",
            "fallback_used": True,
            "settings": settings,
            "metrics": metrics,
            "error": f"{type(exc).__name__}: {exc}",
        }
    try:
        audio_realism.record_audio(
            "stage9_ducking",
            status=report["status"],
            fallback_used=report["fallback_used"],
            voice_cloning=False,
            **settings,
            metrics=report["metrics"],
        )
    except Exception:
        pass
    return report


def _silero_speech_intervals(
    vocals_path: Path,
    video_duration: float,
) -> list[dict[str, float]]:
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    vocals, sample_rate = read_audio_cached(vocals_path)
    if sample_rate != AUDIO_RATE or vocals.shape[1] not in (1, 2):
        raise RuntimeError(
            f"Silero VAD requires vocals.wav at {AUDIO_RATE} Hz with one or two "
            f"channels; got {sample_rate} Hz and {vocals.shape[1]} channels."
        )
    vocals = sanitize_audio_array(vocals, channels=2)
    mono = np.mean(vocals, axis=1)
    audio_16k = resample_poly(mono, 16_000, sample_rate).astype(np.float32)
    model = load_silero_vad(onnx=False)
    model.eval()
    timestamps = get_speech_timestamps(
        torch.from_numpy(audio_16k),
        model,
        sampling_rate=16_000,
        threshold=SILERO_VAD_THRESHOLD,
        min_speech_duration_ms=100,
        min_silence_duration_ms=120,
        speech_pad_ms=150,
        return_seconds=True,
        time_resolution=3,
    )
    return [
        {
            "start": max(0.0, float(row["start"])),
            "end": min(video_duration, float(row["end"])),
        }
        for row in timestamps
        if float(row["end"]) > 0 and float(row["start"]) < video_duration
    ]


def _energy_speech_intervals(
    vocals_path: Path,
    video_duration: float,
) -> list[dict[str, float]]:
    rms_dbfs = _vocal_energy_frames(vocals_path)
    if rms_dbfs.size == 0:
        return []
    frame_rate = 100
    active = rms_dbfs > ORIGINAL_SPEECH_ACTIVITY_THRESHOLD_DBFS
    dilation = int(math.ceil(ORIGINAL_SPEECH_VAD_DILATION_MS / 10))
    if dilation:
        active = np.convolve(
            np.pad(active.astype(np.int8), (dilation, dilation)),
            np.ones(2 * dilation + 1, dtype=np.int8),
            mode="valid",
        ) > 0
    transitions = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    return [
        {"start": float(start / frame_rate), "end": min(video_duration, float(end / frame_rate))}
        for start, end in zip(starts, ends)
        if start / frame_rate < video_duration
    ]


def _vocal_frame_features(vocals_path: Path) -> tuple[np.ndarray, np.ndarray]:
    vocals, sample_rate = read_audio_cached(vocals_path)
    channels = vocals.shape[1]
    if sample_rate != AUDIO_RATE or channels not in (1, 2):
        raise RuntimeError(
            f"Vocal-energy detection requires vocals.wav at {AUDIO_RATE} Hz with "
            f"one or two channels; got {sample_rate} Hz and {channels} channels."
        )
    frame_rate = 100
    frame_samples = max(1, int(round(sample_rate / frame_rate)))
    block_samples = frame_samples * 1000
    frame_levels = []
    spectral_flatness = []
    window = np.hanning(frame_samples).astype(np.float64)
    for block_start in range(0, len(vocals), block_samples):
        block = sanitize_audio_array(vocals[block_start : block_start + block_samples])
        frame_count = int(math.ceil(len(block) / frame_samples))
        padded = np.pad(
            block,
            ((0, frame_count * frame_samples - len(block)), (0, 0)),
        )
        frames = padded.reshape(frame_count, frame_samples, channels)
        rms = np.sqrt(
            np.mean(np.square(frames, dtype=np.float64), axis=(1, 2))
        )
        frame_levels.extend(
            (20 * np.log10(np.maximum(rms, 1e-8))).tolist()
        )
        mono_frames = np.mean(frames, axis=2, dtype=np.float64)
        power = np.square(np.abs(np.fft.rfft(mono_frames * window, axis=1)))
        power = np.maximum(power, 1e-20)
        flatness = np.exp(np.mean(np.log(power), axis=1)) / np.mean(
            power, axis=1
        )
        spectral_flatness.extend(flatness.tolist())
    return (
        np.asarray(frame_levels, dtype=np.float32),
        np.asarray(spectral_flatness, dtype=np.float32),
    )


def _vocal_energy_frames(vocals_path: Path) -> np.ndarray:
    return _vocal_frame_features(vocals_path)[0]


def _nonverbal_vocal_bursts(
    vocals_path: Path,
    video_duration: float,
    spoken_intervals: list[dict],
    *,
    threshold_dbfs: float = -32.0,
    spectral_flatness_threshold: float = 0.45,
    minimum_duration: float = 0.25,
    maximum_duration: float = 3.5,
) -> list[dict[str, float]]:
    energy, flatness = _vocal_frame_features(vocals_path)
    if energy.size == 0 or flatness.size != energy.size:
        return []
    active = (energy > threshold_dbfs) & (
        flatness < spectral_flatness_threshold
    )
    if len(active) >= 3:
        active = np.convolve(
            np.pad(active.astype(np.int8), (1, 1)),
            np.ones(3, dtype=np.int8),
            mode="valid",
        ) > 0
    for row in spoken_intervals:
        try:
            spoken_start = float(row["start"])
            spoken_end = float(row["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid spoken-word interval: {row!r}") from exc
        if (
            not math.isfinite(spoken_start)
            or not math.isfinite(spoken_end)
            or spoken_end <= spoken_start
        ):
            raise RuntimeError(f"Invalid spoken-word interval: {row!r}")
        start_frame = max(0, int(math.floor((spoken_start - 0.12) * 100)))
        end_frame = min(
            len(active),
            int(math.ceil((spoken_end + 0.12) * 100)),
        )
        active[start_frame:end_frame] = False
    transitions = np.diff(np.pad(active.astype(np.int8), (1, 1)))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    bursts: list[dict[str, float | str]] = []
    for start_frame, end_frame in zip(starts, ends):
        start = float(start_frame / 100)
        end = min(video_duration, float(end_frame / 100))
        duration = end - start
        if not minimum_duration <= duration <= maximum_duration:
            continue
        bursts.append(
            {
                "start": start,
                "end": end,
                "classification": "Genuine Non-Verbal Expression",
            }
        )
    return bursts


def _speech_suppression_envelope(
    video_duration: float,
    subtitle_intervals: list[dict],
    vad_intervals: list[dict[str, float]],
    *,
    sample_rate: int = 100,
    exempt_intervals: list[dict[str, float]] | None = None,
) -> np.ndarray:
    if video_duration <= 0:
        raise ValueError(f"Video duration must be positive, got {video_duration}.")
    if sample_rate <= 0:
        raise ValueError(f"Mask sample rate must be positive, got {sample_rate}.")
    sample_count = max(1, int(math.ceil(video_duration * sample_rate)))
    ranges = _speech_suppression_ranges(
        video_duration,
        subtitle_intervals,
        vad_intervals,
        sample_rate,
        exempt_intervals,
    )
    depth_db = ORIGINAL_SPEECH_SUPPRESSION_DB
    suppression_gain = 10 ** (-depth_db / 20.0)
    envelope = np.ones(sample_count, dtype=np.float32)
    attack_samples = max(1, int(round(
        sample_rate * ORIGINAL_SPEECH_SUPPRESSION_ATTACK_MS / 1000.0
    )))
    hold_samples = max(0, int(round(
        sample_rate * ORIGINAL_SPEECH_SUPPRESSION_HOLD_MS / 1000.0
    )))
    release_samples = max(1, int(round(
        sample_rate * ORIGINAL_SPEECH_SUPPRESSION_RELEASE_MS / 1000.0
    )))
    for start_sample, end_sample in ranges:
        release_start = min(sample_count, end_sample + hold_samples)
        envelope[start_sample:release_start] = suppression_gain
        attack_start = max(0, start_sample - attack_samples)
        if attack_start < start_sample:
            positions = np.arange(attack_start, start_sample, dtype=np.float32)
            ramp = _suppression_ramp_gain(
                positions, attack_start, attack_samples, depth_db, True
            )
            envelope[attack_start:start_sample] = np.minimum(
                envelope[attack_start:start_sample], ramp
            )
        release_end = min(sample_count, release_start + release_samples)
        if release_start < release_end:
            positions = np.arange(release_start, release_end, dtype=np.float32)
            ramp = _suppression_ramp_gain(
                positions, release_start, release_samples, depth_db, False
            )
            envelope[release_start:release_end] = np.minimum(
                envelope[release_start:release_end], ramp
            )
    return envelope


def _speech_suppression_ranges(
    video_duration: float,
    subtitle_intervals: list[dict],
    vad_intervals: list[dict[str, float]],
    sample_rate: int,
    exempt_intervals: list[dict[str, float]] | None = None,
) -> list[tuple[int, int]]:
    sample_count = max(1, int(math.ceil(video_duration * sample_rate)))
    ranges = []
    for row, dilation_ms in [
        *((interval, ORIGINAL_SPEECH_MASK_DILATION_MS) for interval in subtitle_intervals),
        *((interval, 0) for interval in vad_intervals),
    ]:
        try:
            start = float(row["start"])
            end = float(row["end"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid original speech interval: {row!r}") from exc
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise RuntimeError(f"Invalid original speech interval: {row!r}")
        dilation = dilation_ms / 1000.0
        start_sample = max(0, int(math.floor((start - dilation) * sample_rate)))
        end_sample = min(
            sample_count,
            int(math.ceil((end + dilation) * sample_rate)),
        )
        if start_sample < end_sample:
            ranges.append((start_sample, end_sample))
    merged = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    exemptions = []
    for row in exempt_intervals or []:
        try:
            start = max(0, int(math.floor(float(row["start"]) * sample_rate)))
            end = min(
                sample_count,
                int(math.ceil(float(row["end"]) * sample_rate)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(f"Invalid speech-suppression exemption: {row!r}") from exc
        if start < end:
            exemptions.append((start, end))
    for exempt_start, exempt_end in sorted(exemptions):
        remainder = []
        for start, end in merged:
            if exempt_end <= start or exempt_start >= end:
                remainder.append((start, end))
                continue
            if start < exempt_start:
                remainder.append((start, exempt_start))
            if exempt_end < end:
                remainder.append((exempt_end, end))
        merged = remainder
    return merged


def _write_speech_suppression_envelope(
    path: Path,
    video_duration: float,
    subtitle_intervals: list[dict],
    vad_intervals: list[dict[str, float]],
    sample_rate: int,
    exempt_intervals: list[dict[str, float]] | None = None,
) -> None:
    sample_count = max(1, int(math.ceil(video_duration * sample_rate)))
    ranges = _speech_suppression_ranges(
        video_duration,
        subtitle_intervals,
        vad_intervals,
        sample_rate,
        exempt_intervals,
    )
    depth_db = ORIGINAL_SPEECH_SUPPRESSION_DB
    suppression_gain = 10 ** (-depth_db / 20.0)
    attack_samples = max(1, int(round(
        sample_rate * ORIGINAL_SPEECH_SUPPRESSION_ATTACK_MS / 1000.0
    )))
    hold_samples = max(0, int(round(
        sample_rate * ORIGINAL_SPEECH_SUPPRESSION_HOLD_MS / 1000.0
    )))
    release_samples = max(1, int(round(
        sample_rate * ORIGINAL_SPEECH_SUPPRESSION_RELEASE_MS / 1000.0
    )))
    block_size = sample_rate * 10
    with sf.SoundFile(
        str(path),
        mode="w",
        samplerate=sample_rate,
        channels=1,
        subtype="PCM_16",
    ) as output:
        for block_start in range(0, sample_count, block_size):
            block_end = min(sample_count, block_start + block_size)
            envelope = np.ones(block_end - block_start, dtype=np.float32)
            for start, end in ranges:
                release_start = min(sample_count, end + hold_samples)
                flat_start = max(start, block_start)
                flat_end = min(release_start, block_end)
                if flat_start < flat_end:
                    envelope[flat_start - block_start:flat_end - block_start] = (
                        suppression_gain
                    )
                # Fade down before speech starts (absolute positions so the
                # ramp stays continuous across block boundaries).
                attack_start = max(0, start - attack_samples)
                ramp_lo = max(attack_start, block_start)
                ramp_hi = min(start, block_end)
                if ramp_lo < ramp_hi:
                    positions = np.arange(ramp_lo, ramp_hi, dtype=np.float32)
                    ramp = _suppression_ramp_gain(
                        positions, attack_start, attack_samples, depth_db, True
                    )
                    begin, finish = ramp_lo - block_start, ramp_hi - block_start
                    envelope[begin:finish] = np.minimum(envelope[begin:finish], ramp)
                # Slow, constant-dB fade back up after the line ends.
                ramp_lo = max(release_start, block_start)
                ramp_hi = min(release_start + release_samples, block_end, sample_count)
                if ramp_lo < ramp_hi:
                    positions = np.arange(ramp_lo, ramp_hi, dtype=np.float32)
                    ramp = _suppression_ramp_gain(
                        positions, release_start, release_samples, depth_db, False
                    )
                    begin, finish = ramp_lo - block_start, ramp_hi - block_start
                    envelope[begin:finish] = np.minimum(envelope[begin:finish], ramp)
            output.write(envelope)


def _write_vocal_passthrough_mask(
    path: Path,
    video_duration: float,
    intervals: list[dict[str, float]],
    sample_rate: int,
    *,
    source_vocals_path: Path | None = None,
    dubbed_vocals_path: Path | None = None,
    crossfade_ms: float = 30.0,
    target_gain_db: float = -3.0,
) -> None:
    sample_count = max(1, int(math.ceil(video_duration * sample_rate)))
    if crossfade_ms < 0 or not math.isfinite(crossfade_ms):
        raise ValueError("Non-verbal crossfade duration must be non-negative.")
    ranges: list[tuple[int, int, float]] = []
    global_dialogue_rms = 0.0
    if source_vocals_path is not None and dubbed_vocals_path is not None:
        with sf.SoundFile(str(dubbed_vocals_path), mode="r") as dialogue:
            if dialogue.samplerate != sample_rate:
                raise RuntimeError(
                    "TTS dialogue and the non-verbal mask must use the same sample rate."
                )
            frame_samples = max(1, int(round(sample_rate * 0.01)))
            sum_squares = 0.0
            voiced_samples = 0
            while True:
                block = dialogue.read(
                    frame_samples * 1000,
                    dtype="float32",
                    always_2d=True,
                )
                if len(block) == 0:
                    break
                block = sanitize_audio_array(block)
                frame_count = int(math.ceil(len(block) / frame_samples))
                padded = np.pad(
                    block,
                    ((0, frame_count * frame_samples - len(block)), (0, 0)),
                )
                frames = padded.reshape(
                    frame_count,
                    frame_samples,
                    dialogue.channels,
                )
                frame_rms = np.sqrt(
                    np.mean(np.square(frames, dtype=np.float64), axis=(1, 2))
                )
                active_frames = frame_rms >= 10 ** (-50.0 / 20.0)
                if np.any(active_frames):
                    sum_squares += float(
                        np.sum(
                            np.square(
                                frames[active_frames],
                                dtype=np.float64,
                            )
                        )
                    )
                    voiced_samples += int(
                        np.count_nonzero(active_frames)
                        * frame_samples
                        * dialogue.channels
                    )
            if voiced_samples:
                global_dialogue_rms = math.sqrt(sum_squares / voiced_samples)
    if source_vocals_path is not None:
        source, source_rate = read_audio_cached(source_vocals_path)
        if source_rate != sample_rate or source.shape[1] not in (1, 2):
            raise RuntimeError(
                "Non-verbal vocal passthrough requires the source vocal sample rate."
            )
        dialogue = (
            sf.SoundFile(str(dubbed_vocals_path), mode="r")
            if dubbed_vocals_path is not None
            else None
        )
        try:
            for row in intervals:
                start = max(
                    0,
                    int(math.floor(float(row["start"]) * sample_rate)),
                )
                end = min(
                    sample_count,
                    len(source),
                    int(math.ceil(float(row["end"]) * sample_rate)),
                )
                if start >= end:
                    continue
                if row.get("unit_gain"):
                    # Round-15 engine 1: chant/naat span -> unity gain so
                    # the original melodic vocal passes through at 0 dB.
                    ranges.append((start, end, 1.0))
                    continue
                original = source[start:end]
                if not original.size:
                    continue
                source_rms = float(
                    np.sqrt(np.mean(np.square(original, dtype=np.float64)))
                )
                if source_rms <= 1e-8:
                    continue
                reference_rms = global_dialogue_rms
                if dialogue is not None:
                    dialogue.seek(min(start, len(dialogue)))
                    nearby = dialogue.read(
                        min(end - start, max(0, len(dialogue) - start)),
                        dtype="float32",
                        always_2d=True,
                    )
                    local_rms = (
                        float(np.sqrt(np.mean(np.square(nearby, dtype=np.float64))))
                        if nearby.size
                        else 0.0
                    )
                    if local_rms > 1e-5:
                        reference_rms = local_rms
                if reference_rms <= 1e-8:
                    reference_rms = source_rms
                gain = (
                    reference_rms
                    * 10 ** (target_gain_db / 20.0)
                    / source_rms
                )
                ranges.append((start, end, gain))
        finally:
            if dialogue is not None:
                dialogue.close()
    else:
        ranges = [
            (
                max(0, int(math.floor(float(row["start"]) * sample_rate))),
                min(
                    sample_count,
                    int(math.ceil(float(row["end"]) * sample_rate)),
                ),
                1.0,
            )
            for row in intervals
        ]
    # Round-14 zero-crossing splice (additive, gated): snap every nonverbal
    # passthrough interval boundary to the nearest waveform zero crossing on
    # the dubbed dialogue within +-5 ms before the 30 ms crossfade fades in.
    try:
        from config import ENABLE_ZERO_CROSSING_SPLICE as _tr14_zc_on
        if _tr14_zc_on and dubbed_vocals_path is not None and ranges:
            import soundfile as _tr14_sf
            from acoustic_mastery import snap_zero_crossing as _tr14_snap
            with _tr14_sf.SoundFile(str(dubbed_vocals_path), mode="r") as _tr14_f:
                _tr14_dub_rate = int(_tr14_f.samplerate) or sample_rate
                _tr14_dub_audio = _tr14_f.read(dtype="float32", always_2d=True)
            _tr14_dub_mono = (
                _tr14_dub_audio.mean(axis=1)
                if getattr(_tr14_dub_audio, "ndim", 1) > 1
                else _tr14_dub_audio
            )
            _tr14_snapped = []
            for _row in ranges:
                try:
                    _s = int(_row[0])
                    _e = int(_row[1])
                except (TypeError, ValueError, IndexError):
                    _tr14_snapped.append(_row)
                    continue
                _s2 = int(
                    _tr14_snap(_tr14_dub_mono, _s, _tr14_dub_rate, max_ms=5.0)
                )
                _e2 = int(
                    _tr14_snap(_tr14_dub_mono, _e, _tr14_dub_rate, max_ms=5.0)
                )
                if _e2 <= _s2:
                    _s2, _e2 = _s, _e
                if len(_row) >= 3:
                    _tr14_snapped.append((_s2, _e2, _row[2]))
                else:
                    _tr14_snapped.append((_s2, _e2))
            ranges = _tr14_snapped
            del _tr14_dub_audio, _tr14_dub_mono
    except Exception as _tr14_exc:
        audio_realism.bump("round14_hook_fallbacks")
        audio_realism.warn(
            f"Round-14 nonverbal interval snap hook fallback "
            f"({type(_tr14_exc).__name__}: {_tr14_exc})."
        )
    block_size = sample_rate * 10
    fade_samples = int(round(sample_rate * crossfade_ms / 1000.0))
    with sf.SoundFile(
        str(path),
        mode="w",
        samplerate=sample_rate,
        channels=1,
        subtype="FLOAT",
    ) as output:
        for block_start in range(0, sample_count, block_size):
            block_end = min(sample_count, block_start + block_size)
            mask = np.zeros(block_end - block_start, dtype=np.float32)
            for start, end, gain in ranges:
                local_start = max(start, block_start)
                local_end = min(end, block_end)
                if local_start < local_end:
                    sample_positions = np.arange(
                        local_start,
                        local_end,
                        dtype=np.float32,
                    )
                    envelope = np.full(
                        len(sample_positions),
                        gain,
                        dtype=np.float32,
                    )
                    if fade_samples:
                        fade_in = np.clip(
                            (sample_positions - start + 1) / fade_samples,
                            0.0,
                            1.0,
                        )
                        fade_out = np.clip(
                            (end - sample_positions) / fade_samples,
                            0.0,
                            1.0,
                        )
                        envelope *= np.minimum(
                            0.5 - 0.5 * np.cos(np.pi * fade_in),
                            0.5 - 0.5 * np.cos(np.pi * fade_out),
                        )
                    local_slice = slice(
                        local_start - block_start,
                        local_end - block_start,
                    )
                    mask[local_slice] = np.maximum(mask[local_slice], envelope)
            output.write(mask)


def _scene_voice_filters(
    acoustic_profiles: list[dict],
    video_duration: float,
    room_ir_input_index: int | None = None,
    *,
    cleanup: bool = True,
) -> tuple[str, dict]:
    """Return a guarded dialogue HPF/presence chain and its status.

    Stage 6 already applies a gentle zero-phase Python HPF to each TTS line.
    This Stage 9 FFmpeg HPF is only a fallback for runs where no upstream HPF
    was applied (for example, missing SciPy). When needed it uses one pole, not
    FFmpeg's steeper two-pole default, to avoid thinning vocal warmth.
    """
    del acoustic_profiles, video_duration, room_ir_input_index
    status = {
        "applied": False,
        "reason": "skipped_fallback_graph",
        "upstream_stage6_stage7_hpf": False,
    }
    try:
        if not cleanup or not shutil.which("ffmpeg"):
            status["reason"] = (
                "cleanup_disabled" if not cleanup else "ffmpeg_unavailable"
            )
            return "[dialogue]anull[voice];", status
        counters = audio_realism.snapshot().get("counters", {})
        upstream_applied = int(counters.get("highpass_applied", 0) or 0) > 0
        upstream_filter_failures = (
            int(counters.get("highpass_filter_failures", 0) or 0) > 0
        )
        # Silent/short clips are intentionally skipped upstream and must not
        # trigger a global Stage 9 filter. Only missing/failed filters do.
        apply_hpf = (not upstream_applied) or upstream_filter_failures
        status["upstream_stage6_stage7_hpf"] = bool(upstream_applied)
        status["upstream_hpf_filter_failures"] = bool(upstream_filter_failures)
        parts: list[str] = []
        cutoff = _safe_mix_float(DIALOGUE_HIGHPASS_HZ, 75.0, 60.0, 100.0)
        treble = _safe_mix_float(TTS_PRESENCE_TREBLE_DB, 1.0, 0.0, 2.0)
        if cutoff > 0 and apply_hpf:
            # One pole is -6 dB/octave; avoid FFmpeg's default two-pole slope
            # when this filter is used as a fallback for upstream cleanup.
            parts.append(f"highpass=f={cutoff:.1f}:poles=1")
            status.update(
                {
                    "applied": True,
                    "reason": "stage9_ffmpeg_fallback_highpass",
                    "cutoff_hz": float(cutoff),
                    "poles": 1,
                }
            )
        elif cutoff > 0:
            status.update(
                {
                    "reason": "skipped_upstream_stage6_stage7_hpf_applied",
                    "cutoff_hz": float(cutoff),
                }
            )
        if treble > 0.01:
            # FFmpeg's treble filter uses a gentle fixed 3 kHz shelf.
            parts.append(f"treble=g={treble:.2f}")
            status["treble_db"] = float(treble)
            status["treble_center_hz"] = 3000.0
        chain = ",".join(parts) if parts else "anull"
        return f"[dialogue]{chain}[voice];", status
    except Exception as exc:
        status.update(
            {
                "applied": False,
                "reason": "filter_construction_exception",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )
        audio_realism.bump("audio_cleanup_fallbacks")
        audio_realism.warn(
            f"Dialogue high-pass/presence filter construction failed; using anull: "
            f"{type(exc).__name__}: {exc}"
        )
        return "[dialogue]anull[voice];", status


def _match_dialogue_acoustics(
    dialogue_path: Path,
    output_path: Path,
    acoustic_profiles: list[dict],
    video_duration: float,
    impulse_response: np.ndarray | None = None,
) -> Path:
    if not acoustic_profiles:
        return dialogue_path
    dialogue, sample_rate = sf.read(
        str(dialogue_path),
        dtype="float32",
        always_2d=True,
    )
    if sample_rate != AUDIO_RATE or dialogue.shape[1] != 2:
        raise RuntimeError(
            f"Acoustic matching requires stereo {AUDIO_RATE} Hz dialogue."
        )
    dialogue = sanitize_audio_array(dialogue)
    output = dialogue.copy()
    ordered = sorted(
        acoustic_profiles,
        key=lambda profile: (float(profile["start"]), float(profile["end"])),
    )
    for index, profile in enumerate(ordered):
        environment = str(profile.get("acoustic_env", "close_studio"))
        start = max(0.0, float(profile["start"]))
        end = min(video_duration, float(profile["end"]))
        if end <= start or environment == "close_studio":
            continue
        region_end = end
        if environment == "echo_room":
            next_starts = [
                float(next_profile["start"])
                for next_profile in ordered[index + 1 :]
                if float(next_profile["start"]) > end
            ]
            region_end = min(
                video_duration,
                end + 0.42,
                min(next_starts) if next_starts else video_duration,
            )
        start_sample = min(len(output), int(round(start * sample_rate)))
        end_sample = min(len(output), int(round(region_end * sample_rate)))
        if end_sample - start_sample < 16:
            continue
        source_region = dialogue[start_sample:end_sample]
        matched_region = apply_acoustic_matching(
            source_region,
            sample_rate,
            environment,
            impulse_response=impulse_response,
        )
        fade_samples = min(
            int(round(sample_rate * 0.01)),
            max(1, (end_sample - start_sample) // 2),
        )
        envelope = np.ones(end_sample - start_sample, dtype=np.float32)
        phase = np.linspace(0.0, np.pi / 2.0, fade_samples, dtype=np.float32)
        ramp = np.sin(phase) ** 2
        envelope[:fade_samples] = ramp
        envelope[-fade_samples:] = ramp[::-1]
        output[start_sample:end_sample] = (
            source_region * (1.0 - envelope[:, None])
            + matched_region * envelope[:, None]
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        str(output_path),
        sanitize_audio_array(output),
        sample_rate,
        subtype="PCM_16",
    )
    # Buffer hygiene: the matched full-episode float32 is on disk now.
    del output
    return output_path


def _measure_integrated_loudness_unsafe(audio_path: Path) -> tuple[str, float] | None:
    info = sf.info(str(audio_path))
    if info.duration > 600 or info.duration < 0.4:
        return None
    samples, sample_rate = sf.read(
        str(audio_path),
        dtype="float32",
        always_2d=True,
    )
    try:
        import pyloudnorm as pyln
    except ImportError:
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        return "rms_estimate_dbfs", 20 * math.log10(max(rms, 1e-8))
    meter = pyln.Meter(sample_rate)
    return "integrated_lufs", float(meter.integrated_loudness(samples))


def _measure_integrated_loudness(audio_path: Path) -> tuple[str, float] | None:
    try:
        return _measure_integrated_loudness_unsafe(audio_path)
    except Exception as exc:
        audio_realism.bump("mix_fallbacks")
        audio_realism.warn(f"LUFS measurement failed; using -70 dBFS estimate: {type(exc).__name__}: {exc}")
        return "rms_estimate_dbfs", -70.0


def _stage9_safe_write(output_path: Path, samples: np.ndarray) -> None:
    """Write finite stereo PCM; a second silent attempt never raises."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        sf.write(
            str(output_path),
            sanitize_audio_array(samples, channels=2),
            AUDIO_RATE,
            subtype="PCM_16",
        )
        return
    except Exception as exc:
        audio_realism.warn(
            f"Could not write {output_path} normally; writing finite silence: "
            f"{type(exc).__name__}: {exc}"
        )
    try:
        frames = max(1, int(np.asarray(samples).shape[0]))
        sf.write(
            str(output_path),
            np.zeros((frames, 2), dtype=np.float32),
            AUDIO_RATE,
            subtype="PCM_16",
        )
    except Exception as exc:
        audio_realism.warn(
            f"Could not write fallback silent WAV: {type(exc).__name__}: {exc}"
        )


def _compact_mix_summary(report: dict) -> dict:
    """Console-safe before/after mix and loudness summary."""
    try:
        before = report.get("before", {})
        after = report.get("after", {})
        mix = after.get("mix", {})
        return {
            "status": report.get("status"),
            "voice_cloning": False,
            "smoke_or_dry_run": bool(
                audio_realism.snapshot().get("run", {}).get("smoke_or_dry_run", False)
            ),
            "highpass_hz": report.get("settings", {}).get("dialogue_highpass_hz"),
            "highpass_status": report.get("dialogue_cleanup", {}).get("highpass_status"),
            "limiter_status": report.get("dialogue_cleanup", {}).get("limiter_status"),
            "loudnorm_status": report.get("normalization", {}).get("status"),
            "target_loudness_lufs": report.get("normalization", {}).get(
                "target_loudness_lufs"
            ),
            "measured_loudness": after.get("loudness_measurement"),
            "tts_vs_background_rms_db": before.get("tts_vs_background_rms_db"),
            "tts_vs_background_active_db": before.get("tts_vs_background_active_db"),
            "duck_swell_extra_db": (report.get("ducking", {}) or {}).get("swell_extra_db"),
            "duck_swell_frames": (report.get("ducking", {}) or {}).get("swell_frames"),
            "before_background_peak": before.get("background", {}).get("peak"),
            "before_dialogue_peak": before.get("dialogue", {}).get("peak"),
            "after_peak": mix.get("peak"),
            "after_peak_dbfs": mix.get("peak_dbfs"),
            "after_rms_dbfs": mix.get("rms_dbfs"),
            "clipped": mix.get("clipped"),
            "silent": mix.get("silent"),
            "fallback_used": report.get("fallback_used"),
            "fallbacks": report.get("fallbacks", [])[:10],
        }
    except Exception as exc:
        return {"status": "summary_error", "error": f"{type(exc).__name__}: {exc}"}


def _write_mix_diagnostics(output_path: Path, report: dict) -> Path | None:
    """Persist full Stage 9 diagnostics and print a compact summary."""
    try:
        destination = output_path.parent / "mix_loudness_diagnostics.json"
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, default=str),
            encoding="utf-8",
        )
        temporary.replace(destination)
        try:
            audio_realism.record_audio(
                "stage9",
                status=report.get("status", "ok"),
                fallback_used=bool(report.get("fallback_used")),
                highpass_hz=report.get("settings", {}).get("dialogue_highpass_hz"),
                highpass_status=report.get("dialogue_cleanup", {}).get("highpass_status"),
                limiter_status=report.get("dialogue_cleanup", {}).get("limiter_status"),
                loudnorm_status=report.get("normalization", {}).get("status"),
                target_loudness_lufs=report.get("normalization", {}).get(
                    "target_loudness_lufs"
                ),
                measured_loudness=report.get("after", {}).get("loudness_measurement"),
                before_peak=report.get("before", {}).get("dialogue", {}).get("peak"),
                after_peak=report.get("after", {}).get("mix", {}).get("peak"),
                before_rms=report.get("before", {}).get("dialogue", {}).get("rms"),
                after_rms=report.get("after", {}).get("mix", {}).get("rms"),
                tts_vs_background_rms_db=report.get("before", {}).get(
                    "tts_vs_background_rms_db"
                ),
                tts_vs_background_active_db=report.get("before", {}).get(
                    "tts_vs_background_active_db"
                ),
                clipped=report.get("after", {}).get("mix", {}).get("clipped"),
                silent=report.get("after", {}).get("mix", {}).get("silent"),
                voice_cloning=False,
            )
        except Exception:
            pass
        print(
            "AUDIO_MIX_SUMMARY "
            + json.dumps(
                _compact_mix_summary(report),
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            ),
            flush=True,
        )
        return destination
    except Exception as exc:
        audio_realism.warn(
            f"Could not write Stage 9 mix diagnostics: {type(exc).__name__}: {exc}"
        )
        return None


def _k_weighted_mean_square(
    block: np.ndarray, sample_rate: int
) -> tuple[float, str]:
    """BS.1770 K-weighted mean square (L+R, weights 1.0). Fallback: plain RMS."""
    if block.size == 0:
        return 0.0, "empty"
    if sample_rate != 48000:
        return float(np.mean(np.square(block, dtype=np.float64))), "rms_fallback_sr"
    try:
        from scipy.signal import lfilter

        shelf_b = (1.53512485958697, -2.69169618940638, 1.19839281085285)
        shelf_a = (1.0, -1.69065929318241, 0.73248077421585)
        hpf_b = (1.0, -2.0, 1.0)
        hpf_a = (1.0, -1.99004745483398, 0.99007225036621)
        total = 0.0
        for channel in range(block.shape[1]):
            weighted = lfilter(shelf_b, shelf_a, block[:, channel])
            weighted = lfilter(hpf_b, hpf_a, weighted)
            total += float(np.mean(np.square(weighted, dtype=np.float64)))
        return total, "k_weighted_48k"
    except Exception:
        return float(np.mean(np.square(block, dtype=np.float64))), "rms_fallback"


def _gap_silence_metrics(block: np.ndarray) -> tuple[int, float]:
    """Longest exact-zero run (samples) and RMS dBFS of one gap block."""
    if block.size == 0:
        return 0, -160.0
    mono = np.mean(np.abs(block), axis=1)
    zeros = mono == 0.0
    longest = 0
    if zeros.any():
        padded = np.concatenate(
            (
                np.zeros(1, dtype=np.int8),
                zeros.astype(np.int8),
                np.zeros(1, dtype=np.int8),
            )
        )
        edges = np.diff(padded)
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)
        if len(starts):
            longest = int(np.max(ends - starts))
    mean_square = float(np.mean(np.square(block, dtype=np.float64)))
    rms_dbfs = (
        20.0 * math.log10(math.sqrt(mean_square)) if mean_square > 0.0 else -160.0
    )
    return longest, rms_dbfs


def _run_mix_qa(
    output_path: Path,
    subtitle_intervals: list[dict],
    video_duration: float,
    target_lufs: float,
    loudness_info: dict,
) -> dict:
    """Spec (audio_mixing_logic_spec.md section 5.3) report-only mix QA.

    Checks: per-line loudness spread (QA-4), gap digital-silence (QA-5),
    overlap geometry (QA-6), integrated-vs-target (QA-13). Additive fields for
    mix_loudness_diagnostics.json. Never raises; flags ride the report.
    """
    qa: dict = {"schema": "mix_qa_v1", "status": "ok", "checks": {}, "notes": []}
    try:
        intervals: list[tuple[float, float]] = []
        for row in subtitle_intervals or []:
            try:
                start = float(row.get("start"))
                end = float(row.get("end"))
            except (AttributeError, TypeError, ValueError):
                continue
            if math.isfinite(start) and math.isfinite(end) and end > start:
                intervals.append((start, end))
        intervals.sort()

        max_overlap = 0.0
        for (_, first_end), (second_start, _) in zip(intervals, intervals[1:]):
            if second_start < first_end:
                max_overlap = max(max_overlap, first_end - second_start)
        qa["checks"]["max_overlap_ms"] = round(max_overlap * 1000.0, 1)
        qa["checks"]["overlap_within_120ms"] = bool(max_overlap <= 0.120 + 1e-9)

        gaps: list[tuple[float, float]] = []
        cursor = 0.0
        for start, end in intervals:
            if start - cursor >= 0.300:
                gaps.append((cursor, start))
            cursor = max(cursor, end)
        if video_duration - cursor >= 0.300:
            gaps.append((cursor, float(video_duration)))

        line_loudness: list[float] = []
        gap_flags: list[dict] = []
        with sf.SoundFile(str(output_path), "r") as source:
            sample_rate = max(1, int(source.samplerate))
            for start, end in intervals:
                first_sample = max(0, int(round(start * sample_rate)))
                last_sample = int(round(end * sample_rate))
                if last_sample <= first_sample:
                    continue
                source.seek(first_sample)
                block = source.read(
                    last_sample - first_sample, dtype="float32", always_2d=True
                )
                if block.size == 0:
                    continue
                mean_square, _method = _k_weighted_mean_square(block, sample_rate)
                line_loudness.append(
                    -0.691 + 10.0 * math.log10(mean_square)
                    if mean_square > 1e-12
                    else -70.0
                )
            for gap_start, gap_end in gaps:
                first_sample = max(0, int(round(gap_start * sample_rate)))
                last_sample = int(round(gap_end * sample_rate))
                if last_sample <= first_sample:
                    continue
                source.seek(first_sample)
                block = source.read(
                    last_sample - first_sample, dtype="float32", always_2d=True
                )
                zero_run, rms_dbfs = _gap_silence_metrics(block)
                if zero_run / sample_rate > 0.030 or rms_dbfs < -70.0:
                    gap_flags.append(
                        {
                            "start_s": round(gap_start, 3),
                            "end_s": round(gap_end, 3),
                            "zero_run_s": round(zero_run / sample_rate, 3),
                            "rms_dbfs": round(rms_dbfs, 2),
                        }
                    )

        if line_loudness:
            import numpy as _np

            values = _np.asarray(line_loudness, dtype=_np.float64)
            spread = float(
                _np.percentile(values, 95) - _np.percentile(values, 5)
            )
            qa["checks"]["line_count"] = int(len(values))
            qa["checks"]["line_loudness_p95_p5_lu"] = round(spread, 2)
            qa["checks"]["line_loudness_spread_ok"] = bool(spread <= 6.0)
        else:
            qa["notes"].append("no_line_windows")

        qa["checks"]["gap_flags"] = gap_flags
        qa["checks"]["gap_silence_ok"] = not gap_flags

        method = str((loudness_info or {}).get("method") or "")
        value = (loudness_info or {}).get("value")
        if value is not None and "rms_estimate" not in method:
            try:
                integrated = float(value)
            except (TypeError, ValueError):
                integrated = None
            if integrated is not None and math.isfinite(integrated):
                qa["checks"]["integrated_lufs"] = round(integrated, 2)
                qa["checks"]["integrated_within_0_5lu"] = bool(
                    abs(integrated - float(target_lufs)) <= 0.5
                )
        if "integrated_within_0_5lu" not in qa["checks"]:
            qa["notes"].append("integrated_not_comparable")

        qa["flagged"] = [
            name
            for name, ok in qa["checks"].items()
            if isinstance(ok, bool) and not ok
        ]
        print(
            "Mix QA: line spread="
            + str(qa["checks"].get("line_loudness_p95_p5_lu", "n/a"))
            + " LU; max overlap="
            + str(qa["checks"].get("max_overlap_ms", "n/a"))
            + " ms; gap flags="
            + str(len(gap_flags))
            + "; flagged="
            + (",".join(qa["flagged"]) if qa["flagged"] else "none"),
            flush=True,
        )
    except Exception as exc:
        return {
            "schema": "mix_qa_v1",
            "status": "unavailable",
            "error": f"{type(exc).__name__}: {exc}",
        }
    return qa


def _write_fallback_mix(
    background_path: Path,
    dubbed_vocals_path: Path,
    video_duration: float,
    output_path: Path,
) -> Path:
    """Finite stereo PCM fallback when stems or FFmpeg mixing are unusable."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = _safe_duration(video_duration)
    frames = max(1, int(duration * AUDIO_RATE))
    background_gain = 0.72
    dialogue_gain = _safe_mix_float(TTS_PRESENCE_GAIN, 1.12, 0.80, 1.35)

    def _load_stem(path_value: Path) -> np.ndarray:
        try:
            samples, rate = sf.read(
                str(path_value), dtype="float32", always_2d=True
            )
            samples = sanitize_audio_array(samples, channels=2)
            rate = max(1, int(rate))
            if rate != AUDIO_RATE:
                divisor = math.gcd(rate, AUDIO_RATE)
                samples = sanitize_audio_array(
                    resample_poly(
                        samples,
                        AUDIO_RATE // divisor,
                        rate // divisor,
                        axis=0,
                    ),
                    channels=2,
                )
            if samples.shape[0] < frames:
                samples = np.pad(
                    samples,
                    ((0, frames - samples.shape[0]), (0, 0)),
                    mode="constant",
                )
            else:
                samples = samples[:frames]
            return sanitize_audio_array(samples, channels=2)
        except Exception as exc:
            audio_realism.bump("mix_fallbacks")
            audio_realism.bump("audio_cleanup_fallbacks")
            audio_realism.warn(
                f"Missing/unusable stem {path_value}; using silence: "
                f"{type(exc).__name__}: {exc}"
            )
            return np.zeros((frames, 2), dtype=np.float32)

    background = _load_stem(background_path)
    # Never mix the raw/separated source vocal stem as a background fallback.
    if background_path.name == "vocals.wav":
        audio_realism.warn(
            "Fallback background is vocals.wav; replacing it with silence to "
            "avoid leaking original dialogue."
        )
        background = np.zeros_like(background, dtype=np.float32)
    dialogue = _load_stem(dubbed_vocals_path)
    before_background = audio_realism.audio_check(
        background, AUDIO_RATE, label="fallback_background"
    )
    before_dialogue = audio_realism.audio_check(
        dialogue, AUDIO_RATE, label="fallback_dialogue"
    )
    mixed = background_gain * background + dialogue_gain * dialogue
    try:
        limited, limiter_status = soft_limit_audio(
            mixed,
            ceiling=_safe_mix_float(FINAL_PEAK_LIMIT, 0.891, 0.70, 0.99),
            knee=_safe_mix_float(FINAL_PEAK_LIMIT, 0.891, 0.70, 0.99) * 0.90,
            label="stage9_fallback_mix",
        )
        mixed = sanitize_audio_array(limited, channels=2)
        if limiter_status.get("applied"):
            audio_realism.bump("peak_limited_clips")
        if str(limiter_status.get("reason", "")).startswith("limiter_exception"):
            audio_realism.bump("peak_limit_fallbacks")
    except Exception as exc:
        limiter_status = {
            "applied": False,
            "reason": "fallback_mix_limiter_exception",
            "error": f"{type(exc).__name__}: {exc}",
        }
        safety_ceiling = _safe_mix_float(FINAL_PEAK_LIMIT, 0.891, 0.70, 0.99)
        mixed = sanitize_audio_array(
            np.clip(mixed, -safety_ceiling, safety_ceiling), channels=2
        )
        audio_realism.bump("peak_limit_fallbacks")
    _stage9_safe_write(output_path, mixed)
    # Buffer hygiene: the fallback mix float32 is on disk now.
    del mixed
    after = _streaming_audio_metrics(output_path, "fallback_final_mix")
    relative_rms_db = _relative_db(
        before_dialogue.get("rms", 0.0), before_background.get("rms", 0.0)
    )
    presence_db = 20.0 * math.log10(max(dialogue_gain, 1e-8))
    report = {
        "schema": "stage9_mix_loudness_diagnostics_v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "finite_pcm_fallback",
        "fallback_used": True,
        "voice_cloning": False,
        "settings": {
            "tts_highpass_hz": float(TTS_HIGHPASS_HZ),
            "dialogue_highpass_hz": float(DIALOGUE_HIGHPASS_HZ),
            "tts_presence_gain": float(dialogue_gain),
            "background_duck_depth_db": float(BACKGROUND_DUCK_DEPTH_DB),
            "target_loudness_lufs": float(TARGET_LOUDNESS_LUFS),
            "final_true_peak_dbtp": float(FINAL_TRUE_PEAK_DBTP),
            "final_peak_limit": float(FINAL_PEAK_LIMIT),
        },
        "before": {
            "background": before_background,
            "dialogue": before_dialogue,
            "tts_vs_background_rms_db": relative_rms_db,
            "tts_vs_background_active_db": (
                float(round(relative_rms_db + presence_db, 2))
                if relative_rms_db is not None
                else None
            ),
        },
        "dialogue_cleanup": {
            "highpass_status": "stage6_stage7_guarded",
            "limiter_status": limiter_status,
        },
        "normalization": {
            "status": "skipped_finite_pcm_fallback",
            "fallback_used": True,
            "target_loudness_lufs": float(TARGET_LOUDNESS_LUFS),
        },
        "after": {
            "mix": after,
            "loudness_measurement": {
                "method": "rms_estimate_dbfs",
                "value": after.get("rms_dbfs"),
                "note": "No loudnorm in finite PCM fallback.",
            },
        },
        "fallbacks": ["stage9_ffmpeg_or_filter_failure", "finite_pcm_mix"],
        "clipped": bool(after.get("clipped")),
        "silent": bool(after.get("silent")),
    }
    _write_mix_diagnostics(output_path, report)
    try:
        audio_realism.record(
            "final_mix",
            final_seconds=float(round(frames / AUDIO_RATE, 4)),
            fallback_used=True,
            clip_check=after,
            target_loudness_lufs=float(TARGET_LOUDNESS_LUFS),
            voice_cloning=False,
        )
        audio_realism.write_report(
            output_path.parent.parent / "audio_realism_diagnostics.json"
        )
    except Exception as exc:
        audio_realism.warn(
            f"Could not finalize Stage 9 fallback diagnostics: "
            f"{type(exc).__name__}: {exc}"
        )
    return output_path


def _auto_background_margin_trim_db(
    speech_metrics: dict,
    background_metrics: dict,
    *,
    target_margin_db: float | None = None,
) -> float:
    """Auto background clarity margin (cycle 2 stage 9).

    Keeps the background bed at least ``target_margin_db`` (default
    AHSAN_TTS_BG_MARGIN_DB, 5.0 dB, clamped to [0, 6]) below the dialogue
    RMS. Returns a non-positive trim in [-6.0, 0.0] dB; 0.0 when the bed is
    already far enough down or metrics are unusable. Never raises.
    """
    try:
        if target_margin_db is None:
            try:
                target_margin_db = float(
                    os.environ.get("AHSAN_TTS_BG_MARGIN_DB", "5.0")
                )
            except (TypeError, ValueError):
                target_margin_db = 5.0
        margin = max(0.0, min(6.0, float(target_margin_db)))
        speech_rms = float(speech_metrics.get("rms", 0.0) or 0.0)
        background_rms = float(background_metrics.get("rms", 0.0) or 0.0)
        if speech_rms <= 1e-8 or background_rms <= 1e-8:
            return 0.0
        speech_db = 20.0 * math.log10(speech_rms)
        background_db = 20.0 * math.log10(background_rms)
        shortfall_db = background_db - (speech_db - margin)
        trim_db = -max(0.0, min(6.0, shortfall_db))
        return float(round(trim_db, 2))
    except Exception:
        return 0.0


def _auto_tts_gain_db(
    speech_metrics: dict,
    background_metrics: dict,
) -> float:
    """Auto TTS-vs-background gain (audit: -19.3 LUFS / dynamic loudnorm).

    Boosts the dialogue so it sits at least TTS_TARGET_BG_MARGIN_DB above the
    background bed, capped at TTS_AUTO_GAIN_MAX_DB, plus the static
    TTS_VOCAL_GAIN_DB trim. Returns 0.0 when disabled or metrics unusable.
    Never raises; result clamped to [-24, +24] dB.
    """
    try:
        if not ENABLE_AUTO_TTS_BG_GAIN:
            return 0.0
        speech_rms = float(speech_metrics.get("rms", 0.0) or 0.0)
        background_rms = float(background_metrics.get("rms", 0.0) or 0.0)
        if speech_rms <= 1e-8 or background_rms <= 1e-8:
            return 0.0
        speech_db = 20.0 * math.log10(speech_rms)
        background_db = 20.0 * math.log10(background_rms)
        needed = float(TTS_TARGET_BG_MARGIN_DB) - (speech_db - background_db)
        auto = max(0.0, min(float(TTS_AUTO_GAIN_MAX_DB), needed))
        total = auto + float(TTS_VOCAL_GAIN_DB)
        return float(round(max(-24.0, min(24.0, total)), 2))
    except Exception:
        return 0.0


def _background_channels(background_path) -> int:
    """Channel count of the background bed (dual-mono audit guard)."""
    try:
        return int(sf.info(str(background_path)).channels)
    except Exception:
        return 0


# ----- Round-11 theatrical helpers (additive; never raise; gated) -----


def _theatrical_crowd_rows() -> list:
    """Load Stage 4's crowd_intervals.json (empty list when unavailable)."""
    try:
        path = STAGE_DIRS["profile"] / "crowd_intervals.json"
        if not path.is_file():
            return []
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            return []
        usable = []
        for row in rows[:64]:
            if not isinstance(row, dict):
                continue
            try:
                start = float(row.get("start", -1.0))
                end = float(row.get("end", -1.0))
            except (TypeError, ValueError):
                continue
            if start >= 0.0 and end > start:
                usable.append((start, end))
        return usable
    except Exception:
        return []


def _theatrical_crowd_enable_expr(rows: list) -> str:
    """FFmpeg enable expression for crowd windows ('' when none/unusable)."""
    try:
        if not rows:
            return ""
        if len(rows) > 8:
            rows = rows[:8]
        terms = [
            f"between(t,{round(max(0.0, start), 3)},{round(end, 3)})"
            for start, end in rows
        ]
        return "+".join(terms)
    except Exception:
        return ""


def _theatrical_spectral_ducked_fragment(duck_source: str) -> str:
    """Mid-band (300 Hz-4.5 kHz) duck of the bed driven by the same 25 ms
    look-ahead gain envelope; sub-280 Hz bass and >4.7 kHz air stay at full
    impact.  Returns the exact original broadband fragment on any doubt."""
    original = f"{duck_source}[gain]amultiply[ducked];"
    try:
        if not duck_source:
            return original
        return (
            f"{duck_source}asplit=2[bg_full][bg_src];"
            "[bg_src]highpass=f=300,lowpass=f=4500[bg_band];"
            "[bg_band][gain]amultiply[bg_band_ducked];"
            "[bg_full]asplit=2[bg_lo_src][bg_hi_src];"
            "[bg_lo_src]lowpass=f=280[bg_sub];"
            "[bg_hi_src]highpass=f=4700[bg_air];"
            "[bg_sub][bg_air][bg_band_ducked]"
            "amix=inputs=3:duration=first:normalize=0[ducked];"
        )
    except Exception:
        return original


def _build_mix_filter_graph(
    *,
    video_duration: float,
    source_suppression_filter: str,
    background_label: str,
    gain_input_index: int,
    room_tone_input_index: int | None,
    dialogue_mix_label: str,
    nonverbal_filter: str,
    room_tone_mix_filter: str,
    variant: str,
    background_margin_db: float = 0.0,
    tts_gain_db: float = 0.0,
) -> tuple[str, dict]:
    """Build one FFmpeg graph with progressively fewer optional filters."""
    cleanup = variant == "primary"
    # Round-11 theatrical variant state (additive; base variants unchanged).
    # Duck/source fragments are computed after duck_source is bound (below).
    _tr_crowd_expr = (
        _theatrical_crowd_enable_expr(_theatrical_crowd_rows())
        if variant == "crowd_alive" and ENABLE_CROWD_PASSTHROUGH
        else ""
    )
    if variant == "primary" and LOUDNESS_TWO_PASS:
        # Two-pass normalization is applied post-mix with measured ebur128 values
        # (see _two_pass_normalize_output) — never double-applied in-graph.
        loudnorm_mode = "none"
    else:
        loudnorm_mode = {
            "primary": "linear",
            "no_eq_loudnorm": "default",
            "simple_limiter": "none",
        }.get(variant, "none")
    latency_limiter = variant == "primary"
    presence_gain = (
        _safe_mix_float(TTS_PRESENCE_GAIN, 1.12, 0.80, 1.35)
        if cleanup
        else 1.0
    )
    voice_filter, voice_filter_status = _scene_voice_filters(
        [],
        video_duration,
        cleanup=cleanup,
    )
    if loudnorm_mode == "linear":
        loudnorm_fragment = (
            f"loudnorm=I={FINAL_LOUDNESS}:TP={FINAL_TRUE_PEAK_DBTP}:"
            "LRA=11:linear=true,"
        )
    elif loudnorm_mode == "default":
        loudnorm_fragment = (
            f"loudnorm=I={FINAL_LOUDNESS}:TP={FINAL_TRUE_PEAK_DBTP}:LRA=11,"
        )
    else:
        loudnorm_fragment = ""
    peak_limit = _safe_mix_float(FINAL_PEAK_LIMIT, 0.891, 0.70, 0.99)
    if latency_limiter:
        limiter_fragment = (
            f"alimiter=limit={peak_limit:.4f}:level=false:latency=true[mix]"
        )
    else:
        limiter_fragment = f"alimiter=limit={peak_limit:.4f}:level=false[mix]"
    # Spec section 5.2: optional duck look-ahead (env AHSAN_DUCK_LOOKAHEAD_MS,
    # default 0 = legacy graph). Delays only the signal being ducked so the
    # envelope can start yielding before the first syllable lands.
    try:
        duck_lookahead_ms = float(
            str(os.environ.get("AHSAN_DUCK_LOOKAHEAD_MS", "0") or 0)
        )
    except (TypeError, ValueError):
        duck_lookahead_ms = 0.0
    duck_lookahead_ms = round(max(0.0, min(200.0, duck_lookahead_ms)), 3)
    if duck_lookahead_ms > 0:
        duck_delay_fragment = (
            f"{background_label}"
            f"adelay={duck_lookahead_ms:g}|{duck_lookahead_ms:g}[bg_delayed];"
        )
        duck_source = "[bg_delayed]"
    else:
        duck_delay_fragment = ""
        duck_source = background_label
    background_margin_fragment = (
        f",volume={background_margin_db:.2f}dB"
        if background_margin_db < -0.01
        else ""
    )
    # Round-11 theatrical fragments (computed only once their inputs exist;
    # base variants reproduce the exact pre-Round-11 strings).
    _tr_suppression = source_suppression_filter
    if _tr_crowd_expr and _tr_suppression:
        _tr_relieved = _tr_suppression.replace(
            "[background][speech_suppression]amultiply[background_suppressed];",
            "[speech_suppression]volume=enable='"
            + _tr_crowd_expr
            + "':volume=9.5dB[crowd_env];"
            "[background][crowd_env]amultiply[background_suppressed];",
        )
        if _tr_relieved != _tr_suppression:
            _tr_suppression = _tr_relieved
    if variant == "spectral_duck":
        _tr_ducked_fragment = _theatrical_spectral_ducked_fragment(duck_source)
    else:
        _tr_ducked_fragment = f"{duck_source}[gain]amultiply[ducked];"
    if variant == "crowd_alive" and _tr_crowd_expr:
        _tr_background_create = (
            f"apad,atrim=duration={video_duration:.6f}"
            f"{background_margin_fragment}[bg_plain];"
            f"[bg_plain]lowpass=f=2800:enable='{_tr_crowd_expr}'[background];"
        )
    else:
        _tr_background_create = (
            f"apad,atrim=duration={video_duration:.6f}"
            f"{background_margin_fragment}[background];"
        )
    graph = (
        f"[0:a]aresample={AUDIO_RATE},aformat=channel_layouts=stereo,"
        f"{_tr_background_create}"
        f"{_tr_suppression}"
        f"[1:a]aresample={AUDIO_RATE},aformat=channel_layouts=stereo,"
        f"apad,atrim=duration={video_duration:.6f},"
        f"volume={presence_gain:.4f}"
        f"{',volume=%0.2fdB' % tts_gain_db if abs(tts_gain_db) >= 0.01 else ''}"
        f",alimiter=limit=0.95:level=false[dialogue];"
        f"{voice_filter}"
        f"[{gain_input_index}:a]apad,atrim=duration={video_duration:.6f}[gain];"
        f"{duck_delay_fragment}"
        f"{_tr_ducked_fragment}"
        "[ducked][voice]amix=inputs=2:duration=longest:"
        f"dropout_transition=0:normalize=0[dialogue_mix];{nonverbal_filter}"
        f"{room_tone_mix_filter}"
        f"{loudnorm_fragment}{limiter_fragment}"
    )
    metadata = {
        "variant": variant,
        "dialogue_cleanup": cleanup,
        "highpass_status": voice_filter_status,
        "presence_gain": float(presence_gain),
        "presence_treble_db": (
            _safe_mix_float(TTS_PRESENCE_TREBLE_DB, 1.0, 0.0, 2.0)
            if cleanup
            else 0.0
        ),
        "voice_filter_status": voice_filter_status,
        "loudnorm_status": loudnorm_mode,
        "limiter_latency": latency_limiter,
        "final_peak_limit": float(peak_limit),
        "duck_lookahead_ms": float(duck_lookahead_ms),
    }
    return graph, metadata


def _run_ffmpeg_mix_variants(
    ffmpeg_inputs: list[str],
    variants: list[tuple[str, str]],
    output: Path,
    video_duration: float,
) -> dict:
    """Try guarded FFmpeg graphs; never raises an unhandled filter error."""
    if not shutil.which("ffmpeg"):
        audio_realism.bump("loudness_fallbacks")
        audio_realism.bump("audio_cleanup_fallbacks")
        audio_realism.warn(
            "FFmpeg is unavailable; Stage 9 will use the finite PCM fallback mix."
        )
        raise RuntimeError("FFmpeg binary is unavailable.")
    errors: list[dict] = []
    for index, (name, graph) in enumerate(variants):
        try:
            output.unlink(missing_ok=True)
            run_ffmpeg_with_progress(
                [
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    *ffmpeg_inputs,
                    "-filter_complex",
                    graph,
                    "-map",
                    "[mix]",
                    "-t",
                    f"{video_duration:.6f}",
                    "-c:a",
                    "pcm_s16le",
                    str(output),
                ],
                duration_seconds=video_duration,
                description=f"Mixing dubbed audio ({name})",
            )
            if output.is_file() and output.stat().st_size > 1024:
                fallback_used = index > 0
                if name == "simple_limiter":
                    audio_realism.bump("loudness_fallbacks")
                if fallback_used:
                    audio_realism.bump("audio_cleanup_fallbacks")
                    audio_realism.warn(
                        f"Primary FFmpeg mix filter(s) unavailable; used {name}."
                    )
                return {
                    "status": "ok",
                    "used_variant": name,
                    "fallback_used": bool(fallback_used),
                    "attempts": index + 1,
                    "errors": errors,
                }
            errors.append(
                {"variant": name, "error": "FFmpeg did not create a valid output WAV"}
            )
        except Exception as exc:
            errors.append(
                {
                    "variant": name,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            audio_realism.bump("audio_cleanup_fallbacks")
            audio_realism.warn(
                f"FFmpeg mix variant {name} failed; trying a simpler graph: "
                f"{type(exc).__name__}: {exc}"
            )
    raise RuntimeError(
        "All FFmpeg mix variants failed: "
        + "; ".join(str(item.get("error", "unknown")) for item in errors)
    )


def _two_pass_normalize_output(output: Path) -> dict:
    """Post-mix two-pass EBU R128 normalization (guarded; never raises).

    Measures the final mix, applies measured two-pass loudnorm (with true-peak
    ceiling + reboost cap + near-silence skip), and atomically replaces the
    output. Any failure leaves the original mix untouched and records why.
    """
    try:
        import loudness_norm as _loudness_norm  # type: ignore

        temp_path = output.with_name(output.stem + ".two_pass.wav")
        result = _loudness_norm.normalize_clip_loudness(
            output,
            target_lufs=float(TARGET_LOUDNESS_LUFS),
            true_peak_dbtp=float(FINAL_TRUE_PEAK_DBTP),
            max_reboost_db=float(LOUDNESS_MAX_REBOOST_DB),
            output_path=temp_path,
        )
        if not isinstance(result, dict):
            return {"status": "skipped", "reason": "normalize_error"}
        if result.get("status") != "ok":
            try:
                temp_path.unlink(missing_ok=True)
            except Exception:
                pass
            return {"status": "skipped", "reason": result.get("reason", "normalize_failed"), "measured": result.get("measured")}
        # replace the original with the two-pass normalized file
        temp_path.replace(output)
        result["status"] = "ok"
        result["method"] = "two_pass_ebur128_measured"
        return result
    except Exception as exc:
        try:
            temp_path = output.with_name(output.stem + ".two_pass.wav")
            temp_path.unlink(missing_ok=True)
        except Exception:
            pass
        audio_realism.warn(
            f"Two-pass loudness normalization skipped: {type(exc).__name__}: {exc}"
        )
        return {"status": "skipped", "reason": f"{type(exc).__name__}: {exc}"}



def _run_unsafe(
    background_path: Path,
    dubbed_vocals_path: Path,
    video_duration: float,
    *,
    original_vocals_path: Path | None = None,
    speech_intervals: list[dict] | None = None,
    spoken_word_intervals: list[dict[str, float]] | None = None,
) -> Path:
    duration = _safe_duration(video_duration)
    # Round-14 source-vs-dubbed comparison: remember the pristine background
    # stem before any Round-12/13/14 pre-pass swaps it (additive).
    _tr14_source_background = background_path
    try:
        raw_duration = float(video_duration)
    except Exception:
        raw_duration = duration
    if duration != raw_duration:
        audio_realism.warn(
            f"Stage 9 received invalid video duration {video_duration!r}; "
            f"using {duration:.3f}s."
        )
    if original_vocals_path is not None and (
        background_path.resolve() == original_vocals_path.resolve()
        or background_path.name == "vocals.wav"
    ):
        raise RuntimeError(
            "Stage 9 must mix separated no_vocals.wav with cleaned TTS audio, "
            "never the raw or vocal-only source stem."
        )
    output = STAGE_DIRS["mix"] / "final_mix.wav"
    output.parent.mkdir(parents=True, exist_ok=True)

    background_info = sf.info(str(background_path))
    voice_info = sf.info(str(dubbed_vocals_path))
    if (
        background_info.samplerate != AUDIO_RATE
        or background_info.channels != 2
        or voice_info.samplerate != AUDIO_RATE
        or voice_info.channels != 2
    ):
        raise RuntimeError(
            f"Stage 9 requires stereo {AUDIO_RATE} Hz background and dialogue tracks."
        )
    if abs(background_info.duration - duration) > 0.1:
        print(
            f"WARNING: Background duration ({background_info.duration:.3f}s) differs "
            f"from video duration ({duration:.3f}s); it will be padded or trimmed.",
            flush=True,
        )
    if abs(voice_info.duration - duration) > 0.1:
        print(
            f"WARNING: Dialogue duration ({voice_info.duration:.3f}s) differs from "
            f"video duration ({duration:.3f}s); it will be padded or trimmed.",
            flush=True,
        )

    room_tone = None
    room_tone_start = None
    room_tone_status = "disabled"
    before_dialogue = {
        "label": "stage9_dialogue_before",
        "status": "unavailable",
        "finite": False,
        "silent": True,
        "clipped": False,
        "peak": 0.0,
        "rms": 0.0,
        "peak_dbfs": -160.0,
        "rms_dbfs": -160.0,
    }
    if ENABLE_CONTINUOUS_ROOM_TONE:
        try:
            # Round-15 engine 10 (additive, gated): adaptive scene-windowed
            # room-tone bed - segment no_vocals into scene windows, pick the
            # quietest local slice per scene, gain to ROOM_TONE_TARGET_DBFS
            # and crossfade (150 ms) across scene boundaries.  Falls back to
            # the base lowest-energy loop on any issue.
            _tr15_rt_done = False
            try:
                from config import ENABLE_ADAPTIVE_SCENE_ROOMTONE as _tr15_rt_on
                if _tr15_rt_on:
                    from stage2_9_theatrical_plus import (
                        build_adaptive_roomtone_bed as _tr15_bed_fn,
                    )
                    _tr15_bed, _tr15_bed_status = _tr15_bed_fn(
                        background_path,
                        duration,
                        AUDIO_RATE,
                        target_dbfs=ROOM_TONE_TARGET_DBFS,
                    )
                    if _tr15_bed is not None:
                        room_tone, room_tone_start = _tr15_bed, 0.0
                        _tr15_rt_done = True
                        print(
                            f"Round-15 adaptive scene room-tone bed: "
                            f"{_tr15_bed.shape[0] / max(1, AUDIO_RATE):.1f}s "
                            f"at {ROOM_TONE_TARGET_DBFS:.1f} dBFS "
                            f"({_tr15_bed_status}).",
                            flush=True,
                        )
            except Exception as _tr15_exc:
                _tr15_rt_done = False
                print(
                    f"WARNING: Round-15 adaptive room-tone bed failed "
                    f"({type(_tr15_exc).__name__}: {_tr15_exc}); using the "
                    "base lowest-energy loop.",
                    flush=True,
                )
            if not _tr15_rt_done:
                room_tone, room_tone_start = _lowest_energy_room_tone(
                    background_path,
                    AUDIO_RATE,
                    2,
                )
                room_tone_status = "enabled_no_upward_gain"
            else:
                room_tone_status = "enabled_adaptive_scene_bed"
        except Exception as exc:
            room_tone_status = f"fallback:{type(exc).__name__}"
            audio_realism.warn(
                f"Room-tone setup failed; continuing without it: "
                f"{type(exc).__name__}: {exc}"
            )

        # Round-20 engine 5 (additive, gated): 120 ms equal-power (sin/cos
        # raised-cosine) cross-dissolve on the continuous -49 dBFS room-tone
        # bed at every hard scene transition (dialogue reverb tails stay
        # isolated per scene via the scene-boundary fence below).
        try:
            from config import ENABLE_SCENE_AMBIENCE_DISSOLVE as _tr20_diss_on
            if _tr20_diss_on and room_tone is not None:
                from broadcast_polish_realism import (
                    apply_scene_cross_dissolve as _tr20_diss_fn,
                )
                from stage2_9_cinematic_finish import (
                    load_scene_boundaries as _tr20_bounds9,
                )
                _tr20_d_bounds = _tr20_bounds9()
                _tr20_d_done = _tr20_diss_fn(room_tone, _tr20_d_bounds, AUDIO_RATE)
                if _tr20_d_done:
                    print(
                        f"Round-20 engine 5: {_tr20_d_done} scene-boundary "
                        "cross-dissolve(s) at 120 ms equal-power on the "
                        "room-tone bed.",
                        flush=True,
                    )
        except Exception as _tr20_d_exc:
            print(
                "WARNING: Round-20 scene ambience dissolve failed "
                f"({type(_tr20_d_exc).__name__}: {_tr20_d_exc}); bed kept as "
                "built.",
                flush=True,
            )
    with tempfile.TemporaryDirectory(
        prefix="stage9_mix_",
        dir=str(output.parent),
    ) as temporary_directory:
        temporary_root = Path(temporary_directory)
        room_tone_path = temporary_root / "room_tone_loop.wav"
        gain_envelope_path = temporary_root / "speech_duck_gain.wav"
        speech_suppression_path = temporary_root / "original_speech_suppression.wav"
        nonverbal_mask_path = temporary_root / "nonverbal_vocal_mask.wav"
        if room_tone is not None:
            try:
                sf.write(
                    str(room_tone_path),
                    sanitize_audio_array(room_tone, channels=2),
                    AUDIO_RATE,
                    subtype="PCM_16",
                )
            except Exception as exc:
                room_tone = None
                room_tone_status = f"write_fallback:{type(exc).__name__}"
                audio_realism.warn(
                    f"Could not write room-tone loop; continuing without it: "
                    f"{type(exc).__name__}: {exc}"
                )
        duck_report = {"status": "unavailable", "fallback_used": True, "metrics": {}}
        try:
            duck_report = _write_duck_gain_envelope(
                dubbed_vocals_path,
                gain_envelope_path,
                AUDIO_RATE,
                2,
                duration_seconds=duration,
            )
        except Exception as exc:
            audio_realism.bump("ducking_fallbacks")
            audio_realism.bump("audio_cleanup_fallbacks")
            audio_realism.warn(
                f"Duck envelope setup failed; using unity gain: "
                f"{type(exc).__name__}: {exc}"
            )
            try:
                _write_unity_gain_envelope(
                    gain_envelope_path, AUDIO_RATE, 2, duration
                )
            except Exception:
                pass
            duck_report = {
                "status": "unity_gain_fallback",
                "fallback_used": True,
                "error": f"{type(exc).__name__}: {exc}",
                "metrics": _gain_envelope_metrics(gain_envelope_path),
            }

        has_source_suppression = bool(
            ENABLE_ORIGINAL_SPEECH_SUPPRESSION
            and (original_vocals_path is not None or speech_intervals is not None)
        )
        subtitle_intervals = list(speech_intervals or [])
        vad_intervals: list[dict] = []
        nonverbal_intervals: list[dict] = []
        acoustic_profiles: list[dict] = []
        try:
            if original_vocals_path is not None:
                vad_intervals = _energy_speech_intervals(
                    original_vocals_path, duration
                )
        except Exception as exc:
            audio_realism.bump("mix_fallbacks")
            audio_realism.warn(
                f"VAD interval extraction failed; using subtitle intervals only: "
                f"{type(exc).__name__}: {exc}"
            )
        try:
            if ENABLE_NONVERBAL_VOCAL_PASSTHROUGH and original_vocals_path is not None:
                nonverbal_intervals = _nonverbal_vocal_bursts(
                    original_vocals_path,
                    duration,
                    spoken_word_intervals or subtitle_intervals,
                )
        except Exception as exc:
            audio_realism.warn(
                f"Nonverbal interval extraction failed; skipping passthrough: "
                f"{type(exc).__name__}: {exc}"
            )
            nonverbal_intervals = []
        # Round-15 engine 1 (additive, gated): append chant/naat preserve
        # ranges as unit-gain rows so the passthrough mask passes the
        # ORIGINAL melodic vocal at 0 dB under the dub, independent of the
        # nonverbal-burst flag.  Merged BEFORE suppression + mask so the
        # chant spans are also exempt from source-speech suppression.
        _tr15_chant_rows: list = []
        try:
            from config import ENABLE_CHANT_SINGING_PASSTHROUGH as _tr15_chant_on
            if _tr15_chant_on and original_vocals_path is not None:
                from stage2_9_theatrical_plus import load_chant_ranges
                _tr15_chant_rows = [
                    {"start": r["start"], "end": r["end"], "unit_gain": True}
                    for r in load_chant_ranges(
                        STAGE_DIRS["prepare"] / "chant_preserve.json"
                    )
                ]
                if _tr15_chant_rows:
                    nonverbal_intervals = (
                        list(nonverbal_intervals) + _tr15_chant_rows
                    )
                    print(
                        f"Round-15 chant passthrough: "
                        f"{len(_tr15_chant_rows)} original-vocal span(s) "
                        "queued at 0 dB.",
                        flush=True,
                    )
        except Exception as exc:
            _tr15_chant_rows = []
            print(
                f"WARNING: Round-15 chant passthrough merge failed "
                f"({type(exc).__name__}: {exc}); no chant rows mixed in.",
                flush=True,
            )
        try:
            if original_vocals_path is not None and subtitle_intervals:
                acoustic_profiles = analyze_source_acoustics(
                    original_vocals_path, subtitle_intervals
                )
        except Exception as exc:
            audio_realism.warn(
                f"Acoustic analysis failed; skipping scene matching: "
                f"{type(exc).__name__}: {exc}"
            )
            acoustic_profiles = []
        try:
            write_json(
                output.parent / "scene_acoustic_report.json",
                {
                    "segments": acoustic_profiles,
                    "nonverbal_vocal_bursts": nonverbal_intervals,
                },
            )
        except Exception as exc:
            audio_realism.warn(
                f"Could not write scene acoustic report: {type(exc).__name__}: {exc}"
            )
        source_suppression_filter = ""
        background_label = "[background]"
        impulse_response = None
        if ECHO_ROOM_REVERB_WET > 0.0 and any(
            profile.get("acoustic_env") == "echo_room"
            for profile in acoustic_profiles
        ):
            try:
                room_ir_path = write_synthetic_room_impulse_response(
                    temporary_root / "scene_room_ir.wav",
                    sample_rate=AUDIO_RATE,
                )
                impulse_response, impulse_rate = sf.read(
                    str(room_ir_path), dtype="float32"
                )
                if impulse_rate != AUDIO_RATE:
                    raise RuntimeError(
                        "Scene impulse response does not match the dialogue sample rate."
                    )
            except Exception as exc:
                impulse_response = None
                audio_realism.warn(
                    f"Synthetic room impulse response unavailable; skipping reverb: "
                    f"{type(exc).__name__}: {exc}"
                )
        dialogue_input_path = dubbed_vocals_path
        try:
            dialogue_input_path = _match_dialogue_acoustics(
                dubbed_vocals_path,
                temporary_root / "acoustic_matched_dialogue.wav",
                acoustic_profiles,
                duration,
                impulse_response,
            )
        except Exception as exc:
            audio_realism.bump("mix_fallbacks")
            audio_realism.warn(
                f"Dialogue acoustic matching failed; using cleaned dialogue: "
                f"{type(exc).__name__}: {exc}"
            )
            dialogue_input_path = dubbed_vocals_path
        # Compute metrics while a temporary acoustic-matched WAV still exists.
        before_dialogue = _streaming_audio_metrics(
            dialogue_input_path, "stage9_dialogue_before"
        )

        # Round-12 post-production pre-passes (additive, gated): constant-
        # power spatial pan + scene-window gains on the dialogue stem, and the
        # M/S ambience-width imager on the background bus. Any failure keeps
        # the untouched stems (pre-Round-12 behaviour).
        if ENABLE_SPATIAL_STEREO_PANNING or ENABLE_SCENE_DYNAMIC_LOUDNESS:
            try:
                import json as _tr12_json

                from theatrical_postprod import (
                    apply_scene_gains as _tr12_scene_gains,
                    apply_spatial_pan as _tr12_pan,
                    classify_scene_windows as _tr12_classify,
                )

                _tr12_dialogue_audio, _tr12_rate = sf.read(
                    str(dialogue_input_path), dtype="float32", always_2d=True
                )
                _tr12_rate = int(_tr12_rate) or AUDIO_RATE
                _tr12_pan_rows = []
                if ENABLE_SPATIAL_STEREO_PANNING:
                    _tr12_map_path = (
                        STAGE_DIRS["diarization"] / "spatial_pan_map.json"
                    )
                    if _tr12_map_path.is_file():
                        _loaded = _tr12_json.loads(
                            _tr12_map_path.read_text(encoding="utf-8")
                        )
                        if isinstance(_loaded, list):
                            _tr12_pan_rows = [r for r in _loaded if isinstance(r, dict)]
                if _tr12_pan_rows:
                    _tr12_dialogue_audio = _tr12_pan(
                        _tr12_dialogue_audio, _tr12_rate, _tr12_pan_rows
                    )
                if ENABLE_SCENE_DYNAMIC_LOUDNESS:
                    _tr12_bg_audio, _tr12_bg_rate = sf.read(
                        str(background_path), dtype="float32", always_2d=True
                    )
                    _tr12_bg_rate = int(_tr12_bg_rate) or AUDIO_RATE
                    _tr12_windows = _tr12_classify(
                        _tr12_bg_audio, _tr12_bg_rate
                    )
                    if _tr12_windows:
                        _tr12_dialogue_audio = _tr12_scene_gains(
                            _tr12_dialogue_audio, _tr12_rate, _tr12_windows
                        )
                _tr12_dialogue_path = temporary_root / "tr12_dialogue_prestage.wav"
                sf.write(
                    str(_tr12_dialogue_path),
                    _tr12_dialogue_audio,
                    _tr12_rate,
                    subtype="PCM_16",
                )
                dialogue_input_path = _tr12_dialogue_path
            except Exception as exc:
                audio_realism.bump("mix_fallbacks")
                audio_realism.warn(
                    f"Round-12 dialogue pre-pass failed; using the untouched "
                    f"dialogue stem ({type(exc).__name__}: {exc})."
                )
        # Round-14 multi-speaker balance (additive, gated): per-speaker active
        # speech levels pulled within +-1.5 dB so a cloned voice and a named
        # fallback stay perceived-loudness matched (Round-12 whisper/shout
        # effort lines excluded); any failure keeps the untouched dialogue.
        try:
            from config import ENABLE_MULTI_SPEAKER_BALANCE as _tr14_bal_on
            if _tr14_bal_on:
                from acoustic_mastery import (
                    apply_balance_gains as _tr14_apply_bal,
                    per_speaker_balance_gains as _tr14_bal_gains,
                )
                _tr14_lines_path = (
                    STAGE_DIRS["diarization"] / "speaker_lines.json"
                )
                _tr14_effort_path = (
                    STAGE_DIRS["profile"] / "vocal_effort_map.json"
                )
                if _tr14_lines_path.is_file():
                    _tr14_lines = json.loads(
                        _tr14_lines_path.read_text(encoding="utf-8")
                    )
                    if isinstance(_tr14_lines, list) and _tr14_lines:
                        _tr14_skip = []
                        try:
                            if _tr14_effort_path.is_file():
                                _tr14_eff = json.loads(
                                    _tr14_effort_path.read_text(
                                        encoding="utf-8"
                                    )
                                )
                                if isinstance(_tr14_eff, list):
                                    _tr14_skip = [
                                        row
                                        for row in _tr14_eff
                                        if isinstance(row, dict)
                                        and row.get("effort")
                                        in {"whisper_soft", "projected_shout"}
                                    ]
                        except Exception:
                            _tr14_skip = []
                        _tr14_dlg_b, _tr14_rate_b = sf.read(
                            str(dialogue_input_path),
                            dtype="float32",
                            always_2d=True,
                        )
                        _tr14_rate_b = int(_tr14_rate_b) or AUDIO_RATE
                        _tr14_gains = _tr14_bal_gains(
                            _tr14_dlg_b,
                            _tr14_rate_b,
                            _tr14_lines,
                            skip_windows=_tr14_skip,
                        )
                        if _tr14_gains:
                            _tr14_balanced = _tr14_apply_bal(
                                _tr14_dlg_b,
                                _tr14_rate_b,
                                _tr14_lines,
                                _tr14_gains,
                            )
                            _tr14_bal_path = (
                                temporary_root / "tr14_speaker_balance.wav"
                            )
                            sf.write(
                                str(_tr14_bal_path),
                                _tr14_balanced,
                                _tr14_rate_b,
                                subtype="PCM_16",
                            )
                            dialogue_input_path = _tr14_bal_path
                            print(
                                f"Round-14 multi-speaker balance gains: "
                                f"{_tr14_gains}",
                                flush=True,
                            )
        except Exception as exc:
            audio_realism.bump("mix_fallbacks")
            audio_realism.warn(
                f"Round-14 multi-speaker balance failed "
                f"({type(exc).__name__}: {exc}); using the unbalanced "
                "dialogue stem."
            )
        # Round-13 crosstalk weaving (additive, gated): smooth -2.0 dB
        # priority dip on the outgoing speaker's tail where Stage 3 confirmed
        # a different-speaker interruption.
        try:
            from config import ENABLE_CROSSTALK_WEAVING as _tr13_crosstalk_on
            if _tr13_crosstalk_on:
                from perceptual_realism import (
                    crosstalk_tail_windows as _tr13_tail_windows,
                    apply_dip_windows as _tr13_apply_dips,
                    load_overlap_intervals as _tr13_load_ov,
                )
                _tr13_ov_path = STAGE_DIRS["diarization"] / "overlap_intervals.json"
                if _tr13_ov_path.is_file():
                    _tr13_ovs = _tr13_load_ov(_tr13_ov_path)
                    _tr13_dip_rows = _tr13_tail_windows(_tr13_ovs)
                    if _tr13_dip_rows:
                        _tr13_dlg, _tr13_dlg_rate = sf.read(
                            str(dialogue_input_path),
                            dtype="float32",
                            always_2d=True,
                        )
                        _tr13_dlg_rate = int(_tr13_dlg_rate) or AUDIO_RATE
                        _tr13_dipped = _tr13_apply_dips(
                            _tr13_dlg, _tr13_dlg_rate, _tr13_dip_rows
                        )
                        _tr13_dip_path = temporary_root / "tr13_crosstalk_dip.wav"
                        sf.write(
                            str(_tr13_dip_path),
                            _tr13_dipped,
                            _tr13_dlg_rate,
                            subtype="PCM_16",
                        )
                        dialogue_input_path = _tr13_dip_path
        except Exception as exc:
            audio_realism.bump("mix_fallbacks")
            audio_realism.warn(
                f"Round-13 crosstalk tail dip failed "
                f"({type(exc).__name__}: {exc}); using the undipped dialogue."
            )
        # Round-16 engine 1 (additive, gated): hard scene-cut fence on the
        # dialogue stem - room tails, breath-inhale borrows and look-ahead
        # ducking tails cannot bleed across into the next scene (cuts only
        # exist inside >= 1.2 s dialogue pauses, so no speech is ever fenced).
        try:
            from config import (
                ENABLE_SCENE_CUT_ACOUSTIC_RESET as _tr16_cut_on2,
            )
            if _tr16_cut_on2:
                from stage2_9_cinematic_finish import (
                    load_scene_boundaries as _tr16_bounds9,
                    scene_boundary_fences as _tr16_fence9,
                )
                _tr16_b9 = _tr16_bounds9()
                if _tr16_b9:
                    _tr16_dg9, _tr16_dr9 = sf.read(
                        str(dialogue_input_path),
                        dtype="float32",
                        always_2d=True,
                    )
                    _tr16_sr9 = int(_tr16_dr9) or AUDIO_RATE
                    _tr16_f9 = _tr16_fence9(
                        _tr16_b9, _tr16_sr9, int(_tr16_dg9.shape[0])
                    )
                    if _tr16_f9 is not None and float(_tr16_f9.min()) < 1.0:
                        _tr16_dg9 = _tr16_dg9 * _tr16_f9.reshape(-1, 1).astype(
                            np.float32
                        )
                        _tr16_dp9 = temporary_root / "tr16_cut_fenced_dialogue.wav"
                        sf.write(
                            str(_tr16_dp9),
                            np.nan_to_num(
                                _tr16_dg9, copy=False,
                                nan=0.0, posinf=0.0, neginf=0.0,
                            ),
                            _tr16_sr9,
                            subtype="PCM_16",
                        )
                        dialogue_input_path = _tr16_dp9
                        print(
                            f"Round-16 scene-cut dialogue fence: "
                            f"{len(_tr16_b9)} boundary span(s) cleared.",
                            flush=True,
                        )
        except Exception as _tr16_exc:
            audio_realism.bump("mix_fallbacks")
            audio_realism.warn(
                f"Round-16 scene-cut dialogue fence failed "
                f"({type(_tr16_exc).__name__}: {_tr16_exc}); using the "
                "unfenced dialogue stem."
            )
        # Round-20 engines 1 + 5 (additive, gated): backchannel dialogue duck
        # (-2.5 dB, only when Stage 7 did not already apply it) plus the
        # scene-boundary reverb-tail isolation when the Round-16 fence flag
        # itself is off.
        try:
            from config import (
                ENABLE_BACKCHANNEL_REACTIONS as _tr20_bc9,
                ENABLE_SCENE_AMBIENCE_DISSOLVE as _tr20_diss9,
                ENABLE_SCENE_CUT_ACOUSTIC_RESET as _tr16_cut9b,
            )
            if _tr20_bc9:
                _tr20_gain_mark9 = (
                    STAGE_DIRS["alignment"] / "round20_backchannel_gain.json"
                )
                if not _tr20_gain_mark9.is_file():
                    from broadcast_polish_realism import (
                        apply_backchannel_dialogue_duck as _tr20_duck9,
                        load_backchannel_windows as _tr20_lbw9b,
                    )
                    _tr20_wins9 = _tr20_lbw9b()
                    if _tr20_wins9:
                        _tr20_dg9b, _tr20_dr9b = sf.read(
                            str(dialogue_input_path),
                            dtype="float32",
                            always_2d=True,
                        )
                        _tr20_sr9b = int(_tr20_dr9b) or AUDIO_RATE
                        _tr20_duck9b = _tr20_duck9(
                            _tr20_dg9b, _tr20_sr9b, _tr20_wins9
                        )
                        if getattr(_tr20_duck9b, "shape", None) == _tr20_dg9b.shape:
                            _tr20_dp9b = temporary_root / "tr20_bc_ducked_dialogue.wav"
                            sf.write(
                                str(_tr20_dp9b),
                                np.nan_to_num(
                                    _tr20_duck9b, copy=False,
                                    nan=0.0, posinf=0.0, neginf=0.0,
                                ),
                                _tr20_sr9b,
                                subtype="PCM_16",
                            )
                            dialogue_input_path = _tr20_dp9b
                            print(
                                f"Round-20 engine 1: stage9 backchannel duck "
                                f"on {len(_tr20_wins9)} window(s).",
                                flush=True,
                            )
            if _tr20_diss9 and not _tr16_cut9b:
                from stage2_9_cinematic_finish import (
                    load_scene_boundaries as _tr20_bounds9b,
                    scene_boundary_fences as _tr20_fence9b,
                )
                _tr20_b9c = _tr20_bounds9b()
                if _tr20_b9c:
                    _tr20_dg9c, _tr20_dr9c = sf.read(
                        str(dialogue_input_path),
                        dtype="float32",
                        always_2d=True,
                    )
                    _tr20_sr9c = int(_tr20_dr9c) or AUDIO_RATE
                    _tr20_f9c = _tr20_fence9b(
                        _tr20_b9c, _tr20_sr9c, int(_tr20_dg9c.shape[0])
                    )
                    if _tr20_f9c is not None and float(_tr20_f9c.min()) < 1.0:
                        _tr20_dg9c = _tr20_dg9c * _tr20_f9c.reshape(-1, 1).astype(
                            np.float32
                        )
                        _tr20_dp9c = temporary_root / "tr20_e5_fenced_dialogue.wav"
                        sf.write(
                            str(_tr20_dp9c),
                            np.nan_to_num(
                                _tr20_dg9c, copy=False,
                                nan=0.0, posinf=0.0, neginf=0.0,
                            ),
                            _tr20_sr9c,
                            subtype="PCM_16",
                        )
                        dialogue_input_path = _tr20_dp9c
                        print(
                            "Round-20 engine 5: scene-boundary dialogue "
                            "reverb-tail isolation applied "
                            f"({_tr20_b9c} span(s)).",
                            flush=True,
                        )
        except Exception as _tr20_s9_exc:
            audio_realism.bump("mix_fallbacks")
            audio_realism.warn(
                f"Round-20 stage9 dialogue polish failed "
                f"({type(_tr20_s9_exc).__name__}: {_tr20_s9_exc}); using the "
                "unmodified dialogue stem."
            )
        # Round-17 engine 5 (additive, gated): sotto-voce & secret-conspiracy
        # proximity boost - inside conspiracy rows the dialogue gets a
        # +2.0 dB warmth shelf @140 Hz and a 0% room-reverb send (the row
        # blends back to the dry dubbed stem), so hushed two-speaker secrets
        # read as intimate instead of distant.
        try:
            from config import ENABLE_CONSPIRACY_INTIMACY_MODE as _tr17_c9_on
            if _tr17_c9_on:
                from stage2_9_actor_realism import (
                    biquad_apply as _tr17_bq9,
                    conspiracy_envelope as _tr17_cenv9,
                    load_conspiracy_rows as _tr17_crows9,
                )
                _tr17_rows9 = _tr17_crows9()
                if _tr17_rows9:
                    _tr17_dg9, _tr17_dr9 = sf.read(
                        str(dialogue_input_path),
                        dtype="float32",
                        always_2d=True,
                    )
                    _tr17_dr9 = int(_tr17_dr9) or AUDIO_RATE
                    _tr17_env9 = _tr17_cenv9(
                        _tr17_rows9, _tr17_dg9.shape[0], _tr17_dr9
                    )
                    if _tr17_env9 is not None and float(_tr17_env9.max()) > 0.0:
                        # dry reference = the raw dubbed stem (no room IR)
                        _tr17_dry9 = _tr17_dg9
                        try:
                            _tr17_dd9, _tr17_ddr9 = sf.read(
                                str(dubbed_vocals_path),
                                dtype="float32",
                                always_2d=True,
                            )
                            if (
                                int(_tr17_ddr9) == _tr17_dr9
                                and _tr17_dd9.shape == _tr17_dg9.shape
                            ):
                                _tr17_dry9 = _tr17_dd9
                        except Exception:
                            _tr17_dry9 = _tr17_dg9
                        _tr17_e9 = _tr17_env9.reshape(-1, 1).astype(np.float32)
                        _tr17_warm9 = _tr17_bq9(
                            _tr17_dry9, _tr17_dr9, "lowshelf", 140.0, 2.0, 0.7
                        )
                        _tr17_out9 = (
                            _tr17_dg9 * (1.0 - _tr17_e9)
                            + _tr17_warm9 * _tr17_e9
                        )
                        _tr17_dp9b = temporary_root / "tr17_conspiracy_dialogue.wav"
                        sf.write(
                            str(_tr17_dp9b),
                            np.nan_to_num(
                                _tr17_out9, copy=False,
                                nan=0.0, posinf=0.0, neginf=0.0,
                            ),
                            _tr17_dr9,
                            subtype="PCM_16",
                        )
                        dialogue_input_path = _tr17_dp9b
                        print(
                            f"Round-17 conspiracy intimacy: "
                            f"{len(_tr17_rows9)} row(s) warm-dry blend "
                            "(+2.0 dB @140 Hz, 0% room send).",
                            flush=True,
                        )
        except Exception as _tr17_exc:
            audio_realism.bump("mix_fallbacks")
            audio_realism.warn(
                f"Round-17 conspiracy intimacy failed "
                f"({type(_tr17_exc).__name__}: {_tr17_exc}); using the "
                "untouched dialogue stem."
            )
        # Round-13 music/SFX separated stem ducking (additive, gated): full
        # 8.0 dB duck on the musical score, only 2.5 dB on Foley/SFX under the
        # dialogue envelope; absent stems = seamless fallback to the unified
        # no_vocals spectral ducking (background_path untouched).
        try:
            from config import ENABLE_MUSIC_SFX_STEM_DUCKING as _tr13_stems_on
            if _tr13_stems_on:
                from perceptual_realism import (
                    build_music_sfx_bed as _tr13_stem_bed,
                    split_music_sfx_stems as _tr13_split_stems,
                )
                _tr13_stem_dir = background_path.parent
                _tr13_have = (_tr13_stem_dir / "music.wav").is_file() and (
                    _tr13_stem_dir / "sfx_other.wav"
                ).is_file()
                if not _tr13_have and (
                    (_tr13_stem_dir / "drums.wav").is_file()
                    or (_tr13_stem_dir / "other.wav").is_file()
                ):
                    _tr13_have = _tr13_split_stems(_tr13_stem_dir)
                if _tr13_have:
                    _tr13_music, _tr13_mrate = sf.read(
                        str(_tr13_stem_dir / "music.wav"),
                        dtype="float32",
                        always_2d=True,
                    )
                    _tr13_sfx, _tr13_srate = sf.read(
                        str(_tr13_stem_dir / "sfx_other.wav"),
                        dtype="float32",
                        always_2d=True,
                    )
                    _tr13_dlg2, _tr13_drate = sf.read(
                        str(dialogue_input_path), dtype="float32", always_2d=True
                    )
                    _tr13_bed = _tr13_stem_bed(
                        _tr13_music,
                        _tr13_sfx,
                        _tr13_dlg2,
                        int(_tr13_drate) or AUDIO_RATE,
                    )
                    if _tr13_bed is not None:
                        _tr13_bed_path = temporary_root / "tr13_stems_bed.wav"
                        sf.write(
                            str(_tr13_bed_path),
                            _tr13_bed,
                            int(_tr13_drate) or AUDIO_RATE,
                            subtype="PCM_16",
                        )
                        background_path = _tr13_bed_path
        except Exception as exc:
            audio_realism.bump("mix_fallbacks")
            audio_realism.warn(
                f"Round-13 music/SFX stem ducking failed "
                f"({type(exc).__name__}: {exc}); using the unified "
                "no_vocals bed."
            )
        # Round-16 engine 6 (additive, gated): dynamic speech-to-music
        # spectral masking equalizer - measure the score's dominant peak in
        # the 1.2-3.2 kHz consonant band and dip -2.5 dB at 2.2 kHz (Q=1.2)
        # on the background stem ONLY while speech is active, so every
        # Hindi/Urdu syllable stays intelligible over loud orchestration
        # without lowering overall music volume.
        try:
            from config import (
                ENABLE_DYNAMIC_VOCAL_POCKET_EQ as _tr16_pocket_on,
            )
            if _tr16_pocket_on:
                from stage2_9_cinematic_finish import (
                    background_pocket_eq as _tr16_pocket_fn,
                    dominant_band_peak as _tr16_peak_fn,
                    speech_active_envelope as _tr16_senv_fn,
                )
                _tr16_n9 = max(1, int(round(float(duration) * AUDIO_RATE)))
                _tr16_senv9 = _tr16_senv_fn(
                    _tr16_n9,
                    AUDIO_RATE,
                    speech_intervals,
                    dialogue_path=dialogue_input_path,
                )
                if _tr16_senv9 is not None and float(_tr16_senv9.max()) > 0.0:
                    _tr16_bg9, _tr16_bgr9 = sf.read(
                        str(background_path), dtype="float32", always_2d=True
                    )
                    _tr16_bgr9 = int(_tr16_bgr9) or AUDIO_RATE
                    _tr16_pk9 = _tr16_peak_fn(_tr16_bg9, _tr16_bgr9)
                    _tr16_bg9e, _tr16_rep9 = _tr16_pocket_fn(
                        _tr16_bg9, _tr16_bgr9, _tr16_senv9
                    )
                    if _tr16_rep9.get("status") == "ok":
                        _tr16_bp9 = temporary_root / "tr16_pocket_bg.wav"
                        sf.write(
                            str(_tr16_bp9),
                            np.nan_to_num(
                                _tr16_bg9e, copy=False,
                                nan=0.0, posinf=0.0, neginf=0.0,
                            ),
                            _tr16_bgr9,
                            subtype="PCM_16",
                        )
                        background_path = _tr16_bp9
                        print(
                            f"Round-16 vocal pocket EQ: score peak "
                            f"{_tr16_pk9[0]:.0f} Hz (+{_tr16_pk9[1]:.1f} dB) -> "
                            "-2.5 dB dip @ 2.2 kHz while speech is active.",
                            flush=True,
                        )
        except Exception as _tr16_exc:
            audio_realism.bump("mix_fallbacks")
            audio_realism.warn(
                f"Round-16 dynamic vocal pocket EQ failed "
                f"({type(_tr16_exc).__name__}: {_tr16_exc}); using the "
                "undipped background stem."
            )
        # Round-17 engine 5 (additive, gated): gentler ambient ducking under
        # conspiracy rows - the background stem gets +3.0 dB relief inside
        # those spans so hushed dialogue is never buried by the duck.
        try:
            from config import ENABLE_CONSPIRACY_INTIMACY_MODE as _tr17_c9_on2
            if _tr17_c9_on2:
                from stage2_9_actor_realism import (
                    conspiracy_envelope as _tr17_cenv9b,
                    load_conspiracy_rows as _tr17_crows9b,
                )
                _tr17_rows9b = _tr17_crows9b()
                if _tr17_rows9b:
                    _tr17_bg9, _tr17_bgr9 = sf.read(
                        str(background_path), dtype="float32", always_2d=True
                    )
                    _tr17_bgr9 = int(_tr17_bgr9) or AUDIO_RATE
                    _tr17_env9b = _tr17_cenv9b(
                        _tr17_rows9b, _tr17_bg9.shape[0], _tr17_bgr9
                    )
                    if (
                        _tr17_env9b is not None
                        and float(_tr17_env9b.max()) > 0.0
                    ):
                        _tr17_e9b = _tr17_env9b.reshape(-1, 1).astype(np.float32)
                        _tr17_relief9 = (
                            1.0 + (10 ** (3.0 / 20.0) - 1.0) * _tr17_e9b
                        )
                        _tr17_bg9 = _tr17_bg9 * _tr17_relief9
                        _tr17_bp9b = (
                            temporary_root / "tr17_conspiracy_background.wav"
                        )
                        sf.write(
                            str(_tr17_bp9b),
                            np.nan_to_num(
                                _tr17_bg9, copy=False,
                                nan=0.0, posinf=0.0, neginf=0.0,
                            ),
                            _tr17_bgr9,
                            subtype="PCM_16",
                        )
                        background_path = _tr17_bp9b
                        print(
                            "Round-17 conspiracy intimacy: background "
                            "+3.0 dB duck relief inside hushed rows.",
                            flush=True,
                        )
        except Exception as _tr17_exc:
            audio_realism.bump("mix_fallbacks")
            audio_realism.warn(
                f"Round-17 conspiracy duck relief failed "
                f"({type(_tr17_exc).__name__}: {_tr17_exc}); using the "
                "untouched background stem."
            )
        if ENABLE_STEREO_AMBIENCE_WIDTH:
            try:
                from theatrical_postprod import ms_ambience_width as _tr12_width

                _tr12_bg_audio, _tr12_bg_rate = sf.read(
                    str(background_path), dtype="float32", always_2d=True
                )
                _tr12_bg_rate = int(_tr12_bg_rate) or AUDIO_RATE
                _tr12_bg_wide = _tr12_width(_tr12_bg_audio, _tr12_bg_rate)
                _tr12_bg_path = temporary_root / "tr12_background_width.wav"
                sf.write(
                    str(_tr12_bg_path),
                    _tr12_bg_wide,
                    _tr12_bg_rate,
                    subtype="PCM_16",
                )
                background_path = _tr12_bg_path
            except Exception as exc:
                audio_realism.bump("mix_fallbacks")
                audio_realism.warn(
                    f"Round-12 ambience-width pre-pass failed; using the "
                    f"untouched background stem ({type(exc).__name__}: {exc})."
                )
        ffmpeg_inputs = [
            "-i",
            str(background_path),
            "-i",
            str(dialogue_input_path),
        ]
        room_tone_input_index = None
        if room_tone is not None:
            room_tone_input_index = 2
            gain_input_index = 3
            next_input_index = 4
            ffmpeg_inputs.extend(
                (
                    "-stream_loop",
                    "-1",
                    "-i",
                    str(room_tone_path),
                    "-i",
                    str(gain_envelope_path),
                )
            )
        else:
            gain_input_index = 2
            next_input_index = 3
            ffmpeg_inputs.extend(("-i", str(gain_envelope_path)))

        if has_source_suppression:
            try:
                _write_speech_suppression_envelope(
                    speech_suppression_path,
                    duration,
                    subtitle_intervals,
                    vad_intervals,
                    AUDIO_RATE,
                    nonverbal_intervals
                    if (
                        ENABLE_NONVERBAL_VOCAL_PASSTHROUGH
                        or _tr15_chant_rows
                    )
                    else None,
                )
                print(
                    f"Suppressing original dialogue by "
                    f"{ORIGINAL_SPEECH_SUPPRESSION_DB:.0f} dB across "
                    f"{len(subtitle_intervals)} subtitle and {len(vad_intervals)} "
                    f"frame-level vocal-energy intervals; exempting "
                    f"{len(nonverbal_intervals)} genuine non-verbal expression(s).",
                    flush=True,
                )
                suppression_input_index = next_input_index
                source_suppression_filter = (
                    f"[{suppression_input_index}:a]aresample={AUDIO_RATE},"
                    "aformat=channel_layouts=stereo,"
                    f"apad,atrim=duration={duration:.6f}[speech_suppression];"
                    "[background][speech_suppression]"
                    "amultiply[background_suppressed];"
                )
                background_label = "[background_suppressed]"
                ffmpeg_inputs.extend(("-i", str(speech_suppression_path)))
                next_input_index += 1
            except Exception as exc:
                has_source_suppression = False
                source_suppression_filter = ""
                background_label = "[background]"
                audio_realism.bump("mix_fallbacks")
                audio_realism.warn(
                    f"Source-speech suppression envelope failed; continuing without it: "
                    f"{type(exc).__name__}: {exc}"
                )

        nonverbal_filter = ""
        dialogue_mix_label = "dialogue_mix"
        if (
            (
                ENABLE_NONVERBAL_VOCAL_PASSTHROUGH
                or _tr15_chant_rows
            )
            and original_vocals_path is not None
            and nonverbal_intervals
        ):
            try:
                _write_vocal_passthrough_mask(
                    nonverbal_mask_path,
                    duration,
                    nonverbal_intervals,
                    AUDIO_RATE,
                    source_vocals_path=original_vocals_path,
                    dubbed_vocals_path=dubbed_vocals_path,
                )
                vocal_input_index = next_input_index
                mask_input_index = next_input_index + 1
                ffmpeg_inputs.extend(
                    (
                        "-i",
                        str(original_vocals_path),
                        "-i",
                        str(nonverbal_mask_path),
                    )
                )
                dialogue_mix_label = "dialogue_with_nonverbal"
                nonverbal_filter = (
                    f"[{vocal_input_index}:a]aresample={AUDIO_RATE},"
                    "aformat=channel_layouts=stereo,"
                    f"apad,atrim=duration={duration:.6f}[original_vocals];"
                    f"[{mask_input_index}:a]aresample={AUDIO_RATE},"
                    f"apad,atrim=duration={duration:.6f}[nonverbal_mask];"
                    "[original_vocals][nonverbal_mask]amultiply[nonverbal_vocals];"
                    "[dialogue_mix][nonverbal_vocals]amix=inputs=2:duration=first:"
                    "dropout_transition=0:normalize=0[dialogue_with_nonverbal];"
                )
            except Exception as exc:
                dialogue_mix_label = "dialogue_mix"
                nonverbal_filter = ""
                audio_realism.warn(
                    f"Nonverbal passthrough mask failed; skipping it: "
                    f"{type(exc).__name__}: {exc}"
                )

        room_tone_mix_filter = (
            f"[{room_tone_input_index}:a][{dialogue_mix_label}]"
            "amix=inputs=2:duration=first:"
            "dropout_transition=0:normalize=0,"
            if room_tone_input_index is not None
            else f"[{dialogue_mix_label}]"
        )
        try:
            before_background = _streaming_audio_metrics(
                background_path, "stage9_background_before"
            )
        except Exception:
            before_background = {"rms": 0.0}
        try:
            _speech_metrics_for_margin = before_dialogue
        except NameError:
            _speech_metrics_for_margin = {}
        if not isinstance(_speech_metrics_for_margin, dict):
            _speech_metrics_for_margin = {}
        background_margin_trim_db = _auto_background_margin_trim_db(
            _speech_metrics_for_margin,
            before_background if isinstance(before_background, dict) else {},
        )
        if background_margin_trim_db < -0.01:
            print(
                f"Auto background margin: trimming bed {background_margin_trim_db:.2f} dB "
                "(target >= 5.0 dB below dialogue, clamp [0, 6] dB).",
                flush=True,
            )
        tts_auto_gain = _auto_tts_gain_db(
            _speech_metrics_for_margin,
            before_background if isinstance(before_background, dict) else {},
        )
        if tts_auto_gain >= 0.01:
            print(
                f"Auto TTS gain: dialogue +{tts_auto_gain:.2f} dB "
                f"(target margin {float(TTS_TARGET_BG_MARGIN_DB):.1f} dB over bed, "
                f"max {float(TTS_AUTO_GAIN_MAX_DB):.1f} dB).",
                flush=True,
            )
        background_channels = _background_channels(background_path)
        if background_channels == 1:
            audio_realism.warn(
                "Background bed is mono (dual-mono risk); stage 1 true-stereo "
                "restoration should have rebuilt it — check stage1 logs."
            )
        variant_specs = (
            ("primary", "primary"),
            ("no_eq_loudnorm", "no_eq_loudnorm"),
            ("simple_limiter", "simple_limiter"),
        )
        # Round-11 theatrical variants (additive; the three base variants and
        # every fallback ladder stay byte-identical when flags are off).
        _tr_extra_variants = []
        if ENABLE_SPECTRAL_DUCKING:
            _tr_extra_variants.append(("spectral_duck", "spectral_duck"))
        if ENABLE_CROWD_PASSTHROUGH and _theatrical_crowd_rows():
            _tr_extra_variants.append(("crowd_alive", "crowd_alive"))
        if _tr_extra_variants:
            variant_specs = variant_specs + tuple(_tr_extra_variants)
        variants: list[tuple[str, str]] = []
        variant_metadata: dict[str, dict] = {}
        for name, mode in variant_specs:
            try:
                graph, metadata = _build_mix_filter_graph(
                    video_duration=duration,
                    source_suppression_filter=source_suppression_filter,
                    background_label=background_label,
                    gain_input_index=gain_input_index,
                    room_tone_input_index=room_tone_input_index,
                    dialogue_mix_label=dialogue_mix_label,
                    nonverbal_filter=nonverbal_filter,
                    room_tone_mix_filter=room_tone_mix_filter,
                    variant=mode,
                    background_margin_db=background_margin_trim_db,
                    tts_gain_db=tts_auto_gain,
                )
                variants.append((name, graph))
                variant_metadata[name] = metadata
            except Exception as exc:
                audio_realism.warn(
                    f"Could not build FFmpeg variant {name}: "
                    f"{type(exc).__name__}: {exc}"
                )
        if not variants:
            raise RuntimeError("No usable FFmpeg filter graph could be built.")
        mix_run = _run_ffmpeg_mix_variants(
            ffmpeg_inputs,
            variants,
            output,
            duration,
        )
    if not output.is_file() or output.stat().st_size <= 1024:
        raise RuntimeError("FFmpeg did not create the final mixed audio.")

    # Two-pass EBU R128 normalization of the final mix (only for the primary,
    # non-fallback path). Any failure leaves the output untouched and is recorded.
    two_pass_report = None
    if LOUDNESS_TWO_PASS and mix_run.get("used_variant") == "primary":
        two_pass_report = _two_pass_normalize_output(output)
        if isinstance(two_pass_report, dict):
            if two_pass_report.get("status") == "ok":
                pass
            else:
                audio_realism.warn(
                    f"Two-pass loudness normalization skipped: {two_pass_report.get('reason')}"
                )

    after_mix = _streaming_audio_metrics(output, "stage9_final_mix")
    loudness_measurement = _measure_integrated_loudness(output)
    if loudness_measurement is None:
        loudness = {
            "method": "skipped_long_or_short_audio",
            "value": None,
            "note": "FFmpeg loudnorm was applied; in-memory measurement skipped.",
        }
        print(
            "Final mix loudness was normalized with FFmpeg; skipped in-memory "
            "measurement for this long audio.",
            flush=True,
        )
    else:
        method, value = loudness_measurement
        loudness = {"method": method, "value": float(value)}
        if method == "rms_estimate_dbfs":
            audio_realism.bump("loudness_fallbacks")
        room_tone_note = (
            f"room-tone window starts at {room_tone_start:.2f}s."
            if room_tone_start is not None
            else "synthetic room-tone loop disabled."
        )
        print(
            f"Final mix {method}: {value:.2f}; {room_tone_note}",
            flush=True,
        )
    mix_qa = _run_mix_qa(
        output,
        subtitle_intervals,
        duration,
        float(TARGET_LOUDNESS_LUFS),
        loudness if isinstance(loudness, dict) else {},
    )
    relative_rms_db = _relative_db(
        before_dialogue.get("rms", 0.0), before_background.get("rms", 0.0)
    )
    presence_gain = _safe_mix_float(TTS_PRESENCE_GAIN, 1.12, 0.80, 1.35)
    duck_depth = _safe_mix_float(BACKGROUND_DUCK_DEPTH_DB, 4.5, 0.0, 10.0)
    presence_db = 20.0 * math.log10(max(presence_gain, 1e-8))
    active_relative_db = (
        float(round(relative_rms_db + presence_db - duck_depth, 2))
        if relative_rms_db is not None
        else None
    )
    used_variant = mix_run.get("used_variant", "primary")
    used_metadata = variant_metadata.get(
        used_variant, variant_metadata.get("primary", {})
    )
    fallbacks: list[str] = []
    if duck_report.get("fallback_used"):
        fallbacks.append("duck_unity_gain")
    if mix_run.get("fallback_used"):
        fallbacks.append(f"ffmpeg_{used_variant}")
    if used_variant == "simple_limiter":
        fallbacks.append("loudnorm_skipped")
    if room_tone_status.startswith("fallback"):
        fallbacks.append("room_tone_disabled")
    report = {
        "schema": "stage9_mix_loudness_diagnostics_v1",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "ok",
        "fallback_used": bool(fallbacks),
        "voice_cloning": False,
        "mix_qa": mix_qa,
        "settings": {
            "original_speech_attenuation_db": -float(
                ORIGINAL_SPEECH_SUPPRESSION_DB
            ),
            "original_speech_suppression_release_ms": float(
                ORIGINAL_SPEECH_SUPPRESSION_RELEASE_MS
            ),
            "auto_background_margin_db": float(background_margin_trim_db),
            "auto_background_margin_target_db": 5.0,
            "auto_tts_gain_db": float(tts_auto_gain),
            "tts_target_bg_margin_db": float(TTS_TARGET_BG_MARGIN_DB),
            "tts_auto_gain_max_db": float(TTS_AUTO_GAIN_MAX_DB),
            "background_channels": int(background_channels),
            "background_duck_depth_db": float(duck_depth),
            "background_duck_attack_ms": float(BACKGROUND_DUCK_ATTACK_MS),
            "background_duck_release_ms": float(BACKGROUND_DUCK_RELEASE_MS),
            "background_duck_hold_ms": float(BACKGROUND_DUCK_HOLD_MS),
            "tts_highpass_hz": float(TTS_HIGHPASS_HZ),
            "dialogue_highpass_hz": float(DIALOGUE_HIGHPASS_HZ),
            "tts_presence_gain": float(presence_gain),
            "tts_presence_treble_db": float(TTS_PRESENCE_TREBLE_DB),
            "target_loudness_lufs": float(TARGET_LOUDNESS_LUFS),
            "final_true_peak_dbtp": float(FINAL_TRUE_PEAK_DBTP),
            "final_peak_limit": float(FINAL_PEAK_LIMIT),
            "continuous_room_tone": bool(ENABLE_CONTINUOUS_ROOM_TONE),
            "room_tone_status": room_tone_status,
        },
        "before": {
            "background": before_background,
            "dialogue": before_dialogue,
            "tts_vs_background_rms_db": relative_rms_db,
            "tts_vs_background_active_db": active_relative_db,
            "presence_gain_db": float(round(presence_db, 2)),
            "active_dialogue_duck_db": float(-duck_depth),
        },
        "ducking": duck_report,
        "dialogue_cleanup": {
            "highpass_hz": float(DIALOGUE_HIGHPASS_HZ),
            "highpass_status": used_metadata.get("highpass_status", "unknown"),
            "limiter_status": {
                "dialogue_limiter": "alimiter=limit=0.95:level=false",
                "final_limiter": f"alimiter=limit={FINAL_PEAK_LIMIT:.4f}:level=false",
                "variant": used_variant,
            },
            "presence_gain": used_metadata.get("presence_gain", presence_gain),
            "presence_treble_db": used_metadata.get("presence_treble_db", 0.0),
        },
        "normalization": {
            "status": (
                two_pass_report.get("status")
                if (isinstance(two_pass_report, dict) and two_pass_report.get("status") == "ok")
                else used_metadata.get("loudnorm_status", "unknown")
            ),
            "fallback_used": used_variant == "simple_limiter",
            "target_loudness_lufs": float(TARGET_LOUDNESS_LUFS),
            "true_peak_dbtp": float(FINAL_TRUE_PEAK_DBTP),
            "sample_peak_limit": float(FINAL_PEAK_LIMIT),
            "linear_mode": used_variant == "primary" and LOUDNESS_TWO_PASS is False,
            "two_pass_normalization": two_pass_report,
        },
        "ffmpeg": mix_run,
        "after": {
            "mix": after_mix,
            "loudness_measurement": loudness,
        },
        "fallbacks": fallbacks,
        "clipped": bool(after_mix.get("clipped")),
        "silent": bool(after_mix.get("silent")),
        "warnings": audio_realism.snapshot().get("warnings", [])[-20:],
    }
    _write_mix_diagnostics(output, report)
    try:
        audio_realism.record(
            "final_mix",
            final_seconds=after_mix.get("duration_seconds"),
            fallback_used=bool(fallbacks),
            clip_check=after_mix,
            target_loudness_lufs=float(TARGET_LOUDNESS_LUFS),
            measured_loudness=loudness,
            voice_cloning=False,
        )
        audio_realism.write_report(
            output.parent.parent / "audio_realism_diagnostics.json"
        )
    except Exception as exc:
        audio_realism.warn(
            f"Could not finalize Stage 9 diagnostics: {type(exc).__name__}: {exc}"
        )
    # Round-13 built-in quality audit (additive, gated): in-process forensic
    # audit of the final rendered soundtrack (integrated loudness, true peak,
    # LR correlation, sub-80 Hz rumble, dead air, stretch saturation and the
    # composite studio_realism_score 0-100), merged into
    # audio_realism_diagnostics.json for the Kaggle completion-card badge.
    try:
        from config import ENABLE_BUILTIN_QUALITY_AUDIT as _tr13_audit_on
        if _tr13_audit_on:
            from perceptual_realism import forensic_audio_audit as _tr13_forensic
            _tr13_stretch = None
            try:
                _tr13_rep_path = (
                    STAGE_DIRS["alignment"] / "alignment_report.json"
                )
                if _tr13_rep_path.is_file():
                    _tr13_stretch = json.loads(
                        _tr13_rep_path.read_text(encoding="utf-8")
                    )
            except Exception:
                _tr13_stretch = None
            _tr13_metrics = _tr13_forensic(
                output, stretch_report=_tr13_stretch
            )
            if (
                isinstance(_tr13_metrics, dict)
                and _tr13_metrics.get("studio_realism_score") is not None
            ):
                _tr13_diag_path = (
                    output.parent.parent / "audio_realism_diagnostics.json"
                )
                _tr13_diag = {}
                try:
                    if _tr13_diag_path.is_file():
                        _loaded = json.loads(
                            _tr13_diag_path.read_text(encoding="utf-8")
                        )
                        if isinstance(_loaded, dict):
                            _tr13_diag = _loaded
                except Exception:
                    _tr13_diag = {}
                _tr13_diag["round13_studio_quality"] = _tr13_metrics
                _tr13_diag["studio_realism_score"] = _tr13_metrics.get(
                    "studio_realism_score"
                )
                try:
                    _tr13_diag_path.write_text(
                        json.dumps(
                            _tr13_diag, indent=2, ensure_ascii=False
                        ),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
                print(
                    f"Round-13 studio audio quality score: "
                    f"{_tr13_metrics.get('studio_realism_score')}/100 "
                    f"(persisted in audio_realism_diagnostics.json).",
                    flush=True,
                )
    except Exception as exc:
        audio_realism.warn(
            f"Round-13 quality audit skipped ({type(exc).__name__}: {exc})."
        )
    # Round-14 source-vs-dubbed comparison (additive, gated): perceptual delta
    # between the original source track (source vocals + pristine background)
    # and the final dubbed mix - integrated LUFS delta, speech-to-background
    # SNR delta, spectral centroid similarity, stereo width (LR correlation)
    # delta and active speech coverage - persisted under
    # "source_vs_dubbed_comparison" for the completion-card delta summary.
    try:
        from config import ENABLE_SOURCE_DUB_COMPARISON as _tr14_cmp_on
        if _tr14_cmp_on:
            from acoustic_mastery import compare_source_vs_dubbed as _tr14_compare
            _tr14_src_audio = None
            _tr14_src_rate = AUDIO_RATE
            _tr14_src_path = original_vocals_path
            if _tr14_src_path is None or not Path(_tr14_src_path).is_file():
                _tr14_alt = STAGE_DIRS["separation"] / "vocals.wav"
                _tr14_src_path = _tr14_alt if _tr14_alt.is_file() else None
            try:
                if _tr14_src_path is not None:
                    _tr14_voc, _tr14_src_rate = sf.read(
                        str(_tr14_src_path), dtype="float32", always_2d=True
                    )
                    _tr14_src_rate = int(_tr14_src_rate) or AUDIO_RATE
                    _tr14_bg_audio = None
                    if _tr14_source_background is not None and Path(
                        _tr14_source_background
                    ).is_file():
                        _tr14_bg_audio, _tr14_bg_rate = sf.read(
                            str(_tr14_source_background),
                            dtype="float32",
                            always_2d=True,
                        )
                        _tr14_bg_rate = int(_tr14_bg_rate) or _tr14_src_rate
                        if _tr14_bg_rate != _tr14_src_rate and _tr14_bg_audio.shape[0] > 1:
                            import numpy as _tr14_np
                            _t = _tr14_np.linspace(
                                0.0, 1.0, _tr14_bg_audio.shape[0]
                            )
                            _t2 = _tr14_np.linspace(
                                0.0,
                                1.0,
                                int(
                                    round(
                                        _tr14_bg_audio.shape[0]
                                        * _tr14_src_rate
                                        / _tr14_bg_rate
                                    )
                                ),
                            )
                            _res = _tr14_np.empty(
                                (_t2.size, _tr14_bg_audio.shape[1]),
                                dtype=_tr14_np.float32,
                            )
                            for _c in range(_tr14_bg_audio.shape[1]):
                                _res[:, _c] = _tr14_np.interp(
                                    _t2, _t, _tr14_bg_audio[:, _c]
                                )
                            _tr14_bg_audio = _res
                        _n = min(_tr14_voc.shape[0], _tr14_bg_audio.shape[0])
                        _tr14_src_audio = _tr14_voc[:_n] + _tr14_bg_audio[:_n]
                    else:
                        _tr14_src_audio = _tr14_voc
            except Exception:
                _tr14_src_audio = None
            _tr14_dub_audio = None
            try:
                _tr14_dub_audio, _tr14_dub_rate = sf.read(
                    str(output), dtype="float32", always_2d=True
                )
                _tr14_dub_rate = int(_tr14_dub_rate) or AUDIO_RATE
            except Exception:
                _tr14_dub_audio = None
            if _tr14_src_audio is not None and _tr14_dub_audio is not None:
                _tr14_cmp = _tr14_compare(
                    _tr14_src_audio,
                    _tr14_dub_audio,
                    AUDIO_RATE,
                    intervals=speech_intervals,
                )
                if isinstance(_tr14_cmp, dict) and _tr14_cmp.get("status") == "ok":
                    _tr14_diag_path = (
                        output.parent.parent / "audio_realism_diagnostics.json"
                    )
                    _tr14_diag = {}
                    try:
                        if _tr14_diag_path.is_file():
                            _loaded = json.loads(
                                _tr14_diag_path.read_text(encoding="utf-8")
                            )
                            if isinstance(_loaded, dict):
                                _tr14_diag = _loaded
                    except Exception as _tr14_exc:
                        audio_realism.bump("round14_hook_fallbacks")
                        audio_realism.warn(
                            f"Round-14 diagnostics reload fallback "
                            f"({type(_tr14_exc).__name__}: {_tr14_exc})."
                        )
                        _tr14_diag = {}
                    _tr14_diag["source_vs_dubbed_comparison"] = _tr14_cmp
                    try:
                        # Atomic tmp+replace: matches audio_realism.write_report
                        # so badge readers can never observe a torn file.
                        _tr14_diag_tmp = _tr14_diag_path.with_suffix(
                            _tr14_diag_path.suffix + ".tmp"
                        )
                        _tr14_diag_tmp.write_text(
                            json.dumps(
                                _tr14_diag, indent=2, ensure_ascii=False
                            ),
                            encoding="utf-8",
                        )
                        _tr14_diag_tmp.replace(_tr14_diag_path)
                    except Exception as _tr14_exc:
                        audio_realism.bump("round14_hook_fallbacks")
                        audio_realism.warn(
                            f"Round-14 comparison persistence failed "
                            f"({type(_tr14_exc).__name__}: {_tr14_exc}); "
                            "metrics stay in-memory only."
                        )
                    print(
                        f"Round-14 source-vs-dubbed comparison: {_tr14_cmp}",
                        flush=True,
                    )
    except Exception as exc:
        audio_realism.warn(
            f"Round-14 source-vs-dubbed comparison skipped "
            f"({type(exc).__name__}: {exc})."
        )
    # Round-15 engine 9 (additive, gated): frame-PTS drift lock - pad or
    # trim the master to the exact frame-quantized video duration (+-1 ms)
    # so the render length can never drift against picture.  Failure keeps
    # the untouched master (finite-safe, never raises).
    try:
        from config import ENABLE_FRAME_PTS_DRIFT_LOCK as _tr15_pts_on
        if _tr15_pts_on:
            from stage2_9_theatrical_plus import (
                exact_video_sample_count as _tr15_evsc,
                probe_frame_rate as _tr15_fps_fn,
                resolve_input_video as _tr15_riv,
            )
            _tr15_fps = _tr15_fps_fn()
            _tr15_target = None
            _tr15_vid = _tr15_riv()
            if _tr15_vid is not None and _tr15_fps:
                try:
                    import subprocess as _tr15_sp
                    _tr15_pr = _tr15_sp.run(
                        [
                            "ffprobe",
                            "-v",
                            "error",
                            "-show_entries",
                            "format=duration",
                            "-of",
                            "default=nw=1:nk=1",
                            str(_tr15_vid),
                        ],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    _tr15_vdur = float(_tr15_pr.stdout.strip())
                    if _tr15_vdur > 0:
                        _tr15_target = _tr15_evsc(
                            _tr15_vdur, AUDIO_RATE, _tr15_fps
                        )
                except Exception:
                    _tr15_target = None
            if _tr15_target is None:
                _tr15_target = _tr15_evsc(
                    duration, AUDIO_RATE, _tr15_fps or None
                )
            if _tr15_target and _tr15_target > 0:
                import soundfile as _tr15_sf
                _tr15_data, _tr15_sr = _tr15_sf.read(
                    str(output), dtype="float32", always_2d=True
                )
                _tr15_n = int(_tr15_data.shape[0])
                if _tr15_n < _tr15_target:
                    _tr15_data = np.concatenate(
                        [
                            _tr15_data,
                            np.zeros(
                                (
                                    _tr15_target - _tr15_n,
                                    _tr15_data.shape[1],
                                ),
                                dtype=np.float32,
                            ),
                        ],
                        axis=0,
                    )
                elif _tr15_n > _tr15_target:
                    _tr15_data = _tr15_data[:_tr15_target]
                if int(_tr15_data.shape[0]) != _tr15_n:
                    _tr15_sf.write(
                        str(output),
                        _tr15_data,
                        _tr15_sr,
                        subtype="PCM_16",
                    )
                    print(
                        f"Round-15 frame-PTS drift lock: master "
                        f"{_tr15_n} -> {_tr15_data.shape[0]} samples "
                        f"(fps={_tr15_fps}).",
                        flush=True,
                    )
    except Exception as _tr15_exc:
        print(
            f"WARNING: Round-15 frame-PTS drift lock failed "
            f"({type(_tr15_exc).__name__}: {_tr15_exc}); master kept as "
            "rendered.",
            flush=True,
        )
    # Round-16 engine 8 (additive, gated): post-master true-peak micro-
    # declipper + codec headroom guard - 4x oversampled ISP check; any
    # transient above -1.3 dBTP gets a transparent 1.5 ms look-ahead
    # brickwall ceiling at -1.5 dBTP (0.841 linear) so the downstream
    # AAC psychoacoustic encode lands <= -1.0 dBTP.  Failure keeps the
    # rendered master untouched.
    try:
        from config import ENABLE_CODEC_HEADROOM_GUARD as _tr16_hp_on
        if _tr16_hp_on:
            from stage2_9_cinematic_finish import (
                codec_headroom_ceiling as _tr16_ceiling,
            )
            import soundfile as _tr16_sf8
            _tr16_info8 = _tr16_sf8.info(str(output))
            _tr16_m8, _tr16_mr8 = _tr16_sf8.read(
                str(output), dtype="float32", always_2d=True
            )
            _tr16_mc8, _tr16_rep8 = _tr16_ceiling(
                _tr16_m8, int(_tr16_mr8) or AUDIO_RATE
            )
            if _tr16_rep8.get("status") == "limited":
                _tr16_sf8.write(
                    str(output),
                    np.nan_to_num(
                        _tr16_mc8, copy=False,
                        nan=0.0, posinf=0.0, neginf=0.0,
                    ),
                    int(_tr16_mr8) or AUDIO_RATE,
                    subtype=str(_tr16_info8.subtype or "PCM_16"),
                )
                print(
                    f"Round-16 codec headroom guard: ISP "
                    f"{_tr16_rep8.get('before_dbtp')} -> "
                    f"{_tr16_rep8.get('after_dbtp')} dBTP "
                    "(ceiling -1.5 dBTP, 1.5 ms look-ahead).",
                    flush=True,
                )
    except Exception as _tr16_exc:
        print(
            f"WARNING: Round-16 codec headroom guard failed "
            f"({type(_tr16_exc).__name__}: {_tr16_exc}); master kept as "
            "rendered.",
            flush=True,
        )
    # Round-20 engine 6 (additive, gated): subtitle/audio sync gate -
    # persisted final cue placements vs the mixed audio timeline.
    try:
        from config import ENABLE_SUBTITLE_AUDIO_SYNC_GATE as _tr20_gate9
        if _tr20_gate9:
            from broadcast_polish_realism import (
                subtitle_sync_gate_report as _tr20_gate_fn9,
            )
            _tr20_gate_r9 = _tr20_gate_fn9(
                STAGE_DIRS["alignment"], output, video_duration
            )
            if _tr20_gate_r9:
                print(
                    "Round-20 subtitle/audio sync gate: "
                    f"status={_tr20_gate_r9.get('status')} "
                    f"cues={_tr20_gate_r9.get('cues')} "
                    f"drift_ms={_tr20_gate_r9.get('drift_ms')}",
                    flush=True,
                )
    except Exception as _tr20_g9_exc:
        print(
            f"WARNING: Round-20 subtitle/audio sync gate failed "
            f"({type(_tr20_g9_exc).__name__}: {_tr20_g9_exc}); mix unaffected.",
            flush=True,
        )
    # Round-21 engine 9 (additive, gated): psychoacoustic masking-release
    # final limiter - 12 ms RMS levelling plus 1.5 ms look-ahead
    # brickwall at -1.5 dBTP with smooth release, applied after the
    # two-pass loudness normalization so transients punch through
    # without pumping and AAC headroom is preserved.
    try:
        from config import ENABLE_PSYCHOACOUSTIC_LIMITER as _tr21_lim_on

        if _tr21_lim_on:
            from deep_research_realism import (
                psychoacoustic_limiter_file as _tr21_lim_fn,
            )

            _tr21_lim_rep = _tr21_lim_fn(output)
            if _tr21_lim_rep:
                print(
                    "Round-21 psychoacoustic limiter: "
                    f"status={_tr21_lim_rep.get('status')} "
                    f"before={_tr21_lim_rep.get('before_peak_dbfs')} dBFS "
                    f"after={_tr21_lim_rep.get('after_peak_dbfs')} dBFS "
                    f"ceiling={_tr21_lim_rep.get('ceiling_dbtp')} dBTP "
                    f"GR={_tr21_lim_rep.get('gain_reduction_db')} dB.",
                    flush=True,
                )
    except Exception as _tr21_lim_exc:
        print(
            f"WARNING: Round-21 psychoacoustic limiter failed "
            f"({type(_tr21_lim_exc).__name__}: {_tr21_lim_exc}); mix unaffected.",
            flush=True,
        )
    return output


def run(
    background_path: Path,
    dubbed_vocals_path: Path,
    video_duration: float,
    *,
    original_vocals_path: Path | None = None,
    speech_intervals: list[dict] | None = None,
    spoken_word_intervals: list[dict[str, float]] | None = None,
) -> Path:
    """Non-breaking Stage 9 entry point; every failure has a finite fallback."""
    from config import MAYA2_DIRECT_ONLY as _maya2_direct_on

    if _maya2_direct_on:
        # Maya2-direct: plain dialogue + background sum (no ducking, suppression,
        # auto-gain or DSP).  Same finite fallback mixer, writing the same file.
        print("[maya2-direct] Stage 9: plain dialogue + background mix.", flush=True)
        return _write_fallback_mix(
            background_path,
            dubbed_vocals_path,
            video_duration,
            STAGE_DIRS["mix"] / "final_mix.wav",
        )
    try:
        return _run_unsafe(
            background_path,
            dubbed_vocals_path,
            video_duration,
            original_vocals_path=original_vocals_path,
            speech_intervals=speech_intervals,
            spoken_word_intervals=spoken_word_intervals,
        )
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}"
        audio_realism.bump("mix_fallbacks")
        audio_realism.bump("audio_cleanup_fallbacks")
        audio_realism.warn(
            f"Stage 9 FFmpeg mix failed; using finite PCM fallback: {message}"
        )
        try:
            return _write_fallback_mix(
                background_path,
                dubbed_vocals_path,
                video_duration,
                STAGE_DIRS["mix"] / "final_mix.wav",
            )
        except Exception as fallback_exc:
            audio_realism.warn(
                f"Stage 9 finite PCM fallback also failed; writing bounded silence: "
                f"{type(fallback_exc).__name__}: {fallback_exc}"
            )
            output = STAGE_DIRS["mix"] / "final_mix.wav"
            duration = _safe_duration(video_duration)
            frames = max(1, int(duration * AUDIO_RATE))
            _stage9_safe_write(output, np.zeros((frames, 2), dtype=np.float32))
            try:
                _write_mix_diagnostics(
                    output,
                    {
                        "schema": "stage9_mix_loudness_diagnostics_v1",
                        "generated_at": time.strftime(
                            "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                        ),
                        "status": "silent_last_resort_fallback",
                        "fallback_used": True,
                        "voice_cloning": False,
                        "settings": {
                            "target_loudness_lufs": float(TARGET_LOUDNESS_LUFS),
                            "final_peak_limit": float(FINAL_PEAK_LIMIT),
                        },
                        "before": {},
                        "dialogue_cleanup": {
                            "highpass_status": "unavailable",
                            "limiter_status": "unavailable",
                        },
                        "normalization": {
                            "status": "skipped_last_resort_fallback",
                            "fallback_used": True,
                            "target_loudness_lufs": float(TARGET_LOUDNESS_LUFS),
                        },
                        "after": {
                            "mix": _streaming_audio_metrics(
                                output, "silent_last_resort_mix"
                            ),
                            "loudness_measurement": {
                                "method": "skipped",
                                "value": None,
                            },
                        },
                        "fallbacks": ["stage9_ffmpeg_failure", "finite_pcm_failure", "silence"],
                        "clipped": False,
                        "silent": True,
                        "error": message,
                        "fallback_error": f"{type(fallback_exc).__name__}: {fallback_exc}",
                    },
                )
                audio_realism.write_report(
                    output.parent.parent / "audio_realism_diagnostics.json"
                )
            except Exception:
                pass
            return output
