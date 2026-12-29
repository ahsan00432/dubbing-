from __future__ import annotations

import os
import subprocess
import json  # Round-21 audit fix: json.loads sites referenced it unbound
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from config import (
    AUDIO_RATE,
    ECHO_ROOM_REVERB_WET,
    ENABLE_TTS_COMPRESSION,
    MAINS_HUM_HZ,
    STAGE_DIRS,
    TTS_COMPRESSION_RATIO,
    TTS_COMPRESSION_THRESHOLD_DB,
    TTS_PRESENCE_BOOST_DB,
    ENABLE_PERSPECTIVE_FILTERING,
    ENABLE_ROOM_REVERB_MATCHING,
    ENABLE_VOCAL_EFFORT_EQ,
    ENABLE_ADAPTIVE_DEESSER,
)
from utils_gpu import read_audio_cached, run_ffmpeg_with_progress

# Studio mix chain (forensic audit fixes, dubbing_audit_report.json).
# HPF raised to kill 24% sub-80 Hz rumble; compression/presence come from
# the TTS_COMPRESSION_* / TTS_PRESENCE_BOOST_DB config contract.
_DIALOGUE_HIGHPASS_HZ = 85.0  # source dialogue bus
_TTS_HIGHPASS_HZ = 95.0  # TTS clips
COMPRESSOR_THRESHOLD_DBFS = TTS_COMPRESSION_THRESHOLD_DB  # -24.0 dBFS
COMPRESSOR_RATIO = TTS_COMPRESSION_RATIO  # 2.6:1
COMPRESSOR_ATTACK_MS = 15.0
COMPRESSOR_RELEASE_MS = 120.0
DEESSER_CENTER_HZ = 6800.0
DEESSER_BAND_LOW_HZ = 5900.0
DEESSER_BAND_HIGH_HZ = 7700.0
DEESSER_DEPTH_DB = 2.0  # maximum sibilance reduction, dB
PRESENCE_CENTER_HZ = 3200.0
PRESENCE_GAIN_DB = TTS_PRESENCE_BOOST_DB  # +1.1 dB
PRESENCE_Q = 0.9
TRUE_PEAK_CEILING = 0.891  # -1.0 dBTP
# Narrow mains-hum notch (audit: +4.5 dB 150 Hz excess) == ffmpeg
# bandreject=f=150:width_type=h:w=6  (Q = f / bandwidth = 150 / 6 = 25).
# MAINS_HUM_HZ comes from config (env AHSAN_MAINS_HUM_HZ, default 150.0).
MAINS_HUM_NOTCH_Q = 25.0
MAINS_HUM_NOTCH_ENABLED = True


def _voiced_offset_decay_slopes(
    source: np.ndarray,
    start_sample: int,
    end_sample: int,
    frame_samples: int,
    sample_rate: int,
) -> list[float]:
    segment = source[start_sample:end_sample]
    if segment.size == 0:
        return []
    frame_count = int(math.ceil(len(segment) / frame_samples))
    padded = np.pad(
        segment,
        ((0, frame_count * frame_samples - len(segment)), (0, 0)),
    )
    rms = np.sqrt(
        np.mean(
            np.square(
                padded.reshape(frame_count, frame_samples, source.shape[1]),
                dtype=np.float64,
            ),
            axis=(1, 2),
        )
    )
    voiced = rms >= 10 ** (-45.0 / 20.0)
    offsets = [
        start_sample + min(len(segment), (index + 1) * frame_samples)
        for index in range(max(0, len(voiced) - 1))
        if voiced[index] and not voiced[index + 1]
    ]
    if len(voiced) and voiced[-1]:
        offsets.append(end_sample)

    slopes = []
    minimum_tail = int(round(sample_rate * 0.08))
    maximum_tail = int(round(sample_rate * 0.16))
    for offset in offsets:
        tail_count = min(maximum_tail, max(0, len(source) - offset))
        if tail_count < minimum_tail:
            continue
        tail = source[offset : offset + tail_count]
        tail_frames = int(math.ceil(len(tail) / frame_samples))
        padded_tail = np.pad(
            tail,
            ((0, tail_frames * frame_samples - len(tail)), (0, 0)),
        )
        tail_rms = np.sqrt(
            np.mean(
                np.square(
                    padded_tail.reshape(
                        tail_frames,
                        frame_samples,
                        source.shape[1],
                    ),
                    dtype=np.float64,
                ),
                axis=(1, 2),
            )
        )
        preceding = source[max(start_sample, offset - 5 * frame_samples) : offset]
        speech_rms = float(
            np.sqrt(np.mean(np.square(preceding, dtype=np.float64)))
        ) if preceding.size else 0.0
        if speech_rms <= 1e-8:
            continue
        tail_db = 20.0 * np.log10(
            np.maximum(tail_rms / speech_rms, 1e-8)
        )
        tail_times = (np.arange(tail_frames) + 0.5) * frame_samples / sample_rate
        measurable = (tail_db >= -60.0) & (tail_db <= -2.0)
        if np.count_nonzero(measurable) < 4:
            continue
        slopes.append(
            float(
                np.polyfit(tail_times[measurable], tail_db[measurable], 1)[0]
            )
        )
    return slopes


def analyze_source_acoustics(
    vocals_path: Path,
    speech_intervals: list[dict],
    *,
    sample_rate: int = AUDIO_RATE,
) -> list[dict[str, float | int | bool | str | None]]:
    from scipy.signal import stft

    profiles = []
    ordered = sorted(
        (
            float(interval["start"]),
            float(interval["end"]),
            index,
        )
        for index, interval in enumerate(speech_intervals)
    )
    source, source_rate = read_audio_cached(vocals_path)
    if source_rate != sample_rate or source.shape[1] not in (1, 2):
        raise RuntimeError(
            f"Scene analysis requires vocals.wav at {sample_rate} Hz with one "
            f"or two channels; got {source_rate} Hz and {source.shape[1]}."
        )
    for start, end, interval_index in ordered:
        if not math.isfinite(start) or not math.isfinite(end) or end <= start:
            raise ValueError(
                f"Invalid speech interval for scene analysis: {start}–{end}."
            )
        start_sample = max(0, int(round(start * sample_rate)))
        end_sample = min(len(source), int(round(end * sample_rate)))
        if end_sample - start_sample < int(sample_rate * 0.25):
            continue
        samples = source[start_sample:end_sample]
        mono = np.mean(samples, axis=1, dtype=np.float64)
        mono -= np.mean(mono)
        frame_samples = max(1, int(round(sample_rate * 0.01)))
        segment_frames = int(math.ceil(len(samples) / frame_samples))
        padded_segment = np.pad(
            samples,
            ((0, segment_frames * frame_samples - len(samples)), (0, 0)),
        )
        frame_rms = np.sqrt(
            np.mean(
                np.square(
                    padded_segment.reshape(
                        segment_frames, frame_samples, source.shape[1]
                    ),
                    dtype=np.float64,
                ),
                axis=(1, 2),
            )
        )
        voiced_frames = frame_rms >= 10 ** (-45.0 / 20.0)
        frequencies, frame_times, spectrum = stft(
            mono,
            fs=sample_rate,
            window="hann",
            nperseg=1024,
            noverlap=768,
            nfft=1024,
            boundary=None,
            padded=False,
            scaling="spectrum",
        )
        spectrum_power = np.square(np.abs(spectrum))
        rms_frame_indices = np.clip(
            np.floor(frame_times * sample_rate / frame_samples).astype(int),
            0,
            max(0, segment_frames - 1),
        )
        spectral_voiced_frames = voiced_frames[rms_frame_indices]
        if np.any(spectral_voiced_frames):
            power = np.mean(
                spectrum_power[:, spectral_voiced_frames],
                axis=1,
                dtype=np.float64,
            )
        else:
            power = np.zeros(len(frequencies), dtype=np.float64)
        total_power = float(np.sum(power))
        if total_power <= 1e-12:
            lower_hz = upper_hz = bandwidth_hz = 0.0
            bandwidth_ratio = 0.0
            high_band_dbfs = -120.0
        else:
            cumulative = np.cumsum(power) / total_power
            lower_hz = float(
                frequencies[
                    min(
                        int(np.searchsorted(cumulative, 0.05)),
                        len(frequencies) - 1,
                    )
                ]
            )
            upper_hz = float(
                frequencies[
                    min(
                        int(np.searchsorted(cumulative, 0.95)),
                        len(frequencies) - 1,
                    )
                ]
            )
            bandwidth_hz = max(0.0, upper_hz - lower_hz)
            band_power = float(
                np.sum(power[(frequencies >= 300.0) & (frequencies <= 3400.0)])
            )
            high_power = float(
                np.sum(
                    power[(frequencies >= 4500.0) & (frequencies <= 8000.0)]
                )
            )
            bandwidth_ratio = band_power / total_power
            high_band_dbfs = 10.0 * math.log10(high_power + 1e-12)

        decay_slopes = _voiced_offset_decay_slopes(
            source,
            start_sample,
            end_sample,
            frame_samples,
            sample_rate,
        )
        decay_slope_db_per_sec = (
            float(np.median(decay_slopes)) if decay_slopes else None
        )
        reverb_decay_seconds = (
            min(2.0, 60.0 / abs(decay_slope_db_per_sec))
            if decay_slope_db_per_sec is not None and decay_slope_db_per_sec < 0
            else 0.0
        )

        telephone = bandwidth_ratio > 0.91 and high_band_dbfs < -48.0
        acoustic_env = (
            "telephone"
            if telephone
            else "echo_room"
            if decay_slope_db_per_sec is not None
            and decay_slope_db_per_sec > -28.0
            else "close_studio"
        )
        profiles.append(
            {
                "interval_index": interval_index,
                "start": start,
                "end": end,
                "spectral_low_hz": round(lower_hz, 1),
                "spectral_high_hz": round(upper_hz, 1),
                "spectral_bandwidth_hz": round(bandwidth_hz, 1),
                "bandwidth_ratio": round(bandwidth_ratio, 4),
                "high_band_dbfs": round(high_band_dbfs, 2),
                "phone_call": telephone,
                "acoustic_env": acoustic_env,
                "tail_decay_slope_db_per_sec": (
                    round(decay_slope_db_per_sec, 2)
                    if decay_slope_db_per_sec is not None
                    else None
                ),
                "reverb_decay_seconds": round(reverb_decay_seconds, 3),
            }
        )
    return profiles


def _ltas_8_band(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    samples = np.nan_to_num(
        np.asarray(audio, dtype=np.float32),
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if samples.ndim == 2:
        samples = np.mean(samples, axis=1)
    samples = np.asarray(samples, dtype=np.float32).reshape(-1)
    if len(samples) == 0 or sample_rate <= 0:
        return np.asarray([], dtype=np.float32), np.asarray([], dtype=np.float32)
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples)))) ** 2
    frequencies = np.fft.rfftfreq(len(samples), d=1.0 / sample_rate)
    edges = np.geomspace(80.0, min(sample_rate / 2.0, 16000.0), 9)
    ltas = np.zeros(8, dtype=np.float32)
    for index in range(8):
        mask = (frequencies >= edges[index]) & (frequencies < edges[index + 1])
        if np.any(mask):
            ltas[index] = 10.0 * np.log10(
                np.mean(spectrum[mask], dtype=np.float64) + 1e-12
            )
        else:
            ltas[index] = -120.0
    return frequencies, ltas


def _apply_character_ltas_match(
    audio: np.ndarray,
    sample_rate: int,
    neutral_reference: np.ndarray,
    *,
    blend_strength: float = 0.45,
) -> np.ndarray:
    """Match the source character's 8-band long-term spectral envelope."""
    samples = np.nan_to_num(
        np.asarray(audio, dtype=np.float32),
        copy=True,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    was_mono = samples.ndim == 1
    channels = samples[:, None] if was_mono else samples
    if channels.ndim != 2 or len(channels) == 0:
        return samples
    blend = float(np.clip(blend_strength, 0.0, 1.0))
    if blend <= 0:
        return samples
    _reference_frequencies, reference_ltas = _ltas_8_band(neutral_reference, sample_rate)
    frequencies, source_ltas = _ltas_8_band(channels, sample_rate)
    if len(reference_ltas) != 8 or len(source_ltas) != 8 or len(frequencies) == 0:
        return samples
    gain_db = np.clip(reference_ltas - source_ltas, -12.0, 12.0) * blend
    edges = np.geomspace(80.0, min(sample_rate / 2.0, 16000.0), 9)
    gain_curve = np.ones(len(frequencies), dtype=np.float32)
    for index in range(8):
        mask = (frequencies >= edges[index]) & (frequencies < edges[index + 1])
        gain_curve[mask] = 10.0 ** (gain_db[index] / 20.0)
    matched_channels = []
    for channel in range(channels.shape[1]):
        spectrum = np.fft.rfft(channels[:, channel])
        matched = np.fft.irfft(spectrum * gain_curve[: len(spectrum)], n=len(channels))
        matched_channels.append(matched)
    matched = np.stack(matched_channels, axis=1).astype(np.float32)
    return matched[:, 0] if was_mono else matched


def _apply_dynamic_deesser(
    audio: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    """Dynamic de-esser centred at 6.8 kHz, depth capped at -2 dB."""
    samples = np.nan_to_num(
        np.asarray(audio, dtype=np.float32),
        copy=True,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    was_mono = samples.ndim == 1
    channels = samples[:, None] if was_mono else samples
    if channels.ndim != 2 or len(channels) < 16 or sample_rate <= 17000:
        return samples
    try:
        from scipy.signal import butter, sosfiltfilt

        sos = butter(
            2,
            (
                DEESSER_BAND_LOW_HZ,
                min(DEESSER_BAND_HIGH_HZ, sample_rate * 0.45),
            ),
            btype="bandpass",
            fs=sample_rate,
            output="sos",
        )
        pad_length = min(3 * (2 * len(sos) + 1), len(channels) - 1)
        matched_channels = []
        for channel in range(channels.shape[1]):
            sibilance = sosfiltfilt(
                sos,
                channels[:, channel],
                padlen=pad_length,
            )
            frame = max(1, int(round(sample_rate * 0.005)))
            frames = int(np.ceil(len(sibilance) / frame))
            padded = np.pad(sibilance, (0, frames * frame - len(sibilance)))
            rms = np.sqrt(
                np.mean(
                    np.square(padded.reshape(frames, frame), dtype=np.float64),
                    axis=1,
                )
            )
            threshold = 10 ** (-28.0 / 20.0)
            envelope_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
            threshold_db = 20.0 * np.log10(threshold)
            # Reduce only above threshold, 3:1 slope, depth capped at
            # -DEESSER_DEPTH_DB (studio spec: max -2 dB at 6.8 kHz).
            over_db = np.maximum(0.0, envelope_db - threshold_db)
            reduction_db = np.minimum(over_db * 0.75, DEESSER_DEPTH_DB)
            gain = 10.0 ** (-reduction_db / 20.0)
            gain_full = np.repeat(gain, frame)[: len(channels)]
            matched_channels.append(
                channels[:, channel] - sibilance * (1.0 - gain_full)
            )
        matched = np.nan_to_num(
            np.stack(matched_channels, axis=1).astype(np.float32),
            copy=False,
        )
    except Exception:
        return samples
    return matched[:, 0] if was_mono else matched


def _apply_dialogue_highpass(
    audio: np.ndarray,
    sample_rate: int,
    cutoff_hz: float = _DIALOGUE_HIGHPASS_HZ,
) -> np.ndarray:
    """Apply a 6th-order 115 Hz Butterworth high-pass filter to dialogue audio."""
    samples = np.nan_to_num(
        np.asarray(audio, dtype=np.float32),
        copy=True,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    was_mono = samples.ndim == 1
    channels = samples[:, None] if was_mono else samples
    if (
        channels.ndim != 2
        or len(channels) < 4
        or sample_rate <= 2 * cutoff_hz
        or float(np.ptp(channels)) <= 1e-6
    ):
        return samples
    from scipy.signal import butter, sosfilt, sosfiltfilt

    sos = butter(6, cutoff_hz, btype="highpass", fs=sample_rate, output="sos")
    if len(channels) <= 3 * (2 * len(sos) + 1):
        # Round-18 engine 6 (additive, gated): phase-coherent short-signal
        # path - zero-phase forward-backward with reflection padding instead
        # of the causal sosfilt fallback (flag-off keeps legacy behavior).
        try:
            from config import ENABLE_PHASE_COHERENT_DSP_FALLBACK as _tr18_hp_on

            if _tr18_hp_on:
                from runtime_stability_plus import phase_coherent_sosfilt

                filtered = phase_coherent_sosfilt(sos, channels, axis=0)
            else:
                filtered = sosfilt(sos, channels, axis=0)
        except Exception:
            filtered = sosfilt(sos, channels, axis=0)
    else:
        filtered = sosfiltfilt(sos, channels, axis=0)
    filtered = np.nan_to_num(
        np.asarray(filtered, dtype=np.float32),
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return filtered[:, 0] if was_mono else filtered


def _apply_mains_hum_notch(
    audio: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    """Narrow 150 Hz mains-hum notch (Q=25 == bandreject w=6 Hz). Never raises."""
    samples = np.nan_to_num(
        np.asarray(audio, dtype=np.float32),
        copy=True,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if not MAINS_HUM_NOTCH_ENABLED:
        return samples
    was_mono = samples.ndim == 1
    channels = samples[:, None] if was_mono else samples
    if (
        channels.ndim != 2
        or len(channels) < 64
        or sample_rate <= 2 * MAINS_HUM_HZ
    ):
        return samples
    try:
        from scipy.signal import iirnotch, sosfiltfilt, tf2sos

        b, a = iirnotch(MAINS_HUM_HZ, MAINS_HUM_NOTCH_Q, fs=sample_rate)
        sos = tf2sos(b, a)
        pad_length = min(3 * (2 * sos.shape[1] + 1), len(channels) - 1)
        filtered = sosfiltfilt(sos, channels, axis=0, padlen=pad_length)
        matched = np.nan_to_num(
            np.asarray(filtered, dtype=np.float32),
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    except Exception:
        return samples
    return matched[:, 0] if was_mono else matched


def _apply_dialogue_compressor(
    audio: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    """Studio compressor: -22 dBFS, 2.2:1, 15 ms attack, 120 ms release.

    Frame-based (1 ms) peak-envelope follower with one-pole attack/release
    smoothing of the gain reduction. Never raises; returns input on failure.
    """
    samples = np.nan_to_num(
        np.asarray(audio, dtype=np.float32),
        copy=True,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    was_mono = samples.ndim == 1
    channels = samples[:, None] if was_mono else samples
    if channels.ndim != 2 or len(channels) < 32 or sample_rate < 8000:
        return samples
    try:
        frame = max(1, int(round(sample_rate * 0.001)))
        frame_seconds = frame / float(sample_rate)
        threshold_db = COMPRESSOR_THRESHOLD_DBFS
        slope = 1.0 - 1.0 / COMPRESSOR_RATIO
        attack_alpha = math.exp(-frame_seconds * 1000.0 / COMPRESSOR_ATTACK_MS)
        release_alpha = math.exp(-frame_seconds * 1000.0 / COMPRESSOR_RELEASE_MS)
        matched_channels = []
        for channel in range(channels.shape[1]):
            mono = channels[:, channel]
            frame_count = int(np.ceil(len(mono) / frame))
            padded = np.pad(mono, (0, frame_count * frame - len(mono)))
            rms = np.sqrt(
                np.mean(
                    np.square(padded.reshape(frame_count, frame), dtype=np.float64),
                    axis=1,
                )
            )
            level_db = 20.0 * np.log10(np.maximum(rms, 1e-8))
            over_db = np.maximum(0.0, level_db - threshold_db)
            target_reduction = over_db * slope
            reduction = np.empty_like(target_reduction)
            previous = 0.0
            for index in range(len(target_reduction)):
                target = float(target_reduction[index])
                alpha = attack_alpha if target > previous else release_alpha
                previous = alpha * previous + (1.0 - alpha) * target
                reduction[index] = previous
            gain = np.power(10.0, -reduction / 20.0)
            gain_full = np.repeat(gain, frame)[: len(mono)]
            matched_channels.append(mono * gain_full)
        matched = np.nan_to_num(
            np.stack(matched_channels, axis=1).astype(np.float32),
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    except Exception:
        return samples
    return matched[:, 0] if was_mono else matched


def _apply_presence_bell(
    audio: np.ndarray,
    sample_rate: int,
) -> np.ndarray:
    """+0.8 dB peaking bell at 3.2 kHz (RBJ biquad, zero-phase filtered)."""
    samples = np.nan_to_num(
        np.asarray(audio, dtype=np.float32),
        copy=True,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    was_mono = samples.ndim == 1
    channels = samples[:, None] if was_mono else samples
    if (
        channels.ndim != 2
        or len(channels) < 16
        or sample_rate <= 2 * PRESENCE_CENTER_HZ
        or abs(PRESENCE_GAIN_DB) < 1e-6
    ):
        return samples
    try:
        from scipy.signal import sosfiltfilt

        amplitude = 10.0 ** (PRESENCE_GAIN_DB / 40.0)
        omega = 2.0 * math.pi * PRESENCE_CENTER_HZ / float(sample_rate)
        alpha = math.sin(omega) / (2.0 * PRESENCE_Q)
        cosine = math.cos(omega)
        b0 = 1.0 + alpha * amplitude
        b1 = -2.0 * cosine
        b2 = 1.0 - alpha * amplitude
        a0 = 1.0 + alpha / amplitude
        a1 = -2.0 * cosine
        a2 = 1.0 - alpha / amplitude
        sos = np.array(
            [[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]],
            dtype=np.float64,
        )
        pad_length = min(3 * (2 * sos.shape[1] + 1), len(channels) - 1)
        filtered = sosfiltfilt(sos, channels, axis=0, padlen=pad_length)
        matched = np.nan_to_num(
            np.asarray(filtered, dtype=np.float32),
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    except Exception:
        return samples
    return matched[:, 0] if was_mono else matched


def _apply_true_peak_ceiling(audio: np.ndarray) -> np.ndarray:
    """Clip samples to +/- TRUE_PEAK_CEILING (-1.0 dBTP = 0.891)."""
    try:
        limited = np.clip(
            np.asarray(audio, dtype=np.float32),
            -TRUE_PEAK_CEILING,
            TRUE_PEAK_CEILING,
        )
        return np.nan_to_num(
            limited, copy=False, nan=0.0, posinf=0.0, neginf=0.0
        )
    except Exception:
        return audio


def _apply_studio_mix_chain(
    audio: np.ndarray,
    sample_rate: int,
    higpass_hz: float,
) -> np.ndarray:
    """HPF -> 150 Hz notch -> de-esser -> compressor (gated) -> presence -> ceiling."""
    out = _apply_dialogue_highpass(audio, sample_rate, cutoff_hz=higpass_hz)
    out = _apply_mains_hum_notch(out, sample_rate)
    out = _apply_dynamic_deesser(out, sample_rate)
    if ENABLE_TTS_COMPRESSION:
        out = _apply_dialogue_compressor(out, sample_rate)
    out = _apply_presence_bell(out, sample_rate)
    out = _apply_true_peak_ceiling(out)
    return out


# Stable descriptive aliases for tests and downstream callers.
apply_character_ltas_match = _apply_character_ltas_match
apply_dialogue_highpass = _apply_dialogue_highpass
apply_sibilance_deesser = _apply_dynamic_deesser


def write_synthetic_room_impulse_response(
    path: Path,
    *,
    sample_rate: int = AUDIO_RATE,
    rt60_seconds: float = 0.42,
) -> Path:
    if sample_rate <= 0 or not math.isfinite(rt60_seconds) or rt60_seconds <= 0:
        raise ValueError("Impulse-response sample rate and RT60 must be positive.")
    length = max(1, int(round(sample_rate * rt60_seconds)))
    response = np.zeros(length, dtype=np.float32)
    response[0] = 1.0
    reflections = (
        (0.045, 0.55),
        (0.095, 0.42),
        (0.165, 0.30),
        (0.240, 0.22),
    )
    for delay, amplitude in reflections:
        index = int(round(delay * sample_rate))
        if index < length:
            response[index] += np.float32(
                amplitude * 10 ** (-3.0 * delay / rt60_seconds)
            )
    rng = np.random.default_rng(2026)
    tap_interval = max(1, int(round(sample_rate * 0.01)))
    for index in range(int(round(0.25 * sample_rate)), length, tap_interval):
        elapsed = index / sample_rate
        envelope = 10 ** (-3.0 * elapsed / rt60_seconds)
        response[index] += np.float32(
            rng.uniform(-1.0, 1.0) * 0.035 * envelope
        )
    response /= max(float(np.max(np.abs(response))), 1e-8)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), response, sample_rate, subtype="PCM_16")
    # Buffer hygiene: the impulse response is on disk now.
    del response
    return path


def apply_acoustic_matching(
    audio: np.ndarray,
    sample_rate: int,
    acoustic_env: str,
    *,
    impulse_response: np.ndarray | None = None,
    neutral_reference: np.ndarray | None = None,
    room_reverb_wet: float | None = None,
) -> np.ndarray:
    samples = np.nan_to_num(
        np.asarray(audio, dtype=np.float32),
        copy=True,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    was_mono = samples.ndim == 1
    if was_mono:
        samples = samples[:, None]
    if samples.ndim != 2 or sample_rate <= 0:
        raise ValueError("Acoustic matching requires mono or multichannel audio and a valid rate.")
    if acoustic_env == "close_studio":
        matched = samples
        if neutral_reference is not None:
            matched = _apply_character_ltas_match(
                matched,
                sample_rate,
                neutral_reference,
                blend_strength=0.45,
            )
        matched = _apply_studio_mix_chain(matched, sample_rate, _TTS_HIGHPASS_HZ)
        return matched[:, 0] if was_mono else matched
    if acoustic_env == "telephone":
        if len(samples) < 16:
            return samples[:, 0] if was_mono else samples
        from scipy.signal import butter, sosfiltfilt

        sos = butter(
            4,
            (300.0, 3400.0),
            btype="bandpass",
            fs=sample_rate,
            output="sos",
        )
        pad_length = min(3 * (2 * len(sos) + 1), len(samples) - 1)
        filtered = sosfiltfilt(sos, samples, axis=0, padlen=pad_length)
        magnitude = np.abs(filtered)
        threshold = 0.5
        knee_width = 0.1
        lower = threshold - knee_width / 2.0
        upper = threshold + knee_width / 2.0
        compressed_magnitude = magnitude.copy()
        above_knee = magnitude >= upper
        in_knee = (magnitude > lower) & ~above_knee
        compressed_magnitude[above_knee] = (
            threshold + (magnitude[above_knee] - threshold) / 2.0
        )
        knee_delta = magnitude[in_knee] - lower
        compressed_magnitude[in_knee] = (
            magnitude[in_knee] - knee_delta**2 / (4.0 * knee_width)
        )
        matched = np.sign(filtered) * compressed_magnitude
    elif acoustic_env == "echo_room":
        wet_mix = float(
            ECHO_ROOM_REVERB_WET if room_reverb_wet is None else room_reverb_wet
        )
        wet_mix = float(np.clip(wet_mix, 0.0, 1.0))
        if wet_mix <= 0.0:
            matched = samples
        else:
            from scipy.signal import fftconvolve

            if impulse_response is None:
                with TemporaryDirectory(prefix="stage8_room_ir_") as temporary_directory:
                    ir_path = write_synthetic_room_impulse_response(
                        Path(temporary_directory) / "room_ir.wav",
                        sample_rate=sample_rate,
                    )
                    impulse_response, ir_rate = sf.read(
                        str(ir_path),
                        dtype="float32",
                    )
                if ir_rate != sample_rate:
                    raise RuntimeError("Generated room impulse response has the wrong sample rate.")
            ir = np.nan_to_num(
                np.asarray(impulse_response, dtype=np.float32).reshape(-1),
                copy=False,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            if len(ir) == 0:
                raise ValueError("Room impulse response is empty.")
            ir /= max(float(np.max(np.abs(ir))), 1e-8)
            wet = np.stack(
                [
                    fftconvolve(samples[:, channel], ir, mode="full")[: len(samples)]
                    for channel in range(samples.shape[1])
                ],
                axis=1,
            ).astype(np.float32)
            matched = (1.0 - wet_mix) * samples + wet_mix * wet
    else:
        raise ValueError(f"Unknown acoustic environment: {acoustic_env!r}.")
    if neutral_reference is not None:
        matched = _apply_character_ltas_match(
            matched,
            sample_rate,
            neutral_reference,
            blend_strength=0.45,
        )
    matched = _apply_studio_mix_chain(matched, sample_rate, _TTS_HIGHPASS_HZ)
    matched = np.nan_to_num(
        np.asarray(matched, dtype=np.float32),
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    return matched[:, 0] if was_mono else matched


# ----- Round-11 theatrical helpers (additive; never raise; gated) -----


def _theatrical_apply_perspective(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Per-segment distance filtering for distant_offscreen lines (Stage 8).

    Reads Stage 4's perspective_map.json, applies the gentle 5.2 kHz LPF +
    -2.2 dB trim to overlapping slices with short edge fades, and returns the
    episode array unchanged on any problem.
    """
    try:
        from theatrical_realism import apply_perspective_filter, perspective_filter_spec

        map_path = STAGE_DIRS["profile"] / "perspective_map.json"
        if not map_path.is_file():
            return audio
        rows = json.loads(map_path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            return audio
        work = np.asarray(audio, dtype=np.float32)
        if work.ndim == 1:
            work = np.repeat(work[:, None], 2, axis=1)
        sr = int(sample_rate) if sample_rate else AUDIO_RATE
        fade = max(16, sr // 200)  # ~5 ms edge fades against clicks
        changed = False
        for row in rows:
            if not isinstance(row, dict):
                continue
            if str(row.get("perspective_class", "")) != "distant_offscreen":
                continue
            spec = perspective_filter_spec("distant_offscreen")
            if not spec:
                continue
            try:
                start = max(0, int(float(row.get("start", -1.0)) * sr))
                end = min(work.shape[0], int(float(row.get("end", -1.0)) * sr))
            except (TypeError, ValueError):
                continue
            if end - start < 2 * fade:
                continue
            slice_audio = work[start:end].copy()
            filtered = apply_perspective_filter(slice_audio, sr, spec)
            filtered = np.asarray(filtered, dtype=np.float32)
            if filtered.shape != slice_audio.shape:
                continue
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            filtered[:fade] *= ramp[:, None]
            filtered[-fade:] *= ramp[::-1][:, None]
            work[start:end] = filtered
            changed = True
        if not changed:
            return audio
        return np.nan_to_num(work, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception as exc:
        print(
            f"WARNING: theatrical perspective filter skipped "
            f"({type(exc).__name__}: {exc}); keeping the unfiltered episode.",
            flush=True,
        )
        return audio


def _theatrical_room_send(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Subtle measured-room wet send (Stage 8), built from Stage 1's
    room_reverb_profile.json: three decaying taps across the RT60 tail at the
    profiled 5%-16% wet percentage.  Finite-safe; returns input on any issue."""
    if os.environ.get("AHSAN_ENABLE_ECHO_TAPS", "0").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return audio
    try:
        profile_path = STAGE_DIRS["separation"] / "room_reverb_profile.json"
        if not profile_path.is_file():
            return audio
        profile = json.loads(profile_path.read_text(encoding="utf-8"))
        if not isinstance(profile, dict) or profile.get("aecho_send") in (None, ""):
            return audio
        wet = float(profile.get("wet_pct", 5.0) or 5.0)
        tail = float(profile.get("room_tail_sec", 0.3) or 0.3)
        wet = max(5.0, min(16.0, wet)) / 100.0
        tail = max(0.08, min(3.5, tail))
        sr = int(sample_rate) if sample_rate else AUDIO_RATE
        work = np.asarray(audio, dtype=np.float32)
        if work.ndim == 1:
            work = np.repeat(work[:, None], 2, axis=1)
        dry = work
        wet_bus = np.zeros_like(work)
        for fraction, level in ((0.11, 1.0), (0.23, 0.7), (0.37, 0.45)):
            delay = max(1, int(round(tail * fraction * sr)))
            if delay >= work.shape[0]:
                continue
            wet_bus[delay:] += work[:-delay] * (wet * level)
        # One-pole smoothing keeps the tail soft rather than metallic.
        alpha = 0.35
        smoothed = np.empty_like(wet_bus)
        state = np.zeros(wet_bus.shape[1], dtype=np.float32)
        for i in range(wet_bus.shape[0]):
            state += alpha * (wet_bus[i] - state)
            smoothed[i] = state
        out = dry + smoothed
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0.99:
            out *= 0.99 / peak
        return np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception as exc:
        print(
            f"WARNING: theatrical room-reverb send skipped "
            f"({type(exc).__name__}: {exc}); keeping the dry chain output.",
            flush=True,
        )
        return audio


# ----- Round-12 post-production helpers (additive; never raise; gated) -----


def _theatrical_apply_effort(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Per-segment vocal-effort EQ from Stage 4's vocal_effort_map.json
    (projected_shout +1.4 dB @2.8k; whisper_soft -2.0 dB @240 + air shelf).
    Returns the input unchanged when the map is absent or on any issue."""
    try:
        map_path = STAGE_DIRS["profile"] / "vocal_effort_map.json"
        if not map_path.is_file():
            return audio
        rows = json.loads(map_path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            return audio
        from theatrical_postprod import apply_effort_eq as _tr12_effort_eq

        return _tr12_effort_eq(audio, sample_rate, rows)
    except Exception as exc:
        print(
            f"WARNING: theatrical effort EQ skipped "
            f"({type(exc).__name__}: {exc}); keeping the unshaped episode.",
            flush=True,
        )
        return audio


def run(aligned_audio: Path) -> Path:
    output = STAGE_DIRS["restore"] / "dubbed_vocals_48k.wav"
    output.parent.mkdir(parents=True, exist_ok=True)
    from config import MAYA2_DIRECT_ONLY as _maya2_direct_on

    if _maya2_direct_on:
        # Maya2-direct: resample to 48 kHz stereo only; no restoration / DSP.
        subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                "-i", str(aligned_audio),
                "-af", "aresample=48000", "-ac", "2", "-ar", "48000",
                "-c:a", "pcm_s16le", str(output),
            ],
            check=True,
        )
        print("[maya2-direct] Stage 8: resample only (no restoration).", flush=True)
        return output
    info = sf.info(str(aligned_audio))
    duration = info.duration
    # Round-13 unified DSP graph (additive, gated): compile Stage 8's active
    # restoration + theatrical EQ chain (HPF 95/85, 150 Hz hum notch, vocal
    # effort EQ, distance-perspective LPF, room reverb send, downward
    # compression, presence boost) into ONE in-memory 32-bit float FFmpeg
    # pass instead of sequential disk-write passes.  Any filtergraph/ffmpeg
    # error falls back to the exact sequential chain below.
    from config import ENABLE_UNIFIED_DSP_GRAPH as _tr13_unified_on
    if _tr13_unified_on:
        _tr13_tmp = output.with_name(output.stem + ".unified32.wav")
        try:
            from perceptual_realism import (
                build_unified_dsp_graph as _tr13_build_graph,
                run_unified_dsp_graph as _tr13_run_graph,
            )
            _tr13_room = None
            try:
                _tr13_rp = STAGE_DIRS["separation"] / "room_reverb_profile.json"
                if ENABLE_ROOM_REVERB_MATCHING and _tr13_rp.is_file():
                    _tr13_profile = json.loads(_tr13_rp.read_text(encoding="utf-8"))
                    if isinstance(_tr13_profile, dict):
                        _tr13_room = str(_tr13_profile.get("aecho_send") or "") or None
            except Exception:
                _tr13_room = None
            # Echo taps are opt-in only (AHSAN_ENABLE_ECHO_TAPS=1); the unified
            # graph must not reintroduce aecho on the default path.
            if os.environ.get("AHSAN_ENABLE_ECHO_TAPS", "0").strip().lower() not in {
                "1", "true", "yes", "on",
            }:
                _tr13_room = None
            _tr13_effort_rows = None
            _tr13_persp_rows = None
            try:
                _tr13_ep = STAGE_DIRS["profile"] / "vocal_effort_map.json"
                if _tr13_ep.is_file():
                    _tr13_effort_rows = json.loads(_tr13_ep.read_text(encoding="utf-8"))
                _tr13_pp = STAGE_DIRS["profile"] / "perspective_map.json"
                if _tr13_pp.is_file():
                    _tr13_persp_rows = json.loads(_tr13_pp.read_text(encoding="utf-8"))
            except Exception:
                pass
            _tr13_graph = _tr13_build_graph(
                highpass_hz=_TTS_HIGHPASS_HZ,
                mains_hum_hz=MAINS_HUM_HZ,
                mains_hum_q=MAINS_HUM_NOTCH_Q,
                enable_compression=ENABLE_TTS_COMPRESSION,
                compression_threshold_db=TTS_COMPRESSION_THRESHOLD_DB,
                compression_ratio=TTS_COMPRESSION_RATIO,
                presence_gain_db=TTS_PRESENCE_BOOST_DB,
                presence_hz=PRESENCE_CENTER_HZ,
                effort_rows=_tr13_effort_rows,
                perspective_rows=_tr13_persp_rows,
                room_aecho=_tr13_room,
                duration_sec=duration,
            )
            if _tr13_graph:
                # Final dialogue-bus HPF (85 Hz) + true-peak ceiling.
                _tr13_graph = _tr13_graph + ",highpass=f=85,alimiter=limit=0.891"
                # Round-14 mic-proximity shelf rides the same single pass.
                try:
                    from config import (
                        ENABLE_MIC_PROXIMITY_MATCHING as _tr14_prox_on,
                    )
                    if _tr14_prox_on:
                        _tr14_ppath_u = (
                            STAGE_DIRS["profile"] / "mic_proximity_map.json"
                        )
                        if _tr14_ppath_u.is_file():
                            _tr14_pgain_u = float(
                                (
                                    json.loads(
                                        _tr14_ppath_u.read_text(encoding="utf-8")
                                    )
                                    or {}
                                ).get("global_shelf_gain_db", 0.0)
                                or 0.0
                            )
                            if abs(_tr14_pgain_u) >= 0.1:
                                _tr13_graph += (
                                    f",equalizer=f=180:t=sh:"
                                    f"g={round(_tr14_pgain_u, 2)}"
                                )
                except Exception as _tr14_exc:
                    print(
                        f"WARNING: Round-14 proximity graph ride hook fallback "
                        f"({type(_tr14_exc).__name__}: {_tr14_exc}); "
                        "keeping the base behavior.",
                        flush=True,
                    )
                # Round-18 engine 6 (additive, gated): character gravity EQ
                # rides the unified float32 FFmpeg graph as time-enabled
                # shelf/peaking filters so no stacked Python IIR runs after
                # the single pass (the dynamic ring tamer stays a zero-phase
                # Python pass - level gating is not a static biquad).
                try:
                    from config import (
                        ENABLE_PHASE_COHERENT_DSP_FALLBACK as _tr18_grav_on,
                    )

                    if _tr18_grav_on:
                        from stage2_9_actor_realism import (
                            load_gravity_rows as _tr18_grows,
                        )

                        _tr18_g_frags: list[str] = []
                        for _tr18_g_row in list(_tr18_grows() or [])[:256]:
                            if not isinstance(_tr18_g_row, dict):
                                continue
                            try:
                                _tr18_gs = max(
                                    0.0, float(_tr18_g_row.get("start", -1.0))
                                )
                                _tr18_ge = float(_tr18_g_row.get("end", -1.0))
                                if _tr18_ge <= _tr18_gs:
                                    continue
                                _tr18_gen = (
                                    f"between(t,{round(_tr18_gs, 3)},"
                                    f"{round(_tr18_ge, 3)})"
                                )
                                _tr18_shelf_hz = float(
                                    _tr18_g_row.get("shelf_hz") or 0.0
                                )
                                _tr18_shelf_db = float(
                                    _tr18_g_row.get("shelf_db") or 0.0
                                )
                                if _tr18_shelf_hz >= 40.0 and abs(_tr18_shelf_db) >= 0.3:
                                    _tr18_g_frags.append(
                                        f"bass=g={round(_tr18_shelf_db, 2)}"
                                        f":f={round(_tr18_shelf_hz, 1)}"
                                        f":enable='{_tr18_gen}'"
                                    )
                                _tr18_air_hz = float(_tr18_g_row.get("air_hz") or 0.0)
                                _tr18_air_db = float(_tr18_g_row.get("air_db") or 0.0)
                                if _tr18_air_hz >= 1000.0 and abs(_tr18_air_db) >= 0.3:
                                    _tr18_g_frags.append(
                                        f"treble=g={round(_tr18_air_db, 2)}"
                                        f":f={round(_tr18_air_hz, 1)}"
                                        f":enable='{_tr18_gen}'"
                                    )
                            except Exception:
                                continue
                        if _tr18_g_frags:
                            _tr13_graph = (
                                _tr13_graph + "," + ",".join(_tr18_g_frags[:64])
                            )
                            print(
                                f"Round-18 engine 6: gravity EQ moved into the "
                                f"unified FFmpeg graph ({len(_tr18_g_frags[:64])} "
                                "time-enabled shelf fragment(s)).",
                                flush=True,
                            )
                except Exception as _tr18_g_exc:
                    print(
                        "WARNING: Round-18 gravity-in-graph hook fallback "
                        f"({type(_tr18_g_exc).__name__}: {_tr18_g_exc}); "
                        "gravity runs as a zero-phase Python pass.",
                        flush=True,
                    )
                # Round-20 engine 2 (additive, gated): formant brightness
                # guard - measure R_tts on voice-cloned lines, compare with
                # Stage 4's clean-reference R_src baseline and ride a clamped
                # +/-1.5 dB high-shelf @1600 Hz on the unified float32 graph.
                try:
                    from config import (
                        ENABLE_FORMANT_BRIGHTNESS_GUARD as _tr20_fb_on,
                    )
                    if _tr20_fb_on:
                        from broadcast_polish_realism import (
                            formant_shelf_fragments_for_lines as _tr20_shelf_fn,
                            load_alignment_lines as _tr20_lines8b,
                            load_brightness_baseline as _tr20_base8,
                            load_cloned_lines as _tr20_cloned8,
                            load_speaker_line_map as _tr20_smap8,
                        )
                        _tr20_frags8 = _tr20_shelf_fn(
                            _tr20_lines8b(),
                            aligned_audio,
                            _tr20_base8(),
                            _tr20_cloned8(),
                            _tr20_smap8(),
                            int(AUDIO_RATE),
                        )
                        if _tr20_frags8:
                            _tr13_graph = (
                                _tr13_graph + "," + ",".join(_tr20_frags8[:64])
                            )
                            try:
                                from utils_gpu import write_json as _tr20_wj8
                                _tr20_wj8(
                                    STAGE_DIRS["alignment"]
                                    / "round20_shelf_graph.json",
                                    {"applied": True, "fragments": len(_tr20_frags8)},
                                )
                            except Exception:
                                pass
                            print(
                                "Round-20 engine 2: formant brightness shelf "
                                f"moved into the unified FFmpeg graph "
                                f"({len(_tr20_frags8)} time-enabled fragment(s)).",
                                flush=True,
                            )
                except Exception as _tr20_fb_exc:
                    print(
                        "WARNING: Round-20 formant brightness graph hook "
                        f"fallback ({type(_tr20_fb_exc).__name__}: "
                        f"{_tr20_fb_exc}); zero-phase Python pass will retry.",
                        flush=True,
                    )
                # Round-20 engine 4 (additive, gated): plosive pop burst
                # guard ahead of the unified graph's -24.0 dBFS / 2.6:1
                # downward compressor (fast 85-155 Hz transient duck, 3 ms
                # attack / 35 ms release / max -3.0 dB, aspirated lines only).
                _tr20_pp_in8 = aligned_audio
                try:
                    from config import ENABLE_PLOSIVE_POP_GUARD as _tr20_pp_on8
                    if _tr20_pp_on8:
                        from broadcast_polish_realism import (
                            guard_plosive_bursts_file as _tr20_pp_fn8,
                        )
                        _tr20_pp_out8 = _tr20_pp_fn8(aligned_audio)
                        if _tr20_pp_out8 is not None:
                            _tr20_pp_in8 = _tr20_pp_out8
                            try:
                                from utils_gpu import write_json as _tr20_wj8b
                                _tr20_wj8b(
                                    STAGE_DIRS["alignment"]
                                    / "round20_plosive_guarded.json",
                                    {"applied": True},
                                )
                            except Exception:
                                pass
                            print(
                                "Round-20 engine 4: plosive burst guard "
                                "applied ahead of the graph compressor.",
                                flush=True,
                            )
                except Exception as _tr20_pp_exc8:
                    print(
                        "WARNING: Round-20 plosive pre-graph guard failed "
                        f"({type(_tr20_pp_exc8).__name__}: {_tr20_pp_exc8}); "
                        "unguarded audio feeds the graph.",
                        flush=True,
                    )
                if _tr13_run_graph(_tr20_pp_in8, _tr13_tmp, _tr13_graph):
                    _tr13_wrote = False
                    if ENABLE_ADAPTIVE_DEESSER:
                        try:
                            from theatrical_postprod import (
                                apply_adaptive_deesser as _tr13_deesser,
                            )
                            _tr13_a, _tr13_r = sf.read(
                                str(_tr13_tmp), dtype="float32", always_2d=True
                            )
                            sf.write(
                                str(output),
                                _tr13_deesser(_tr13_a, _tr13_r),
                                int(_tr13_r) or AUDIO_RATE,
                                subtype="PCM_16",
                            )
                            _tr13_wrote = output.is_file() and (
                                output.stat().st_size > 1024
                            )
                        except Exception:
                            _tr13_wrote = False
                    if not _tr13_wrote:
                        _tr13_tmp.replace(output)
                        _tr13_wrote = output.is_file() and (
                            output.stat().st_size > 1024
                        )
                    try:
                        _tr13_tmp.unlink(missing_ok=True)
                    except Exception:
                        pass
                    if _tr13_wrote:
                        print(
                            "Round-13 unified DSP graph applied (single "
                            "32-bit float FFmpeg pass); skipping the "
                            "sequential disk chain.",
                            flush=True,
                        )
                        return output
        except Exception as exc:
            print(
                f"WARNING: Round-13 unified DSP graph failed "
                f"({type(exc).__name__}: {exc}); falling back to the "
                "sequential DSP chain.",
                flush=True,
            )
        finally:
            try:
                if _tr13_tmp.is_file():
                    _tr13_tmp.unlink(missing_ok=True)
            except Exception as _tr14_exc:
                print(
                    f"WARNING: Round-13 DSP temp cleanup hook fallback "
                    f"({type(_tr14_exc).__name__}: {_tr14_exc}); "
                    "keeping the base behavior.",
                    flush=True,
                )
    try:
        run_ffmpeg_with_progress(
            [
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(aligned_audio),
                "-af",
                f"aresample={AUDIO_RATE}",
                "-ac",
                "2",
                "-ar",
                str(AUDIO_RATE),
                "-c:a",
                "pcm_s16le",
                str(output),
            ],
            duration_seconds=max(duration, 0.01),
            description="Resampling dubbed dialogue",
        )
    except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(
            f"WARNING: FFmpeg audio restoration failed; using the direct resampling "
            f"fallback ({type(exc).__name__}: {exc}).",
            flush=True,
        )
        audio, source_rate = sf.read(
            str(aligned_audio),
            dtype="float32",
            always_2d=True,
        )
        audio = np.nan_to_num(
            audio,
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]
        elif audio.shape[1] == 0:
            audio = np.zeros((max(1, int(AUDIO_RATE * 0.1)), 2), dtype=np.float32)
        if len(audio) == 0:
            audio = np.zeros((max(1, int(AUDIO_RATE * 0.1)), 2), dtype=np.float32)
        if source_rate != AUDIO_RATE:
            try:
                from math import gcd
                from scipy.signal import resample_poly

                divisor = gcd(source_rate, AUDIO_RATE)
                audio = resample_poly(
                    audio,
                    AUDIO_RATE // divisor,
                    source_rate // divisor,
                    axis=0,
                )
            except Exception as resample_error:
                print(
                    "WARNING: scipy resampling failed; using linear interpolation "
                    f"({type(resample_error).__name__}: {resample_error}).",
                    flush=True,
                )
                target_length = max(1, round(len(audio) * AUDIO_RATE / source_rate))
                source_positions = np.arange(len(audio), dtype=np.float64)
                target_positions = np.linspace(
                    0,
                    max(0, len(audio) - 1),
                    target_length,
                )
                audio = np.stack(
                    [
                        np.interp(target_positions, source_positions, audio[:, channel])
                        for channel in range(audio.shape[1])
                    ],
                    axis=1,
                )
        sf.write(
            str(output),
            np.nan_to_num(
                np.asarray(audio, dtype=np.float32),
                copy=False,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ),
            AUDIO_RATE,
            subtype="PCM_16",
        )
    if not output.is_file() or output.stat().st_size <= 1024:
        raise RuntimeError(f"Audio restoration did not produce output: {output}")
    restored, restored_rate = sf.read(str(output), dtype="float32", always_2d=True)
    # Round-14 mic-proximity matching (additive, gated): gentle +-2.0 dB
    # shelf at 180 Hz so dubbed TTS shares the source production recording's
    # chest proximity weight (measured in Stage 4's mic_proximity_map.json).
    try:
        from config import ENABLE_MIC_PROXIMITY_MATCHING as _tr14_prox_on
        if _tr14_prox_on:
            _tr14_ppath = STAGE_DIRS["profile"] / "mic_proximity_map.json"
            if _tr14_ppath.is_file():
                _tr14_pmap = json.loads(_tr14_ppath.read_text(encoding="utf-8"))
                _tr14_pgain = float(
                    (_tr14_pmap or {}).get("global_shelf_gain_db", 0.0) or 0.0
                )
                if abs(_tr14_pgain) >= 0.1:
                    from acoustic_mastery import apply_proximity_eq as _tr14_peq
                    restored = _tr14_peq(restored, restored_rate, _tr14_pgain)
                    print(
                        f"Round-14 mic-proximity shelf applied: "
                        f"{_tr14_pgain:+.2f} dB @ 180 Hz.",
                        flush=True,
                    )
    except Exception as exc:
        print(
            f"WARNING: Round-14 mic-proximity EQ failed "
            f"({type(exc).__name__}: {exc}); keeping the unprocessed audio.",
            flush=True,
        )
    # Round-11 theatrical hook (additive): per-segment distance filtering on
    # distant_offscreen lines before the studio mix chain.
    if ENABLE_PERSPECTIVE_FILTERING:
        restored = _theatrical_apply_perspective(restored, restored_rate)
    # Round-12 post-production hooks (additive, gated): vocal-effort EQ then
    # the adaptive split-band de-esser, both before the studio mix chain.
    if ENABLE_VOCAL_EFFORT_EQ:
        restored = _theatrical_apply_effort(restored, restored_rate)
    if ENABLE_ADAPTIVE_DEESSER:
        try:
            from theatrical_postprod import (
                apply_adaptive_deesser as _tr12_deesser,
            )

            restored = _tr12_deesser(restored, restored_rate)
        except Exception as exc:
            print(
                f"WARNING: theatrical adaptive de-esser skipped "
                f"({type(exc).__name__}: {exc}); keeping the unprocessed "
                "episode.",
                flush=True,
            )
    # Round-20 engine 4 (additive, gated): when the unified graph was not
    # built (so the pre-graph burst guard never ran), guard the restored stem
    # here - still ahead of the studio chain's downward compressor.
    try:
        from config import ENABLE_PLOSIVE_POP_GUARD as _tr20_pp_chain
        if _tr20_pp_chain:
            _tr20_pp_done8 = False
            try:
                _tr20_pp_mark8 = (
                    STAGE_DIRS["alignment"] / "round20_plosive_guarded.json"
                )
                _tr20_pp_done8 = _tr20_pp_mark8.is_file()
            except Exception:
                _tr20_pp_done8 = False
            if not _tr20_pp_done8:
                from broadcast_polish_realism import (
                    plosive_guard_windows as _tr20_win8,
                    plosive_burst_guard as _tr20_guard8,
                )
                _tr20_w8 = _tr20_win8()
                if _tr20_w8:
                    _tr20_mono8 = np.asarray(restored, dtype=np.float32)
                    if _tr20_mono8.ndim > 1:
                        _tr20_mean8 = _tr20_mono8.mean(axis=1)
                    else:
                        _tr20_mean8 = _tr20_mono8
                    _tr20_g8 = _tr20_guard8(
                        _tr20_mean8, int(restored_rate), windows=_tr20_w8
                    )
                    if getattr(_tr20_g8, "shape", None) == _tr20_mean8.shape:
                        if np.asarray(restored).ndim > 1:
                            _tr20_ratio8 = np.divide(
                                _tr20_g8,
                                np.where(
                                    np.abs(_tr20_mean8) > 1e-9,
                                    _tr20_mean8,
                                    1.0,
                                ),
                                out=np.ones_like(_tr20_g8),
                                where=np.abs(_tr20_mean8) > 1e-9,
                            )
                            restored = np.asarray(
                                restored * _tr20_ratio8[:, None],
                                dtype=np.float32,
                            )
                        else:
                            restored = np.asarray(_tr20_g8, dtype=np.float32)
                        print(
                            "Round-20 engine 4: plosive burst guard applied "
                            "on the python restore path.",
                            flush=True,
                        )
    except Exception as _tr20_pp_c_exc:
        print(
            f"WARNING: Round-20 plosive chain guard failed "
            f"({type(_tr20_pp_c_exc).__name__}: {_tr20_pp_c_exc}); keeping "
            "the unguarded stem.",
            flush=True,
        )
    restored = _apply_studio_mix_chain(restored, restored_rate, _DIALOGUE_HIGHPASS_HZ)
    # Round-11 theatrical hook (additive): subtle measured-room wet send after
    # the chain so TTS matches the physical room acoustics of the scene.
    # Round-15 engines 3+4 (additive, gated): per-line inner-monologue VO
    # reverb bypass + close-mic intimacy shelves, and occluded-source
    # acoustic match, driven by Stage 3's voiceover_tags.json and Stage 4's
    # occlusion_map.json.  Failure = exact pre-Round-15 behaviour.
    try:
        from config import (
            ENABLE_VOICEOVER_INTIMACY_FILTER as _tr15_vo_on,
            ENABLE_OCCLUSION_ACOUSTIC_FILTER as _tr15_occ_on,
        )
        _tr15_vo_rows: list = []
        _tr15_occ_rows: list = []
        if _tr15_vo_on:
            _tr15_p1 = STAGE_DIRS["diarization"] / "voiceover_tags.json"
            if _tr15_p1.is_file():
                import json as _tr15_json
                _tr15_d1 = _tr15_json.loads(
                    _tr15_p1.read_text(encoding="utf-8")
                )
                _tr15_t1 = (
                    _tr15_d1.get("tags")
                    if isinstance(_tr15_d1, dict)
                    else None
                )
                if isinstance(_tr15_t1, dict):
                    _tr15_vo_rows = [
                        r
                        for r in _tr15_t1.values()
                        if isinstance(r, dict) and r.get("inner_monologue_vo")
                    ]
        if _tr15_occ_on:
            _tr15_p2 = STAGE_DIRS["profile"] / "occlusion_map.json"
            if _tr15_p2.is_file():
                import json as _tr15_json
                _tr15_d2 = _tr15_json.loads(
                    _tr15_p2.read_text(encoding="utf-8")
                )
                if isinstance(_tr15_d2, dict):
                    _tr15_occ_rows = [
                        r
                        for r in _tr15_d2.values()
                        if isinstance(r, dict) and r.get("occluded")
                    ]
        if ENABLE_ROOM_REVERB_MATCHING or _tr15_vo_rows or _tr15_occ_rows:
            from stage2_9_theatrical_plus import (
                apply_intimacy_filter as _tr15_intim,
                apply_occlusion_match as _tr15_occm,
                ranges_to_envelope as _tr15_renv,
            )
            _tr15_dry = restored
            _tr15_sent = (
                _theatrical_room_send(_tr15_dry, restored_rate)
                if ENABLE_ROOM_REVERB_MATCHING
                else _tr15_dry
            )
            _tr15_wet = _tr15_sent - _tr15_dry
            _tr15_n = int(_tr15_dry.shape[0])
            _tr15_vo_env = (
                _tr15_renv(_tr15_vo_rows, _tr15_n, restored_rate)
                if _tr15_vo_rows
                else None
            )
            _tr15_occ_env = (
                _tr15_renv(_tr15_occ_rows, _tr15_n, restored_rate)
                if _tr15_occ_rows
                else None
            )
            if _tr15_vo_env is not None and ENABLE_ROOM_REVERB_MATCHING:
                _tr15_env_c = (
                    _tr15_vo_env.reshape(-1, 1)
                    if _tr15_wet.ndim == 2
                    else _tr15_vo_env
                )
                _tr15_wet = _tr15_wet * (1.0 - _tr15_env_c)
            restored = _tr15_dry + _tr15_wet
            if _tr15_vo_env is not None:
                restored = _tr15_intim(restored, restored_rate, _tr15_vo_env)
            if _tr15_occ_env is not None:
                restored = _tr15_occm(restored, restored_rate, _tr15_occ_env)
    except Exception as _tr15_exc:
        print(
            f"WARNING: Round-15 stage8 VO/occlusion hook failed "
            f"({type(_tr15_exc).__name__}: {_tr15_exc}); applying the base "
            "room send only.",
            flush=True,
        )
        if ENABLE_ROOM_REVERB_MATCHING:
            restored = _theatrical_room_send(restored, restored_rate)
    # Round-16 engines 1+4 (additive, gated): whisper breathiness shaping
    # on [whispers]/whisper_soft spans, then the hard scene-cut tail fence
    # so room tails and breath borrows never bleed across a cut.  Failure =
    # exact pre-Round-16 restore.
    try:
        from config import (
            ENABLE_SCENE_CUT_ACOUSTIC_RESET as _tr16_cut_on,
            ENABLE_WHISPER_BREATHINESS_SHAPER as _tr16_wh_on,
        )
        _tr16_rate8 = int(restored_rate) or 48000
        _tr16_n8 = int(np.asarray(restored).shape[0])
        if _tr16_wh_on:
            from stage2_9_cinematic_finish import (
                load_whisper_rows as _tr16_wh_rows,
                whisper_breathiness as _tr16_wh_fn,
            )
            _tr16_wrows8 = _tr16_wh_rows()
            if _tr16_wrows8:
                from stage2_9_theatrical_plus import (
                    ranges_to_envelope as _tr16_renv8,
                )
                _tr16_wenv8 = _tr16_renv8(_tr16_wrows8, _tr16_n8, _tr16_rate8)
                if _tr16_wenv8 is not None:
                    restored = _tr16_wh_fn(restored, _tr16_rate8, _tr16_wenv8)
                    print(
                        f"Round-16 whisper breathiness: "
                        f"{len(_tr16_wrows8)} tagged span(s) shaped.",
                        flush=True,
                    )
        if _tr16_cut_on:
            from stage2_9_cinematic_finish import (
                load_scene_boundaries as _tr16_bounds8,
                scene_boundary_fences as _tr16_fence8,
            )
            _tr16_b8 = _tr16_bounds8()
            if _tr16_b8:
                _tr16_fenv8 = _tr16_fence8(_tr16_b8, _tr16_rate8, _tr16_n8)
                if _tr16_fenv8 is not None:
                    _tr16_arr8 = np.asarray(restored, dtype=np.float32)
                    _tr16_fc8 = (
                        _tr16_fenv8.reshape(-1, 1)
                        if _tr16_arr8.ndim == 2
                        else _tr16_fenv8
                    )
                    restored = _tr16_arr8 * _tr16_fc8.astype(np.float32)
                    print(
                        f"Round-16 scene-cut fence (stage8): "
                        f"{len(_tr16_b8)} boundary span(s) cleared.",
                        flush=True,
                    )
    except Exception as _tr16_exc:
        print(
            f"WARNING: Round-16 stage8 cinematic finish failed "
            f"({type(_tr16_exc).__name__}: {_tr16_exc}); keeping the base "
            "restore.",
            flush=True,
        )
    # Round-17 engines 1/4/6/8 (additive, gated): strain flutter on ranges
    # Stage 7 did not cover, character gravity EQ envelopes, dynamic vocoder
    # ring taming and per-speaker adaptive compression - all blended into
    # the restored stem with the same guarded-failure contract.
    try:
        from config import (
            ENABLE_VOCAL_STRAIN_SIMULATOR as _tr17_s8_strain,
            ENABLE_CHARACTER_GRAVITY_EQ as _tr17_s8_grav,
            ENABLE_VOCODER_RING_TAMER as _tr17_s8_ring,
            ENABLE_ADAPTIVE_SPEAKER_DYNAMICS as _tr17_s8_dyn,
        )
        if _tr17_s8_strain or _tr17_s8_grav or _tr17_s8_ring or _tr17_s8_dyn:
            import json as _tr17_json8
            restored = np.asarray(restored, dtype=np.float32)
            _tr17_sr8 = int(restored_rate) or 48000
            _tr17_summary8: list[str] = []
            # (a) leftover micro-flutter: Stage 7 wrote a sidecar of the
            # ranges it already modulated; tagged strain ranges outside it
            # get the +/-1.2 % FM flutter here (no double modulation).
            if _tr17_s8_strain:
                from stage2_9_actor_realism import (
                    load_strain_rows as _tr17_s8_rows_fn,
                    strain_flutter as _tr17_s8_flutter_fn,
                )
                _tr17_s8_rows = [
                    r for r in _tr17_s8_rows_fn() if r.get("tag")
                ]
                if _tr17_s8_rows:
                    _tr17_done8: list[tuple[float, float]] = []
                    try:
                        from config import STAGE_DIRS as _tr17_dirs8
                        _tr17_side8 = (
                            Path(_tr17_dirs8["align"])
                            / "stage7_flutter_ranges.json"
                        )
                        if _tr17_side8.is_file():
                            _tr17_sd8 = _tr17_json8.loads(
                                _tr17_side8.read_text(encoding="utf-8")
                            )
                            _tr17_done8 = [
                                (float(r[0]), float(r[1]))
                                for r in ((_tr17_sd8 or {}).get("ranges") or [])
                                if isinstance(r, (list, tuple)) and len(r) >= 2
                            ]
                    except Exception:
                        _tr17_done8 = []
                    _tr17_applied8 = 0
                    for _tr17_row8 in _tr17_s8_rows:
                        try:
                            _tr17_t0 = float(_tr17_row8.get("start", -1.0))
                            _tr17_t1 = float(_tr17_row8.get("end", -1.0))
                            if _tr17_t0 < 0 or _tr17_t1 <= _tr17_t0:
                                continue
                            if any(
                                p0 < _tr17_t1 and p1 > _tr17_t0
                                for p0, p1 in _tr17_done8
                            ):
                                continue  # Stage 7 already modulated it
                            _tr17_i0 = max(
                                0, int(round(_tr17_t0 * _tr17_sr8))
                            )
                            _tr17_i1 = min(
                                restored.shape[0], int(round(_tr17_t1 * _tr17_sr8))
                            )
                            if _tr17_i1 - _tr17_i0 < int(0.1 * _tr17_sr8):
                                continue
                            _tr17_sev8 = (
                                1.0
                                if str(_tr17_row8.get("tag"))
                                == "wounded_strained"
                                else 0.6
                            )
                            _tr17_seg8 = restored[_tr17_i0:_tr17_i1]
                            _tr17_flt8 = _tr17_s8_flutter_fn(
                                _tr17_seg8, _tr17_sr8, _tr17_sev8
                            )
                            restored[_tr17_i0:_tr17_i1] = _tr17_flt8
                            _tr17_applied8 += 1
                        except Exception:
                            continue
                    if _tr17_applied8:
                        _tr17_summary8.append(
                            f"strain flutter {_tr17_applied8} range(s)"
                        )
            # (b) character gravity EQ: elder +1.5 dB shelf @135 Hz,
            # youth -1.5 dB shelf @160 Hz +1.0 dB air @4.2 kHz, blended by
            # per-row envelopes (warrior_lead stays neutral).
            if _tr17_s8_grav:
                from stage2_9_actor_realism import (
                    load_gravity_rows as _tr17_s8_grows,
                )

                try:
                    from config import (
                        ENABLE_PHASE_COHERENT_DSP_FALLBACK as _tr18_zp8,
                    )

                    if _tr18_zp8:
                        # Round-18 engine 6: zero-phase (reflection-padded)
                        # shelves/peaks so the Python fallback never smears
                        # transients; flag-off keeps the causal RBJ path.
                        from runtime_stability_plus import (
                            phase_coherent_biquad as _tr17_s8_bq,
                        )
                    else:
                        from stage2_9_actor_realism import (
                            biquad_apply as _tr17_s8_bq,
                        )
                except Exception:
                    from stage2_9_actor_realism import (
                        biquad_apply as _tr17_s8_bq,
                    )
                _tr17_grows8 = _tr17_s8_grows()
                if _tr17_grows8:
                    _tr17_n8 = restored.shape[0]
                    _tr17_groups8: dict[tuple, np.ndarray] = {}
                    for _tr17_row8 in _tr17_grows8:
                        try:
                            _tr17_t0 = float(_tr17_row8.get("start", -1.0))
                            _tr17_t1 = float(_tr17_row8.get("end", -1.0))
                            if _tr17_t0 < 0 or _tr17_t1 <= _tr17_t0:
                                continue
                            _tr17_key8 = (
                                float(_tr17_row8.get("shelf_hz") or 0.0),
                                float(_tr17_row8.get("shelf_db") or 0.0),
                                float(_tr17_row8.get("air_hz") or 0.0),
                                float(_tr17_row8.get("air_db") or 0.0),
                            )
                            if _tr17_key8 not in _tr17_groups8:
                                _tr17_groups8[_tr17_key8] = np.zeros(
                                    _tr17_n8, dtype=np.float32
                                )
                            _tr17_env8 = _tr17_groups8[_tr17_key8]
                            _tr17_i0 = int(
                                np.clip(round(_tr17_t0 * _tr17_sr8), 0, _tr17_n8)
                            )
                            _tr17_i1 = int(
                                np.clip(round(_tr17_t1 * _tr17_sr8), 0, _tr17_n8)
                            )
                            if _tr17_i1 <= _tr17_i0:
                                continue
                            _tr17_env8[_tr17_i0:_tr17_i1] = 1.0
                            _tr17_r8 = max(
                                1, int(round(0.080 * _tr17_sr8))
                            )
                            _tr17_up8 = min(_tr17_i1, _tr17_i0 + _tr17_r8)
                            if _tr17_up8 > _tr17_i0:
                                _tr17_t8 = np.linspace(
                                    0.0, 1.0, _tr17_up8 - _tr17_i0,
                                    endpoint=False, dtype=np.float32,
                                )
                                _tr17_env8[_tr17_i0:_tr17_up8] = np.maximum(
                                    _tr17_env8[_tr17_i0:_tr17_up8],
                                    0.5 - 0.5 * np.cos(np.pi * _tr17_t8),
                                )
                            _tr17_dn8 = max(_tr17_i0, _tr17_i1 - _tr17_r8)
                            if _tr17_i1 > _tr17_dn8:
                                _tr17_t8 = np.linspace(
                                    0.0, 1.0, _tr17_i1 - _tr17_dn8,
                                    endpoint=True, dtype=np.float32,
                                )
                                _tr17_env8[_tr17_dn8:_tr17_i1] = np.maximum(
                                    _tr17_env8[_tr17_dn8:_tr17_i1],
                                    0.5 + 0.5 * np.cos(np.pi * _tr17_t8),
                                )
                        except Exception:
                            continue
                    _tr17_applied_g8 = 0
                    for (_tr17_hz8, _tr17_db8, _tr17_ah8, _tr17_ad8), _tr17_env8 in (
                        _tr17_groups8.items()
                    ):
                        if float(_tr17_env8.max()) <= 0.0:
                            continue
                        try:
                            _tr17_sh8 = _tr17_s8_bq(
                                restored, _tr17_sr8, "lowshelf",
                                max(_tr17_hz8, 40.0), _tr17_db8, 0.7,
                            )
                            if _tr17_ah8 > 0.0 and abs(_tr17_ad8) > 0.05:
                                _tr17_sh8 = _tr17_s8_bq(
                                    _tr17_sh8, _tr17_sr8, "peaking",
                                    _tr17_ah8, _tr17_ad8, 1.0,
                                )
                            _tr17_fc8 = (
                                _tr17_env8.reshape(-1, 1)
                                if restored.ndim == 2
                                else _tr17_env8
                            )
                            restored = (
                                restored * (1.0 - _tr17_fc8)
                                + _tr17_sh8 * _tr17_fc8
                            )
                            _tr17_applied_g8 += 1
                        except Exception:
                            continue
                    if _tr17_applied_g8:
                        _tr17_summary8.append(
                            f"gravity EQ {_tr17_applied_g8} profile(s)"
                        )
            # (c) dynamic vocoder ring tamer: -2.5 dB peaking @3.05 kHz
            # (Q 4.5, 2.4-3.8 kHz) only above -18 dBFS.
            if _tr17_s8_ring:
                from stage2_9_actor_realism import (
                    vocoder_ring_tamer as _tr17_s8_ring_fn,
                )
                _tr17_rest8, _tr17_rep8 = _tr17_s8_ring_fn(
                    restored, _tr17_sr8
                )
                if _tr17_rep8.get("status") == "ok":
                    restored = _tr17_rest8
                    _tr17_summary8.append("ring tamer")
            # (d) per-speaker adaptive compression from Stage 4's crest
            # factor (soft 2.0:1 @ -22 dBFS, warrior 3.0:1 @ -25 dBFS).
            if _tr17_s8_dyn:
                from stage2_9_actor_realism import (
                    adaptive_compress as _tr17_s8_comp_fn,
                    load_dynamics_rows as _tr17_s8_drows,
                )
                _tr17_drows8 = _tr17_s8_drows()
                if _tr17_drows8:
                    _tr17_rest8, _tr17_rep8 = _tr17_s8_comp_fn(
                        restored, _tr17_sr8, _tr17_drows8
                    )
                    if _tr17_rep8.get("status") == "ok":
                        restored = _tr17_rest8
                        _tr17_summary8.append(
                            f"adaptive comp {_tr17_rep8.get('regions', 0)} region(s)"
                        )
            restored = np.nan_to_num(
                restored, copy=False, nan=0.0, posinf=0.0, neginf=0.0
            ).astype(np.float32)
            if _tr17_summary8:
                print(
                    "Round-17 stage8 actor realism: "
                    + ", ".join(_tr17_summary8)
                    + ".",
                    flush=True,
                )
    except Exception as _tr17_exc:
        print(
            f"WARNING: Round-17 stage8 actor realism failed "
            f"({type(_tr17_exc).__name__}: {_tr17_exc}); keeping the base "
            "restore.",
            flush=True,
        )
    # Round-19 engines 1 + 3 (additive, gated): nasal-formant clarity lift
    # on Indic nasal/retroflex lines (+1.2 dB @1150 Hz Q3.0 paired with
    # +0.7 dB @3.8 kHz Q2.2) and terminal glottal decay for eligible lines
    # Stage 7 could not cover (never doubled).
    try:
        from config import (
            ENABLE_INDIC_NASAL_CLARITY as _tr19_n8,
            ENABLE_TERMINAL_GLOTTAL_DECAY as _tr19_g8,
        )

        if _tr19_n8 or _tr19_g8:
            import json as _tr19_json8

            _tr19_lines8: list = []
            try:
                _tr19_ar8 = STAGE_DIRS["alignment"] / "alignment_report.json"
                if _tr19_ar8.is_file():
                    _tr19_lines8 = (
                        _tr19_json8.loads(_tr19_ar8.read_text(encoding="utf-8"))
                        or {}
                    ).get("lines", []) or []
            except Exception:
                _tr19_lines8 = []
            _tr19_applied8: dict = {}
            try:
                _tr19_ap8 = STAGE_DIRS["alignment"] / "round19_stage7_applied.json"
                if _tr19_ap8.is_file():
                    _tr19_applied8 = _tr19_json8.loads(
                        _tr19_ap8.read_text(encoding="utf-8")
                    ) or {}
            except Exception:
                _tr19_applied8 = {}
            _tr19_nasal8_count = 0
            _tr19_glottal8_count = 0
            if _tr19_n8 and _tr19_lines8:
                _tr19_flags8: dict = {}
                try:
                    _tr19_fp8 = STAGE_DIRS["tts"] / "indic_nasal_flags.json"
                    if _tr19_fp8.is_file():
                        _tr19_flags8 = _tr19_json8.loads(
                            _tr19_fp8.read_text(encoding="utf-8")
                        ) or {}
                except Exception:
                    _tr19_flags8 = {}
                if _tr19_flags8:
                    from dialogue_acting_realism import (
                        apply_nasal_clarity_lift as _tr19_nasal_lift,
                    )

                    for _tr19_ln in _tr19_lines8:
                        try:
                            _tr19_i = str(_tr19_ln.get("index"))
                            _tr19_flag = _tr19_flags8.get(_tr19_i) or {}
                            if not (
                                _tr19_flag.get("nasal")
                                or _tr19_flag.get("retroflex")
                            ):
                                continue
                            _tr19_s = float(_tr19_ln.get("placed_start_seconds", -1.0))
                            _tr19_e = float(_tr19_ln.get("placed_end_seconds", -1.0))
                            if _tr19_s < 0.0 or _tr19_e <= _tr19_s:
                                continue
                            _tr19_lifted = _tr19_nasal_lift(
                                restored, restored_rate, _tr19_s, _tr19_e
                            )
                            if getattr(_tr19_lifted, "shape", None) == getattr(
                                restored, "shape", None
                            ):
                                restored = _tr19_lifted
                                _tr19_nasal8_count += 1
                        except Exception:
                            continue
            if _tr19_g8 and _tr19_lines8:
                _tr19_done8 = set(
                    str(i) for i in (_tr19_applied8.get("glottal") or [])
                )
                _tr19_texts8: dict = {}
                try:
                    _tr19_td8 = STAGE_DIRS["translation"] / "translated_dub.json"
                    if _tr19_td8.is_file():
                        for _tr19_row8 in (
                            _tr19_json8.loads(_tr19_td8.read_text(encoding="utf-8"))
                            or []
                        ):
                            if isinstance(_tr19_row8, dict):
                                _tr19_texts8[str(_tr19_row8.get("index"))] = str(
                                    _tr19_row8.get("translation")
                                    or _tr19_row8.get("text")
                                    or ""
                                )
                except Exception:
                    _tr19_texts8 = {}
                if _tr19_texts8:
                    from dialogue_acting_realism import (
                        apply_terminal_glottal_decay as _tr19_decay8,
                        is_glottal_decay_eligible as _tr19_elig8,
                    )

                    for _tr19_ln in _tr19_lines8:
                        try:
                            _tr19_i = str(_tr19_ln.get("index"))
                            if _tr19_i in _tr19_done8:
                                continue
                            _tr19_txt = _tr19_texts8.get(_tr19_i, "")
                            if not _tr19_elig8(_tr19_txt, ""):
                                continue
                            _tr19_s = float(_tr19_ln.get("placed_start_seconds", -1.0))
                            _tr19_e = float(_tr19_ln.get("placed_end_seconds", -1.0))
                            if _tr19_s < 0.0 or _tr19_e <= _tr19_s:
                                continue
                            _tr19_i0 = max(
                                0, int(round(_tr19_s * restored_rate))
                            )
                            _tr19_i1 = min(
                                restored.shape[0],
                                int(round(_tr19_e * restored_rate)),
                            )
                            if _tr19_i1 - _tr19_i0 < int(0.25 * restored_rate):
                                continue
                            _tr19_seg8 = restored[_tr19_i0:_tr19_i1]
                            _tr19_dec8 = _tr19_decay8(_tr19_seg8, restored_rate)
                            if getattr(_tr19_dec8, "shape", None) == getattr(
                                _tr19_seg8, "shape", None
                            ):
                                restored[_tr19_i0:_tr19_i1] = _tr19_dec8
                                _tr19_glottal8_count += 1
                        except Exception:
                            continue
            if _tr19_nasal8_count or _tr19_glottal8_count:
                print(
                    "Round-19 stage8 acting engines: "
                    f"nasal clarity {_tr19_nasal8_count} line(s), "
                    f"glottal decay {_tr19_glottal8_count} line(s).",
                    flush=True,
                )
    except Exception as _tr19_s8_exc:
        print(
            "WARNING: Round-19 stage8 acting engines failed "
            f"({type(_tr19_s8_exc).__name__}: {_tr19_s8_exc}); keeping the "
            "base restore.",
            flush=True,
        )
    # Round-20 engine 2 (additive, gated): zero-phase biquad fallback for
    # the formant brightness guard - only when the unified graph did not
    # already apply the shelf fragments.
    try:
        from config import ENABLE_FORMANT_BRIGHTNESS_GUARD as _tr20_fb8
        if _tr20_fb8:
            _tr20_fb_mark8 = (
                STAGE_DIRS["alignment"] / "round20_shelf_graph.json"
            )
            if not _tr20_fb_mark8.is_file():
                from broadcast_polish_realism import (
                    apply_formant_shelf as _tr20_shelf8,
                    brightness_ratio_db as _tr20_br8,
                    compute_formant_shelf_db as _tr20_delta8,
                    load_alignment_lines as _tr20_lines8c,
                    load_brightness_baseline as _tr20_base8c,
                    load_cloned_lines as _tr20_cloned8c,
                    load_speaker_line_map as _tr20_smap8c,
                )
                _tr20_base8c_rows = _tr20_base8c()
                _tr20_cloned8c_rows = _tr20_cloned8c()
                _tr20_smap8c_rows = _tr20_smap8c()
                if _tr20_base8c_rows and _tr20_cloned8c_rows:
                    _tr20_fallback8 = 0
                    _tr20_sr8 = int(restored_rate) or 48000
                    _tr20_src8 = None
                    try:
                        _tr20_vals8 = [
                            v for v in _tr20_base8c_rows.values() if v == v
                        ]
                        if _tr20_vals8:
                            _tr20_src8 = sum(_tr20_vals8) / len(_tr20_vals8)
                    except Exception:
                        _tr20_src8 = None
                    for _tr20_ln8 in _tr20_lines8c()[:512]:
                        try:
                            _tr20_i8 = str(_tr20_ln8.get("index"))
                            if not _tr20_cloned8c_rows.get(_tr20_i8, False):
                                continue
                            _tr20_s8 = float(
                                _tr20_ln8.get("placed_start_seconds", -1.0)
                            )
                            _tr20_e8 = float(
                                _tr20_ln8.get("placed_end_seconds", -1.0)
                            )
                            if _tr20_s8 < 0.0 or _tr20_e8 <= _tr20_s8:
                                continue
                            _tr20_i08 = max(
                                0, int(round(_tr20_s8 * _tr20_sr8))
                            )
                            _tr20_i18 = min(
                                restored.shape[0],
                                int(round(_tr20_e8 * _tr20_sr8)),
                            )
                            if _tr20_i18 - _tr20_i08 < int(0.10 * _tr20_sr8):
                                continue
                            if np.asarray(restored).ndim > 1:
                                _tr20_seg8 = np.asarray(
                                    restored, dtype=np.float32
                                )[_tr20_i08:_tr20_i18].mean(axis=1)
                            else:
                                _tr20_seg8 = np.asarray(restored, dtype=np.float32)[
                                    _tr20_i08:_tr20_i18
                                ]
                            _tr20_rt8 = _tr20_br8(_tr20_seg8, _tr20_sr8)
                            if _tr20_rt8 is None:
                                continue
                            _tr20_sp8 = _tr20_smap8c_rows.get(_tr20_i8, "")
                            _tr20_rs8 = _tr20_base8c_rows.get(
                                str(_tr20_sp8), float("nan")
                            )
                            if _tr20_rs8 != _tr20_rs8:
                                _tr20_rs8 = _tr20_src8
                            _tr20_sh8 = _tr20_delta8(_tr20_rs8, _tr20_rt8)
                            if not _tr20_sh8:
                                continue
                            if np.asarray(restored).ndim > 1:
                                for _tr20_ch8 in range(
                                    np.asarray(restored).shape[1]
                                ):
                                    _tr20_new8 = _tr20_shelf8(
                                        np.asarray(restored, dtype=np.float32)[
                                            :, _tr20_ch8
                                        ],
                                        _tr20_sr8,
                                        _tr20_s8,
                                        _tr20_e8,
                                        _tr20_sh8,
                                    )
                                    if _tr20_new8.shape == np.asarray(
                                        restored
                                    ).shape[:1]:
                                        restored[:, _tr20_ch8] = _tr20_new8
                            else:
                                _tr20_new8 = _tr20_shelf8(
                                    np.asarray(restored, dtype=np.float32),
                                    _tr20_sr8,
                                    _tr20_s8,
                                    _tr20_e8,
                                    _tr20_sh8,
                                )
                                if getattr(_tr20_new8, "shape", None) == getattr(
                                    restored, "shape", None
                                ):
                                    restored = _tr20_new8
                            _tr20_fallback8 += 1
                        except Exception:
                            continue
                    if _tr20_fallback8:
                        print(
                            "Round-20 engine 2: zero-phase formant shelf "
                            f"fallback applied on {_tr20_fallback8} line(s).",
                            flush=True,
                        )
    except Exception as _tr20_fb8_exc:
        print(
            "WARNING: Round-20 formant brightness python fallback failed "
            f"({type(_tr20_fb8_exc).__name__}: {_tr20_fb8_exc}); keeping the "
            "base restore.",
            flush=True,
        )
    # Round-21 engines 3 + 8 (additive, gated): turned-away air roll-off
    # (-1.8 dB shelf above 4.2 kHz) and subtle early-reflection glue
    # (12-38 ms taps at -24 dB class gains, dry inside inner-monologue /
    # conspiracy-whisper windows), applied to the restored float32 bus
    # that both the unified-graph and sequential paths converge on.
    try:
        from config import (
            ENABLE_ADDRESSEE_GAZE_TRACKING as _tr21_gz8,
            ENABLE_EARLY_REFLECTION_GLUE as _tr21_er8,
        )

        _tr21_sr8 = int(restored_rate) or 48000
        if _tr21_gz8:
            from deep_research_realism import (
                apply_air_rolloff as _tr21_roll8,
                load_gaze_orientation_map as _tr21_grows8,
            )

            _tr21_rolled8 = 0
            for _tr21_grow8 in _tr21_grows8():
                if str(
                    _tr21_grow8.get("gaze_orientation")
                    or _tr21_grow8.get("orientation")
                    or ""
                ) != "turned_away":
                    continue
                try:
                    _tr21_gs8 = float(_tr21_grow8.get("start", -1.0))
                    _tr21_ge8 = float(_tr21_grow8.get("end", -1.0))
                except (TypeError, ValueError):
                    continue
                if _tr21_ge8 <= _tr21_gs8:
                    continue
                _tr21_new8 = _tr21_roll8(
                    restored, _tr21_sr8, _tr21_gs8, _tr21_ge8, -1.8, 4200.0
                )
                if _tr21_new8 is not None and np.asarray(_tr21_new8).shape == np.asarray(restored).shape:
                    restored = _tr21_new8
                    _tr21_rolled8 += 1
            if _tr21_rolled8:
                print(
                    f"Round-21 turned-away air roll-off applied on "
                    f"{_tr21_rolled8} window(s).",
                    flush=True,
                )
        if _tr21_er8:
            from deep_research_realism import (
                apply_early_reflections as _tr21_er_fn8,
                early_reflection_taps as _tr21_taps8,
            )

            _tr21_excl8 = []
            try:
                _tr21_vo8 = STAGE_DIRS["diarization"] / "voiceover_tags.json"
                if _tr21_vo8.is_file():
                    _tr21_vo_data8 = json.loads(_tr21_vo8.read_text(encoding="utf-8"))
                    _tr21_vo_rows8 = (
                        _tr21_vo_data8.get("tags")
                        if isinstance(_tr21_vo_data8, dict)
                        else _tr21_vo_data8
                    )
                    if isinstance(_tr21_vo_rows8, list):
                        _tr21_excl8 = [
                            r for r in _tr21_vo_rows8 if isinstance(r, dict)
                        ]
            except Exception:
                _tr21_excl8 = []
            _tr21_ref8 = _tr21_er_fn8(
                restored, _tr21_sr8, _tr21_taps8(), _tr21_excl8
            )
            if (
                _tr21_ref8 is not None
                and np.asarray(_tr21_ref8).shape == np.asarray(restored).shape
                and np.isfinite(np.asarray(_tr21_ref8)).all()
            ):
                restored = _tr21_ref8
                print(
                    "Round-21 early-reflection glue applied to the "
                    "restored dialogue bus.",
                    flush=True,
                )
    except Exception as _tr21_s8_exc:
        print(
            "WARNING: Round-21 stage8 gaze/reflection polish failed "
            f"({type(_tr21_s8_exc).__name__}: {_tr21_s8_exc}); keeping the "
            "base restore.",
            flush=True,
        )
    sf.write(
        str(output),
        np.nan_to_num(
            np.asarray(restored, dtype=np.float32),
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ),
        restored_rate,
        subtype="PCM_16",
    )
    # Buffer hygiene: the full-episode restored float32 is on disk now.
    del restored
    return output

