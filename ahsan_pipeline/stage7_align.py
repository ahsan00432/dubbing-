from __future__ import annotations

from pathlib import Path
import os
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import subprocess
from tqdm.auto import tqdm

from config import (
    DIALOGUE_HIGHPASS_HZ,
    DIALOGUE_MIN_GAP_MS,
    TURN_GAP_MS,
    MAX_TTS_STRETCH,
    MIN_TTS_STRETCH,
    STAGE_DIRS,
    TTS_SAMPLE_RATE,
    ENABLE_BREATH_SYNTHESIS,
    ENABLE_PLOSIVE_TRANSIENT_ALIGN,
)
from utils_gpu import (
    read_audio_cached,
    safe_time_stretch,
    soft_limit_audio,
    validate_ffmpeg_output,
    write_json,
)
import audio_realism

# Natural minimum gap between adjacent cues (small, avoids cramped back-to-back
# collisions). Overridable via AHSAN_DIALOGUE_MIN_GAP_MS; clamped in config.py.
_MIN_DIALOGUE_GAP_MS = max(DIALOGUE_MIN_GAP_MS, TURN_GAP_MS)
# Studio ladder (cycle 2 stage 7): asymmetric boundary fades (12 ms in,
# 18 ms out) and a hard 180 ms cap on gap borrowing.
_BOUNDARY_FADE_IN_MS = 12.0
_BOUNDARY_FADE_OUT_MS = 18.0
_BOUNDARY_FADE_MS = 18.0
_GAP_BORROW_CAP_SEC = 0.180
_MIN_CLAUSE_SEGMENT_SEC = 2.5
_SOURCE_VOCAL_PAUSE_DBFS = -40.0
_SOURCE_VOCAL_PAUSE_SEC = 0.32
_SOURCE_PAUSE_EDGE_SEC = 0.6
_DIALOGUE_PEAK_CEILING = 0.98
_DIALOGUE_LIMIT_KNEE = 0.90


# Spec (audio_mixing_logic_spec.md) overrun ladder: tiers are always recorded in
# the per-line duration report; the T4 tail-fit only runs when the cell exports
# AHSAN_OVERRUN_LADDER=1 (default off = legacy overrun behavior).
def _overrun_ladder_enabled() -> bool:
    return str(os.environ.get("AHSAN_OVERRUN_LADDER", "0")).strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }


def _fit_overrun_tier(
    audio: np.ndarray, budget_seconds: float, sample_rate: int
) -> tuple[np.ndarray, str, bool]:
    """Fit over-long audio into its timing budget without touching the onset.

    T4a first trims trailing digital silence (with a 15 ms fade); T4b then cuts
    the excess at the quietest 10 ms boundary near the tail (8 ms fade). Returns
    (audio, tier, trimmed). Deterministic; never raises on degenerate input.
    """
    # Never destructively cut a spoken line down to a few milliseconds when
    # adjacent subtitle cues touch or overlap.
    if budget_seconds < 0.35:
        return audio, "T4_skipped_tiny_budget", False
    target = max(1, int(round(budget_seconds * sample_rate)))
    if len(audio) <= target:
        return audio, "fits", False
    mono = (
        np.mean(audio, axis=1) if getattr(audio, "ndim", 1) == 2 else np.asarray(audio)
    )
    audible = np.abs(mono) > (10.0 ** (-50.0 / 20.0))
    nonzero = np.nonzero(audible)[0]
    last_audible = int(nonzero[-1]) if len(nonzero) else len(mono) - 1
    silence_fade = max(1, int(round(0.015 * sample_rate)))
    keep_end = min(len(audio), last_audible + silence_fade)
    # Round-14 zero-crossing splice (additive, gated): snap the silence-trim
    # cut point to the nearest waveform zero crossing within +-5 ms before
    # the 15 ms fade is applied (no sub-audible boundary click / DC step).
    try:
        from config import ENABLE_ZERO_CROSSING_SPLICE as _tr14_zc_on
        if _tr14_zc_on:
            from acoustic_mastery import snap_zero_crossing as _tr14_snap
            keep_end = int(
                _tr14_snap(audio, keep_end, sample_rate, max_ms=5.0)
            )
            keep_end = max(1, min(len(audio), keep_end))
    except Exception as _tr14_exc:
        audio_realism.bump("round14_hook_fallbacks")
        audio_realism.warn(
            f"Round-14 zero-crossing trim snap hook fallback "
            f"({type(_tr14_exc).__name__}: {_tr14_exc})."
        )
    if keep_end <= target:
        cut = np.array(audio[:keep_end], dtype=np.float32, copy=True)
        fade = min(silence_fade, len(cut))
        if fade > 0:
            ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)
            cut[-fade:] *= ramp[:, None] if cut.ndim == 2 else ramp
        return cut, "T4a_silence_trim", True
    excess = len(audio) - target
    margin = int(min(excess, round(0.300 * sample_rate)))
    window = max(1, int(round(0.010 * sample_rate)))
    low = max(1, len(audio) - excess - margin)
    high = len(audio) - excess
    best_cut, best_energy = high, float("inf")
    step = max(1, window // 2)
    for cut_at in range(low, high + 1, step):
        segment = mono[max(0, cut_at - window) : cut_at + window]
        energy = (
            float(np.mean(np.square(segment, dtype=np.float64)))
            if len(segment)
            else float("inf")
        )
        if energy < best_energy:
            best_energy, best_cut = energy, cut_at
    best_cut = max(1, min(best_cut, high))
    # Round-14 zero-crossing splice (additive, gated): snap the quiet-boundary
    # cut to the nearest waveform zero crossing within +-5 ms before the
    # 8 ms fade.
    try:
        from config import ENABLE_ZERO_CROSSING_SPLICE as _tr14_zc_on
        if _tr14_zc_on:
            from acoustic_mastery import snap_zero_crossing as _tr14_snap
            best_cut = int(
                _tr14_snap(audio, best_cut, sample_rate, max_ms=5.0)
            )
            best_cut = max(1, min(len(audio), best_cut))
    except Exception as _tr14_exc:
        audio_realism.bump("round14_hook_fallbacks")
        audio_realism.warn(
            f"Round-14 zero-crossing quiet-boundary snap hook fallback "
            f"({type(_tr14_exc).__name__}: {_tr14_exc})."
        )
    cut = np.array(audio[:best_cut], dtype=np.float32, copy=True)
    fade = max(1, min(int(round(0.008 * sample_rate)), len(cut)))
    ramp = np.linspace(1.0, 0.0, fade, dtype=np.float32)
    cut[-fade:] *= ramp[:, None] if cut.ndim == 2 else ramp
    return cut, "T4b_soft_cut", True


def _finite_audio(audio: np.ndarray) -> np.ndarray:
    samples = np.asarray(audio, dtype=np.float32)
    if not samples.flags.writeable and np.isfinite(samples).all():
        return samples
    if not samples.flags.writeable:
        samples = samples.copy()
    return np.nan_to_num(
        samples,
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )


def _stage7_audio_check(audio: np.ndarray, label: str) -> dict:
    """Guarded per-segment clip check; diagnostics never abort alignment."""
    try:
        return audio_realism.audio_check(audio, TTS_SAMPLE_RATE, label=label)
    except Exception as exc:
        audio_realism.warn(
            f"Stage 7 audio check skipped: {type(exc).__name__}: {exc}"
        )
        return {"label": label, "error": f"{type(exc).__name__}: {exc}"}


def _stage7_write_wav(output_path: Path, timeline: np.ndarray) -> None:
    """Write a finite stereo WAV, falling back to silence without raising."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        sf.write(str(output_path), _finite_audio(timeline), TTS_SAMPLE_RATE, subtype="PCM_16")
        return
    except Exception as exc:
        audio_realism.bump("mix_fallbacks")
        audio_realism.warn(
            f"Could not write alignment timeline normally; writing silence: "
            f"{type(exc).__name__}: {exc}"
        )
    try:
        silence = np.zeros_like(timeline, dtype=np.float32)
        sf.write(str(output_path), silence, TTS_SAMPLE_RATE, subtype="PCM_16")
    except Exception as exc:
        audio_realism.warn(
            f"Could not write fallback silent alignment timeline: "
            f"{type(exc).__name__}: {exc}"
        )


def _atempo_filter(rate: float) -> str:
    """FFmpeg atempo accepts 0.5-2.0; chain filters for anything outside."""
    filters = []
    remaining = float(rate)
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.8f}")
    return ",".join(filters)


_STRETCH_TOOLS_LOGGED = False


def _time_stretch(audio: np.ndarray, rate: float) -> tuple[np.ndarray, str]:
    """Never raise: use guarded tool checks, then return unstretched audio."""
    global _STRETCH_TOOLS_LOGGED
    try:
        samples = _finite_audio(np.asarray(audio, dtype=np.float32))
        if samples.ndim == 1:
            samples = samples[:, None]
        if samples.ndim != 2 or len(samples) == 0:
            return np.zeros((0, 2), dtype=np.float32), "passthrough"
        try:
            requested = float(np.clip(rate, MIN_TTS_STRETCH, MAX_TTS_STRETCH))
        except Exception:
            return samples, "invalid_rate_passthrough"
        if abs(requested - 1.0) < 0.01:
            return samples, "none"
        # Round-21 engine 7 (additive, gated): syllable-nucleus anchor
        # warping - consonant onsets stay anchored while vowel tails and
        # gaps absorb the stretch, inside the [0.92, 1.18] band only.
        try:
            from config import (
                ENABLE_SYLLABLE_NUCLEUS_WARPING as _tr21_nuc_on,
            )

            if _tr21_nuc_on and 0.92 <= float(requested) <= 1.18:
                from deep_research_realism import (
                    apply_nucleus_anchor_warp as _tr21_warp,
                )

                _tr21_warped = _tr21_warp(samples, TTS_SAMPLE_RATE, requested)
                if (
                    _tr21_warped is not None
                    and len(_tr21_warped)
                    and np.isfinite(np.asarray(_tr21_warped)).all()
                ):
                    return np.asarray(_tr21_warped, dtype=np.float32), "nucleus_warp"
        except Exception as _tr21_nuc_exc:
            audio_realism.warn(
                f"Round-21 nucleus warp fallback ({type(_tr21_nuc_exc).__name__}: "
                f"{_tr21_nuc_exc}); using the base stretch."
            )
        if not _STRETCH_TOOLS_LOGGED:
            _STRETCH_TOOLS_LOGGED = True
            if not shutil.which("rubberband"):
                print(
                    "AUDIO_REALISM_WARNING: rubberband CLI is unavailable; "
                    "pyrubberband will be skipped.",
                    flush=True,
                )
            if not shutil.which("ffmpeg"):
                print(
                    "AUDIO_REALISM_WARNING: ffmpeg is unavailable; atempo "
                    "stretching will be skipped.",
                    flush=True,
                )
        stretched, backend, _effective = safe_time_stretch(
            samples,
            TTS_SAMPLE_RATE,
            requested,
            label="stage7 alignment",
            min_rate=MIN_TTS_STRETCH,
            max_rate=MAX_TTS_STRETCH,
        )
        if backend == "unstretched_fallback":
            audio_realism.bump("stretch_fallbacks")
        return np.asarray(stretched, dtype=np.float32), backend
    except Exception as exc:
        audio_realism.bump("stretch_fallbacks")
        audio_realism.warn(f"Stage 7 stretch failed; using unstretched clip: {type(exc).__name__}: {exc}")
        samples = _finite_audio(np.asarray(audio, dtype=np.float32))
        if samples.ndim == 1:
            samples = samples[:, None]
        return samples, "unstretched_fallback"


def _translation_clauses(text: str) -> list[str]:
    clauses = [
        clause.strip()
        for clause in re.split(r"\.\.\.|[،,۔.?!]", text)
        if clause.strip()
    ]
    return clauses if 2 <= len(clauses) <= 3 else []


def _source_speech_windows(
    source_vocals: np.ndarray,
    sample_rate: int,
    start_seconds: float,
    end_seconds: float,
) -> list[tuple[int, int]]:
    source = _finite_audio(source_vocals)
    if source.ndim == 2:
        source = np.mean(source, axis=1, dtype=np.float32)
    if source.ndim != 1 or sample_rate <= 0 or end_seconds <= start_seconds:
        return []
    start_sample = max(0, int(round(start_seconds * sample_rate)))
    end_sample = min(len(source), int(round(end_seconds * sample_rate)))
    segment = source[start_sample:end_sample]
    if len(segment) < int(_MIN_CLAUSE_SEGMENT_SEC * sample_rate):
        return []

    frame_samples = max(1, int(round(0.025 * sample_rate)))
    hop_samples = max(1, int(round(0.010 * sample_rate)))
    frame_starts = np.arange(
        0,
        max(1, len(segment) - frame_samples + 1),
        hop_samples,
        dtype=np.int64,
    )
    frame_rms = np.asarray(
        [
            np.sqrt(
                np.mean(
                    np.square(segment[start : start + frame_samples], dtype=np.float64)
                )
            )
            for start in frame_starts
        ],
        dtype=np.float64,
    )
    quiet = frame_rms < 10 ** (_SOURCE_VOCAL_PAUSE_DBFS / 20.0)
    edges = np.diff(np.pad(quiet.astype(np.int8), (1, 1)))
    quiet_starts = np.flatnonzero(edges == 1)
    quiet_ends = np.flatnonzero(edges == -1)
    segment_duration = len(segment) / sample_rate
    pause_ranges = []
    for frame_start, frame_end in zip(quiet_starts, quiet_ends):
        pause_start = int(frame_starts[frame_start])
        pause_end = min(
            len(segment),
            int(frame_starts[frame_end - 1]) + frame_samples,
        )
        if (
            (pause_end - pause_start) / sample_rate >= _SOURCE_VOCAL_PAUSE_SEC
            and pause_start / sample_rate >= _SOURCE_PAUSE_EDGE_SEC
            and (len(segment) - pause_end) / sample_rate >= _SOURCE_PAUSE_EDGE_SEC
        ):
            pause_ranges.append((pause_start, pause_end))

    windows = []
    window_start = 0
    for pause_start, pause_end in pause_ranges:
        if pause_start > window_start:
            windows.append((window_start, pause_start))
        window_start = max(window_start, pause_end)
    if len(segment) > window_start:
        windows.append((window_start, len(segment)))
    return windows


def _split_tts_speech_islands(
    audio: np.ndarray,
    sample_rate: int,
) -> list[tuple[int, int]]:
    try:
        import librosa
    except Exception as exc:
        print(
            f"WARNING: librosa is unavailable for clause alignment: {exc}",
            flush=True,
        )
        return []
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 2:
        samples = np.mean(samples, axis=1, dtype=np.float32)
    if samples.ndim != 1 or len(samples) == 0:
        return []
    intervals = librosa.effects.split(samples, top_db=32)
    return [
        (int(start), int(end))
        for start, end in intervals
        if int(end) > int(start)
    ]


def _align_clause_pauses(
    audio: np.ndarray,
    text: str,
    source_vocals: np.ndarray,
    start_seconds: float,
    end_seconds: float,
    sample_rate: int,
) -> tuple[np.ndarray, dict] | None:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.ndim != 2 or len(audio) == 0:
        return None
    slot_seconds = end_seconds - start_seconds
    clauses = _translation_clauses(text)
    if slot_seconds <= _MIN_CLAUSE_SEGMENT_SEC or not clauses:
        return None
    source_windows = _source_speech_windows(
        source_vocals,
        sample_rate,
        start_seconds,
        end_seconds,
    )
    if len(source_windows) != len(clauses):
        return None
    tts_windows = _split_tts_speech_islands(audio, sample_rate)
    if len(tts_windows) != len(clauses):
        return None

    target_length = max(1, int(round(slot_seconds * sample_rate)))
    aligned = np.zeros((target_length, audio.shape[1]), dtype=np.float32)
    stretch_rates = []
    backends = []
    for (tts_start, tts_end), (window_start, window_end) in zip(
        tts_windows,
        source_windows,
    ):
        source_window_length = window_end - window_start
        tts_clause = np.nan_to_num(
            np.asarray(audio[tts_start:tts_end], dtype=np.float32),
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if source_window_length <= 0 or len(tts_clause) == 0:
            return None
        desired_rate = len(tts_clause) / source_window_length
        rate = float(np.clip(desired_rate, MIN_TTS_STRETCH, MAX_TTS_STRETCH))
        if abs(rate - 1.0) <= 0.01:
            stretched, backend = tts_clause, "none"
        else:
            stretched, backend = _time_stretch(tts_clause, rate)
        if len(stretched) == 0:
            return None
        stretched = np.nan_to_num(
            np.asarray(stretched, dtype=np.float32),
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if stretched.ndim == 1:
            stretched = stretched[:, None]
        if stretched.ndim != 2 or stretched.shape[1] != aligned.shape[1]:
            return None
        if len(stretched) >= source_window_length:
            stretched = stretched[:source_window_length]
        else:
            stretched = np.pad(
                stretched,
                ((0, source_window_length - len(stretched)), (0, 0)),
                mode="constant",
            )
        destination_start = window_start
        destination_end = destination_start + len(stretched)
        if destination_end > target_length:
            return None
        aligned[destination_start:destination_end] = _fade_segment_boundaries(
            stretched,
            sample_rate,
        )
        stretch_rates.append(rate)
        backends.append(backend)
    return aligned, {
        "clause_count": len(clauses),
        "source_speech_windows_seconds": [
            [round(start / sample_rate, 3), round(end / sample_rate, 3)]
            for start, end in source_windows
        ],
        "stretch_rates": [round(rate, 4) for rate in stretch_rates],
        "stretch_backends": backends,
    }


def _resample_audio(
    audio: np.ndarray,
    source_rate: int,
    target_rate: int,
) -> np.ndarray:
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError(f"Invalid audio sample rate: {source_rate} -> {target_rate}.")
    audio = _finite_audio(audio)
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.ndim != 2 or len(audio) == 0:
        return np.zeros((0, 1), dtype=np.float32)
    if source_rate == target_rate:
        return audio
    try:
        from math import gcd
        from scipy.signal import resample_poly

        divisor = gcd(source_rate, target_rate)
        converted = resample_poly(
            audio,
            target_rate // divisor,
            source_rate // divisor,
            axis=0,
        )
        return np.nan_to_num(
            np.asarray(converted, dtype=np.float32),
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    except Exception as exc:
        print(
            f"WARNING: scipy resampling is unavailable or failed; using linear "
            f"interpolation ({type(exc).__name__}: {exc}).",
            flush=True,
        )
        target_length = max(1, round(len(audio) * target_rate / source_rate))
        source_positions = np.arange(len(audio), dtype=np.float64)
        target_positions = np.linspace(
            0,
            max(0, len(audio) - 1),
            target_length,
        )
        return np.stack(
            [
                np.interp(target_positions, source_positions, audio[:, channel])
                for channel in range(audio.shape[1])
            ],
            axis=1,
        ).astype(np.float32)


def _fade_segment_boundaries(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    fade_in_samples = min(
        int(round(_BOUNDARY_FADE_IN_MS * sample_rate / 1000)),
        len(audio) // 2,
    )
    fade_out_samples = min(
        int(round(_BOUNDARY_FADE_OUT_MS * sample_rate / 1000)),
        len(audio) // 2,
    )
    if fade_in_samples < 2 or fade_out_samples < 2:
        return audio
    faded = audio.copy()
    phase_in = np.linspace(
        0.0,
        np.pi / 2.0,
        fade_in_samples,
        endpoint=True,
        dtype=np.float32,
    )
    phase_out = np.linspace(
        0.0,
        np.pi / 2.0,
        fade_out_samples,
        endpoint=True,
        dtype=np.float32,
    )
    faded[:fade_in_samples] *= np.sin(phase_in)[:, None]
    faded[-fade_out_samples:] *= np.cos(phase_out)[:, None]
    faded[0] = 0.0
    faded[-1] = 0.0
    return faded


def _joint_crossfade_timeline(
    timeline: np.ndarray,
    records: list[tuple[int, int, np.ndarray, int]],
    sample_rate: int,
    fade_ms: float = _BOUNDARY_FADE_MS,
) -> np.ndarray:
    """Blend adjacent segment boundaries with a raised-cosine joint crossfade.

    ``records`` is a list of ``(start_sample, end_sample, audio, index)`` for
    every placed segment (already finite/limited). Adjacent segments whose gap
    is smaller than ``2 * fade`` (a tight or overrun schedule) get their seam
    re-composed as ``A * (1 - w) + B * w`` with ``w`` a raised-cosine ramp, so
    no hard step or duplicated edge remains. Segments already separated by a
    wide silence (the normal 70 ms minimum-gap schedule) are untouched, and
    the output length/channel layout is preserved exactly. Never raises.
    """
    try:
        out = np.array(timeline, dtype=np.float32, copy=True)
        if out.size == 0 or len(records) < 2:
            return out
        fade = max(2, int(round(fade_ms * sample_rate / 1000)))
        ordered = sorted(records, key=lambda r: r[0])
        for pos in range(len(ordered) - 1):
            a_start, a_end, a_audio, _ = ordered[pos]
            b_start, b_end, b_audio, _ = ordered[pos + 1]
            if b_start < a_start:
                continue
            gap = b_start - a_end
            if gap >= 2 * fade:
                continue  # wide silence already separates the seam
            zone_start = max(a_start, a_end - fade)
            zone_end = min(b_end, b_start + fade)
            zone_len = zone_end - zone_start
            if zone_len < 2:
                continue
            fade_used = min(fade, zone_len // 2)
            if fade_used < 2:
                continue
            a_offset = zone_start - a_start
            b_offset = zone_start - b_start
            for offset in range(zone_len):
                t = offset / max(1, zone_len - 1)
                w = 0.5 - 0.5 * np.cos(np.pi * t)  # 0 -> 1 raised-cosine
                a_sample = (
                    a_audio[a_offset + offset]
                    if 0 <= a_offset + offset < len(a_audio)
                    else 0.0
                )
                b_sample = (
                    b_audio[b_offset + offset]
                    if 0 <= b_offset + offset < len(b_audio)
                    else 0.0
                )
                out[zone_start + offset] = a_sample * (1.0 - w) + b_sample * w
        return out
    except Exception:
        return timeline


def _apply_joint_crossfades(
    timeline: np.ndarray,
    records: list[tuple[int, int, np.ndarray, int]],
    fade_ms: float = _BOUNDARY_FADE_MS,
) -> tuple[np.ndarray, int]:
    """Apply the joint crossfade and return the result plus the applied count."""
    try:
        if timeline is None or timeline.size == 0 or len(records) < 2:
            return timeline, 0
        fade = max(2, int(round(fade_ms * TTS_SAMPLE_RATE / 1000)))
        out = _joint_crossfade_timeline(timeline, records, TTS_SAMPLE_RATE, fade_ms)
        applied = 0
        for pos in range(len(records) - 1):
            try:
                a_start, a_end, _, _ = records[pos]
                b_start, _, _, _ = records[pos + 1]
                if b_start - a_end < 2 * fade:
                    applied += 1
            except Exception:
                pass
        if applied:
            audio_realism.bump("joint_crossfades", applied)
        return out, applied
    except Exception:
        return timeline, 0


def _mix_dialogue_segment(
    timeline: np.ndarray,
    audio: np.ndarray,
    requested_start: int,
    previous_end: int | None,
    minimum_gap_samples: int,
) -> tuple[int, int, int]:
    audio = np.nan_to_num(
        np.asarray(audio, dtype=np.float32),
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    if audio.ndim == 1:
        audio = audio[:, None]
    if audio.ndim != 2:
        raise ValueError("Dialogue audio must be non-empty and match the timeline channels.")
    if len(timeline) == 0:
        raise ValueError("Dialogue timeline is empty.")
    if len(audio) == 0:
        audio = np.zeros((1, timeline.shape[1]), dtype=np.float32)
    elif audio.shape[1] == 1 and timeline.shape[1] != 1:
        # Mono TTS clips must be upmixed onto the stereo timeline, never
        # dropped to per-line fallback silence over a channel mismatch.
        audio = np.repeat(audio, timeline.shape[1], axis=1)
    elif audio.shape[1] > timeline.shape[1]:
        audio = audio[:, : timeline.shape[1]]
    elif audio.shape[1] < timeline.shape[1]:
        audio = np.pad(audio, ((0, 0), (0, timeline.shape[1] - audio.shape[1])))
    if requested_start < 0 or minimum_gap_samples < 0:
        print("WARNING: Clamping negative dialogue start/gap to zero.", flush=True)
        requested_start = max(0, requested_start)
        minimum_gap_samples = max(0, minimum_gap_samples)

    # Root-guard: every slice index below must be an integer sample offset.
    # Coerce defensively so a stray float (e.g. a rounding slip upstream) can
    # never raise "slice indices must be integers" and drop the line to silence.
    start = int(round(requested_start))
    if previous_end is not None:
        start = max(start, int(round(previous_end)) + int(round(minimum_gap_samples)))
    if start >= len(timeline):
        print(
            "WARNING: Dialogue was serialized beyond the video timeline; retaining "
            "its final sample at the video boundary.",
            flush=True,
        )
        start = len(timeline) - 1
    available = len(timeline) - start
    if len(audio) > available:
        print(
            f"WARNING: Trimming dialogue by {len(audio) - available} sample(s) "
            "to keep it within the video timeline.",
            flush=True,
        )
        audio = audio[:available]
    end = start + len(audio)

    timeline[start:end] += audio
    return start, end, 0


def _format_timestamp(seconds: float) -> str:
    millis = int(round(seconds * 1000))
    hours, millis = divmod(millis, 3_600_000)
    minutes, millis = divmod(millis, 60_000)
    secs, millis = divmod(millis, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def write_srt(items: list[dict], path: Path, *, translated: bool) -> None:
    blocks = []
    for index, item in enumerate(items, start=1):
        text = item["translation"] if translated else item["text"]
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"Refusing to write blank subtitle {index}.")
        blocks.append(
            f"{index}\n{_format_timestamp(item['start'])} --> "
            f"{_format_timestamp(item['end'])}\n{text.strip()}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    # UTF-8 with BOM so Hindi/Urdu scripts open cleanly in players/editors.
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8-sig")


def _run_maya2_direct(items: list[dict], video_duration: float) -> Path:
    """Maya2-direct Stage 7: place each raw TTS clip exactly at its subtitle start.

    Every effect is off: no stretch, no fade, no gain, no limiter, no clause
    alignment, no gap borrowing, no overrun trimming.  Each clip's samples are
    written unchanged at its start sample.  The only operations are format
    normalisation (mono->stereo, resample to 24 kHz when the clip differs) and
    the timeline length, which is the video duration.

    Overlapping clips are summed as-is and listed in the report.  Any part of a
    clip beyond the end of the video is cut and listed.  Writes the timeline,
    translated_dub.srt, and alignment_report.json.
    """
    import soundfile as _sf_direct
    from scipy.signal import resample_poly as _resample_poly

    try:
        duration_seconds = float(video_duration)
        if not np.isfinite(duration_seconds) or duration_seconds <= 0:
            duration_seconds = 1.0
    except Exception:
        duration_seconds = 1.0
    stage_dir = STAGE_DIRS["alignment"]
    stage_dir.mkdir(parents=True, exist_ok=True)
    output_path = stage_dir / "dubbed_vocals_24000.wav"
    timeline = np.zeros((max(1, int(round(duration_seconds * TTS_SAMPLE_RATE))), 2), dtype=np.float32)
    rows = []
    previous_end_sample = 0
    overlap_count = 0
    for item in sorted(items, key=lambda row: int(row.get("index", 0))):
        index = int(item.get("index", 0))
        start_s = float(item.get("start", 0.0) or 0.0)
        end_s = float(item.get("end", start_s) or start_s)
        slot = max(0.0, end_s - start_s)
        wav_path = Path(str(item.get("tts_audio", "") or ""))
        # No line may become silence here: a missing or unreadable clip is an error.
        if not wav_path.is_file():
            raise RuntimeError(f"Maya2-direct: no TTS audio file for subtitle line {index + 1}.")
        try:
            data, sample_rate = _sf_direct.read(str(wav_path), dtype="float32", always_2d=True)
        except Exception as exc:
            raise RuntimeError(
                f"Maya2-direct: unreadable TTS audio for subtitle line {index + 1} "
                f"({type(exc).__name__}: {exc})."
            ) from exc
        audio = np.nan_to_num(data, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        if audio.size == 0:
            raise RuntimeError(f"Maya2-direct: empty TTS audio for subtitle line {index + 1}.")
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]
        if int(sample_rate) != TTS_SAMPLE_RATE:
            # Format conversion only, not an audio effect.
            audio = _resample_poly(audio, TTS_SAMPLE_RATE, int(sample_rate), axis=0).astype(np.float32)
        raw_samples = len(audio)
        raw_seconds = raw_samples / TTS_SAMPLE_RATE
        placed_start = max(0, int(round(start_s * TTS_SAMPLE_RATE)))
        overlaps_previous = placed_start < previous_end_sample
        if overlaps_previous:
            overlap_count += 1
        length = min(raw_samples, max(0, len(timeline) - placed_start))
        truncated_samples = raw_samples - length
        if length > 0:
            timeline[placed_start:placed_start + length] += audio[:length]
        placed_end = placed_start + length
        previous_end_sample = max(previous_end_sample, placed_start + raw_samples)
        rows.append({
            "index": index,
            "target_seconds": round(slot, 3),
            "raw_seconds": round(raw_seconds, 4),
            "rendered_seconds": round(raw_seconds, 3),
            "rate": 1.0,
            "effective_stretch_ratio": 1.0,
            "stretch_backend": "none_maya2_direct",
            "centered_in_slot": False,
            "overrun_tier": "maya2_direct",
            "overrun_truncated": truncated_samples > 0,
            "truncated_seconds": round(truncated_samples / TTS_SAMPLE_RATE, 3),
            "overlaps_previous": overlaps_previous,
            "placed_start_seconds": round(placed_start / TTS_SAMPLE_RATE, 3),
            "placed_end_seconds": round(placed_end / TTS_SAMPLE_RATE, 3),
            "preceding_gap_seconds": 0.0,
        })
    # Samples are written unchanged (no clip, no limiter).  Float keeps overlaps exact.
    timeline = np.nan_to_num(timeline, copy=False).astype(np.float32)
    _sf_direct.write(str(output_path), timeline, TTS_SAMPLE_RATE, subtype="FLOAT")
    truncated_lines = [row["index"] + 1 for row in rows if row["overrun_truncated"]]
    write_json(
        stage_dir / "alignment_report.json",
        {
            "mode": "maya2_direct",
            "lines": sorted(rows, key=lambda row: row["index"]),
            "line_count": len(items),
            "overlap_count": overlap_count,
            "truncated_lines": truncated_lines,
            "overlap_policy": {"type": "overlap_summed_no_effects"},
        },
    )
    # Subtitle track: same text and timing as the TTS lines, no retiming.
    srt_items = []
    for item in sorted(items, key=lambda row: int(row.get("index", 0))):
        text = item.get("translation") or item.get("text")
        srt_items.append({
            "start": float(item.get("start", 0.0) or 0.0),
            "end": float(item.get("end", 0.0) or 0.0),
            "text": item.get("text") or text,
            "translation": text,
        })
    write_srt(srt_items, stage_dir / "translated_dub.srt", translated=True)
    print(
        f"[maya2-direct] placed {len(rows)} raw Maya2 line(s) at subtitle starts, "
        f"no effects; overlaps={overlap_count} truncated_at_video_end={len(truncated_lines)}.",
        flush=True,
    )
    return output_path


def run(items: list[dict], video_duration: float) -> Path:
    """Align every line with per-line exception isolation and stretch diagnostics."""
    from config import MAYA2_DIRECT_ONLY as _maya2_direct_on

    if _maya2_direct_on:
        return _run_maya2_direct(items, video_duration)
    try:
        duration_seconds = float(video_duration)
        if not np.isfinite(duration_seconds) or duration_seconds <= 0:
            raise ValueError("non-positive or non-finite duration")
    except Exception as exc:
        audio_realism.bump("mix_fallbacks")
        audio_realism.warn(
            f"Invalid video duration {video_duration!r}; using a 1-second finite "
            f"timeline: {type(exc).__name__}: {exc}"
        )
        duration_seconds = 1.0
    stage_dir = STAGE_DIRS["alignment"]
    # Round-13 crosstalk weaving (additive, gated): load Stage 3's confirmed
    # different-speaker overlap intervals for bounded cinematic interruption.
    _tr13_overlaps: list = []
    try:
        from config import ENABLE_CROSSTALK_WEAVING as _tr13_crosstalk_on
        if _tr13_crosstalk_on:
            from perceptual_realism import load_overlap_intervals as _tr13_load_ov
            _tr13_ov_path = STAGE_DIRS["diarization"] / "overlap_intervals.json"
            if _tr13_ov_path.is_file():
                _tr13_overlaps = _tr13_load_ov(_tr13_ov_path)
    except Exception as exc:
        print(
            f"WARNING: Round-13 overlap_intervals load failed "
            f"({type(exc).__name__}: {exc}); crosstalk weaving stays off.",
            flush=True,
        )
    stage_dir.mkdir(parents=True, exist_ok=True)
    output_path = stage_dir / "dubbed_vocals_24000.wav"
    timeline_length = max(1, int(duration_seconds * TTS_SAMPLE_RATE))
    timeline = np.zeros((timeline_length, 2), dtype=np.float32)
    durations = []
    scheduled_items = []
    joint_records: list[tuple[int, int, np.ndarray, int]] = []
    previous_end = None
    minimum_gap_samples = max(0, int(_MIN_DIALOGUE_GAP_MS * TTS_SAMPLE_RATE / 1000))
    shifted_lines = []
    # Round-19 (additive, gated): acting-engine state + Stage-4 sidecars.
    _tr19_applied: dict = {"focus": [], "glottal": [], "tempo": [], "transient": []}
    _tr19_tempo_map: list = []
    _tr19_effort_map: list = []
    _tr19_perspective: list = []
    try:
        from config import (
            ENABLE_CLOSEUP_MOUTH_TRANSIENT as _t19c,
            ENABLE_INTRA_LINE_TEMPO_CURVE as _t19a,
            ENABLE_TERMINAL_GLOTTAL_DECAY as _t19b,
        )

        import json as _tr19_json

        if _t19a:
            _tr19_p = STAGE_DIRS["profile"] / "tempo_curve_map.json"
            if _tr19_p.is_file():
                _tr19_tempo_map = _tr19_json.loads(
                    _tr19_p.read_text(encoding="utf-8")
                ) or []
        if _t19b:
            _tr19_p = STAGE_DIRS["profile"] / "vocal_effort_map.json"
            if _tr19_p.is_file():
                _tr19_effort_map = _tr19_json.loads(
                    _tr19_p.read_text(encoding="utf-8")
                ) or []
        if _t19c:
            _tr19_p = STAGE_DIRS["profile"] / "perspective_map.json"
            if _tr19_p.is_file():
                _tr19_perspective = _tr19_json.loads(
                    _tr19_p.read_text(encoding="utf-8")
                ) or []
    except Exception as _tr19_load_exc:
        print(
            "WARNING: Round-19 sidecar load failed "
            f"({_tr19_load_exc.__class__.__name__}: {_tr19_load_exc}); "
            "acting engines keep base behavior.",
            flush=True,
        )

    source_vocals = None
    separation_dir = STAGE_DIRS.get("separation")
    vocals_path = Path(separation_dir) / "vocals.wav" if separation_dir else None
    if vocals_path is not None and vocals_path.is_file():
        try:
            source_vocals, source_rate = read_audio_cached(vocals_path)
            if source_rate != TTS_SAMPLE_RATE:
                source_vocals = _resample_audio(source_vocals, source_rate, TTS_SAMPLE_RATE)
            source_vocals = _finite_audio(source_vocals)
        except Exception as exc:
            audio_realism.bump("mix_fallbacks")
            audio_realism.warn(f"Could not load source vocals for clause alignment: {type(exc).__name__}: {exc}")
            source_vocals = None
    else:
        print(
            "WARNING: vocals.wav is unavailable; using whole-segment TTS alignment.",
            flush=True,
        )

    def _sort_key(row: object) -> tuple[float, int]:
        try:
            return (float(row.get("start", 0.0)), int(row.get("index", 0)))  # type: ignore[union-attr]
        except Exception:
            return (0.0, 0)

    sorted_items = sorted(
        [row for row in items if isinstance(row, dict)], key=_sort_key
    )
    for item_pos, item in enumerate(
        tqdm(
            sorted_items,
            desc="Aligning dialogue",
            unit="line",
            position=1,
            leave=False,
            dynamic_ncols=True,
        )
    ):
        try:
            index = int(item.get("index", 0))
        except Exception:
            index = 0
        try:
            start_time = max(0.0, float(item.get("start", 0.0)))
            end_time = float(item.get("end", start_time + 0.5))
        except Exception:
            start_time, end_time = 0.0, 0.5
        slot = max(0.05, end_time - start_time)
        raw_seconds = 0.0
        final_seconds = 0.0
        rate = 1.0
        stretch_backend = "none"
        center_in_slot = False
        overrun_tier = None
        overrun_truncated = False
        clause_alignment_report = None
        clip_check = {}
        audio_cleanup = {}
        _last_good_audio = None
        try:
            wav_path = str(item.get("tts_audio", ""))
            try:
                audio, sample_rate = sf.read(wav_path, dtype="float32", always_2d=True)
                sample_rate = max(1, int(sample_rate))
                if sample_rate != TTS_SAMPLE_RATE:
                    audio = _resample_audio(audio, sample_rate, TTS_SAMPLE_RATE)
                    sample_rate = TTS_SAMPLE_RATE
            except Exception as exc:
                audio_realism.bump("per_line_exceptions")
                audio_realism.warn(f"Line {index + 1} WAV unreadable; using timed silence: {type(exc).__name__}: {exc}")
                audio = np.zeros((max(1, int(slot * TTS_SAMPLE_RATE)), 2), dtype=np.float32)
                sample_rate = TTS_SAMPLE_RATE
            audio = _finite_audio(np.asarray(audio, dtype=np.float32))
            if audio.ndim == 1:
                audio = np.repeat(audio[:, None], 2, axis=1)
            if audio.ndim == 2 and audio.shape[1] == 1:
                audio = np.repeat(audio, 2, axis=1)
            elif audio.ndim == 2 and audio.shape[1] > 2:
                audio = audio[:, :2]
            if audio.ndim == 2 and len(audio) > 0 and float(np.max(np.abs(audio))) > 1e-6:
                _last_good_audio = audio.copy()
            # Round-15 engine 8 (additive, gated): trailing-warble trim on
            # the synthesized line before it enters the mix timeline.
            try:
                from config import ENABLE_TAIL_WARBLE_TRIMMER as _tr15_warble_on
                if _tr15_warble_on and getattr(audio, "size", 0):
                    from stage2_9_theatrical_plus import (
                        trim_trailing_warble as _tr15_wtrim,
                    )
                    _tr15_wav = _tr15_wtrim(audio, TTS_SAMPLE_RATE)
                    if _tr15_wav is not audio:
                        audio = _finite_audio(
                            np.asarray(_tr15_wav, dtype=np.float32)
                        )
                        if audio.ndim == 1:
                            audio = np.repeat(audio[:, None], 2, axis=1)
            except Exception as _tr15_exc:
                audio_realism.bump("round15_hook_fallbacks")
                audio_realism.warn(
                    f"Round-15 tail-warble trim fallback on line "
                    f"{index + 1} ({type(_tr15_exc).__name__}: {_tr15_exc})."
                )
            # Round-11 theatrical hook (additive): natural breath inhale
            # before long dramatic turns when the gap/slot budget allows.
            if ENABLE_BREATH_SYNTHESIS and getattr(audio, "size", 0):
                try:
                    from theatrical_realism import (
                        prepend_breath as _tr_prepend_breath,
                        should_insert_breath as _tr_should_breath,
                    )

                    _prev_end = (
                        float(sorted_items[item_pos - 1].get("end", 0.0) or 0.0)
                        if item_pos > 0
                        else start_time
                    )
                    _breath_gap = max(0.0, start_time - _prev_end)
                    if _tr_should_breath(_breath_gap, slot):
                        # Round-14 zero-crossing splice: snap the line's
                        # leading edge first so the breath/dialogue junction
                        # lands on a zero crossing (no click at insertion).
                        try:
                            from config import (
                                ENABLE_ZERO_CROSSING_SPLICE as _tr14_zc_on,
                            )
                            if _tr14_zc_on:
                                from acoustic_mastery import (
                                    snap_edge_to_zero_crossing as _tr14_edge,
                                )
                                audio = _tr14_edge(
                                    audio, TTS_SAMPLE_RATE, side="start"
                                )
                        except Exception as _tr14_exc:
                            audio_realism.bump("round14_hook_fallbacks")
                            audio_realism.warn(
                                f"Round-14 breath-edge snap hook fallback "
                                f"({type(_tr14_exc).__name__}: {_tr14_exc})."
                            )
                        audio = _tr_prepend_breath(audio, TTS_SAMPLE_RATE)
                except Exception as exc:
                    print(
                        f"WARNING: theatrical breath hook failed for line "
                        f"{index + 1} ({type(exc).__name__}: {exc}); keeping "
                        "the clip unmodified.",
                        flush=True,
                    )
            if audio.ndim == 2 and audio.shape[1] == 1:
                audio = np.repeat(audio, 2, axis=1)
            elif audio.ndim == 2 and audio.shape[1] > 2:
                audio = audio[:, :2]
            if len(audio) == 0:
                audio = np.zeros((max(1, int(slot * sample_rate)), 2), dtype=np.float32)
            raw_seconds = len(audio) / sample_rate
            # Round-12 plosive transient alignment (additive, gated): lock the
            # synthesized bilabial/stop burst onto the original actor's strongest
            # syllabic peak within +-65 ms, strictly bounded by the available
            # pre/post silence so inter-line collisions never occur.
            if ENABLE_PLOSIVE_TRANSIENT_ALIGN:
                try:
                    from theatrical_postprod import (
                        bounded_plosive_shift as _tr12_bound,
                        contains_plosive as _tr12_plosive,
                        detect_burst_shift as _tr12_burst,
                    )

                    _tr12_text = str(
                        item.get("translation") or item.get("text") or ""
                    )
                    if _tr12_plosive(_tr12_text):
                        _tr12_prev_end = (
                            float(sorted_items[item_pos - 1].get("end", 0.0) or 0.0)
                            if item_pos > 0
                            else start_time
                        )
                        _tr12_next_start = (
                            float(sorted_items[item_pos + 1].get("start", 0.0) or 0.0)
                            if item_pos + 1 < len(sorted_items)
                            else end_time
                        )
                        _tr12_pre_gap = max(0.0, start_time - _tr12_prev_end)
                        _tr12_post_gap = max(0.0, _tr12_next_start - end_time)
                        if _tr12_pre_gap > 0.0 or _tr12_post_gap > 0.0:
                            _tr12_source = None
                            try:
                                from config import STAGE_DIRS as _tr12_dirs

                                _tr12_vocals = (
                                    _tr12_dirs["separation"] / "vocals.wav"
                                )
                                if _tr12_vocals.is_file():
                                    _tr12_v_audio, _tr12_v_rate = sf.read(
                                        str(_tr12_vocals),
                                        dtype="float32",
                                        always_2d=True,
                                    )
                                    _tr12_v_rate = int(_tr12_v_rate) or 48000
                                    _tr12_o0 = max(
                                        0, int(float(item.get("start", 0.0)) * _tr12_v_rate)
                                    )
                                    _tr12_o1 = min(
                                        _tr12_v_audio.shape[0],
                                        int(float(item.get("end", 0.0)) * _tr12_v_rate),
                                    )
                                    if _tr12_o1 - _tr12_o0 > 512:
                                        _tr12_source = (
                                            _tr12_v_audio[_tr12_o0:_tr12_o1].mean(axis=1)
                                        )
                            except Exception:
                                _tr12_source = None
                            if _tr12_source is not None:
                                _tr12_raw_shift = _tr12_burst(
                                    audio, _tr12_source, sample_rate
                                )
                                _tr12_shift = _tr12_bound(
                                    _tr12_raw_shift,
                                    pre_gap_sec=_tr12_pre_gap,
                                    post_gap_sec=_tr12_post_gap,
                                )
                                if abs(_tr12_shift) > 1e-4:
                                    # Shift the whole slot window; size (slot)
                                    # is preserved so the overrun ladder and
                                    # collision guards behave exactly as before.
                                    start_time = max(0.0, start_time + _tr12_shift)
                                    end_time = start_time + slot
                except Exception as exc:
                    print(
                        f"WARNING: theatrical plosive align failed for line "
                        f"{index + 1} ({type(exc).__name__}: {exc}); "
                        "keeping the unshifted placement.",
                        flush=True,
                    )
            # Round-16 engine 5 (additive, gated): inter-clause micro-pause
            # & em-dash cadence sculptor - lengthen dramatic internal pauses
            # to the 110-190 ms rhythmic beat when the slot budget allows.
            try:
                from config import (
                    ENABLE_INTERCLAUSE_CADENCE_SCULPTOR as _tr16_cad_on,
                )
                if _tr16_cad_on:
                    from stage2_9_cinematic_finish import (
                        sculpt_interclause_pauses as _tr16_sculpt,
                    )
                    audio, _tr16_cad_rep = _tr16_sculpt(
                        audio,
                        sample_rate,
                        str(
                            item.get("translation")
                            or item.get("tts_text")
                            or item.get("text")
                            or ""
                        ),
                        max(0.0, float(slot)),
                    )
                    if _tr16_cad_rep.get("status") == "ok":
                        print(
                            f"Round-16 cadence sculpt: line {index + 1} "
                            f"{int(_tr16_cad_rep.get('inserted', 0))} pause(s) "
                            f"beat-set across "
                            f"{len(_tr16_cad_rep.get('beats', []))} marker(s).",
                            flush=True,
                        )
            except Exception as _tr16_exc:
                audio_realism.bump("round16_hook_fallbacks")
                audio_realism.warn(
                    f"Round-16 cadence sculptor fallback on line {index + 1} "
                    f"({type(_tr16_exc).__name__}: {_tr16_exc})."
                )
            # Round-17 engine 1 (additive, gated): emotion-to-breath &
            # vocal-strain micro-synthesis - per-segment micro-jitter pitch
            # flutter (+/-1.2 % FM) plus a short gasp breath (95-130 ms at
            # -33 dBFS) in clause-pause space for Stage 4's wounded/breathless
            # strain tags (length preserved; raw_seconds unchanged).
            try:
                from config import ENABLE_VOCAL_STRAIN_SIMULATOR as _tr17_strain_on2
                if _tr17_strain_on2:
                    from stage2_9_actor_realism import (
                        insert_gasp as _tr17_gasp_fn,
                        load_strain_rows as _tr17_strain_rows_fn,
                        row_for_time as _tr17_row_fn,
                        strain_flutter as _tr17_flutter_fn,
                    )
                    _tr17_srow = _tr17_row_fn(_tr17_strain_rows_fn(), start_time)
                    _tr17_sev = 0.0
                    _tr17_tag = ""
                    if _tr17_srow:
                        _tr17_tag = str(_tr17_srow.get("tag") or "")
                    if _tr17_tag == "wounded_strained":
                        _tr17_sev = 1.0
                    elif _tr17_tag == "breathless_action":
                        _tr17_sev = 0.6
                    if _tr17_sev > 0.0:
                        audio, _tr17_gasp_rep = _tr17_gasp_fn(
                            audio, sample_rate, _tr17_sev
                        )
                        audio = _tr17_flutter_fn(audio, sample_rate, _tr17_sev)
                        # sidecar so Stage 8 never double-modulates this range
                        try:
                            import json as _tr17_json7
                            from config import STAGE_DIRS as _tr17_dirs7
                            from pathlib import Path as _tr17_P7
                            _tr17_side = (
                                _tr17_P7(_tr17_dirs7["align"])
                                / "stage7_flutter_ranges.json"
                            )
                            _tr17_ranges: list = []
                            if _tr17_side.is_file():
                                _tr17_prev = _tr17_json7.loads(
                                    _tr17_side.read_text(encoding="utf-8")
                                )
                                _tr17_ranges = list(
                                    (_tr17_prev or {}).get("ranges") or []
                                )
                            _tr17_ranges.append(
                                [round(float(start_time), 3),
                                 round(float(end_time), 3)]
                            )
                            _tr17_side.write_text(
                                _tr17_json7.dumps({"ranges": _tr17_ranges}),
                                encoding="utf-8",
                            )
                        except Exception:
                            pass
                        print(
                            f"Round-17 vocal strain: line {index + 1} "
                            f"{_tr17_tag} flutter+gasp "
                            f"({_tr17_gasp_rep.get('status')}).",
                            flush=True,
                        )
            except Exception as _tr17_exc:
                audio_realism.bump("round17_hook_fallbacks")
                audio_realism.warn(
                    "Round-17 vocal strain synthesis failed "
                    f"({type(_tr17_exc).__name__}: {_tr17_exc}); "
                    "keeping the clean take."
                )
            raw_seconds = len(audio) / sample_rate
            desired_rate = raw_seconds / slot
            rate = float(np.clip(desired_rate, MIN_TTS_STRETCH, MAX_TTS_STRETCH))
            center_in_slot = desired_rate < MIN_TTS_STRETCH
            clause_alignment = None
            if source_vocals is not None and slot > _MIN_CLAUSE_SEGMENT_SEC:
                try:
                    clause_alignment = _align_clause_pauses(
                        audio,
                        str(item.get("translation", "")),
                        source_vocals,
                        start_time,
                        end_time,
                        sample_rate,
                    )
                except Exception as exc:
                    audio_realism.warn(f"Clause alignment skipped for line {index + 1}: {type(exc).__name__}: {exc}")
            # Round-17 engine 3 capture: pristine pre-stretch line for the
            # aspiration-protected consonant stretch below.
            _tr17_pre_stretch = audio
            if clause_alignment is not None:
                audio, clause_alignment_report = clause_alignment
                stretch_rates = clause_alignment_report.get("stretch_rates", [rate])
                rate = float(np.mean(stretch_rates)) if stretch_rates else rate
                backends = clause_alignment_report.get("stretch_backends", [])
                stretch_backend = ",".join(dict.fromkeys(str(value) for value in backends)) or "clause_local"
                center_in_slot = False
            elif not center_in_slot and abs(rate - 1.0) > 0.01:
                # Round-13 elastic pause warping (additive, gated): absorb up
                # to 60% of the duration adjustment inside low-energy clause
                # pauses first (cadence kept in [0.96, 1.05]); any infeasible
                # split falls back to the exact pre-Round-13 uniform stretch.
                _tr13_elastic_done = False
                try:
                    from config import ENABLE_ELASTIC_PAUSE_WARPING as _tr13_elastic_on
                    if _tr13_elastic_on:
                        from perceptual_realism import (
                            elastic_pause_warp as _tr13_elastic_warp,
                        )
                        _tr13_warped = _tr13_elastic_warp(audio, sample_rate, rate)
                        if (
                            _tr13_warped is not None
                            and getattr(_tr13_warped, "size", 0) > 0
                        ):
                            audio = _tr13_warped
                            stretch_backend = "elastic_pause_warp"
                            _tr13_elastic_done = True
                except Exception as exc:
                    print(
                        f"WARNING: Round-13 elastic pause warp failed "
                        f"({type(exc).__name__}: {exc}); using uniform stretch.",
                        flush=True,
                    )
                if not _tr13_elastic_done:
                    audio, stretch_backend = _time_stretch(audio, rate)
            # Round-17 engine 3 (additive, gated): aspiration-protected
            # consonant elastic stretch - unvoiced fricative/aspiration
            # frames stay locked at 1.00x native duration while the time
            # change is absorbed inside pauses and sustained voiced vowels
            # (pitch-preserving chain; falls back to the base stretch).
            try:
                from config import ENABLE_ASPIRATION_PROTECT_STRETCH as _tr17_asp_on
                if (
                    _tr17_asp_on
                    and clause_alignment is None
                    and abs(rate - 1.0) > 0.01
                ):
                    from stage2_9_actor_realism import (
                        aspiration_protected_stretch as _tr17_asp_fn,
                    )
                    _tr17_protected = _tr17_asp_fn(
                        _tr17_pre_stretch, rate, sample_rate
                    )
                    if (
                        _tr17_protected is not None
                        and getattr(_tr17_protected, "size", 0) > 0
                    ):
                        audio = _tr17_protected
                        stretch_backend = "aspiration_protected"
            except Exception as _tr17_exc:
                audio_realism.bump("round17_hook_fallbacks")
                audio_realism.warn(
                    "Round-17 aspiration-protected stretch failed "
                    f"({type(_tr17_exc).__name__}: {_tr17_exc}); "
                    "keeping the base stretch."
                )
            # Round-14 punctuation pause pacing (additive, gated): keep a
            # natural 90-180 ms low-energy breathing gap inside multi-clause
            # lines instead of a collapsed breathless run-on (grows only).
            try:
                from config import (
                    ENABLE_PUNCTUATION_PAUSE_PACING as _tr14_pace_on,
                )
                if _tr14_pace_on:
                    from acoustic_mastery import (
                        ensure_breath_gap as _tr14_gap,
                        has_internal_pause_punctuation as _tr14_punct,
                    )
                    _tr14_line_text = str(
                        item.get("translation") or item.get("text") or ""
                    )
                    if _tr14_punct(_tr14_line_text):
                        _tr14_gapped = _tr14_gap(audio, sample_rate)
                        if getattr(_tr14_gapped, "size", 0) > getattr(
                            audio, "size", 0
                        ):
                            audio = _tr14_gapped
            except Exception as _tr14_exc:
                audio_realism.bump("round14_hook_fallbacks")
                audio_realism.warn(
                    f"Round-14 punctuation breath gap hook fallback "
                    f"({type(_tr14_exc).__name__}: {_tr14_exc})."
                )
            # Round-19 engines 4 + 2 + 3 (additive, gated): mirror the
            # actor's intra-line pacing curve (>= 2.2 s multi-clause lines),
            # lift the dramatic focus word (+5 % pitch / +7 % vowel sustain)
            # and settle reflective endings with terminal glottal decay
            # (-6 % droop, +1.2 dB chest warmth, 32 ms fade).
            try:
                from config import (
                    ENABLE_FOCUS_WORD_EMPHASIS as _tr19_focus_on,
                    ENABLE_INTRA_LINE_TEMPO_CURVE as _tr19_tempo_on,
                    ENABLE_TERMINAL_GLOTTAL_DECAY as _tr19_glottal_on,
                )

                if _tr19_tempo_on and float(slot) >= 2.2 and _tr19_tempo_map:
                    _tr19_ratio = None
                    for _tr19_tm in _tr19_tempo_map:
                        try:
                            if (
                                float(_tr19_tm.get("start", -1.0)) <= float(start_time)
                                and float(_tr19_tm.get("end", -1.0)) >= float(end_time)
                            ):
                                _tr19_ratio = float(
                                    _tr19_tm.get("onset_vs_tail_rate_ratio", 1.0)
                                )
                                break
                        except Exception:
                            continue
                    if _tr19_ratio is not None and abs(_tr19_ratio - 1.0) >= 0.08:
                        from dialogue_acting_realism import (
                            apply_intra_line_tempo_warp as _tr19_warp_fn,
                        )

                        _tr19_w = _tr19_warp_fn(
                            audio, sample_rate, _tr19_ratio, float(slot)
                        )
                        if getattr(_tr19_w, "shape", None) == getattr(
                            audio, "shape", None
                        ):
                            audio = _tr19_w
                            _tr19_applied["tempo"].append(index)
                if _tr19_focus_on and item.get("focus_word"):
                    from dialogue_acting_realism import (
                        apply_focus_word_emphasis as _tr19_focus_fn,
                    )

                    _tr19_f = _tr19_focus_fn(audio, sample_rate, True)
                    if getattr(_tr19_f, "shape", None) == getattr(audio, "shape", None):
                        audio = _tr19_f
                        _tr19_applied["focus"].append(index)
                if _tr19_glottal_on:
                    from dialogue_acting_realism import (
                        apply_terminal_glottal_decay as _tr19_decay_fn,
                        is_glottal_decay_eligible as _tr19_elig_fn,
                    )

                    _tr19_effort = ""
                    try:
                        for _tr19_er in _tr19_effort_map:
                            if (
                                float(_tr19_er.get("start", -1.0)) <= float(start_time)
                                and float(_tr19_er.get("end", -1.0)) >= float(end_time)
                            ):
                                _tr19_effort = str(_tr19_er.get("effort") or "")
                                break
                    except Exception:
                        _tr19_effort = ""
                    _tr19_text = str(
                        item.get("translation") or item.get("text") or ""
                    )
                    if _tr19_elig_fn(_tr19_text, _tr19_effort):
                        _tr19_d = _tr19_decay_fn(audio, sample_rate)
                        if getattr(_tr19_d, "shape", None) == getattr(
                            audio, "shape", None
                        ):
                            audio = _tr19_d
                            _tr19_applied["glottal"].append(index)
            except Exception as _tr19_exc:
                audio_realism.bump("round19_hook_fallbacks")
                audio_realism.warn(
                    f"Round-19 acting engines failed "
                    f"({type(_tr19_exc).__name__}: {_tr19_exc}); "
                    "keeping the base line audio."
                )
            # Round-20 engine 1 (additive, gated): backchannel reactions get
            # a -2.5 dB dialogue duck so the micro-turn sits UNDER the
            # monologue it reacts to (length and pitch unchanged).
            try:
                from config import ENABLE_BACKCHANNEL_REACTIONS as _tr20_bc7
                if _tr20_bc7 and item.get("backchannel_cue"):
                    from broadcast_polish_realism import (
                        backchannel_gain_factor as _tr20_bcg7,
                    )
                    _tr20_bcg = _tr20_bcg7()
                    audio = (
                        np.asarray(audio, dtype=np.float32) * np.float32(_tr20_bcg)
                    ).astype(np.float32)
                    audio_realism.record(
                        index,
                        round20_backchannel_gain_db=-2.5,
                    )
            except Exception as _tr20_bc7_exc:
                audio_realism.warn(
                    f"Round-20 backchannel dialogue gain failed "
                    f"({type(_tr20_bc7_exc).__name__}: {_tr20_bc7_exc}); "
                    "line keeps unity gain."
                )
            if len(audio) == 0:
                audio = np.zeros((max(1, int(slot * sample_rate)), 2), dtype=np.float32)
                stretch_backend = "empty_audio_silence"
            audio = _finite_audio(audio)
            audio = _fade_segment_boundaries(audio, sample_rate)
            # Stage 6 has already applied a guarded 80 Hz zero-phase high-pass
            # to every TTS line. Do not stack another Python HPF here: repeated
            # zero-phase filters would effectively create a steeper, thinner
            # vocal sound. Stage 9 applies a gentle 1-pole FFmpeg HPF only when
            # upstream HPF diagnostics show that no Python HPF was applied.
            highpass_status = {
                "applied": False,
                "reason": "stage6_upstream_guarded",
                "cutoff_hz": float(DIALOGUE_HIGHPASS_HZ),
                "stage": "stage6",
            }
            limited, limiter_status = soft_limit_audio(
                audio,
                ceiling=_DIALOGUE_PEAK_CEILING,
                knee=_DIALOGUE_LIMIT_KNEE,
                label=f"aligned_{index}",
            )
            audio = _finite_audio(np.asarray(limited, dtype=np.float32))
            if limiter_status.get("applied"):
                audio_realism.bump("peak_limited_clips")
            if str(limiter_status.get("reason", "")).startswith("limiter_exception"):
                audio_realism.bump("peak_limit_fallbacks")
            # Overrun ladder (spec sections 1.2/5.4): the tier is always recorded;
            # the tail-fit only runs when AHSAN_OVERRUN_LADDER is enabled. Tiers:
            # fits / T2_gap_borrow (overruns into free gap, no audio change) /
            # T4_pending_collision (legacy behavior when disabled) / T4a|T4b fitted.
            audio_span = len(audio) / sample_rate
            if audio_span > slot:
                try:
                    next_onset = float(video_duration)
                    if item_pos + 1 < len(sorted_items):
                        next_onset = float(
                            sorted_items[item_pos + 1].get("start", video_duration)
                        )
                except (TypeError, ValueError):
                    next_onset = float(video_duration)
                room_seconds = max(
                    0.0, next_onset - start_time - _MIN_DIALOGUE_GAP_MS / 1000.0
                )
                # Root fix: allow a spoken line to use the real free silence up
                # to the next speaker's onset instead of chopping it to
                # slot + _GAP_BORROW_CAP_SEC (which previously truncated 4-5s
                # clips down to ~0.68s).
                # Round-18 engine 6 (additive, gated): crosstalk tail guard -
                # when ENABLE_CROSSTALK_WEAVING will weave this line as an
                # interrupting overlap (<= 280 ms), require >= 60 ms of clear
                # inter-turn pause after the second speaker before the
                # OVERRUN_LADDER tail-fit, so fast 3-way arguments cannot
                # pile up.  Any problem -> True (base behavior preserved).
                _tr18_crosstalk_tail_ok = True
                try:
                    from config import (
                        ENABLE_CROSSTALK_WEAVING as _tr18_crosstalk7,
                        ENABLE_PHASE_COHERENT_DSP_FALLBACK as _tr18_phase7,
                    )

                    if _tr18_phase7 and _tr18_crosstalk7 and _tr13_overlaps:
                        from perceptual_realism import (
                            line_overlap_allowance_samples as _tr18_overlap_allow,
                        )
                        from runtime_stability_plus import (
                            clear_pause_remaining as _tr18_pause_fn,
                        )

                        _tr18_allow7 = _tr18_overlap_allow(
                            item, _tr13_overlaps, sample_rate
                        )
                        if _tr18_allow7:
                            _tr18_crosstalk_tail_ok = _tr18_pause_fn(
                                sorted_items, item_pos, end_time, video_duration
                            )
                except Exception:
                    _tr18_crosstalk_tail_ok = True
                if audio_span <= room_seconds:
                    overrun_tier = "T2_gap_borrow"
                elif _overrun_ladder_enabled() and _tr18_crosstalk_tail_ok:
                    audio, overrun_tier, overrun_truncated = _fit_overrun_tier(
                        audio, room_seconds, sample_rate
                    )
                    audio = _finite_audio(np.asarray(audio, dtype=np.float32))
                    if overrun_truncated:
                        audio_realism.bump("overrun_ladder_fitted")
                        print(
                            f"WARNING: Overrun ladder {overrun_tier} fitted subtitle "
                            f"{index + 1} ({audio_span:.2f}s > {room_seconds:.2f}s "
                            "budget; onset preserved).",
                            flush=True,
                        )
                elif not _tr18_crosstalk_tail_ok:
                    overrun_tier = "T4_crosstalk_pause_guard"
                    print(
                        "WARNING: Round-18 crosstalk tail guard skipped the "
                        f"overrun fit for subtitle {index + 1} (< 60 ms clear "
                        "pause after the second speaker); tier "
                        "T4_crosstalk_pause_guard recorded.",
                        flush=True,
                    )
                else:
                    overrun_tier = "T4_pending_collision"
            final_seconds = len(audio) / sample_rate
            clip_check = _stage7_audio_check(audio, f"aligned_{index}")
            audio_cleanup = {
                "stretch_backend": stretch_backend,
                "overrun_tier": overrun_tier,
                "overrun_truncated": overrun_truncated,
                "highpass_hz": float(DIALOGUE_HIGHPASS_HZ),
                "highpass_status": highpass_status,
                "limiter_status": limiter_status,
                "clip_check": clip_check,
                "clipped": bool(clip_check.get("clipped")),
                "silent": bool(clip_check.get("silent")),
                "fallback_used": bool(
                    str(limiter_status.get("reason", "")).startswith("limiter_exception")
                ),
            }
            audio_realism.record_audio(
                "stage7_cleanup",
                index=index,
                label=f"aligned_{index}",
                status="ok" if not audio_cleanup["fallback_used"] else "fallback",
                voice_cloning=False,
                **audio_cleanup,
            )
            requested_start = max(0, int(round(start_time * TTS_SAMPLE_RATE)))
            # Round-15 engine 9 (additive, gated): snap the requested line
            # start onto the video frame grid so placement cannot drift
            # against picture (Stage 9 performs the master sample lock).
            try:
                from config import ENABLE_FRAME_PTS_DRIFT_LOCK as _tr15_pts_on
                if _tr15_pts_on:
                    from stage2_9_theatrical_plus import (
                        probe_frame_rate as _tr15_fps_fn,
                        quantize_to_frame as _tr15_qtf,
                    )
                    _tr15_fps = _tr15_fps_fn()
                    if _tr15_fps:
                        requested_start = max(
                            0,
                            int(
                                round(
                                    _tr15_qtf(
                                        requested_start / TTS_SAMPLE_RATE,
                                        _tr15_fps,
                                    )
                                    * TTS_SAMPLE_RATE
                                )
                            ),
                        )
            except Exception as _tr15_exc:
                audio_realism.bump("round15_hook_fallbacks")
                audio_realism.warn(
                    f"Round-15 frame-PTS placement lock fallback "
                    f"({type(_tr15_exc).__name__}: {_tr15_exc})."
                )
            # Round-13 crosstalk weaving (additive, gated): permit up to 280 ms
            # of bounded interruption when Stage 3 confirmed a different-speaker
            # overlap on this line's window (0 = exact pre-Round-13 placement).
            _tr13_allow = 0
            try:
                from config import ENABLE_CROSSTALK_WEAVING as _tr13_crosstalk_on
                if _tr13_crosstalk_on and _tr13_overlaps:
                    from perceptual_realism import (
                        line_overlap_allowance_samples as _tr13_overlap_allow,
                    )
                    _tr13_allow = _tr13_overlap_allow(
                        item, _tr13_overlaps, sample_rate
                    )
            except Exception:
                _tr13_allow = 0
            _tr13_mix_prev = (
                max(0, int(previous_end) - int(_tr13_allow))
                if previous_end is not None
                else None
            )
            _tr13_mix_gap = 0 if _tr13_allow else minimum_gap_samples

            if center_in_slot:
                target_samples = int(round(slot * TTS_SAMPLE_RATE))
                requested_start += max(0, (target_samples - len(audio)) // 2)
            # Round-17 engine 2 (additive, gated): turn-taking reaction
            # momentum - snap rapid rebuttals into the previous turn's
            # 30-80 ms reaction window and protect heavy dramatic silences
            # (0.6-1.4 s) by raising the enforced inter-turn gap.
            try:
                from config import ENABLE_TURN_TAKING_MOMENTUM as _tr17_mom_on2
                if _tr17_mom_on2:
                    from stage2_9_actor_realism import (
                        load_turn_taking_rows as _tr17_tt_rows_fn,
                        momentum_for_start as _tr17_mom_fn,
                    )
                    _tr17_row = _tr17_mom_fn(_tr17_tt_rows_fn(), start_time)
                    if _tr17_row and _tr13_mix_prev is not None:
                        _tr17_kind = str(_tr17_row.get("kind") or "")
                        if _tr17_kind == "rapid":
                            _tr17_lo = _tr13_mix_prev + int(
                                round(0.030 * TTS_SAMPLE_RATE)
                            )
                            _tr17_hi = _tr13_mix_prev + int(
                                round(0.080 * TTS_SAMPLE_RATE)
                            )
                            requested_start = int(
                                min(max(requested_start, _tr17_lo), _tr17_hi)
                            )
                        elif _tr17_kind == "silence":
                            _tr17_gap_sec = min(
                                max(float(_tr17_row.get("gap_sec") or 0.6), 0.6),
                                1.4,
                            )
                            _tr17_min_gap = int(
                                round(_tr17_gap_sec * TTS_SAMPLE_RATE)
                            )
                            if _tr17_min_gap > _tr13_mix_gap:
                                _tr13_mix_gap = _tr17_min_gap
                        print(
                            "Round-17 turn-taking momentum: "
                            f"line {index + 1} {_tr17_kind} "
                            f"({float(_tr17_row.get('gap_sec') or 0.0):.3f} s).",
                            flush=True,
                        )
            except Exception as _tr17_exc:
                audio_realism.bump("round17_hook_fallbacks")
                audio_realism.warn(
                    "Round-17 turn-taking momentum failed "
                    f"({type(_tr17_exc).__name__}: {_tr17_exc}); "
                    "keeping the base placement."
                )
            # Round-19 engine 5 (additive, gated): close-up pre-speech
            # mouth-parting micro-transient - 22 ms band-limited soft impulse
            # at -45 dBFS, zero-crossing snapped, blended 40 ms before onset
            # when Stage 3 tagged a close-up (face_area_ratio > 0.18) after a
            # >= 1.0 s pause.  Skips any headroom that is not silent.
            try:
                from config import (
                    ENABLE_CLOSEUP_MOUTH_TRANSIENT as _tr19_mouth_on,
                )

                if _tr19_mouth_on and _tr19_perspective:
                    _tr19_closeup = False
                    for _tr19_pv in _tr19_perspective:
                        try:
                            if (
                                float(_tr19_pv.get("start", -1.0)) < float(end_time)
                                and float(_tr19_pv.get("end", -1.0))
                                > float(start_time)
                            ):
                                _tr19_face = _tr19_pv.get("face_area_ratio")
                                if (
                                    _tr19_face is not None
                                    and float(_tr19_face) > 0.18
                                ):
                                    _tr19_closeup = True
                                    break
                        except Exception:
                            continue
                    _tr19_pause = float("inf")
                    if item_pos > 0:
                        try:
                            _tr19_pause = float(start_time) - float(
                                sorted_items[item_pos - 1].get("end", 0.0) or 0.0
                            )
                        except Exception:
                            _tr19_pause = 0.0
                    if _tr19_closeup and _tr19_pause >= 1.0:
                        from dialogue_acting_realism import (
                            closeup_transient as _tr19_tr_fn,
                        )

                        _tr19_tr = _tr19_tr_fn(
                            TTS_SAMPLE_RATE, seed=1901 + int(index)
                        )
                        if _tr19_tr is not None and getattr(_tr19_tr, "size", 0):
                            _tr19_at = int(
                                round(
                                    (float(start_time) - 0.040 - 0.022)
                                    * TTS_SAMPLE_RATE
                                )
                            )
                            _tr19_at = max(
                                0, min(_tr19_at, timeline_length - _tr19_tr.size)
                            )
                            _tr19_region = timeline[
                                _tr19_at : _tr19_at + _tr19_tr.size
                            ]
                            if float(np.max(np.abs(_tr19_region))) < 1e-4:
                                _tr19_tr2 = np.asarray(_tr19_tr, dtype=np.float32)
                                if _tr19_tr2.ndim == 1:
                                    _tr19_tr2 = np.stack(
                                        [_tr19_tr2, _tr19_tr2], axis=1
                                    )
                                timeline[
                                    _tr19_at : _tr19_at + _tr19_tr2.shape[0]
                                ] += _tr19_tr2
                                _tr19_applied["transient"].append(index)
            except Exception as _tr19_tr_exc:
                audio_realism.bump("round19_hook_fallbacks")
                audio_realism.warn(
                    f"Round-19 close-up transient skipped "
                    f"({type(_tr19_tr_exc).__name__}: {_tr19_tr_exc})."
                )
            prior_end = previous_end
            start, end, _overlap_samples = _mix_dialogue_segment(
                timeline,
                audio,
                requested_start,
                _tr13_mix_prev,
                _tr13_mix_gap,
            )
            joint_records.append((start, end, audio[: max(0, end - start)], index))
        except Exception as exc:
            audio_realism.bump("per_line_exceptions")
            audio_realism.bump("stretch_fallbacks")
            audio_realism.warn(f"Stage 7 per-line fallback for subtitle {index + 1}: {type(exc).__name__}: {exc}")
            if _last_good_audio is not None and len(_last_good_audio) > 0:
                fallback_audio = _finite_audio(_last_good_audio)
                stretch_backend = "per_line_fallback_raw_preserved"
            else:
                fallback_audio = np.zeros((max(1, int(slot * TTS_SAMPLE_RATE)), 2), dtype=np.float32)
                stretch_backend = "per_line_fallback_silence"
            final_seconds = len(fallback_audio) / TTS_SAMPLE_RATE
            raw_seconds = raw_seconds or final_seconds
            rate = 1.0
            center_in_slot = False
            clause_alignment_report = None
            clip_check = _stage7_audio_check(fallback_audio, f"fallback_{index}")
            audio_cleanup = {
                "stretch_backend": stretch_backend,
                "highpass_hz": float(DIALOGUE_HIGHPASS_HZ),
                "highpass_status": {"applied": False, "reason": "per_line_fallback"},
                "limiter_status": {"applied": False, "reason": "per_line_fallback"},
                "clip_check": clip_check,
                "clipped": bool(clip_check.get("clipped")),
                "silent": bool(clip_check.get("silent")),
                "fallback_used": True,
            }
            audio_realism.record_audio(
                "stage7_cleanup",
                index=index,
                label=f"fallback_{index}",
                status="fallback",
                voice_cloning=False,
                **audio_cleanup,
            )
            requested_start = max(0, int(round(start_time * TTS_SAMPLE_RATE)))
            # Round-15 engine 9 (additive, gated): snap the requested line
            # start onto the video frame grid so placement cannot drift
            # against picture (Stage 9 performs the master sample lock).
            try:
                from config import ENABLE_FRAME_PTS_DRIFT_LOCK as _tr15_pts_on
                if _tr15_pts_on:
                    from stage2_9_theatrical_plus import (
                        probe_frame_rate as _tr15_fps_fn,
                        quantize_to_frame as _tr15_qtf,
                    )
                    _tr15_fps = _tr15_fps_fn()
                    if _tr15_fps:
                        requested_start = max(
                            0,
                            int(
                                round(
                                    _tr15_qtf(
                                        requested_start / TTS_SAMPLE_RATE,
                                        _tr15_fps,
                                    )
                                    * TTS_SAMPLE_RATE
                                )
                            ),
                        )
            except Exception as _tr15_exc:
                audio_realism.bump("round15_hook_fallbacks")
                audio_realism.warn(
                    f"Round-15 frame-PTS placement lock fallback "
                    f"({type(_tr15_exc).__name__}: {_tr15_exc})."
                )
            # Round-13 crosstalk weaving (additive, gated): permit up to 280 ms
            # of bounded interruption when Stage 3 confirmed a different-speaker
            # overlap on this line's window (0 = exact pre-Round-13 placement).
            _tr13_allow = 0
            try:
                from config import ENABLE_CROSSTALK_WEAVING as _tr13_crosstalk_on
                if _tr13_crosstalk_on and _tr13_overlaps:
                    from perceptual_realism import (
                        line_overlap_allowance_samples as _tr13_overlap_allow,
                    )
                    _tr13_allow = _tr13_overlap_allow(
                        item, _tr13_overlaps, sample_rate
                    )
            except Exception:
                _tr13_allow = 0
            _tr13_mix_prev = (
                max(0, int(previous_end) - int(_tr13_allow))
                if previous_end is not None
                else None
            )
            _tr13_mix_gap = 0 if _tr13_allow else minimum_gap_samples

            # Round-17 engine 2 (additive, gated): turn-taking reaction
            # momentum - snap rapid rebuttals into the previous turn's
            # 30-80 ms reaction window and protect heavy dramatic silences
            # (0.6-1.4 s) by raising the enforced inter-turn gap.
            try:
                from config import ENABLE_TURN_TAKING_MOMENTUM as _tr17_mom_on2
                if _tr17_mom_on2:
                    from stage2_9_actor_realism import (
                        load_turn_taking_rows as _tr17_tt_rows_fn,
                        momentum_for_start as _tr17_mom_fn,
                    )
                    _tr17_row = _tr17_mom_fn(_tr17_tt_rows_fn(), start_time)
                    if _tr17_row and _tr13_mix_prev is not None:
                        _tr17_kind = str(_tr17_row.get("kind") or "")
                        if _tr17_kind == "rapid":
                            _tr17_lo = _tr13_mix_prev + int(
                                round(0.030 * TTS_SAMPLE_RATE)
                            )
                            _tr17_hi = _tr13_mix_prev + int(
                                round(0.080 * TTS_SAMPLE_RATE)
                            )
                            requested_start = int(
                                min(max(requested_start, _tr17_lo), _tr17_hi)
                            )
                        elif _tr17_kind == "silence":
                            _tr17_gap_sec = min(
                                max(float(_tr17_row.get("gap_sec") or 0.6), 0.6),
                                1.4,
                            )
                            _tr17_min_gap = int(
                                round(_tr17_gap_sec * TTS_SAMPLE_RATE)
                            )
                            if _tr17_min_gap > _tr13_mix_gap:
                                _tr13_mix_gap = _tr17_min_gap
                        print(
                            "Round-17 turn-taking momentum: "
                            f"line {index + 1} {_tr17_kind} "
                            f"({float(_tr17_row.get('gap_sec') or 0.0):.3f} s).",
                            flush=True,
                        )
            except Exception as _tr17_exc:
                audio_realism.bump("round17_hook_fallbacks")
                audio_realism.warn(
                    "Round-17 turn-taking momentum failed "
                    f"({type(_tr17_exc).__name__}: {_tr17_exc}); "
                    "keeping the base placement."
                )
            prior_end = previous_end
            try:
                start, end, _overlap_samples = _mix_dialogue_segment(
                    timeline,
                    fallback_audio,
                    requested_start,
                    _tr13_mix_prev,
                    _tr13_mix_gap,
                )
            except Exception:
                start = min(timeline_length - 1, requested_start)
                end = min(timeline_length, start + len(fallback_audio))
                timeline[start:end] += fallback_audio[: max(0, end - start)]
            joint_records.append((start, end, fallback_audio[: max(0, end - start)], index))
        previous_end = end
        placed_start = start / TTS_SAMPLE_RATE
        placed_end = end / TTS_SAMPLE_RATE
        if start > requested_start:
            shifted_lines.append({
                "index": index,
                "delay_seconds": round((start - requested_start) / TTS_SAMPLE_RATE, 3),
            })
        scheduled_items.append({**item, "start": placed_start, "end": placed_end})
        durations.append({
            "index": index,
            "target_seconds": round(slot, 3),
            "raw_seconds": round(raw_seconds, 4),
            "rendered_seconds": round(final_seconds, 3),
            "rate": round(rate, 4),
            "effective_stretch_ratio": round(raw_seconds / final_seconds, 4) if final_seconds > 0 else None,
            "stretch_backend": stretch_backend,
            "centered_in_slot": center_in_slot,
            "overrun_tier": overrun_tier,
            "overrun_truncated": overrun_truncated,
            "placed_start_seconds": round(placed_start, 3),
            "placed_end_seconds": round(placed_end, 3),
            "preceding_gap_seconds": round(
                max(0, start - prior_end) / TTS_SAMPLE_RATE if prior_end is not None else 0.0,
                3,
            ),
            "clause_alignment": clause_alignment_report,
            "clip_check": clip_check,
            "audio_cleanup": audio_cleanup,
        })
        audio_realism.record(
            index,
            alignment_raw_seconds=round(raw_seconds, 4),
            final_seconds=round(final_seconds, 4),
            requested_stretch_rate=round(rate, 4),
            effective_stretch_ratio=round(raw_seconds / final_seconds, 4) if final_seconds > 0 else None,
            stretch_backend=stretch_backend,
            centered_in_slot=center_in_slot,
            alignment_clip_check=clip_check,
            audio_cleanup=audio_cleanup,
        )

    if not items or previous_end is None:
        audio_realism.bump("mix_fallbacks")
        audio_realism.warn(
            "No dialogue was placed on the dubbing timeline; continuing with a "
            "finite silent dialogue stem."
        )
        timeline = np.zeros_like(timeline, dtype=np.float32)
    if joint_records:
        joint_crossfaded, joint_count = _apply_joint_crossfades(timeline, joint_records)
        if joint_count:
            timeline = joint_crossfaded
    timeline_before = _stage7_audio_check(timeline, "stage7_timeline_before")
    timeline_limiter_status = {
        "applied": False,
        "reason": "timeline_limiter_skipped",
    }
    try:
        limited_timeline, timeline_limiter_status = soft_limit_audio(
            timeline,
            ceiling=_DIALOGUE_PEAK_CEILING,
            knee=_DIALOGUE_LIMIT_KNEE,
            label="stage7_timeline",
        )
        timeline = _finite_audio(np.asarray(limited_timeline, dtype=np.float32))
        if timeline_limiter_status.get("applied"):
            audio_realism.bump("peak_limited_clips")
        if str(timeline_limiter_status.get("reason", "")).startswith("limiter_exception"):
            audio_realism.bump("peak_limit_fallbacks")
            audio_realism.bump("audio_cleanup_fallbacks")
    except Exception as exc:
        audio_realism.bump("audio_cleanup_fallbacks")
        audio_realism.warn(
            f"Stage 7 timeline limiter failed; using finite hard-scaled timeline: "
            f"{type(exc).__name__}: {exc}"
        )
        timeline = _finite_audio(timeline)
        peak = float(np.max(np.abs(timeline))) if timeline.size else 0.0
        if peak > _DIALOGUE_PEAK_CEILING:
            timeline *= _DIALOGUE_PEAK_CEILING / peak
    timeline_after = _stage7_audio_check(timeline, "stage7_timeline_after")
    audio_realism.record_audio(
        "stage7_timeline",
        status="ok",
        before=timeline_before,
        after=timeline_after,
        limiter_status=timeline_limiter_status,
        clipped=bool(timeline_after.get("clipped")),
        silent=bool(timeline_after.get("silent")),
        voice_cloning=False,
    )
    _stage7_write_wav(output_path, timeline)
    # Buffer hygiene: the assembled float32 timeline is on disk now.
    del timeline
    # Round-19 (additive, gated): record which acting engines landed so
    # Stage 8 can complete nasal clarity / glottal decay without doubling.
    try:
        from config import (
            ENABLE_FOCUS_WORD_EMPHASIS as _s19a,
            ENABLE_INTRA_LINE_TEMPO_CURVE as _s19b,
            ENABLE_CLOSEUP_MOUTH_TRANSIENT as _s19c,
            ENABLE_TERMINAL_GLOTTAL_DECAY as _s19d,
        )

        if _s19a or _s19b or _s19c or _s19d:
            write_json(stage_dir / "round19_stage7_applied.json", _tr19_applied)
            print(
                "Round-19 stage7 acting engines: "
                f"focus={len(_tr19_applied['focus'])}, "
                f"glottal={len(_tr19_applied['glottal'])}, "
                f"tempo={len(_tr19_applied['tempo'])}, "
                f"transient={len(_tr19_applied['transient'])} line(s).",
                flush=True,
            )
    except Exception as _tr19_side_exc:
        audio_realism.warn(
            f"Round-19 stage7 sidecar write failed "
            f"({type(_tr19_side_exc).__name__}: {_tr19_side_exc})."
        )
    try:
        write_json(
            stage_dir / "alignment_report.json",
            {
                "lines": sorted(durations, key=lambda row: row["index"]),
                "line_count": len(items),
                "overlap_policy": {
                    "type": "serialize_with_minimum_silence_gap",
                    "minimum_gap_ms": _MIN_DIALOGUE_GAP_MS,
                    "boundary_fade_ms": _BOUNDARY_FADE_MS,
                    "shifted_lines": shifted_lines,
                },
                "stretch_bounds": {
                    "minimum": MIN_TTS_STRETCH,
                    "maximum": MAX_TTS_STRETCH,
                    "policy": "near_unity_skip_guarded_fallback_to_unstretched",
                },
                "audio_cleanup": {
                    "highpass_hz": float(DIALOGUE_HIGHPASS_HZ),
                    "policy": "stage6_tts_highpass_then_stage9_conditional_ffmpeg_highpass",
                    "peak_ceiling": _DIALOGUE_PEAK_CEILING,
                    "limiter": "soft_peak_limiter_with_finite_fallback",
                    "before": timeline_before,
                    "after": timeline_after,
                    "timeline_limiter_status": timeline_limiter_status,
                    "voice_cloning": False,
                },
            },
        )
    except Exception as exc:
        audio_realism.warn(
            f"Could not write alignment report: {type(exc).__name__}: {exc}"
        )
    try:
        write_srt(scheduled_items, stage_dir / "translated_dub.srt", translated=True)
    except Exception as exc:
        audio_realism.warn(f"Could not write aligned SRT: {type(exc).__name__}: {exc}")
    # Round-20 engines 1 + 6 (additive, gated): persist the exact final
    # placements (post overrun-ladder / 280 ms weave / plosive alignment /
    # frame-PTS quantization) into audio_realism_diagnostics.json, re-map the
    # SRT cues onto them via final_srt_stage, export placed backchannel
    # windows for Stage 9's fast duck release, and stamp the gain marker.
    try:
        from config import (
            ENABLE_BACKCHANNEL_REACTIONS as _tr20_bc7b,
            ENABLE_SUBTITLE_AUDIO_SYNC_GATE as _tr20_gate7,
        )
        if _tr20_bc7b or _tr20_gate7:
            import broadcast_polish_realism as _tr20_bp7
            if _tr20_gate7 and scheduled_items:
                _tr20_placed7 = _tr20_bp7.collect_placements(scheduled_items)
                for _tr20_key7, _tr20_row7 in _tr20_placed7.items():
                    try:
                        audio_realism.record(
                            int(_tr20_key7),
                            placed_start_sec=_tr20_row7.get("placed_start_sec"),
                            placed_end_sec=_tr20_row7.get("placed_end_sec"),
                            placement_source=(
                                "stage7_final_after_overrun_weave_plosive_framepts"
                            ),
                        )
                    except Exception:
                        continue
                try:
                    from final_srt_stage import (
                        remap_srt_to_placements as _tr20_remap7,
                    )
                    _tr20_remap_report7 = _tr20_remap7(
                        stage_dir / "translated_dub.srt"
                    )
                    print(
                        "Round-20 subtitle sync gate: SRT re-map "
                        f"{_tr20_remap_report7.get('status')} "
                        f"({_tr20_remap_report7.get('remapped', 0)} cue(s)).",
                        flush=True,
                    )
                except Exception as _tr20_rm7_exc:
                    audio_realism.warn(
                        f"Round-20 SRT re-map skipped "
                        f"({type(_tr20_rm7_exc).__name__}: {_tr20_rm7_exc}); "
                        "original cue timestamps kept."
                    )
            if _tr20_bc7b and scheduled_items:
                _tr20_windows7 = _tr20_bp7.backchannel_windows_from_items(
                    scheduled_items
                )
                if _tr20_windows7:
                    write_json(stage_dir / "backchannel_windows.json", _tr20_windows7)
                    write_json(
                        stage_dir / "round20_backchannel_gain.json",
                        {"applied": True, "count": len(_tr20_windows7)},
                    )
    except Exception as _tr20_s7_exc:
        audio_realism.warn(
            f"Round-20 broadcast polish persistence failed "
            f"({type(_tr20_s7_exc).__name__}: {_tr20_s7_exc}); diagnostics keep "
            "the base placement fields."
        )
    if len(durations) != len(items):
        audio_realism.warn(
            f"Only {len(durations)} of {len(items)} subtitle lines received aligned segments; "
            "continuing with available dialogue."
        )
    try:
        audio_realism.write_report(stage_dir.parent / "audio_realism_diagnostics.json")
    except Exception as exc:
        print(f"AUDIO_REALISM_WARNING: Could not write Stage 7 diagnostics: {exc}", flush=True)
    return output_path
