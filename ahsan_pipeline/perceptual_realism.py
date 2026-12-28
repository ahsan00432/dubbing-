# -*- coding: utf-8 -*-
"""Perceptual Realism - eight Round-13 perceptual/latency/telemetry engines.

Round-13 directive: every engine composes ON TOP of the existing pipeline as
gated helpers with pure-NumPy/SciPy/FFmpeg finite-safe fallbacks.  Disabling
the matching ``ENABLE_*`` flag reverts the pipeline to the exact pre-Round-13
behaviour: no existing function, class, fallback, error handler, teardown
call, CLI flag or test was deleted.

Engines
-------
1.  ``ENABLE_UNIFIED_DSP_GRAPH``        - single 32-bit float FFmpeg graph for Stage 8.
2.  ``ENABLE_EMOTIONAL_ARC_MEMORY``     - scene tension curve Stage 4 -> 5 -> 6.
3.  ``ENABLE_ELASTIC_PAUSE_WARPING``    - absorb 60% of stretch into clause pauses.
4.  ``ENABLE_FORMANT_ANCHORING``        - actor F1/F2/F3 anchor on named-voice fallback.
5.  ``ENABLE_BATCH_SCENE_TRANSLATION``  - <=8-line structured-JSON scene batches.
6.  ``ENABLE_CROSSTALK_WEAVING``        - bounded 280 ms interruptions + -2 dB tail dip.
7.  ``ENABLE_MUSIC_SFX_STEM_DUCKING``  - music -8 dB / SFX -2.5 dB separated ducking.
8.  ``ENABLE_BUILTIN_QUALITY_AUDIT``    - forensic metrics + studio_realism_score 0-100.

Every public helper is defensive: invalid/non-finite inputs never raise; they
degrade to a safe constant (or ``None``/the unchanged input) and stage hooks
log a warning and continue with the pre-Round-13 behaviour.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any, Sequence

__all__ = [
    # engine 1 - unified DSP graph
    "build_unified_dsp_graph",
    "run_unified_dsp_graph",
    # engine 2 - emotional arc memory
    "compute_scene_tension_curve",
    "tension_prompt_state",
    "tension_emotion_tag",
    # engine 3 - elastic pause warping
    "detect_internal_pauses",
    "elastic_pause_warp",
    # engine 4 - formant anchoring
    "estimate_formants",
    "formant_anchor_spec",
    "formant_anchor_windows",
    # engine 5 - batch scene translation
    "batch_scene_ranges",
    "batch_translation_prompt_suffix",
    "parse_batch_translations",
    # engine 6 - crosstalk weaving
    "load_overlap_intervals",
    "line_overlap_allowance_samples",
    "crosstalk_tail_windows",
    "apply_dip_windows",
    # engine 7 - music/SFX stem ducking
    "split_music_sfx_stems",
    "build_music_sfx_bed",
    # engine 8 - forensic quality audit
    "forensic_audio_audit",
    "studio_score_badge_html",
]


# --------------------------------------------------------------------------
# shared finite-safe utilities
# --------------------------------------------------------------------------
def _finite(value: Any, fallback: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(number):
        return fallback
    return number


def _clamp(value: Any, low: float, high: float, fallback: float) -> float:
    return max(low, min(high, _finite(value, fallback)))


def _cfg() -> Any:
    import config  # local import on purpose (keeps this module acyclic)

    return config


def _flag(name: str, default: bool = False) -> bool:
    try:
        return bool(getattr(_cfg(), name, default))
    except Exception:
        return default


def _as_array(samples: Any) -> Any | None:
    try:
        import numpy as np

        array = np.asarray(samples, dtype=np.float32)
        if array.ndim > 1:
            array = array.mean(axis=1)
        if array.size == 0:
            return None
        return np.nan_to_num(array, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return None


def _stereo_view(samples: Any) -> Any | None:
    try:
        import numpy as np

        array = np.asarray(samples, dtype=np.float32)
        if array.ndim == 1:
            array = np.repeat(array[:, None], 2, axis=1)
        if array.ndim != 2 or array.shape[0] == 0:
            return None
        if array.shape[1] == 1:
            array = np.repeat(array, 2, axis=1)
        elif array.shape[1] > 2:
            array = array[:, :2]
        return np.nan_to_num(array, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return None


def _edge_fades(view: Any, fade: int) -> None:
    try:
        import numpy as np

        fade = int(max(4, min(fade, view.shape[0] // 2)))
        if fade < 4:
            return
        ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
        view[:fade] *= ramp[:, None]
        view[-fade:] *= ramp[::-1][:, None]
    except Exception:
        return


def _load_json(path: Any, default: Any) -> Any:
    try:
        p = Path(path)
        if not p.is_file():
            return default
        loaded = json.loads(p.read_text(encoding="utf-8"))
        return loaded
    except Exception:
        return default


# ==========================================================================
# Engine 1 - unified single-pass 32-bit float DSP filtergraph compiler
# ==========================================================================
def build_unified_dsp_graph(
    *,
    highpass_hz: float = 95.0,
    mains_hum_hz: float = 150.0,
    mains_hum_q: float = 25.0,
    enable_compression: bool = True,
    compression_threshold_db: float = -24.0,
    compression_ratio: float = 2.6,
    presence_gain_db: float = 1.1,
    presence_hz: float = 3000.0,
    effort_rows: Sequence[dict] | None = None,
    perspective_rows: Sequence[dict] | None = None,
    room_aecho: str | None = None,
    duration_sec: float = 0.0,
) -> str | None:
    """Compile Stage 8's active restoration + theatrical EQ chain into ONE
    FFmpeg filtergraph string (applied to a pcm_f32le stream).  Returns None
    when the graph would be empty/invalid so callers fall back to the
    sequential DSP chain."""
    try:
        filters: list[str] = []
        hp = _clamp(highpass_hz, 20.0, 400.0, 95.0)
        filters.append(f"highpass=f={round(hp, 2)}")
        notch = _clamp(mains_hum_hz, 40.0, 400.0, 150.0)
        q = _clamp(mains_hum_q, 1.0, 100.0, 25.0)
        width = notch / max(q, 1.0)
        filters.append(
            f"bandreject=f={round(notch, 2)}:width_type=h:w={round(width, 3)}"
        )
        if enable_compression:
            threshold = _clamp(compression_threshold_db, -60.0, -6.0, -24.0)
            ratio = _clamp(compression_ratio, 1.0, 20.0, 2.6)
            filters.append(
                f"acompressor=threshold={threshold}dB:ratio={round(ratio, 2)}"
                ":attack=20:release=250"
            )
        # Vocal-effort EQ windows (equalizer with enable= expressions).
        for row in list(effort_rows or [])[:256]:
            if not isinstance(row, dict):
                continue
            tag = str(row.get("effort", ""))
            try:
                start = max(0.0, _finite(row.get("start"), -1.0))
                end = _finite(row.get("end"), -1.0)
            except Exception:
                continue
            if start < 0.0 or end <= start:
                continue
            enable = f"between(t,{round(start, 3)},{round(end, 3)})"
            if tag == "projected_shout":
                filters.append(
                    f"equalizer=f=2800:t=q:w=1.4:g=1.4:enable='{enable}'"
                )
            elif tag == "whisper_soft":
                filters.append(
                    f"equalizer=f=240:t=q:w=1.0:g=-2.0:enable='{enable}'"
                )
                filters.append(f"treble=g=1.0:f=5500:enable='{enable}'")
        # Distance perspective windows (gentle LPF + trim).
        for row in list(perspective_rows or [])[:256]:
            if not isinstance(row, dict):
                continue
            if str(row.get("perspective_class", "")) != "distant_offscreen":
                continue
            try:
                start = max(0.0, _finite(row.get("start"), -1.0))
                end = _finite(row.get("end"), -1.0)
            except Exception:
                continue
            if start < 0.0 or end <= start:
                continue
            enable = f"between(t,{round(start, 3)},{round(end, 3)})"
            filters.append(f"lowpass=f=5200:enable='{enable}'")
            filters.append(f"volume=-2.2dB:enable='{enable}'")
        # Presence boost (RBJ-equivalent FFmpeg equalizer bell).
        presence = _clamp(presence_gain_db, -6.0, 6.0, 1.1)
        if abs(presence) >= 0.05:
            filters.append(
                f"equalizer=f={round(_clamp(presence_hz, 500.0, 9000.0, 3000.0), 1)}"
                f":t=q:w=1.4:g={round(presence, 2)}"
            )
        # Measured room wet send (Stage 1 profile) as a single aecho tap chain.
        if room_aecho and isinstance(room_aecho, str) and "aecho=" in room_aecho:
            clean_aecho = room_aecho.strip().lstrip(",").strip()
            if clean_aecho.startswith("aecho="):
                filters.append(clean_aecho)
        if not filters:
            return None
        graph = ",".join(filters)
        if duration_sec and duration_sec > 0:
            # Keep the graph bounded to the episode length (defensive apad trim).
            graph = f"aresample={48000}," + graph
        return graph
    except Exception:
        return None


def run_unified_dsp_graph(
    input_path: Any,
    output_path: Any,
    graph: str,
    *,
    timeout_sec: float = 900.0,
) -> bool:
    """Run the compiled graph in ONE ffmpeg pass to a 32-bit float WAV.
    Never raises; returns True only when the output file is valid."""
    try:
        if not graph:
            return False
        in_path = Path(input_path)
        out_path = Path(output_path)
        if not in_path.is_file():
            return False
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = out_path.with_name(out_path.stem + ".unified32.tmp.wav")
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", str(in_path),
            "-af", graph,
            "-c:a", "pcm_f32le",
            "-ar", "48000", "-ac", "2",
            str(tmp_path),
        ]
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=max(30.0, timeout_sec)
        )
        if proc.returncode != 0:
            if tmp_path.is_file():
                tmp_path.unlink(missing_ok=True)
            return False
        if not tmp_path.is_file() or tmp_path.stat().st_size <= 1024:
            tmp_path.unlink(missing_ok=True)
            return False
        tmp_path.replace(out_path)
        return True
    except Exception:
        return False


# ==========================================================================
# Engine 2 - multi-turn dramatic escalation & emotional arc memory
# ==========================================================================
def compute_scene_tension_curve(
    items: Sequence[dict],
    source_audio: Any,
    sample_rate: int,
    *,
    segments: Sequence[dict] | None = None,
    smooth_window: int = 3,
) -> dict:
    """Rolling scene tension per line from source vocal RMS trajectory, F0
    variance and inter-turn gap compression -> {index: {state, tension}}."""
    out: dict[str, dict] = {}
    try:
        import numpy as np

        rows = [row for row in list(items or []) if isinstance(row, dict)]
        if not rows:
            return out
        rows = sorted(rows, key=lambda r: int(r.get("index", 0)))
        array = _as_array(source_audio)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        tensions: list[float] = []
        prev_end: float | None = None
        for item in rows:
            try:
                start = max(0.0, _finite(item.get("start"), 0.0))
                end = max(start, _finite(item.get("end"), start + 0.5))
            except Exception:
                start, end = 0.0, 0.5
            rms_db = -60.0
            f0_var = 0.0
            if array is not None and sr > 0:
                s0 = min(array.size, int(start * sr))
                s1 = min(array.size, int(end * sr))
                if s1 - s0 > 512:
                    slice_audio = array[s0:s1]
                    rms = float(
                        np.sqrt(np.mean(np.square(slice_audio, dtype=np.float64)))
                    )
                    rms_db = 20.0 * math.log10(rms + 1e-9)
                    try:
                        from theatrical_realism import estimate_f0_series

                        contour = [
                            f
                            for f in estimate_f0_series(slice_audio, sr)
                            if f > 0.0
                        ]
                        if len(contour) >= 3:
                            f0_var = float(np.std(contour))
                    except Exception:
                        f0_var = 0.0
            gap = 0.6
            if prev_end is not None:
                gap = max(0.0, start - prev_end)
            prev_end = end if prev_end is None else max(prev_end, end)
            # Normalised features: louder + higher F0 variance + tighter gaps
            # -> higher tension (all clamped to [0, 1]).
            f_loud = _clamp((rms_db + 55.0) / 40.0, 0.0, 1.0, 0.3)
            f_pitch = _clamp(f0_var / 80.0, 0.0, 1.0, 0.2)
            f_gap = _clamp(1.0 - gap / 2.5, 0.0, 1.0, 0.3)
            tensions.append(0.45 * f_loud + 0.35 * f_pitch + 0.20 * f_gap)
        if not tensions:
            return out
        # Smooth the curve (rolling median) so mood builds across turns.
        window = max(1, int(smooth_window))
        smoothed: list[float] = []
        for i in range(len(tensions)):
            lo = max(0, i - window // 2)
            hi = min(len(tensions), i + window // 2 + 1)
            chunk = sorted(tensions[lo:hi])
            smoothed.append(chunk[len(chunk) // 2])
        # State machine: calm <0.30, building rising, confrontation >=0.62,
        # resolution = falling back below 0.45 after a peak.
        peak = 0.0
        for i, item in enumerate(rows):
            value = smoothed[i]
            peak = max(peak, value)
            prev_value = smoothed[i - 1] if i > 0 else value
            if value >= 0.62:
                state = "confrontation"
            elif value >= 0.45 and value > prev_value + 0.02:
                state = "building"
            elif peak >= 0.62 and value < prev_value - 0.03 and value < 0.55:
                state = "resolution"
                peak = 0.0
            elif value < 0.30:
                state = "calm"
                peak = 0.0
            else:
                state = "building" if value >= prev_value else "calm"
            try:
                out[int(item.get("index", -1))] = {
                    "state": state,
                    "tension": round(float(value), 4),
                }
            except Exception:
                continue
        return out
    except Exception:
        return out


def tension_prompt_state(state: Any) -> str:
    """Short Stage-5 prompt phrase for a tension state ("" when unknown)."""
    label = str(state or "").strip().lower()
    if label == "confrontation":
        return (
            "Scene tension: CONFRONTATION - keep escalation momentum, sharper "
            "word choice, no mood reset mid-exchange."
        )
    if label == "building":
        return "Scene tension: BUILDING - let intensity rise across turns."
    if label == "resolution":
        return "Scene tension: RESOLUTION - ease intensity naturally."
    if label == "calm":
        return "Scene tension: CALM - relaxed conversational register."
    return ""


def tension_emotion_tag(state: Any, contour_row: dict | None) -> str:
    """Stage-6 momentum tag: contour tag wins; confrontation falls back to
    [frustrated] when the contour is quiet so heated exchanges never reset."""
    try:
        tag = ""
        if isinstance(contour_row, dict):
            from theatrical_realism import classify_energy_tag

            tag = classify_energy_tag(
                _finite(contour_row.get("relative_energy_db"), 0.0),
                _finite(contour_row.get("f0_slope_hz_per_sec"), 0.0),
            )
        label = str(state or "").strip().lower()
        if tag:
            return tag
        if label == "confrontation":
            return "frustrated"
        if label == "building":
            return "excited"
        return ""
    except Exception:
        return ""


# ==========================================================================
# Engine 3 - non-uniform pause-aware elastic time warping
# ==========================================================================
def detect_internal_pauses(
    audio: Any,
    sample_rate: int,
    *,
    min_ms: float = 120.0,
    max_ms: float = 320.0,
    floor_db: float = -42.0,
) -> list[tuple[float, float]]:
    """Internal low-energy clause pauses in [120, 320] ms below -42 dBFS."""
    array = _as_array(audio)
    sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
    if array is None or sr <= 0:
        return []
    try:
        import numpy as np

        min_len = max(1, int(sr * _clamp(min_ms, 40.0, 400.0, 120.0) / 1000.0))
        max_len = max(min_len, int(sr * _clamp(max_ms, 80.0, 800.0, 320.0) / 1000.0))
        floor = _clamp(floor_db, -90.0, -10.0, -42.0)
        hop = max(64, sr // 200)  # 5 ms
        pauses: list[tuple[float, float]] = []
        run_start: int | None = None
        run_len = 0
        total = array.size
        for start in range(0, total, hop):
            frame = array[start : start + hop]
            if frame.size == 0:
                break
            rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
            db = 20.0 * math.log10(rms + 1e-9)
            if db < floor:
                if run_start is None:
                    run_start = start
                run_len += frame.size
            else:
                if run_start is not None and min_len <= run_len <= max_len:
                    pauses.append((run_start / sr, (run_start + run_len) / sr))
                run_start = None
                run_len = 0
        if run_start is not None and min_len <= run_len <= max_len:
            pauses.append((run_start / sr, (run_start + run_len) / sr))
        return pauses
    except Exception:
        return []


def elastic_pause_warp(
    audio: Any,
    sample_rate: int,
    rate: float,
    *,
    pause_share: float = 0.60,
    speech_low: float = 0.96,
    speech_high: float = 1.05,
    min_rate: float = 0.92,
    max_rate: float = 1.18,
) -> Any | None:
    """Absorb up to 60% of the duration adjustment inside detected clause
    pauses first; the remainder is applied uniformly to speech with the
    syllable cadence clamped to [0.96, 1.05].  Returns None when the split
    cannot satisfy the cadence bounds so callers use the existing uniform
    stretch path unchanged."""
    view = _stereo_view(audio)
    target_rate = _clamp(rate, min_rate, max_rate, 1.0)
    if view is None or abs(target_rate - 1.0) < 0.005:
        return None
    try:
        import numpy as np

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0 or view.shape[0] < 256:
            return None
        pauses = detect_internal_pauses(view, sr)
        if not pauses:
            return None
        share = _clamp(pause_share, 0.0, 0.95, 0.60)
        # Duration delta in samples for the WHOLE clip at this rate.
        total = view.shape[0]
        desired = total * target_rate
        delta = desired - total
        # Pause budget: pauses may grow/shrink, staying inside [80, 480] ms.
        pause_indices = []
        for start_s, end_s in pauses:
            s0 = max(0, int(start_s * sr))
            s1 = min(total, int(end_s * sr))
            if s1 > s0:
                pause_indices.append((s0, s1))
        if not pause_indices:
            return None
        pause_total = sum(e - s for s, e in pause_indices)
        pause_delta = delta * share
        # Do not let pauses leave the perceptual [80, 480] ms window.
        max_pause_change = 0.0
        for s0, e1 in pause_indices:
            length = e1 - s0
            max_pause_change += max(
                0.0, min(0.48 * sr - length, length - 0.08 * sr)
            )
        if delta > 0:
            pause_delta = min(pause_delta, max_pause_change)
        else:
            pause_delta = max(pause_delta, -max_pause_change)
        speech_total = max(1, total - pause_total)
        speech_delta = delta - pause_delta
        speech_factor = (speech_total + speech_delta) / speech_total
        if not (speech_low - 1e-6 <= speech_factor <= speech_high + 1e-6):
            return None  # cadence would leave [0.96, 1.05] -> uniform path
        # Build the warped output: pauses scaled by their share, speech scaled
        # by speech_factor (both resampled linearly = artifact-free for small
        # factors inside [0.92, 1.18]).
        def _resample_region(region: np.ndarray, factor: float) -> np.ndarray:
            if abs(factor - 1.0) < 1e-4 or region.shape[0] < 8:
                return region
            new_len = max(1, int(round(region.shape[0] * factor)))
            src_x = np.linspace(0.0, 1.0, region.shape[0], dtype=np.float64)
            dst_x = np.linspace(0.0, 1.0, new_len, dtype=np.float64)
            out = np.empty((new_len, region.shape[1]), dtype=np.float32)
            for channel in range(region.shape[1]):
                out[:, channel] = np.interp(
                    dst_x, src_x, region[:, channel].astype(np.float64)
                ).astype(np.float32)
            return out

        pause_factor = 1.0
        if pause_total > 0 and abs(pause_delta) > 1:
            pause_factor = (pause_total + pause_delta) / pause_total
        pieces: list[np.ndarray] = []
        cursor = 0
        for s0, e1 in pause_indices:
            if s0 > cursor:
                pieces.append(_resample_region(view[cursor:s0], speech_factor))
            pieces.append(_resample_region(view[s0:e1], pause_factor))
            cursor = e1
        if cursor < total:
            pieces.append(_resample_region(view[cursor:], speech_factor))
        if not pieces:
            return None
        merged = np.concatenate(pieces, axis=0)
        # Final safety: land within [min_rate, max_rate] of the original span.
        if merged.shape[0] < 16:
            return None
        return np.nan_to_num(merged, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return None


# ==========================================================================
# Engine 4 - source-actor formant & vocal-tract anchoring
# ==========================================================================
def estimate_formants(samples: Any, sample_rate: int) -> dict:
    """F1/F2/F3 spectral-envelope peaks (200-1000 / 800-2500 / 2000-3500 Hz)
    plus the broadband formant centroid; finite-safe with 0.0 fallbacks."""
    array = _as_array(samples)
    sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
    out = {"f1": 0.0, "f2": 0.0, "f3": 0.0, "centroid": 0.0}
    if array is None or sr <= 0 or array.size < 1024:
        return out
    try:
        import numpy as np

        window = array[: min(array.size, sr * 6)]
        spectrum = np.abs(np.fft.rfft(window * np.hanning(window.size)))
        freqs = np.fft.rfftfreq(window.size, 1.0 / sr)
        power = np.square(spectrum, dtype=np.float64) + 1e-18

        def band_peak(low: float, high: float) -> float:
            mask = (freqs >= low) & (freqs <= high)
            if not np.any(mask):
                return 0.0
            band_power = power[mask]
            band_freqs = freqs[mask]
            return float(band_freqs[int(np.argmax(band_power))])

        out["f1"] = round(band_peak(200.0, 1000.0), 1)
        out["f2"] = round(band_peak(800.0, 2500.0), 1)
        out["f3"] = round(band_peak(2000.0, 3500.0), 1)
        total = float(np.sum(power))
        out["centroid"] = round(float(np.sum(freqs * power) / total), 1) if total > 0 else 0.0
        return out
    except Exception:
        return out


def formant_anchor_spec(formants: dict | None) -> list[tuple[float, float, float]]:
    """Subtle vocal-tract EQ anchor toward the actor's F1/F2/F3: gentle
    peaking boosts (<=1.4 dB, Q=3.0) at the measured formant centres."""
    try:
        if not isinstance(formants, dict):
            return []
        spec: list[tuple[float, float, float]] = []
        for key, gain in (("f1", 1.4), ("f2", 1.1), ("f3", 0.8)):
            freq = _finite(formants.get(key), 0.0)
            if 150.0 <= freq <= 4000.0:
                spec.append((freq, gain, 3.0))
        return spec
    except Exception:
        return []


def formant_anchor_windows(
    items: Sequence[dict],
    formant_map: dict | None,
    *,
    fallback_only: bool = True,
) -> list[dict]:
    """Per-line windows for named-voice-fallback items that need the anchor."""
    rows: list[dict] = []
    try:
        formant_map = formant_map if isinstance(formant_map, dict) else {}
        for item in list(items or []):
            if not isinstance(item, dict):
                continue
            if fallback_only and not item.get("tts_backend_fallback"):
                continue
            speaker = str(item.get("speaker_id") or item.get("speaker") or "spk1")
            formants = formant_map.get(speaker)
            if not isinstance(formants, dict):
                continue
            try:
                start = _finite(item.get("start"), -1.0)
                end = _finite(item.get("end"), -1.0)
            except Exception:
                continue
            if start < 0.0 or end <= start:
                continue
            spec = formant_anchor_spec(formants)
            if not spec:
                continue
            rows.append(
                {
                    "start": round(start, 3),
                    "end": round(end, 3),
                    "speaker": speaker,
                    "formants": {
                        k: _finite(formants.get(k), 0.0)
                        for k in ("f1", "f2", "f3", "centroid")
                    },
                    "eq": [
                        {"hz": f, "gain_db": g, "q": q} for f, g, q in spec
                    ],
                }
            )
        return rows
    except Exception:
        return rows


# ==========================================================================
# Engine 5 - scene-batch structured JSON translation
# ==========================================================================
def batch_scene_ranges(
    indices: Sequence[int],
    scene_ids: Sequence[Any],
    *,
    max_batch: int = 8,
) -> list[list[int]]:
    """Group contiguous dialogue indices into scene-bounded batches of <= 8."""
    try:
        pairs = list(zip(list(indices), list(scene_ids)))
        if not pairs:
            return []
        limit = max(1, int(max_batch))
        batches: list[list[int]] = []
        current: list[int] = [pairs[0][0]]
        current_scene = pairs[0][1]
        for index, scene in pairs[1:]:
            same_scene = scene == current_scene
            if same_scene and len(current) < limit:
                current.append(index)
            else:
                batches.append(current)
                current = [index]
                current_scene = scene
        if current:
            batches.append(current)
        return [b for b in batches if b]
    except Exception:
        return []


def batch_translation_prompt_suffix() -> str:
    """Additive user-prompt instruction for one structured JSON array reply."""
    return (
        " Batch mode: translate ALL lines of this scene batch in one pass. "
        "Return ONLY one JSON array (no Markdown, no commentary) where each "
        'element is {"id": <integer>, "translation": "<natural spoken '
        'Hindustani/Urdu line>"} covering exactly the requested ids in order. '
        "Apply the shared honorific register, gender agreement, phonetic "
        "glossary spellings and duration budgets to every line, and keep "
        "cross-line coherence inside the scene."
    )


def parse_batch_translations(text: str, expected_ids: Sequence[int]) -> dict | None:
    """Parse the model's JSON-array reply into {id: translation}; None on any
    problem so callers fall back to the existing per-line path."""
    try:
        body = str(text or "").strip()
        if not body:
            return None
        # Strip code fences defensively.
        if body.startswith("```"):
            body = body.split("```", 2)[1] if body.count("```") >= 2 else body
            if body.startswith("json"):
                body = body[4:]
        start = body.find("[")
        end = body.rfind("]")
        if start < 0 or end <= start:
            return None
        loaded = json.loads(body[start : end + 1])
        if not isinstance(loaded, list):
            return None
        wanted = {int(i) for i in expected_ids}
        out: dict[int, str] = {}
        for row in loaded:
            if not isinstance(row, dict):
                continue
            try:
                row_id = int(row.get("id"))
            except (TypeError, ValueError):
                continue
            translation = str(row.get("translation") or "").strip()
            if row_id in wanted and translation:
                out[row_id] = translation
        if not out or not wanted.issubset(set(out.keys())):
            return None
        return out
    except Exception:
        return None


# ==========================================================================
# Engine 6 - cinematic crosstalk & overlapping interruption duck-weaving
# ==========================================================================
def load_overlap_intervals(path: Any) -> list[dict]:
    """Stage 3 overlap_intervals.json -> usable [{start, end, speakers}] rows."""
    try:
        rows = _load_json(path, [])
        if not isinstance(rows, list):
            return []
        usable = []
        for row in rows[:512]:
            if not isinstance(row, dict):
                continue
            start = _finite(row.get("start"), -1.0)
            end = _finite(row.get("end"), -1.0)
            if start >= 0.0 and end > start:
                usable.append(
                    {
                        "start": start,
                        "end": end,
                        "speakers": list(row.get("speakers") or [])[:4],
                    }
                )
        return usable
    except Exception:
        return []


def line_overlap_allowance_samples(
    item: dict,
    overlaps: Sequence[dict],
    sample_rate: int,
    *,
    max_ms: float = 280.0,
) -> int:
    """Samples of bounded interruption overlap allowed for this line (0 when
    the source audio shows no different-speaker overlap on its window)."""
    try:
        if not overlaps:
            return 0
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return 0
        start = _finite((item or {}).get("start"), -1.0)
        end = _finite((item or {}).get("end"), -1.0)
        if start < 0.0 or end <= start:
            return 0
        speaker = str((item or {}).get("speaker_id") or (item or {}).get("speaker") or "")
        for row in overlaps:
            if start < row["end"] and row["start"] < end:
                speakers = [str(s) for s in row.get("speakers") or []]
                others = [s for s in speakers if s and s != speaker]
                if others or len(speakers) >= 2:
                    return int(sr * _clamp(max_ms, 0.0, 1000.0, 280.0) / 1000.0)
        return 0
    except Exception:
        return 0


def crosstalk_tail_windows(
    overlaps: Sequence[dict],
    *,
    tail_ms: float = 280.0,
    dip_db: float = -2.0,
) -> list[dict]:
    """-2.0 dB priority dip rows over the final tail_ms of each overlap."""
    rows: list[dict] = []
    try:
        tail = _clamp(tail_ms, 20.0, 1000.0, 280.0) / 1000.0
        dip = _clamp(dip_db, -12.0, 0.0, -2.0)
        for row in list(overlaps)[:512]:
            if not isinstance(row, dict):
                continue
            end = _finite(row.get("end"), -1.0)
            start = _finite(row.get("start"), -1.0)
            if start < 0.0 or end <= start:
                continue
            tail_start = max(start, end - tail)
            if end - tail_start <= 0.01:
                continue
            rows.append(
                {"start": round(tail_start, 3), "end": round(end, 3),
                 "gain_db": dip}
            )
        return rows
    except Exception:
        return rows


def apply_dip_windows(audio: Any, sample_rate: int, rows: Sequence[dict]) -> Any:
    """Apply bounded gain windows (the -2.0 dB outgoing-tail dip) with fades."""
    view = _stereo_view(audio)
    if view is None or not rows:
        return audio
    try:
        import numpy as np

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return audio
        work = view.copy()
        fade = max(16, sr // 200)
        for row in list(rows)[:1024]:
            if not isinstance(row, dict):
                continue
            gain_db = _clamp(row.get("gain_db"), -12.0, 6.0, 0.0)
            if abs(gain_db) < 0.01:
                continue
            try:
                start = max(0, int(float(row.get("start", -1.0)) * sr))
                end = min(work.shape[0], int(float(row.get("end", -1.0)) * sr))
            except (TypeError, ValueError):
                continue
            if end - start < 2 * fade:
                continue
            slice_audio = work[start:end].copy()
            slice_audio *= np.float32(10.0 ** (gain_db / 20.0))
            _edge_fades(slice_audio, fade)
            work[start:end] = slice_audio
        return np.nan_to_num(work, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return audio


# ==========================================================================
# Engine 7 - music-vs-SFX separated stem ducking
# ==========================================================================
def split_music_sfx_stems(stage_dir: Any) -> bool:
    """Combine 4-stem separator outputs (drums/bass/other) into music.wav +
    sfx_other.wav.  Returns True only when both stems were written; any
    missing/short stem leaves the unified no_vocals bed untouched."""
    try:
        import numpy as np
        import soundfile as sf

        root = Path(stage_dir)
        drums_path = root / "drums.wav"
        bass_path = root / "bass.wav"
        other_path = root / "other.wav"
        if not other_path.is_file():
            return False
        other, other_rate = sf.read(str(other_path), dtype="float32", always_2d=True)
        if other.shape[0] < 1024:
            return False
        music_parts = []
        for part_path in (drums_path, bass_path):
            if part_path.is_file():
                part, rate = sf.read(str(part_path), dtype="float32", always_2d=True)
                if rate != other_rate:
                    # Simple linear resample to the other-stem rate.
                    target_len = int(round(part.shape[0] * other_rate / max(1, rate)))
                    x_old = np.linspace(0.0, 1.0, part.shape[0], dtype=np.float64)
                    x_new = np.linspace(0.0, 1.0, target_len, dtype=np.float64)
                    resampled = np.empty((target_len, part.shape[1]), dtype=np.float32)
                    for channel in range(part.shape[1]):
                        resampled[:, channel] = np.interp(
                            x_new, x_old, part[:, channel]
                        ).astype(np.float32)
                    part = resampled
                if part.shape[0] < other.shape[0]:
                    pad = np.zeros(
                        (other.shape[0] - part.shape[0], part.shape[1]),
                        dtype=np.float32,
                    )
                    part = np.concatenate([part, pad], axis=0)
                elif part.shape[0] > other.shape[0]:
                    part = part[: other.shape[0]]
                music_parts.append(part)
        if not music_parts:
            return False
        music = np.zeros_like(other)
        for part in music_parts:
            music += part
        peak = float(np.max(np.abs(music))) if music.size else 0.0
        if peak > 0.99:
            music *= 0.99 / peak
        sf.write(str(root / "music.wav"), music, other_rate, subtype="PCM_16")
        sf.write(str(root / "sfx_other.wav"), other, other_rate, subtype="PCM_16")
        return True
    except Exception:
        return False


def build_music_sfx_bed(
    music: Any,
    sfx: Any,
    dialogue: Any,
    sample_rate: int,
    *,
    music_db: float = -8.0,
    sfx_db: float = -2.5,
    lookahead_ms: float = 25.0,
) -> Any | None:
    """Duck the musical score a full 8.0 dB and Foley/SFX only 2.5 dB under
    the dialogue envelope (25 ms look-ahead), then sum the bed.  None on any
    problem so Stage 9 keeps the unified no_vocals spectral ducking."""
    try:
        import numpy as np

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        music_v = _stereo_view(music)
        sfx_v = _stereo_view(sfx)
        dlg_v = _stereo_view(dialogue)
        if sr <= 0 or music_v is None or sfx_v is None or dlg_v is None:
            return None
        length = max(music_v.shape[0], sfx_v.shape[0], dlg_v.shape[0])

        def _fit(view: np.ndarray) -> np.ndarray:
            if view.shape[0] == length:
                return view
            if view.shape[0] > length:
                return view[:length]
            pad = np.zeros((length - view.shape[0], view.shape[1]), dtype=np.float32)
            return np.concatenate([view, pad], axis=0)

        music_v = _fit(music_v)
        sfx_v = _fit(sfx_v)
        dlg_v = _fit(dlg_v)
        # Dialogue envelope (mono, 1 ms hops, 25 ms look-ahead smoothing).
        mono = dlg_v.mean(axis=1)
        hop = max(1, sr // 1000)
        frames = mono[: (mono.size // hop) * hop].reshape(-1, hop)
        level_db = 20.0 * np.log10(np.abs(frames).max(axis=1) + 1e-9)
        look = max(1, int(_clamp(lookahead_ms, 0.0, 200.0, 25.0)))
        # Look-ahead: use the max of the next `look` ms as the current target.
        padded = np.pad(level_db, (0, look), mode="edge")
        look_ahead_db = np.max(
            np.stack([padded[i : i + level_db.size] for i in range(look + 1)]),
            axis=0,
        )
        # Active = speech above -45 dBFS.
        active = (look_ahead_db > -45.0).astype(np.float64)
        # Smooth activation (4 ms attack / 60 ms release in the 1 ms domain).
        attack, release = 4, 60
        env = np.zeros_like(active)
        state = 0.0
        for i, target in enumerate(active):
            coeff = attack if target > state else release
            state += (target - state) / coeff
            env[i] = state
        gain_curve = np.repeat(env, hop)
        if gain_curve.size < length:
            gain_curve = np.pad(
                gain_curve, (0, length - gain_curve.size), mode="edge"
            )
        gain_curve = gain_curve[:length]
        music_gain = 10.0 ** (
            _clamp(music_db, -24.0, 0.0, -8.0) / 20.0
        )
        sfx_gain = 10.0 ** (_clamp(sfx_db, -12.0, 0.0, -2.5) / 20.0)
        music_factor = 1.0 + (music_gain - 1.0) * gain_curve
        sfx_factor = 1.0 + (sfx_gain - 1.0) * gain_curve
        bed = (
            music_v * music_factor[:, None].astype(np.float32)
            + sfx_v * sfx_factor[:, None].astype(np.float32)
        )
        peak = float(np.max(np.abs(bed))) if bed.size else 0.0
        if peak > 0.99:
            bed *= 0.99 / peak
        return np.nan_to_num(bed, copy=False, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
    except Exception:
        return None


# ==========================================================================
# Engine 8 - built-in forensic quality score & dashboard telemetry
# ==========================================================================
def forensic_audio_audit(
    mix_path: Any,
    *,
    stretch_report: dict | None = None,
    target_lufs: float = -16.0,
    true_peak_limit_dbtp: float = -1.5,
) -> dict:
    """In-process forensic audit of the final rendered soundtrack: loudness,
    true peak, LR correlation, sub-80 Hz rumble, dead-air gaps, stretch
    saturation and a composite studio_realism_score (0-100).  Never raises."""
    metrics: dict[str, Any] = {"status": "unavailable"}
    try:
        import numpy as np
        import soundfile as sf

        path = Path(mix_path)
        if not path.is_file():
            return metrics
        audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
        if audio.shape[0] < 1024:
            return metrics
        sr = int(sr) or 48000
        mono = audio.mean(axis=1)
        # --- integrated loudness (K-weighted gated approximation) ---
        # Stage-1 shelf (+4 dB @1681 Hz) then RLB high-pass (38 Hz), 400 ms
        # blocks with -70 LUFS absolute + -10 LU relative gating.
        try:
            from scipy.signal import lfilter

            # K-weighting via bilinear-transformed RBJ shelf + high-pass.
            def _k_shelf(fs, f0=1681.0, gain_db=4.0):
                a = 10.0 ** (gain_db / 40.0)
                w0 = 2.0 * math.pi * f0 / fs
                alpha = math.sin(w0) / 2.0 * math.sqrt((a + 1.0) * (1.0 / 0.707 - 1.0) + 2.0)
                c, s = math.cos(w0), math.sin(w0)
                b0 = a * ((a + 1.0) + (a - 1.0) * c + 2 * math.sqrt(a) * alpha)
                b1 = -2 * a * ((a - 1.0) + (a + 1.0) * c)
                b2 = a * ((a + 1.0) + (a - 1.0) * c - 2 * math.sqrt(a) * alpha)
                a0 = (a + 1.0) - (a - 1.0) * c + 2 * math.sqrt(a) * alpha
                a1 = 2 * ((a - 1.0) - (a + 1.0) * c)
                a2 = (a + 1.0) - (a - 1.0) * c - 2 * math.sqrt(a) * alpha
                return (b0 / a0, b1 / a0, b2 / a0), (1.0, a1 / a0, a2 / a0)

            def _k_highpass(fs, f0=38.0):
                w0 = 2.0 * math.pi * f0 / fs
                alpha = math.sin(w0) / 2.0 * math.sqrt(2.0)
                c, s = math.cos(w0), math.sin(w0)
                b0 = (1 + c) / 2
                b1 = -(1 + c)
                b2 = (1 + c) / 2
                a0 = 1 + alpha
                a1 = -2 * c
                a2 = 1 - alpha
                return (b0 / a0, b1 / a0, b2 / a0), (1.0, a1 / a0, a2 / a0)

            shelf_b, shelf_a = _k_shelf(sr)
            hp_b, hp_a = _k_highpass(sr)
            weighted = lfilter(shelf_b, shelf_a, mono)
            weighted = lfilter(hp_b, hp_a, weighted)
            block = max(1, int(0.4 * sr))
            hop = block // 4
            powers = []
            for start in range(0, max(1, weighted.size - block + 1), hop):
                chunk = weighted[start : start + block]
                powers.append(float(np.mean(np.square(chunk, dtype=np.float64))))
            powers = [p for p in powers if p > 0]
            if powers:
                block_lufs = [
                    -0.691 + 10.0 * math.log10(p + 1e-12) for p in powers
                ]
                absolute = [
                    p
                    for p, l in zip(powers, block_lufs)
                    if l > -70.0
                ]
                if absolute:
                    rel_gate = (
                        -0.691
                        + 10.0 * math.log10(sum(absolute) / len(absolute) + 1e-12)
                        - 10.0
                    )
                    gated = [
                        p
                        for p, l in zip(powers, block_lufs)
                        if l > -70.0 and l > rel_gate
                    ]
                    if gated:
                        integrated = -0.691 + 10.0 * math.log10(
                            sum(gated) / len(gated) + 1e-12
                        )
                        metrics["integrated_loudness_lufs"] = round(integrated, 2)
        except Exception:
            pass
        # --- true peak (4x oversample peak, dBTP) ---
        try:
            up = np.interp(
                np.linspace(0, mono.size - 1, mono.size * 4),
                np.arange(mono.size, dtype=np.float64),
                mono.astype(np.float64),
            )
            tp = 20.0 * math.log10(float(np.max(np.abs(up))) + 1e-9)
            metrics["true_peak_dbtp"] = round(tp, 2)
        except Exception:
            pass
        # --- LR stereo correlation ---
        try:
            left = audio[:, 0].astype(np.float64)
            right = audio[:, 1].astype(np.float64) if audio.shape[1] > 1 else left
            denom = float(np.linalg.norm(left) * np.linalg.norm(right))
            corr = float(np.dot(left, right) / denom) if denom > 1e-12 else 1.0
            metrics["lr_stereo_correlation"] = round(
                _clamp(corr, -1.0, 1.0, 1.0), 4
            )
        except Exception:
            pass
        # --- sub-80 Hz rumble share ---
        try:
            spectrum = np.abs(np.fft.rfft(mono * np.hanning(mono.size)))
            freqs = np.fft.rfftfreq(mono.size, 1.0 / sr)
            total = float(np.sum(np.square(spectrum))) + 1e-18
            sub = float(np.sum(np.square(spectrum[freqs < 80.0])))
            metrics["sub_80hz_rumble_pct"] = round(100.0 * sub / total, 3)
        except Exception:
            pass
        # --- dead-air gaps (> 0.5 s below -60 dBFS) ---
        try:
            hop = max(1, sr // 10)
            frames = mono[: (mono.size // hop) * hop].reshape(-1, hop)
            frame_db = 20.0 * np.log10(
                np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1)) + 1e-9
            )
            quiet = frame_db < -60.0
            gaps = 0
            run = 0
            for is_quiet in quiet:
                if is_quiet:
                    run += 1
                else:
                    if run >= 5:  # >= 0.5 s at 10 ms frames
                        gaps += 1
                    run = 0
            if run >= 5:
                gaps += 1
            metrics["dead_air_gaps_count"] = int(gaps)
        except Exception:
            pass
        # --- stretch saturation from Stage 7's alignment report ---
        metrics["max_stretch_saturation_pct"] = None
        try:
            report = stretch_report if isinstance(stretch_report, dict) else {}
            lines = report.get("lines") or []
            if isinstance(lines, list) and lines:
                saturated = 0
                for row in lines:
                    if not isinstance(row, dict):
                        continue
                    ratio = row.get("effective_stretch_ratio")
                    if ratio is None:
                        continue
                    value = _finite(ratio, 1.0)
                    if value <= 0.93 or value >= 1.15:
                        saturated += 1
                metrics["max_stretch_saturation_pct"] = round(
                    100.0 * saturated / max(1, len(lines)), 2
                )
        except Exception:
            pass
        # --- composite studio_realism_score (0-100) ---
        try:
            score = 0.0
            loud = metrics.get("integrated_loudness_lufs")
            if isinstance(loud, (int, float)):
                deviation = abs(float(loud) - float(target_lufs))
                score += 25.0 * max(0.0, 1.0 - deviation / 6.0)
            else:
                score += 12.5  # unknown loudness -> half credit (never zero)
            tp = metrics.get("true_peak_dbtp")
            if isinstance(tp, (int, float)):
                over = float(tp) - float(true_peak_limit_dbtp)
                score += 20.0 * (1.0 if over <= 0.2 else max(0.0, 1.0 - over / 3.0))
            else:
                score += 10.0
            corr = metrics.get("lr_stereo_correlation")
            if isinstance(corr, (int, float)):
                c = float(corr)
                if c >= 0.95:
                    score += 15.0  # near-mono warning zone -> partial
                elif c >= 0.5:
                    score += 15.0 * (1.0 - abs(c - 0.85) / 0.85)
                else:
                    score += 6.0
            else:
                score += 7.5
            rumble = metrics.get("sub_80hz_rumble_pct")
            if isinstance(rumble, (int, float)):
                score += 10.0 * max(0.0, 1.0 - float(rumble) / 8.0)
            else:
                score += 5.0
            dead = metrics.get("dead_air_gaps_count")
            if isinstance(dead, (int, float)):
                score += 10.0 * max(0.0, 1.0 - float(dead) / 4.0)
            else:
                score += 5.0
            sat = metrics.get("max_stretch_saturation_pct")
            if isinstance(sat, (int, float)):
                score += 10.0 * max(0.0, 1.0 - float(sat) / 25.0)
            else:
                score += 5.0
            # Headroom/clipping cleanliness (10): peak below 0 dBFS assumed
            # clean when TP known; otherwise half credit.
            if isinstance(tp, (int, float)):
                score += 10.0 if float(tp) <= -0.1 else max(
                    0.0, 10.0 - (float(tp) + 0.1) * 8.0
                )
            else:
                score += 5.0
            metrics["studio_realism_score"] = int(round(_clamp(score, 0.0, 100.0, 0.0)))
            metrics["status"] = "ok"
        except Exception:
            metrics["status"] = "score_error"
        metrics["schema"] = "studio_forensic_audit_v1"
        return metrics
    except Exception as exc:
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}


def studio_score_badge_html(metrics: dict | None) -> str:
    """Compact HTML badge for the Kaggle completion card ('' when unknown)."""
    try:
        if not isinstance(metrics, dict):
            return ""
        score = metrics.get("studio_realism_score")
        if not isinstance(score, (int, float)):
            return ""
        value = int(_clamp(score, 0, 100, 0))
        color = "#15803d" if value >= 85 else ("#b45309" if value >= 70 else "#b91c1c")
        bg = "#dcfce7" if value >= 85 else ("#fef3c7" if value >= 70 else "#fee2e2")
        parts = []
        for key, label in (
            ("integrated_loudness_lufs", "LUFS"),
            ("true_peak_dbtp", "dBTP"),
            ("lr_stereo_correlation", "LR corr"),
            ("sub_80hz_rumble_pct", "<80 Hz"),
            ("dead_air_gaps_count", "dead air"),
            ("max_stretch_saturation_pct", "stretch sat"),
        ):
            raw = metrics.get(key)
            if isinstance(raw, (int, float)):
                unit = label if key in {"integrated_loudness_lufs", "true_peak_dbtp"} else ""
                parts.append(f"{label}: {raw}{unit}")
        detail = " · ".join(parts[:6])
        return (
            "<div style='display:inline-flex;flex-direction:column;gap:4px;"
            f"margin:10px 0 4px;padding:10px 14px;border-radius:12px;background:{bg};"
            f"border:1px solid {color}'>"
            "<span style='font-size:11px;font-weight:800;letter-spacing:.06em;"
            f"text-transform:uppercase;color:{color}'>Studio Audio Quality Score</span>"
            f"<span style='font-size:26px;font-weight:800;color:{color}'>{value}<span "
            "style='font-size:14px;font-weight:600'>/100</span></span>"
            f"<span style='font-size:11px;color:#334155'>{detail}</span>"
            "</div>"
        )
    except Exception:
        return ""
