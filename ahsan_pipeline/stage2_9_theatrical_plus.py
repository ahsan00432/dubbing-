"""Round-15 Stage 2-9 theatrical plus engines (10 additive, finite-safe).

Engines (each gated by its own ENABLE_* flag in config.py; OFF = exact
pre-Round-15 behaviour):

  1. detect_chant_singing           - Stage 2/9 melodic chanting/azan/naat
                                      preservation ranges (>=1.8 s voiced
                                      harmonic-stable spans).
  2. lip_motion_dominant            - Stage 3 mouth-aperture variance weighting
                                      for multi-face active-speaker selection.
  3. tag_inner_monologue            - Stage 3 -> 8 inner-monologue / off-camera
                                      VO tagging (rt60_proxy < 0.22 s AND zero
                                      visible talking faces).
  4. detect_occlusion / apply_occlusion_match
                                    - Stage 4/8 helmet/mask/door occlusion
                                      (>14 dB HF drop above 3.5 kHz) with the
                                      matching lowpass=3400 + 650 Hz +1.8 dB
                                      Stage-8 filter.
  5. cooccurrence_matrix / enforce_rival_contrast
                                    - Stage 4 rivalry co-scene voice contrast
                                      (>= 2 exchanges => >= 1.0 semitone apart).
  6. semantic_fidelity_check / restore_critical
                                    - Stage 5 back-translation plot-preservation
                                      gate (negations, entities, question intent)
                                      inside the [0.92, 1.18] stretch budget.
  7. detect_mixed_emotion / emotion_tag_for / apply_emotion_conditioning
                                    - Stage 4/6 tearful tremolo (5-9 Hz) and
                                      speaking-laugh AM (4-7 Hz) conditioning
                                      through MAYA2_EMOTION_TAG_ALLOWLIST.
  8. trim_trailing_warble           - Stage 6/7 final-250 ms vocoder tail trim
                                      (RMS < -42 dBFS + high ZCR variance) with
                                      a zero-crossing cut and 28 ms decay.
  9. probe_frame_rate / quantize_to_frame / exact_video_sample_count
                                    - Stage 7/9 frame-PTS drift lock (ffprobe
                                      r_frame_rate/avg_frame_rate; +/-1 ms).
 10. segment_scene_windows / build_adaptive_roomtone_bed
                                    - Stage 9 scene-local room-tone bed with
                                      150 ms crossfades at -49.0 dBFS.

Pure NumPy with stdlib/FFmpeg fallbacks on every function; nothing here ever
raises.  Stage 1 is never touched by this module.
"""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any

__all__ = [
    "detect_chant_singing",
    "load_chant_ranges",
    "lip_motion_energy",
    "lip_motion_dominant",
    "rt60_from_profile",
    "tag_inner_monologue",
    "detect_occlusion",
    "apply_occlusion_match",
    "occlusion_filter_spec",
    "apply_intimacy_filter",
    "ranges_to_envelope",
    "cooccurrence_matrix",
    "enforce_rival_contrast",
    "semantic_fidelity_check",
    "restore_critical",
    "detect_mixed_emotion",
    "emotion_tag_for",
    "apply_emotion_conditioning",
    "trim_trailing_warble",
    "resolve_input_video",
    "probe_frame_rate",
    "quantize_to_frame",
    "exact_video_sample_count",
    "segment_scene_windows",
    "build_adaptive_roomtone_bed",
]

# --------------------------------------------------------------------------
# Shared finite-safe helpers
# --------------------------------------------------------------------------

_NEGATIONS = {
    "hi": ("नहीं", "नहि", "मत", "बिना", "ना"),
    "ur": ("نہیں", "نہیں", "نہ", "مت", "بغیر", "نا"),
}
_QUESTION_MARKERS = {
    "hi": ("क्या", "?", "कब", "कहाँ", "क्यों", "कैसे", "कौन"),
    "ur": ("کیا", "?", "کب", "کہاں", "کیوں", "کیسے", "کون"),
}
_OCCLUSION_HF_HZ = 3500.0
_OCCLUSION_DROP_DB = 14.0
_INNER_MONOLOGUE_RT60_S = 0.22
_RIVAL_MIN_PITCH_SEP = 1.0
_WARBLE_WINDOW_S = 0.25
_WARBLE_RMS_FLOOR_DB = -42.0
_WARBLE_DECAY_S = 0.028
_CHANT_MIN_SPAN_S = 1.8
_ROOMTONE_CROSSFADE_S = 0.15


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    if math.isnan(out) or math.isinf(out):
        return float(default)
    return out


def _as_mono(audio: Any):
    try:
        import numpy as np

        view = np.asarray(audio, dtype=np.float32)
        if view.ndim == 2:
            view = view.mean(axis=1)
        elif view.ndim != 1:
            return None
        if view.size == 0:
            return view
        if not np.isfinite(view).all():
            view = np.nan_to_num(view, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return view
    except Exception:
        return None


def _frame_rms_db(frames) -> "Any":
    import numpy as np

    return 20.0 * np.log10(np.maximum(np.sqrt(np.mean(np.square(frames), axis=1)), 1e-8))


# --------------------------------------------------------------------------
# Engine 1 - melodic chanting / azan / naat preservation (Stage 2 + Stage 9)
# --------------------------------------------------------------------------

def detect_chant_singing(
    audio: Any,
    sample_rate: int,
    *,
    min_span_s: float = _CHANT_MIN_SPAN_S,
    hop_s: float = 0.04,
    min_harmonicity: float = 0.50,
    max_jitter: float = 0.05,
) -> dict:
    """Detect sustained harmonic (sung/recited) spans in a vocal stem.

    Returns {"status", "ranges": [{"start","end","score","preserve_original_chant"}],
    "count"}; empty ranges on any issue (never raises)."""
    out: dict = {"status": "unavailable", "ranges": [], "count": 0}
    try:
        import numpy as np

        mono = _as_mono(audio)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if mono is None or sr <= 0 or mono.size < int(sr * min_span_s):
            return out
        hop = max(1, int(round(hop_s * sr)))
        win = max(hop * 2, int(round(0.048 * sr)))
        n_frames = max(0, (mono.size - win) // hop + 1)
        if n_frames < 8:
            return out
        times = []
        f0s = []
        harms = []
        rms = []
        ac_max_lag = min(win - 1, int(sr / 60.0))  # 60..~1000 Hz search
        ac_min_lag = max(2, int(sr / 400.0))
        window = np.hanning(win).astype(np.float32)
        # Round-18 engine 4 (additive, gated): replace the static -52 dBFS
        # cutoff with episode percentiles (20th-pct noise floor, 75th-pct
        # active vocal RMS) so the gate tracks the episode's own dynamics.
        energy_gate = 10 ** (-52.0 / 20.0)
        try:
            from config import ENABLE_ADAPTIVE_AUDIO_THRESHOLDS as _tr18_ch_on

            if _tr18_ch_on:
                from runtime_stability_plus import (
                    adaptive_energy_gate,
                    episode_energy_calibration,
                )

                _tr18_cal = episode_energy_calibration(mono, sr)
                if _tr18_cal:
                    energy_gate = adaptive_energy_gate(_tr18_cal)
        except Exception:
            pass
        for i in range(n_frames):
            seg = mono[i * hop : i * hop + win] * window
            energy = float(np.sqrt(np.mean(np.square(seg, dtype=np.float64))))
            rms.append(energy)
            if energy < energy_gate:
                times.append((i * hop + win * 0.5) / sr)
                f0s.append(0.0)
                harms.append(0.0)
                continue
            spec = np.abs(np.fft.rfft(seg))
            freqs = np.fft.rfftfreq(win, 1.0 / sr)
            band = (freqs >= 70.0) & (freqs <= 400.0)
            total = float(spec.sum()) + 1e-12
            harmonic_mask = band.copy()
            if band.any():
                peak_idx = int(np.argmax(spec * band))
                f_peak = float(freqs[peak_idx])
                if f_peak > 0:
                    for k in range(1, 6):
                        f_h = f_peak * k
                        if f_h >= sr * 0.5:
                            break
                        sel = np.abs(freqs - f_h) <= max(6.0, 0.02 * f_h)
                        harmonic_mask |= sel
            harm_ratio = float(spec[harmonic_mask].sum() / total)
            # autocorrelation F0 + harmonicity on the same frame
            f0 = 0.0
            harm_ac = 0.0
            try:
                seg_z = seg - float(seg.mean())
                ac = np.correlate(seg_z, seg_z, mode="full")[win - 1 :]
                ac = ac / (ac[0] + 1e-12)
                if ac.size > ac_max_lag:
                    window_ac = ac[ac_min_lag:ac_max_lag]
                    peak = int(np.argmax(window_ac)) + ac_min_lag
                    harm_ac = float(max(0.0, window_ac.max()))
                    if harm_ac >= 0.35 and peak > 0:
                        f0 = sr / float(peak)
            except Exception:
                f0 = 0.0
            times.append((i * hop + win * 0.5) / sr)
            f0s.append(f0)
            harms.append(max(harm_ratio, harm_ac))
        rms_arr = np.asarray(rms, dtype=np.float64)
        f0_arr = np.asarray(f0s, dtype=np.float64)
        harm_arr = np.asarray(harms, dtype=np.float64)
        voiced = (f0_arr > 0.0) & (harm_arr >= min_harmonicity) & (
            rms_arr >= energy_gate
        )
        ranges = []
        i = 0
        n = int(voiced.size)
        while i < n:
            if not voiced[i]:
                i += 1
                continue
            j = i
            while j + 1 < n and voiced[j + 1]:
                j += 1
            span = (j - i + 1) * hop_s
            if span >= min_span_s and (j - i) >= 2:
                seg_f0 = f0_arr[i : j + 1]
                seg_f0 = seg_f0[seg_f0 > 0]
                if seg_f0.size >= 4:
                    median_f0 = float(np.median(seg_f0))
                    jitter = float(np.median(np.abs(np.diff(seg_f0))) / max(median_f0, 1.0))
                    mean_harm = float(np.mean(harm_arr[i : j + 1]))
                    score = round(
                        max(0.0, min(1.0, 0.6 * mean_harm + 0.4 * (1.0 - min(jitter / max(max_jitter, 1e-6), 1.0)))),
                        4,
                    )
                    if jitter <= max(max_jitter, 1e-6) and mean_harm >= min_harmonicity:
                        ranges.append(
                            {
                                "start": round(float(times[i]), 3),
                                "end": round(float(times[j]), 3),
                                "score": score,
                                "jitter": round(jitter, 5),
                                "harmonicity": round(mean_harm, 4),
                                "preserve_original_chant": True,
                            }
                        )
            i = j + 1
        # merge overlapping/adjacent spans (>=0.25 s gap)
        merged = []
        for row in sorted(ranges, key=lambda r: r["start"]):
            if merged and row["start"] - merged[-1]["end"] <= 0.25:
                prev = merged[-1]
                if row["end"] > prev["end"]:
                    prev["end"] = row["end"]
                prev["score"] = round(max(prev["score"], row["score"]), 4)
            else:
                merged.append(dict(row))
        out = {
            "status": "ok",
            "ranges": merged,
            "count": len(merged),
            "total_preserved_seconds": round(
                sum(r["end"] - r["start"] for r in merged), 3
            ),
        }
    except Exception as exc:
        out = {
            "status": "unavailable",
            "ranges": [],
            "count": 0,
            "reason": f"{type(exc).__name__}: {exc}",
        }
    return out


def load_chant_ranges(path: Any) -> list[dict]:
    """Read chant_preserve.json -> validated [{start,end}] seconds (never raises)."""
    try:
        p = Path(path)
        if not p.is_file():
            return []
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = data.get("ranges") if isinstance(data, dict) else data
        out = []
        for row in list(rows or []):
            if not isinstance(row, dict):
                continue
            start = _finite(row.get("start"), -1.0)
            end = _finite(row.get("end"), -1.0)
            if 0.0 <= start < end:
                out.append({"start": start, "end": end})
        return out
    except Exception:
        return []


# --------------------------------------------------------------------------
# Engine 2 - lip-motion mouth-aperture weighting (Stage 3 / visual pass)
# --------------------------------------------------------------------------

def lip_motion_energy(window_records: list, cluster_id: str) -> float:
    """Mouth-aperture variance energy for one face cluster in a cue window.

    Higher = the face is visibly talking; 0.0 on any issue (never raises)."""
    try:
        import numpy as np

        aspects = []
        for rec in list(window_records or []):
            if not isinstance(rec, dict):
                continue
            if cluster_id and (rec.get("cluster_id") or "") != cluster_id:
                continue
            try:
                from visual_diarization import _mouth_aspect

                a = _mouth_aspect(rec.get("landmarks"))
            except Exception:
                a = None
            if a is not None and _finite(a, -1.0) >= 0.0:
                aspects.append(_finite(a))
        if len(aspects) < 3:
            return 0.0
        arr = np.asarray(aspects, dtype=np.float64)
        spread = float(arr.std())
        open_frac = float(np.mean(arr > (float(arr.mean()) + 0.25 * spread + 1e-9)))
        return round(min(1.0, 4.0 * spread + 0.6 * open_frac), 4)
    except Exception:
        return 0.0


def lip_motion_dominant(
    window_records: list, current_dominant: str
) -> tuple[str, float, bool]:
    """Re-choose the dominant face cluster by lip-motion energy when several
    faces are on screen.  Returns (dominant, motion_energy, changed)."""
    try:
        clusters = sorted(
            {
                str(r.get("cluster_id") or "")
                for r in list(window_records or [])
                if isinstance(r, dict) and r.get("cluster_id")
            }
        )
        if len(clusters) < 2:
            return current_dominant, 0.0, False
        energies = {c: lip_motion_energy(window_records, c) for c in clusters}
        best = max(energies, key=lambda c: energies[c])
        best_e = float(energies[best])
        second = sorted(energies.values(), reverse=True)
        runner_up = float(second[1]) if len(second) > 1 else 0.0
        # only override when the motion evidence is clear (>=2x + absolute bar)
        if best != current_dominant and best_e >= 0.12 and best_e >= 2.0 * max(runner_up, 1e-6):
            return best, best_e, True
        return current_dominant, float(energies.get(current_dominant, 0.0)), False
    except Exception:
        return current_dominant, 0.0, False


# --------------------------------------------------------------------------
# Engine 3 - inner-monologue / off-camera VO intimacy tags (Stage 3 -> 8)
# --------------------------------------------------------------------------

def rt60_from_profile(profile: Any) -> float | None:
    """Extract an RT60-style seconds proxy from Stage-1's room_reverb_profile."""
    try:
        if not isinstance(profile, dict):
            return None
        for key in ("rt60_seconds", "rt60", "room_tail_sec", "decay_seconds", "rt60_proxy"):
            value = profile.get(key)
            if value in (None, ""):
                continue
            val = _finite(value, -1.0)
            if 0.0 < val < 12.0:
                return round(val, 4)
        return None
    except Exception:
        return None


def tag_inner_monologue(
    items: list,
    rt60_proxy: float | None,
    face_status_by_index: dict | None = None,
    *,
    rt60_threshold_s: float = _INNER_MONOLOGUE_RT60_S,
) -> dict:
    """Tag inner-monologue / off-camera VO lines (never raises).

    Requires BOTH conditions: source room decay below the threshold AND face
    evidence of zero visible talking faces for that line.  When face evidence
    is absent the line is recorded as an rt60-only candidate (not tagged)."""
    out = {"tags": {}, "rt60_proxy": rt60_proxy, "rt60_ok": False, "count": 0}
    try:
        rt_ok = (
            rt60_proxy is not None
            and _finite(rt60_proxy, -1.0) >= 0.0
            and _finite(rt60_proxy, 99.0) < rt60_threshold_s
        )
        out["rt60_ok"] = bool(rt_ok)
        face_map = face_status_by_index if isinstance(face_status_by_index, dict) else {}
        for position, item in enumerate(list(items or [])):
            if not isinstance(item, dict):
                continue
            try:
                index = int(item.get("index", position))
            except (TypeError, ValueError):
                index = position
            face = face_map.get(index) or face_map.get(str(index))
            zero_face = False
            if isinstance(face, dict):
                status = str(face.get("status") or "")
                active = bool(face.get("face_active", False))
                zero_face = (not active) or status in {"no_faces", "off_screen"}
            elif face is not None:
                zero_face = bool(face)
            candidate = {
                "rt60_proxy": rt60_proxy,
                "rt60_ok": bool(rt_ok),
                "face_evidence": bool(isinstance(face, dict) or face is not None),
                "zero_visible_faces": bool(zero_face),
                "inner_monologue_vo": bool(rt_ok and zero_face),
            }
            out["tags"][str(index)] = candidate
            if candidate["inner_monologue_vo"]:
                item["inner_monologue_vo"] = True
                out["count"] += 1
    except Exception:
        pass
    return out


# --------------------------------------------------------------------------
# Engine 4 - occlusion detection + matching Stage-8 filter (Stage 4 -> 8)
# --------------------------------------------------------------------------

def _band_energy_db(seg, sample_rate: int, low_hz: float, high_hz: float) -> float:
    import numpy as np

    mono = _as_mono(seg)
    if mono is None or mono.size < 256 or sample_rate <= 0:
        return -160.0
    spec = np.abs(np.fft.rfft(mono * np.hanning(mono.size).astype(np.float32)))
    freqs = np.fft.rfftfreq(mono.size, 1.0 / sample_rate)
    band = (freqs >= low_hz) & (freqs < high_hz)
    if not band.any():
        return -160.0
    return float(20.0 * np.log10(max(float(spec[band].mean()), 1e-9)))


def detect_occlusion(
    seg: Any,
    sample_rate: int,
    baseline_hf_db: float,
    *,
    lowmid_ref_db: float | None = None,
    hf_hz: float = _OCCLUSION_HF_HZ,
    drop_db: float = _OCCLUSION_DROP_DB,
) -> dict:
    """Helmet/mask/door occlusion: HF (>3.5 kHz) collapses >14 dB below the
    speaker baseline while low-mid energy stays normal.  Never raises."""
    out = {"occluded": False, "drop_db": 0.0, "hf_db": None}
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        base = _finite(baseline_hf_db, -999.0)
        if sr <= 0 or base <= -900.0:
            return out
        hf = _band_energy_db(seg, sr, hf_hz, min(sr * 0.45, 16000.0))
        lowmid = _band_energy_db(seg, sr, 120.0, 1500.0)
        drop = round(base - hf, 3)
        out["hf_db"] = round(hf, 3)
        out["drop_db"] = drop
        lowmid_ok = True
        if lowmid_ref_db is not None:
            lowmid_ref = _finite(lowmid_ref_db, -999.0)
            if lowmid_ref > -900.0:
                lowmid_ok = abs(lowmid - lowmid_ref) <= 8.0
        out["occluded"] = bool(drop >= drop_db and lowmid_ok)
    except Exception:
        return {"occluded": False, "drop_db": 0.0, "hf_db": None}
    return out


def occlusion_filter_spec() -> str:
    """FFmpeg filter string matching an occluded source vocal (finite-safe)."""
    return "lowpass=f=3400,equalizer=f=650:t=q:g=1.8"


def ranges_to_envelope(
    ranges: list, sample_count: int, sample_rate: int, *, ramp_s: float = 0.02
) -> Any:
    """Build a 0..1 float32 envelope (with ms ramps) from [{start,end}]
    seconds ranges.  Returns None on any issue (never raises)."""
    try:
        import numpy as np

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        n = int(sample_count)
        if sr <= 0 or n <= 0 or not ranges:
            return None
        env = np.zeros(n, dtype=np.float32)
        ramp = max(1, int(round(ramp_s * sr)))
        for row in list(ranges):
            if not isinstance(row, dict):
                continue
            a = int(max(0, _finite(row.get("start"), -1.0) * sr))
            b = int(min(n, _finite(row.get("end"), -1.0) * sr))
            if b <= a:
                continue
            env[a:b] = 1.0
            # raised ramps so the blend never clicks
            ra = min(ramp, (b - a) // 2)
            if ra > 1:
                ramp_in = np.linspace(0.0, 1.0, ra, dtype=np.float32)
                env[a : a + ra] = np.maximum(env[a : a + ra], ramp_in)
                env[b - ra : b] = np.maximum(env[b - ra : b], ramp_in[::-1])
        if not np.any(env):
            return None
        return env
    except Exception:
        return None


def apply_intimacy_filter(
    audio: Any, sample_rate: int, env: Any = None
) -> Any:
    """Warm close-mic intimacy for inner-monologue VO regions: +1.5 dB low
    shelf at 160 Hz and +0.8 dB high shelf at 6.0 kHz, blended by a 0..1
    envelope (None = apply globally).  Returns input on any issue."""
    try:
        import numpy as np

        work = np.asarray(audio, dtype=np.float32)
        if work.size == 0:
            return audio
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return audio
        x = work if work.ndim == 2 else work[:, None]

        def _shelf(sig: np.ndarray, freq: float, gain_db: float, high: bool) -> np.ndarray:
            a_gain = 10 ** (gain_db / 40.0)
            w0 = 2.0 * math.pi * freq / sr
            cos_w = math.cos(w0)
            sin_w = math.sin(w0)
            alpha = sin_w / 2.0 * math.sqrt((a_gain + 1.0 / a_gain) * (1.0 / 0.9 - 1.0) + 2.0)
            two_sqrt_a_alpha = 2.0 * math.sqrt(a_gain) * alpha
            if not high:  # low shelf
                b0 = a_gain * ((a_gain + 1.0) - (a_gain - 1.0) * cos_w + two_sqrt_a_alpha)
                b1 = 2.0 * a_gain * ((a_gain - 1.0) - (a_gain + 1.0) * cos_w)
                b2 = a_gain * ((a_gain + 1.0) - (a_gain - 1.0) * cos_w - two_sqrt_a_alpha)
                a0 = (a_gain + 1.0) + (a_gain - 1.0) * cos_w + two_sqrt_a_alpha
                a1 = -2.0 * ((a_gain - 1.0) + (a_gain + 1.0) * cos_w)
                a2 = (a_gain + 1.0) + (a_gain - 1.0) * cos_w - two_sqrt_a_alpha
            else:  # high shelf
                b0 = a_gain * ((a_gain + 1.0) + (a_gain - 1.0) * cos_w + two_sqrt_a_alpha)
                b1 = -2.0 * a_gain * ((a_gain - 1.0) + (a_gain + 1.0) * cos_w)
                b2 = a_gain * ((a_gain + 1.0) + (a_gain - 1.0) * cos_w - two_sqrt_a_alpha)
                a0 = (a_gain + 1.0) - (a_gain - 1.0) * cos_w + two_sqrt_a_alpha
                a1 = 2.0 * ((a_gain - 1.0) - (a_gain + 1.0) * cos_w)
                a2 = (a_gain + 1.0) - (a_gain - 1.0) * cos_w - two_sqrt_a_alpha
            b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
            a = np.array([a1 / a0, a2 / a0], dtype=np.float64)
            out = np.empty_like(sig)
            for ch in range(sig.shape[1]):
                x1 = x2 = y1 = y2 = 0.0
                col = sig[:, ch]
                ocol = out[:, ch]
                for i in range(sig.shape[0]):
                    xn = float(col[i])
                    yn = b[0] * xn + b[1] * x1 + b[2] * x2 - a[0] * y1 - a[1] * y2
                    x2, x1 = x1, xn
                    y2, y1 = y1, yn
                    ocol[i] = yn
            return out

        warm = _shelf(_shelf(x, 160.0, 1.5, high=False), 6000.0, 0.8, high=True)
        warm = warm.astype(np.float32)
        if env is None:
            return warm if work.ndim == 2 else warm[:, 0]
        env_arr = np.asarray(env, dtype=np.float32).reshape(-1)
        if env_arr.size != x.shape[0]:
            env_arr = np.resize(env_arr, x.shape[0])
        env_arr = np.clip(env_arr, 0.0, 1.0).reshape(-1, 1)
        blended = (x * (1.0 - env_arr) + warm * env_arr).astype(np.float32)
        return blended if work.ndim == 2 else blended[:, 0]
    except Exception:
        return audio


def apply_occlusion_match(
    audio: Any, sample_rate: int, env: Any = None
) -> Any:
    """Numpy occlusion match: 3400 Hz lowpass + 650 Hz / +1.8 dB chest
    resonance, blended by a 0..1 envelope (1.0 = fully occluded region).
    Returns the input unchanged on any issue (never raises)."""
    try:
        import numpy as np

        work = np.asarray(audio, dtype=np.float32)
        if work.size == 0:
            return audio
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return audio
        x = work if work.ndim == 2 else work[:, None]
        # --- 3400 Hz one-pole cascade lowpass (4 poles ~ 24 dB/oct) ---
        fc = 3400.0
        alpha = 1.0 - math.exp(-2.0 * math.pi * fc / sr)
        lp = np.empty_like(x)
        for ch in range(x.shape[1]):
            state = 0.0
            col = x[:, ch]
            out_col = lp[:, ch]
            for i in range(x.shape[0]):
                state += alpha * (col[i] - state)
                out_col[i] = state
        # --- 650 Hz peaking (+1.8 dB) RBJ biquad ---
        a0_gain = 10 ** (1.8 / 40.0)
        w0 = 2.0 * math.pi * 650.0 / sr
        alpha_q = math.sin(w0) / (2.0 * 1.1)
        b0 = 1.0 + alpha_q * a0_gain
        b1 = -2.0 * math.cos(w0)
        b2 = 1.0 - alpha_q * a0_gain
        a0 = 1.0 + alpha_q / a0_gain
        a1 = -2.0 * math.cos(w0)
        a2 = 1.0 - alpha_q / a0_gain
        b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
        a = np.array([a1 / a0, a2 / a0], dtype=np.float64)
        peaked = np.empty_like(lp)
        for ch in range(x.shape[1]):
            x1 = x2 = y1 = y2 = 0.0
            col = lp[:, ch]
            out_col = peaked[:, ch]
            for i in range(x.shape[0]):
                xn = float(col[i])
                yn = b[0] * xn + b[1] * x1 + b[2] * x2 - a[0] * y1 - a[1] * y2
                x2, x1 = x1, xn
                y2, y1 = y1, yn
                out_col[i] = yn
        matched = peaked.astype(np.float32)
        if env is None:
            return matched if work.ndim == 2 else matched[:, 0]
        env_arr = np.asarray(env, dtype=np.float32).reshape(-1)
        if env_arr.size != x.shape[0]:
            env_arr = np.resize(env_arr, x.shape[0])
        env_arr = np.clip(env_arr, 0.0, 1.0).reshape(-1, 1)
        blended = (x * (1.0 - env_arr) + matched * env_arr).astype(np.float32)
        return blended if work.ndim == 2 else blended[:, 0]
    except Exception:
        return audio


# --------------------------------------------------------------------------
# Engine 5 - rivalry co-scene acoustic contrast casting (Stage 4)
# --------------------------------------------------------------------------

def cooccurrence_matrix(
    items: list, *, exchange_gap_s: float = 10.0, min_exchanges: int = 2
) -> dict:
    """Count rapid speaker-to-speaker exchanges (same scene adjacency).

    Returns {"(a|b)": exchanges} for pairs with >= min_exchanges (never raises)."""
    out: dict = {}
    try:
        rows = []
        for item in list(items or []):
            if not isinstance(item, dict):
                continue
            spk = str(item.get("speaker_id") or item.get("speaker") or "").strip()
            if not spk:
                continue
            try:
                start = _finite(item.get("start"), -1.0)
                end = _finite(item.get("end"), -1.0)
            except Exception:
                continue
            if start >= 0 and end > start:
                rows.append((start, end, spk))
        rows.sort()
        counts: dict = {}
        for i in range(1, len(rows)):
            prev = rows[i - 1]
            cur = rows[i]
            if prev[2] == cur[2]:
                continue
            gap = cur[0] - prev[1]
            if -0.05 <= gap <= exchange_gap_s:
                key = "|".join(sorted((prev[2], cur[2])))
                counts[key] = counts.get(key, 0) + 1
        out = {k: v for k, v in counts.items() if v >= min_exchanges}
    except Exception:
        return {}
    return out


def enforce_rival_contrast(
    profiles: dict,
    exchanges: dict,
    *,
    min_pitch_sep: float = _RIVAL_MIN_PITCH_SEP,
    min_exchanges: int = 2,
) -> dict:
    """Guarantee >= min_pitch_sep semitones between rival characters who share
    >= min_exchanges dialogue exchanges in the same scene (named-voice
    fallback separation).  Mutates profiles in place; never raises."""
    report = {"rival_pairs": [], "adjusted": [], "status": "skipped"}
    try:
        if not isinstance(profiles, dict) or not exchanges:
            return report
        candidates = (-1.5, -0.8, 0.8, 1.5)
        for key, count in list(exchanges.items()):
            if int(count) < min_exchanges or "|" not in str(key):
                continue
            a, b = str(key).split("|", 1)
            pa = profiles.get(a)
            pb = profiles.get(b)
            if not isinstance(pa, dict) or not isinstance(pb, dict):
                continue
            report["rival_pairs"].append({"a": a, "b": b, "exchanges": int(count)})
            try:
                pitch_a = _finite(pa.get("pitch_shift_semitones"), 0.0)
                pitch_b = _finite(pb.get("pitch_shift_semitones"), 0.0)
            except Exception:
                continue
            if abs(pitch_a - pitch_b) >= min_pitch_sep:
                continue
            # move the second rival onto the candidate farthest from the first
            best = None
            best_dist = -1.0
            for cand in candidates:
                dist = abs(cand - pitch_a)
                if dist > best_dist:
                    best_dist = dist
                    best = cand
            if best is None:
                continue
            pb["pitch_shift_semitones"] = float(best)
            # distinct synthesis seeds guarantee named/timbre separation too
            try:
                if int(pa.get("tts_seed", 0)) == int(pb.get("tts_seed", 0)):
                    pb["tts_seed"] = int(pa.get("tts_seed", 0)) ^ 0x5A5A
            except Exception:
                pass
            report["adjusted"].append(
                {"speaker": b, "pitch_shift_semitones": float(best)}
            )
        report["status"] = "ok" if report["adjusted"] else "no_adjustment_needed"
    except Exception as exc:
        report = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
    return report


# --------------------------------------------------------------------------
# Engine 6 - semantic fidelity / plot-preservation gate (Stage 5)
# --------------------------------------------------------------------------

def _critical_tokens(text: str, language: str) -> set:
    lang = "ur" if str(language or "").lower().startswith("ur") else "hi"
    tokens = set()
    try:
        for neg in _NEGATIONS.get(lang, ()):
            if neg and neg in text:
                tokens.add(neg)
        for marker in _QUESTION_MARKERS.get(lang, ()):
            if marker and marker in text:
                tokens.add(marker)
        # proper-noun / entity heuristic: Capitalized Latin words + digits
        for match in re.finditer(r"\b[A-Z][A-Za-z]{2,}\b", text):
            tokens.add(match.group(0))
        for match in re.finditer(r"\b\d{1,4}\b", text):
            tokens.add(match.group(0))
    except Exception:
        pass
    return tokens


def semantic_fidelity_check(before: str, after: str, language: str = "hi") -> dict:
    """Verify negations, entities and question intent survived re-compression."""
    out = {
        "ok": True,
        "lost_negations": [],
        "lost_entities": [],
        "question_intent_lost": False,
    }
    try:
        b = str(before or "")
        a = str(after or "")
        if not b:
            return out
        lang = "ur" if str(language or "").lower().startswith("ur") else "hi"
        before_negs = [n for n in _NEGATIONS.get(lang, ()) if n and n in b]
        after_negs = [n for n in _NEGATIONS.get(lang, ()) if n and n in a]
        if before_negs and not after_negs:
            out["lost_negations"] = before_negs
        before_q = [m for m in _QUESTION_MARKERS.get(lang, ()) if m and m in b]
        after_q = [m for m in _QUESTION_MARKERS.get(lang, ()) if m and m in a]
        if before_q and not after_q:
            out["question_intent_lost"] = True
        before_ents = _critical_tokens(b, lang) - set(before_negs) - set(before_q)
        after_ents = _critical_tokens(a, lang) - set(after_negs) - set(after_q)
        lost = sorted(e for e in before_ents - after_ents if e)
        # only proper nouns / numbers count as entities (Latin capitals + digits)
        out["lost_entities"] = [
            e for e in lost if re.fullmatch(r"[A-Z][A-Za-z]{2,}|\d{1,4}", e)
        ]
        out["ok"] = not (
            out["lost_negations"] or out["lost_entities"] or out["question_intent_lost"]
        )
    except Exception:
        out = {"ok": True, "lost_negations": [], "lost_entities": [], "question_intent_lost": False}
    return out


def restore_critical(before: str, after: str, language: str = "hi") -> str:
    """Restore lost negations/entities/question markers into the compressed
    translation, staying inside the downstream [0.92, 1.18] stretch budget
    (short prepends only).  Falls back to the pre-compression text when a
    clean in-budget restore is impossible.  Never raises."""
    try:
        b = str(before or "")
        a = str(after or "")
        if not b:
            return a
        check = semantic_fidelity_check(b, a, language)
        if check.get("ok"):
            return a
        restored = a
        for token in list(check.get("lost_negations") or []):
            if token and token not in restored:
                restored = f"{token} {restored}".strip()
        for token in list(check.get("lost_entities") or []):
            if token and token not in restored:
                restored = f"{restored} {token}".strip()
        if check.get("question_intent_lost"):
            if "?" not in restored:
                restored = restored.rstrip("।.") + " ?"
        # stretch-budget guard: restored must stay within +18% of the compressed
        # text, otherwise keep the semantically complete pre-compression text.
        if len(restored) <= max(len(a) + 18, int(len(a) * 1.18)):
            return restored
        return b
    except Exception:
        return str(before or after or "")


# --------------------------------------------------------------------------
# Engine 7 - laughing-while-speaking / tearful tremolo conditioning
# --------------------------------------------------------------------------

def detect_mixed_emotion(seg: Any, sample_rate: int) -> dict:
    """Detect composite vocal states: 5-9 Hz F0 micro-tremor -> tearful_plea;
    4-7 Hz rhythmic AM chuckle bursts -> speaking_laugh.  Never raises."""
    out = {
        "tearful_plea": False,
        "speaking_laugh": False,
        "tremor_hz": 0.0,
        "am_hz": 0.0,
        "status": "unavailable",
    }
    try:
        import numpy as np

        mono = _as_mono(seg)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if mono is None or sr <= 0 or mono.size < int(0.4 * sr):
            return out
        hop = max(1, int(round(0.010 * sr)))
        win = max(hop * 2, int(round(0.040 * sr)))
        n_frames = max(0, (mono.size - win) // hop + 1)
        if n_frames < 40:
            return out
        f0s = []
        envs = []
        ac_min = max(2, int(sr / 400.0))
        ac_max = min(win - 1, int(sr / 60.0))
        window = np.hanning(win).astype(np.float32)
        for i in range(n_frames):
            frame = mono[i * hop : i * hop + win] * window
            envs.append(float(np.sqrt(np.mean(np.square(frame, dtype=np.float64)))))
            seg_z = frame - float(frame.mean())
            try:
                ac = np.correlate(seg_z, seg_z, mode="full")[win - 1 :]
                ac = ac / (ac[0] + 1e-12)
                if ac.size > ac_max:
                    peak_win = ac[ac_min:ac_max]
                    peak = float(peak_win.max())
                    if peak >= 0.45:
                        lag = int(np.argmax(peak_win)) + ac_min
                        f0s.append(sr / float(lag))
                    else:
                        f0s.append(0.0)
            except Exception:
                f0s.append(0.0)
        env_arr = np.asarray(envs, dtype=np.float64)
        f0_arr = np.asarray(f0s, dtype=np.float64)
        # --- 4-7 Hz amplitude modulation index (chuckle bursts) ---
        am_hz = 0.0
        am_index = 0.0
        if env_arr.size >= 64 and float(env_arr.mean()) > 1e-6:
            detrend = env_arr - float(env_arr.mean())
            spec = np.abs(np.fft.rfft(detrend * np.hanning(detrend.size)))
            freqs = np.fft.rfftfreq(detrend.size, 0.010)
            band = (freqs >= 4.0) & (freqs <= 7.0)
            if band.any() and spec.max() > 0:
                peak_hz = float(freqs[int(np.argmax(spec * band))]) if (spec * band).max() > 0 else 0.0
                total = float(spec.sum()) + 1e-12
                am_index = float(spec[band].sum() / total)
                am_hz = peak_hz if 4.0 <= peak_hz <= 7.0 else 0.0
        # --- 5-9 Hz F0 micro-tremor (sobbing instability) ---
        trem_hz = 0.0
        trem_depth = 0.0
        voiced = f0_arr[f0_arr > 0]
        if voiced.size >= 40:
            interp = np.interp(
                np.arange(f0_arr.size),
                np.flatnonzero(f0_arr > 0),
                f0_arr[f0_arr > 0],
            )
            det = interp - float(np.mean(interp))
            if float(np.std(interp)) > 1.0:
                spec2 = np.abs(np.fft.rfft(det * np.hanning(det.size)))
                freqs2 = np.fft.rfftfreq(det.size, 0.010)
                band2 = (freqs2 >= 5.0) & (freqs2 <= 9.0)
                if band2.any():
                    peak2 = float(freqs2[int(np.argmax(spec2 * band2))]) if (spec2 * band2).max() > 0 else 0.0
                    total2 = float(spec2.sum()) + 1e-12
                    trem_depth = float(spec2[band2].sum() / total2)
                    trem_hz = peak2 if 5.0 <= peak2 <= 9.0 else 0.0
        out["tremor_hz"] = round(trem_hz, 3)
        out["am_hz"] = round(am_hz, 3)
        out["tearful_plea"] = bool(trem_hz > 0 and trem_depth >= 0.18)
        out["speaking_laugh"] = bool(am_hz > 0 and am_index >= 0.16)
        out["status"] = "ok"
    except Exception as exc:
        out["reason"] = f"{type(exc).__name__}: {exc}"
    return out


def emotion_tag_for(row: Any, allowlist: Any) -> str:
    """Map a mixed-emotion row to an allow-listed Maya2 tag ('' otherwise)."""
    try:
        if not isinstance(row, dict):
            return ""
        allowed = {str(t).strip().lower() for t in (allowlist or ()) if str(t).strip()}
        if row.get("tearful_plea") and "sighs" in allowed:
            return "[sighs]"
        if row.get("speaking_laugh") and "laughs" in allowed:
            return "[laughs]"
        return ""
    except Exception:
        return ""


def apply_emotion_conditioning(
    samples: Any, sample_rate: int, kind: str, rate_hz: float = 0.0
) -> Any:
    """Subtle envelope conditioning mirroring crying/chuckling delivery:
    tremolo at the detected rate, depth <= 1.5 dB (tearful) or 2.0 dB
    (laugh).  Returns input unchanged on any issue (never raises)."""
    try:
        import numpy as np

        work = np.asarray(samples, dtype=np.float32)
        if work.size == 0 or not kind:
            return samples
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return samples
        rate = _finite(rate_hz, 0.0)
        if rate <= 0:
            rate = 6.5 if kind == "tearful_plea" else 5.5
        rate = max(3.0, min(10.0, rate))
        depth_db = 1.5 if kind == "tearful_plea" else 2.0
        depth = 10 ** (depth_db / 20.0)
        x = work if work.ndim == 2 else work[:, None]
        t = np.arange(x.shape[0], dtype=np.float64) / sr
        # depth 0..1 -> gain swings between 1/depth and depth (peak-normalized)
        swing = (depth - 1.0) / (depth + 1.0)
        mod = (1.0 + swing * np.sin(2.0 * math.pi * rate * t)) / (1.0 + swing)
        mod = mod.astype(np.float32).reshape(-1, 1)
        out = np.clip(x * mod, -1.0, 1.0).astype(np.float32)
        return out if work.ndim == 2 else out[:, 0]
    except Exception:
        return samples


# --------------------------------------------------------------------------
# Engine 8 - phrase-ending warble / vocoder tail trimmer (Stage 6 + 7)
# --------------------------------------------------------------------------

def trim_trailing_warble(
    samples: Any,
    sample_rate: int,
    *,
    window_s: float = _WARBLE_WINDOW_S,
    rms_floor_db: float = _WARBLE_RMS_FLOOR_DB,
    decay_s: float = _WARBLE_DECAY_S,
) -> Any:
    """Inspect the final 250 ms of a synthesized take; when the tail sits
    below -42 dBFS RMS with unstable zero-crossings (metallic vocoder
    warble), trim to the last healthy sample at a zero crossing and apply a
    28 ms raised-cosine decay.  Healthy audio is returned untouched."""
    try:
        import numpy as np

        work = np.asarray(samples, dtype=np.float32)
        if work.size == 0:
            return samples
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return samples
        mono = work if work.ndim == 1 else work.mean(axis=1)
        tail_n = min(mono.size, max(64, int(round(window_s * sr))))
        if tail_n < 64:
            return samples
        tail = mono[-tail_n:]
        # --- trailing artifact scan over 10 ms sub-frames -------------------
        sub = max(8, int(round(0.010 * sr)))
        n_sub = tail.size // sub
        if n_sub < 10:
            return samples
        sub_db = np.empty(n_sub, dtype=np.float64)
        zcr = np.empty(n_sub, dtype=np.float64)
        for i in range(n_sub):
            frame = tail[i * sub : (i + 1) * sub]
            r = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
            sub_db[i] = 20.0 * math.log10(max(r, 1e-9))
            zcr[i] = float(np.count_nonzero(np.diff(np.signbit(frame))))
        floor = float(rms_floor_db)
        # trailing run of sub-frames below the floor (>= 100 ms to count)
        run = 0
        while run < n_sub and sub_db[n_sub - 1 - run] < floor:
            run += 1
        if run * 0.010 < 0.10:
            return samples  # no sustained low-energy tail -> healthy
        run_zcr = zcr[n_sub - run : n_sub]
        zcr_mean = float(run_zcr.mean()) + 1e-9
        zcr_cv = float(run_zcr.std() / zcr_mean)
        cut_in_tail = (n_sub - run) * sub
        cut_sample = mono.size - tail_n + cut_in_tail
        cut_sample = int(max(1, min(mono.size - 1, cut_sample)))
        body = mono[:max(1, cut_sample)]
        body_rms = float(np.sqrt(np.mean(np.square(body, dtype=np.float64))))
        body_db = 20.0 * math.log10(max(body_rms, 1e-9))
        run_db = float(np.mean(sub_db[n_sub - run : n_sub]))
        tail_collapse = (body_db - run_db) >= 20.0
        metallic = zcr_cv >= 0.45
        if not (tail_collapse or metallic):
            return samples  # quiet tail but not an artifact signature
        # snap the cut to a zero crossing within +-1 ms
        snap = max(1, int(round(0.001 * sr)))
        lo = max(0, cut_sample - snap)
        hi = min(mono.size - 1, cut_sample + snap)
        idx = cut_sample
        for k in range(lo, hi):
            if np.signbit(mono[k]) != np.signbit(mono[k + 1]):
                idx = k
                break
        idx = int(max(1, min(mono.size - 1, idx)))
        if work.ndim == 2:
            trimmed = work[:idx].copy()
        else:
            trimmed = work[:idx].copy()
        # apply decay within the trimmed copy
        decay_n = min(trimmed.size, max(8, int(round(decay_s * sr))))
        if decay_n > 4:
            ramp = 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, decay_n, dtype=np.float64)))
            if trimmed.ndim == 2:
                trimmed[-decay_n:, :] = (
                    trimmed[-decay_n:, :] * ramp.reshape(-1, 1).astype(np.float32)
                )
            else:
                trimmed[-decay_n:] = trimmed[-decay_n:] * ramp.astype(np.float32)
        if trimmed.size == 0:
            return samples
        return trimmed.astype(np.float32)
    except Exception:
        return samples


# --------------------------------------------------------------------------
# Engine 9 - frame-PTS timeline drift lock (Stage 7 + Stage 9)
# --------------------------------------------------------------------------

def resolve_input_video() -> Path | None:
    """Locate the input video for ffprobe: AHSAN_INPUT_VIDEO env, then the
    AHSAN_VIDEO_NAME file under /kaggle/input (recursive).  None if absent."""
    try:
        raw = os.environ.get("AHSAN_INPUT_VIDEO", "").strip()
        if raw:
            p = Path(raw)
            if p.is_file():
                return p
        name = os.environ.get("AHSAN_VIDEO_NAME", "").strip()
        if name:
            direct = Path("/kaggle/input") / name
            if direct.is_file():
                return direct
            for root in (Path("/kaggle/input"), Path("/kaggle/working")):
                if not root.is_dir():
                    continue
                for cand in root.rglob(name):
                    if cand.is_file():
                        return cand
        return None
    except Exception:
        return None


def probe_frame_rate(video_path: Any = None) -> float | None:
    """Exact frame rate via ffprobe (r_frame_rate, then avg_frame_rate);
    env AHSAN_FRAME_RATE override; None when unavailable (never raises)."""
    try:
        env_fps = _finite(os.environ.get("AHSAN_FRAME_RATE", ""), -1.0)
        if env_fps > 0:
            return env_fps
        path = Path(video_path) if video_path else resolve_input_video()
        if path is None or not Path(path).is_file():
            return None
        for key in ("r_frame_rate", "avg_frame_rate"):
            try:
                proc = subprocess.run(
                    [
                        "ffprobe",
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-show_entries",
                        f"stream={key}",
                        "-of",
                        "default=noprint_wrappers=1:nokey=0",
                        str(path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                for line in (proc.stdout or "").splitlines():
                    if "=" in line:
                        _, _, val = line.partition("=")
                        num, _, den = val.strip().partition("/")
                        n = float(num)
                        d = float(den) if den else 1.0
                        if n > 0 and d > 0:
                            fps = n / d
                            if 1.0 <= fps <= 240.0:
                                return round(fps, 6)
            except Exception:
                continue
        return None
    except Exception:
        return None


def quantize_to_frame(seconds: float, frame_rate: float | None) -> float:
    """Snap a time in seconds to the nearest exact frame-period multiple."""
    try:
        t = _finite(seconds, 0.0)
        fps = _finite(frame_rate, 0.0)
        if fps <= 0 or t < 0:
            return max(0.0, t)
        period = 1.0 / fps
        return round(round(t / period) * period, 6)
    except Exception:
        return max(0.0, _finite(seconds, 0.0))


def exact_video_sample_count(
    duration_s: float, sample_rate: int, frame_rate: float | None = None
) -> int:
    """Exact sample count matching the video timeline (frame-quantized when
    the frame rate is known, plain duration otherwise); >= 1 (never raises)."""
    try:
        dur = max(0.0, _finite(duration_s, 0.0))
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return 1
        fps = _finite(frame_rate, 0.0)
        if fps > 0:
            frames = round(dur * fps)
            dur = frames / fps
        return max(1, int(round(dur * sr)))
    except Exception:
        return max(1, int(round(max(0.0, _finite(duration_s, 0.0)) * 48000)))


# --------------------------------------------------------------------------
# Engine 10 - dynamic scene-to-scene ambience bed (Stage 9)
# --------------------------------------------------------------------------

def segment_scene_windows(
    audio: Any,
    sample_rate: int,
    *,
    min_scene_s: float = 4.0,
    threshold: float = 2.2,
) -> list[dict]:
    """Split a background stem into scene-local windows by energy/spectral
    change points.  Returns [{start,end}] seconds (>=1 window; never raises)."""
    try:
        import numpy as np

        mono = _as_mono(audio)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if mono is None or sr <= 0 or mono.size < int(2.0 * sr):
            return []
        hop = max(1, int(round(0.25 * sr)))
        n = mono.size // hop
        if n < 8:
            return []
        rms = np.empty(n, dtype=np.float64)
        cen = np.empty(n, dtype=np.float64)
        for i in range(n):
            frame = mono[i * hop : (i + 1) * hop]
            rms[i] = math.log10(max(float(np.sqrt(np.mean(np.square(frame)))), 1e-9))
            spec = np.abs(np.fft.rfft(frame))
            freqs = np.fft.rfftfreq(frame.size, 1.0 / sr)
            total = float(spec.sum()) + 1e-12
            cen[i] = float((spec * freqs).sum() / total) / 1000.0
        # normalized change score on the joint (energy, centroid) series
        feat = np.stack([rms, cen], axis=1)
        diff = np.abs(np.diff(feat, axis=0))
        scale = np.median(diff, axis=0) + 1e-9
        score = np.linalg.norm(diff / scale, axis=1)
        min_gap = max(1, int(round(min_scene_s / 0.25)))
        cuts = [0]
        last = -min_gap
        for i, s in enumerate(score):
            if s >= threshold and (i - last) >= min_gap:
                cuts.append(i + 1)
                last = i
        cuts.append(n)
        windows = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            start = a * hop / sr
            end = min(mono.size / sr, b * hop / sr)
            if end - start >= 0.5:
                windows.append({"start": round(start, 3), "end": round(end, 3)})
        return windows or [{"start": 0.0, "end": round(mono.size / sr, 3)}]
    except Exception:
        return []


def build_adaptive_roomtone_bed(
    background_path: Any,
    duration_s: float,
    sample_rate: int,
    *,
    target_dbfs: float = -49.0,
    crossfade_s: float = _ROOMTONE_CROSSFADE_S,
) -> tuple:
    """Build a full-length, scene-matched room-tone bed: per detected scene,
    pick the quietest local window, gain to target_dbfs, and crossfade
    (150 ms) across scene boundaries.  Returns (bed_or_None, status)."""
    try:
        import numpy as np
        import soundfile as sf

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        dur = max(0.0, _finite(duration_s, 0.0))
        if sr <= 0 or dur <= 0.0:
            return None, "invalid_params"
        if background_path is None:
            return None, "background_missing"
        p = Path(background_path)
        if not p.is_file():
            return None, "background_missing"
        bg, bg_rate = sf.read(str(p), dtype="float32", always_2d=True)
        bg_rate = int(bg_rate) or sr
        if bg.size == 0:
            return None, "background_empty"
        if bg_rate != sr:
            # linear resample to the mix rate
            n_out = max(1, int(round(bg.shape[0] * sr / bg_rate)))
            t_old = np.linspace(0.0, 1.0, bg.shape[0])
            t_new = np.linspace(0.0, 1.0, n_out)
            res = np.empty((n_out, bg.shape[1]), dtype=np.float32)
            for c in range(bg.shape[1]):
                res[:, c] = np.interp(t_new, t_old, bg[:, c])
            bg = res
            bg_rate = sr
        mono = bg.mean(axis=1).astype(np.float32)
        windows = segment_scene_windows(mono, sr) or [
            {"start": 0.0, "end": round(mono.size / sr, 3)}
        ]
        total = max(1, int(round(dur * sr)))
        bed = np.zeros((total, 2), dtype=np.float32)
        cross = max(8, int(round(crossfade_s * sr)))
        fade = 0.5 * (1.0 - np.cos(np.linspace(0.0, math.pi, cross, dtype=np.float64)))
        fade = fade.astype(np.float32)
        target_lin = 10 ** (target_dbfs / 20.0)
        cursor = 0
        for w in windows:
            w_start = max(0.0, _finite(w.get("start"), 0.0))
            w_end = max(w_start + 0.1, _finite(w.get("end"), w_start + 0.1))
            scene_n = max(1, int(round((w_end - w_start) * sr)))
            # quietest 1.0 s window inside the scene
            win_n = min(scene_n, max(1, sr))
            s0 = int(w_start * sr)
            s1 = min(mono.size, s0 + int((w_end - w_start) * sr))
            if s1 - s0 < 64:
                continue
            seg = mono[s0:s1]
            step = max(1, win_n // 2)
            best_i, best_e = 0, float("inf")
            for i in range(0, max(1, seg.size - win_n + 1), step):
                e = float(np.mean(np.square(seg[i : i + win_n], dtype=np.float64)))
                if e < best_e:
                    best_e, best_i = e, i
            piece = seg[best_i : best_i + win_n]
            if piece.size < 64:
                piece = seg
            # loop/trim the piece to the scene length
            reps = int(math.ceil(scene_n / piece.size))
            tiled = np.tile(piece, reps)[:scene_n]
            rms = float(np.sqrt(np.mean(np.square(tiled, dtype=np.float64))))
            gain = target_lin / max(rms, 1e-9)
            if gain > 10 ** (12.0 / 20.0):  # never boost more than +12 dB
                gain = 10 ** (12.0 / 20.0)
            tiled = (tiled * gain).astype(np.float32)
            scene_stereo = np.stack([tiled, tiled], axis=1)
            end_i = min(total, cursor + scene_n)
            if end_i <= cursor:
                continue
            chunk = scene_stereo[: end_i - cursor]
            # crossfade with whatever is already in the bed
            n = chunk.shape[0]
            if cursor > 0 and n > cross:
                bed[cursor : cursor + cross, :] = (
                    bed[cursor : cursor + cross, :] * fade.reshape(-1, 1)
                    + chunk[:cross] * (1.0 - fade).reshape(-1, 1)
                )
                bed[cursor + cross : end_i, :] = chunk[cross:]
            else:
                bed[cursor:end_i, :] = chunk
            cursor = end_i
            if cursor >= total:
                break
        if cursor < total and cursor > 0:
            bed[cursor:, :] = bed[cursor - 1 : cursor, :]
        peak = float(np.max(np.abs(bed))) if bed.size else 0.0
        if peak > 0.99:
            bed *= 0.99 / peak
        return np.nan_to_num(bed, copy=False, nan=0.0, posinf=0.0, neginf=0.0), "ok"
    except Exception as exc:
        return None, f"error:{type(exc).__name__}"
