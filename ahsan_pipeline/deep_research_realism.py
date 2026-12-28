# DEEP RESEARCH REALISM (Round 21)
# ------------------------------------------------------------------
# Nine additive engines, default-ON, never raising:
#   1. ENABLE_HARMONIC_BLEED_GUARD       (Stage 1)
#   2. ENABLE_RHETORICAL_PROSODY_TAGGER  (Stage 2 -> Stages 5/6 prompt/flags)
#   3. ENABLE_ADDRESSEE_GAZE_TRACKING    (Stage 3 -> Stages 5/8)
#   4. ENABLE_VOCAL_STATE_TIMBRE_SHIFT   (Stage 4 -> Stage 6)
#   5. ENABLE_SYNTACTIC_LIP_REORDERING   (Stage 5 prompt)
#   6. ENABLE_MICRO_CADENCE_STABILIZER   (Stage 6)
#   7. ENABLE_SYLLABLE_NUCLEUS_WARPING   (Stage 7)
#   8. ENABLE_EARLY_REFLECTION_GLUE      (Stage 8)
#   9. ENABLE_PSYCHOACOUSTIC_LIMITER     (Stage 9)
#
# Every public entry point is finite-safe: any failure logs through
# audio_realism.warn (or a plain print fallback) and returns a bounded
# default - callers keep the exact pre-Round-21 behaviour.
from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Callable, Optional

try:
    import numpy as np
except Exception:  # pragma: no cover - numpy is a hard pipeline dep
    np = None  # type: ignore[assignment]

try:
    import audio_realism
except Exception:  # pragma: no cover - defensive
    audio_realism = None  # type: ignore[assignment]


ROUND21_FLAGS = (
    "ENABLE_HARMONIC_BLEED_GUARD",
    "ENABLE_RHETORICAL_PROSODY_TAGGER",
    "ENABLE_ADDRESSEE_GAZE_TRACKING",
    "ENABLE_VOCAL_STATE_TIMBRE_SHIFT",
    "ENABLE_SYNTACTIC_LIP_REORDERING",
    "ENABLE_MICRO_CADENCE_STABILIZER",
    "ENABLE_SYLLABLE_NUCLEUS_WARPING",
    "ENABLE_EARLY_REFLECTION_GLUE",
    "ENABLE_PSYCHOACOUSTIC_LIMITER",
)

# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _warn(message: str) -> None:
    """Log through audio_realism.warn; never raises."""
    try:
        if audio_realism is not None:
            audio_realism.warn(message)
            return
    except Exception:
        pass
    try:
        print(f"AUDIO_REALISM_WARNING: {message}", flush=True)
    except Exception:
        pass


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    if out != out or out in (float("inf"), float("-inf")):
        return float(default)
    return out


def _as_mono(data: Any):
    """Finite float32 1-D mono array or None."""
    if np is None or data is None:
        return None
    try:
        arr = np.asarray(data, dtype=np.float32)
    except Exception:
        return None
    if arr.size == 0:
        return None
    if arr.ndim > 1:
        arr = arr.mean(axis=1).astype(np.float32)
    elif arr.ndim == 0:
        return None
    arr = np.nan_to_num(arr.reshape(-1), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return arr if arr.size else None


def _shape_preserving(data: Any):
    """Finite float32 copy keeping mono/stereo shape, or None."""
    arr = _as_mono(data)
    if arr is None:
        return None
    try:
        raw = np.asarray(data, dtype=np.float32)
        if raw.ndim == 2 and raw.shape[1] >= 1:
            out = np.nan_to_num(raw, copy=True, nan=0.0, posinf=0.0, neginf=0.0)
            return out
    except Exception:
        pass
    return arr


def _stage_dirs() -> dict:
    try:
        from config import STAGE_DIRS as _sd

        return dict(_sd or {})
    except Exception:
        return {}


def _atomic_write_json(path: Any, payload: Any) -> bool:
    try:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False, indent=2)
            os.replace(tmp_name, path)
            return True
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except Exception as exc:
        _warn(f"deep_research atomic write failed for {path}: {type(exc).__name__}: {exc}")
        return False


def _load_json(path: Any):
    try:
        if path is None:
            return None
        p = Path(path)
        if not p.is_file():
            return None
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def _read_wav(path: Any):
    """(audio float32, sample_rate, subtype) or (None, 0, '')."""
    try:
        import soundfile as sf

        info = sf.info(str(path))
        audio, rate = sf.read(str(path), dtype="float32", always_2d=False)
        audio = np.nan_to_num(
            np.asarray(audio, dtype=np.float32), copy=False, nan=0.0, posinf=0.0, neginf=0.0
        )
        return audio, int(rate), str(getattr(info, "subtype", "") or "PCM_16")
    except Exception as exc:
        _warn(f"deep_research wav read failed for {path}: {type(exc).__name__}: {exc}")
        return None, 0, ""


def _write_wav_atomic(path: Any, audio: Any, rate: int, subtype: str = "PCM_16") -> bool:
    """Write via a temp file in the same dir, then atomic replace."""
    try:
        import soundfile as sf

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp.wav", dir=str(path.parent)
        )
        os.close(fd)
        try:
            sf.write(
                tmp_name,
                np.nan_to_num(np.asarray(audio, dtype=np.float32), copy=False),
                int(rate),
                subtype=str(subtype or "PCM_16"),
            )
            os.replace(tmp_name, path)
            return True
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except Exception as exc:
        _warn(f"deep_research wav write failed for {path}: {type(exc).__name__}: {exc}")
        return False


def _downsample_mono(mono: Any, sr: int, target: int = 16000):
    """Block-average decimation to ~target Hz (F0/contour analysis only)."""
    try:
        if mono is None or int(sr or 0) <= 0:
            return None, 0
        sr = int(sr)
        if sr <= target:
            return np.asarray(mono, dtype=np.float32), sr
        factor = max(1, int(round(sr / float(target))))
        usable = (len(mono) // factor) * factor
        if usable <= 0:
            return None, 0
        blocks = np.asarray(mono[:usable], dtype=np.float32).reshape(-1, factor)
        return blocks.mean(axis=1).astype(np.float32), int(round(sr / factor))
    except Exception:
        return None, 0


def _interp_gain(gain_blocks: Any, n_samples: int, block: int) -> Any:
    """Linear-interpolate block gains to per-sample gains."""
    try:
        g = np.asarray(gain_blocks, dtype=np.float64).reshape(-1)
        if g.size == 0:
            return np.ones(max(0, int(n_samples)), dtype=np.float32)
        if g.size == 1:
            return np.full(max(0, int(n_samples)), float(g[0]), dtype=np.float32)
        centers = (np.arange(g.size) * block + block * 0.5)
        xs = np.arange(max(0, int(n_samples)), dtype=np.float64)
        out = np.interp(xs, centers, g)
        return np.clip(out, 0.0, 4.0).astype(np.float32)
    except Exception:
        return np.ones(max(0, int(n_samples)), dtype=np.float32)


# ===========================================================================
# Engine 1 - phase-aware harmonic bleed guard (Stage 1)
# ===========================================================================
HARMONIC_BLEED_BAND_HZ = (300.0, 3200.0)
HARMONIC_BLEED_MAX_ATTEN_DB = -6.0


def speech_intervals_from_audio(
    audio: Any,
    sample_rate: int,
    threshold_db: float = -38.0,
    min_speech_sec: float = 0.08,
    min_silence_sec: float = 0.08,
) -> list[dict]:
    """Energy-based speech intervals (for the Stage-1 vocals stem)."""
    try:
        mono = _as_mono(audio)
        sr = int(sample_rate or 0)
        if mono is None or sr <= 0:
            return []
        hop = max(1, int(0.010 * sr))
        frames = len(mono) // hop
        if frames <= 0:
            return []
        rms = np.sqrt(
            np.mean(
                np.square(mono[: frames * hop].reshape(frames, hop).astype(np.float64)),
                axis=1,
            )
        )
        db = 20.0 * np.log10(np.maximum(rms, 1e-12))
        if not np.isfinite(db).any():
            return []
        _p20 = float(np.nanpercentile(db, 20))
        _p90 = float(np.nanpercentile(db, 90))
        thr = max(float(threshold_db), _p20 + 8.0)
        if _p90 - _p20 > 3.0 and thr > _p90 - 2.0:
            thr = (_p20 + _p90) / 2.0
        active = db > thr
        intervals: list[dict] = []
        start_idx = None
        for i, on in enumerate(active):
            if on and start_idx is None:
                start_idx = i
            elif not on and start_idx is not None:
                if (i - start_idx) * hop / sr >= min_speech_sec:
                    intervals.append(
                        {"start": round(start_idx * hop / sr, 4), "end": round(i * hop / sr, 4)}
                    )
                start_idx = None
        if start_idx is not None and (frames - start_idx) * hop / sr >= min_speech_sec:
            intervals.append(
                {"start": round(start_idx * hop / sr, 4), "end": round(frames * hop / sr, 4)}
            )
        # merge intervals separated by < min_silence
        merged: list[dict] = []
        for iv in intervals:
            if merged and iv["start"] - merged[-1]["end"] < min_silence_sec:
                merged[-1]["end"] = iv["end"]
            else:
                merged.append(dict(iv))
        return merged
    except Exception as exc:
        _warn(f"harmonic bleed speech intervals failed: {type(exc).__name__}: {exc}")
        return []


def _in_intervals(t: float, intervals: list[tuple[float, float]], pad: float = 0.05) -> bool:
    for a, b in intervals:
        if a - pad <= t <= b + pad:
            return True
    return False


def apply_harmonic_bleed_guard(
    audio: Any,
    sample_rate: int,
    speech_intervals: Any = None,
    max_attenuation_db: float = HARMONIC_BLEED_MAX_ATTEN_DB,
) -> tuple[Any, dict]:
    """Phase-safe attenuation of narrow residual vocal harmonics.

    Only frames OUTSIDE the given speech intervals are processed (when
    intervals are supplied); percussive frames (high spectral flatness in
    the 300-3200 Hz band) are always protected so orchestral/Foley
    transients keep their edge.  Returns (processed, report) with the
    input shape preserved; passthrough on any failure.
    """
    original = _shape_preserving(audio)
    report = {
        "status": "passthrough",
        "attenuated_frames": 0,
        "peak_bins": 0,
        "frames_total": 0,
        "max_attenuation_db": float(max_attenuation_db),
    }
    try:
        if original is None or np is None:
            report["status"] = "empty_or_unavailable"
            return original, report
        sr = int(sample_rate or 0)
        if sr <= 0:
            return original, report
        stereo = original.ndim == 2
        mono = original.mean(axis=1) if stereo else original
        n = len(mono)
        frame = 2048
        hop = 512
        if n < frame // 2:
            report["status"] = "too_short"
            return original, report
        intervals: list[tuple[float, float]] = []
        if speech_intervals:
            for iv in speech_intervals:
                try:
                    if isinstance(iv, dict):
                        intervals.append((float(iv.get("start", -1)), float(iv.get("end", -1))))
                    else:
                        intervals.append((float(iv[0]), float(iv[1])))
                except Exception:
                    continue
            intervals = [(a, b) for a, b in intervals if b > a]
        atten = float(np.clip(_finite(max_attenuation_db, -6.0), -12.0, 0.0))
        factor = 10.0 ** (atten / 20.0)
        window = np.hanning(frame).astype(np.float32)
        padded = np.pad(mono, (frame // 2, frame // 2))
        acc = np.zeros(len(padded), dtype=np.float64)
        norm = np.zeros(len(padded), dtype=np.float64)
        ch_acc = (
            [np.zeros(len(padded), dtype=np.float64) for _ in range(original.shape[1])]
            if stereo
            else None
        )
        ch_padded = (
            [
                np.pad(original[:, ch].astype(np.float64), (frame // 2, frame // 2))
                for ch in range(original.shape[1])
            ]
            if stereo
            else None
        )
        freqs = np.fft.rfftfreq(frame, d=1.0 / sr)
        band = (freqs >= HARMONIC_BLEED_BAND_HZ[0]) & (freqs <= HARMONIC_BLEED_BAND_HZ[1])
        band_idx = np.nonzero(band)[0]
        n_frames = 0
        for start in range(0, max(1, len(padded) - frame + 1), hop):
            seg = padded[start : start + frame]
            if len(seg) < frame:
                break
            n_frames += 1
            center_sec = (start + frame // 2 - frame // 2) / sr
            if intervals and _in_intervals(center_sec, intervals):
                mask = None
            else:
                spec = np.fft.rfft(seg * window)
                mag = np.abs(spec)
                band_mag = mag[band_idx]
                if band_mag.size < 8 or float(band_mag.max(initial=0.0)) <= 1e-9:
                    mask = None
                else:
                    # spectral flatness in band -> protect percussive frames
                    geo = float(np.exp(np.mean(np.log(np.maximum(band_mag, 1e-12)))))
                    arith = float(np.mean(band_mag))
                    flatness = geo / arith if arith > 0 else 1.0
                    if flatness > 0.35:
                        mask = None
                    else:
                        median = float(np.median(band_mag))
                        mask = np.ones_like(mag)
                        peaks = 0
                        for bi in band_idx:
                            lo = max(0, bi - 2)
                            hi = min(len(mag), bi + 3)
                            if mag[bi] >= float(np.max(mag[lo:hi])) and mag[bi] > median * 4.0:
                                mask[max(0, bi - 1) : bi + 2] = factor
                                mask[bi] = factor
                                peaks += 1
                        if peaks:
                            report["peak_bins"] += int(peaks)
                            report["attenuated_frames"] += 1
                        else:
                            mask = None
            if stereo:
                for ch in range(original.shape[1]):
                    cseg = ch_padded[ch][start : start + frame]
                    cspec = np.fft.rfft(cseg * window)
                    if mask is not None:
                        cspec = cspec * mask
                    rec = np.fft.irfft(cspec, n=frame) * window
                    assert ch_acc is not None
                    ch_acc[ch][start : start + frame] += rec
            else:
                spec = np.fft.rfft(seg * window)
                if mask is not None:
                    spec = spec * mask
                rec = np.fft.irfft(spec, n=frame) * window
                acc[start : start + frame] += rec
            norm[start : start + frame] += np.square(window.astype(np.float64))
        report["frames_total"] = int(n_frames)
        if report["attenuated_frames"] <= 0:
            report["status"] = "no_bleed_detected"
            return original, report
        safe_norm = np.maximum(norm, 1e-9)
        if stereo:
            out_ch = []
            assert ch_acc is not None
            for ch in range(original.shape[1]):
                rec_full = (ch_acc[ch] / safe_norm)[frame // 2 : frame // 2 + n]
                out_ch.append(rec_full.astype(np.float32))
            processed = np.stack(out_ch, axis=1)
        else:
            processed = (acc / safe_norm)[frame // 2 : frame // 2 + n].astype(np.float32)
        if processed.shape != original.shape or not np.isfinite(processed).all():
            report["status"] = "shape_or_finite_mismatch_passthrough"
            return original, report
        report["status"] = "applied"
        return np.nan_to_num(processed, copy=False).astype(np.float32), report
    except Exception as exc:
        _warn(f"harmonic bleed guard failed (passthrough): {type(exc).__name__}: {exc}")
        report["status"] = f"passthrough:{type(exc).__name__}"
        return original, report


def apply_harmonic_bleed_guard_file(
    no_vocals_path: Any,
    vocals_path: Any = None,
    report_path: Any = None,
) -> dict:
    """Stage-1 file wrapper: attenuate no_vocals.wav in place (atomic)."""
    report: dict[str, Any] = {"status": "skipped"}
    try:
        audio, rate, subtype = _read_wav(no_vocals_path)
        if audio is None or rate <= 0:
            report["status"] = "read_failed"
            return report
        intervals = None
        if vocals_path is not None:
            voc, vrate, _sub = _read_wav(vocals_path)
            if voc is not None and vrate == rate:
                intervals = speech_intervals_from_audio(voc, vrate)
        processed, rep = apply_harmonic_bleed_guard(audio, rate, intervals)
        report.update(rep)
        report["speech_intervals"] = len(intervals or [])
        if rep.get("status") == "applied" and processed is not None:
            if _write_wav_atomic(no_vocals_path, processed, rate, subtype):
                report["written"] = True
            else:
                report["status"] = "write_failed_passthrough"
        if report_path is not None:
            _atomic_write_json(report_path, report)
        return report
    except Exception as exc:
        _warn(f"harmonic bleed guard file failed: {type(exc).__name__}: {exc}")
        report["status"] = f"failed:{type(exc).__name__}"
        return report


# ===========================================================================
# Engine 2 - rhetorical prosody tagger (Stage 2 -> Stages 5/6)
# ===========================================================================
ACTING_INTENTS = (
    "rhetorical_question",
    "bitter_sarcasm",
    "urgent_warning",
    "solemn_oath",
    "neutral_statement",
)


def _f0_autocorr(frame: Any, sr: int) -> float:
    """One-frame F0 via normalized autocorrelation (0 when unvoiced)."""
    try:
        x = np.asarray(frame, dtype=np.float64).reshape(-1)
        x = x - float(np.mean(x))
        if x.size < 32 or float(np.max(np.abs(x))) < 1e-5:
            return 0.0
        # FFT autocorrelation
        nfft = 1 << int(math.ceil(math.log2(max(2, 2 * x.size))))
        spec = np.fft.rfft(x, n=nfft)
        ac = np.fft.irfft(spec * np.conjugate(spec), n=nfft)[: x.size]
        if ac[0] <= 0:
            return 0.0
        ac = ac / ac[0]
        min_lag = max(2, int(sr / 400.0))
        max_lag = min(len(ac) - 1, int(sr / 60.0))
        if max_lag <= min_lag:
            return 0.0
        lag = min_lag + int(np.argmax(ac[min_lag : max_lag + 1]))
        if ac[lag] < 0.35:
            return 0.0
        return float(sr / float(lag))
    except Exception:
        return 0.0


def f0_contour(audio: Any, sample_rate: int) -> dict:
    """Downsampled F0 + RMS contour: {f0, times, rms_db, sample_rate}."""
    out: dict[str, Any] = {"f0": [], "times": [], "rms_db": [], "sample_rate": 0}
    try:
        mono = _as_mono(audio)
        if mono is None:
            return out
        small, sr = _downsample_mono(mono, int(sample_rate or 0), 16000)
        if small is None or sr <= 0:
            return out
        frame_n = max(64, int(0.045 * sr))
        hop = max(32, int(0.010 * sr))
        f0s: list[float] = []
        times: list[float] = []
        rms_db: list[float] = []
        for start in range(0, max(1, len(small) - frame_n + 1), hop):
            seg = small[start : start + frame_n]
            rms = float(np.sqrt(np.mean(np.square(seg.astype(np.float64)))))
            if rms < 10.0 ** (-45.0 / 20.0):
                f0s.append(0.0)
            else:
                f0s.append(_f0_autocorr(seg, sr))
            times.append(round((start + frame_n / 2) / sr, 4))
            rms_db.append(round(20.0 * math.log10(max(rms, 1e-12)), 2))
        out = {"f0": f0s, "times": times, "rms_db": rms_db, "sample_rate": int(sr)}
        return out
    except Exception as exc:
        _warn(f"f0 contour failed: {type(exc).__name__}: {exc}")
        return out


def _semitone(f: float, ref: float) -> float:
    try:
        if f <= 0 or ref <= 0:
            return 0.0
        return 12.0 * math.log2(float(f) / float(ref))
    except Exception:
        return 0.0


def prosody_features_from_segment(audio: Any, sample_rate: int) -> dict:
    """Pitch range / fall-rise / lengthening features for one utterance."""
    feats: dict[str, Any] = {
        "duration_sec": 0.0,
        "f0_mean_hz": 0.0,
        "f0_std_hz": 0.0,
        "pitch_range_semitones": 0.0,
        "final_rise_semitones": 0.0,
        "fall_rise_db": 0.0,
        "dynamic_range_db": 0.0,
        "final_lengthening_ratio": 1.0,
        "voiced_fraction": 0.0,
    }
    try:
        mono = _as_mono(audio)
        sr = int(sample_rate or 0)
        if mono is None or sr <= 0:
            return feats
        feats["duration_sec"] = round(len(mono) / sr, 4)
        contour = f0_contour(mono, sr)
        f0 = np.asarray(contour.get("f0") or [], dtype=np.float64)
        rms_db = np.asarray(contour.get("rms_db") or [], dtype=np.float64)
        voiced = f0[f0 > 0] if f0.size else np.zeros(0)
        if f0.size:
            feats["voiced_fraction"] = round(float(len(voiced) / len(f0)), 4)
        if voiced.size >= 3:
            feats["f0_mean_hz"] = round(float(np.mean(voiced)), 2)
            feats["f0_std_hz"] = round(float(np.std(voiced)), 3)
            lo, hi = np.percentile(voiced, [5, 95])
            feats["pitch_range_semitones"] = round(abs(_semitone(float(hi), float(lo))), 3)
            third = max(1, len(voiced) // 3)
            mid = float(np.median(voiced[third : 2 * third])) if len(voiced) >= 3 else float(voiced[0])
            tail = float(np.median(voiced[-third:]))
            feats["final_rise_semitones"] = round(_semitone(tail, mid), 3)
        if rms_db.size >= 3:
            third = max(1, len(rms_db) // 3)
            a = float(np.mean(rms_db[:third]))
            b = float(np.mean(rms_db[third : 2 * third]))
            c = float(np.mean(rms_db[-third:]))
            feats["fall_rise_db"] = round(b - min(a, c), 3)
            feats["dynamic_range_db"] = round(float(np.max(rms_db) - np.min(rms_db)), 3)
            # crude lengthening proxy: loud voiced tail vs head
            feats["final_lengthening_ratio"] = round(
                float(max(0.1, (c + 60.0) / max(1.0, (a + 60.0)))), 4
            )
        return feats
    except Exception as exc:
        _warn(f"prosody features failed: {type(exc).__name__}: {exc}")
        return feats


def classify_acting_intent(features: Any) -> str:
    """Map prosody features to an acting intent (bounded, deterministic)."""
    try:
        f = dict(features or {})
        dur = _finite(f.get("duration_sec"), 0.0)
        if dur < 0.35:
            return "neutral_statement"
        pitch_range = _finite(f.get("pitch_range_semitones"), 0.0)
        final_rise = _finite(f.get("final_rise_semitones"), 0.0)
        fall_rise = _finite(f.get("fall_rise_db"), 0.0)
        dyn = _finite(f.get("dynamic_range_db"), 0.0)
        lengthening = _finite(f.get("final_lengthening_ratio"), 1.0)
        f0_std = _finite(f.get("f0_std_hz"), 0.0)
        if dyn >= 10.0 and pitch_range >= 4.0:
            return "urgent_warning"
        if final_rise >= 2.0 and pitch_range >= 2.0:
            return "rhetorical_question"
        if pitch_range <= 2.5 and fall_rise >= 3.0 and lengthening >= 1.15:
            return "bitter_sarcasm"
        if dur >= 2.0 and pitch_range <= 3.0 and dyn <= 6.0 and f0_std <= 25.0:
            return "solemn_oath"
        return "neutral_statement"
    except Exception:
        return "neutral_statement"


def tag_rhetorical_prosody_rows(
    audio: Any, sample_rate: int, segments: Any
) -> list[dict]:
    """Tag diarization rows with acting intent from the source contour."""
    try:
        mono = _as_mono(audio)
        sr = int(sample_rate or 0)
        if mono is None or sr <= 0 or not isinstance(segments, (list, tuple)):
            return []
        rows: list[dict] = []
        for pos, seg in enumerate(segments):
            if not isinstance(seg, dict):
                continue
            try:
                s0 = max(0.0, _finite(seg.get("start"), -1.0))
                s1 = _finite(seg.get("end"), -1.0)
            except Exception:
                continue
            if s1 <= s0:
                continue
            i0 = max(0, int(s0 * sr))
            i1 = min(len(mono), int(s1 * sr))
            if i1 - i0 < int(0.05 * sr):
                continue
            feats = prosody_features_from_segment(mono[i0:i1], sr)
            rows.append(
                {
                    "segment_position": int(pos),
                    "index": seg.get("index"),
                    "speaker": str(seg.get("speaker") or seg.get("speaker_id") or ""),
                    "start": round(s0, 4),
                    "end": round(s1, 4),
                    "acting_intent": classify_acting_intent(feats),
                    "features": feats,
                }
            )
        return rows
    except Exception as exc:
        _warn(f"rhetorical prosody tagging failed: {type(exc).__name__}: {exc}")
        return []


def load_rhetorical_tags(tags_path: Any = None) -> list[dict]:
    try:
        path = tags_path
        if path is None:
            dirs = _stage_dirs()
            cand = Path(dirs.get("prepare", "")) / "rhetorical_prosody_tags.json" if dirs.get("prepare") else None
            path = cand
        data = _load_json(path)
        if isinstance(data, dict):
            rows = data.get("tags") or data.get("rows") or []
        elif isinstance(data, list):
            rows = data
        else:
            rows = []
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
    except Exception:
        return []


def rhetorical_prompt_context(item: Any, tags_path: Any = None) -> dict:
    """Stage-5 prompt fragment preserving rhetorical/sarcastic subtext."""
    try:
        if not isinstance(item, dict):
            return {}
        tags = load_rhetorical_tags(tags_path)
        if not tags:
            return {}
        match = None
        idx = item.get("index")
        start = _finite(item.get("start", item.get("slot_start")), -1.0)
        for row in tags:
            if idx is not None and row.get("index") == idx:
                match = row
                break
        if match is None and start >= 0:
            for row in tags:
                try:
                    if float(row.get("start", -1)) - 0.25 <= start <= float(row.get("end", -1)) + 0.25:
                        match = row
                        break
                except Exception:
                    continue
        if not match:
            return {}
        intent = str(match.get("acting_intent") or "neutral_statement")
        if intent == "neutral_statement":
            return {}
        guidance = {
            "rhetorical_question": "The source delivery is a rhetorical question: keep the challenge/indignation, do not turn it into a literal information question.",
            "bitter_sarcasm": "The source delivery is bitter sarcasm: preserve the mocking double meaning and flat contempt; do not translate it as sincere praise.",
            "urgent_warning": "The source delivery is an urgent warning: keep alarm, compressed urgency and direct address.",
            "solemn_oath": "The source delivery is a solemn oath: keep gravity, slow weight and formal register.",
        }.get(intent, "")
        if not guidance:
            return {}
        return {
            "rhetorical_prosody_context": {
                "acting_intent": intent,
                "guidance": guidance,
            }
        }
    except Exception:
        return {}


# ===========================================================================
# Engine 3 - addressee gaze / head orientation (Stage 3 -> Stages 5/8)
# ===========================================================================
GAZE_ORIENTATIONS = ("facing_camera", "turned_left", "turned_right", "turned_away", "unknown")

_NOSE_IDX = 1
_LEFT_EAR_IDX = 234
_RIGHT_EAR_IDX = 454


def _landmark_xy(landmarks: Any, idx: int):
    try:
        if landmarks is None:
            return None
        if isinstance(landmarks, dict):
            pt = landmarks.get(idx, landmarks.get(str(idx)))
        else:
            if idx >= len(landmarks):
                return None
            pt = landmarks[idx]
        if isinstance(pt, dict):
            return _finite(pt.get("x"), -1.0), _finite(pt.get("y"), -1.0)
        if isinstance(pt, (list, tuple)) and len(pt) >= 2:
            return _finite(pt[0], -1.0), _finite(pt[1], -1.0)
        return None
    except Exception:
        return None


def classify_head_orientation(
    landmarks: Any = None, bbox: Any = None, frame_width: Any = None
) -> tuple[str, float]:
    """Estimate head yaw from face landmarks (never raises).

    Returns (orientation, yaw_ratio).  yaw_ratio is the nose offset from
    the ear-midpoint scaled by ear span: near 0 = facing camera,
    strongly positive = turned toward image right, strongly negative =
    turned toward image left.  A very narrow visible face (small ear
    span / narrow bbox) is treated as turned away (profile/back).
    """
    try:
        aspect = None
        if bbox is not None:
            try:
                bb = [float(v) for v in bbox]
                if len(bb) == 4 and bb[2] > bb[0] and bb[3] > bb[1]:
                    aspect = (bb[2] - bb[0]) / max(1e-9, bb[3] - bb[1])
            except Exception:
                aspect = None
        nose = _landmark_xy(landmarks, _NOSE_IDX)
        left_ear = _landmark_xy(landmarks, _LEFT_EAR_IDX)
        right_ear = _landmark_xy(landmarks, _RIGHT_EAR_IDX)
        if nose is None or left_ear is None or right_ear is None:
            if aspect is not None and aspect < 0.5:
                return "turned_away", 0.0
            return "unknown", 0.0
        ear_span = abs(right_ear[0] - left_ear[0])
        mid_ear_x = (left_ear[0] + right_ear[0]) / 2.0
        if ear_span < 0.03 and aspect is not None and aspect < 0.65:
            return "turned_away", 0.0
        if ear_span < 1e-6:
            return "turned_away", 0.0
        yaw = (nose[0] - mid_ear_x) / ear_span
        yaw = float(np.clip(yaw, -2.0, 2.0)) if np is not None else yaw
        if yaw > 0.22:
            return "turned_right", round(yaw, 4)
        if yaw < -0.22:
            return "turned_left", round(yaw, 4)
        return "facing_camera", round(yaw, 4)
    except Exception:
        return "unknown", 0.0


def orientation_from_face_records(records: Any) -> tuple[str, float]:
    """Majority orientation across face records in a cue window."""
    try:
        labels: dict[str, int] = {}
        yaw_sum = 0.0
        yaw_n = 0
        for rec in records or []:
            if not isinstance(rec, dict):
                continue
            label, yaw = classify_head_orientation(
                rec.get("landmarks"), rec.get("bbox"), rec.get("frame_width")
            )
            if label == "unknown":
                continue
            labels[label] = labels.get(label, 0) + 1
            yaw_sum += yaw
            yaw_n += 1
        if not labels:
            return "unknown", 0.0
        best = max(labels.items(), key=lambda kv: kv[1])[0]
        return best, round(yaw_sum / max(1, yaw_n), 4)
    except Exception:
        return "unknown", 0.0


def addressee_guidance(orientation: Any) -> str:
    """Stage-5 tum/aap disambiguation hint for a gaze orientation."""
    label = str(orientation or "unknown")
    if label == "turned_left":
        return (
            "The on-screen speaker is turned to screen-left: the line "
            "addresses the interlocutor on that side. Keep the established "
            "addressee's tum/aap/tu register for that person; do not "
            "redirect the address to a different character."
        )
    if label == "turned_right":
        return (
            "The on-screen speaker is turned to screen-right: the line "
            "addresses the interlocutor on that side. Keep the established "
            "addressee's tum/aap/tu register for that person; do not "
            "redirect the address to a different character."
        )
    if label == "turned_away":
        return (
            "The on-screen speaker is turned away/off-camera: the line is "
            "shouted or called toward someone off-screen. Keep direct "
            "address (tum/aap) aimed off-camera and preserve the called-out "
            "urgency."
        )
    if label == "facing_camera":
        return (
            "The on-screen speaker faces the camera/audience: keep direct "
            "second-person address aimed at the viewer interlocutor."
        )
    return ""


def load_gaze_orientation_map(map_path: Any = None) -> list[dict]:
    try:
        path = map_path
        if path is None:
            dirs = _stage_dirs()
            dia = dirs.get("diarization")
            path = (Path(dia) / "gaze_orientation_map.json") if dia else None
        data = _load_json(path)
        if isinstance(data, dict):
            rows = data.get("rows") or data.get("orientations") or []
        elif isinstance(data, list):
            rows = data
        else:
            rows = []
        return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []
    except Exception:
        return []


def gaze_prompt_context(item: Any, map_path: Any = None) -> dict:
    """Stage-5 prompt fragment from the gaze map (or an item tag)."""
    try:
        if not isinstance(item, dict):
            return {}
        label = str(item.get("gaze_orientation") or item.get("head_orientation") or "")
        if not label or label == "unknown":
            rows = load_gaze_orientation_map(map_path)
            idx = item.get("index")
            for row in rows:
                if idx is not None and row.get("index") == idx:
                    label = str(row.get("gaze_orientation") or row.get("orientation") or "")
                    break
        guidance = addressee_guidance(label)
        if not guidance:
            return {}
        return {
            "addressee_gaze_context": {
                "gaze_orientation": label,
                "guidance": guidance,
            }
        }
    except Exception:
        return {}


def _high_shelf_fft(segment: Any, sr: int, corner_hz: float, gain_db: float) -> Any:
    """Zero-phase high-shelf applied to a mono segment via FFT gain curve."""
    try:
        x = np.asarray(segment, dtype=np.float64).reshape(-1)
        if x.size == 0 or int(sr or 0) <= 0:
            return np.asarray(segment, dtype=np.float32)
        spec = np.fft.rfft(x)
        freqs = np.fft.rfftfreq(x.size, d=1.0 / int(sr))
        gain_lin = 10.0 ** (float(gain_db) / 20.0)
        lo = max(1.0, float(corner_hz) * 0.7)
        hi = max(lo + 1.0, float(corner_hz) * 1.4)
        curve = np.ones_like(freqs)
        trans = (freqs > lo) & (freqs < hi)
        frac = (freqs[trans] - lo) / (hi - lo)
        smooth = 0.5 - 0.5 * np.cos(np.pi * frac)
        curve[trans] = 1.0 + (gain_lin - 1.0) * smooth
        curve[freqs >= hi] = gain_lin
        out = np.fft.irfft(spec * curve, n=x.size)
        return np.nan_to_num(out, copy=False).astype(np.float32)
    except Exception:
        return np.asarray(segment, dtype=np.float32)


def apply_air_rolloff(
    audio: Any, sample_rate: int, start: float, end: float,
    gain_db: float = -1.8, corner_hz: float = 4200.0,
) -> Any:
    """Off-axis air roll-off for one turned-away window (shape preserved)."""
    original = _shape_preserving(audio)
    try:
        if original is None:
            return original
        sr = int(sample_rate or 0)
        if sr <= 0:
            return original
        i0 = max(0, int(round(_finite(start, -1.0) * sr)))
        i1 = min(original.shape[0], int(round(_finite(end, -1.0) * sr)))
        if i1 - i0 < int(0.02 * sr):
            return original
        out = np.array(original, dtype=np.float32, copy=True)
        edge = min(i1 - i0, int(0.03 * sr))
        for ch in range(out.shape[1] if out.ndim == 2 else 1):
            seg = out[i0:i1, ch] if out.ndim == 2 else out[i0:i1]
            filtered = _high_shelf_fft(seg, sr, corner_hz, gain_db)
            if filtered.shape != seg.shape:
                continue
            blend = np.ones(len(seg), dtype=np.float32)
            if edge > 0:
                ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
                blend[:edge] = ramp
                blend[-edge:] = ramp[::-1]
            mixed = seg * (1.0 - blend) + filtered * blend
            if out.ndim == 2:
                out[i0:i1, ch] = mixed
            else:
                out[i0:i1] = mixed
        return np.nan_to_num(out, copy=False).astype(np.float32)
    except Exception as exc:
        _warn(f"air roll-off failed (passthrough): {type(exc).__name__}: {exc}")
        return original


# ===========================================================================
# Engine 4 - vocal-state timbre shift (Stage 4 -> Stage 6)
# ===========================================================================
VOCAL_STATE_PARAMS: dict[str, dict[str, float]] = {
    "battle_exhaustion": {
        "pitch_shift_semitones": -0.7,
        "cadence_factor": 0.96,
        "breathiness": 0.35,
        "shelf_db": -1.0,
    },
    "weeping_grief": {
        "pitch_shift_semitones": -0.4,
        "cadence_factor": 0.98,
        "breathiness": 0.65,
        "shelf_db": -0.5,
    },
    "calm_court": {
        "pitch_shift_semitones": 0.0,
        "cadence_factor": 1.0,
        "breathiness": 0.05,
        "shelf_db": 0.0,
    },
}

_STATE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "battle_exhaustion": (
        "battle", "war", "fight", "exhaust", "blood", "attack", "wound",
        "युद्ध", "लड़ाई", "थक", "खून",
    ),
    "weeping_grief": (
        "weep", "grief", "cry", "tears", "mourn", "sorrow", "sob",
        "रोना", "आँसू", "शोक", "दुख",
    ),
    "calm_court": (
        "court", "calm", "peace", "darbar", "sabha", "दरबार", "शांति",
    ),
}


def infer_vocal_state(texts: Any, scene_tone: Any = "") -> str:
    """Infer a scene-level physical vocal state from line text/tone."""
    try:
        blob = " ".join(str(t) for t in (texts or []) if t is not None)
        blob = (blob + " " + str(scene_tone or "")).casefold()
        scores = {state: 0 for state in _STATE_KEYWORDS}
        for state, words in _STATE_KEYWORDS.items():
            for w in words:
                if w.casefold() in blob:
                    scores[state] += 1
        best = max(scores.items(), key=lambda kv: kv[1])
        if best[1] <= 0:
            return "calm_court"
        return str(best[0])
    except Exception:
        return "calm_court"


def vocal_state_params(state: Any) -> dict:
    try:
        params = dict(VOCAL_STATE_PARAMS.get(str(state or ""), VOCAL_STATE_PARAMS["calm_court"]))
        return params
    except Exception:
        return dict(VOCAL_STATE_PARAMS["calm_court"])


def build_vocal_state_map(items: Any, scene_tones: Any = None) -> dict:
    """Per-speaker vocal-state map from subtitle items."""
    try:
        by_speaker: dict[str, list[str]] = {}
        tones: dict[str, list[str]] = {}
        tones = dict(scene_tones or {}) if isinstance(scene_tones, dict) else {}
        for item in items or []:
            if not isinstance(item, dict):
                continue
            spk = str(item.get("speaker_id") or item.get("speaker") or "spk1")
            text = item.get("text") or item.get("source_text") or ""
            by_speaker.setdefault(spk, []).append(str(text))
        out: dict[str, Any] = {}
        for spk, texts in by_speaker.items():
            state = infer_vocal_state(texts, tones.get(spk, ""))
            out[spk] = {
                "vocal_state": state,
                "params": vocal_state_params(state),
                "line_count": len(texts),
            }
        return out
    except Exception as exc:
        _warn(f"vocal state map failed: {type(exc).__name__}: {exc}")
        return {}


def load_vocal_state_map(map_path: Any = None) -> dict:
    try:
        path = map_path
        if path is None:
            dirs = _stage_dirs()
            prof = dirs.get("profile")
            path = (Path(prof) / "vocal_state_map.json") if prof else None
        data = _load_json(path)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def apply_breathiness(audio: Any, sample_rate: int, amount: float) -> Any:
    """Add subtle shaped breath noise under voiced energy (shape kept)."""
    original = _shape_preserving(audio)
    try:
        if original is None:
            return original
        amt = float(np.clip(_finite(amount, 0.0), 0.0, 1.0))
        if amt <= 0.01:
            return original
        mono = original.mean(axis=1) if original.ndim == 2 else original
        rng = np.random.default_rng(21)
        noise = rng.standard_normal(len(mono)).astype(np.float32)
        # gentle high-pass character via first difference, renormalised
        shaped = np.diff(np.concatenate([[0.0], noise])).astype(np.float32)
        peak = float(np.max(np.abs(shaped))) if shaped.size else 0.0
        if peak > 0:
            shaped = shaped / peak
        hop = max(1, int(0.02 * int(sample_rate or 48000)))
        frames = max(1, len(mono) // hop)
        rms = np.sqrt(
            np.mean(np.square(mono[: frames * hop].reshape(frames, hop).astype(np.float64)), axis=1)
        )
        env_blocks = np.clip(rms / 0.15, 0.0, 1.0)
        env = _interp_gain(env_blocks, len(mono), hop)
        add = shaped * env * (0.018 * amt)
        if original.ndim == 2:
            out = original.copy()
            out[:, 0] += add
            out[:, 1] += add * 0.9
        else:
            out = original + add
        return np.nan_to_num(out, copy=False).astype(np.float32)
    except Exception as exc:
        _warn(f"breathiness failed (passthrough): {type(exc).__name__}: {exc}")
        return original


# ===========================================================================
# Engine 5 - syntactic lip reordering prompt (Stage 5)
# ===========================================================================
_PAUSE_CHARS = (",", ";", "—", "–", "…", "...", "|", "।", "?", "!")


def internal_pause_fractions(text: Any) -> list[float]:
    """Normalized character positions of internal clause pauses."""
    try:
        s = str(text or "")
        if len(s) < 4:
            return []
        out: list[float] = []
        i = 0
        while i < len(s):
            if s[i : i + 3] == "...":
                out.append(round(i / len(s), 4))
                i += 3
                continue
            if s[i] in _PAUSE_CHARS:
                out.append(round(i / len(s), 4))
            i += 1
        # drop trailing-only punctuation
        return [p for p in out if 0.03 <= p <= 0.97]
    except Exception:
        return []


def syntactic_lip_reordering_context(item: Any) -> dict:
    """Stage-5 prompt fragment aligning clause breaks to source pauses."""
    try:
        if not isinstance(item, dict):
            return {}
        text = item.get("source_text") or item.get("text") or item.get("source") or ""
        pauses = internal_pause_fractions(text)
        try:
            dur = float(item.get("end", 0) or 0) - float(item.get("start", 0) or 0)
        except Exception:
            dur = 0.0
        if not pauses and dur < 1.5:
            return {}
        return {
            "syntactic_lip_reordering": {
                "source_pause_fractions": pauses,
                "guidance": (
                    "When the source word order differs from Hindi/Urdu SOV, "
                    "reorder clauses freely, but align the translated "
                    "clause breaks and breath pauses to the source pause "
                    "positions above and place the emotional key word where "
                    "the actor's emphasis falls, so translated pauses occur "
                    "when the on-screen actor actually pauses to breathe."
                ),
            }
        }
    except Exception:
        return {}


# ===========================================================================
# Engine 6 - micro-cadence stabilizer (Stage 6)
# ===========================================================================
def f0_statistics(audio: Any, sample_rate: int) -> dict:
    try:
        mono = _as_mono(audio)
        sr = int(sample_rate or 0)
        out = {"f0_mean_hz": 0.0, "f0_std_hz": 0.0, "voiced_seconds": 0.0, "voiced_frames": 0}
        if mono is None or sr <= 0:
            return out
        small, dsr = _downsample_mono(mono, sr, 16000)
        if small is None:
            return out
        contour = f0_contour(mono, sr)
        f0 = np.asarray(contour.get("f0") or [], dtype=np.float64)
        voiced = f0[f0 > 0] if f0.size else np.zeros(0)
        if voiced.size:
            out["f0_mean_hz"] = round(float(np.mean(voiced)), 2)
            out["f0_std_hz"] = round(float(np.std(voiced)), 3)
            out["voiced_frames"] = int(voiced.size)
            out["voiced_seconds"] = round(float(voiced.size) * 0.010, 4)
        return out
    except Exception:
        return {"f0_mean_hz": 0.0, "f0_std_hz": 0.0, "voiced_seconds": 0.0, "voiced_frames": 0}


def detect_monotone_flattening(
    audio: Any, sample_rate: int, min_voiced_sec: float = 2.5, max_std_hz: float = 8.0
) -> dict:
    try:
        stats = f0_statistics(audio, sample_rate)
        is_mono = bool(
            stats["voiced_seconds"] > float(min_voiced_sec)
            and stats["voiced_frames"] >= 10
            and stats["f0_std_hz"] < float(max_std_hz)
        )
        return {"is_monotone": is_mono, **stats, "threshold_std_hz": float(max_std_hz)}
    except Exception:
        return {"is_monotone": False, "f0_std_hz": 0.0, "voiced_seconds": 0.0, "voiced_frames": 0}


def detect_glottal_glitches(audio: Any, sample_rate: int) -> dict:
    """Count abrupt mid-word energy dropouts (drop >18 dB, recover <60 ms)."""
    try:
        mono = _as_mono(audio)
        sr = int(sample_rate or 0)
        if mono is None or sr <= 0:
            return {"glitch_count": 0, "glitch_times_sec": []}
        hop = max(1, int(0.010 * sr))
        frames = len(mono) // hop
        if frames < 8:
            return {"glitch_count": 0, "glitch_times_sec": []}
        rms = np.sqrt(
            np.mean(np.square(mono[: frames * hop].reshape(frames, hop).astype(np.float64)), axis=1)
        )
        db = 20.0 * np.log10(np.maximum(rms, 1e-12))
        times: list[float] = []
        for i in range(2, frames - 2):
            if db[i] < db[i - 1] - 18.0 and db[i] < -45.0:
                j = i + 1
                while j < min(frames, i + 6) and db[j] < db[i - 1] - 10.0:
                    j += 1
                if j < frames and db[j] >= db[i - 1] - 10.0:
                    t = round(i * hop / sr, 3)
                    if not times or t - times[-1] > 0.1:
                        times.append(t)
        return {"glitch_count": len(times), "glitch_times_sec": times[:32]}
    except Exception:
        return {"glitch_count": 0, "glitch_times_sec": []}


def apply_micro_cadence_variation(audio: Any, sample_rate: int, amount: float = 0.03) -> Any:
    """Length-locked smooth micro-warp breaking monotone F0 flattening.

    Each 100 ms chunk is resampled by a smoothly varying factor
    (1 + amount*sin(...)) and cropped/padded back to chunk length with
    10 ms crossfades, so pitch/cadence wobbles subtly while total
    duration and sync are preserved exactly.
    """
    original = _shape_preserving(audio)
    try:
        if original is None:
            return original
        sr = int(sample_rate or 0)
        if sr <= 0:
            return original
        amt = float(np.clip(_finite(amount, 0.03), 0.0, 0.08))
        if amt <= 0:
            return original
        stereo = original.ndim == 2
        mono = original.mean(axis=1) if stereo else original
        n = len(mono)
        chunk = max(256, int(0.10 * sr))
        fade = max(1, int(0.01 * sr))
        out_mono = np.array(mono, dtype=np.float64, copy=True)
        pos = 0
        ci = 0
        while pos < n:
            end = min(n, pos + chunk)
            seg = mono[pos:end].astype(np.float64)
            if len(seg) >= 16:
                factor = 1.0 + amt * math.sin(2.0 * math.pi * (pos / sr) / 1.7)
                m = max(2, int(round(len(seg) * factor)))
                xs = np.linspace(0.0, len(seg) - 1, m)
                warped = np.interp(xs, np.arange(len(seg)), seg)
                if len(warped) >= len(seg):
                    warped = warped[: len(seg)]
                else:
                    warped = np.pad(warped, (0, len(seg) - len(warped)), mode="edge")
                # crossfade only the interior chunk (guard overlap joins)
                blended = warped.copy()
                if pos > 0 and fade > 0:
                    r = np.linspace(0.0, 1.0, min(fade, len(seg)), dtype=np.float64)
                    blended[: len(r)] = out_mono[pos : pos + len(r)] * (1 - r) + blended[: len(r)] * r
                out_mono[pos:end] = blended
            pos = end
            ci += 1
        if stereo:
            # apply the same warp delta derived on mono to both channels
            delta = (out_mono - mono.astype(np.float64)).astype(np.float32)
            out = original.copy()
            out[:, 0] += delta
            if out.shape[1] > 1:
                out[:, 1] += delta
            return np.nan_to_num(out, copy=False).astype(np.float32)
        return np.nan_to_num(out_mono, copy=False).astype(np.float32)
    except Exception as exc:
        _warn(f"micro cadence variation failed (passthrough): {type(exc).__name__}: {exc}")
        return original


def micro_cadence_repair_report(audio: Any, sample_rate: int) -> dict:
    try:
        mono = detect_monotone_flattening(audio, sample_rate)
        glitch = detect_glottal_glitches(audio, sample_rate)
        needs = bool(mono.get("is_monotone") or int(glitch.get("glitch_count", 0) or 0) > 0)
        return {
            "needs_repair": needs,
            "monotone": mono,
            "glitches": glitch,
            "recommended": "resynth_with_cadence_conditioning" if needs else "none",
            "fallback_repair": "length_locked_micro_cadence_variation",
        }
    except Exception:
        return {"needs_repair": False, "recommended": "none"}


def stabilize_micro_cadence_file(
    path: Any, resynth_callback: Optional[Callable] = None
) -> dict:
    """Scan one TTS wav; re-synthesize via callback when monotone, else
    apply the deterministic length-locked micro-warp repair in place."""
    report: dict[str, Any] = {"status": "skipped", "applied": False}
    try:
        audio, rate, subtype = _read_wav(path)
        if audio is None or rate <= 0:
            report["status"] = "read_failed"
            return report
        rep = micro_cadence_repair_report(audio, rate)
        report.update(rep)
        if not rep.get("needs_repair"):
            report["status"] = "healthy"
            return report
        repaired = None
        mode = "micro_warp"
        if resynth_callback is not None:
            try:
                candidate = resynth_callback(str(path))
                cand = _shape_preserving(candidate) if candidate is not None else None
                if cand is not None and cand.shape == audio.shape and np.isfinite(cand).all():
                    repaired = cand
                    mode = "resynthesized"
            except Exception as exc:
                _warn(f"micro cadence resynthesis callback failed: {type(exc).__name__}: {exc}")
        if repaired is None:
            repaired = apply_micro_cadence_variation(audio, rate)
            mode = "micro_warp"
        if repaired is not None and repaired.shape == audio.shape and np.isfinite(repaired).all():
            if _write_wav_atomic(path, repaired, rate, subtype):
                report["status"] = "repaired"
                report["applied"] = True
                report["repair_mode"] = mode
            else:
                report["status"] = "write_failed_passthrough"
        else:
            report["status"] = "repair_shape_mismatch_passthrough"
        return report
    except Exception as exc:
        _warn(f"micro cadence file stabilize failed: {type(exc).__name__}: {exc}")
        report["status"] = f"failed:{type(exc).__name__}"
        return report


# ===========================================================================
# Engine 7 - syllable-nucleus anchor warping (Stage 7)
# ===========================================================================
NUCLEUS_WARP_MIN_RATE = 0.92
NUCLEUS_WARP_MAX_RATE = 1.18


def locate_syllable_nuclei(audio: Any, sample_rate: int) -> list[float]:
    """Vowel-energy peaks (syllable nuclei) in seconds."""
    try:
        mono = _as_mono(audio)
        sr = int(sample_rate or 0)
        if mono is None or sr <= 0:
            return []
        hop = max(1, int(0.010 * sr))
        frames = len(mono) // hop
        if frames < 5:
            return []
        rms = np.sqrt(
            np.mean(np.square(mono[: frames * hop].reshape(frames, hop).astype(np.float64)), axis=1)
        )
        # smooth ~30 ms
        ker = np.ones(3, dtype=np.float64) / 3.0
        smooth = np.convolve(rms, ker, mode="same")
        if float(np.max(smooth)) <= 1e-9:
            return []
        thresh = max(float(np.percentile(smooth, 60)) * 1.15, float(np.max(smooth)) * 0.35)
        peaks: list[float] = []
        for i in range(1, frames - 1):
            if smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1] and smooth[i] > thresh:
                t = i * hop / sr
                if peaks and t - peaks[-1] < 0.08:
                    continue
                peaks.append(round(float(t), 4))
        return peaks
    except Exception:
        return []


def apply_nucleus_anchor_warp(audio: Any, sample_rate: int, rate: float) -> Any:
    """Non-linear warp: consonant onsets anchored, vowel tails/gaps absorb.

    Overall duration scales by 1/rate with rate clamped to [0.92, 1.18];
    locally the speed factor dips just before each syllable nucleus
    (preserving consonant sharpness) and rises in the vowel tail.
    """
    original = _shape_preserving(audio)
    try:
        if original is None:
            return original
        sr = int(sample_rate or 0)
        if sr <= 0 or len(original) < int(0.05 * sr):
            return original
        r = float(np.clip(_finite(rate, 1.0), NUCLEUS_WARP_MIN_RATE, NUCLEUS_WARP_MAX_RATE))
        if abs(r - 1.0) < 0.005:
            return np.array(original, dtype=np.float32, copy=True)
        stereo = original.ndim == 2
        mono = original.mean(axis=1) if stereo else original
        n = len(mono)
        nuclei = locate_syllable_nuclei(mono, sr)
        hop = 256
        grid = np.arange(0, n, hop, dtype=np.float64)
        if grid.size < 2:
            grid = np.array([0.0, float(n - 1)])
        t_grid = grid / sr
        speed = np.ones_like(t_grid)
        for nc in nuclei:
            onset = nc - 0.05
            tail = nc + 0.09
            speed -= 0.15 * np.exp(-((t_grid - onset) / 0.03) ** 2)
            speed += 0.25 * np.exp(-((t_grid - tail) / 0.06) ** 2)
        speed = np.clip(speed, 0.80, 1.30)
        # output time as function of input position: integral dx/speed
        dt = np.gradient(grid) / np.maximum(speed, 1e-6)
        out_times = np.concatenate([[0.0], np.cumsum(dt[1:])]) if len(dt) > 1 else np.array([0.0, float(n)])
        target_total = n / r
        if out_times[-1] <= 0:
            return original
        out_times = out_times * (target_total / out_times[-1])
        out_len = max(1, int(round(target_total)))
        out_pos = np.linspace(0.0, out_times[-1], out_len)
        in_pos = np.interp(out_pos, out_times, grid)
        xs = np.arange(n, dtype=np.float64)
        if stereo:
            chans = []
            for ch in range(original.shape[1]):
                chans.append(np.interp(in_pos, xs, original[:, ch].astype(np.float64)).astype(np.float32))
            out = np.stack(chans, axis=1)
        else:
            out = np.interp(in_pos, xs, mono.astype(np.float64)).astype(np.float32)
        out = np.nan_to_num(out, copy=False).astype(np.float32)
        return out
    except Exception as exc:
        _warn(f"nucleus anchor warp failed (passthrough): {type(exc).__name__}: {exc}")
        return original


# ===========================================================================
# Engine 8 - early-reflection glue (Stage 8)
# ===========================================================================
EARLY_REFLECTION_EXCLUDED_SCENES = frozenset(
    {"inner_monologue_vo", "inner_monologue", "conspiracy_whisper_scene", "conspiracy_whisper"}
)
EARLY_REFLECTION_TAPS_DEFAULT = ((0.012, -24.0), (0.019, -27.0), (0.027, -25.0), (0.038, -30.0))


def is_reflection_excluded(scene_type: Any) -> bool:
    try:
        return str(scene_type or "").strip().casefold() in EARLY_REFLECTION_EXCLUDED_SCENES
    except Exception:
        return False


def early_reflection_taps(distance_m: Any = None) -> list[tuple[float, float]]:
    """Deterministic scene-calibrated taps: (delay_sec, gain_db)."""
    try:
        dist = _finite(distance_m, 2.5)
        scale = float(np.clip(1.0 + (dist - 2.5) * 0.04, 0.9, 1.12)) if np is not None else 1.0
        taps = []
        for delay, gain_db in EARLY_REFLECTION_TAPS_DEFAULT:
            taps.append((round(float(np.clip(delay * scale, 0.012, 0.038)), 4), round(float(gain_db), 2)))
        return taps
    except Exception:
        return [(float(d), float(g)) for d, g in EARLY_REFLECTION_TAPS_DEFAULT]


def apply_early_reflections(
    audio: Any,
    sample_rate: int,
    taps: Any = None,
    excluded_windows: Any = None,
) -> Any:
    """Add subtle discrete early reflections (shape preserved).

    Excluded windows (inner-monologue / conspiracy-whisper scenes) keep
    the dry signal via a 20 ms crossfade at their edges.
    """
    original = _shape_preserving(audio)
    try:
        if original is None:
            return original
        sr = int(sample_rate or 0)
        if sr <= 0:
            return original
        use_taps = list(taps) if taps else early_reflection_taps()
        stereo = original.ndim == 2
        n_ch = original.shape[1] if stereo else 1
        wet = np.array(original, dtype=np.float64, copy=True)
        for ch in range(n_ch):
            src = original[:, ch].astype(np.float64) if stereo else original.astype(np.float64)
            acc = np.array(src, dtype=np.float64, copy=True)
            for k, (delay, gain_db) in enumerate(use_taps):
                extra = 0.002 if (stereo and ch == 1) else 0.0
                shift = int(round((float(delay) + extra) * sr))
                if shift <= 0 or shift >= len(src):
                    continue
                g = 10.0 ** (float(gain_db) / 20.0)
                if stereo and ch == 1 and k % 2 == 1:
                    g = -g
                acc[shift:] += src[:-shift] * g
            if stereo:
                wet[:, ch] = acc
            else:
                wet = acc
        out = wet.astype(np.float32)
        # restore dry signal inside excluded windows
        windows: list[tuple[float, float]] = []
        if excluded_windows:
            for w in excluded_windows:
                try:
                    if isinstance(w, dict):
                        if is_reflection_excluded(w.get("scene_type") or w.get("scene") or "") or w.get(
                            "inner_monologue_vo"
                        ):
                            windows.append((float(w.get("start", -1)), float(w.get("end", -1))))
                    else:
                        windows.append((float(w[0]), float(w[1])))
                except Exception:
                    continue
        for a, b in windows:
            i0 = max(0, int(round(a * sr)))
            i1 = min(len(out), int(round(b * sr)))
            if i1 - i0 < 1:
                continue
            edge = min(i1 - i0, int(0.02 * sr))
            if stereo:
                seg_wet = out[i0:i1].copy()
                seg_dry = original[i0:i1]
                blend = np.zeros(i1 - i0, dtype=np.float32)
                if edge > 0:
                    ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
                    blend[:edge] = ramp
                    blend[-edge:] = ramp[::-1]
                out[i0:i1] = seg_wet * blend[:, None] + seg_dry * (1.0 - blend[:, None])
            else:
                seg_wet = out[i0:i1].copy()
                seg_dry = original[i0:i1]
                blend = np.zeros(i1 - i0, dtype=np.float32)
                if edge > 0:
                    ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
                    blend[:edge] = ramp
                    blend[-edge:] = ramp[::-1]
                out[i0:i1] = seg_wet * blend + seg_dry * (1.0 - blend)
        if out.shape != original.shape or not np.isfinite(out).all():
            return original
        return np.nan_to_num(out, copy=False).astype(np.float32)
    except Exception as exc:
        _warn(f"early reflections failed (passthrough): {type(exc).__name__}: {exc}")
        return original


# ===========================================================================
# Engine 9 - psychoacoustic final limiter (Stage 9)
# ===========================================================================
PSYCHO_CEILING_DBTP = -1.5
PSYCHO_RMS_WINDOW_MS = 12.0
PSYCHO_LOOKAHEAD_MS = 1.5


def true_peak_estimate(audio: Any) -> float:
    """4x linear-interpolation oversampled peak estimate (linear)."""
    try:
        mono = _as_mono(audio)
        if mono is None:
            return 0.0
        if len(mono) < 4:
            return float(np.max(np.abs(mono))) if mono.size else 0.0
        # process in blocks to bound memory on long episodes
        peak = 0.0
        block = 1 << 18
        for start in range(0, len(mono), block):
            seg = mono[start : start + block].astype(np.float64)
            if len(seg) < 2:
                peak = max(peak, float(np.max(np.abs(seg))) if seg.size else 0.0)
                continue
            up = np.interp(np.linspace(0, len(seg) - 1, (len(seg) - 1) * 4 + 1), np.arange(len(seg)), seg)
            peak = max(peak, float(np.max(np.abs(up))))
        # parabolic inter-sample peaks exceed linear interp slightly
        return float(peak * 1.03)
    except Exception:
        return 0.0


def apply_psychoacoustic_limiter(
    audio: Any,
    sample_rate: int,
    ceiling_dbtp: float = PSYCHO_CEILING_DBTP,
    rms_window_ms: float = PSYCHO_RMS_WINDOW_MS,
    lookahead_ms: float = PSYCHO_LOOKAHEAD_MS,
    release_ms: float = 60.0,
) -> tuple[Any, dict]:
    """Two-stage limiter: 12 ms RMS levelling + look-ahead brickwall.

    The look-ahead peak stage guarantees the sample ceiling after its
    gain pass (verified with an oversampled true-peak estimate and a
    final safety scale), while the RMS stage gently levels program
    loudness so transients (sword clashes, shouts) survive without
    pumping the ambience bed.
    """
    original = _shape_preserving(audio)
    report = {
        "status": "passthrough",
        "ceiling_dbtp": float(ceiling_dbtp),
        "before_peak_dbfs": -160.0,
        "after_peak_dbfs": -160.0,
        "before_true_peak_dbtp": None,
        "after_true_peak_dbtp": None,
        "gain_reduction_db": 0.0,
    }
    try:
        if original is None or np is None:
            report["status"] = "empty_or_unavailable"
            return original, report
        sr = int(sample_rate or 0)
        if sr <= 0 or len(original) == 0:
            return original, report
        ceiling = 10.0 ** (_finite(ceiling_dbtp, -1.5) / 20.0)
        ceiling = float(np.clip(ceiling, 0.05, 0.99))
        stereo = original.ndim == 2
        mono_peak = (
            np.max(np.abs(original.astype(np.float64)), axis=1) if stereo else np.abs(original.astype(np.float64))
        )
        before_peak = float(np.max(mono_peak)) if mono_peak.size else 0.0
        report["before_peak_dbfs"] = round(20.0 * math.log10(max(before_peak, 1e-12)), 3)
        report["before_true_peak_dbtp"] = round(20.0 * math.log10(max(true_peak_estimate(original), 1e-12)), 3)
        block = 128
        n_blocks = int(math.ceil(len(original) / block))
        gains = np.ones(n_blocks, dtype=np.float64)
        rms_win = max(1, int(float(rms_window_ms) / 1000.0 * sr))
        look_blocks = max(1, int(round(float(lookahead_ms) / 1000.0 * sr / block)))
        for bi in range(n_blocks):
            s = bi * block
            e = min(len(original), s + block)
            seg_peak_env = mono_peak[s:e]
            peak_b = float(np.max(seg_peak_env)) if seg_peak_env.size else 0.0
            # RMS levelling over the 12 ms window ending at this block
            r0 = max(0, e - rms_win)
            seg_rms = float(np.sqrt(np.mean(np.square(mono_peak[r0:e])))) if e > r0 else 0.0
            gain = 1.0
            if seg_rms > 0.35:
                gain = min(gain, (0.35 / seg_rms) ** 0.5)
            # look-ahead brickwall: future peak within lookahead window
            f1 = min(len(mono_peak), e + look_blocks * block)
            future_peak = float(np.max(mono_peak[s:f1])) if f1 > s else peak_b
            if future_peak > ceiling:
                gain = min(gain, ceiling / future_peak)
            gains[bi] = float(np.clip(gain, 0.05, 1.0))
        # release smoothing: fast attack (gain drops at once), slow release up
        rel_alpha = math.exp(-(block / sr) / max(1e-6, float(release_ms) / 1000.0)) if sr else 0.9
        smoothed = np.ones_like(gains)
        cur = 1.0
        for bi in range(n_blocks):
            target = float(gains[bi])
            if target < cur:
                cur = target
            else:
                cur = cur + (target - cur) * (1.0 - rel_alpha)
            smoothed[bi] = cur
        per_sample = _interp_gain(smoothed, len(original), block)
        if stereo:
            out = (original.astype(np.float64) * per_sample[:, None]).astype(np.float32)
        else:
            out = (original.astype(np.float64) * per_sample).astype(np.float32)
        out = np.nan_to_num(out, copy=False).astype(np.float32)
        # safety: verify oversampled true peak against the ceiling
        tp = true_peak_estimate(out)
        if tp > ceiling and tp > 0:
            out = (out.astype(np.float64) * (ceiling / tp)).astype(np.float32)
        after_peak = float(np.max(np.abs(out))) if out.size else 0.0
        report["after_peak_dbfs"] = round(20.0 * math.log10(max(after_peak, 1e-12)), 3)
        report["after_true_peak_dbtp"] = round(20.0 * math.log10(max(true_peak_estimate(out), 1e-12)), 3)
        if before_peak > 0 and after_peak > 0:
            report["gain_reduction_db"] = round(20.0 * math.log10(after_peak / before_peak), 3)
        if out.shape != original.shape or not np.isfinite(out).all():
            report["status"] = "shape_or_finite_mismatch_passthrough"
            return original, report
        report["status"] = "applied"
        return out, report
    except Exception as exc:
        _warn(f"psychoacoustic limiter failed (passthrough): {type(exc).__name__}: {exc}")
        report["status"] = f"passthrough:{type(exc).__name__}"
        return original, report


def psychoacoustic_limiter_file(
    path: Any, ceiling_dbtp: float = PSYCHO_CEILING_DBTP
) -> dict:
    """Stage-9 file wrapper: limit the final mix in place (atomic)."""
    report: dict[str, Any] = {"status": "skipped"}
    try:
        audio, rate, subtype = _read_wav(path)
        if audio is None or rate <= 0:
            report["status"] = "read_failed"
            return report
        processed, rep = apply_psychoacoustic_limiter(audio, rate, ceiling_dbtp)
        report.update(rep)
        if rep.get("status") == "applied" and processed is not None:
            sub = subtype if subtype in {"PCM_16", "PCM_24", "FLOAT", "DOUBLE"} else "PCM_16"
            if _write_wav_atomic(path, processed, rate, sub):
                report["written"] = True
            else:
                report["status"] = "write_failed_passthrough"
        return report
    except Exception as exc:
        _warn(f"psychoacoustic limiter file failed: {type(exc).__name__}: {exc}")
        report["status"] = f"failed:{type(exc).__name__}"
        return report


__all__ = [
    "ROUND21_FLAGS",
    "HARMONIC_BLEED_BAND_HZ",
    "speech_intervals_from_audio",
    "apply_harmonic_bleed_guard",
    "apply_harmonic_bleed_guard_file",
    "ACTING_INTENTS",
    "f0_contour",
    "prosody_features_from_segment",
    "classify_acting_intent",
    "tag_rhetorical_prosody_rows",
    "load_rhetorical_tags",
    "rhetorical_prompt_context",
    "GAZE_ORIENTATIONS",
    "classify_head_orientation",
    "orientation_from_face_records",
    "addressee_guidance",
    "load_gaze_orientation_map",
    "gaze_prompt_context",
    "apply_air_rolloff",
    "VOCAL_STATE_PARAMS",
    "infer_vocal_state",
    "vocal_state_params",
    "build_vocal_state_map",
    "load_vocal_state_map",
    "apply_breathiness",
    "internal_pause_fractions",
    "syntactic_lip_reordering_context",
    "f0_statistics",
    "detect_monotone_flattening",
    "detect_glottal_glitches",
    "apply_micro_cadence_variation",
    "micro_cadence_repair_report",
    "stabilize_micro_cadence_file",
    "NUCLEUS_WARP_MIN_RATE",
    "NUCLEUS_WARP_MAX_RATE",
    "locate_syllable_nuclei",
    "apply_nucleus_anchor_warp",
    "EARLY_REFLECTION_EXCLUDED_SCENES",
    "EARLY_REFLECTION_TAPS_DEFAULT",
    "is_reflection_excluded",
    "early_reflection_taps",
    "apply_early_reflections",
    "PSYCHO_CEILING_DBTP",
    "true_peak_estimate",
    "apply_psychoacoustic_limiter",
    "psychoacoustic_limiter_file",
]
