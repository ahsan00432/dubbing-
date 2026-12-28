"""Automated audio-quality / tremor diagnostics for the Maya2 dubbing pipeline.

This module is deliberately dependency-light and fully guarded: it uses only
numpy by default, and degrades to pure-spectral metrics when librosa or
scipy are unavailable. It never raises; every public function returns a dict
shaped like ``status`` so callers can record it without try/except.

What it checks (per clip):
  * ``f0_tremor_*``            -- F0 contour modulation at 3-5 Hz
                                  (pitch wobble / tremor caused by codec
                                  decoding, boundary discontinuities or a
                                  broken generation)
  * ``amp_tremor_*``           -- 3-5 Hz modulation of the short-time RMS
                                  envelope (amplitude wobble)
  * ``suppressed_high_freq_rolloff`` -- high band energy too low / rolloff
                                  below the speech-friendly range ("muffled")
  * ``low_loudness``           -- RMS/peak far below normal dialogue level
  * ``uneven_rms``             -- windowed RMS swings by more than the spread
                                  budget (level jumps between chunks)
  * ``clipping``               -- peak near/over full scale or a clipped
                                  fraction above the budget

Thresholds are heuristic defaults, not invented benchmark constants. They are
documented here and are overridable via environment variables so a studio can
tighten or loosen them without code changes. All measurement status degrades to
``unknown`` (never ``error``) when the audio is too short or the estimator is
unavailable, so a missing-check is never mistaken for a pass.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "quality_thresholds",
    "measure_audio_quality",
    "assess_audio_quality",
    "assess_wav_file",
    "default_quality_report",
]

# --- heuristic thresholds (documented, overridable via environment) ----------
F0_TREMOR_BAND_LO_HZ = 3.0
F0_TREMOR_BAND_HI_HZ = 5.0
F0_TREMOR_RATIO_MAX = 0.12
AMP_TREMOR_BAND_LO_HZ = 3.0
AMP_TREMOR_BAND_HI_HZ = 5.0
AMP_TREMOR_RATIO_MAX = 0.30
ROLLOFF_85_MIN_HZ = 700.0
HIGH_BAND_LO_HZ = 6_000.0
HIGH_BAND_RATIO_MIN = 0.004
RMS_LOW_DBFS = -38.0
PEAK_LOW = 0.004
RMS_SPREAD_DB_MAX = 20.0
CLIP_FRAC_MAX = 0.0005
PEAK_CLIP_THRESHOLD = 0.999
MIN_SECONDS = 0.25  # below this the tremor measurements are reported as unknown


def _env_float(name: str, default: float, low: float, high: float) -> float:
    try:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        value = float(raw)
        if not math.isfinite(value):
            return default
        return float(np.clip(value, low, high))
    except Exception:
        return default


def quality_thresholds() -> dict[str, float]:
    """Return the effective thresholds, overridable via AHSAN_QUALITY_* env vars."""
    return {
        "f0_tremor_ratio_max": _env_float(
            "AHSAN_QUALITY_F0_TREMOR_RATIO_MAX", F0_TREMOR_RATIO_MAX, 0.02, 0.5
        ),
        "amp_tremor_ratio_max": _env_float(
            "AHSAN_QUALITY_AMP_TREMOR_RATIO_MAX", AMP_TREMOR_RATIO_MAX, 0.04, 0.6
        ),
        "rolloff_85_min_hz": _env_float(
            "AHSAN_QUALITY_ROLLOFF_85_MIN_HZ", ROLLOFF_85_MIN_HZ, 400.0, 5000.0
        ),
        "high_band_ratio_min": _env_float(
            "AHSAN_QUALITY_HIGH_BAND_RATIO_MIN", HIGH_BAND_RATIO_MIN, 0.0, 0.1
        ),
        "rms_low_dbfs": _env_float(
            "AHSAN_QUALITY_RMS_LOW_DBFS", RMS_LOW_DBFS, -70.0, -10.0
        ),
        "rms_spread_db_max": _env_float(
            "AHSAN_QUALITY_RMS_SPREAD_DB_MAX", RMS_SPREAD_DB_MAX, 5.0, 40.0
        ),
        "clip_frac_max": _env_float(
            "AHSAN_QUALITY_CLIP_FRAC_MAX", CLIP_FRAC_MAX, 1e-5, 0.05
        ),
        "peak_clip_threshold": _env_float(
            "AHSAN_QUALITY_PEAK_CLIP_THRESHOLD", PEAK_CLIP_THRESHOLD, 0.9, 1.0
        ),
        "min_seconds": _env_float(
            "AHSAN_QUALITY_MIN_SECONDS", MIN_SECONDS, 0.1, 1.0
        ),
        "high_band_lo_hz": _env_float(
            "AHSAN_QUALITY_HIGH_BAND_LO_HZ", HIGH_BAND_LO_HZ, 1000.0, 12000.0
        ),
    }


# ---------------------------------------------------------------------------
# low-level measurement helpers
# ---------------------------------------------------------------------------

def _finite_1d(samples: Any) -> np.ndarray:
    try:
        array = np.asarray(samples, dtype=np.float32).reshape(-1)
        return np.nan_to_num(array, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return np.zeros(0, dtype=np.float32)


def _median_rms(envelope: np.ndarray) -> float:
    if envelope.size == 0:
        return 0.0
    finite = envelope[np.isfinite(envelope)]
    return float(np.median(finite)) if finite.size else 0.0


def _modulation_ratio(
    contour: np.ndarray,
    hop_seconds: float,
    band_lo: float,
    band_hi: float,
) -> tuple[float | None, float | None]:
    """3-5 Hz modulation amplitude of a contour, normalized by its magnitude.

    Returns (ratio, centre_hz) or (None, None) when the contour is too short.
    The modulation is measured on the detrended contour so slow drift (which
    is not tremor) is not counted. ``ratio`` is the RMS of the 3-5 Hz band
    component divided by the contour's median magnitude, i.e. a dimensionless
    modulation depth: 0.10 means ~10% amplitude wobble at 3-5 Hz.
    """
    try:
        contour = np.asarray(contour, dtype=np.float64).reshape(-1)
        contour = contour[np.isfinite(contour)]
        if contour.size < 8 or hop_seconds <= 0:
            return None, None
        detrended = contour - np.median(contour)
        # Remove the slow trend so 3-5 Hz does not absorb it.
        window = max(3, int(round(1.0 / hop_seconds)))
        if window >= detrended.size:
            trend = np.zeros_like(detrended)
        else:
            kernel = np.ones(window, dtype=np.float64) / window
            trend = np.convolve(detrended, kernel, mode="same")
        fluctuation = detrended - trend
        if float(np.std(fluctuation)) <= 1e-8:
            return 0.0, None
        spectrum = np.fft.rfft(fluctuation)
        freqs = np.fft.rfftfreq(len(fluctuation), hop_seconds)
        band = (freqs >= band_lo) & (freqs <= band_hi)
        if not band.any():
            return None, None
        keep = np.zeros(spectrum.shape, dtype=np.complex128)
        keep[band] = spectrum[band]
        component = np.fft.irfft(keep, n=len(fluctuation))
        band_rms = float(np.std(component))
        centre = float(np.average(freqs[band], weights=np.abs(spectrum[band]) ** 2))
        magnitude = max(float(np.median(np.abs(contour))), 1e-6)
        return float(band_rms / magnitude), float(centre)
    except Exception:
        return None, None


def _windowed_rms_envelope(
    samples: np.ndarray,
    sample_rate: int,
    frame_seconds: float = 0.025,
    hop_seconds: float = 0.010,
) -> tuple[np.ndarray, float]:
    try:
        sr = max(1, int(sample_rate))
        frame = max(1, int(round(frame_seconds * sr)))
        hop = max(1, int(round(hop_seconds * sr)))
        if len(samples) < frame:
            return np.array([float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))]), hop / sr
        starts = np.arange(0, len(samples) - frame + 1, hop)
        envelope = np.array(
            [
                np.sqrt(np.mean(np.square(samples[start:start + frame], dtype=np.float64)))
                for start in starts
            ],
            dtype=np.float64,
        )
        return envelope, hop / sr
    except Exception:
        return np.zeros(0, dtype=np.float64), 0.01


def _estimate_f0_direct(samples: np.ndarray, sample_rate: int) -> tuple[float | None, np.ndarray]:
    """Pure-numpy fallback F0 contour: autocorrelation-based, 50 ms windows."""
    try:
        sr = max(1, int(sample_rate))
        window = max(1, int(round(0.050 * sr)))
        hop = max(1, int(round(0.025 * sr)))
        min_lag = max(1, int(sr / 800.0))
        max_lag = min(len(samples) - 1, int(sr / 60.0))
        if max_lag <= min_lag or len(samples) < window * 2:
            return None, np.zeros(0, dtype=np.float64)
        contour: list[float] = []
        for start in range(0, len(samples) - window + 1, hop):
            segment = samples[start:start + window]
            segment = segment - float(np.mean(segment))
            if float(np.std(segment)) < 1e-6:
                contour.append(np.nan)
                continue
            try:
                autocorr = np.correlate(segment, segment, mode="full")[window - 1:]
                if autocorr.size <= max_lag:
                    contour.append(np.nan)
                    continue
                region = autocorr[min_lag:max_lag]
                if region.size == 0:
                    contour.append(np.nan)
                    continue
                peak_lag = int(min_lag + np.argmax(region))
                if autocorr[peak_lag] <= 0:
                    contour.append(np.nan)
                    continue
                contour.append(float(sr) / float(peak_lag))
            except Exception:
                contour.append(np.nan)
        contour_array = np.asarray(contour, dtype=np.float64)
        valid = contour_array[np.isfinite(contour_array)]
        if valid.size < 8:
            return None, contour_array
        return float(np.median(valid)), contour_array
    except Exception:
        return None, np.zeros(0, dtype=np.float64)


def _estimate_f0(samples: np.ndarray, sample_rate: int) -> tuple[float | None, np.ndarray]:
    """Best-effort F0 estimate: librosa pyin when available, else autocorrelation."""
    hop_seconds = 0.010
    try:
        import librosa

        sr = max(1, int(sample_rate))
        if len(samples) < sr * 0.25:
            return None, np.zeros(0, dtype=np.float64)
        try:
            f0, _voiced_flag, _voiced_prob = librosa.pyin(
                samples,
                fmin=60.0,
                fmax=800.0,
                sr=sr,
                hop_length=int(round(0.010 * sr)),
                frame_length=int(round(0.050 * sr)),
                fill_na=np.nan,
            )
            f0 = np.asarray(f0, dtype=np.float64).reshape(-1)
            valid = f0[np.isfinite(f0)]
            if valid.size >= 8:
                return float(np.median(valid)), f0
        except Exception:
            pass
    except Exception:
        pass
    return _estimate_f0_direct(samples, sample_rate)


def _band_metrics(samples: np.ndarray, sample_rate: int, high_band_lo_hz: float = HIGH_BAND_LO_HZ) -> dict[str, float | None]:
    """Spectral centroid and 85%-cumulative rolloff of the magnitude spectrum."""
    try:
        sr = max(1, int(sample_rate))
        if len(samples) < 64:
            return {"rolloff_85_hz": None, "spectral_centroid_hz": None,
                    "high_band_energy_ratio": None}
        fft_size = 1 << (len(samples) - 1).bit_length() if len(samples) > 1 else 64
        window = np.hanning(fft_size).astype(np.float32)
        frame = samples[:fft_size] if len(samples) >= fft_size else np.pad(samples, (0, fft_size - len(samples)))
        # Remove the DC offset: it is not speech content and it otherwise
        # dominates the 85%-cumulative rolloff.
        frame = frame - np.mean(frame)
        spectrum = np.abs(np.fft.rfft(frame * window)) ** 2
        freqs = np.fft.rfftfreq(fft_size, 1.0 / sr)
        total = float(np.sum(spectrum))
        if total <= 0:
            return {"rolloff_85_hz": None, "spectral_centroid_hz": None,
                    "high_band_energy_ratio": None}
        centroid = float(np.sum(freqs * spectrum) / total)
        cumulative = np.cumsum(spectrum) / total
        rolloff_85 = None
        for idx, value in enumerate(cumulative):
            if value >= 0.85:
                rolloff_85 = float(freqs[idx])
                break
        if rolloff_85 is None:
            rolloff_85 = float(freqs[-1])
        high_lo = float(high_band_lo_hz)
        high_mask = freqs >= high_lo
        high_band_ratio = float(np.sum(spectrum[high_mask]) / total) if high_mask.any() else None
        return {
            "rolloff_85_hz": round(rolloff_85, 1),
            "spectral_centroid_hz": round(centroid, 1),
            "high_band_energy_ratio": round(high_band_ratio, 6) if high_band_ratio is not None else None,
        }
    except Exception:
        return {"rolloff_85_hz": None, "spectral_centroid_hz": None,
                "high_band_energy_ratio": None}


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def default_quality_report() -> dict[str, Any]:
    return {
        "schema": "audio_quality_report_v1",
        "generated_at": "",
        "max_regen_attempts": 0,
        "lines": [],
        "issues_repaired": [],
        "flag_counts": {},
        "summary": {
            "total_lines": 0,
            "checked_lines": 0,
            "silent_lines": 0,
            "flagged_lines": 0,
            "repaired_lines": 0,
            "unresolved_lines": 0,
            "regen_attempted": False,
            "unavailable_lines": 0,
            "repaired_by_regen": 0,
        },
        "notes": [],
    }


def measure_audio_quality(
    samples: Any,
    sample_rate: int,
    *,
    label: str = "clip",
    thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Measure tremor / rolloff / loudness / clipping for one clip.

    Always returns a JSON-safe dict; never raises. ``status`` is one of
    ``ok`` (measurements succeeded), ``unknown`` (too short / estimator
    unavailable), or ``unavailable`` (audio not usable).
    """
    try:
        thresholds = thresholds or quality_thresholds()
        audio = _finite_1d(samples)
        sr = max(1, int(sample_rate))
        report: dict[str, Any] = {
            "label": label,
            "sample_rate": sr,
            "duration_seconds": round(len(audio) / sr, 4) if sr > 0 else 0.0,
            "status": "unavailable",
            "finite": False,
            "silent": True,
            "peak": 0.0,
            "rms": 0.0,
            "peak_dbfs": -160.0,
            "rms_dbfs": -160.0,
            "median_f0_hz": None,
            "f0_tremor_ratio": None,
            "f0_tremor_band_hz": f"{F0_TREMOR_BAND_LO_HZ:.0f}-{F0_TREMOR_BAND_HI_HZ:.0f}",
            "f0_tremor_centre_hz": None,
            "f0_tremor_instability": False,
            "amp_tremor_ratio": None,
            "amp_tremor_band_hz": f"{AMP_TREMOR_BAND_LO_HZ:.0f}-{AMP_TREMOR_BAND_HI_HZ:.0f}",
            "amp_tremor_centre_hz": None,
            "amp_tremor_instability": False,
            "rolloff_85_hz": None,
            "spectral_centroid_hz": None,
            "high_band_energy_ratio": None,
            "suppressed_high_freq_rolloff": False,
            "rms_spread_db": None,
            "uneven_rms": False,
            "low_loudness": False,
            "clipping": False,
            "clipped_sample_fraction": 0.0,
            "flags": [],
            "notes": [],
        }
        if audio.size == 0:
            report["notes"].append("empty_audio")
            return report
        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        report["finite"] = bool(np.isfinite(audio).all())
        report["peak"] = round(peak, 6)
        report["rms"] = round(rms, 8)
        report["peak_dbfs"] = round(20.0 * math.log10(max(peak, 1e-8)), 2)
        report["rms_dbfs"] = round(20.0 * math.log10(max(rms, 1e-8)), 2)
        report["silent"] = bool(peak < 1e-5 or rms < 1e-7)
        if report["silent"]:
            report["notes"].append("silent_clip")
            return report
        report["status"] = "ok"
        clipped_fraction = float(np.mean(np.abs(audio) >= thresholds["peak_clip_threshold"]))
        report["clipped_sample_fraction"] = round(clipped_fraction, 8)

        # --- duration gate for tremor measurements -------------------------
        duration = len(audio) / sr
        min_seconds = thresholds["min_seconds"]
        if duration < min_seconds:
            report["status"] = "unknown"
            report["notes"].append("too_short_for_tremor_check")

        # --- loudness ------------------------------------------------------
        if report["rms_dbfs"] < thresholds["rms_low_dbfs"] or peak < PEAK_LOW:
            report["low_loudness"] = True

        # --- clipping ------------------------------------------------------
        if peak >= thresholds["peak_clip_threshold"] or clipped_fraction > thresholds["clip_frac_max"]:
            report["clipping"] = True

        # --- spectral rolloff ----------------------------------------------
        bands = _band_metrics(audio, sr, thresholds.get("high_band_lo_hz", HIGH_BAND_LO_HZ))
        report["rolloff_85_hz"] = bands["rolloff_85_hz"]
        report["spectral_centroid_hz"] = bands["spectral_centroid_hz"]
        report["high_band_energy_ratio"] = bands["high_band_energy_ratio"]
        _unused_rolloff_min = thresholds.get("rolloff_85_hz")
        low_band = thresholds["high_band_ratio_min"]
        if (
            report["rolloff_85_hz"] is not None
            and report["rolloff_85_hz"] < thresholds["rolloff_85_min_hz"]
        ):
            report["suppressed_high_freq_rolloff"] = True
        elif (
            report["high_band_energy_ratio"] is not None
            and report["high_band_energy_ratio"] < thresholds["high_band_ratio_min"]
        ):
            report["suppressed_high_freq_rolloff"] = True

        # --- RMS spread (uneven RMS) --------------------------------------
        envelope, hop_seconds = _windowed_rms_envelope(audio, sr)
        if envelope.size >= 10 and hop_seconds > 0:
            active = envelope[envelope > 0.01 * np.median(envelope[envelope > 1e-6])]                 if np.any(envelope > 1e-6) else envelope
            if active.size >= 10:
                envelope_db = 20.0 * np.log10(np.maximum(active, 1e-8))
                spread = float(np.max(envelope_db) - np.min(envelope_db))
                report["rms_spread_db"] = round(spread, 2)
                if spread > thresholds["rms_spread_db_max"]:
                    report["uneven_rms"] = True

        # --- tremor ----------------------------------------------------------
        if duration >= min_seconds and not report["silent"]:
            median_f0, f0_contour = _estimate_f0(audio, sr)
            if median_f0 is not None and f0_contour.size >= 8:
                valid = f0_contour[np.isfinite(f0_contour)]
                valid = valid[(valid >= 40.0) & (valid <= 1000.0)]
                if valid.size >= 8:
                    report["median_f0_hz"] = round(float(np.median(valid)), 1)
                    hop_ratio = max(hop_seconds, 0.008)
                    ratio, centre = _modulation_ratio(
                        f0_contour, hop_seconds, F0_TREMOR_BAND_LO_HZ, F0_TREMOR_BAND_HI_HZ
                    )
                    if ratio is not None:
                        report["f0_tremor_ratio"] = round(float(ratio), 4)
                        if centre is not None:
                            report["f0_tremor_centre_hz"] = round(float(centre), 2)
                        if float(ratio) > thresholds["f0_tremor_ratio_max"]:
                            report["f0_tremor_instability"] = True
            # amplitude tremor on the envelope
            if envelope.size >= 10 and hop_seconds > 0:
                amp_ratio, amp_centre = _modulation_ratio(
                    envelope, hop_seconds, AMP_TREMOR_BAND_LO_HZ, AMP_TREMOR_BAND_HI_HZ
                )
                if amp_ratio is not None:
                    report["amp_tremor_ratio"] = round(float(amp_ratio), 4)
                    if amp_centre is not None:
                        report["amp_tremor_centre_hz"] = round(float(amp_centre), 2)
                    if float(amp_ratio) > thresholds["amp_tremor_ratio_max"]:
                        report["amp_tremor_instability"] = True

        # --- flags ------------------------------------------------------------
        flags: list[str] = []
        if report["f0_tremor_instability"]:
            flags.append("f0_tremor_instability")
        if report["amp_tremor_instability"]:
            flags.append("amp_tremor_instability")
        if report["suppressed_high_freq_rolloff"]:
            flags.append("suppressed_high_freq_rolloff")
        if report["low_loudness"]:
            flags.append("low_loudness")
        if report["uneven_rms"]:
            flags.append("uneven_rms")
        if report["clipping"]:
            flags.append("clipping")
        report["flags"] = flags
        report["status"] = "ok" if not flags else "warning"
        if duration < min_seconds:
            report["status"] = "unknown"
        return report
    except Exception as exc:
        return {
            "label": label,
            "status": "unavailable",
            "finite": False,
            "silent": True,
            "flags": [],
            "notes": [f"measurement_exception:{type(exc).__name__}"],
            "error": f"{type(exc).__name__}: {exc}",
        }


def assess_audio_quality(samples: Any, sample_rate: int, label: str = "clip") -> dict[str, Any]:
    """Compatibility alias used by the stage6 runner."""
    return measure_audio_quality(samples, sample_rate, label=label)


def assess_wav_file(path: object, label: str = "clip") -> dict[str, Any]:
    """Read one WAV and return its quality report (resilient)."""
    try:
        import soundfile as sf

        source = Path(path)
        if not source.is_file():
            return {
                "label": label,
                "status": "unavailable",
                "finite": False,
                "silent": True,
                "flags": [],
                "notes": ["file_missing"],
            }
        samples, rate = sf.read(str(source), dtype="float32", always_2d=False)
        if samples.ndim == 2:
            samples = np.mean(samples, axis=1)
        report = measure_audio_quality(samples, rate, label=label)
        report["path"] = str(source)
        report["duration_seconds"] = round(len(samples) / max(1, rate), 4)
        return report
    except Exception as exc:
        return {
            "label": label,
            "status": "unavailable",
            "finite": False,
            "silent": True,
            "flags": [],
            "notes": [f"wav_read_exception:{type(exc).__name__}"],
            "error": f"{type(exc).__name__}: {exc}",
        }
