"""Two-pass EBU R128 loudness normalization for dialogue assembly.

Bounded, deterministic, never raises. Produces a guarded normalization path
that:
  * measures integrated loudness + true peak (pass 1, via ffmpeg ebur128),
  * applies a measured linear-gain / full two-pass loudnorm (pass 2) with a
    true-peak ceiling,
  * never over-boosts near-silent clips (skips normalization, keeps the original),
  * degrades gracefully (None / fallback) to the existing single-pass chains.

Pure decision logic (``decide_loudness_gain_db``, ``build_loudnorm_filter``) is
exposed for CPU-first unit testing; the guarded executor is only invoked from
stage9_mix with real audio files.
"""
from __future__ import annotations

import math
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

SCHEMA = "loudness_two_pass_v1"

# Skip normalization below this integrated loudness (near-silent clip; boosting
# it would be artificial and could clip the quiet noise floor).
NEAR_SILENT_FLOOR_LUFS = -60.0
# Maximum linear boost applied on purpose (dB).
DEFAULT_MAX_REBOOST_DB = 12.0


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except Exception:
        return default


def decide_loudness_gain_db(
    measured_integrated_lufs: Any,
    target_lufs: float = -16.0,
    *,
    max_reboost_db: float = DEFAULT_MAX_REBOOST_DB,
    silence_floor_lufs: float = NEAR_SILENT_FLOOR_LUFS,
    min_gain_db: float = -30.0,
) -> tuple[float | None, str]:
    """Decide the linear gain to apply (never over-boosts near-silent clips).

    Returns ``(gain_db, reason)``: ``(None, reason)`` means "skip, fall back".
    """
    measured = _safe_float(measured_integrated_lufs, None)  # type: ignore[arg-type]
    target = _safe_float(target_lufs, -16.0)
    try:
        if measured is None or not math.isfinite(float(measured)):
            return None, "no_measured_loudness"
        m = float(measured)
        if m < float(silence_floor_lufs):
            return None, "near_silent_clip_skipped_normalization"
        gain = target - m
        # never over-boost a quiet clip; cap the boost at max_reboost_db
        if gain > float(max_reboost_db):
            return float(max_reboost_db), "reboost_capped"
        if gain < float(min_gain_db):
            return float(min_gain_db), "downmix_capped"
        return round(gain, 2), "measured_linear_gain"
    except Exception:
        return None, "gain_decision_error"


def build_loudnorm_filter(
    target_lufs: float,
    true_peak_dbtp: float,
    *,
    measured_i: float | None = None,
    measured_tp: float | None = None,
    measured_lra: float | None = None,
    measured_thresh: float | None = None,
    lra: float = 11.0,
    linear: bool = True,
) -> str:
    """Build an ffmpeg loudnorm filter string.

    With full measured values this is the full two-pass recipe; without them it
    falls back to the single-pass chain (safe, always-valid).
    """
    target = _safe_float(target_lufs, -16.0)
    tp = _safe_float(true_peak_dbtp, -1.5)
    parts = [f"I={target:.1f}", f"TP={tp:.1f}", f"LRA={lra:.1f}"]
    if measured_i is not None and math.isfinite(float(measured_i)):
        parts.append(f"measured_I={float(measured_i):.2f}")
    if measured_tp is not None and math.isfinite(float(measured_tp)):
        parts.append(f"measured_TP={float(measured_tp):.2f}")
    if measured_lra is not None and math.isfinite(float(measured_lra)):
        parts.append(f"measured_LRA={float(measured_lra):.2f}")
    if measured_thresh is not None and math.isfinite(float(measured_thresh)):
        parts.append(f"measured_thresh={float(measured_thresh):.2f}")
    # Always state the mode explicitly: ffmpeg loudnorm defaults to
    # linear=true, so omitting it would silently override a dynamic choice.
    parts.append(f"linear={'true' if linear else 'false'}")
    return "loudnorm=" + ":".join(parts)


def _parse_ebur128_summary(output: str) -> dict[str, float]:
    """Parse the ebur128 summary block from ffmpeg stderr (never raises)."""
    try:
        values: dict[str, float] = {}
        m = re.search(r"Integrated loudness:\s*(?:I:\s*)?(-?[0-9.]+)\s*LUFS", output, re.IGNORECASE)
        if m is None:
            m = re.search(r"I:\s+(-?[0-9.]+)\s*LUFS", output, re.IGNORECASE | re.MULTILINE)
        if m:
            values["integrated_loudness"] = float(m.group(1))
        m = re.search(r"True peak:\s*(?:Peak:\s*)?(-?[0-9.]+)\s*dBFS\b", output, re.IGNORECASE)
        if m is None:
            m = re.search(r"Peak:\s+(-?[0-9.]+)\s*dBFS\b", output, re.IGNORECASE | re.MULTILINE)
        if m:
            values["true_peak"] = float(m.group(1))
        m = re.search(r"Threshold:\s*(-?[0-9.]+)\s*dBFS\b", output, re.IGNORECASE)
        if m:
            values["threshold"] = float(m.group(1))
        m = re.search(r"LRA:\s*(-?[0-9.]+)\s*LU\b", output, re.IGNORECASE)
        if m:
            values["lra"] = float(m.group(1))
        return values
    except Exception:
        return {}


def measure_loudness_via_ffmpeg(audio_path: Any, timeout: float = 120.0) -> dict[str, float] | None:
    """Pass-1 measurement via ffmpeg ebur128. Returns None on any failure."""
    try:
        if not shutil.which("ffmpeg"):
            return None
        path = Path(audio_path)
        if not path.is_file():
            return None
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-nostats", "-i", str(path),
                "-af", "ebur128=peak=true", "-f", "null", "-",
            ],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            return None
        values = _parse_ebur128_summary(proc.stderr or "")
        if not values:
            return None
        return values
    except Exception:
        return None


def _loudnorm_linear_ok(measured_i: Any, measured_tp: Any, target_lufs: float, true_peak_dbtp: float) -> bool:
    """True when a whole-file linear gain can reach the loudness target
    without pushing the measured true peak over the ceiling (0.2 dB margin)."""
    try:
        mi = _safe_float(measured_i, float("nan"))
        mtp = _safe_float(measured_tp, float("nan"))
        if not (math.isfinite(mi) and math.isfinite(mtp)):
            return False
        needed = float(target_lufs) - mi
        headroom = float(true_peak_dbtp) - mtp
        return needed <= headroom - 0.2
    except Exception:
        return False


def _corrective_step_db(residual_db: Any, measured_tp: Any, true_peak_dbtp: float) -> float:
    """Bounded corrective gain for one re-measure iteration.

    Cutting gain is unrestricted (true-peak safe); boosting is limited to
    the remaining true-peak headroom plus a 2 dB allowance the following
    limiter absorbs, so repeated iterations converge instead of clipping.
    """
    try:
        residual = _safe_float(residual_db, 0.0)
        if not math.isfinite(residual) or residual == 0.0:
            return 0.0
        if residual < 0:
            return max(residual, -30.0)
        mtp = _safe_float(measured_tp, float("nan"))
        if not math.isfinite(mtp):
            return min(residual, 6.0)
        headroom = float(true_peak_dbtp) - mtp
        return min(residual, max(headroom, 0.0) + 2.0)
    except Exception:
        return 0.0


def normalize_clip_loudness(
    audio_path: Any,
    *,
    target_lufs: float = -16.0,
    true_peak_dbtp: float = -1.5,
    max_reboost_db: float = DEFAULT_MAX_REBOOST_DB,
    silence_floor_lufs: float = NEAR_SILENT_FLOOR_LUFS,
    output_path: Any = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Two-pass EBU R128 normalization of one audio file. Never raises.

    Workflow: measure -> decide -> (build two-pass loudnorm filter | simple
    linear gain) -> apply via ffmpeg if available. Any failure returns
    ``{"status": "skipped", "reason": ...}`` and leaves the input untouched.
    """
    try:
        audio = Path(audio_path)
        if not audio.is_file():
            return {"status": "skipped", "reason": "missing_input_file", "audio_path": str(audio_path)}
        measured = measure_loudness_via_ffmpeg(audio, timeout=timeout)
        if measured is None:
            return {"status": "skipped", "reason": "measurement_unavailable", "audio_path": str(audio)}
        integrated = measured.get("integrated_loudness")
        gain_db, reason = decide_loudness_gain_db(
            integrated,
            target_lufs,
            max_reboost_db=max_reboost_db,
            silence_floor_lufs=silence_floor_lufs,
        )
        if gain_db is None:
            return {"status": "skipped", "reason": reason, "measured": measured, "audio_path": str(audio)}
        out = Path(output_path) if output_path else None
        if out is not None:
            out = Path(out)
            out.parent.mkdir(parents=True, exist_ok=True)
        # build the filter: prefer the full two-pass recipe; keep the simple
        # measured-gain fallback for partial measurements
        measured_i = measured.get("integrated_loudness")
        measured_tp = measured.get("true_peak")
        measured_lra = measured.get("lra")
        measured_thresh = measured.get("threshold")
        # TP-aware recipe choice: linear loudnorm only when the needed
        # gain fits under the true-peak ceiling; otherwise dynamic loudnorm
        # compresses toward the target instead of refusing to move. Works
        # for full and partial measurements alike.
        _use_linear = _loudnorm_linear_ok(
            measured_i, measured_tp, target_lufs, true_peak_dbtp
        )
        filter_str = build_loudnorm_filter(
            target_lufs,
            true_peak_dbtp,
            measured_i=measured_i,
            measured_tp=measured_tp,
            measured_lra=measured_lra,
            measured_thresh=measured_thresh,
            linear=_use_linear,
        )
        if not shutil.which("ffmpeg"):
            return {"status": "skipped", "reason": "ffmpeg_unavailable_after_measure", "measured": measured, "gain_db": gain_db}
        try:
            proc = subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(audio), "-af", filter_str, str(out if out else audio),
                ],
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
            if proc.returncode != 0:
                return {"status": "failed", "reason": (proc.stderr or "").strip()[:200], "measured": measured}
        except Exception as exc:
            return {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "measured": measured}
        # Corrective re-measure loop: loudnorm can undershoot on
        # wide-crest material; re-measure and step to target with a
        # TP-bounded gain + limiter (max two extra passes; any failure
        # keeps the pass-1 result untouched).
        _work_path = out if out is not None else audio
        _passes = 1
        _final_measured = measured
        try:
            _tp_lin = 10.0 ** (float(true_peak_dbtp) / 20.0)
            for _corr_index in range(2):
                _remeasured = measure_loudness_via_ffmpeg(_work_path, timeout=timeout)
                if not _remeasured or _remeasured.get("integrated_loudness") is None:
                    break
                _final_measured = _remeasured
                _residual = float(target_lufs) - float(_remeasured["integrated_loudness"])
                if abs(_residual) <= 0.7:
                    break
                _step = _corrective_step_db(
                    _residual, _remeasured.get("true_peak"), true_peak_dbtp
                )
                if abs(_step) < 0.3:
                    break
                _corr_filter = (
                    f"volume={_step:.2f}dB,"
                    f"alimiter=limit={_tp_lin:.4f}:level=false:attack=5:release=50"
                )
                _corr_path = _work_path.with_name(
                    _work_path.stem + f".corr{_corr_index}.wav"
                )
                _corr_proc = subprocess.run(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                        "-i", str(_work_path), "-af", _corr_filter, str(_corr_path),
                    ],
                    capture_output=True, text=True, timeout=timeout, check=False,
                )
                if _corr_proc.returncode != 0 or not _corr_path.is_file():
                    try:
                        _corr_path.unlink(missing_ok=True)
                    except Exception:
                        pass
                    break
                _corr_path.replace(_work_path)
                _passes += 1
        except Exception:
            pass
        return {
            "status": "ok",
            "reason": reason,
            "gain_db": gain_db,
            "filter": filter_str,
            "measured": measured,
            "final_measured": _final_measured,
            "passes": _passes,
            "output_path": str(out) if out else str(audio),
        }
    except Exception as exc:
        return {"status": "skipped", "reason": f"normalize_error:{type(exc).__name__}", "audio_path": str(audio_path)}
