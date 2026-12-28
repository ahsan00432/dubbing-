"""Round-17 Stage 2-9 actor-performance & psychoacoustic realism engines.

Eight theatrical actor-performance engines hooked across Stages 2-9.
Every public entry point never raises: degenerate input, missing files or
non-finite audio return a safe sentinel (empty list / None / input
unchanged / status dict), so a hook failure always degrades to the exact
pre-Round-17 behaviour.

Engines
-------
1. Emotion-to-breath & vocal-strain micro-synthesis   (Stage 4 -> 7/8)
2. Turn-taking reaction latency & momentum            (Stage 2 -> 7)
3. Aspiration-protected consonant elastic stretch     (Stage 7)
4. Character age/authority/gravity resonance shaping  (Stage 4 -> 8)
5. Sotto-voce conspiracy proximity boost              (Stage 4/9)
6. Dynamic vocoder ring & formant-peak tamer          (Stage 8)
7. Cross-sentence Q&A melody coupling                 (Stage 5/6)
8. Per-speaker adaptive compression / crest matching  (Stage 4 -> 8)

NumPy-first; SciPy/FFmpeg are optional accelerators and never required.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    # Engine 1 - vocal strain
    "measure_strain",
    "load_strain_rows",
    "strain_flutter",
    "insert_gasp",
    "row_for_time",
    # Engine 2 - turn-taking momentum
    "measure_turn_taking",
    "load_turn_taking_rows",
    "momentum_for_start",
    # Engine 3 - aspiration-protected stretch
    "aspiration_protected_stretch",
    # Engine 4 - gravity resonance
    "classify_gravity",
    "formant_dispersion",
    "load_gravity_rows",
    # Engine 5 - conspiracy intimacy
    "detect_conspiracy_scene",
    "load_conspiracy_rows",
    "conspiracy_envelope",
    # Engine 6 - vocoder ring tamer
    "vocoder_ring_tamer",
    # Engine 7 - Q&A melody coupling
    "is_question_text",
    "terminal_f0_slope",
    "qa_cadence_score",
    # Engine 8 - adaptive speaker dynamics
    "measure_crest_factor",
    "dynamics_spec_for_crest",
    "load_dynamics_rows",
    "adaptive_compress",
    # shared helpers used by hooks
    "biquad_apply",
    "level_gate_envelope",
]

# --------------------------------------------------------------------------- #
# Constants (documented in the Round-17 verification report)
# --------------------------------------------------------------------------- #
STRAIN_JITTER_WOUNDED = 0.018      # period jitter >= 1.8 %  -> wounded_strained
STRAIN_SHIMMER_WOUNDED = 0.25      # RMS shimmer >= 0.25      -> wounded_strained
STRAIN_BREATHLESS_RATE = 0.55      # breath cycles/s >= 0.55  -> breathless_action
FLUTTER_DEPTH = 0.012              # +/-1.2 % FM modulation
FLUTTER_RATES_HZ = (5.5, 8.3)      # irregular micro-flutter pair
GASP_MIN_MS = 95.0
GASP_MAX_MS = 130.0
GASP_DBFS = -33.0                  # absolute peak of the gasp burst
GASP_ISLAND_MIN_SEC = 0.095        # clause pause must fit the gasp

TURN_RAPID_MIN_SEC = 0.03          # rapid-fire rebuttal window
TURN_RAPID_MAX_SEC = 0.08
TURN_SILENCE_MIN_SEC = 0.60        # heavy dramatic silence window
TURN_SILENCE_MAX_SEC = 1.40
TURN_MATCH_TOLERANCE_SEC = 0.60    # nearest-row lookup for a line start
TURN_TIMBRE_CHANGE = 0.18          # relative centroid shift = speaker change

ASP_HF_HZ = 3000.0                 # fricative band floor
ASP_ZCR_MIN = 0.12                 # zero-crossing rate of unvoiced frames
ASP_HFLF_MIN = 0.35                # high/low band energy ratio
ASP_VOICED_RATE_CLIP = (0.90, 1.15)  # gentle per-run voiced stretch bounds

GRAVITY_ELDER_F0_MAX = 145.0
GRAVITY_ELDER_DISP_MAX = 700.0     # formant dispersion Hz
GRAVITY_YOUTH_F0_MIN = 190.0
GRAVITY_YOUTH_CENTROID_MIN = 2500.0
GRAVITY_ELDER_SHELF_HZ = 135.0
GRAVITY_ELDER_SHELF_DB = 1.5
GRAVITY_YOUTH_SHELF_HZ = 160.0
GRAVITY_YOUTH_SHELF_DB = -1.5
GRAVITY_YOUTH_AIR_HZ = 4200.0
GRAVITY_YOUTH_AIR_DB = 1.0

CONSPIRACY_DROP_DB = 7.0           # turns below scene average
CONSPIRACY_MAX_GAP_SEC = 0.90      # consecutive-turn gap cap
CONSPIRACY_FACE_DX_MAX = 0.30      # normalized face-centroid distance
CONSPIRACY_WARMTH_HZ = 140.0
CONSPIRACY_WARMTH_DB = 2.0
CONSPIRACY_DUCK_RELIEF_DB = 3.0    # gentler ambient ducking
CONSPIRACY_RAMP_MS = 150.0

RING_BAND_HZ = (2400.0, 3800.0)
RING_CENTER_HZ = 3050.0            # geometric centre of the ringing band
RING_Q = 4.5
RING_GAIN_DB = -2.5
RING_GATE_DBFS = -18.0             # engage only above this level

QA_SLOPE_MIN_HZ_S = -35.0          # confident downward terminal band
QA_SLOPE_MAX_HZ_S = -15.0
QA_SLOPE_MID_HZ_S = -25.0
QA_WINDOW_SEC = 0.55

DYNAMICS_CREST_WARRIOR_DB = 15.0   # crest >= 15 dB = high-dynamic warrior
DYNAMICS_SOFT_THRESHOLD_DB = -22.0
DYNAMICS_SOFT_RATIO = 2.0
DYNAMICS_WARRIOR_THRESHOLD_DB = -25.0
DYNAMICS_WARRIOR_RATIO = 3.0


# --------------------------------------------------------------------------- #
# Small shared helpers (private, finite-safe)
# --------------------------------------------------------------------------- #
def _finite(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if out != out or out in (float("inf"), float("-inf")):
        return default
    return out


def _as_mono(seg: Any) -> np.ndarray | None:
    try:
        arr = np.asarray(seg, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return None
    if arr.ndim == 2:
        if arr.shape[1] == 0:
            return None
        arr = arr.mean(axis=1)
    elif arr.ndim != 1:
        return None
    if arr.size == 0:
        return None
    if not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _frame_starts(n: int, sr: int, hop_ms: float) -> np.ndarray:
    hop = max(1, int(round(sr * hop_ms / 1000.0)))
    return np.arange(0, max(1, n), hop, dtype=np.int64)


def _frame_rms(mono: np.ndarray, sr: int, hop_ms: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    try:
        hop = max(1, int(round(sr * hop_ms / 1000.0)))
        win = hop * 2
        if mono.size < win:
            return np.array([0], dtype=np.int64), np.array([float(np.sqrt(np.mean(mono ** 2)))])
        n_frames = (mono.size - win) // hop + 1
        idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
        frames = mono[idx]
        rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        starts = (np.arange(n_frames) * hop).astype(np.int64)
        return starts, rms
    except Exception:
        return np.array([0], dtype=np.int64), np.array([0.0])


def _zcr(mono: np.ndarray) -> float:
    try:
        if mono.size < 2:
            return 0.0
        signs = np.signbit(mono)
        return float(np.count_nonzero(signs[1:] != signs[:-1]) / (mono.size - 1))
    except Exception:
        return 0.0


def _rbj_coeffs(kind: str, f0: float, gain_db: float, q: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """RBJ cookbook biquad coefficients (b, a); identity on any issue."""
    try:
        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * np.pi * min(max(f0, 1.0), sr * 0.49) / max(1, sr)
        cos0 = float(np.cos(w0))
        sin0 = float(np.sin(w0))
        alpha = sin0 / (2.0 * max(q, 0.01))
        if kind == "peaking":
            b0, b1, b2 = 1 + alpha * A, -2 * cos0, 1 - alpha * A
            a0, a1, a2 = 1 + alpha / A, -2 * cos0, 1 - alpha / A
        elif kind == "lowshelf":
            two = 2.0 * np.sqrt(A) * alpha
            b0 = A * ((A + 1) - (A - 1) * cos0 + two)
            b1 = 2 * A * ((A - 1) - (A + 1) * cos0)
            b2 = A * ((A + 1) - (A - 1) * cos0 - two)
            a0 = (A + 1) + (A - 1) * cos0 + two
            a1 = -2 * ((A - 1) + (A + 1) * cos0)
            a2 = (A + 1) + (A - 1) * cos0 - two
        elif kind == "highshelf":
            two = 2.0 * np.sqrt(A) * alpha
            b0 = A * ((A + 1) + (A - 1) * cos0 + two)
            b1 = -2 * A * ((A - 1) + (A + 1) * cos0)
            b2 = A * ((A + 1) + (A - 1) * cos0 - two)
            a0 = (A + 1) - (A - 1) * cos0 + two
            a1 = 2 * ((A - 1) - (A + 1) * cos0)
            a2 = (A + 1) - (A - 1) * cos0 - two
        elif kind == "bandpass":
            b0, b1, b2 = alpha, 0.0, -alpha
            a0, a1, a2 = 1 + alpha, -2 * cos0, 1 - alpha
        else:
            return np.array([1.0]), np.array([1.0])
        b = np.array([b0, b1, b2], dtype=np.float64) / a0
        a = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
        if not (np.isfinite(b).all() and np.isfinite(a).all()):
            return np.array([1.0]), np.array([1.0])
        return b, a
    except Exception:
        return np.array([1.0]), np.array([1.0])


def biquad_apply(x: Any, sr: int, kind: str, f0: float,
                 gain_db: float, q: float) -> np.ndarray:
    """Apply an RBJ biquad.  SciPy lfilter when importable, else a Hann
    50 % overlap-add magnitude fallback (COLA-normalised, identity-exact).
    Works for any signal length.  Never raises."""
    try:
        if x is None:
            return np.zeros((0,), dtype=np.float32)
        work = np.asarray(x, dtype=np.float32)
        if work.size == 0 or sr <= 0:
            return work
        b, a = _rbj_coeffs(kind, f0, gain_db, q, sr)
        if b.size == 1 and a.size == 1 and b[0] == 1.0:
            return work
        channels = work if work.ndim == 2 else work[:, None]
        n, ch = channels.shape
        out = np.empty_like(channels)
        used_scipy = False
        try:
            from scipy.signal import lfilter  # type: ignore
            for c in range(ch):
                out[:, c] = lfilter(b, a, channels[:, c].astype(np.float64)).astype(np.float32)
            used_scipy = True
        except Exception:
            used_scipy = False
        if not used_scipy:
            block = 8192
            hop = block // 2
            win = np.hanning(block + 1)[:block].astype(np.float64)
            grid = np.fft.rfftfreq(block, 1.0 / max(1, sr))
            # analytic magnitude from the biquad frequency response
            w = 2.0 * np.pi * np.clip(grid, 1.0, sr * 0.4999) / max(1, sr)
            num = b[0] + b[1] * np.exp(-1j * w) + (b[2] if b.size > 2 else 0.0) * np.exp(-2j * w)
            den = a[0] + a[1] * np.exp(-1j * w) + (a[2] if a.size > 2 else 0.0) * np.exp(-2j * w)
            mag = np.nan_to_num(np.abs(num) / np.maximum(np.abs(den), 1e-12),
                                nan=1.0, posinf=1.0, neginf=1.0)
            for c in range(ch):
                padded = np.zeros(n + block, dtype=np.float64)
                padded[:n] = channels[:, c]
                acc = np.zeros(n + block, dtype=np.float64)
                wsum = np.zeros(n + block, dtype=np.float64)
                for start in range(0, n, hop):
                    seg = padded[start:start + block]
                    if seg.size < block:
                        seg = np.pad(seg, (0, block - seg.size))
                    spec = np.fft.rfft(seg * win)
                    filt = np.fft.irfft(spec * mag, n=block)
                    acc[start:start + block] += filt
                    wsum[start:start + block] += win
                out[:, c] = (acc[:n] / np.maximum(wsum[:n], 1e-9)).astype(np.float32)
        out = np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return out if work.ndim == 2 else out[:, 0]
    except Exception:
        return np.asarray(x, dtype=np.float32)


def _smooth_block_gains(gains: np.ndarray, sr: int, smooth_ms: float = 15.0) -> np.ndarray:
    try:
        kernel = max(1, int(round(smooth_ms * sr / 1000.0)))
        if kernel <= 1 or gains.size < kernel * 4:
            return gains
        pad = kernel // 2
        padded = np.pad(gains, (pad, pad), mode="edge")
        kernel_arr = np.ones(kernel, dtype=np.float64) / kernel
        return np.convolve(padded, kernel_arr, mode="same")[: gains.size]
    except Exception:
        return gains


def _block_rms_env(mono: np.ndarray, sr: int, block_ms: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (block_times_sec, block_rms)."""
    try:
        block = max(1, int(round(block_ms * sr / 1000.0)))
        n_blocks = max(1, mono.size // block)
        trimmed = mono[: n_blocks * block].reshape(n_blocks, block)
        rms = np.sqrt(np.mean(np.square(trimmed, dtype=np.float64), axis=1))
        times = (np.arange(n_blocks) * block + block / 2) / float(sr)
        return times, rms
    except Exception:
        return np.array([0.0]), np.array([0.0])


# --------------------------------------------------------------------------- #
# Engine 1 - emotion-to-breath & vocal-strain micro-synthesis
# --------------------------------------------------------------------------- #
def measure_strain(audio: Any, sample_rate: int, segments: Any) -> list[dict]:
    """Per-segment micro-jitter / shimmer / breath-cycle tagging.

    Returns rows {start, end, speaker, jitter, shimmer, breath_rate,
    tag} where tag is ``wounded_strained`` / ``breathless_action`` / ``""``.
    Never raises."""
    rows: list[dict] = []
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        mono = _as_mono(audio)
        if mono is None or sr <= 0:
            return rows
        for seg in segments or []:
            try:
                if not isinstance(seg, dict):
                    continue
                s = _finite(seg.get("start"), -1.0)
                e = _finite(seg.get("end"), -1.0)
                if s < 0 or e - s < 0.4:
                    continue
                i0 = max(0, int(s * sr))
                i1 = min(mono.size, int(e * sr))
                if i1 - i0 < int(0.4 * sr):
                    continue
                slice_ = mono[i0:i1]
                dur = (i1 - i0) / float(sr)

                # --- micro-jitter: consecutive F0 period deviation (voiced frames)
                starts, rms = _frame_rms(slice_, sr, hop_ms=10.0)
                p95 = float(np.percentile(rms, 95)) if rms.size else 0.0
                if p95 <= 1e-9:
                    continue
                voiced = rms > 0.25 * p95
                f0s: list[float] = []
                frame_len = int(0.040 * sr)
                lag_lo = max(2, int(sr / 400.0))
                lag_hi = min(frame_len - 1, int(sr / 60.0))
                voiced_idx = np.flatnonzero(voiced)[:400]  # bounded work
                for fi in voiced_idx:
                    pos = int(starts[min(fi, starts.size - 1)])
                    frame = slice_[pos: pos + frame_len]
                    if frame.size < frame_len or lag_hi <= lag_lo:
                        continue
                    frame = frame - frame.mean()
                    if float(np.max(np.abs(frame))) <= 1e-9:
                        continue
                    ac = np.correlate(frame, frame, mode="full")[frame.size - 1:]
                    ac = ac / max(ac[0], 1e-12)
                    segment_ac = ac[lag_lo:lag_hi]
                    if segment_ac.size == 0:
                        continue
                    k = int(np.argmax(segment_ac)) + lag_lo
                    if ac[k - 1] if 0 < k < ac.size else 0.0:
                        pass
                    if 0 < k < ac.size - 1:
                        y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
                        denom = y0 - 2 * y1 + y2
                        shift = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                        period = (k + float(np.clip(shift, -1.0, 1.0))) / float(sr)
                    else:
                        period = k / float(sr)
                    if 0.0025 <= period <= 0.02:
                        f0s.append(1.0 / period)
                jitter = 0.0
                if len(f0s) >= 4:
                    f0_arr = np.asarray(f0s, dtype=np.float64)
                    periods = 1.0 / np.maximum(f0_arr, 1.0)
                    # local (consecutive) jitter, robust to slow drift
                    dp = np.abs(np.diff(periods))
                    jitter = float(np.mean(dp) / max(np.mean(periods), 1e-9))

                # --- shimmer: consecutive voiced-frame RMS deviation
                shimmer = 0.0
                voiced_rms = rms[voiced] if np.any(voiced) else np.array([])
                if voiced_rms.size >= 4:
                    dr = np.abs(np.diff(voiced_rms))
                    shimmer = float(np.mean(dr) / max(np.mean(voiced_rms), 1e-9))

                # --- breath cycles: envelope troughs per second
                breath_rate = 0.0
                env_starts, env_rms = _frame_rms(slice_, sr, hop_ms=20.0)
                if env_rms.size >= 8:
                    med = float(np.median(env_rms[env_rms > 0.2 * p95])) if np.any(
                        env_rms > 0.2 * p95
                    ) else float(np.median(env_rms))
                    if med > 1e-9:
                        quiet = env_rms < 0.55 * med
                        edges = np.diff(np.pad(quiet.astype(np.int8), (1, 1)))
                        troughs = int(np.count_nonzero(edges == -1))
                        breath_rate = troughs / max(dur, 1e-6)

                tag = ""
                if jitter >= STRAIN_JITTER_WOUNDED or shimmer >= STRAIN_SHIMMER_WOUNDED:
                    tag = "wounded_strained"
                elif breath_rate >= STRAIN_BREATHLESS_RATE:
                    tag = "breathless_action"
                rows.append({
                    "start": round(s, 3),
                    "end": round(e, 3),
                    "speaker": str(seg.get("speaker") or seg.get("speaker_id") or ""),
                    "jitter": round(jitter, 5),
                    "shimmer": round(shimmer, 4),
                    "breath_rate": round(breath_rate, 3),
                    "tag": tag,
                })
            except Exception:
                continue
        return rows
    except Exception:
        return rows


def load_strain_rows() -> list[dict]:
    """Read Stage 4's strain_map.json.  Never raises."""
    try:
        from config import STAGE_DIRS
        path = Path(STAGE_DIRS["profile"]) / "strain_map.json"
        if not path.is_file():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("rows") if isinstance(data, dict) else data
        return [r for r in (rows or []) if isinstance(r, dict)]
    except Exception:
        return []


def row_for_time(rows: Any, t: float, pad: float = 0.25) -> dict | None:
    """Row whose [start, end] contains t (or is within pad seconds)."""
    try:
        tt = _finite(t, -1.0)
        if tt < 0 or not rows:
            return None
        for row in rows:
            if not isinstance(row, dict):
                continue
            s = _finite(row.get("start"), -1.0)
            e = _finite(row.get("end"), -1.0)
            if s - pad <= tt <= e + pad:
                return row
        return None
    except Exception:
        return None


def strain_flutter(audio: Any, sample_rate: int, severity: float = 1.0) -> np.ndarray:
    """Subtle pitch micro-flutter: +/-1.2 % FM (two-rate) via variable-rate
    resampling.  Returns the input unchanged when unusable.  Never raises."""
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        work = np.asarray(audio, dtype=np.float32)
        if sr <= 0 or work.size == 0:
            return work
        sev = float(np.clip(_finite(severity, 1.0), 0.0, 2.0))
        if sev <= 0.0:
            return work
        channels = work if work.ndim == 2 else work[:, None]
        n = channels.shape[0]
        if n < int(0.05 * sr):
            return work
        t = np.arange(n, dtype=np.float64) / sr
        mod = sev * FLUTTER_DEPTH * (
            0.6 * np.sin(2.0 * np.pi * FLUTTER_RATES_HZ[0] * t)
            + 0.4 * np.sin(2.0 * np.pi * FLUTTER_RATES_HZ[1] * t + 0.7)
        )
        factor = 1.0 + mod
        positions = np.cumsum(factor)
        # remove accumulated drift and pin to exact length
        positions = positions * ((n - 1) / max(positions[-1], 1e-9))
        positions = np.clip(positions, 0.0, n - 1)
        src_idx = np.arange(n, dtype=np.float64)
        out = np.empty_like(channels)
        for c in range(channels.shape[1]):
            out[:, c] = np.interp(positions, src_idx, channels[:, c].astype(np.float64))
        out = np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return out.astype(np.float32) if work.ndim == 2 else out[:, 0]
    except Exception:
        return np.asarray(audio, dtype=np.float32)


def insert_gasp(audio: Any, sample_rate: int,
                severity: float = 1.0) -> tuple[np.ndarray, dict]:
    """Insert a short mid-clause gasp breath (95-130 ms at -33 dBFS) into an
    internal quiet island when clause pause space allows.  Length is
    preserved (gasp lives inside the island).  Never raises."""
    report: dict[str, Any] = {"status": "unchanged", "gasp_ms": 0.0}
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        work = np.asarray(audio, dtype=np.float32)
        if sr <= 0 or work.size == 0:
            report["status"] = "unavailable"
            return work, report
        sev = float(np.clip(_finite(severity, 1.0), 0.0, 2.0))
        if sev <= 0.0:
            return work, report
        mono = _as_mono(work)
        if mono is None:
            report["status"] = "unavailable"
            return work, report
        starts, rms = _frame_rms(mono, sr, hop_ms=5.0)
        if rms.size < 12:
            report["status"] = "unavailable"
            return work, report
        p95 = float(np.percentile(rms, 95))
        if p95 <= 1e-9:
            report["status"] = "silent"
            return work, report
        quiet = rms < max(10 ** (-45.0 / 20.0), 0.04 * p95)
        edges = np.diff(np.pad(quiet.astype(np.int8), (1, 1)))
        q_starts = np.flatnonzero(edges == 1)
        q_ends = np.flatnonzero(edges == -1)
        hop_s = 0.005
        total_sec = work.shape[0] / float(sr)
        island = None
        for qs, qe in zip(q_starts, q_ends):
            t0 = qs * hop_s
            # the first non-quiet frame only *overlaps* the return of speech,
            # so the true island end is one hop beyond its start
            t1 = qe * hop_s + hop_s
            if t0 < 0.06 or t1 > total_sec - 0.06:
                continue
            if (t1 - t0) >= GASP_ISLAND_MIN_SEC:
                island = (t0, t1)
                break
        if island is None:
            report["status"] = "no_clause_pause"
            return work, report

        # severity maps 0..1 -> 95..130 ms, then clamps into the island
        # (never grows the clip: the gasp lives inside the clause pause)
        gasp_mapped = (
            GASP_MIN_MS + (GASP_MAX_MS - GASP_MIN_MS) * min(max(sev, 0.0), 1.0)
        ) / 1000.0
        island_sec = island[1] - island[0]
        gasp_sec = min(gasp_mapped, island_sec)
        gasp_n = int(round(gasp_sec * sr))
        island_n = int(round(island_sec * sr))
        if gasp_n > island_n or gasp_n < int(GASP_MIN_MS / 1000.0 * sr):
            report["status"] = "island_too_short"
            return work, report

        rng = np.random.default_rng(1701)
        noise = rng.standard_normal(gasp_n)
        # simple band-ish shaping: remove DC, gentle high cut via 3-tap mean
        noise = noise - noise.mean()
        kernel = np.ones(3) / 3.0
        noise = np.convolve(noise, kernel, mode="same")
        peak = float(np.max(np.abs(noise))) or 1.0
        target_peak = 10 ** (GASP_DBFS / 20.0)
        burst = (noise / peak) * target_peak
        # envelope: 25 ms cosine attack, exponential-ish decay
        env = np.ones(gasp_n, dtype=np.float64)
        atk = min(gasp_n // 3, max(1, int(0.025 * sr)))
        t_atk = np.linspace(0.0, 1.0, atk, endpoint=False)
        env[:atk] = 0.5 - 0.5 * np.cos(np.pi * t_atk)
        if gasp_n > atk:
            tail = np.linspace(0.0, 1.0, gasp_n - atk, endpoint=True)
            env[atk:] = np.exp(-3.2 * tail)
        burst = burst * env

        place = int(round(((island[0] + island[1]) / 2.0 - gasp_sec / 2.0) * sr))
        place = int(np.clip(place, 0, max(0, work.shape[0] - gasp_n)))
        out = np.array(work, dtype=np.float32, copy=True)
        if out.ndim == 2:
            out[place: place + gasp_n] += burst.astype(np.float32)[:, None]
        else:
            out[place: place + gasp_n] += burst.astype(np.float32)
        out = np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        report["status"] = "ok"
        report["gasp_ms"] = float(round(gasp_sec * 1000.0, 1))
        return out.astype(np.float32), report
    except Exception:
        return np.asarray(audio, dtype=np.float32), report


# --------------------------------------------------------------------------- #
# Engine 2 - turn-taking reaction latency & momentum
# --------------------------------------------------------------------------- #
def _classify_gap(gap: float) -> str:
    if gap <= TURN_RAPID_MAX_SEC:
        return "rapid"
    if gap >= TURN_SILENCE_MIN_SEC:
        return "silence"
    return "normal"


def _timbre_centroid(y: np.ndarray, sr: int) -> float | None:
    try:
        if y.size < 256:
            return None
        n = int(min(4096, 2 ** int(np.floor(np.log2(max(64, y.size))))))
        spec = np.abs(np.fft.rfft(y[:n] * np.hanning(n)))
        freqs = np.fft.rfftfreq(n, 1.0 / max(1, sr))
        total = float(spec.sum())
        if total <= 1e-12:
            return None
        return float((freqs * spec).sum() / total)
    except Exception:
        return None


def measure_turn_taking(dry_audio: Any, sample_rate: int,
                        diarization_path: Any = None) -> dict:
    """Measure original inter-turn reaction latencies across speaker changes.

    Prefers Stage 3's diarization.json (exact speakers); falls back to an
    audio proxy (speech islands + timbre change).  Returns
    {"rows": [{time, gap_sec, kind, speaker_prev, speaker_curr}],
     "source": ..., "count": n}.  Never raises."""
    out: dict[str, Any] = {"rows": [], "source": "none", "count": 0}
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        rows: list[dict] = []

        # --- exact source: diarization.json (present on resume/2nd pass)
        dia_path = Path(diarization_path) if diarization_path else None
        if dia_path is None:
            try:
                from config import STAGE_DIRS
                dia_path = Path(STAGE_DIRS["diarization"]) / "diarization.json"
            except Exception:
                dia_path = None
        used_dia = False
        if dia_path is not None and dia_path.is_file():
            try:
                data = json.loads(dia_path.read_text(encoding="utf-8"))
                segs = [r for r in (data if isinstance(data, list) else []) if isinstance(r, dict)]
                segs.sort(key=lambda r: _finite(r.get("start"), 0.0))
                for prev, curr in zip(segs, segs[1:]):
                    gap = _finite(curr.get("start"), -1.0) - _finite(prev.get("end"), -1.0)
                    if gap < 0:
                        gap = 0.0
                    sp = str(prev.get("speaker") or prev.get("speaker_id") or "")
                    sc = str(curr.get("speaker") or curr.get("speaker_id") or "")
                    if sp and sc and sp != sc:
                        rows.append({
                            "time": round(_finite(curr.get("start"), 0.0), 3),
                            "gap_sec": round(gap, 3),
                            "kind": _classify_gap(gap),
                            "speaker_prev": sp,
                            "speaker_curr": sc,
                        })
                if rows:
                    used_dia = True
                    out["source"] = "diarization"
            except Exception:
                used_dia = False

        # --- audio proxy: speech islands + timbre change at the boundary
        if not used_dia and sr > 0:
            mono = _as_mono(dry_audio)
            if mono is not None and mono.size > sr // 2:
                starts, rms = _frame_rms(mono, sr, hop_ms=10.0)
                if rms.size >= 16:
                    p95 = float(np.percentile(rms, 95))
                    floor = max(10 ** (-52.0 / 20.0), 0.03 * p95)
                    quiet = rms < floor
                    edges = np.diff(np.pad(quiet.astype(np.int8), (1, 1)))
                    # speech islands = complement of quiet runs
                    speech = ~quiet
                    s_edges = np.diff(np.pad(speech.astype(np.int8), (1, 1)))
                    sp_starts = np.flatnonzero(s_edges == 1)
                    sp_ends = np.flatnonzero(s_edges == -1)
                    islands: list[tuple[float, float]] = []
                    for a, b in zip(sp_starts, sp_ends):
                        t0 = float(starts[min(a, starts.size - 1)]) / sr
                        t1 = float(starts[min(max(0, b - 1), starts.size - 1)]) / sr + 0.01
                        if t1 - t0 >= 0.25:
                            islands.append((t0, t1))
                    for (p0, p1), (c0, c1) in zip(islands, islands[1:]):
                        gap = max(0.0, c0 - p1)
                        # timbre change: head of next vs tail of previous
                        i_p0 = max(0, int(p1 * sr) - int(0.3 * sr))
                        i_p1 = min(mono.size, int(p1 * sr))
                        i_c0 = max(0, int(c0 * sr))
                        i_c1 = min(mono.size, int(c0 * sr) + int(0.3 * sr))
                        cent_p = _timbre_centroid(mono[i_p0:i_p1], sr)
                        cent_c = _timbre_centroid(mono[i_c0:i_c1], sr)
                        changed = False
                        if cent_p and cent_c and cent_p > 1.0:
                            changed = abs(cent_c - cent_p) / cent_p >= TURN_TIMBRE_CHANGE
                        if changed:
                            rows.append({
                                "time": round(c0, 3),
                                "gap_sec": round(gap, 3),
                                "kind": _classify_gap(gap),
                                "speaker_prev": "",
                                "speaker_curr": "",
                            })
                    out["source"] = "audio_proxy"
        out["rows"] = rows
        out["count"] = len(rows)
        return out
    except Exception:
        return out


def load_turn_taking_rows() -> list[dict]:
    """Read Stage 2's turn_taking.json rows.  Never raises."""
    try:
        from config import STAGE_DIRS
        path = Path(STAGE_DIRS["prepare"]) / "turn_taking.json"
        if not path.is_file():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("rows") if isinstance(data, dict) else data
        return [r for r in (rows or []) if isinstance(r, dict)]
    except Exception:
        return []


def momentum_for_start(rows: Any, start_time: float) -> dict | None:
    """Nearest measured turn boundary to this line's source start (within
    TURN_MATCH_TOLERANCE_SEC).  Never raises."""
    try:
        t = _finite(start_time, -1.0)
        if t < 0 or not rows:
            return None
        best = None
        best_d = TURN_MATCH_TOLERANCE_SEC
        for row in rows:
            if not isinstance(row, dict):
                continue
            d = abs(_finite(row.get("time"), -1e9) - t)
            if d <= best_d:
                best_d = d
                best = row
        return best
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Engine 3 - aspiration-protected consonant & vowel-only elastic stretch
# --------------------------------------------------------------------------- #
def _classify_frames_aspiration(mono: np.ndarray, sr: int) -> np.ndarray:
    """Per 10 ms frame labels: 0=voiced/vowel, 1=unvoiced fricative,
    2=pause.  Never raises."""
    try:
        starts, rms = _frame_rms(mono, sr, hop_ms=10.0)
        n_frames = rms.size
        labels = np.zeros(n_frames, dtype=np.int8)
        if n_frames == 0:
            return labels
        p95 = float(np.percentile(rms, 95))
        floor = max(10 ** (-48.0 / 20.0), 0.03 * p95 if p95 > 0 else 1e-9)
        win = max(4, int(0.020 * sr))
        lo_band = (100.0, 1000.0)
        hi_band = (ASP_HF_HZ, min(16000.0, sr * 0.45))
        for i in range(n_frames):
            pos = int(starts[min(i, starts.size - 1)])
            frame = mono[pos: pos + win]
            if frame.size < 16:
                labels[i] = 2
                continue
            r = float(rms[i])
            if r < floor:
                labels[i] = 2
                continue
            n = int(min(2048, 2 ** int(np.floor(np.log2(max(16, frame.size))))))
            spec = np.abs(np.fft.rfft(frame[:n] * np.hanning(n)))
            freqs = np.fft.rfftfreq(n, 1.0 / sr)
            lo = float(spec[(freqs >= lo_band[0]) & (freqs < lo_band[1])].sum())
            hi = float(spec[(freqs >= hi_band[0]) & (freqs < hi_band[1])].sum())
            hflf = hi / max(lo, 1e-12)
            z = _zcr(frame)
            if z >= ASP_ZCR_MIN and hflf >= ASP_HFLF_MIN:
                labels[i] = 1
            else:
                labels[i] = 0
        return labels
    except Exception:
        return np.zeros(0, dtype=np.int8)


def aspiration_protected_stretch(original: Any, rate: float,
                                 sample_rate: int) -> np.ndarray | None:
    """Elastic stretch that locks unvoiced fricative/aspiration frames at
    1.00x native duration and absorbs the time change inside pauses and
    sustained voiced vowels (voiced runs via the guarded pitch-preserving
    stretch chain; pauses pad/crop).  Returns None when nothing safe can
    be done so the caller keeps the base stretch.  Never raises."""
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        work = np.asarray(original, dtype=np.float32)
        if sr <= 0 or work.size == 0:
            return None
        r = _finite(rate, 1.0)
        if abs(r - 1.0) < 0.01:
            return None
        channels = work if work.ndim == 2 else work[:, None]
        n, ch = channels.shape
        target = int(round(n / r))
        if target < 16:
            return None

        mono = channels.mean(axis=1)
        labels = _classify_frames_aspiration(mono, sr)
        if labels.size < 4:
            return None
        frame_hop = max(1, int(round(sr * 0.010)))
        # frame label -> per-sample label
        sample_labels = np.repeat(labels, frame_hop)[:n]
        if sample_labels.size < n:
            sample_labels = np.pad(sample_labels, (0, n - sample_labels.size), mode="edge")

        fric_mask = sample_labels == 1
        F = int(np.count_nonzero(fric_mask))
        S = n - F
        if S <= 0 or target <= F:
            return None
        needed = target - F
        factor = needed / float(S)

        # split stretchable region into voiced / pause runs (fricative runs native)
        def _runs(mask_value: int) -> list[tuple[int, int]]:
            m = sample_labels == mask_value
            edges = np.diff(np.pad(m.astype(np.int8), (1, 1)))
            return list(zip(np.flatnonzero(edges == 1).tolist(),
                            np.flatnonzero(edges == -1).tolist()))

        voiced_runs = _runs(0)
        pause_runs = _runs(2)
        fric_runs = _runs(1)
        S_v = sum(e - s for s, e in voiced_runs)
        S_p = sum(e - s for s, e in pause_runs)

        # gentle clip for voiced (pitch-preserving backend limits)
        fv = float(np.clip(factor, ASP_VOICED_RATE_CLIP[0], ASP_VOICED_RATE_CLIP[1]))
        out_v = int(round(S_v * fv))
        # pauses absorb the remainder (silence is free to pad/crop)
        out_p = needed - out_v
        if S_p > 0 and out_p < 0:
            # voiced already overshoots: shrink pauses first
            out_p = 0
            out_v = needed
        if S_v > 0 and out_v <= 0:
            out_v = min(S_v, needed)
            out_p = needed - out_v

        from utils_gpu import safe_time_stretch

        pieces: list[np.ndarray] = []
        # walk all runs in time order
        all_runs = sorted(fric_runs + voiced_runs + pause_runs)
        # build lookup by start
        fric_set = {s: e for s, e in fric_runs}
        voiced_set = {s: e for s, e in voiced_runs}
        pause_set = {s: e for s, e in pause_runs}
        for s, e in all_runs:
            if s in fric_set:
                # consonant frames: native 1.00x
                pieces.append(channels[s:e])
            elif s in voiced_set:
                run = channels[s:e]
                if run.shape[0] < 32 or abs(fv - 1.0) < 0.01:
                    pieces.append(run)
                else:
                    stretched, _backend, _eff = safe_time_stretch(run, sr, fv)
                    stretched = np.asarray(stretched, dtype=np.float32)
                    if stretched.ndim == 1:
                        stretched = stretched[:, None]
                    if stretched.shape[0] < 8 or stretched.shape[1] != ch:
                        pieces.append(run)
                    else:
                        pieces.append(stretched)
            else:
                run = channels[s:e]
                if S_p <= 0 or out_p <= 0 or run.shape[0] == 0:
                    pieces.append(run)
                    continue
                # linear resample of silence-safe region
                f_p = (out_p / float(S_p)) if S_p else 1.0
                new_len = max(1, int(round(run.shape[0] * f_p)))
                src_idx = np.arange(run.shape[0], dtype=np.float64)
                dst_idx = np.linspace(0.0, run.shape[0] - 1, new_len)
                resampled = np.empty((new_len, ch), dtype=np.float32)
                for c in range(ch):
                    resampled[:, c] = np.interp(dst_idx, src_idx, run[:, c].astype(np.float64))
                pieces.append(resampled)

        if not pieces:
            return None
        out = np.concatenate(pieces, axis=0)
        # exact-length trim/pad (remainder lands in silence-safe padding)
        if out.shape[0] > target:
            out = out[:target]
        elif out.shape[0] < target:
            pad = target - out.shape[0]
            out = np.concatenate([out, np.zeros((pad, ch), dtype=np.float32)], axis=0)
        out = np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if work.ndim == 1:
            return out[:, 0]
        return out
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Engine 4 - character age, authority & gravity resonance shaping
# --------------------------------------------------------------------------- #
def formant_dispersion(y: Any, sample_rate: int) -> float | None:
    """Mean F2-F1 separation (Hz) across voiced frames - a compact
    formant-dispersion proxy.  None when unusable.  Never raises."""
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        mono = _as_mono(y)
        if mono is None or sr <= 0 or mono.size < int(0.15 * sr):
            return None
        starts, rms = _frame_rms(mono, sr, hop_ms=20.0)
        p95 = float(np.percentile(rms, 95)) if rms.size else 0.0
        if p95 <= 1e-9:
            return None
        sep: list[float] = []
        win = int(0.032 * sr)
        n_fft = 1024
        for i in np.flatnonzero(rms > 0.3 * p95)[:200]:
            pos = int(starts[min(i, starts.size - 1)])
            frame = mono[pos: pos + win]
            if frame.size < n_fft // 2:
                continue
            spec = np.abs(np.fft.rfft(frame[:n_fft] * np.hanning(n_fft)))
            freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
            b1 = (freqs >= 200.0) & (freqs < 1000.0)
            b2 = (freqs >= 1000.0) & (freqs < 2500.0)
            if not np.any(b1) or not np.any(b2):
                continue
            f1 = float(freqs[b1][int(np.argmax(spec[b1]))])
            f2 = float(freqs[b2][int(np.argmax(spec[b2]))])
            if f2 > f1:
                sep.append(f2 - f1)
        if len(sep) < 3:
            return None
        return round(float(np.mean(sep)), 1)
    except Exception:
        return None


def classify_gravity(f0: Any, centroid: Any, dispersion: Any) -> str:
    """elder_authority / warrior_lead / youth_light from F0 median +
    formant dispersion (+ spectral centroid tiebreak).  Never raises."""
    try:
        f0_v = _finite(f0, -1.0)
        cent_v = _finite(centroid, -1.0)
        disp_v = _finite(dispersion, -1.0)
        if f0_v <= 0 and cent_v <= 0:
            return "warrior_lead"
        if f0_v >= GRAVITY_YOUTH_F0_MIN or (
            cent_v >= GRAVITY_YOUTH_CENTROID_MIN and f0_v >= 160.0
        ):
            return "youth_light"
        if (
            0 < f0_v <= GRAVITY_ELDER_F0_MAX
            and 0 < disp_v <= GRAVITY_ELDER_DISP_MAX
        ):
            return "elder_authority"
        return "warrior_lead"
    except Exception:
        return "warrior_lead"


def load_gravity_rows() -> list[dict]:
    """Read Stage 4's gravity_eq_map.json rows.  Never raises."""
    try:
        from config import STAGE_DIRS
        path = Path(STAGE_DIRS["profile"]) / "gravity_eq_map.json"
        if not path.is_file():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("rows") if isinstance(data, dict) else data
        return [r for r in (rows or []) if isinstance(r, dict)]
    except Exception:
        return []


# --------------------------------------------------------------------------- #
# Engine 5 - sotto-voce & secret-conspiracy proximity boost
# --------------------------------------------------------------------------- #
def detect_conspiracy_scene(segments: Any, audio: Any, sample_rate: int,
                            cues: Any = None) -> dict:
    """Consecutive two-speaker turns dropping > 7.0 dB below the scene
    average WITH close AV face proximity -> conspiracy rows.
    Returns {"rows": [...], "count": n, "conspiracy_whisper_scene": bool}.
    Never raises."""
    out: dict[str, Any] = {"rows": [], "count": 0, "conspiracy_whisper_scene": False}
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        mono = _as_mono(audio)
        segs = [s for s in (segments or []) if isinstance(s, dict)]
        if mono is None or sr <= 0 or len(segs) < 2:
            return out
        segs.sort(key=lambda r: _finite(r.get("start"), 0.0))

        # per-segment level (dBFS RMS)
        levels: list[float] = []
        for seg in segs:
            s = _finite(seg.get("start"), -1.0)
            e = _finite(seg.get("end"), -1.0)
            if s < 0 or e <= s:
                levels.append(-120.0)
                continue
            i0 = max(0, int(s * sr))
            i1 = min(mono.size, int(e * sr))
            if i1 <= i0:
                levels.append(-120.0)
                continue
            seg_rms = float(np.sqrt(np.mean(np.square(mono[i0:i1]))))
            levels.append(20.0 * np.log10(max(seg_rms, 1e-9)))
        active = [lv for lv in levels if lv > -100.0]
        if len(active) < 2:
            return out
        scene_avg = float(np.mean(active))

        # face evidence: cues keyed by speaker with normalized x_center
        cue_rows = [c for c in (cues or []) if isinstance(c, dict)] if cues else []

        def _face_x(speaker: str, t0: float, t1: float) -> float | None:
            xs = []
            for cue in cue_rows:
                if str(cue.get("speaker_id") or "") != speaker:
                    continue
                if not cue.get("face_active"):
                    continue
                cs = _finite(cue.get("slot_start"), -1.0)
                ce = _finite(cue.get("slot_end"), -1.0)
                if ce < t0 or cs > t1:
                    continue
                x = _finite(cue.get("x_center"), -1.0)
                if 0.0 <= x <= 1.0:
                    xs.append(x)
            if not xs:
                return None
            return float(np.mean(xs))

        rows: list[dict] = []
        for prev, curr in zip(segs, segs[1:]):
            sp = str(prev.get("speaker") or prev.get("speaker_id") or "")
            sc = str(curr.get("speaker") or curr.get("speaker_id") or "")
            if not sp or not sc or sp == sc:
                continue
            gap = _finite(curr.get("start"), -1.0) - _finite(prev.get("end"), -1.0)
            if gap < 0 or gap > CONSPIRACY_MAX_GAP_SEC:
                continue
            lp = levels[segs.index(prev)]
            lc = levels[segs.index(curr)]
            if lp > scene_avg - CONSPIRACY_DROP_DB:
                continue
            if lc > scene_avg - CONSPIRACY_DROP_DB:
                continue
            if cue_rows:
                t0 = _finite(prev.get("start"), 0.0)
                t1 = _finite(curr.get("end"), 0.0)
                xa = _face_x(sp, t0, _finite(prev.get("end"), t0))
                xb = _face_x(sc, _finite(curr.get("start"), t1), t1)
                if xa is None or xb is None:
                    continue
                if abs(xa - xb) > CONSPIRACY_FACE_DX_MAX:
                    continue
            rows.append({
                "start": round(_finite(prev.get("start"), 0.0), 3),
                "end": round(_finite(curr.get("end"), 0.0), 3),
                "speaker_a": sp,
                "speaker_b": sc,
                "drop_db": round(float(max(0.0, scene_avg - lp)), 2),
                "gap_sec": round(gap, 3),
            })
        out["rows"] = rows
        out["count"] = len(rows)
        out["conspiracy_whisper_scene"] = bool(rows)
        return out
    except Exception:
        return out


def load_conspiracy_rows() -> list[dict]:
    """Read Stage 4's conspiracy_map.json rows.  Never raises."""
    try:
        from config import STAGE_DIRS
        path = Path(STAGE_DIRS["profile"]) / "conspiracy_map.json"
        if not path.is_file():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("rows") if isinstance(data, dict) else data
        return [r for r in (rows or []) if isinstance(r, dict)]
    except Exception:
        return []


def conspiracy_envelope(rows: Any, n_samples: int, sample_rate: int,
                        ramp_ms: float = CONSPIRACY_RAMP_MS) -> np.ndarray | None:
    """0..1 envelope over conspiracy rows with cosine ramps.  None when
    there is nothing to encode.  Never raises."""
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        n = int(n_samples)
        if sr <= 0 or n <= 0 or not rows:
            return None
        env = np.zeros(n, dtype=np.float32)
        ramp = max(1, int(round(ramp_ms * sr / 1000.0)))
        any_row = False
        for row in rows:
            if not isinstance(row, dict):
                continue
            s = _finite(row.get("start"), -1.0)
            e = _finite(row.get("end"), -1.0)
            if s < 0 or e <= s:
                continue
            i0 = int(np.clip(round(s * sr), 0, n))
            i1 = int(np.clip(round(e * sr), 0, n))
            if i1 <= i0:
                continue
            any_row = True
            env[i0:i1] = 1.0
            up = min(i1, i0 + ramp)
            if up > i0:
                t = np.linspace(0.0, 1.0, up - i0, endpoint=False, dtype=np.float32)
                env[i0:up] = np.maximum(env[i0:up], 0.5 - 0.5 * np.cos(np.pi * t))
            dn = max(i0, i1 - ramp)
            if i1 > dn:
                t = np.linspace(0.0, 1.0, i1 - dn, endpoint=True, dtype=np.float32)
                env[dn:i1] = np.maximum(env[dn:i1], 0.5 + 0.5 * np.cos(np.pi * t))
        return env if any_row else None
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Engine 6 - dynamic vocoder ringing & formant-peak resonance tamer
# --------------------------------------------------------------------------- #
def level_gate_envelope(y: Any, sample_rate: int, gate_dbfs: float,
                        ramp_ms: float = 60.0) -> np.ndarray | None:
    """0..1 envelope that is 1 while the (block) level is above gate_dbfs,
    with cosine ramps.  None when unusable.  Never raises."""
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        work = np.asarray(y, dtype=np.float32)
        if sr <= 0 or work.size == 0:
            return None
        mono = _as_mono(work)
        if mono is None:
            return None
        times, rms = _block_rms_env(mono, sr, block_ms=10.0)
        if rms.size == 0:
            return None
        thr = 10 ** (gate_dbfs / 20.0)
        active = rms > thr
        if not np.any(active):
            return np.zeros(work.shape[0], dtype=np.float32)
        if np.all(active):
            return np.ones(work.shape[0], dtype=np.float32)
        env = np.zeros(work.shape[0], dtype=np.float32)
        block = max(1, int(round(0.010 * sr)))
        for i, a in enumerate(active):
            i0 = i * block
            i1 = min(work.shape[0], i0 + block)
            if a and i1 > i0:
                env[i0:i1] = 1.0
        ramp = max(1, int(round(ramp_ms * sr / 1000.0)))
        # smooth the binary gate into cosine ramps via convolution of edges
        kernel = np.hanning(ramp * 2 + 1)
        kernel = kernel / kernel.sum()
        env = np.convolve(env, kernel, mode="same").astype(np.float32)
        env = np.clip(env * 1.6, 0.0, 1.0)  # restore plateau after smoothing
        return env
    except Exception:
        return None


def vocoder_ring_tamer(y: Any, sample_rate: int) -> tuple[np.ndarray, dict]:
    """Narrow dynamic resonance suppressor: -2.5 dB at 3.05 kHz (Q=4.5,
    inside 2.4-3.8 kHz) engaged only above -18.0 dBFS so metallic neural
    vocoder ringing on loud sustained vowels is tamed without dulling
    consonant clarity.  Never raises."""
    report: dict[str, Any] = {"status": "unchanged", "gate_active": False}
    try:
        if y is None:
            report["status"] = "unavailable"
            return None, report
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        work = np.asarray(y, dtype=np.float32)
        if sr <= 0 or work.size == 0:
            report["status"] = "unavailable"
            return work, report
        gate = level_gate_envelope(work, sr, RING_GATE_DBFS)
        if gate is None or float(gate.max()) <= 0.0:
            report["status"] = "below_gate"
            return work, report
        # Round-18 engine 6 (additive, gated): zero-phase reflection-padded
        # peaking when ENABLE_PHASE_COHERENT_DSP_FALLBACK is on so the tamer
        # never smears transients; flag-off keeps the causal RBJ biquad.
        try:
            from config import ENABLE_PHASE_COHERENT_DSP_FALLBACK as _tr18_zp_ring

            if _tr18_zp_ring:
                from runtime_stability_plus import (
                    phase_coherent_biquad as _tr18_zp_bq,
                )

                filtered = _tr18_zp_bq(
                    work, sr, "peaking", RING_CENTER_HZ, RING_GAIN_DB, RING_Q
                )
            else:
                filtered = biquad_apply(work, sr, "peaking", RING_CENTER_HZ,
                                        RING_GAIN_DB, RING_Q)
        except Exception:
            filtered = biquad_apply(work, sr, "peaking", RING_CENTER_HZ,
                                    RING_GAIN_DB, RING_Q)
        gate_c = gate.reshape(-1, 1) if work.ndim == 2 else gate
        out = work * (1.0 - gate_c) + filtered * gate_c
        out = np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        report["status"] = "ok"
        report["gate_active"] = bool(float(gate.max()) > 0.5)
        return out, report
    except Exception:
        return np.asarray(y, dtype=np.float32), report


# --------------------------------------------------------------------------- #
# Engine 7 - cross-sentence question-answer melody coupling
# --------------------------------------------------------------------------- #
_QUESTION_STARTERS = (
    "क्या", "क्यों", "कैसे", "कहाँ", "कब", "कौन", "कितना",
    "کیا", "کیوں", "کیسے", "کہاں", "کب", "کون", "کتنا",
)


def is_question_text(text: Any) -> bool:
    """True for interrogative lines ( ? / ? / leading question words)."""
    try:
        t = str(text or "").strip()
        if not t:
            return False
        if "?" in t or "؟" in t:
            return True
        head = t[:24]
        return any(head.startswith(w) for w in _QUESTION_STARTERS)
    except Exception:
        return False


def terminal_f0_slope(y: Any, sample_rate: int,
                      window_sec: float = QA_WINDOW_SEC) -> float | None:
    """Hz/s linear slope of F0 over the final window (negative = falling).
    None when fewer than 6 voiced frames.  Never raises."""
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        mono = _as_mono(y)
        if mono is None or sr <= 0:
            return None
        win = int(min(max(0.2, _finite(window_sec, QA_WINDOW_SEC)), 1.5) * sr)
        if win < int(0.2 * sr) or mono.size < win:
            return None
        tail = mono[-win:]
        hop = max(1, int(round(sr * 0.010)))
        frame_len = int(0.040 * sr)
        lag_lo = max(2, int(sr / 400.0))
        lag_hi = min(frame_len - 1, int(sr / 60.0))
        times: list[float] = []
        f0s: list[float] = []
        pos = 0
        while pos + frame_len <= tail.size:
            frame = tail[pos: pos + frame_len]
            frame = frame - frame.mean()
            if float(np.max(np.abs(frame))) > 1e-6 and lag_hi > lag_lo:
                ac = np.correlate(frame, frame, mode="full")[frame.size - 1:]
                ac = ac / max(ac[0], 1e-12)
                seg = ac[lag_lo:lag_hi]
                if seg.size:
                    k = int(np.argmax(seg)) + lag_lo
                    if 0 < k < ac.size - 1:
                        y0, y1, y2 = ac[k - 1], ac[k], ac[k + 1]
                        denom = y0 - 2 * y1 + y2
                        shift = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-12 else 0.0
                        period = (k + float(np.clip(shift, -1.0, 1.0))) / sr
                    else:
                        period = k / sr
                    if 0.0025 <= period <= 0.02:
                        times.append((pos + frame_len / 2) / sr)
                        f0s.append(1.0 / period)
            pos += hop
        if len(f0s) < 6:
            return None
        t_arr = np.asarray(times, dtype=np.float64)
        f_arr = np.asarray(f0s, dtype=np.float64)
        # de-trend octave hops: keep frames near the median
        med = float(np.median(f_arr))
        keep = (f_arr > 0.6 * med) & (f_arr < 1.6 * med)
        if int(np.count_nonzero(keep)) >= 6:
            t_arr = t_arr[keep]
            f_arr = f_arr[keep]
        if t_arr.size < 6 or float(np.ptp(t_arr)) <= 1e-6:
            return None
        slope = float(np.polyfit(t_arr, f_arr, 1)[0])
        if not np.isfinite(slope):
            return None
        return round(slope, 2)
    except Exception:
        return None


def qa_cadence_score(y: Any, sample_rate: int) -> float:
    """0..1 score for a confident, grounded downward terminal cadence
    inside the -15..-35 Hz/s band (peak at -25 Hz/s).  0.0 when the slope
    cannot be measured (caller keeps its previous decision).  Never raises."""
    try:
        slope = terminal_f0_slope(y, sample_rate)
        if slope is None:
            return 0.0
        if QA_SLOPE_MIN_HZ_S <= slope <= QA_SLOPE_MAX_HZ_S:
            # inside band: peak at the middle, edges ~0.85
            dist = abs(slope - QA_SLOPE_MID_HZ_S)
            return round(float(np.clip(1.0 - dist / 40.0, 0.85, 1.0)), 4)
        # outside band: distance falloff
        if slope > QA_SLOPE_MAX_HZ_S:
            dist = slope - QA_SLOPE_MAX_HZ_S
        else:
            dist = QA_SLOPE_MIN_HZ_S - slope
        return round(float(np.clip(1.0 - dist / 60.0, 0.0, 0.84)), 4)
    except Exception:
        return 0.0


# --------------------------------------------------------------------------- #
# Engine 8 - per-speaker adaptive dynamic compression & crest matching
# --------------------------------------------------------------------------- #
def measure_crest_factor(y: Any, sample_rate: int) -> float | None:
    """peak dBFS - RMS dBFS of a clean source clip.  None when unusable."""
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        mono = _as_mono(y)
        if mono is None or sr <= 0 or mono.size < sr // 4:
            return None
        peak = float(np.max(np.abs(mono)))
        rms = float(np.sqrt(np.mean(np.square(mono))))
        if peak <= 1e-9 or rms <= 1e-9:
            return None
        crest = 20.0 * np.log10(peak / rms)
        if not np.isfinite(crest):
            return None
        return round(float(crest), 2)
    except Exception:
        return None


def dynamics_spec_for_crest(crest: Any) -> dict:
    """Map crest factor to the compression spec: soft/gentle speakers get
    2.0:1 @ -22 dBFS; high-dynamic warriors 3.0:1 @ -25 dBFS."""
    try:
        c = _finite(crest, -1.0)
        if c >= DYNAMICS_CREST_WARRIOR_DB:
            return {
                "class": "warrior",
                "threshold_db": DYNAMICS_WARRIOR_THRESHOLD_DB,
                "ratio": DYNAMICS_WARRIOR_RATIO,
            }
        return {
            "class": "soft",
            "threshold_db": DYNAMICS_SOFT_THRESHOLD_DB,
            "ratio": DYNAMICS_SOFT_RATIO,
        }
    except Exception:
        return {
            "class": "soft",
            "threshold_db": DYNAMICS_SOFT_THRESHOLD_DB,
            "ratio": DYNAMICS_SOFT_RATIO,
        }


def load_dynamics_rows() -> list[dict]:
    """Read Stage 4's dynamics_map.json rows.  Never raises."""
    try:
        from config import STAGE_DIRS
        path = Path(STAGE_DIRS["profile"]) / "dynamics_map.json"
        if not path.is_file():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("rows") if isinstance(data, dict) else data
        return [r for r in (rows or []) if isinstance(r, dict)]
    except Exception:
        return []


def adaptive_compress(y: Any, sample_rate: int, rows: Any) -> tuple[np.ndarray, dict]:
    """Vectorised downward compression with per-region threshold/ratio from
    Stage 4's dynamics map (soft: 2.0:1 @ -22 dBFS, warrior: 3.0:1 @
    -25 dBFS).  Input unchanged when no rows cover the signal.  Never raises."""
    report: dict[str, Any] = {"status": "unchanged", "regions": 0}
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        work = np.asarray(y, dtype=np.float32)
        if sr <= 0 or work.size == 0 or not rows:
            return work, report
        n = work.shape[0]
        valid = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            s = _finite(row.get("start"), -1.0)
            e = _finite(row.get("end"), -1.0)
            thr = _finite(row.get("threshold_db"), DYNAMICS_SOFT_THRESHOLD_DB)
            ratio = _finite(row.get("ratio"), DYNAMICS_SOFT_RATIO)
            if s >= 0 and e > s and 1.0 <= ratio <= 8.0:
                valid.append((s, e, thr, max(1.01, ratio)))
        if not valid:
            return work, report
        report["regions"] = len(valid)

        # per-sample threshold / ratio arrays (region-interpolated, 0.15 s edges)
        t_arr = np.arange(n, dtype=np.float64) / float(sr)
        thr_arr = np.full(n, DYNAMICS_SOFT_THRESHOLD_DB, dtype=np.float64)
        ratio_arr = np.full(n, DYNAMICS_SOFT_RATIO, dtype=np.float64)
        edge = 0.15
        for s, e, thr, ratio in sorted(valid):
            i0 = int(np.clip(round(s * sr), 0, n))
            i1 = int(np.clip(round(e * sr), 0, n))
            if i1 <= i0:
                continue
            thr_arr[i0:i1] = thr
            ratio_arr[i0:i1] = ratio
            # feather the edges so regions crossfade
            fe = max(1, int(round(edge * sr)))
            for idx0, idx1, base in (
                (max(0, i0 - fe), i0, None),
                (i1, min(n, i1 + fe), None),
            ):
                if idx1 > idx0:
                    w = np.linspace(0.0, 1.0, idx1 - idx0, dtype=np.float64)
                    # blend from previous values toward region values
                    thr_arr[idx0:idx1] = thr_arr[idx0:idx1] * (1 - w) + thr * w
                    ratio_arr[idx0:idx1] = ratio_arr[idx0:idx1] * (1 - w) + ratio * w

        mono = _as_mono(work)
        if mono is None:
            return work, report
        # 10 ms block envelope -> per-sample interp
        times, rms = _block_rms_env(mono, sr, block_ms=10.0)
        if rms.size < 3:
            return work, report
        env = np.interp(t_arr, times, rms)
        env = np.maximum(env, 1e-9)
        thr_lin = 10 ** (thr_arr / 20.0)
        over = env > thr_lin
        gain = np.ones(n, dtype=np.float64)
        gain[over] = (thr_lin[over] / env[over]) ** (1.0 - 1.0 / ratio_arr[over])
        gain = np.clip(gain, 0.05, 1.0)
        gain = _smooth_block_gains(gain, sr, smooth_ms=20.0)
        gain = np.clip(gain, 0.0, 1.0)
        out = work * gain.reshape(-1, 1) if work.ndim == 2 else work * gain
        out = np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        report["status"] = "ok"
        return out, report
    except Exception:
        return np.asarray(y, dtype=np.float32), report
