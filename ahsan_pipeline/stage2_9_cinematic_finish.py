"""Round-16 Stage 2-9 cinematic finish engines (additive, finite-safe).

Eight cinematic / cognitive / psychoacoustic engines hooked across Stages
2-9.  Every public entry point never raises: degenerate input, missing
files or non-finite audio return a safe sentinel (empty list / None /
input unchanged / status dict), so a hook failure always degrades to the
exact pre-Round-16 behaviour.

Engines
-------
1. Acoustic scene-cut reverb & ambience reset boundary  (Stage 2/8/9)
2. Clone embedding drift & timbre consistency guard      (Stage 4/6)
3. Bilabial & open-vowel lip-anchor lexical selector    (Stage 2/5)
4. Micro-tremor & whisper breathiness harmonic shaping  (Stage 6/8)
5. Inter-clause micro-pause & em-dash cadence sculptor  (Stage 7)
6. Dynamic speech-to-music spectral masking equalizer   (Stage 9)
7. Episode-level catchphrase & title consistency lock   (Stage 5)
8. Post-master true-peak micro-declipper & codec
   headroom guard                                       (Stage 9)

NumPy-first; SciPy/FFmpeg are optional accelerators and never required.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    # Engine 1 - scene-cut acoustic reset
    "spectral_flux_cut_times",
    "detect_dialogue_pauses",
    "pair_cuts_with_pauses",
    "scene_boundary_fences",
    "load_scene_boundaries",
    # Engine 2 - clone drift guard
    "clone_reference_embedding",
    "clip_embedding",
    "cosine_similarity",
    "clone_drift_score",
    # Engine 3 - lip-anchor lexical choice
    "detect_lip_anchors",
    "lip_anchor_prompt_hint",
    "load_lip_anchor_hint",
    # Engine 4 - whisper breathiness shaper
    "whisper_breathiness",
    "load_whisper_rows",
    # Engine 5 - inter-clause cadence sculptor
    "interclause_targets",
    "sculpt_interclause_pauses",
    # Engine 6 - dynamic vocal pocket EQ
    "speech_active_envelope",
    "dominant_band_peak",
    "background_pocket_eq",
    # Engine 7 - catchphrase consistency lock
    "load_catchphrase_glossary",
    "save_catchphrase_glossary",
    "catchphrase_prompt_hint",
    "enforce_catchphrases",
    # Engine 8 - codec headroom guard
    "true_peak_db",
    "codec_headroom_ceiling",
]

# --------------------------------------------------------------------------- #
# Constants (all documented in ROUND16 verification report)
# --------------------------------------------------------------------------- #
CUT_FLUX_MULT = 3.5            # spectral flux > 3.5x rolling median
CUT_MIN_PAUSE_SEC = 1.2        # cut must sit inside a >= 1.2 s dialogue pause
CUT_MIN_SPACING_SEC = 0.5      # minimum spacing between accepted cuts
CUT_FENCE_FADE_IN_MS = 30.0    # tail fence fade-down at the cut
CUT_FENCE_FADE_OUT_MS = 40.0   # fence release fade-up
CUT_FENCE_MAX_HOLD_SEC = 0.15  # hard cap on post-cut silence hold

DRIFT_MIN_COS = 0.62           # cosine below this = cloned take drifted
EMBED_BANDS = 24               # log-band embedding resolution

WHISPER_BAND_HZ = (1800.0, 4800.0)
WHISPER_LEVEL_DB = -28.0       # aspiration vs voice RMS
WHISPER_CHEST_DB = -3.0        # chest harmonic attenuation below 180 Hz
WHISPER_CHEST_HZ = 180.0

BEAT_ELLIPSIS_MS = 190         # "..." / "..." dramatic beat
BEAT_EM_DASH_MS = 150          # em-dash turn beat
BEAT_VOCATIVE_MS = 110         # vocative address comma beat
CADENCE_MAX_INSERTS = 4
CADENCE_MIN_SLACK_SEC = 0.02

POCKET_CENTER_HZ = 2200.0      # consonant intelligibility dip
POCKET_GAIN_DB = -2.5
POCKET_Q = 1.2
POCKET_BAND_HZ = (1200.0, 3200.0)
POCKET_RAMP_MS = 120.0

ISP_OVERSAMPLE = 4
ISP_TRIGGER_DB = -1.3          # act when any ISP exceeds -1.3 dBTP
ISP_CEILING_DB = -1.5          # brickwall at -1.5 dBTP (0.841 linear)
ISP_LOOKAHEAD_MS = 1.5

_SEED_CATCHPHRASES: dict[str, dict[str, str]] = {
    # source variants -> canonical target renderings (hi/ur).  Episode +
    # vault glossaries merge on top of these seeds.
    "Allahu Akbar": {"hi": "अल्लाहू अकबर", "ur": "اللہ اکبر"},
    "अल्लाहू अकबर": {"hi": "अल्लाहू अकबर", "ur": "اللہ اکبر"},
    "Sultanat-e-Saljuqiya": {"hi": "सल्तनत-ए-सलजूक़िया", "ur": "سلطنتِ سلجوقیہ"},
    "सल्तनत-ए-सलजूक़िया": {"hi": "सल्तनत-ए-सलजूक़िया", "ur": "سلطنتِ سلجوقیہ"},
    "amir": {"hi": "अमीर", "ur": "امیر"},
    "अमीर": {"hi": "अमीर", "ur": "امیر"},
    "beg": {"hi": "बेग", "ur": "بیگ"},
    "बेग": {"hi": "बेग", "ur": "بیग"},
}

_VOCATIVE_TOKENS = (
    "सुल्तान", "अमीर", "बेग", "हे", "ऐ", "जनाब", "मेरे भाई",
    "मेरे दोस्त", "मेरी जान", "सरदार", "खान", "मियाँ",
)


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
    if arr.size == 0 or not np.isfinite(arr).all():
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def _frame_rms(mono: np.ndarray, sr: int, hop_ms: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (frame_start_samples, rms) - vectorised, never raises."""
    try:
        hop = max(1, int(round(sr * hop_ms / 1000.0)))
        win = hop * 2
        if mono.size < win:
            return np.array([0], dtype=np.int64), np.array([float(np.sqrt(np.mean(mono**2)))])
        n_frames = (mono.size - win) // hop + 1
        idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
        frames = mono[idx]
        rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
        starts = (np.arange(n_frames) * hop).astype(np.int64)
        return starts, rms
    except Exception:
        return np.array([0], dtype=np.int64), np.array([0.0])


def _fft_magnitude(x: np.ndarray, sr: int, n_fft: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Mean magnitude spectrum (freqs, mag) - never raises."""
    try:
        mono = _as_mono(x)
        if mono is None or mono.size < 16:
            return np.zeros(1), np.zeros(1)
        n_fft = int(min(n_fft, 2 ** int(np.floor(np.log2(max(16, mono.size))))))
        n_fft = max(64, n_fft)
        hop = n_fft // 2
        n_frames = max(1, (mono.size - n_fft) // hop + 1)
        # bound work on very long inputs
        max_frames = 2048
        if n_frames > max_frames:
            step = n_frames // max_frames
            frame_ids = np.arange(0, n_frames, step)[:max_frames]
        else:
            frame_ids = np.arange(n_frames)
        idx = (np.arange(n_fft)[None, :] + hop * frame_ids[:, None])
        frames = mono[idx] * np.hanning(n_fft)[None, :]
        spec = np.abs(np.fft.rfft(frames, axis=1)).mean(axis=0)
        freqs = np.fft.rfftfreq(n_fft, 1.0 / max(1, sr))
        return freqs, spec
    except Exception:
        return np.zeros(1), np.zeros(1)


def _rbj_mag_response(freqs: np.ndarray, sr: int, kind: str, f0: float, gain_db: float, q: float) -> np.ndarray:
    """Analytic RBJ biquad magnitude response on a frequency grid."""
    try:
        w = 2.0 * np.pi * np.clip(freqs, 1.0, sr * 0.4999) / max(1, sr)
        cos_w = np.cos(w)
        sin_w = np.sin(w)
        A = 10.0 ** (gain_db / 40.0)
        w0 = 2.0 * np.pi * min(max(f0, 1.0), sr * 0.49) / max(1, sr)
        cos0, sin0 = np.cos(w0), np.sin(w0)
        alpha = sin0 / (2.0 * max(q, 0.01))
        if kind == "peaking":
            b0, b1, b2 = 1 + alpha * A, -2 * cos0, 1 - alpha * A
            a0, a1, a2 = 1 + alpha / A, -2 * cos0, 1 - alpha / A
        elif kind == "lowshelf":
            two_sqrtA_alpha = 2.0 * np.sqrt(A) * alpha
            b0 = A * ((A + 1) - (A - 1) * cos0 + two_sqrtA_alpha)
            b1 = 2 * A * ((A - 1) - (A + 1) * cos0)
            b2 = A * ((A + 1) - (A - 1) * cos0 - two_sqrtA_alpha)
            a0 = (A + 1) + (A - 1) * cos0 + two_sqrtA_alpha
            a1 = -2 * ((A - 1) + (A + 1) * cos0)
            a2 = (A + 1) + (A - 1) * cos0 - two_sqrtA_alpha
        elif kind == "bandpass":  # constant 0 dB peak gain
            b0, b1, b2 = alpha, 0.0, -alpha
            a0, a1, a2 = 1 + alpha, -2 * cos0, 1 - alpha
        else:
            return np.ones_like(freqs)
        num = b0 + b1 * np.exp(-1j * w) + b2 * np.exp(-2j * w)
        den = a0 + a1 * np.exp(-1j * w) + a2 * np.exp(-2j * w)
        mag = np.abs(num) / np.maximum(np.abs(den), 1e-12)
        return np.nan_to_num(mag, nan=1.0, posinf=1.0, neginf=1.0)
    except Exception:
        return np.ones_like(freqs)


def _rbj_coeffs(kind: str, f0: float, gain_db: float, q: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """RBJ cookbook biquad coefficients (b, a).  Falls back to identity."""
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
            two_sqrtA_alpha = 2.0 * np.sqrt(A) * alpha
            b0 = A * ((A + 1) - (A - 1) * cos0 + two_sqrtA_alpha)
            b1 = 2 * A * ((A - 1) - (A + 1) * cos0)
            b2 = A * ((A + 1) - (A - 1) * cos0 - two_sqrtA_alpha)
            a0 = (A + 1) + (A - 1) * cos0 + two_sqrtA_alpha
            a1 = -2 * ((A - 1) + (A + 1) * cos0)
            a2 = (A + 1) + (A - 1) * cos0 - two_sqrtA_alpha
        elif kind == "bandpass":  # constant 0 dB peak gain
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


def _apply_biquad(x: Any, sr: int, kind: str, f0: float,
                  gain_db: float, q: float) -> np.ndarray:
    """Apply an RBJ biquad to audio.  SciPy lfilter when importable, else a
    Hann 50% overlap-add magnitude fallback (COLA-normalised).  Works for
    any signal length (episode-scale safe).  Never raises."""
    try:
        work = np.asarray(x, dtype=np.float32)
        if work.size == 0 or sr <= 0:
            return work
        b, a = _rbj_coeffs(kind, f0, gain_db, q, sr)
        if b.size == 1 and a.size == 1 and b[0] == 1.0 and a[0] == 1.0:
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
            # overlap-add with 50% Hann (magnitude-only response)
            block = 8192
            hop = block // 2
            win = np.hanning(block + 1)[:block].astype(np.float64)
            acc = np.zeros(n + block, dtype=np.float64)
            wsum = np.zeros(n + block, dtype=np.float64)
            grid = np.fft.rfftfreq(block, 1.0 / max(1, sr))
            mag = _rbj_mag_response(grid, sr, kind, f0, gain_db, q)
            padded = np.zeros(n + block, dtype=np.float64)
            padded[:n] = channels.mean(axis=1) if ch > 1 else channels[:, 0]
            # filter each channel independently
            for c in range(ch):
                padded[:n] = channels[:, c]
                acc[:] = 0.0
                wsum[:] = 0.0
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


def _ramp_env(n: int, sr: int, starts: list[int], ends: list[int], ramp: int) -> np.ndarray:
    """Envelope that is 1 everywhere except 0 inside [starts, ends] with
    cosine ramps of `ramp` samples on both sides.  Never raises."""
    try:
        env = np.ones(max(1, int(n)), dtype=np.float32)
        ramp = max(1, int(ramp))
        for s, e in zip(starts, ends):
            s = max(0, int(s))
            e = min(env.size, int(e))
            if e <= s:
                continue
            length = e - s
            hole = np.zeros(length, dtype=np.float32)
            r1 = min(ramp, length)
            # entry: 1 -> 0 cosine fall
            t1 = np.linspace(0.0, 1.0, r1, endpoint=False, dtype=np.float32)
            hole[:r1] = 0.5 + 0.5 * np.cos(np.pi * t1)
            r2 = min(ramp, length)
            # exit: 0 -> 1 cosine rise
            t2 = np.linspace(0.0, 1.0, r2, endpoint=True, dtype=np.float32)
            hole[length - r2:] = np.minimum(
                hole[length - r2:], 0.5 - 0.5 * np.cos(np.pi * t2)
            )
            env[s:e] = np.minimum(env[s:e], hole)
        return env
    except Exception:
        return np.ones(max(1, int(n)), dtype=np.float32)


# --------------------------------------------------------------------------- #
# Engine 1 - acoustic scene-cut reverb & ambience reset boundary
# --------------------------------------------------------------------------- #
def spectral_flux_cut_times(y: Any, sample_rate: int) -> list[float]:
    """Hard acoustic cut candidates: spectral flux > CUT_FLUX_MULT x the
    rolling median.  Returns sorted seconds.  Never raises."""
    try:
        mono = _as_mono(y)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if mono is None or sr <= 0 or mono.size < sr:
            return []
        hop = max(1, int(round(sr * 0.023)))          # 23 ms hop
        win = hop * 2                                 # ~46 ms frames
        n_frames = (mono.size - win) // hop + 1
        if n_frames < 16:
            return []
        max_frames = 8192
        if n_frames > max_frames:
            step = n_frames // max_frames
            frame_ids = np.arange(0, n_frames, step)[:max_frames]
        else:
            frame_ids = np.arange(n_frames)
        idx = np.arange(win)[None, :] + hop * frame_ids[:, None]
        frames = mono[idx] * np.hanning(win)[None, :]
        spec = np.abs(np.fft.rfft(frames, axis=1))
        flux = np.maximum(spec[1:] - spec[:-1], 0.0).sum(axis=1)
        if flux.size < 16:
            return []
        # rolling median over +/- 1.25 s
        win_med = max(3, int(round(2.5 * sr / hop)) | 1)
        pad = win_med // 2
        padded = np.pad(flux, (pad, pad), mode="edge")
        view = np.lib.stride_tricks.sliding_window_view(padded, win_med)[::1]
        rolling_med = np.median(view[: flux.size], axis=1)
        thresh = CUT_FLUX_MULT * np.maximum(rolling_med, 1e-9)
        peaks: list[float] = []
        last_t = -1e9
        for i in range(1, flux.size - 1):
            if flux[i] > thresh[i] and flux[i] >= flux[i - 1] and flux[i] >= flux[i + 1]:
                t = (int(frame_ids[i]) + hop) / float(sr)
                if t - last_t >= CUT_MIN_SPACING_SEC:
                    peaks.append(round(t, 3))
                    last_t = t
        return peaks
    except Exception:
        return []


def detect_dialogue_pauses(y: Any, sample_rate: int,
                           min_sec: float = CUT_MIN_PAUSE_SEC) -> list[tuple[float, float]]:
    """Near-silent dialogue pauses (start, end) in seconds >= min_sec.
    Threshold tracks the signal's own 95th-percentile frame RMS.  Never raises."""
    try:
        mono = _as_mono(y)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if mono is None or sr <= 0 or mono.size < sr // 2:
            return []
        starts, rms = _frame_rms(mono, sr, hop_ms=10.0)
        if rms.size < 8:
            return []
        floor = max(10 ** (-52.0 / 20.0), 0.03 * float(np.percentile(rms, 95)))
        quiet = rms < floor
        edges = np.diff(np.pad(quiet.astype(np.int8), (1, 1)))
        q_starts = np.flatnonzero(edges == 1)
        q_ends = np.flatnonzero(edges == -1)
        pauses: list[tuple[float, float]] = []
        for qs, qe in zip(q_starts, q_ends):
            t0 = float(starts[min(qs, starts.size - 1)]) / sr
            t1 = float(starts[min(max(0, qe - 1), starts.size - 1)]) / sr + 0.01
            if t1 - t0 >= min_sec:
                pauses.append((round(t0, 3), round(t1, 3)))
        return pauses
    except Exception:
        return []


def pair_cuts_with_pauses(cut_times: Any, pause_ranges: Any) -> list[dict]:
    """Keep only cuts sitting inside a >= 1.2 s dialogue pause and attach a
    safe post-cut hold (never reaches the next utterance).  Never raises."""
    try:
        cuts = [float(t) for t in (cut_times or []) if _finite(t, -1.0) >= 0.0]
        pauses = [
            (float(a), float(b))
            for a, b in (pause_ranges or [])
            if _finite(a, -1.0) >= 0.0 and _finite(b, -1.0) > _finite(a, -1.0)
        ]
        rows: list[dict] = []
        for t in sorted(cuts):
            for p0, p1 in pauses:
                if p0 <= t <= p1 and (p1 - p0) >= CUT_MIN_PAUSE_SEC:
                    hold = min(
                        CUT_FENCE_MAX_HOLD_SEC,
                        max(0.0, (p1 - t) - 0.05),
                    )
                    rows.append({
                        "time": round(t, 3),
                        "pause_start": round(p0, 3),
                        "pause_end": round(p1, 3),
                        "safe_hold_sec": round(hold, 3),
                    })
                    break
        return rows
    except Exception:
        return []


def load_scene_boundaries() -> list[dict]:
    """Read Stage 2's scene_boundaries.json (dict or list form). Never raises."""
    try:
        from config import STAGE_DIRS
        path = Path(STAGE_DIRS["prepare"]) / "scene_boundaries.json"
        if not path.is_file():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        rows = data.get("boundaries") if isinstance(data, dict) else data
        out = []
        for row in rows or []:
            if isinstance(row, dict) and _finite(row.get("time"), -1.0) >= 0.0:
                out.append(row)
        return out
    except Exception:
        return []


def scene_boundary_fences(rows: Any, sample_rate: int, n_samples: int) -> np.ndarray | None:
    """Fence envelope: 1 everywhere, dipping to 0 at each boundary for
    safe_hold (30 ms fade-in / 40 ms fade-out).  Returns None when there is
    nothing to fence so callers keep the exact base signal.  Never raises."""
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        n = int(n_samples)
        if sr <= 0 or n <= 0 or not rows:
            return None
        starts: list[int] = []
        ends: list[int] = []
        for row in rows:
            t = _finite(row.get("time") if isinstance(row, dict) else row, -1.0)
            if t < 0:
                continue
            hold = CUT_FENCE_MAX_HOLD_SEC
            if isinstance(row, dict):
                hold = float(np.clip(_finite(row.get("safe_hold_sec"), hold), 0.0, CUT_FENCE_MAX_HOLD_SEC))
            s = int(round(t * sr))
            e = int(round((t + hold) * sr))
            if s < 0 or s >= n:
                continue
            starts.append(s)
            ends.append(min(n, max(e, s + 1)))
        if not starts:
            return None
        ramp_in = max(1, int(round(CUT_FENCE_FADE_IN_MS * sr / 1000.0)))
        ramp_out = max(1, int(round(CUT_FENCE_FADE_OUT_MS * sr / 1000.0)))
        # _ramp_env ramps on both sides of each hole with a single ramp size;
        # use the larger so both edges stay click-free.
        env = _ramp_env(n, sr, starts, ends, max(ramp_in, ramp_out))
        return env
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Engine 2 - clone embedding drift & timbre consistency guard
# --------------------------------------------------------------------------- #
def _band_embedding(y: Any, sample_rate: int) -> list[float] | None:
    """24-band log power embedding, L2-normalised.  None when unusable."""
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        mono = _as_mono(y)
        if mono is None or sr <= 0 or mono.size < int(0.15 * sr):
            return None
        freqs, spec = _fft_magnitude(mono, sr, n_fft=4096)
        if spec.size < 8 or float(spec.sum()) <= 0.0:
            return None
        edges = np.geomspace(50.0, min(8000.0, sr * 0.45), EMBED_BANDS + 1)
        bands = np.empty(EMBED_BANDS, dtype=np.float64)
        for i in range(EMBED_BANDS):
            mask = (freqs >= edges[i]) & (freqs < edges[i + 1])
            bands[i] = float(spec[mask].sum()) if np.any(mask) else 0.0
        bands = np.log1p(bands * 1000.0)
        norm = float(np.linalg.norm(bands))
        if not np.isfinite(norm) or norm <= 1e-12:
            return None
        return [round(float(v / norm), 6) for v in bands]
    except Exception:
        return None


def clone_reference_embedding(y: Any, sample_rate: int) -> list[float] | None:
    """Stage-4 per-speaker episode reference centroid (never raises)."""
    return _band_embedding(y, sample_rate)


def clip_embedding(y: Any, sample_rate: int) -> list[float] | None:
    """Stage-6 synthesized-clip embedding (never raises)."""
    return _band_embedding(y, sample_rate)


def cosine_similarity(a: Any, b: Any) -> float:
    """Cosine of two embedding vectors; 0.0 on any issue.  Never raises."""
    try:
        va = np.asarray(a, dtype=np.float64).ravel()
        vb = np.asarray(b, dtype=np.float64).ravel()
        if va.size == 0 or vb.size == 0 or va.size != vb.size:
            return 0.0
        if not np.isfinite(va).all() or not np.isfinite(vb).all():
            return 0.0
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        return float(np.clip(np.dot(va, vb) / (na * nb), -1.0, 1.0))
    except Exception:
        return 0.0


def clone_drift_score(clip: Any, sample_rate: int, reference_embedding: Any) -> float:
    """Cosine similarity between a synthesized clip and the Stage-4
    reference centroid.  Returns 0.0 (max drift) when either side is
    unusable so the guard retries/falls back instead of trusting a
    stranger's voice.  Never raises."""
    try:
        if not reference_embedding:
            return 0.0
        emb = clip_embedding(clip, sample_rate)
        if emb is None:
            return 0.0
        return cosine_similarity(emb, reference_embedding)
    except Exception:
        return 0.0


# --------------------------------------------------------------------------- #
# Engine 3 - bilabial & open-vowel lip-anchor lexical selector
# --------------------------------------------------------------------------- #
def detect_lip_anchors(y: Any, sample_rate: int) -> dict:
    """Prominent bilabial-closure bursts (p/b/m proxies) and open-vowel
    peaks (aa/oo proxies) from the source vocal envelope.  Returns
    {"anchors": [{time, kind}], "count": n, "status": ...}.  Never raises."""
    out: dict[str, Any] = {"anchors": [], "count": 0, "status": "unavailable"}
    try:
        mono = _as_mono(y)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if mono is None or sr <= 0 or mono.size < sr:
            return out
        hop_ms = 10.0
        starts, rms = _frame_rms(mono, sr, hop_ms=hop_ms)
        if rms.size < 16:
            return out
        ref = float(np.percentile(rms, 95))
        if ref <= 1e-9:
            out["status"] = "silent"
            return out
        anchors: list[dict] = []

        # (a) bilabial proxy: short energy dip followed by a burst
        dip = rms < 0.25 * ref
        edges = np.diff(np.pad(dip.astype(np.int8), (1, 1)))
        d_starts = np.flatnonzero(edges == 1)
        d_ends = np.flatnonzero(edges == -1)
        for qs, qe in zip(d_starts, d_ends):
            dur_ms = (int(qe) - int(qs)) * hop_ms
            if not (15.0 <= dur_ms <= 110.0):
                continue
            burst_idx = int(qe)
            if burst_idx >= rms.size:
                continue
            if rms[burst_idx] >= 1.35 * ref:
                t = float(starts[min(burst_idx, starts.size - 1)]) / sr
                anchors.append({"time": round(t, 3), "kind": "bilabial"})

        # (b) open-vowel proxy: sustained loud plateau with low centroid
        loud = rms >= np.percentile(rms, 75)
        edges2 = np.diff(np.pad(loud.astype(np.int8), (1, 1)))
        l_starts = np.flatnonzero(edges2 == 1)
        l_ends = np.flatnonzero(edges2 == -1)
        freqs, _ = _fft_magnitude(mono, sr, n_fft=2048)
        for qs, qe in zip(l_starts, l_ends):
            dur_ms = (int(qe) - int(qs)) * hop_ms
            if dur_ms < 120.0:
                continue
            s0 = int(starts[min(qs, starts.size - 1)])
            s1 = int(starts[min(max(0, qe - 1), starts.size - 1)]) + int(sr * hop_ms / 1000.0) * 2
            seg = mono[max(0, s0): min(mono.size, max(s0 + 64, s1))]
            if seg.size < 64:
                continue
            fs, sp = _fft_magnitude(seg, sr, n_fft=2048)
            if sp.size < 8 or float(sp.sum()) <= 0.0:
                continue
            centroid = float((fs * sp).sum() / max(sp.sum(), 1e-12))
            low_mask = (fs >= 200.0) & (fs <= 1200.0)
            low_ratio = float(sp[low_mask].sum() / max(sp.sum(), 1e-12)) if np.any(low_mask) else 0.0
            if centroid < 2000.0 and low_ratio >= 0.45:
                t = (s0 + s1) / 2.0 / sr
                anchors.append({"time": round(float(t), 3), "kind": "open_vowel"})

        # de-duplicate: min 80 ms spacing, newest wins
        anchors.sort(key=lambda r: r["time"])
        kept: list[dict] = []
        for row in anchors:
            if not kept or row["time"] - kept[-1]["time"] >= 0.08:
                kept.append(row)
        kept = kept[:200]
        out = {"anchors": kept, "count": len(kept), "status": "ok"}
        return out
    except Exception:
        return out


def lip_anchor_prompt_hint(anchors: dict) -> str:
    """Compact instruction for the Stage-5 translation prompt. Never raises."""
    try:
        if not isinstance(anchors, dict) or not anchors.get("count"):
            return ""
        n_bili = sum(1 for r in anchors.get("anchors", []) if r.get("kind") == "bilabial")
        n_open = int(anchors.get("count", 0)) - n_bili
        return (
            "Lip-sync anchors: the source performance has "
            f"{n_bili} bilabial closure point(s) (p/b/m) and {n_open} wide-open "
            "vowel peak(s) (aa/oo). When the morae budget permits, prefer natural "
            "synonyms whose Hindi/Urdu bilabial syllables (प, ब, म) or open-vowel "
            "syllables (आ, ओ) land on those stressed points; never distort meaning "
            "or exceed the duration budget to chase an anchor."
        )
    except Exception:
        return ""


def load_lip_anchor_hint() -> str:
    """Read Stage 2's lip_anchors.json and build the prompt hint. Never raises."""
    try:
        from config import STAGE_DIRS
        path = Path(STAGE_DIRS["prepare"]) / "lip_anchors.json"
        if not path.is_file():
            return ""
        data = json.loads(path.read_text(encoding="utf-8"))
        return lip_anchor_prompt_hint(data if isinstance(data, dict) else {})
    except Exception:
        return ""


# --------------------------------------------------------------------------- #
# Engine 4 - micro-tremor & whisper breathiness harmonic shaping
# --------------------------------------------------------------------------- #
def whisper_breathiness(audio: Any, sample_rate: int, env: Any) -> np.ndarray:
    """Blend pitch-modulated band-passed aspiration (1.8-4.8 kHz at -28 dB
    rel voice RMS) and attenuate chest harmonics (<180 Hz by -3.0 dB) where
    the whisper envelope is active.  Returns the input unchanged on any
    issue or empty envelope.  Never raises."""
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        work = np.asarray(audio, dtype=np.float32)
        if sr <= 0 or work.size == 0:
            return work
        envelope = np.asarray(env, dtype=np.float32).ravel()
        envelope = np.nan_to_num(envelope, nan=0.0, posinf=0.0, neginf=0.0)
        if envelope.size == 0 or float(np.max(np.abs(envelope))) <= 0.0:
            return work
        n = work.shape[0] if work.ndim >= 1 else 0
        if n == 0:
            return work
        if envelope.size < n:
            envelope = np.pad(envelope, (0, n - envelope.size))
        envelope = envelope[:n]
        envelope = np.clip(envelope, 0.0, 1.0)

        mono = _as_mono(work)
        if mono is None:
            return work
        active = envelope > 0.5
        voice = mono[active] if int(active.sum()) > sr // 10 else mono
        voice_rms = float(np.sqrt(np.mean(np.square(voice)))) if voice.size else 0.0
        if voice_rms <= 1e-9:
            return work

        # aspiration: band-pass 1.8-4.8 kHz
        aspiration = _apply_biquad(
            work, sr, "bandpass",
            float(np.sqrt(WHISPER_BAND_HZ[0] * WHISPER_BAND_HZ[1])),
            0.0, 0.7,
        )
        asp_mono = _as_mono(aspiration)
        asp_rms = float(np.sqrt(np.mean(np.square(asp_mono)))) if asp_mono is not None else 0.0
        if asp_rms <= 1e-12:
            return work
        target_rms = voice_rms * (10 ** (WHISPER_LEVEL_DB / 20.0))
        asp_gain = np.float32(np.clip(target_rms / asp_rms, 0.0, 4.0))

        # chest harmonics: smooth -3.0 dB shelf below 180 Hz
        shaped = _apply_biquad(work, sr, "lowshelf", WHISPER_CHEST_HZ,
                               WHISPER_CHEST_DB, 0.7)

        # syllable-following aspiration modulation (pitch-modulated layer)
        starts, vrms = _frame_rms(mono, sr, hop_ms=8.0)
        if vrms.size > 4:
            mod = np.interp(np.arange(n), starts.astype(np.float64), vrms)
            mod = mod / max(float(np.percentile(mod, 95)), 1e-9)
            mod = np.clip(mod, 0.15, 1.5).astype(np.float32)
        else:
            mod = np.ones(n, dtype=np.float32)
        asp = aspiration * (asp_gain * mod)[:, None] if aspiration.ndim == 2 else aspiration * (asp_gain * mod)

        env_c = envelope.reshape(-1, 1) if work.ndim == 2 else envelope
        out = work * (1.0 - env_c) + (shaped + asp) * env_c
        return np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    except Exception:
        return np.asarray(audio, dtype=np.float32)


def load_whisper_rows() -> list[dict]:
    """Union of Stage-4 effort-map whisper_soft rows and Stage-6
    whisper_marks.json ([whispers] text tags).  Never raises."""
    rows: list[dict] = []
    seen: set[tuple[float, float]] = set()

    def _add(start: Any, end: Any) -> None:
        try:
            s = _finite(start, -1.0)
            e = _finite(end, -1.0)
            if s < 0 or e <= s:
                return
            key = (round(s, 3), round(e, 3))
            if key in seen:
                return
            seen.add(key)
            rows.append({"start": round(s, 3), "end": round(e, 3)})
        except Exception:
            return

    try:
        from config import STAGE_DIRS
        effort_path = Path(STAGE_DIRS["profile"]) / "vocal_effort_map.json"
        if effort_path.is_file():
            data = json.loads(effort_path.read_text(encoding="utf-8"))
            iterable = data.values() if isinstance(data, dict) else (data or [])
            for row in iterable:
                if not isinstance(row, dict):
                    continue
                effort = str(row.get("effort") or row.get("tag") or "").lower()
                tags = row.get("tags") or []
                tag_text = " ".join(str(t) for t in tags).lower() if isinstance(tags, list) else str(tags).lower()
                if "whisper" in effort or "whisper" in tag_text:
                    _add(row.get("start", row.get("t0")), row.get("end", row.get("t1")))
        marks_path = Path(STAGE_DIRS["tts"]) / "whisper_marks.json"
        if marks_path.is_file():
            data = json.loads(marks_path.read_text(encoding="utf-8"))
            iterable = data.get("rows") if isinstance(data, dict) else (data or [])
            for row in iterable or []:
                if isinstance(row, dict):
                    _add(row.get("start"), row.get("end"))
    except Exception:
        return rows
    return rows


# --------------------------------------------------------------------------- #
# Engine 5 - inter-clause micro-pause & em-dash cadence sculptor
# --------------------------------------------------------------------------- #
def interclause_targets(text: Any) -> list[dict]:
    """Dramatic clause markers -> rhythmic beats (ms).  Never raises."""
    try:
        src = str(text or "")
        if not src.strip():
            return []
        targets: list[dict] = []
        if re.search(r"\.{2,}|…|⋯", src):
            targets.append({"kind": "ellipsis", "beat_ms": BEAT_ELLIPSIS_MS})
        if "—" in src or "–" in src or " - " in src:
            targets.append({"kind": "em_dash", "beat_ms": BEAT_EM_DASH_MS})
        # vocative address pauses: comma right after an address token
        for tok in _VOCATIVE_TOKENS:
            for m in re.finditer(re.escape(tok) + r"\s*,", src):
                targets.append({"kind": "vocative", "beat_ms": BEAT_VOCATIVE_MS,
                                "at": m.start()})
                break
        # keep chronological order for ellipsis/dash by text position
        if targets and len(targets) > 1:
            for t in targets:
                if "at" not in t:
                    m = re.search(r"\.{2,}|…|—" , src)
                    t["at"] = m.start() if m else 0
            targets.sort(key=lambda t: t.get("at", 0))
        return targets[:CADENCE_MAX_INSERTS]
    except Exception:
        return []


def sculpt_interclause_pauses(audio: Any, sample_rate: int, text: Any,
                              slot_sec: float) -> tuple[np.ndarray, dict]:
    """Lengthen internal quiet islands of dramatic multi-clause lines to the
    110-190 ms rhythmic beat when slot slack allows.  Returns (audio, report);
    input returned unchanged whenever nothing safe can be done. Never raises."""
    report: dict[str, Any] = {"status": "unchanged", "inserted": 0, "beats": []}
    try:
        work = np.asarray(audio, dtype=np.float32)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0 or work.size == 0:
            report["status"] = "unavailable"
            return work, report
        targets = interclause_targets(text)
        if not targets:
            report["status"] = "no_clause_markers"
            return work, report
        n = work.shape[0]
        slot = _finite(slot_sec, 0.0)
        slack = slot - (n / sr) if slot > 0 else 0.0
        if slack < CADENCE_MIN_SLACK_SEC:
            report["status"] = "no_slack"
            return work, report

        mono = _as_mono(work)
        if mono is None:
            report["status"] = "unavailable"
            return work, report
        starts, rms = _frame_rms(mono, sr, hop_ms=5.0)
        if rms.size < 12:
            report["status"] = "unavailable"
            return work, report
        ref = float(np.percentile(rms, 95))
        if ref <= 1e-9:
            report["status"] = "silent"
            return work, report
        quiet = rms < max(10 ** (-45.0 / 20.0), 0.04 * ref)
        edges = np.diff(np.pad(quiet.astype(np.int8), (1, 1)))
        q_starts = np.flatnonzero(edges == 1)
        q_ends = np.flatnonzero(edges == -1)
        hop_s = 0.005
        islands: list[tuple[float, float]] = []
        for qs, qe in zip(q_starts, q_ends):
            t0 = qs * hop_s
            t1 = qe * hop_s
            # internal only: >= 60 ms from both clip edges
            if t0 < 0.06 or t1 > (n / sr) - 0.06:
                continue
            if t1 - t0 < 0.03:
                continue
            islands.append((t0, t1))
        if not islands:
            report["status"] = "no_internal_islands"
            return work, report

        remaining = float(slack)
        insertions: list[tuple[int, int]] = []  # (sample_index, zero_rows)
        used = 0
        for tgt in targets:
            if used >= CADENCE_MAX_INSERTS or remaining < 0.005:
                break
            beat_sec = float(tgt["beat_ms"]) / 1000.0
            # pick the island whose duration is furthest below the beat
            best = None
            best_need = 0.0
            for t0, t1 in islands:
                need = beat_sec - (t1 - t0)
                if need > best_need:
                    best = (t0, t1)
                    best_need = need
            if best is None or best_need <= 0.001:
                continue
            need = min(best_need, remaining)
            if need < 0.005:
                continue
            rows = int(round(need * sr))
            if rows < 1:
                continue
            at = int(round(((best[0] + best[1]) / 2.0) * sr))
            at = int(np.clip(at, 0, n))
            insertions.append((at, rows))
            remaining -= rows / sr
            islands.remove(best)
            used += 1
            report["beats"].append({"kind": tgt["kind"], "ms": int(tgt["beat_ms"]), "added_ms": round(float(need) * 1000, 1)})

        if not insertions:
            report["status"] = "no_safe_insertion"
            return work, report

        insertions.sort(key=lambda p: p[0])
        if work.ndim == 2:
            pieces = []
            prev = 0
            for at, rows in insertions:
                pieces.append(work[prev:at])
                pieces.append(np.zeros((rows, work.shape[1]), dtype=np.float32))
                prev = at
            pieces.append(work[prev:])
            out = np.concatenate(pieces, axis=0)
        else:
            pieces = []
            prev = 0
            for at, rows in insertions:
                pieces.append(work[prev:at])
                pieces.append(np.zeros(rows, dtype=np.float32))
                prev = at
            pieces.append(work[prev:])
            out = np.concatenate(pieces, axis=0)
        if out.shape[0] > int(slot * sr):
            out = out[: int(slot * sr)]
        report["status"] = "ok"
        report["inserted"] = used
        return out.astype(np.float32), report
    except Exception:
        return np.asarray(audio, dtype=np.float32), report


# --------------------------------------------------------------------------- #
# Engine 6 - dynamic speech-to-music spectral masking equalizer
# --------------------------------------------------------------------------- #
def speech_active_envelope(n_samples: int, sample_rate: int,
                           speech_intervals: Any = None,
                           dialogue_path: Any = None,
                           ramp_ms: float = POCKET_RAMP_MS) -> np.ndarray | None:
    """0..1 speech-active envelope (120 ms cosine ramps).  Uses explicit
    intervals when given, else derives activity from a dialogue stem.
    None when no activity information exists.  Never raises."""
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        n = int(n_samples)
        if sr <= 0 or n <= 0:
            return None
        spans: list[tuple[float, float]] = []
        for row in speech_intervals or []:
            if isinstance(row, dict):
                s = _finite(row.get("start", row.get("t0")), -1.0)
                e = _finite(row.get("end", row.get("t1")), -1.0)
            elif isinstance(row, (list, tuple)) and len(row) >= 2:
                s, e = _finite(row[0], -1.0), _finite(row[1], -1.0)
            else:
                continue
            if s >= 0 and e > s:
                spans.append((s, e))
        if not spans and dialogue_path is not None:
            try:
                import soundfile as sf
                path = Path(dialogue_path)
                if path.is_file():
                    info = sf.info(str(path))
                    dur = float(info.duration or 0.0)
                    if dur > 0:
                        spans = [(0.0, dur)]  # placeholder replaced below
                        # frame-energy activity instead of full-span
                        dg, dgr = sf.read(str(path), dtype="float32", always_2d=True)
                        dgr = int(dgr) or sr
                        mono = _as_mono(dg)
                        if mono is not None:
                            _, frms = _frame_rms(mono, dgr, hop_ms=20.0)
                            if frms.size:
                                thr = max(10 ** (-45.0 / 20.0), 0.05 * float(np.percentile(frms, 95)))
                                active = frms > thr
                                spans = []
                                edges = np.diff(np.pad(active.astype(np.int8), (1, 1)))
                                for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
                                    spans.append((a * 0.02, b * 0.02))
            except Exception:
                spans = []
        if not spans:
            return None
        env = np.zeros(n, dtype=np.float32)
        ramp = max(1, int(round(ramp_ms * sr / 1000.0)))
        for s, e in spans:
            i0 = int(np.clip(round(s * sr), 0, n))
            i1 = int(np.clip(round(e * sr), 0, n))
            if i1 <= i0:
                continue
            env[i0:i1] = 1.0
            up = min(i1, i0 + ramp)
            if up > i0:
                t = np.linspace(0.0, 1.0, up - i0, endpoint=False, dtype=np.float32)
                env[i0:up] = np.maximum(env[i0:up], 0.5 - 0.5 * np.cos(np.pi * t))
            dn = max(i0, i1 - ramp)
            if i1 > dn:
                t = np.linspace(0.0, 1.0, i1 - dn, endpoint=True, dtype=np.float32)
                env[dn:i1] = np.maximum(env[dn:i1], 0.5 + 0.5 * np.cos(np.pi * t))
        return env
    except Exception:
        return None


def dominant_band_peak(y: Any, sample_rate: int,
                       lo_hz: float = POCKET_BAND_HZ[0],
                       hi_hz: float = POCKET_BAND_HZ[1]) -> tuple[float, float]:
    """Dominant spectral peak (Hz, dB rel to band mean) of the score inside
    the consonant-intelligibility band.  (0.0, 0.0) on any issue. Never raises."""
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return 0.0, 0.0
        freqs, spec = _fft_magnitude(y, sr, n_fft=8192)
        if spec.size < 8:
            return 0.0, 0.0
        band = (freqs >= lo_hz) & (freqs <= hi_hz)
        if not np.any(band):
            return 0.0, 0.0
        band_spec = spec[band]
        band_freqs = freqs[band]
        if band_spec.size == 0 or float(band_spec.max()) <= 0.0:
            return 0.0, 0.0
        k = int(np.argmax(band_spec))
        peak_hz = float(band_freqs[k])
        mean_db = 20.0 * np.log10(max(float(band_spec.mean()), 1e-12))
        peak_db = 20.0 * np.log10(max(float(band_spec[k]), 1e-12))
        return round(peak_hz, 1), round(peak_db - mean_db, 2)
    except Exception:
        return 0.0, 0.0


def background_pocket_eq(bg: Any, sample_rate: int, speech_env: Any) -> tuple[np.ndarray, dict]:
    """Gentle -2.5 dB peaking dip at 2.2 kHz (Q=1.2) on the background stem,
    active ONLY while the speech envelope is up (120 ms crossfade), so the
    score yields a vocal pocket without losing overall level.  Never raises."""
    report: dict[str, Any] = {"status": "unchanged", "gain_db": 0.0}
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        work = np.asarray(bg, dtype=np.float32)
        if sr <= 0 or work.size == 0:
            report["status"] = "unavailable"
            return work, report
        env = np.asarray(speech_env, dtype=np.float32).ravel()
        env = np.nan_to_num(env, nan=0.0, posinf=0.0, neginf=0.0)
        if env.size == 0 or float(np.max(np.abs(env))) <= 0.0:
            report["status"] = "no_speech"
            return work, report
        n = work.shape[0]
        if env.size < n:
            env = np.pad(env, (0, n - env.size))
        env = np.clip(env[:n], 0.0, 1.0)

        dipped = _apply_biquad(work, sr, "peaking", POCKET_CENTER_HZ,
                               POCKET_GAIN_DB, POCKET_Q)
        env_c = env.reshape(-1, 1) if work.ndim == 2 else env
        out = work * (1.0 - env_c) + dipped * env_c
        out = np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        report["status"] = "ok"
        report["gain_db"] = POCKET_GAIN_DB
        return out, report
    except Exception:
        return np.asarray(bg, dtype=np.float32), report


# --------------------------------------------------------------------------- #
# Engine 7 - episode-level character catchphrase & title consistency lock
# --------------------------------------------------------------------------- #
def load_catchphrase_glossary() -> dict[str, dict[str, str]]:
    """Merged glossary: seeds < SERIES vault < episode stage file.
    Never raises."""
    merged: dict[str, dict[str, str]] = {k: dict(v) for k, v in _SEED_CATCHPHRASES.items()}
    try:
        from config import STAGE_DIRS
        candidates: list[Path] = []
        try:
            from config import ENABLE_SERIES_CONTINUITY_VAULT, SERIES_VAULT_DIR
            if ENABLE_SERIES_CONTINUITY_VAULT:
                candidates.append(Path(SERIES_VAULT_DIR) / "catchphrase_glossary.json")
        except Exception:
            pass
        candidates.append(Path(STAGE_DIRS["translation"]) / "catchphrase_glossary.json")
        for path in candidates:
            try:
                if not path.is_file():
                    continue
                data = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    for key, val in data.items():
                        if isinstance(val, dict) and val:
                            merged[str(key)] = {**merged.get(str(key), {}), **{
                                str(k): str(v) for k, v in val.items()
                            }}
            except Exception:
                continue
    except Exception:
        return merged
    return merged


def save_catchphrase_glossary(glossary: Any) -> bool:
    """Persist the episode glossary (and mirror it into the series vault
    when ENABLE_SERIES_CONTINUITY_VAULT is on).  False on any issue."""
    try:
        if not isinstance(glossary, dict) or not glossary:
            return False
        from config import STAGE_DIRS
        payload = json.dumps(glossary, ensure_ascii=False, indent=2)
        stage_path = Path(STAGE_DIRS["translation"]) / "catchphrase_glossary.json"
        stage_path.parent.mkdir(parents=True, exist_ok=True)
        stage_path.write_text(payload, encoding="utf-8")
        try:
            from config import ENABLE_SERIES_CONTINUITY_VAULT, SERIES_VAULT_DIR
            if ENABLE_SERIES_CONTINUITY_VAULT:
                vault = Path(SERIES_VAULT_DIR)
                vault.mkdir(parents=True, exist_ok=True)
                (vault / "catchphrase_glossary.json").write_text(payload, encoding="utf-8")
        except Exception:
            pass
        return True
    except Exception:
        return False


def catchphrase_prompt_hint(glossary: Any, limit: int = 24) -> str:
    """Mandatory-rendering line for the Stage-5 system prompt. Never raises."""
    try:
        if not isinstance(glossary, dict) or not glossary:
            return ""
        pairs = []
        for src, val in list(glossary.items())[:limit]:
            if not isinstance(val, dict):
                continue
            target = str(val.get("hi") or val.get("ur") or val.get("target") or "")
            if src and target:
                pairs.append(f"'{src}' as '{target}'")
        if not pairs:
            return ""
        return (
            "Mandatory fixed renderings (use these EXACT forms every time the "
            "phrase occurs, in every scene): " + "; ".join(pairs) + "."
        )
    except Exception:
        return ""


def enforce_catchphrases(text: Any, glossary: Any, target_language: Any = "hi") -> tuple[str, int]:
    """Deterministic post-translation lock: replace verbatim untranslated
    source leaks of glossary phrases with the canonical target rendering.
    Returns (text, replacements).  Never raises."""
    try:
        out = str(text or "")
        if not out or not isinstance(glossary, dict):
            return out, 0
        lang = "ur" if str(target_language or "").lower().startswith("ur") else "hi"
        changed = 0
        for src, val in glossary.items():
            if not isinstance(val, dict) or not src:
                continue
            target = str(val.get(lang) or val.get("hi") or val.get("ur") or val.get("target") or "")
            if not target:
                continue
            src = str(src)
            if src == target:
                continue
            if src in out and target not in out:
                out = out.replace(src, target)
                changed += 1
        return out, changed
    except Exception:
        return str(text or ""), 0


# --------------------------------------------------------------------------- #
# Engine 8 - post-master true-peak micro-declipper & codec headroom guard
# --------------------------------------------------------------------------- #
def true_peak_db(y: Any, sample_rate: int, oversample: int = ISP_OVERSAMPLE) -> float:
    """Oversampled inter-sample peak in dBTP (linear full scale = 0 dB).
    Returns -120.0 on any issue.  Never raises."""
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        work = np.asarray(y, dtype=np.float64)
        if sr <= 0 or work.size == 0:
            return -120.0
        work = np.nan_to_num(work, nan=0.0, posinf=0.0, neginf=0.0)
        if work.ndim == 1:
            work = work[:, None]
        os_fac = max(2, int(oversample))
        peak = 0.0
        for ch in range(work.shape[1]):
            x = work[:, ch]
            if x.size < 2:
                peak = max(peak, float(np.max(np.abs(x))) if x.size else 0.0)
                continue
            try:
                from scipy.signal import resample_poly  # type: ignore
                up = resample_poly(x, os_fac, 1)
            except Exception:
                t_old = np.arange(x.size, dtype=np.float64)
                t_new = np.arange(0.0, x.size - 1 + 1e-9, 1.0 / os_fac)
                up = np.interp(t_new, t_old, x)
            peak = max(peak, float(np.max(np.abs(up))) if up.size else 0.0)
        if peak <= 0.0:
            return -120.0
        return round(float(20.0 * np.log10(peak)), 3)
    except Exception:
        return -120.0


def codec_headroom_ceiling(y: Any, sample_rate: int) -> tuple[np.ndarray, dict]:
    """4x-oversampled ISP check; when any transient exceeds -1.3 dBTP apply
    a transparent 1.5 ms look-ahead brickwall ceiling at -1.5 dBTP (0.841
    linear) so the post-AAC `_post_encode_tp_check`-style gate stays
    <= -1.0 dBTP.  Returns (audio, report); untouched when below trigger.
    Never raises."""
    report: dict[str, Any] = {"status": "below_trigger", "before_dbtp": None,
                              "after_dbtp": None, "ceiling_db": ISP_CEILING_DB}
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        work = np.asarray(y, dtype=np.float32)
        if sr <= 0 or work.size == 0:
            report["status"] = "unavailable"
            return work, report
        before = true_peak_db(work, sr, ISP_OVERSAMPLE)
        report["before_dbtp"] = before
        if before <= ISP_TRIGGER_DB or before <= -119.0:
            report["status"] = "below_trigger"
            return work, report

        ceiling = 10 ** (ISP_CEILING_DB / 20.0)  # 0.8414...
        # per-sample peak of the 4x upsampled signal, decimated back
        work2 = work if work.ndim == 2 else work[:, None]
        n, ch = work2.shape
        peaks = np.zeros(n, dtype=np.float64)
        for c in range(ch):
            x = work2[:, c].astype(np.float64)
            try:
                from scipy.signal import resample_poly  # type: ignore
                up = resample_poly(x, ISP_OVERSAMPLE, 1)
            except Exception:
                t_old = np.arange(n, dtype=np.float64)
                t_new = np.arange(0.0, n - 1 + 1e-9, 1.0 / ISP_OVERSAMPLE)
                up = np.interp(t_new, t_old, x)
            if up.size >= n * ISP_OVERSAMPLE:
                grp = up[: n * ISP_OVERSAMPLE].reshape(n, ISP_OVERSAMPLE)
                peaks = np.maximum(peaks, np.max(np.abs(grp), axis=1))
            elif up.size:
                idx = np.linspace(0, up.size - 1, n).astype(np.int64)
                peaks = np.maximum(peaks, np.abs(up[idx]))
        peaks = np.maximum(peaks, 1e-9)
        g_req = np.minimum(1.0, ceiling / peaks)

        # 1.5 ms look-ahead block minimum + short smoothing (click-free)
        block = max(1, int(round(ISP_LOOKAHEAD_MS * sr / 1000.0)))
        n_blocks = (n + block - 1) // block
        pad = n_blocks * block - n
        g_pad = np.pad(g_req, (0, pad), mode="edge")
        g_block = g_pad.reshape(n_blocks, block).min(axis=1)
        # 2-block moving average over the block sequence -> soft attack
        if n_blocks >= 3:
            g_smooth = np.convolve(g_block, np.ones(3) / 3.0, mode="same")
            g_smooth = np.minimum(g_smooth, g_block)  # never exceed required gain
        else:
            g_smooth = g_block
        g_exp = np.repeat(g_smooth, block)[:n]
        # final one-pass smoothing to remove block edges
        kernel = max(1, int(round(0.5 * sr / 1000.0)))  # 0.5 ms
        if kernel > 1 and n > kernel * 4:
            g_exp = np.convolve(g_exp, np.ones(kernel) / kernel, mode="same")
            g_exp = np.minimum(g_exp, g_req + 1e-6)
        g_exp = np.clip(g_exp, 0.0, 1.0).astype(np.float32)

        out = work2 * g_exp.reshape(-1, 1)
        out = np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        if work.ndim == 1:
            out = out[:, 0]
        after = true_peak_db(out, sr, ISP_OVERSAMPLE)
        report["after_dbtp"] = after
        report["status"] = "limited"
        return out, report
    except Exception:
        return np.asarray(y, dtype=np.float32), report
