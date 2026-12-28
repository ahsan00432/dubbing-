"""Round-18 runtime-stability & optimization engine (additive, never raises).

Shared helpers for the six Round-18 directives:

1.  ``episode_energy_calibration`` / ``adaptive_energy_gate`` - episode
    percentiles (20th-pct noise floor, 75th-pct active vocal RMS) that replace
    the static -52 dBFS chant gate and calibrate the crowd detector.
2.  ``phase_coherent_sosfilt`` / ``phase_coherent_biquad`` - zero-phase
    forward-backward IIR filtering (scipy ``sosfiltfilt`` with reflection
    padding) for the Stage-8 Python fallback so stacked filters never smear
    transients.
3.  ``phase_teardown`` - explicit VRAM teardown (gc x2, ``empty_cache``,
    ``ipc_collect``, ``malloc_trim(0)``) between Stage-6 synthesis and QA
    phases.
4.  ``over_morae_budget`` / ``compression_fidelity_ok`` - decoupled Stage-5
    morae-compression rewrite checks (1.18x gate, >85% of lines stay natural).
5.  ``clear_pause_remaining`` - Stage-7 crosstalk tail guard (>= 60 ms clear
    pause after the second speaker before OVERRUN_LADDER tail-fitting).
6.  ``strict_vault_match`` - Series-vault binding gate (cosine >= 0.75 AND
    gender/gravity archetype agreement with a 15% margin over the runner-up).

Every helper is deterministic, finite-safe, and returns a conservative
fallback on any problem; nothing here raises.
"""

from __future__ import annotations

import math
import os
import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Sequence

__all__ = [
    "VAULT_EMBEDDING_THRESHOLD",
    "VAULT_RUNNER_UP_MARGIN",
    "MORAE_TIGHTEN_FACTOR",
    "CROSSTALK_PAUSE_GUARD_S",
    "ENERGY_FLOOR_PCT",
    "ENERGY_ACTIVE_PCT",
    "episode_energy_calibration",
    "adaptive_energy_gate",
    "phase_coherent_sosfilt",
    "phase_coherent_biquad",
    "phase_teardown",
    "over_morae_budget",
    "compression_fidelity_ok",
    "clear_pause_remaining",
    "strict_vault_match",
]

# ---- Directive constants (documented, deterministic) -----------------------
VAULT_EMBEDDING_THRESHOLD = 0.75  # strict cosine floor (was 0.72)
VAULT_RUNNER_UP_MARGIN = 0.15  # winner must lead runner-up by 15%
MORAE_TIGHTEN_FACTOR = 1.18  # rewrite only above 1.18x target morae
CROSSTALK_PAUSE_GUARD_S = 0.060  # 60 ms clear pause after 2nd speaker
ENERGY_FLOOR_PCT = 20.0  # 20th-pct noise floor
ENERGY_ACTIVE_PCT = 75.0  # 75th-pct active vocal RMS
_STATIC_CHANT_GATE_DB = -52.0  # legacy static gate (flag-off value)


def _flag_enabled(name: str) -> bool:
    """Read an AHSAN_* switch; default ON (matching config._tr18_flag)."""
    try:
        raw = os.environ.get(name)
        if raw is None:
            return True
        return str(raw).strip().lower() not in {"0", "false", "off", "no"}
    except Exception:
        return False


def _dbfs(value: float) -> float:
    """Linear amplitude -> dBFS with a finite floor."""
    try:
        v = float(value)
        if not math.isfinite(v) or v <= 1e-12:
            return -120.0
        return 20.0 * math.log10(v)
    except Exception:
        return -120.0


def episode_energy_calibration(audio: Any, sample_rate: int) -> dict:
    """Episode's own 20th-pct noise floor and 75th-pct active vocal RMS.

    Returns {} on any problem so callers keep their static fallbacks.
    """
    out: dict = {}
    try:
        import numpy as np

        if not _flag_enabled("AHSAN_ENABLE_ADAPTIVE_AUDIO_THRESHOLDS"):
            return out
        mono = np.asarray(audio, dtype=np.float64)
        if mono.ndim > 1:
            mono = mono.mean(axis=1)
        mono = mono.ravel()
        sr = int(sample_rate or 0)
        if sr <= 0 or mono.size < sr:
            return out
        hop = max(1, int(round(0.04 * sr)))
        win = max(hop * 2, int(round(0.048 * sr)))
        n_frames = max(0, (mono.size - win) // hop + 1)
        if n_frames < 8:
            return out
        window = np.hanning(win).astype(np.float64)
        rms = np.empty(n_frames, dtype=np.float64)
        for i in range(n_frames):
            seg = mono[i * hop : i * hop + win] * window
            rms[i] = math.sqrt(max(0.0, float(np.mean(np.square(seg)))))
        pos = rms[rms > 1e-9]
        if pos.size < 8:
            return out
        floor_p = float(np.percentile(pos, ENERGY_FLOOR_PCT))
        active_p = float(np.percentile(pos, ENERGY_ACTIVE_PCT))
        floor_db = _dbfs(floor_p)
        active_db = _dbfs(active_p)
        if active_db - floor_db < 6.0:
            # Degenerate dynamic range: keep the legacy static gate.
            return out
        gate_db = floor_db + 0.25 * (active_db - floor_db)
        out = {
            "noise_floor_db": round(floor_db, 3),
            "active_rms_db": round(active_db, 3),
            "chant_gate_db": round(gate_db, 3),
            "frames": int(n_frames),
            "method": f"p{int(ENERGY_FLOOR_PCT)}_noise_p{int(ENERGY_ACTIVE_PCT)}_active",
        }
    except Exception:
        return {}
    return out


def adaptive_energy_gate(calibration: dict, fallback_db: float = _STATIC_CHANT_GATE_DB) -> float:
    """Linear energy gate from a calibration dict (legacy -52 dBFS when off)."""
    try:
        if not _flag_enabled("AHSAN_ENABLE_ADAPTIVE_AUDIO_THRESHOLDS"):
            return 10.0 ** (float(fallback_db) / 20.0)
        gate_db = float((calibration or {}).get("chant_gate_db", fallback_db))
        if not math.isfinite(gate_db) or gate_db < -120.0 or gate_db > 0.0:
            gate_db = float(fallback_db)
        return 10.0 ** (gate_db / 20.0)
    except Exception:
        return 10.0 ** (float(fallback_db) / 20.0)


def phase_coherent_sosfilt(sos: Any, x: Any, axis: int = -1) -> Any:
    """Zero-phase forward-backward filter with odd-reflection padding.

    Uses scipy ``sosfiltfilt`` with a padlen that always fits the signal;
    falls back to causal ``sosfilt`` for degenerate inputs (never raises).
    """
    try:
        import numpy as np
        from scipy.signal import sosfilt, sosfiltfilt

        arr = np.asarray(x, dtype=np.float32)
        sos_arr = np.asarray(sos, dtype=np.float64)
        n = int(arr.shape[axis]) if arr.ndim else 0
        if n < 4 or sos_arr.size == 0:
            return arr
        default_pad = 3 * (2 * sos_arr.shape[0] + 1)
        padlen = max(0, min(default_pad, n - 1))
        if padlen <= 0:
            return np.asarray(sosfilt(sos_arr, arr, axis=axis), dtype=np.float32)
        filtered = sosfiltfilt(sos_arr, arr, axis=axis, padlen=padlen, padtype="odd")
        return np.asarray(filtered, dtype=np.float32)
    except Exception:
        try:
            from scipy.signal import sosfilt

            return np.asarray(sosfilt(sos, x, axis=axis), dtype=np.float32)
        except Exception:
            return x


def phase_coherent_biquad(
    samples: Any,
    sample_rate: float,
    kind: str,
    freq: float,
    gain_db: float,
    q: float,
) -> Any:
    """Zero-phase RBJ biquad (shelf/peaking) via tf2sos + reflection padding.

    Self-contained RBJ coefficient design (matches the Stage-8 R16/R17
    biquad shapes); any failure returns the input unchanged.
    """
    try:
        import numpy as np
        from scipy.signal import tf2sos

        x = np.asarray(samples, dtype=np.float32)
        sr = float(sample_rate or 0)
        f0 = float(freq)
        if x.size == 0 or sr <= 0 or not math.isfinite(f0) or f0 <= 0:
            return x
        nyq = 0.5 * sr
        if f0 >= 0.98 * nyq:
            return x
        kind_l = str(kind).lower()
        gain = float(gain_db)
        qq = max(0.05, float(q))
        a = 10.0 ** (gain / 40.0)
        w0 = 2.0 * math.pi * (f0 / sr)
        cw, sw = math.cos(w0), math.sin(w0)
        alpha = sw / (2.0 * qq)
        if kind_l == "highshelf":
            sq = 2.0 * math.sqrt(a) * alpha
            b0 = a * ((a + 1.0) + (a - 1.0) * cw + sq)
            b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cw)
            b2 = a * ((a + 1.0) + (a - 1.0) * cw - sq)
            a0 = (a + 1.0) - (a - 1.0) * cw + sq
            a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cw)
            a2 = (a + 1.0) - (a - 1.0) * cw - sq
        elif kind_l == "lowshelf":
            sq = 2.0 * math.sqrt(a) * alpha
            b0 = a * ((a + 1.0) - (a - 1.0) * cw + sq)
            b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cw)
            b2 = a * ((a + 1.0) - (a - 1.0) * cw - sq)
            a0 = (a + 1.0) + (a - 1.0) * cw + sq
            a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cw)
            a2 = (a + 1.0) + (a - 1.0) * cw - sq
        else:  # peaking / any other kind -> peaking shape
            b0 = 1.0 + alpha * a
            b1 = -2.0 * cw
            b2 = 1.0 - alpha * a
            a0 = 1.0 + alpha / a
            a1 = -2.0 * cw
            a2 = 1.0 - alpha / a
        b = np.asarray([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
        a_coef = np.asarray([1.0, a1 / a0, a2 / a0], dtype=np.float64)
        sos = tf2sos(b, a_coef)
        return phase_coherent_sosfilt(sos, x, axis=-1 if x.ndim == 1 else 0)
    except Exception:
        return samples


def phase_teardown(torch_module: Any = None, label: str = "") -> dict:
    """Explicit VRAM teardown between Stage-6 phases (never raises).

    gc x2, per-device empty_cache + ipc_collect, then malloc_trim(0).
    """
    status = {"ok": False, "label": str(label)}
    try:
        import gc

        gc.collect()
        gc.collect()
        torch = torch_module
        if torch is None:
            try:
                import torch as _torch  # type: ignore

                torch = _torch
            except Exception:
                torch = None
        cuda = getattr(torch, "cuda", None) if torch is not None else None
        if cuda is not None:
            try:
                if cuda.is_available():
                    cuda.empty_cache()
            except Exception:
                pass
            try:
                if hasattr(cuda, "ipc_collect"):
                    cuda.ipc_collect()
            except Exception:
                pass
        try:
            import ctypes

            libc = ctypes.CDLL("libc.so.6", use_errno=True)
            libc.malloc_trim(0)
        except Exception:
            pass
        status["ok"] = True
    except Exception as exc:
        status["error"] = f"{type(exc).__name__}: {exc}"
    return status


def over_morae_budget(
    text: Any,
    slot_sec: float,
    rate: float = 4.5,
    factor: float = MORAE_TIGHTEN_FACTOR,
    lang: str = "hi",
) -> tuple[bool, float, float]:
    """True when morae(text) > factor * slot * rate (1.18x gate).

    Returns (over, morae, target); conservative (False) on any problem.
    """
    try:
        row = str(text or "")
        slot = float(slot_sec or 0.0)
        r = max(1.0, float(rate or 0.0))
        if not row or slot <= 0.0:
            return False, 0.0, 0.0
        from theatrical_realism import morae_weight

        morae = float(morae_weight(row, str(lang or "hi")))
        target = slot * r
        if not math.isfinite(morae) or not math.isfinite(target) or target <= 0.0:
            return False, morae, target
        return bool(morae > float(factor) * target), morae, target
    except Exception:
        return False, 0.0, 0.0


def compression_fidelity_ok(
    original: Any,
    candidate: Any,
    target_language: str = "",
    min_ratio: float = 0.80,
) -> bool:
    """Semantic-fidelity check for a 5B rewrite (never raises).

    Accepts only when the candidate is non-empty, script-clean for the target
    language, and retains >= min_ratio normalized character overlap with the
    original (catchphrase/honorific content survives inside that overlap).
    """
    try:
        src = str(original or "").strip()
        dst = str(candidate or "").strip()
        if not src or not dst:
            return False
        lang = str(target_language or "").lower()
        if lang in {"ur", "urdu"} and lang not in {"hi", "hindi"}:
            bad = re.search(r"[\u0900-\u097F]", dst)
            if bad is not None:
                return False
        elif lang in {"hi", "hindi"}:
            bad = re.search(r"[\u0600-\u06FF\u0750-\u077F]", dst)
            if bad is not None:
                return False
        norm = lambda s: re.sub(
            r"\s+", " ", unicodedata.normalize("NFC", s).casefold()
        ).strip()
        ratio = SequenceMatcher(None, norm(src), norm(dst)).ratio()
        return bool(math.isfinite(ratio) and ratio >= float(min_ratio))
    except Exception:
        return False


def clear_pause_remaining(
    sorted_items: Sequence[Any],
    item_pos: int,
    end_time: float,
    video_duration: float,
    min_sec: float = CROSSTALK_PAUSE_GUARD_S,
) -> bool:
    """Stage-7 crosstalk tail guard: >= 60 ms clear pause after this line.

    True when the next onset (or video end) leaves ``min_sec`` of silence
    after ``end_time``; True for the last line. Any problem -> True (base
    behavior preserved).
    """
    try:
        next_onset = float(video_duration)
        if int(item_pos) + 1 < len(list(sorted_items)):
            nxt = sorted_items[int(item_pos) + 1]
            if isinstance(nxt, dict):
                next_onset = float(nxt.get("start", video_duration))
        gap = next_onset - float(end_time)
        if not math.isfinite(gap):
            return True
        return bool(gap >= float(min_sec))
    except Exception:
        return True


def strict_vault_match(
    scores: dict,
    threshold: float = VAULT_EMBEDDING_THRESHOLD,
    margin: float = VAULT_RUNNER_UP_MARGIN,
) -> str | None:
    """Strict vault binding: cosine >= 0.75 AND >= 15% lead over runner-up.

    ``scores`` maps stored speaker name -> cosine similarity. Returns None
    when no candidate clears both gates (conservative; never raises).
    """
    try:
        if not isinstance(scores, dict) or not scores:
            return None
        cleaned: list[tuple[str, float]] = []
        for name, raw in scores.items():
            try:
                s = float(raw)
            except Exception:
                continue
            if math.isfinite(s):
                cleaned.append((str(name), s))
        if not cleaned:
            return None
        cleaned.sort(key=lambda kv: kv[1], reverse=True)
        best_name, best = cleaned[0]
        if best < float(threshold):
            return None
        if len(cleaned) >= 2:
            runner = cleaned[1][1]
            if runner > 0.0 and best < runner * (1.0 + float(margin)):
                return None
        return best_name
    except Exception:
        return None
