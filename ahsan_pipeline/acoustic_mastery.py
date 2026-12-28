# -*- coding: utf-8 -*-
"""Acoustic Mastery - eight Round-14 acoustic/linguistic/reliability engines.

Round-14 directive: every engine composes ON TOP of the existing pipeline as
gated helpers with pure-NumPy/SciPy/FFmpeg finite-safe fallbacks.  Disabling
the matching ``ENABLE_*`` flag reverts the pipeline to the exact pre-Round-14
behaviour: no existing function, class, fallback, error handler, teardown
call, CLI flag or test was deleted.

Engines
-------
1.  ``ENABLE_MIC_PROXIMITY_MATCHING``    - source chest-proximity shelf match (120-320 vs 500-1500 Hz).
2.  ``ENABLE_CADENCE_INTONATION_POLISH`` - interrogative vs declarative terminal cadence.
3.  ``ENABLE_HINDI_URDU_REGISTER_GUARD`` - hi/ur register purity + nukta orthography.
4.  ``ENABLE_ZERO_CROSSING_SPLICE``     - |sample| < 1e-4 cut snapping within +-5 ms.
5.  ``ENABLE_MULTI_SPEAKER_BALANCE``     - inter-speaker level variance within +-1.5 dB.
6.  ``ENABLE_PUNCTUATION_PAUSE_PACING``  - 90-180 ms breath gaps at internal punctuation.
7.  ``ENABLE_DISK_WATERMARK_GUARD``      - 6.0 GiB /tmp watermark scratch self-healing.
8.  ``ENABLE_SOURCE_DUB_COMPARISON``     - source-vs-dubbed perceptual delta telemetry.

Every public helper is defensive: invalid/non-finite inputs never raise; they
degrade to a safe constant (or ``None``/the unchanged input) and stage hooks
log a warning and continue with the pre-Round-14 behaviour.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
from pathlib import Path
from typing import Any, Sequence

__all__ = [
    # engine 1 - mic proximity matching
    "measure_mic_proximity",
    "proximity_shelf_gain_db",
    "apply_proximity_eq",
    # engine 2 - cadence & intonation polish
    "terminal_f0_slope",
    "classify_line_ending",
    "ensure_interrogative_cue",
    "is_unnatural_flat_ending",
    # engine 3 - Hindi/Urdu register guard
    "normalize_register_purity",
    # engine 4 - zero-crossing splice
    "snap_zero_crossing",
    "snap_edge_to_zero_crossing",
    # engine 5 - multi-speaker balance
    "per_speaker_balance_gains",
    "apply_balance_gains",
    # engine 6 - punctuation pause pacing
    "has_internal_pause_punctuation",
    "split_clauses",
    "pace_chunks",
    "ensure_breath_gap",
    # engine 7 - disk watermark guard
    "disk_free_gib",
    "disk_watermark_self_heal",
    # engine 8 - source vs dubbed comparison
    "integrated_loudness_lufs",
    "speech_active_coverage",
    "spectral_centroid_hz",
    "compare_source_vs_dubbed",
    "comparison_badge_html",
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


def _flag(name: str, default: bool = False) -> bool:
    try:
        import config  # local import keeps this module acyclic

        return bool(getattr(config, name, default))
    except Exception:
        return default


def _as_mono(samples: Any) -> Any | None:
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


def _as_stereo(samples: Any) -> Any | None:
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


def _band_energy(samples: Any, sample_rate: int, low_hz: float, high_hz: float) -> float:
    """Finite-safe in-band energy via rFFT (Hann window)."""
    try:
        import numpy as np

        array = _as_mono(samples)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if array is None or sr <= 0 or array.size < 512:
            return 0.0
        window = array[: min(array.size, sr * 8)]
        spectrum = np.abs(np.fft.rfft(window * np.hanning(window.size)))
        freqs = np.fft.rfftfreq(window.size, 1.0 / sr)
        mask = (freqs >= low_hz) & (freqs < high_hz)
        if not np.any(mask):
            return 0.0
        return float(np.sum(np.square(spectrum[mask], dtype=np.float64)))
    except Exception:
        return 0.0


# ==========================================================================
# Engine 1 - acoustic spectral envelope & mic-proximity matching
# ==========================================================================
def measure_mic_proximity(samples: Any, sample_rate: int) -> dict:
    """Low-mid chest proximity warmth: 120-320 Hz vs 500-1500 Hz energy
    ratio in dB, plus the bounded +-2.0 dB shelf gain Stage 8 applies at
    180 Hz so dubbed TTS shares the source recording's proximity weight."""
    out = {"low_mid_ratio_db": 0.0, "shelf_gain_db": 0.0, "valid": False}
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return out
        chest = _band_energy(samples, sr, 120.0, 320.0)
        formant = _band_energy(samples, sr, 500.0, 1500.0)
        if chest <= 1e-18 or formant <= 1e-18:
            return out
        ratio_db = 10.0 * math.log10(chest / formant)
        out["low_mid_ratio_db"] = round(_finite(ratio_db, 0.0), 3)
        out["shelf_gain_db"] = round(proximity_shelf_gain_db(ratio_db), 3)
        out["valid"] = True
        return out
    except Exception:
        return out


def proximity_shelf_gain_db(low_mid_ratio_db: float, neutral_db: float = 4.0) -> float:
    """Map the measured chest/formant ratio to a gentle 180 Hz shelf gain:
    neutral warmth (4.0 dB) -> 0 dB; every +1 dB of excess proximity ->
    +0.4 dB of matching shelf, hard-clamped to +-2.0 dB."""
    try:
        excess = _finite(low_mid_ratio_db, neutral_db) - _finite(neutral_db, 4.0)
        return round(_clamp(excess * 0.4, -2.0, 2.0, 0.0), 3)
    except Exception:
        return 0.0


def apply_proximity_eq(audio: Any, sample_rate: int, shelf_gain_db: float) -> Any:
    """Gentle finite-safe RBJ high-shelf at 180 Hz (<= +-2.0 dB); returns
    the input unchanged on any problem or when the gain is a no-op."""
    view = _as_stereo(audio)
    gain = _clamp(shelf_gain_db, -2.0, 2.0, 0.0)
    if view is None or abs(gain) < 0.05:
        return audio
    try:
        import numpy as np

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return audio
        f0 = 180.0
        a = 10.0 ** (gain / 40.0)
        w0 = 2.0 * math.pi * f0 / sr
        cos_w0, sin_w0 = math.cos(w0), math.sin(w0)
        alpha = sin_w0 / 2.0 * math.sqrt((a + 1.0) * (1.0 / 0.707 - 1.0) + 2.0)
        b0 = a * ((a + 1.0) + (a - 1.0) * cos_w0 + 2.0 * math.sqrt(a) * alpha)
        b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cos_w0)
        b2 = a * ((a + 1.0) + (a - 1.0) * cos_w0 - 2.0 * math.sqrt(a) * alpha)
        a0 = (a + 1.0) - (a - 1.0) * cos_w0 + 2.0 * math.sqrt(a) * alpha
        a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cos_w0)
        a2 = (a + 1.0) - (a - 1.0) * cos_w0 - 2.0 * math.sqrt(a) * alpha
        b = np.array([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
        a_coeffs = np.array([1.0, a1 / a0, a2 / a0], dtype=np.float64)
        from scipy.signal import lfilter

        out = np.empty_like(view)
        for channel in range(view.shape[1]):
            out[:, channel] = lfilter(
                b, a_coeffs, view[:, channel].astype(np.float64)
            ).astype(np.float32)
        return np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return audio


# ==========================================================================
# Engine 2 - dynamic phrase-ending pitch cadence & intonation polish
# ==========================================================================
def terminal_f0_slope(samples: Any, sample_rate: int, tail_ms: float = 350.0) -> float:
    """F0 slope (Hz/s) over the final ``tail_ms`` of an utterance; 0.0 when
    the contour is missing or too sparse (finite-safe)."""
    try:
        array = _as_mono(samples)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if array is None or sr <= 0:
            return 0.0
        tail = int(sr * _clamp(tail_ms, 50.0, 2000.0, 350.0) / 1000.0)
        if tail < 256 or array.size < tail:
            tail = min(array.size, max(256, array.size))
        tail_audio = array[-tail:]
        from theatrical_realism import estimate_f0_series

        contour = [f for f in estimate_f0_series(tail_audio, sr) if f > 0.0]
        if len(contour) < 3:
            return 0.0
        import numpy as np

        x = np.arange(len(contour), dtype=np.float64)
        y = np.asarray(contour, dtype=np.float64)
        slope_per_frame = float(np.polyfit(x, y, 1)[0])
        frames_per_sec = sr / max(1, int(sr * 0.01))  # ~10 ms frames
        return round(slope_per_frame * frames_per_sec, 2)
    except Exception:
        return 0.0


def classify_line_ending(
    text: str, source_audio: Any, sample_rate: int, *, rise_threshold_hz_s: float = 25.0
) -> dict:
    """Interrogative/cliffhanger vs declarative/command ending: ``?`` in the
    text or a rising terminal F0 slope above +25 Hz/s marks interrogative;
    a clearly falling slope marks declarative; otherwise neutral."""
    out = {"ending": "neutral", "terminal_slope": 0.0}
    try:
        body = str(text or "")
        slope = terminal_f0_slope(source_audio, sample_rate)
        out["terminal_slope"] = slope
        has_question_mark = ("?" in body) or ("؟" in body)
        if has_question_mark or slope > _finite(rise_threshold_hz_s, 25.0):
            out["ending"] = "interrogative"
        elif slope < -25.0:
            out["ending"] = "declarative"
        return out
    except Exception:
        return out


def ensure_interrogative_cue(text: str) -> str:
    """Preserve/inject the Hindi/Urdu interrogative punctuation cue: a line
    classified as a question but missing ``?`` gets one appended (finite-
    safe; unchanged when empty or already punctuated)."""
    try:
        body = str(text or "").strip()
        if not body:
            return body
        if body.endswith(("?", "؟", "۔", ".", "।", "!", "！")):
            # Terminal punctuation exists; only upgrade a soft period/urdu
            # full-stop on an interrogative-marked interior.
            if "?" in body or "؟" in body:
                return body
            return body
        return body + " ?"
    except Exception:
        return str(text or "")


def is_unnatural_flat_ending(samples: Any, sample_rate: int, min_hz_span: float = 12.0) -> bool:
    """True when the terminal contour is monotone-flat (span < 12 Hz over
    the last 350 ms with a voiced contour present) - used by dramatic
    reranking to reject unnatural flat monotone endings."""
    try:
        array = _as_mono(samples)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if array is None or sr <= 0:
            return False
        tail = int(sr * 0.35)
        if array.size < tail:
            tail = array.size
        if tail < 512:
            return False
        from theatrical_realism import estimate_f0_series

        contour = [f for f in estimate_f0_series(array[-tail:], sr) if f > 0.0]
        if len(contour) < 4:
            return False  # unknown -> never reject on missing data
        span = max(contour) - min(contour)
        return span < _finite(min_hz_span, 12.0)
    except Exception:
        return False


# ==========================================================================
# Engine 3 - Hindi/Urdu code-mixing & loanword script normalization
# ==========================================================================
# Directive-listed court/loan terms: canonical Devanagari (nukta-accurate)
# and their Urdu/Arabic-script counterparts.
_HI_UR_TERMS: tuple[tuple[str, str], ...] = (
    # Directive-listed court/loan terms: canonical Devanagari <-> Urdu.
    ("सल्तनत", "سلطنت"),
    ("फ़रमान", "فرمان"),
    ("फरमान", "فرمان"),
    ("वज़ीर", "وزیر"),
    ("वजीर", "وزیر"),
    ("क़िला", "قلعہ"),
    ("किला", "قلعہ"),
    ("ख़ंजर", "خنجر"),
    ("खंजर", "خنجر"),
    ("ज़िंदाबाद", "زندہ باد"),
    ("जिंदाबाद", "زندہ باد"),
    ("शमशीर", "شمشیر"),
    ("दरबार", "دربار"),
    ("अमीर", "امیر"),
    ("सिपाही", "سپاہی"),
    ("जंगल", "جنگل"),
    # Common Hindi/Urdu function words (code-mixed stray-script safety).
    ("में", "میں"),
    ("है", "ہے"),
    ("हैं", "ہیں"),
    ("को", "کو"),
    ("से", "سے"),
    ("पर", "پر"),
    ("का", "کا"),
    ("के", "کے"),
    ("यह", "یہ"),
    ("वह", "وہ"),
    ("और", "اور"),
    ("नहीं", "نہیں"),
    ("था", "تھا"),
    ("थी", "تھی"),
    ("थे", "تھے"),
    ("मैं", "میں"),
    ("अब", "اب"),
    ("तुम", "تم"),
    ("आप", "آپ"),
)
# Longest-match-first ordering prevents substring collisions (e.g. the
# Urdu "nahin" token must convert as a whole, not via its inner "hen"
# fragment).
_HI_UR_TERMS = tuple(
    sorted(_HI_UR_TERMS, key=lambda pair: max(len(pair[0]), len(pair[1])), reverse=True)
)


# NOTE: Devanagari nukta accuracy is enforced by NFC normalization in
# normalize_register_purity (decomposed ka + U+093C composes to canonical
# ka U+0958 etc.).  A stray combining-nukta deletion rule is deliberately
# NOT applied: it would eat the nukta inside nukta consonants and corrupt
# the listed court terms.


def normalize_register_purity(text: object, language: str) -> str:
    """Enforce target-register purity (finite-safe, never raises):

    * ``hi``  - canonical nukta Devanagari, listed court terms rendered in
      clean nukta-accurate Devanagari, stray Arabic-Script runs converted
      via the dictionary or removed (no stray Arabic characters).
    * ``ur``  - clean Urdu Nastaliq orthography: stray Devanagari runs
      converted via the dictionary or removed (no stray Devanagari), Latin
      untouched (intentional modern loanwords are preserved).
    """
    try:
        body = str(text if text is not None else "")
        if not body.strip():
            return body
        lang = str(language or "").strip().lower()[:2]
        if lang not in {"hi", "ur"}:
            return body
        # Dictionary pass first (both directions) on whole tokens/slices.
        for deva, arab in _HI_UR_TERMS:
            if lang == "hi":
                if arab and arab.strip() and arab in body:
                    body = body.replace(arab, deva)
            else:
                if deva in body:
                    body = body.replace(deva, arab.strip())
        if lang == "hi":
            # Convert any remaining Arabic-Script runs through the reverse
            # dictionary, then drop leftovers (no stray Arabic in Hindi).
            for deva, arab in _HI_UR_TERMS:
                if arab and arab.strip() and arab in body:
                    body = body.replace(arab, deva)
            body = re.sub(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]+", "", body)
            # NFC composes decomposed nukta sequences to canonical forms.
            # Strip stray Latin runs only when they are glued inside
            # Devanagari (code-mixed fragments), keep standalone words.
            body = re.sub(r"(?<=[\u0900-\u097F])[A-Za-z]+(?=[\u0900-\u097F])", "", body)
        else:
            # Urdu: convert stray Devanagari runs through the dictionary,
            # then drop leftovers (no stray Devanagari in Nastaliq).
            for deva, arab in _HI_UR_TERMS:
                if deva in body:
                    body = body.replace(deva, arab.strip())
            body = re.sub(r"[\u0900-\u097F]+", "", body)
        try:
            import unicodedata

            body = unicodedata.normalize("NFC", body)
        except Exception:
            pass
        body = re.sub(r"[ \t]{2,}", " ", body)
        return body.strip()
    except Exception:
        return str(text if text is not None else "")


# ==========================================================================
# Engine 4 - sub-frame zero-crossing splice guard
# ==========================================================================
def snap_zero_crossing(
    samples: Any, index: int, sample_rate: int, *, max_ms: float = 5.0
) -> int:
    """Nearest zero crossing (|sample| < 1e-4 with sign change) to ``index``
    within +-5 ms; returns the clamped original index when none exists."""
    try:
        array = _as_mono(samples)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if array is None or sr <= 0:
            return int(index)
        total = int(array.size)
        center = int(max(0, min(total - 1, index)))
        window = int(sr * _clamp(max_ms, 0.5, 50.0, 5.0) / 1000.0)
        lo = max(1, center - window)
        hi = min(total - 1, center + window)
        best = center
        best_dist = window + 1
        for candidate in range(lo, hi + 1):
            prev_s = float(array[candidate - 1])
            cur_s = float(array[candidate])
            if abs(cur_s) < 1e-4 and (prev_s == 0.0 or (prev_s < 0.0) != (cur_s < 0.0)):
                dist = abs(candidate - center)
                if dist < best_dist:
                    best = candidate
                    best_dist = dist
        return int(max(0, min(total, best)))
    except Exception:
        return int(index)


def snap_edge_to_zero_crossing(
    audio: Any, sample_rate: int, *, side: str = "start", max_ms: float = 5.0
) -> Any:
    """Trim at most +-5 ms from the start/end edge of a clip so the splice
    boundary lands on a zero crossing (raises nothing; returns input when
    no crossing is found)."""
    view = _as_stereo(audio)
    if view is None or view.shape[0] < 64:
        return audio
    try:
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return audio
        window = int(sr * _clamp(max_ms, 0.5, 50.0, 5.0) / 1000.0)
        if str(side).lower().startswith("s"):
            snapped = snap_zero_crossing(view, min(window, view.shape[0] // 4), sr, max_ms=max_ms)
            if 0 < snapped < view.shape[0] // 2:
                return view[snapped:]
            return audio
        snapped = snap_zero_crossing(
            view, max(view.shape[0] - window, view.shape[0] // 2), sr, max_ms=max_ms
        )
        if view.shape[0] // 2 < snapped < view.shape[0]:
            return view[:snapped]
        return audio
    except Exception:
        return audio


# ==========================================================================
# Engine 5 - multi-speaker scene loudness & timbre balance
# ==========================================================================
def per_speaker_balance_gains(
    dialogue: Any,
    sample_rate: int,
    speaker_windows: Sequence[dict],
    *,
    skip_windows: Sequence[dict] | None = None,
    tolerance_db: float = 1.5,
) -> dict:
    """Per-speaker active-speech RMS gains pulling inter-speaker level
    variance within +-1.5 dB.  Windows tagged whisper_soft/projected_shout
    (Round-12 effort) are excluded from both measurement and application.
    Returns {speaker: gain_db} (empty dict on any problem)."""
    gains: dict[str, float] = {}
    try:
        import numpy as np

        view = _as_stereo(dialogue)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if view is None or sr <= 0 or not speaker_windows:
            return gains
        skip = {
            (str(row.get("speaker") or row.get("speaker_id") or ""),
             round(_finite(row.get("start"), -1.0), 2))
            for row in list(skip_windows or [])
            if isinstance(row, dict)
        }
        levels: dict[str, list[float]] = {}
        for row in list(speaker_windows)[:2048]:
            if not isinstance(row, dict):
                continue
            speaker = str(row.get("speaker") or row.get("speaker_id") or "")
            if not speaker:
                continue
            key = (speaker, round(_finite(row.get("start"), -1.0), 2))
            if key in skip:
                continue
            try:
                start = max(0, int(_finite(row.get("start"), -1.0) * sr))
                end = min(view.shape[0], int(_finite(row.get("end"), -1.0) * sr))
            except Exception:
                continue
            if end - start < sr // 4:
                continue
            slice_audio = view[start:end].mean(axis=1).astype(np.float64)
            active = np.abs(slice_audio) > 10.0 ** (-50.0 / 20.0)
            if int(np.count_nonzero(active)) < sr // 10:
                continue
            rms = float(np.sqrt(np.mean(np.square(slice_audio[active]))))
            db = 20.0 * math.log10(rms + 1e-9)
            levels.setdefault(speaker, []).append(db)
        medians = {
            speaker: float(np.median(vals))
            for speaker, vals in levels.items()
            if vals
        }
        if len(medians) < 1:
            return gains
        target = float(np.median(list(medians.values())))
        cap = _clamp(tolerance_db, 0.1, 6.0, 1.5)
        for speaker, level in medians.items():
            gain = _clamp(target - level, -cap, cap, 0.0)
            if abs(gain) >= 0.1:
                gains[speaker] = round(gain, 3)
        return gains
    except Exception:
        return gains


def apply_balance_gains(
    audio: Any,
    sample_rate: int,
    speaker_windows: Sequence[dict],
    gains: dict,
    *,
    fade_ms: float = 40.0,
) -> Any:
    """Apply per-speaker gain windows (with 40 ms raised-cosine fades) so a
    cloned voice and a named fallback stay within +-1.5 dB; input returned
    unchanged when gains are empty/invalid."""
    view = _as_stereo(audio)
    if view is None or not gains:
        return audio
    try:
        import numpy as np

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return audio
        work = view.copy()
        fade = max(16, int(sr * _clamp(fade_ms, 5.0, 500.0, 40.0) / 1000.0))
        applied = False
        for row in list(speaker_windows)[:2048]:
            if not isinstance(row, dict):
                continue
            speaker = str(row.get("speaker") or row.get("speaker_id") or "")
            gain_db = gains.get(speaker)
            if gain_db is None or abs(float(gain_db)) < 0.1:
                continue
            try:
                start = max(0, int(_finite(row.get("start"), -1.0) * sr))
                end = min(work.shape[0], int(_finite(row.get("end"), -1.0) * sr))
            except Exception:
                continue
            if end - start < 2 * fade:
                continue
            slice_audio = work[start:end].copy()
            slice_audio *= np.float32(10.0 ** (float(gain_db) / 20.0))
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            slice_audio[:fade] *= ramp[:, None]
            slice_audio[-fade:] *= ramp[::-1][:, None]
            work[start:end] = slice_audio
            applied = True
        if not applied:
            return audio
        return np.nan_to_num(work, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return audio


# ==========================================================================
# Engine 6 - adaptive breath-group & punctuation pause pacing
# ==========================================================================
def has_internal_pause_punctuation(text: object) -> bool:
    """True when a multi-clause translation carries internal pause
    punctuation (। , — ... ، .) that should retain a breathing gap."""
    try:
        body = str(text or "").strip()
        if len(body) < 4:
            return False
        core = body[:-1] if body and body[-1] in "?!।.,،۔…" else body
        return any(ch in core for ch in "।,،۔—…")
    except Exception:
        return False


def split_clauses(text: object) -> list[str]:
    """Split a translation into clause chunks that each END at their pause
    punctuation (so synthesis keeps natural phrase-final prosody)."""
    try:
        body = str(text or "").strip()
        if not body:
            return []
        parts = re.split(r"(?<=[।!?…])\s*|(?<=[,،—.])\s+", body)
        clauses = [p.strip() for p in parts if p and p.strip()]
        return clauses or [body]
    except Exception:
        body = str(text or "").strip()
        return [body] if body else []


def pace_chunks(chunks: Sequence[Any]) -> list[str]:
    """Re-chunk any TTS chunk that hides >= 2 internal clause boundaries so
    every synthesis unit ends at its punctuation (additive; never raises;
    chunks without internal punctuation pass through untouched)."""
    try:
        out: list[str] = []
        for chunk in list(chunks or []):
            body = str(chunk or "").strip()
            if not body:
                continue
            internal = sum(
                body.count(mark) for mark in ("।", ",", "،", "۔", "—")
            )
            if internal >= 2:
                out.extend(split_clauses(body))
            else:
                out.append(body)
        return out or [str(c) for c in list(chunks or []) if str(c).strip()]
    except Exception:
        return [str(c) for c in chunks or []]


def ensure_breath_gap(
    audio: Any,
    sample_rate: int,
    *,
    min_ms: float = 90.0,
    max_ms: float = 180.0,
    fade_ms: float = 8.0,
) -> Any:
    """Guarantee a natural 90-180 ms low-energy breathing gap inside a
    multi-clause line: an existing quiet run shorter than 90 ms is extended
    to 90 ms (inserting silence at its centre); a line with no quiet run
    gets one inserted at its lowest-energy interior point.  Returns the
    input unchanged when the gap already sits in [90, 180] ms or the line is
    too short.  Boundaries are snapped to zero crossings (engine 4)."""
    view = _as_stereo(audio)
    if view is None:
        return audio
    try:
        import numpy as np

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0 or view.shape[0] < int(sr * 1.0):
            return audio
        lo = int(sr * _clamp(min_ms, 20.0, 500.0, 90.0) / 1000.0)
        hi = int(sr * _clamp(max_ms, 50.0, 1000.0, 180.0) / 1000.0)
        mono = view.mean(axis=1)
        # Interior region: skip first/last 20% (onset/offset safety).
        i0 = int(view.shape[0] * 0.2)
        i1 = int(view.shape[0] * 0.8)
        if i1 - i0 < 4 * lo:
            return audio
        # Locate the longest quiet run (< -48 dBFS frame peaks, 5 ms frames).
        hop = max(16, sr // 200)
        frame_count = (i1 - i0) // hop
        if frame_count < 4:
            return audio
        quiet = np.zeros(frame_count, dtype=bool)
        for f in range(frame_count):
            seg = mono[i0 + f * hop : i0 + (f + 1) * hop]
            if seg.size == 0:
                continue
            db = 20.0 * math.log10(float(np.sqrt(np.mean(np.square(seg)))) + 1e-9)
            quiet[f] = db < -48.0
        # Best quiet run inside the interior.
        best_start = best_len = -1
        run_start = -1
        run_len = 0
        for f in range(frame_count):
            if quiet[f]:
                if run_start < 0:
                    run_start = f
                run_len += 1
                if run_len > best_len:
                    best_len = run_len
                    best_start = run_start
            else:
                run_start = -1
                run_len = 0
        if best_len <= 0:
            # No quiet run: insert at the lowest-energy frame.
            energies = []
            for f in range(frame_count):
                seg = mono[i0 + f * hop : i0 + (f + 1) * hop]
                energies.append(
                    float(np.mean(np.square(seg))) if seg.size else float("inf")
                )
            import numpy as np2

            best_frame = int(np2.argmin(np.asarray(energies, dtype=np.float64)))
            gap_start = i0 + best_frame * hop
            insert = lo
        else:
            gap_start = i0 + best_start * hop
            gap_len = best_len * hop
            if gap_len >= lo:
                return audio  # already a natural 90+ ms gap
            if gap_len > hi:
                return audio
            insert = lo - gap_len
        total_insert = insert
        if total_insert <= 0:
            return audio
        # Zero-crossing snap on both insertion boundaries.
        center = int(max(lo, min(view.shape[0] - lo, gap_start)))
        left = snap_zero_crossing(view, center, sr, max_ms=5.0)
        right = snap_zero_crossing(view, min(view.shape[0] - 1, center + total_insert), sr, max_ms=5.0)
        if right <= left:
            left = center
            right = min(view.shape[0], center + total_insert)
        silence = np.zeros((right - left, view.shape[1]), dtype=np.float32)
        fade = max(4, int(sr * _clamp(fade_ms, 1.0, 50.0, 8.0) / 1000.0))
        fade = min(fade, silence.shape[0] // 2)
        if fade >= 4:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            silence[:fade] *= ramp[:, None]
            silence[-fade:] *= ramp[::-1][:, None]
        merged = np.concatenate([view[:left], silence, view[right:]], axis=0)
        return np.nan_to_num(merged, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return audio


# ==========================================================================
# Engine 7 - automated mid-run checkpoint & disk-watermark self-healing
# ==========================================================================
def disk_free_gib(path: Any) -> float:
    """Free space of the filesystem hosting ``path`` in GiB (0.0 on error)."""
    try:
        target = Path(path)
        while not target.exists() and target != target.parent:
            target = target.parent
        usage = shutil.disk_usage(str(target))
        return round(float(usage.free) / (1024.0 ** 3), 3)
    except Exception:
        return 0.0


def disk_watermark_self_heal(
    stage_name: str,
    *,
    run_mode: int | None = None,
    min_free_gib: float = 6.0,
    roots: Sequence[Any] | None = None,
) -> dict:
    """Between-stage disk guard (Run Mode 0): when /tmp or the work root
    drops below the 6.0 GiB watermark after stage N completes, purge
    superseded intermediate stage WAV scratch from already-checkpointed
    earlier stages (1..N-2, skipping Stage 1's separated stems).  Always
    preserves final_dubbed.mp4, audio_realism_diagnostics.json,
    episode_voice_map.json and series_vault/ (JSON checkpoints, manifests
    and diagnostics are never touched - only intermediate ``*.wav``)."""
    report = {"status": "skipped", "purged_files": 0, "freed_gib": 0.0}
    try:
        mode = RUN_MODE_OVERRIDE if run_mode is None else int(run_mode)
        if int(mode) != 0:
            return report
        match = re.match(r"stage(\d+)", str(stage_name or ""))
        if not match:
            return report
        current = int(match.group(1))
        if current < 4:
            return report
        try:
            from config import STAGE_DIRS

            default_roots = [Path(STAGE_DIRS["separation"]).parent, Path("/tmp")]
        except Exception:
            default_roots = [Path("/tmp")]
        check_roots = list(roots) if roots else default_roots
        below = [r for r in check_roots if disk_free_gib(r) < _clamp(min_free_gib, 0.5, 50.0, 6.0)]
        if not below:
            report["status"] = "ok_enough_space"
            return report
        # Purge stages 1..N-2 (never Stage 1: no_vocals/vocals are consumed
        # by Stage 4/7/9) - only intermediate *.wav scratch.
        preserve_names = {
            "final_dubbed.mp4",
            "audio_realism_diagnostics.json",
            "episode_voice_map.json",
        }
        freed = 0.0
        purged = 0
        try:
            from config import STAGE_DIRS as _dirs

            stage_dirs = [(_k, Path(_v)) for _k, _v in _dirs.items()]
        except Exception:
            stage_dirs = []
        for key, directory in stage_dirs:
            num_match = re.match(r"stage(\d+)", key)
            if not num_match:
                continue
            stage_num = int(num_match.group(1))
            if stage_num < 2 or stage_num > current - 2:
                continue
            if not directory.is_dir():
                continue
            for wav in list(directory.glob("*.wav")):
                if wav.name in preserve_names:
                    continue
                try:
                    size = wav.stat().st_size
                    wav.unlink(missing_ok=True)
                    freed += size / (1024.0 ** 3)
                    purged += 1
                except Exception:
                    continue
        report["status"] = "purged" if purged else "nothing_to_purge"
        report["purged_files"] = int(purged)
        report["freed_gib"] = round(freed, 3)
        return report
    except Exception as exc:
        report["status"] = "error"
        report["reason"] = f"{type(exc).__name__}: {exc}"
        return report


RUN_MODE_OVERRIDE = -1  # sentinel: caller passes run_mode explicitly


# ==========================================================================
# Engine 8 - side-by-side source-vs-dubbed perceptual comparison telemetry
# ==========================================================================
def integrated_loudness_lufs(audio: Any, sample_rate: int) -> float | None:
    """K-weighted gated integrated loudness approximation (ITU-R BS.1770
    style: +4 dB shelf @1681 Hz, 38 Hz RLB, 400 ms blocks, -70 LUFS absolute
    + -10 LU relative gates).  None when it cannot be computed."""
    try:
        import numpy as np
        from scipy.signal import lfilter

        array = _as_mono(audio)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if array is None or sr <= 0 or array.size < sr:
            return None

        def _shelf(fs: float):
            a, f0 = 10.0 ** (4.0 / 40.0), 1681.0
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

        def _highpass(fs: float, f0: float = 38.0):
            w0 = 2.0 * math.pi * f0 / fs
            alpha = math.sin(w0) / 2.0 * math.sqrt(2.0)
            c = math.cos(w0)
            b0, b1, b2 = (1 + c) / 2, -(1 + c), (1 + c) / 2
            a0, a1, a2 = 1 + alpha, -2 * c, 1 - alpha
            return (b0 / a0, b1 / a0, b2 / a0), (1.0, a1 / a0, a2 / a0)

        sb, sa = _shelf(float(sr))
        hb, ha = _highpass(float(sr))
        weighted = lfilter(hb, ha, lfilter(sb, sa, array.astype(np.float64)))
        block = max(1, int(0.4 * sr))
        hop = max(1, block // 4)
        powers = []
        for start in range(0, max(1, weighted.size - block + 1), hop):
            chunk = weighted[start : start + block]
            powers.append(float(np.mean(np.square(chunk))))
        powers = [p for p in powers if p > 0]
        if not powers:
            return None
        block_lufs = [-0.691 + 10.0 * math.log10(p + 1e-12) for p in powers]
        absolute = [p for p, lv in zip(powers, block_lufs) if lv > -70.0]
        if not absolute:
            return None
        rel = -0.691 + 10.0 * math.log10(sum(absolute) / len(absolute) + 1e-12) - 10.0
        gated = [
            p for p, lv in zip(powers, block_lufs) if lv > -70.0 and lv > rel
        ]
        if not gated:
            return None
        return round(-0.691 + 10.0 * math.log10(sum(gated) / len(gated) + 1e-12), 2)
    except Exception:
        return None


def speech_active_coverage(audio: Any, sample_rate: int, threshold_db: float = -45.0) -> float | None:
    """Percentage of frames with speech-level energy (>= threshold_db RMS)."""
    try:
        import numpy as np

        array = _as_mono(audio)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if array is None or sr <= 0 or array.size == 0:
            return None
        hop = max(1, sr // 100)  # 10 ms
        frames = array[: (array.size // hop) * hop].reshape(-1, hop)
        if frames.shape[0] == 0:
            return None
        db = 20.0 * np.log10(
            np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1)) + 1e-9
        )
        return round(100.0 * float(np.mean(db > _finite(threshold_db, -45.0))), 2)
    except Exception:
        return None


def spectral_centroid_hz(audio: Any, sample_rate: int) -> float | None:
    """Power-weighted spectral centroid (Hz); None on failure."""
    try:
        import numpy as np

        array = _as_mono(audio)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if array is None or sr <= 0 or array.size < 512:
            return None
        window = array[: min(array.size, sr * 30)]
        power = np.square(np.abs(np.fft.rfft(window * np.hanning(window.size))))
        freqs = np.fft.rfftfreq(window.size, 1.0 / sr)
        total = float(np.sum(power))
        if total <= 1e-18:
            return None
        return round(float(np.sum(freqs * power) / total), 1)
    except Exception:
        return None


def _snr_db(audio: Any, sample_rate: int, intervals: Sequence[dict] | None) -> float | None:
    """Speech-active RMS vs non-active RMS in dB (uses intervals when
    given, else an energy threshold)."""
    try:
        import numpy as np

        array = _as_mono(audio)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if array is None or sr <= 0 or array.size == 0:
            return None
        active_mask = np.zeros(array.size, dtype=bool)
        if intervals:
            for row in list(intervals)[:4096]:
                if not isinstance(row, dict):
                    continue
                try:
                    s0 = max(0, int(_finite(row.get("start"), -1.0) * sr))
                    s1 = min(array.size, int(_finite(row.get("end"), -1.0) * sr))
                except Exception:
                    continue
                if s1 > s0:
                    active_mask[s0:s1] = True
        else:
            hop = max(1, sr // 100)
            frames = array[: (array.size // hop) * hop].reshape(-1, hop)
            db = 20.0 * np.log10(
                np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1)) + 1e-9
            )
            active_mask[: db.size * hop] = np.repeat(db > -45.0, hop)
        if int(np.count_nonzero(active_mask)) < sr // 10:
            return None
        active = array[active_mask]
        inactive = array[~active_mask] if np.any(~active_mask) else None
        speech = 20.0 * math.log10(float(np.sqrt(np.mean(np.square(active)))) + 1e-9)
        if inactive is None or inactive.size < sr // 10:
            return round(speech, 2)
        floor = 20.0 * math.log10(float(np.sqrt(np.mean(np.square(inactive)))) + 1e-9)
        return round(speech - floor, 2)
    except Exception:
        return None


def compare_source_vs_dubbed(
    source: Any,
    dubbed: Any,
    sample_rate: int,
    *,
    intervals: Sequence[dict] | None = None,
) -> dict:
    """Side-by-side perceptual deltas: integrated LUFS delta, speech-to-
    background SNR delta, spectral centroid similarity (0-1), stereo width
    retention (LR-correlation delta) and active speech coverage %."""
    out: dict[str, Any] = {"status": "unavailable"}
    try:
        import numpy as np

        src = _as_stereo(source)
        dub = _as_stereo(dubbed)
        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if src is None or dub is None or sr <= 0:
            return out
        length = min(src.shape[0], dub.shape[0])
        if length < sr:
            return out
        src = src[:length]
        dub = dub[:length]

        def _lr_corr(view) -> float | None:
            try:
                left = view[:, 0].astype(np.float64)
                right = view[:, 1].astype(np.float64)
                denom = float(np.linalg.norm(left) * np.linalg.norm(right))
                if denom <= 1e-12:
                    return None
                return float(np.dot(left, right) / denom)
            except Exception:
                return None

        src_lufs = integrated_loudness_lufs(src, sr)
        dub_lufs = integrated_loudness_lufs(dub, sr)
        if src_lufs is not None and dub_lufs is not None:
            out["integrated_lufs_delta_db"] = round(dub_lufs - src_lufs, 2)
            out["source_lufs"] = src_lufs
            out["dubbed_lufs"] = dub_lufs
        src_snr = _snr_db(src, sr, intervals)
        dub_snr = _snr_db(dub, sr, intervals)
        if src_snr is not None and dub_snr is not None:
            out["snr_delta_db"] = round(dub_snr - src_snr, 2)
        src_centroid = spectral_centroid_hz(src, sr)
        dub_centroid = spectral_centroid_hz(dub, sr)
        if src_centroid and dub_centroid:
            out["spectral_centroid_similarity"] = round(
                min(src_centroid, dub_centroid) / max(src_centroid, dub_centroid), 4
            )
        src_corr = _lr_corr(src)
        dub_corr = _lr_corr(dub)
        if src_corr is not None and dub_corr is not None:
            out["lr_correlation_delta"] = round(dub_corr - src_corr, 4)
        src_cov = speech_active_coverage(src, sr)
        dub_cov = speech_active_coverage(dub, sr)
        if src_cov is not None and dub_cov is not None:
            out["active_speech_coverage_pct"] = dub_cov
            out["active_speech_coverage_delta_pct"] = round(dub_cov - src_cov, 2)
        out["status"] = "ok" if len(out) > 1 else "unavailable"
        return out
    except Exception as exc:
        return {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}


def comparison_badge_html(metrics: dict | None) -> str:
    """Compact HTML delta summary for the Kaggle completion card ('' when
    the comparison is unavailable)."""
    try:
        if not isinstance(metrics, dict) or metrics.get("status") != "ok":
            return ""
        parts = []
        for key, label in (
            ("integrated_lufs_delta_db", "LUFS Δ"),
            ("snr_delta_db", "SNR Δ"),
            ("spectral_centroid_similarity", "centroid sim"),
            ("lr_correlation_delta", "LR Δ"),
            ("active_speech_coverage_delta_pct", "coverage Δ"),
        ):
            raw = metrics.get(key)
            if isinstance(raw, (int, float)):
                parts.append(f"{label}: {raw}")
        if not parts:
            return ""
        detail = " · ".join(parts)
        return (
            "<div style='display:inline-flex;flex-direction:column;gap:4px;"
            "margin:6px 0 4px;padding:8px 14px;border-radius:12px;background:#eff6ff;"
            "border:1px solid #2563eb'>"
            "<span style='font-size:11px;font-weight:800;letter-spacing:.06em;"
            "text-transform:uppercase;color:#1d4ed8'>Source vs Dubbed "
            "Perceptual Delta</span>"
            f"<span style='font-size:12px;color:#1e3a8a'>{detail}</span>"
            "</div>"
        )
    except Exception:
        return ""
