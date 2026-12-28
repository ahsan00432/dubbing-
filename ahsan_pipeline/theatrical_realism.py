# -*- coding: utf-8 -*-
"""Theatrical Studio Realism - ten additive OTT/Netflix dubbing engines.

Round-11 directive: every engine here is COMPOSED ON TOP of the existing
pipeline as gated helpers with pure-Python/NumPy/FFmpeg finite-safe
fallbacks.  Disabling the matching ``ENABLE_*`` flag in ``config.py`` (or the
outer cell) reverts the pipeline to the exact pre-Round-11 behaviour: no
existing function, class, fallback, error handler, teardown call, CLI flag or
test was deleted or replaced to add any feature in this module.

Engines
-------
1.  ``ENABLE_ROOM_REVERB_MATCHING``      - RT60 proxy + subtle wet reverb send.
2.  ``ENABLE_PROSODY_CONTOUR_TRANSFER``  - rate/energy/F0 contour -> emotion tags.
3.  ``ENABLE_HONORIFIC_LEDGER``          - 5-line window + aap/tum/tu register map.
4.  ``ENABLE_SPECTRAL_DUCKING``          - 300 Hz-4.5 kHz sidechain pocket carve.
5.  ``ENABLE_BREATH_SYNTHESIS``          - harvested/synthesized inhale prepends.
6.  ``ENABLE_PERSPECTIVE_FILTERING``     - closeup/medium/distant distance filter.
7.  ``ENABLE_MORAE_BUDGETING``           - Devanagari/Urdu morae duration budget.
8.  ``ENABLE_CROWD_PASSTHROUGH``         - crowd/chant windows kept alive at -9.5 dB.
9.  ``ENABLE_PHONETIC_LEXICON``          - proper-noun phonetic spelling map.
10. ``ENABLE_DRAMATIC_RERANKING``        - best-of-N dramatic take selection.

Every public helper is defensive: invalid/non-finite inputs never raise, they
degrade to a safe constant (or ``None``) and, where a stage hook is involved,
the stage logs a warning and continues with the pre-existing behaviour.
"""
from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable, Sequence

__all__ = [
    # engine 1 - room reverb matching
    "estimate_rt60_proxy",
    "reverb_wet_pct",
    "build_aecho_send",
    "profile_room_reverb",
    # engine 2 - prosody contour transfer
    "estimate_f0_series",
    "extract_prosody_features",
    "classify_energy_tag",
    "modulate_emotion_tags",
    # engine 3 - honorific ledger
    "build_rolling_window",
    "register_for",
    "attach_honorific_context",
    "honorific_prompt_suffix",
    # engine 4 - spectral ducking
    "build_spectral_duck_filter",
    # engine 5 - breath synthesis
    "harvest_breath_clips",
    "synthesize_breath_fallback",
    "should_insert_breath",
    "prepend_breath",
    # engine 6 - perspective filtering
    "spectral_roll_off_hz",
    "classify_perspective",
    "perspective_filter_spec",
    "apply_perspective_filter",
    # engine 7 - morae budgeting
    "morae_weight",
    "duration_budget_ok",
    # engine 8 - crowd passthrough
    "detect_crowd_intervals",
    "crowd_route_spec",
    "build_crowd_filter",
    # engine 9 - phonetic lexicon
    "extract_proper_nouns",
    "apply_phonetic_lexicon",
    # engine 10 - dramatic reranking
    "is_dramatic_line",
    "dramatic_take_count",
    "score_dramatic_take",
    "select_best_take",
]


# --------------------------------------------------------------------------
# shared finite-safe utilities
# --------------------------------------------------------------------------
def _finite(value: Any, fallback: float) -> float:
    """Coerce to a finite float or return ``fallback``."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return fallback
    if not math.isfinite(number):
        return fallback
    return number


def _clamp(value: Any, low: float, high: float, fallback: float) -> float:
    number = _finite(value, fallback)
    return max(low, min(high, number))


def _cfg() -> Any:
    """Lazy ``config`` import (keeps this module import-light and acyclic)."""
    import config  # local import on purpose

    return config


def _flag(name: str, default: bool = False) -> bool:
    try:
        return bool(getattr(_cfg(), name, default))
    except Exception:
        return default


def _env_float(name: str, default: float, low: float, high: float) -> float:
    try:
        raw = os.environ.get(name, "").strip()
        if not raw:
            return default
        return _clamp(raw, low, high, default)
    except Exception:
        return default


def _as_array(samples: Any) -> Any | None:
    """Return a finite 1-D float32 numpy view or ``None`` when unusable."""
    try:
        import numpy as np

        array = np.asarray(samples, dtype=np.float32)
        if array.ndim > 1:
            array = array.mean(axis=1)
        if array.size == 0:
            return None
        array = np.nan_to_num(array, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return array
    except Exception:
        return None


def _dbfs(peak: float, fallback: float = -120.0) -> float:
    peak = _finite(peak, 0.0)
    if peak <= 1e-9:
        return fallback
    return 20.0 * math.log10(peak)


# ==========================================================================
# Engine 1 - acoustic room impulse & reverb matching
# ==========================================================================
def estimate_rt60_proxy(
    samples: Any,
    sample_rate: int,
    *,
    hop: int = 1024,
    floor_db: float = -65.0,
) -> float:
    """Energy-decay slope -> RT60 proxy in seconds (finite-safe, clamped 0.08-3.5)."""
    array = _as_array(samples)
    sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
    if array is None or sr <= 0:
        return 0.60
    try:
        import numpy as np

        hop = max(256, int(hop))
        frames = array[: (array.size // hop) * hop].reshape(-1, hop)
        energy = np.mean(np.square(frames, dtype=np.float64), axis=1)
        total = float(np.sum(energy))
        if total <= 1e-12:
            return 0.60
        # Schroeder-style backward decay in dB.
        decay = np.cumsum(energy[::-1])[::-1] / total
        curve = 10.0 * np.log10(np.maximum(decay, 1e-12))
        peak = float(curve[0])
        target = peak + floor_db
        idx = int(np.argmax(curve <= target)) if np.any(curve <= target) else curve.size - 1
        if curve[idx] > target:
            idx = int(curve.size - 1)
        t_decay = (idx + 1) * hop / sr
        if t_decay <= 0.0:
            return 0.60
        # RT60 ~= time to fall 60 dB from the observed floor span.
        span = peak - float(curve[idx])
        if span <= 1e-6:
            return 0.60
        rt60 = t_decay * (60.0 / span)
        return float(_clamp(rt60, 0.08, 3.5, 0.60))
    except Exception:
        return 0.60


def reverb_wet_pct(rt60: float) -> float:
    """Map an RT60 proxy onto the directive's 5%-16% subtle wet window."""
    rt = _clamp(rt60, 0.08, 3.5, 0.60)
    # 0.08 s -> 5%, 3.5 s -> 16%, linear in between (clamped).
    pct = 5.0 + (rt - 0.08) * (11.0 / (3.5 - 0.08))
    return round(_clamp(pct, 5.0, 16.0, 5.0), 2)


def build_aecho_send(wet_pct: float, rt60: float) -> str | None:
    """FFmpeg ``aecho`` send string for the measured room tail; ``None`` if invalid."""
    wet = _clamp(wet_pct, 5.0, 16.0, 5.0) / 100.0
    rt = _clamp(rt60, 0.08, 3.5, 0.60)
    if wet <= 0.0 or rt <= 0.0:
        return None
    # aecho=in_gain:out_gain:delays:decays - three taps across the RT60 tail.
    d1 = max(1, int(round(rt * 1000.0 * 0.11)))
    d2 = max(1, int(round(rt * 1000.0 * 0.23)))
    d3 = max(1, int(round(rt * 1000.0 * 0.37)))
    decay = _clamp(0.25 + rt * 0.10, 0.18, 0.55, 0.30)
    return (
        f"aecho=0.6:{round(wet, 3)}:"
        f"{d1}|{d2}|{d3}:{round(decay, 3)}|{round(decay * 0.7, 3)}|"
        f"{round(decay * 0.45, 3)}"
    )


def profile_room_reverb(
    raw_samples: Any,
    dry_samples: Any,
    sample_rate: int,
) -> dict:
    """Compare raw (wet) vs dry stems -> profile dict consumed by Stage 8."""
    try:
        raw_rt = estimate_rt60_proxy(raw_samples, sample_rate)
        dry_rt = estimate_rt60_proxy(dry_samples, sample_rate)
        # Only the EXTRA tail the dry path still carries justifies a send.
        tail = _clamp(raw_rt - dry_rt * 0.5, 0.08, 3.5, 0.08)
        wet = reverb_wet_pct(tail)
        send = build_aecho_send(wet, tail)
        return {
            "status": "ok" if send else "degenerate",
            "rt60_raw_proxy": round(raw_rt, 3),
            "rt60_dry_proxy": round(dry_rt, 3),
            "room_tail_sec": round(tail, 3),
            "wet_pct": wet,
            "aecho_send": send,
        }
    except Exception as exc:
        return {
            "status": "unavailable",
            "reason": f"{type(exc).__name__}: {exc}",
            "wet_pct": 5.0,
            "aecho_send": None,
        }


# ==========================================================================
# Engine 2 - source-to-target prosody, energy & pitch contour transfer
# ==========================================================================
def estimate_f0_series(
    samples: Any,
    sample_rate: int,
    *,
    frame: int = 1024,
    hop: int = 512,
    fmin: float = 65.0,
    fmax: float = 400.0,
) -> list[float]:
    """Autocorrelation F0 contour (Hz) - pure numpy, finite-safe, [] on failure."""
    array = _as_array(samples)
    sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
    if array is None or sr <= 0 or array.size < frame:
        return []
    try:
        import numpy as np

        frame = int(frame)
        hop = max(64, int(hop))
        lag_min = max(2, int(sr / max(fmax, 1.0)))
        lag_max = min(frame - 1, int(sr / max(fmin, 1.0)))
        if lag_max <= lag_min:
            return []
        contour: list[float] = []
        for start in range(0, array.size - frame + 1, hop):
            window = array[start : start + frame]
            if float(np.max(np.abs(window))) < 1e-4:
                contour.append(0.0)
                continue
            window = window - float(np.mean(window))
            autocorr = np.correlate(window, window, mode="full")[frame - 1 :]
            segment = autocorr[lag_min : lag_max + 1]
            if segment.size == 0 or float(autocorr[0]) <= 1e-9:
                contour.append(0.0)
                continue
            lag = lag_min + int(np.argmax(segment))
            strength = float(segment.max()) / float(autocorr[0])
            contour.append(float(sr / lag) if strength >= 0.30 else 0.0)
        return contour
    except Exception:
        return []


def extract_prosody_features(
    samples: Any,
    sample_rate: int,
    *,
    transcript: str = "",
    baseline_energy_db: float | None = None,
) -> dict:
    """Per-segment speaking rate, relative energy and F0 slope (finite-safe)."""
    array = _as_array(samples)
    sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
    out: dict[str, Any] = {
        "speaking_rate_sps": None,
        "relative_energy_db": 0.0,
        "f0_slope_hz_per_sec": 0.0,
        "duration_sec": 0.0,
    }
    if array is None or sr <= 0:
        return out
    try:
        import numpy as np

        duration = float(array.size) / float(sr)
        out["duration_sec"] = round(duration, 3)
        rms = float(np.sqrt(np.mean(np.square(array, dtype=np.float64))))
        energy_db = _dbfs(rms)
        baseline = _finite(baseline_energy_db, energy_db)
        out["relative_energy_db"] = round(_clamp(energy_db - baseline, -40.0, 40.0, 0.0), 2)
        words = [w for w in re.split(r"\s+", str(transcript or "")) if w]
        if words and duration > 0.05:
            out["speaking_rate_sps"] = round(len(words) / duration, 3)
        contour = [f for f in estimate_f0_series(array, sr) if f > 0.0]
        if len(contour) >= 2:
            hop = 512
            xs = np.arange(len(contour), dtype=np.float64) * (hop / float(sr))
            slope = float(np.polyfit(xs, np.asarray(contour, dtype=np.float64), 1)[0])
            out["f0_slope_hz_per_sec"] = round(_clamp(slope, -200.0, 200.0, 0.0), 2)
        return out
    except Exception:
        return out


def classify_energy_tag(relative_energy_db: float, f0_slope: float = 0.0) -> str:
    """Directive thresholds: <-8.0 dB -> whispers; >+6.0 dB -> excited/frustrated."""
    rel = _finite(relative_energy_db, 0.0)
    slope = _finite(f0_slope, 0.0)
    if rel < -8.0:
        return "whispers"
    if rel > 6.0:
        return "excited" if slope >= 0.0 else "frustrated"
    return ""


def modulate_emotion_tags(
    existing: Sequence[str] | None,
    relative_energy_db: float,
    f0_slope: float = 0.0,
    *,
    allowlist: Sequence[str] | None = None,
) -> list[str]:
    """Additively merge a contour-derived tag; never removes existing tags."""
    tags: list[str] = []
    for tag in list(existing or []):
        name = str(tag).strip().lower()
        if name and name not in tags:
            tags.append(name)
    derived = classify_energy_tag(relative_energy_db, f0_slope)
    allowed = [str(t).strip().lower() for t in (allowlist or ()) if str(t).strip()]
    if derived and (not allowed or derived in allowed) and derived not in tags:
        tags.append(derived)
    return tags


# ==========================================================================
# Engine 3 - 5-line rolling context window & honorific ledger
# ==========================================================================
_HONORIFIC_FORMS = {
    "senior_stranger": "aap",
    "senior": "aap",
    "elder": "aap",
    "equal_formal": "tum",
    "equal": "tum",
    "friend": "tum",
    "junior_intimate": "tu",
    "intimate": "tu",
}


def build_rolling_window(items: Sequence[dict], index: int, radius: int = 2) -> list[dict]:
    """``[prev_2, prev_1, CURRENT, next_1, next_2]`` - never fabricates lines."""
    try:
        ordered = sorted(items, key=lambda row: int(row.get("index", 0)))
        position = next(
            (i for i, row in enumerate(ordered) if int(row.get("index", 0)) == int(index)),
            None,
        )
        if position is None:
            return []
        radius = max(0, min(int(radius), 4))
        window = ordered[max(0, position - radius) : position + radius + 1]
        return [dict(row) for row in window]
    except Exception:
        return []


def register_for(seniority: str, *, addressee_gender: str = "unknown") -> str:
    """Map a relationship seniority onto the aap / tum / tu register."""
    key = str(seniority or "").strip().lower()
    if key in _HONORIFIC_FORMS:
        form = _HONORIFIC_FORMS[key]
    else:
        form = "tum"
    # Conservative defaults: feminine addressees keep the polite register.
    if str(addressee_gender or "").strip().lower() == "female" and form == "tu":
        return "tum"
    return form


def attach_honorific_context(
    items: Sequence[dict],
    profiles: dict | None = None,
    *,
    ledger_path: Path | None = None,
) -> dict:
    """Attach ``honorific_context`` + write relationship_honorific_map.json.

    First-seen speaker pair wins (no mid-scene register switching).  Purely
    additive: only adds keys; never mutates existing item fields.
    """
    ledger: dict[str, str] = {}
    profiles = profiles if isinstance(profiles, dict) else {}
    try:
        if ledger_path is not None and Path(ledger_path).is_file():
            loaded = json.loads(Path(ledger_path).read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                ledger = {str(k): str(v) for k, v in loaded.items()}
    except Exception:
        ledger = {}
    ordered = sorted(items, key=lambda row: int(row.get("index", 0)))
    for position, item in enumerate(ordered):
        try:
            speaker = str(item.get("speaker_id") or item.get("speaker") or "spk1")
            window = build_rolling_window(ordered, int(item.get("index", 0)), radius=2)
            neighbours = [
                str(row.get("speaker_id") or row.get("speaker") or "spk1")
                for row in window
                if int(row.get("index", -1)) != int(item.get("index", -1))
            ]
            addressee = neighbours[0] if neighbours else speaker
            pair = f"{speaker}->{addressee}"
            if pair not in ledger:
                profile = profiles.get(addressee, {}) if isinstance(profiles, dict) else {}
                seniority = str(
                    (profile or {}).get("honorific_seniority")
                    or (profile or {}).get("relationship_seniority")
                    or "equal"
                )
                ledger[pair] = register_for(
                    seniority,
                    addressee_gender=str((profile or {}).get("detected_gender", "unknown")),
                )
            genders = {}
            for row in window:
                row_speaker = str(row.get("speaker_id") or row.get("speaker") or "spk1")
                profile = profiles.get(row_speaker, {}) if isinstance(profiles, dict) else {}
                genders[row_speaker] = str((profile or {}).get("detected_gender", "unknown"))
            item["honorific_context"] = {
                "window_indices": [int(row.get("index", -1)) for row in window],
                "window_speakers": [
                    str(row.get("speaker_id") or row.get("speaker") or "spk1")
                    for row in window
                ],
                "addressee": addressee,
                "register": ledger[pair],
                "speaker_genders": genders,
                "position": position,
            }
        except Exception:
            continue
    if ledger_path is not None:
        try:
            Path(ledger_path).parent.mkdir(parents=True, exist_ok=True)
            Path(ledger_path).write_text(
                json.dumps(dict(sorted(ledger.items())), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass
    return ledger


def honorific_prompt_suffix(item: dict | None) -> str:
    """Short, additive prompt suffix enforcing gender agreement + register lock."""
    try:
        context = (item or {}).get("honorific_context")
        if not isinstance(context, dict) or not context:
            return ""
        register = str(context.get("register", "")).strip()
        if register not in {"aap", "tum", "tu"}:
            return ""
        genders = context.get("speaker_genders") or {}
        gender_bits = ", ".join(
            f"{speaker}={gender}" for speaker, gender in sorted(genders.items()) if gender
        )
        suffix = (
            f" Honorific register lock: use '{register}' forms throughout this line; "
            "do not switch registers mid-line. Verb forms must agree with the "
            "addressee's grammatical gender."
        )
        if gender_bits:
            suffix += f" Locked speaker genders: {gender_bits}."
        return suffix
    except Exception:
        return ""


# ==========================================================================
# Engine 4 - mid-band spectral sidechain ducking
# ==========================================================================
def build_spectral_duck_filter(
    depth_db: float = 7.5,
    *,
    low_hz: float = 300.0,
    high_hz: float = 4500.0,
    look_ahead_ms: float = 25.0,
    sidechain_label: str = "sc",
    target_label: str = "bg",
    output_label: str = "bg_ducked",
) -> str | None:
    """Carve the 300 Hz-4.5 kHz intelligibility pocket from the bed via
    sidechaincompress, leaving sub-280 Hz bass/drums/explosions untouched.

    Returns an FFmpeg filtergraph fragment or ``None`` on invalid input; the
    caller falls back to the existing broadband duck path.
    """
    try:
        depth = _clamp(depth_db, 0.0, 24.0, 7.5)
        low = _clamp(low_hz, 40.0, 2000.0, 300.0)
        high = _clamp(high_hz, low + 200.0, 16000.0, 4500.0)
        lookahead = _clamp(look_ahead_ms, 0.0, 200.0, 25.0)
        if depth <= 0.0 or not sidechain_label or not target_label:
            return None
        threshold = round(-abs(depth), 2)
        ratio = round(1.0 + depth / 3.0, 2)
        attack = max(1, int(round(lookahead * 0.6)))
        release = max(10, int(round(lookahead * 6.0)))
        return (
            f"[{target_label}]highpass=f={round(low, 1)},"
            f"lowpass=f={round(high, 1)}[duckband];"
            f"[{sidechain_label}]highpass=f={round(low, 1)},"
            f"lowpass=f={round(high, 1)}[ducksc];"
            f"[{target_label}][duckband][ducksc]sidechaincompress="
            f"threshold={threshold}:ratio={ratio}:attack={attack}:release={release}"
            f"[{output_label}_mid];"
            f"[{target_label}][{output_label}_mid]amix=inputs=2:duration=first:"
            f"weights=1 1[{output_label}]"
        )
    except Exception:
        return None


# ==========================================================================
# Engine 5 - natural breath-inhale insertion
# ==========================================================================
def harvest_breath_clips(
    samples: Any,
    sample_rate: int,
    *,
    min_ms: float = 120.0,
    max_ms: float = 220.0,
    lo_db: float = -38.0,
    hi_db: float = -28.0,
    max_clips: int = 24,
) -> list[dict]:
    """Find overlap-free, breath-band energy runs in ``stage1/vocals.wav``."""
    array = _as_array(samples)
    sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
    if array is None or sr <= 0:
        return []
    try:
        import numpy as np

        min_len = max(1, int(sr * _clamp(min_ms, 40.0, 400.0, 120.0) / 1000.0))
        max_len = max(min_len, int(sr * _clamp(max_ms, 80.0, 600.0, 220.0) / 1000.0))
        lo = _clamp(lo_db, -70.0, -10.0, -38.0)
        hi = _clamp(hi_db, lo + 3.0, -5.0, -28.0)
        hop = max(128, sr // 100)
        clips: list[dict] = []
        run_start: int | None = None
        run_len = 0
        total = array.size
        for start in range(0, total, hop):
            frame = array[start : start + hop]
            if frame.size == 0:
                break
            rms = float(np.sqrt(np.mean(np.square(frame, dtype=np.float64))))
            db = _dbfs(rms)
            in_band = lo <= db <= hi
            if in_band:
                if run_start is None:
                    run_start = start
                run_len += frame.size
            else:
                if run_start is not None and min_len <= run_len <= max_len:
                    clips.append(
                        {
                            "start": int(run_start),
                            "end": int(run_start + run_len),
                            "duration_ms": round(run_len / sr * 1000.0, 1),
                            "peak_dbfs": round(db, 2),
                        }
                    )
                    if len(clips) >= max(1, int(max_clips)):
                        break
                run_start = None
                run_len = 0
        if run_start is not None and min_len <= run_len <= max_len and len(clips) < max_clips:
            clips.append(
                {
                    "start": int(run_start),
                    "end": int(run_start + run_len),
                    "duration_ms": round(run_len / sr * 1000.0, 1),
                    "peak_dbfs": round(_dbfs(0.0), 2),
                }
            )
        return clips
    except Exception:
        return []


def synthesize_breath_fallback(
    sample_rate: int = 48000,
    *,
    duration_ms: float = 140.0,
    target_dbfs: float = -34.0,
    fade_ms: float = 20.0,
) -> Any:
    """Soft band-limited pink-ish inhale with raised-cosine fades (stereo)."""
    import numpy as np

    sr = int(sample_rate) if _finite(sample_rate, 1) > 0 else 48000
    duration_ms = _clamp(duration_ms, 40.0, 600.0, 140.0)
    target = _clamp(target_dbfs, -60.0, -12.0, -34.0)
    fade_ms = _clamp(fade_ms, 1.0, duration_ms / 2.0, 20.0)
    try:
        length = max(8, int(sr * duration_ms / 1000.0))
        rng = np.random.default_rng(20261212)
        noise = rng.standard_normal(length).astype(np.float32)
        # One-pole low-pass + gentle high-pass => pink-ish breath band.
        banded = np.empty_like(noise)
        acc = 0.0
        alpha = 0.35
        for i in range(length):
            acc += alpha * (float(noise[i]) - acc)
            banded[i] = acc
        banded -= float(np.mean(banded))
        peak = float(np.max(np.abs(banded))) or 1.0
        banded /= peak
        gain = 10.0 ** (target / 20.0)
        banded *= gain
        fade_len = max(1, int(sr * fade_ms / 1000.0))
        if 2 * fade_len < length:
            ramp = 0.5 - 0.5 * np.cos(
                np.linspace(0.0, np.pi, fade_len, dtype=np.float32)
            )
            banded[:fade_len] *= ramp
            banded[-fade_len:] *= ramp[::-1]
        banded = np.nan_to_num(banded, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return np.repeat(banded[:, None], 2, axis=1).astype(np.float32)
    except Exception:
        return np.zeros((max(8, int(sr * 0.01)), 2), dtype=np.float32)


def should_insert_breath(
    gap_sec: float,
    slot_sec: float,
    *,
    speech_sec: float | None = None,
    min_gap_sec: float = 0.22,
    min_slot_sec: float = 3.5,
    breath_sec: float = 0.140,
) -> bool:
    """Long dramatic turn (>=3.5 s) + >=220 ms preceding silence + slot slack."""
    gap = _finite(gap_sec, 0.0)
    slot = _finite(slot_sec, 0.0)
    if gap < _clamp(min_gap_sec, 0.0, 2.0, 0.22):
        return False
    if slot < _clamp(min_slot_sec, 0.5, 30.0, 3.5):
        return False
    used = _finite(speech_sec, max(0.0, slot * 0.75))
    slack = slot - used
    return slack >= _clamp(breath_sec, 0.02, 1.0, 0.140) + 0.02


def prepend_breath(
    audio: Any,
    sample_rate: int,
    *,
    breath: Any | None = None,
    target_dbfs: float = -34.0,
) -> Any:
    """Prepend a subtle inhale to a stereo clip; returns input unchanged on any issue."""
    array = _as_array(audio)
    if array is None:
        return audio
    try:
        import numpy as np

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        if sr <= 0:
            return audio
        inhale = _as_array(breath) if breath is not None else None
        if inhale is None or inhale.size < 16:
            inhale = _as_array(synthesize_breath_fallback(sr))
        if inhale is None:
            return audio
        inhale = inhale.copy()
        peak = float(np.max(np.abs(inhale))) or 1.0
        target = 10.0 ** (_clamp(target_dbfs, -60.0, -12.0, -34.0) / 20.0)
        inhale *= target / peak
        clip = np.asarray(audio, dtype=np.float32)
        if clip.ndim == 1:
            clip = np.repeat(clip[:, None], 2, axis=1)
        if inhale.ndim == 1:
            inhale = np.repeat(inhale[:, None], 2, axis=1)
        width = min(clip.shape[1], inhale.shape[1])
        merged = np.concatenate([inhale[:, :width], clip[:, :width]], axis=0)
        return np.nan_to_num(merged, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return audio


# ==========================================================================
# Engine 6 - camera distance & off-screen perspective filtering
# ==========================================================================
def spectral_roll_off_hz(samples: Any, sample_rate: int, *, pct: float = 0.85) -> float:
    """Frequency below which ``pct`` of spectral energy lives (finite-safe)."""
    array = _as_array(samples)
    sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
    if array is None or sr <= 0:
        return 0.0
    try:
        import numpy as np

        if array.size < 512:
            return 0.0
        window = array[: min(array.size, sr * 8)]
        spectrum = np.abs(np.fft.rfft(window * np.hanning(window.size)))
        power = np.square(spectrum, dtype=np.float64)
        total = float(np.sum(power))
        if total <= 1e-12:
            return 0.0
        cumulative = np.cumsum(power) / total
        target = _clamp(pct, 0.50, 0.999, 0.85)
        idx = int(np.searchsorted(cumulative, target))
        idx = min(idx, cumulative.size - 1)
        return float(idx * sr / (2.0 * max(1, cumulative.size - 1)))
    except Exception:
        return 0.0


def classify_perspective(face_area_ratio: Any, roll_off_hz: Any) -> str:
    """closeup / medium / distant_offscreen from AV face area + vocal roll-off."""
    area = _finite(face_area_ratio, -1.0)
    roll = _finite(roll_off_hz, -1.0)
    area_known = area >= 0.0
    roll_known = roll >= 0.0
    if area_known and area >= 0.18:
        return "closeup"
    if roll_known and roll >= 4000.0:
        return "closeup"
    if area_known and area >= 0.06:
        return "medium"
    if roll_known and roll >= 2500.0:
        return "medium"
    if area_known or roll_known:
        return "distant_offscreen"
    return "medium"


def perspective_filter_spec(classification: str) -> dict | None:
    """Directive DSP for distant lines: gentle 5.2 kHz LPF + -2.2 dB trim."""
    try:
        label = str(classification or "").strip().lower()
        if label == "distant_offscreen":
            return {
                "lowpass_hz": _env_float("AHSAN_PERSPECTIVE_LOWPASS_HZ", 5200.0, 2000.0, 12000.0),
                "trim_db": _env_float("AHSAN_PERSPECTIVE_TRIM_DB", -2.2, -12.0, 0.0),
            }
        return None
    except Exception:
        return None


def apply_perspective_filter(audio: Any, sample_rate: int, spec: dict | None) -> Any:
    """Finite-safe one-pole-ish LPF + trim; returns input unchanged on failure."""
    if not isinstance(spec, dict):
        return audio
    array = _as_array(audio)
    if array is None:
        return audio
    try:
        import numpy as np

        sr = int(sample_rate) if _finite(sample_rate, 0) > 0 else 0
        cutoff = _clamp(spec.get("lowpass_hz"), 500.0, 18000.0, 5200.0)
        trim_db = _clamp(spec.get("trim_db"), -24.0, 6.0, -2.2)
        if sr <= 0:
            return audio
        # Frequency-invariant one-pole low-pass (no scipy dependency here).
        rc = 1.0 / (2.0 * math.pi * cutoff)
        dt = 1.0 / float(sr)
        alpha = dt / (rc + dt)
        flat = array.astype(np.float64, copy=True)
        filtered = np.empty_like(flat)
        acc = float(flat[0]) if flat.size else 0.0
        for i in range(flat.size):
            acc += alpha * (float(flat[i]) - acc)
            filtered[i] = acc
        filtered *= 10.0 ** (trim_db / 20.0)
        out = np.nan_to_num(filtered, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return out.astype(np.float32)
    except Exception:
        return audio


# ==========================================================================
# Engine 7 - Devanagari & Urdu morae-weighted syllable budgeting
# ==========================================================================
_DEVANAGARI_LONG_MATRAS = set("ािीुूेैोौॠौ")
_DEVANAGARI_INDEPENDENT_LONG = set("आईऊएऐओऔॠ")
_DEVANAGARI_SHORT_VOWELS = set("अइउ")
_URDU_LONG_VOWELS = set("آاؤأ")
_PAUSE_CHARS = set("।،؛,;:!?-–—")


def morae_weight(text: str, lang: str = "hi") -> float:
    """Weighted morae/matra count: short=1.0, long/conjunct=1.55, pause=2.2."""
    try:
        body = str(text or "")
        if not body.strip():
            return 0.0
        lang = str(lang or "hi").lower()
        total = 0.0
        virama = "\u094d"
        if lang.startswith("hi") or any("\u0900" <= ch <= "\u097f" for ch in body):
            for ch in body:
                if ch in _DEVANAGARI_LONG_MATRAS or ch in _DEVANAGARI_INDEPENDENT_LONG:
                    total += 1.55
                elif ch in _DEVANAGARI_SHORT_VOWELS:
                    total += 1.0
                elif ch in _PAUSE_CHARS:
                    total += 2.2
                elif virama in body and ch == virama:
                    total += 0.0
            total += body.count(virama) * 1.55  # conjuncts weight long
            # Every consonant cluster without matra still needs a inherent vowel.
            consonants = sum(
                1
                for ch in body
                if "\u0915" <= ch <= "\u0939" or "\u0924" <= ch <= "\u092f"
            )
            inherent = max(0, consonants - int(total))
            total += inherent * 1.0
        elif lang.startswith("ur"):
            for ch in body:
                if ch in _URDU_LONG_VOWELS:
                    total += 1.55
                elif ch in _PAUSE_CHARS:
                    total += 2.2
                elif "\u0621" <= ch <= "\u064a":
                    total += 0.55  # short implicit vowel weight
        else:
            words = [w for w in re.split(r"\s+", body) if w]
            total = sum(1.0 + 0.55 * max(0, len(w) - 3) for w in words)
        return round(max(0.0, total), 2)
    except Exception:
        return 0.0


def duration_budget_ok(
    actual_sec: float,
    target_sec: float,
    *,
    low: float = 0.96,
    high: float = 1.06,
) -> bool:
    """Directive budget: translated speech must land within 0.96x-1.06x."""
    actual = _finite(actual_sec, 0.0)
    target = _finite(target_sec, 0.0)
    if target <= 1e-6 or actual <= 1e-6:
        return False
    ratio = actual / target
    return _clamp(low, 0.1, 10.0, 0.96) <= ratio <= _clamp(high, 0.1, 10.0, 1.06)


# ==========================================================================
# Engine 8 - crowd, chant & multi-speaker murmur passthrough
# ==========================================================================
def detect_crowd_intervals(
    segments: Sequence[dict],
    *,
    min_speakers: int = 3,
    low_confidence_below: float = 0.55,
    min_duration: float = 0.8,
) -> list[dict]:
    """Crowd windows: >=3 simultaneous speakers, or low single-speaker ASR
    confidence outside the dubbed line set."""
    try:
        rows: list[tuple[float, float, str, float]] = []
        for seg in list(segments or []):
            start = _finite(seg.get("start"), -1.0)
            end = _finite(seg.get("end"), -1.0)
            if start < 0.0 or end <= start:
                continue
            speaker = str(seg.get("speaker") or seg.get("speaker_id") or "spk1")
            confidence = _finite(seg.get("confidence"), 1.0)
            rows.append((start, end, speaker, confidence))
        rows.sort(key=lambda row: row[0])
        intervals: list[dict] = []
        # Pass 1: >= min_speakers simultaneously active.
        events: list[tuple[float, int]] = []
        for start, end, _speaker, _conf in rows:
            events.append((start, 1))
            events.append((end, -1))
        events.sort(key=lambda ev: (ev[0], ev[1]))
        active = 0
        window_start: float | None = None
        for at, delta in events:
            before = active
            active = max(0, active + delta)
            if before < min_speakers <= active:
                window_start = at
            elif before >= min_speakers > active and window_start is not None:
                if at - window_start >= min_duration:
                    intervals.append(
                        {"start": round(window_start, 3), "end": round(at, 3),
                         "reason": "simultaneous_speakers"}
                    )
                window_start = None
        # Round-18 engine 4 (additive, gated): episode-relative crowd
        # threshold - calibrate the low-confidence cutoff from the episode's
        # own ASR-confidence percentiles (20th-pct murmur floor vs 75th-pct
        # active vocal band) instead of one static 0.55 gate.  Clamped to
        # [0.35, 0.55] so it is never looser than the directive gate.
        if low_confidence_below == 0.55:
            try:
                from config import ENABLE_ADAPTIVE_AUDIO_THRESHOLDS as _tr18_cr_on

                if _tr18_cr_on:
                    import numpy as _np18

                    _tr18_confs = _np18.asarray(
                        [row[3] for row in rows], dtype=_np18.float64
                    )
                    _tr18_confs = _tr18_confs[_np18.isfinite(_tr18_confs)]
                    if _tr18_confs.size >= 8:
                        _tr18_floor = float(_np18.percentile(_tr18_confs, 20.0))
                        _tr18_active = float(_np18.percentile(_tr18_confs, 75.0))
                        _tr18_adaptive = 0.5 * (_tr18_floor + _tr18_active)
                        low_confidence_below = max(
                            0.35, min(0.55, _tr18_adaptive)
                        )
            except Exception:
                pass
        # Pass 2: low-confidence stretches (crowd murmur ASR) - merge neighbours.
        low_run: list[tuple[float, float]] = []
        for start, end, _speaker, confidence in rows:
            if confidence < low_confidence_below:
                if low_run and start - low_run[-1][1] <= 0.4:
                    low_run[-1] = (low_run[-1][0], max(low_run[-1][1], end))
                else:
                    low_run.append((start, end))
        for start, end in low_run:
            if end - start >= min_duration:
                candidate = {"start": round(start, 3), "end": round(end, 3),
                             "reason": "low_asr_confidence"}
                if not any(
                    candidate["start"] < row["end"] and row["start"] < candidate["end"]
                    for row in intervals
                ):
                    intervals.append(candidate)
        intervals.sort(key=lambda row: row["start"])
        return intervals
    except Exception:
        return []


def crowd_route_spec() -> dict:
    """Directive routing: crowd bed at -9.5 dB behind a 2.8 kHz warm LPF."""
    return {
        "trim_db": _env_float("AHSAN_CROWD_TRIM_DB", -9.5, -30.0, 0.0),
        "lowpass_hz": _env_float("AHSAN_CROWD_LOWPASS_HZ", 2800.0, 500.0, 8000.0),
    }


def build_crowd_filter(
    intervals: Sequence[dict],
    *,
    source_label: str = "src",
    output_label: str = "crowd_alive",
) -> str | None:
    """Filtergraph fragment keeping crowd windows from the source bed alive
    (trim + warm LPF) instead of full source suppression; ``None`` if empty."""
    try:
        usable = [
            row
            for row in list(intervals or [])
            if _finite(row.get("start"), -1.0) >= 0.0
            and _finite(row.get("end"), -1.0) > _finite(row.get("start"), -1.0)
        ]
        if not usable or not source_label:
            return None
        spec = crowd_route_spec()
        parts: list[str] = []
        for number, row in enumerate(usable[:64]):
            start = max(0.0, _finite(row.get("start"), 0.0))
            end = max(start + 0.05, _finite(row.get("end"), start + 0.05))
            window = f"atrim=start={round(start, 3)}:end={round(end, 3)},asetpts=PTS-STARTPTS"
            parts.append(
                f"[{source_label}]{window},volume={round(spec['trim_db'], 2)}dB,"
                f"lowpass=f={round(spec['lowpass_hz'], 1)}[crowd_w{number}]"
            )
        if not parts:
            return None
        labels = "".join(f"[crowd_w{i}]" for i in range(len(parts)))
        parts.append(
            f"{labels}amix=inputs={len(parts)}:duration=longest:"
            f"normalize=0[{output_label}]"
        )
        return ";".join(parts)
    except Exception:
        return None


# ==========================================================================
# Engine 9 - episode proper-noun phonetic lexicon
# ==========================================================================
_COMMON_WORDS = {
    "the", "and", "you", "that", "this", "with", "have", "will", "from",
    "they", "know", "want", "just", "like", "what", "when", "your", "not",
    "है", "हैं", "के", "की", "को", "से", "पर", "में", "और", "यह", "वह",
    "तुम", "आप", "मैं", "हम", "क्या", "कहा", "नहीं", "हाँ", "जी",
}


def extract_proper_nouns(
    texts: Iterable[str],
    *,
    min_occurrences: int = 2,
    limit: int = 64,
) -> list[str]:
    """Recurring proper nouns: Latin Capitalised tokens + frequent Devanagari
    tokens that are NOT in the common-word set (deterministic, ordered)."""
    try:
        counts: dict[str, int] = {}
        for text in list(texts or []):
            body = str(text or "")
            for token in re.findall(r"[A-Za-z][A-Za-z'.-]*", body):
                if len(token) >= 3 and token[0].isupper():
                    key = token.strip(".-'")
                    if key.lower() not in _COMMON_WORDS:
                        counts[key] = counts.get(key, 0) + 1
            for token in re.findall(r"[\u0900-\u097f]{3,}", body):
                if token not in _COMMON_WORDS:
                    counts[token] = counts.get(token, 0) + 1
        threshold = max(2, int(min_occurrences))
        ranked = sorted(
            (key for key, count in counts.items() if count >= threshold),
            key=lambda key: (-counts[key], key),
        )
        return ranked[: max(1, int(limit))]
    except Exception:
        return []


def apply_phonetic_lexicon(text: str, lexicon: dict | None) -> str:
    """Deterministic longest-first replacement; nukta spellings come from the
    lexicon values themselves (user/episode curated).  Never rewrites unknown
    tokens and never raises."""
    try:
        body = str(text or "")
        if not body or not isinstance(lexicon, dict) or not lexicon:
            return body
        pairs = sorted(
            (
                (str(source), str(target))
                for source, target in lexicon.items()
                if str(source).strip() and str(target).strip() and str(source) != str(target)
            ),
            key=lambda pair: (-len(pair[0]), pair[0]),
        )
        for source, target in pairs:
            if source in body:
                body = body.replace(source, target)
        return body
    except Exception:
        return str(text or "")


# ==========================================================================
# Engine 10 - best-of-N dramatic prosody reranking
# ==========================================================================
def is_dramatic_line(
    text: str,
    *,
    emotion_tags: Sequence[str] | None = None,
    source_energy_db: Any = None,
) -> bool:
    """High-impact line: ``!``/``?``, emotion tags, or high source energy."""
    try:
        body = str(text or "")
        if "!" in body or "?" in body or "؟" in body or "!" in body:
            return True
        if any(str(tag).strip() for tag in list(emotion_tags or [])):
            return True
        if _finite(source_energy_db, -120.0) > 6.0:
            return True
        return False
    except Exception:
        return False


def dramatic_take_count(
    *,
    enabled: bool,
    candidates: Any,
    headroom_ok: bool,
    dramatic: bool,
) -> int:
    """1 unless reranking is enabled, the line is dramatic, and dual-T4
    VRAM/RAM headroom is healthy (callers probe utils_gpu for headroom)."""
    try:
        if not enabled or not dramatic or not headroom_ok:
            return 1
        wanted = int(_finite(candidates, 2))
        return max(1, min(wanted, 4))
    except Exception:
        return 1


def score_dramatic_take(
    intelligibility: Any,
    duration_ratio: Any,
    f0_dynamism: Any,
) -> float:
    """0.50*Whisper-QA intelligibility + 0.30*duration proximity to 1.00x
    (exp decay) + 0.20*source-matched F0 dynamism; all clamped, nan->0."""
    try:
        intel = _clamp(intelligibility, 0.0, 1.0, 0.0)
        ratio = _finite(duration_ratio, 0.0)
        dynamism = _clamp(f0_dynamism, 0.0, 1.0, 0.0)
        if ratio <= 0.0:
            proximity = 0.0
        else:
            proximity = math.exp(-abs(math.log(ratio)) / 0.10)
            proximity = _clamp(proximity, 0.0, 1.0, 0.0)
        score = 0.50 * intel + 0.30 * proximity + 0.20 * dynamism
        return round(_clamp(score, 0.0, 1.0, 0.0), 4)
    except Exception:
        return 0.0


def select_best_take(scores: Sequence[Any]) -> int:
    """Argmax with first-wins tie-breaking; ``0`` for empty/invalid input."""
    try:
        values = [_finite(value, -1.0) for value in list(scores or [])]
        if not values:
            return 0
        best = 0
        for position, value in enumerate(values):
            if value > values[best]:
                best = position
        return best
    except Exception:
        return 0
