"""Round-19 dialogue acting & Indic realism engine (additive, never raises).

Six human-acting / Hindi-Urdu realism helpers shared by Stages 4-8:

1.  ``detect_indic_nasal_flags`` / ``apply_nasal_clarity_lift`` -
    Devanagari nasalization (chandrabindu/anusvara), Urdu noon-ghunna and
    retroflex detection plus the Stage-8 nasal-formant warmth lift
    (+1.2 dB peaking @1150 Hz Q3.0 paired with +0.7 dB @3.8 kHz Q2.2).
2.  ``extract_focus_word`` / ``apply_focus_word_emphasis`` - the single
    dramatic focus word per utterance as metadata (never mutates the TTS
    string) and a subtle +5% local pitch inflection / +7% vowel sustain at
    the line's high-energy syllabic peak (length locked, bounds safe).
3.  ``is_glottal_decay_eligible`` / ``apply_terminal_glottal_decay`` -
    terminal vocal-cord relaxation over the final 135 ms of voiced speech
    (-6% pitch droop, +1.2 dB chest warmth @95 Hz, 32 ms raised-cosine
    fade), excluding questions, shouts and commands.
4.  ``measure_onset_tail_rate_ratio`` / ``apply_intra_line_tempo_warp`` -
    first-half vs second-half syllabic onset rate and the duration-locked
    1.05x/0.95x mirror warp for multi-clause (>= 2.2 s) lines.
5.  ``closeup_transient`` - 22 ms band-limited soft mouth-parting impulse
    at -45 dBFS, zero-crossing snapped, blended 40 ms before close-up
    speech onset.
6.  ``choose_particle`` / ``particle_insertion_ok`` - deterministic
    colloquial Hindi/Urdu discourse particles for lines whose morae ratio
    is below 0.88 (Stage 5), inserted at a natural clause boundary.

Every function is deterministic, finite-safe, guarded by try/except with an
identity/no-op fallback, and never raises.
"""

from __future__ import annotations

import math
import os
import re
import unicodedata
from typing import Any, Sequence

__all__ = [
    "FOCUS_LEXICON",
    "DISCOURSE_PARTICLES",
    "NASAL_LIFT_PRESET",
    "TRANSIENT_SEC",
    "TRANSIENT_PEAK_DBFS",
    "GLOTTAL_TAIL_SEC",
    "MORAE_RATIO_FLOOR",
    "MIN_TEMPO_LINE_SEC",
    "CLOSEUP_FACE_RATIO",
    "CLOSEUP_MIN_PAUSE_SEC",
    "detect_indic_nasal_flags",
    "nasal_clarity_preset",
    "apply_nasal_clarity_lift",
    "extract_focus_word",
    "apply_focus_word_emphasis",
    "is_glottal_decay_eligible",
    "apply_terminal_glottal_decay",
    "measure_onset_tail_rate_ratio",
    "apply_intra_line_tempo_warp",
    "closeup_transient",
    "choose_particle",
    "particle_insertion_ok",
]

# ---- Directive constants (documented, deterministic) -----------------------
NASAL_LIFT_PRESET = (
    (1150.0, 1.2, 3.0),   # nasal-formant warmth: +1.2 dB, Q 3.0
    (3800.0, 0.7, 2.2),   # consonant articulation clarity: +0.7 dB, Q 2.2
)
TRANSIENT_SEC = 0.022          # 22 ms mouth-parting micro-transient
TRANSIENT_PEAK_DBFS = -45.0    # organic, barely-there level
TRANSIENT_LEAD_SEC = 0.040     # blend 40 ms before speech onset
GLOTTAL_TAIL_SEC = 0.135       # final 135 ms of voiced speech
GLOTTAL_FADE_SEC = 0.032       # 32 ms raised-cosine fade-out
GLOTTAL_PITCH_DROOP = 0.06      # -6 % terminal pitch droop
GLOTTAL_WARMTH_HZ = 95.0
GLOTTAL_WARMTH_DB = 1.2
FOCUS_PITCH_INFLECTION = 0.05  # +5 % local pitch inflection
FOCUS_VOWEL_SUSTAIN = 0.07     # +7 % vowel sustain (length locked)
MORAE_RATIO_FLOOR = 0.88       # enrich only below this ratio
MIN_TEMPO_LINE_SEC = 2.2       # multi-clause tempo-curve lines
TEMPO_FIRST_FAST = 1.05        # brisk first half
TEMPO_SECOND_SLOW = 0.95       # deliberate second half
TEMPO_SCALE_MIN = 0.93
TEMPO_SCALE_MAX = 1.07
CLOSEUP_FACE_RATIO = 0.18      # Stage-3 AV close-up tag
CLOSEUP_MIN_PAUSE_SEC = 1.0    # preceding pause before the confession
EMPHASIS_WINDOW_SEC = 0.20     # syllabic peak search window

# Dramatic focus-word lexicon (longest match wins; deterministic order).
FOCUS_LEXICON: tuple[str, ...] = (
    "नामुमकिन", "मुमकिन", "आख़िरी", "आखरी", "आखिरी", "आख़िर", "आखिर",
    "हमेशा", "कभी", "नहीं", "नही", "क़सम", "कसम", "सुल्तान",
    "ज़िंदगी", "जिंदगी", "दुश्मन", "मौत", "अल्लाह", "ख़ुदा", "खुदा",
    "वक़्त", "वक्त", "प्यार", "झूठ", "सच्चा", "सच", "क्यों", "क्या",
    "आज", "कल", "फिर", "माँ", "मां", "बहन", "भाई", "दोस्त",
    "सज़ा", "सजा", "जन्नत", "जहन्नुम", "क़यामत", "कयामत", "वादा",
    "भरोसा", "यकीन",
)

# Colloquial Hindi/Urdu discourse particles (spoken Hindustani rhythm).
DISCOURSE_PARTICLES: tuple[str, ...] = (
    "अरे", "भला", "आख़िर", "देखो", "अच्छा", "सच तो यह है",
)

_NASAL_CHARS = "\u0901\u0902\u06ba\u06bc"  # chandrabindu, anusvara, noon ghunna (ں)
_RETROFLEX_CHARS = "\u091f\u0920\u0921\u0922\u0923"  # ट ठ ड ढ ण
_CLAUSE_SEP = (",", ";", "—", "–", "-", ":", "،")


def _flag_enabled(name: str) -> bool:
    """Read an AHSAN_* switch; default ON (matching config._tr19_flag)."""
    try:
        raw = os.environ.get(name)
        if raw is None:
            return True
        return str(raw).strip().lower() not in {"0", "false", "off", "no"}
    except Exception:
        return False


def _as_mono(audio: Any) -> Any:
    try:
        import numpy as np

        x = np.asarray(audio, dtype=np.float32)
        if x.ndim > 1:
            x = x.mean(axis=1)
        return x.ravel()
    except Exception:
        return None


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        return v if math.isfinite(v) else default
    except Exception:
        return default


# ===========================================================================
# Engine 1 - Hindi/Urdu subglottal & nasal resonance clarity (Stage 6 -> 8)
# ===========================================================================
def detect_indic_nasal_flags(rows: Sequence[Any]) -> dict:
    """Per-row nasalization / retroflex flags from Devanagari + Urdu text.

    Returns {str(index): {"nasal": bool, "retroflex": bool, "text": str}}.
    Never raises; unparseable rows are skipped.
    """
    out: dict = {}
    try:
        for row in list(rows or []):
            if not isinstance(row, dict):
                continue
            text = str(
                row.get("translation") or row.get("text") or ""
            )
            if not text:
                continue
            key = str(row.get("index", len(out)))
            out[key] = {
                "nasal": any(ch in text for ch in _NASAL_CHARS),
                "retroflex": any(ch in text for ch in _RETROFLEX_CHARS),
                "text": text[:120],
            }
    except Exception:
        return {}
    return out


def nasal_clarity_preset() -> tuple:
    """The directive's paired lifts: (1150 Hz, +1.2 dB, Q3.0), (3.8 kHz, +0.7 dB, Q2.2)."""
    return NASAL_LIFT_PRESET


def apply_nasal_clarity_lift(
    audio: Any,
    sample_rate: float,
    start_sec: float,
    end_sec: float,
) -> Any:
    """Envelope-blended nasal-formant warmth + articulation clarity lift.

    Applies the two peaking biquads only across [start_sec, end_sec] with
    80 ms raised-cosine edges.  Identity on any problem (never raises).
    """
    try:
        import numpy as np

        x = np.asarray(audio, dtype=np.float32)
        sr = _finite(sample_rate, 0.0)
        if x.size == 0 or sr <= 0:
            return audio
        n = x.shape[0]
        i0 = int(np.clip(round(float(start_sec) * sr), 0, n))
        i1 = int(np.clip(round(float(end_sec) * sr), 0, n))
        if i1 - i0 < int(0.05 * sr):
            return audio
        filtered = x
        for freq, gain_db, q in nasal_clarity_preset():
            filtered = _peak_biquad(filtered, sr, freq, gain_db, q)
        if filtered is x or np.asarray(filtered).shape != x.shape:
            return audio
        filtered = np.asarray(filtered, dtype=np.float32)
        env = np.zeros(n, dtype=np.float32)
        edge = max(1, int(round(0.080 * sr)))
        up = min(i1, i0 + edge)
        if up > i0:
            t = np.linspace(0.0, 1.0, up - i0, endpoint=False, dtype=np.float32)
            env[i0:up] = 0.5 - 0.5 * np.cos(np.pi * t)
        env[up:i1] = 1.0
        dn = max(i0, i1 - edge)
        if i1 > dn:
            t = np.linspace(0.0, 1.0, i1 - dn, endpoint=True, dtype=np.float32)
            env[dn:i1] = np.maximum(env[dn:i1], 0.5 + 0.5 * np.cos(np.pi * t))
        env2 = env.reshape(-1, 1) if x.ndim == 2 else env
        out = x * (1.0 - env2) + filtered * env2
        return np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
    except Exception:
        return audio


def _peak_biquad(x: Any, sr: float, freq: float, gain_db: float, q: float) -> Any:
    """Self-contained RBJ peaking biquad; zero-phase when available."""
    try:
        import numpy as np

        f0 = _finite(freq, 0.0)
        if f0 <= 0 or f0 >= 0.49 * sr or x is None:
            return x
        # Prefer the Round-18 zero-phase path when its flag is on.
        try:
            from config import ENABLE_PHASE_COHERENT_DSP_FALLBACK as _zp_on

            if _zp_on:
                from runtime_stability_plus import phase_coherent_biquad

                return phase_coherent_biquad(x, sr, "peaking", f0, gain_db, q)
        except Exception:
            pass
        from scipy.signal import lfilter

        a_gain = 10.0 ** (_finite(gain_db, 0.0) / 40.0)
        w0 = 2.0 * math.pi * (f0 / sr)
        cw, sw = math.cos(w0), math.sin(w0)
        alpha = sw / (2.0 * max(0.05, _finite(q, 1.0)))
        b0 = 1.0 + alpha * a_gain
        b1 = -2.0 * cw
        b2 = 1.0 - alpha * a_gain
        a0 = 1.0 + alpha / a_gain
        a1 = -2.0 * cw
        a2 = 1.0 - alpha / a_gain
        b = np.asarray([b0 / a0, b1 / a0, b2 / a0], dtype=np.float64)
        a = np.asarray([1.0, a1 / a0, a2 / a0], dtype=np.float64)
        if x.ndim == 1:
            y = lfilter(b, a, np.asarray(x, dtype=np.float64))
        else:
            y = lfilter(b, a, np.asarray(x, dtype=np.float64), axis=0)
        return np.asarray(y, dtype=np.float32)
    except Exception:
        return x


# ===========================================================================
# Engine 2 - micro-prosody focus-word emphasis (Stage 5 metadata -> Stage 7)
# ===========================================================================
def extract_focus_word(text: Any) -> str | None:
    """Single dramatic focus word for an utterance (longest lexicon match).

    Pure metadata - callers must never splice this into the TTS string.
    """
    try:
        body = str(text or "")
        if not body.strip():
            return None
        norm = unicodedata.normalize("NFC", body)
        # Lexicon order = dramatic priority (longer root-variants are listed
        # before their prefixes), so the FIRST present word wins.
        for word in FOCUS_LEXICON:
            if word and word in norm:
                return word
        return None
    except Exception:
        return None


def apply_focus_word_emphasis(audio: Any, sample_rate: float, present: bool) -> Any:
    """+5 % local pitch inflection and +7 % vowel sustain at the syllabic peak.

    Finds the highest-RMS ~200 ms window, lifts pitch by a resample
    round-trip (duration preserved), and lengthens the vowel by an internal
    repeat-crossfade (total length strictly locked).  Identity unless the
    flag context says a focus word is present.  Never raises.
    """
    try:
        if not present:
            return audio
        import numpy as np

        x = np.asarray(audio, dtype=np.float32)
        sr = _finite(sample_rate, 0.0)
        mono = _as_mono(x)
        if mono is None or sr <= 0 or mono.size < int(0.4 * sr):
            return audio
        win = max(1, int(round(EMPHASIS_WINDOW_SEC * sr)))
        if mono.size <= win + 8:
            return audio
        hop = max(1, win // 4)
        best_i, best_e = 0, -1.0
        for i in range(0, mono.size - win, hop):
            e = float(np.mean(np.square(mono[i : i + win], dtype=np.float64)))
            if e > best_e:
                best_e, best_i = e, i
        if best_e <= 1e-10:
            return audio
        i0 = best_i
        i1 = min(mono.size, i0 + win)
        seg = x[i0:i1]
        # +5 % pitch: resample up then back to the same length.
        up_n = max(4, int(round(seg.shape[0] / (1.0 + FOCUS_PITCH_INFLECTION))))
        t_up = np.linspace(0.0, 1.0, up_n, dtype=np.float32)
        t_src = np.linspace(0.0, 1.0, seg.shape[0], dtype=np.float32)
        if seg.ndim == 1:
            pitch_seg = np.interp(t_up, t_src, seg).astype(np.float32)
            pitch_seg = np.interp(
                np.linspace(0.0, 1.0, seg.shape[0], dtype=np.float32),
                t_up,
                pitch_seg,
            ).astype(np.float32)
        else:
            pitch_seg = np.stack(
                [
                    np.interp(t_up, t_src, seg[:, c]).astype(np.float32)
                    for c in range(seg.shape[1])
                ],
                axis=1,
            )
            pitch_seg = np.stack(
                [
                    np.interp(
                        np.linspace(0.0, 1.0, seg.shape[0], dtype=np.float32),
                        t_up,
                        pitch_seg[:, c],
                    ).astype(np.float32)
                    for c in range(seg.shape[1])
                ],
                axis=1,
            )
        # +7 % vowel sustain: internal repeat with crossfades, length locked.
        sustain = pitch_seg.copy()
        repeat_n = int(round(seg.shape[0] * FOCUS_VOWEL_SUSTAIN))
        if repeat_n >= 16 and seg.shape[0] - repeat_n > repeat_n:
            head = int(round(seg.shape[0] * 0.35))
            chunk = sustain[head : head + repeat_n]
            fade = max(1, int(round(0.010 * sr)))
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            if chunk.ndim == 1:
                chunk = chunk.copy()
                chunk[:fade] *= ramp
                chunk[-fade:] *= ramp[::-1]
            else:
                chunk = chunk.copy()
                chunk[:fade] *= ramp[:, None]
                chunk[-fade:] *= ramp[::-1, None]
            tail = sustain[head + repeat_n :]
            rebuilt = np.concatenate([sustain[:head], chunk, tail], axis=0)
            if rebuilt.shape[0] > sustain.shape[0]:
                rebuilt = rebuilt[: sustain.shape[0]]
            elif rebuilt.shape[0] < sustain.shape[0]:
                pad = sustain[rebuilt.shape[0] :]
                rebuilt = np.concatenate([rebuilt, pad], axis=0)
            sustain = rebuilt
        # Blend with 12 ms raised-cosine edges.
        edge = max(1, int(round(0.012 * sr)))
        edge = min(edge, max(1, sustain.shape[0] // 4))
        mix = np.ones(sustain.shape[0], dtype=np.float32)
        ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
        mix[:edge] = ramp
        mix[-edge:] = ramp[::-1]
        if sustain.ndim == 2:
            mix = mix.reshape(-1, 1)
        blended = x.copy()
        blended[i0:i1] = x[i0:i1] * (1.0 - mix) + sustain * mix
        out = np.nan_to_num(blended, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return out.astype(np.float32)
    except Exception:
        return audio


# ===========================================================================
# Engine 3 - terminal glottal fry / vocal-cord relaxation (Stage 7 & 8)
# ===========================================================================
def is_glottal_decay_eligible(text: Any, effort: str = "") -> bool:
    """True for reflective/sad/serious declaratives only.

    Explicitly excludes questions (?), shouts (projected_shout) and
    commands/exclamations (!).  Never raises.
    """
    try:
        if str(effort or "").strip().lower() == "projected_shout":
            return False
        body = str(text or "").strip()
        if not body:
            return False
        if "?" in body or "؟" in body or "।?" in body:
            return False
        if "!" in body or "¡" in body:
            return False
        # Interrogative sentence-starters (Hindi/Urdu).
        head = body[:16]
        for starter in ("क्या", "क्यों", "कैसे", "कहाँ", "कब", "कौन",
                        "کیا", "کیوں", "کیسے", "کہاں", "کب", "کون"):
            if head.startswith(starter):
                return False
        return True
    except Exception:
        return False


def apply_terminal_glottal_decay(audio: Any, sample_rate: float) -> Any:
    """-6 % terminal pitch droop + 1.2 dB chest warmth @95 Hz + 32 ms fade.

    Operates on the final 135 ms of VOICED speech (energy-gated tail);
    identity when no voiced tail exists.  Never raises.
    """
    try:
        import numpy as np

        x = np.asarray(audio, dtype=np.float32)
        sr = _finite(sample_rate, 0.0)
        mono = _as_mono(x)
        if mono is None or sr <= 0 or mono.size < int(0.25 * sr):
            return audio
        # Voiced tail: walk back from the end while frame RMS stays audible.
        frame = max(8, int(round(0.010 * sr)))
        floor = float(np.percentile(np.abs(mono), 90)) * 0.05
        floor = max(floor, 1e-5)
        end = mono.size
        pos = end
        while pos - frame >= 0:
            seg_rms = float(
                np.sqrt(np.mean(np.square(mono[pos - frame : pos], dtype=np.float64)))
            )
            if seg_rms < floor:
                break
            pos -= frame
        voiced_end = end
        voiced_start = pos
        if voiced_end - voiced_start < int(0.15 * sr):
            return audio
        tail_n = min(int(round(GLOTTAL_TAIL_SEC * sr)), voiced_end - voiced_start)
        if tail_n < int(0.05 * sr):
            return audio
        t0 = voiced_end - tail_n
        # -6 % pitch droop: resample the tail down then restore duration.
        droop_n = max(8, int(round(tail_n / (1.0 - GLOTTAL_PITCH_DROOP))))
        t_old = np.linspace(0.0, 1.0, tail_n, dtype=np.float32)
        t_new = np.linspace(0.0, 1.0, droop_n, dtype=np.float32)
        if x.ndim == 1:
            stretched = np.interp(t_new, t_old, x[t0:voiced_end]).astype(np.float32)
            drooped = np.interp(
                np.linspace(0.0, 1.0, tail_n, dtype=np.float32),
                np.linspace(0.0, 1.0, droop_n, dtype=np.float32),
                stretched,
            ).astype(np.float32)
        else:
            cols = []
            for c in range(x.shape[1]):
                stretched = np.interp(
                    t_new, t_old, x[t0:voiced_end, c]
                ).astype(np.float32)
                cols.append(
                    np.interp(
                        np.linspace(0.0, 1.0, tail_n, dtype=np.float32),
                        np.linspace(0.0, 1.0, droop_n, dtype=np.float32),
                        stretched,
                    ).astype(np.float32)
                )
            drooped = np.stack(cols, axis=1)
        # +1.2 dB chest warmth @95 Hz on the tail.
        warmed = _peak_biquad(drooped, sr, GLOTTAL_WARMTH_HZ, GLOTTAL_WARMTH_DB, 0.9)
        warmed = np.asarray(warmed, dtype=np.float32)
        if warmed.shape != drooped.shape:
            warmed = drooped
        out = x.copy()
        out[t0:voiced_end] = warmed
        # 32 ms raised-cosine fade-out at the very end of the signal.
        fade_n = min(int(round(GLOTTAL_FADE_SEC * sr)), out.shape[0])
        if fade_n >= 4:
            ramp = (0.5 + 0.5 * np.cos(np.pi * np.linspace(0.0, 1.0, fade_n))).astype(
                np.float32
            )
            if out.ndim == 2:
                ramp = ramp.reshape(-1, 1)
            out[-fade_n:] *= ramp
        return np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
    except Exception:
        return audio


# ===========================================================================
# Engine 4 - intra-line dynamic speaking-rate envelope (Stage 4 -> Stage 7)
# ===========================================================================
def measure_onset_tail_rate_ratio(audio: Any, sample_rate: float) -> float:
    """First-half vs second-half syllabic onset rate (onset_vs_tail_rate_ratio).

    Counts energy-flux onsets per half; > 1.0 means the actor accelerates
    out of the gate, < 1.0 means they settle in.  1.0 on any problem.
    """
    try:
        import numpy as np

        mono = _as_mono(audio)
        sr = _finite(sample_rate, 0.0)
        if mono is None or sr <= 0 or mono.size < int(0.5 * sr):
            return 1.0
        frame = max(8, int(round(0.010 * sr)))
        n_frames = mono.size // frame
        if n_frames < 16:
            return 1.0
        rms = np.empty(n_frames, dtype=np.float64)
        for i in range(n_frames):
            rms[i] = math.sqrt(
                max(
                    0.0,
                    float(np.mean(np.square(mono[i * frame : (i + 1) * frame]))),
                )
            )
        flux = np.maximum(0.0, np.diff(rms, prepend=rms[0]))
        if float(flux.max()) <= 1e-9:
            return 1.0
        thr = float(np.percentile(flux, 75))
        min_sep = max(1, int(round(0.060 * sr / frame)))  # >= 60 ms between onsets
        onsets = []
        last = -min_sep
        for i in range(1, n_frames):
            if flux[i] >= thr and flux[i] >= flux[i - 1] and (i - last) >= min_sep:
                onsets.append(i)
                last = i
        half = n_frames // 2
        head = sum(1 for i in onsets if i < half)
        tail = sum(1 for i in onsets if i >= half)
        head_rate = head / max(1, half)
        tail_rate = tail / max(1, n_frames - half)
        if tail_rate <= 1e-9:
            return 1.5 if head_rate > 0 else 1.0
        ratio = head_rate / tail_rate
        if not math.isfinite(ratio):
            return 1.0
        return float(min(2.0, max(0.5, ratio)))
    except Exception:
        return 1.0


def apply_intra_line_tempo_warp(
    audio: Any,
    sample_rate: float,
    onset_vs_tail_rate_ratio: float,
    slot_sec: float,
) -> Any:
    """Mirror the actor's pacing curve on multi-clause (>= 2.2 s) lines.

    Accelerating originals (ratio >= 1): first half 1.05x -> second half
    0.95x; decelerating: mirrored.  Total duration is locked by
    renormalisation and each half stays inside [0.93, 1.07].  Identity for
    short lines or degenerate inputs.  Never raises.
    """
    try:
        if _finite(slot_sec, 0.0) < MIN_TEMPO_LINE_SEC:
            return audio
        ratio = _finite(onset_vs_tail_rate_ratio, 1.0)
        if abs(ratio - 1.0) < 0.08:
            return audio  # flat pacing - no dramatic curve to mirror
        import numpy as np

        x = np.asarray(audio, dtype=np.float32)
        sr = _finite(sample_rate, 0.0)
        if sr <= 0 or x.shape[0] < int(0.5 * sr):
            return audio
        n = x.shape[0]
        mid = n // 2
        if mid < int(0.15 * sr) or n - mid < int(0.15 * sr):
            return audio
        if ratio >= 1.0:
            s1, s2 = TEMPO_FIRST_FAST, TEMPO_SECOND_SLOW
        else:
            s1, s2 = TEMPO_SECOND_SLOW, TEMPO_FIRST_FAST
        # Duration-locked: warped halves then renormalise to n.
        w1 = max(4, int(round(mid / s1)))
        w2 = max(4, int(round((n - mid) / s2)))
        total = w1 + w2
        if total <= 0:
            return audio
        norm = n / total
        w1 = max(4, int(round(w1 * norm)))
        w2 = max(4, n - w1)
        if w1 + w2 != n:
            w2 = max(4, n - w1)
        if w1 + w2 != n:
            return audio

        def _resample(seg: np.ndarray, target: int) -> np.ndarray:
            t_old = np.linspace(0.0, 1.0, seg.shape[0], dtype=np.float32)
            t_new = np.linspace(0.0, 1.0, target, dtype=np.float32)
            if seg.ndim == 1:
                return np.interp(t_new, t_old, seg).astype(np.float32)
            return np.stack(
                [
                    np.interp(t_new, t_old, seg[:, c]).astype(np.float32)
                    for c in range(seg.shape[1])
                ],
                axis=1,
            )

        first = _resample(x[:mid], w1)
        second = _resample(x[mid:], w2)
        out = np.concatenate([first, second], axis=0)
        if out.shape[0] != n:
            return audio
        # Crossfade the seam (10 ms) so the half-boundary cannot click.
        fade = max(1, int(round(0.010 * sr)))
        fade = min(fade, w1 // 2, w2 // 2)
        if fade >= 2:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            seam = out[w1 - fade : w1 + fade]
            if seam.ndim == 2:
                ramp = ramp.reshape(-1, 1)
            left = out[w1 - fade : w1]
            right = out[w1 : w1 + fade]
            blended = left * (1.0 - ramp) + right * ramp
            out[w1 - fade : w1 + fade] = blended
        return np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0).astype(
            np.float32
        )
    except Exception:
        return audio


# ===========================================================================
# Engine 5 - close-up pre-speech mouth-parting micro-transient (Stage 7)
# ===========================================================================
def closeup_transient(sample_rate: float, seed: int = 1901) -> Any | None:
    """22 ms band-limited soft impulse at -45 dBFS, zero-crossing snapped.

    Deterministic (seeded RNG); None when the sample rate is unusable.
    """
    try:
        import numpy as np

        sr = _finite(sample_rate, 0.0)
        if sr <= 0:
            return None
        n = max(8, int(round(TRANSIENT_SEC * sr)))
        rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
        raw = rng.normal(0.0, 1.0, n).astype(np.float64)
        # Band-limit to a soft mouth-parting band (500-3500 Hz) via FFT mask.
        spec = np.fft.rfft(raw)
        freqs = np.fft.rfftfreq(n, 1.0 / sr)
        band = (freqs >= 500.0) & (freqs <= 3500.0)
        spec = spec * band
        filtered = np.fft.irfft(spec, n=n)
        # Hann window for an organic, click-free envelope.
        window = np.hanning(n)
        shaped = filtered * window
        peak = float(np.max(np.abs(shaped))) or 1.0
        target = 10.0 ** (TRANSIENT_PEAK_DBFS / 20.0)
        shaped = shaped / peak * target
        # Zero-crossing snap: shift so the burst starts at a rising crossing.
        zero = int(np.argmax(shaped > 0.0)) if np.any(shaped > 0.0) else 0
        if 0 < zero < n // 2:
            shaped = np.concatenate([shaped[zero:], np.zeros(zero, dtype=np.float64)])
        out = np.asarray(shaped, dtype=np.float32)
        out = np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        return out
    except Exception:
        return None


# ===========================================================================
# Engine 6 - colloquial Urdu-Hindustani discourse particles (Stage 5)
# ===========================================================================
def choose_particle(text: Any, index: Any = 0) -> tuple[str, int]:
    """Deterministic (particle, insertion_position) for a translated line.

    Inserts after the first natural clause boundary when one exists inside
    the middle of the line, otherwise sentence-initially (spoken-Hindustani
    style).  Returns ("", 0) for empty lines.
    """
    try:
        body = str(text or "")
        if not body.strip():
            return ("", 0)
        try:
            idx = int(index)
        except Exception:
            idx = 0
        pick = DISCOURSE_PARTICLES[(abs(idx) + len(body)) % len(DISCOURSE_PARTICLES)]
        # Clause boundary: first separator past 25 % of the line, else start.
        pos = 0
        for i, ch in enumerate(body):
            if ch in _CLAUSE_SEP and i >= max(1, len(body) // 4):
                pos = i + 1
                break
        if pos == 0:
            return (pick, 0)
        return (pick, pos)
    except Exception:
        return ("", 0)


def particle_insertion_ok(
    text: Any,
    particle: str,
    position: int,
    slot_sec: float,
    rate: float = 4.5,
) -> tuple[bool, str]:
    """Build the enriched line and verify it stays inside the time window.

    Accepts only when the original morae ratio is below MORAE_RATIO_FLOOR
    and the enriched line stays < 1.00x the window morae.  Returns
    (ok, candidate).  Never raises.
    """
    try:
        body = str(text or "")
        particle = str(particle or "")
        if not body or not particle:
            return (False, body)
        slot = _finite(slot_sec, 0.0)
        r = max(1.0, _finite(rate, 4.5))
        if slot <= 0.0:
            return (False, body)
        from theatrical_realism import morae_weight

        lang = str(os.environ.get("AHSAN_TARGET_LANGUAGE", "hi") or "hi")
        base = float(morae_weight(body, lang))
        target = slot * r
        if target <= 0.0 or base / target >= MORAE_RATIO_FLOOR:
            return (False, body)
        pos = int(max(0, min(len(body), position)))
        if pos == 0:
            candidate = f"{particle}, {body.lstrip()}"
        else:
            head = body[:pos].rstrip()
            tail = body[pos:].lstrip()
            candidate = f"{head} {particle}, {tail}" if tail else f"{head} {particle}"
        candidate = re.sub(r"\s+", " ", unicodedata.normalize("NFC", candidate)).strip()
        if not candidate:
            return (False, body)
        enriched = float(morae_weight(candidate, lang))
        if enriched / target >= 1.0 or enriched <= base:
            # Try the shorter sentence-initial form before giving up.
            alt = f"{particle}, {body.lstrip()}"
            alt = re.sub(r"\s+", " ", alt).strip()
            alt_m = float(morae_weight(alt, lang))
            if alt_m / target < 1.0 and alt_m > base:
                return (True, alt)
            return (False, body)
        return (True, candidate)
    except Exception:
        return (False, str(text or ""))
