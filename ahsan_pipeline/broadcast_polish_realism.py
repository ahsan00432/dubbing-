# BROADCAST POLISH / ACTING CONTINUITY / SUBTITLE SYNC (Round 20)
# ------------------------------------------------------------------
# Six additive engines, default-ON, never raising:
#   1. ENABLE_BACKCHANNEL_REACTIONS      (Stages 2/5/7/9)
#   2. ENABLE_FORMANT_BRIGHTNESS_GUARD   (Stages 4/6/8)
#   3. ENABLE_KINSHIP_TITLE_CONSISTENCY  (Stage 5 / theatrical_postprod)
#   4. ENABLE_PLOSIVE_POP_GUARD          (Stage 8)
#   5. ENABLE_SCENE_AMBIENCE_DISSOLVE    (Stage 9)
#   6. ENABLE_SUBTITLE_AUDIO_SYNC_GATE   (Stages 7/9 / final_srt_stage)
#
# Every public entry point is finite-safe: any failure logs through
# audio_realism.warn (or a plain print fallback) and returns a bounded
# default - callers keep the pre-Round-20 behaviour.
from __future__ import annotations

import json
import math
import os
import re
import tempfile
from pathlib import Path
from typing import Any

try:
    import numpy as np
except Exception:  # pragma: no cover - numpy is a hard pipeline dep
    np = None  # type: ignore[assignment]

try:
    import audio_realism
except Exception:  # pragma: no cover - defensive
    audio_realism = None  # type: ignore[assignment]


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


def _as_array(data: Any):
    """Return a finite float32 1-D array or None (never a NaN container)."""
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
    arr = np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    if arr.size == 0:
        return None
    return arr


def _stage_dirs() -> dict:
    try:
        from config import STAGE_DIRS as _sd

        return dict(_sd or {})
    except Exception:
        return {}


def _atomic_write_json(path: Path, payload: Any) -> bool:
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
        _warn(f"broadcast_polish atomic write failed for {path}: {type(exc).__name__}: {exc}")
        return False


# ===========================================================================
# Engine 1 - backchannel reactions (Stages 2 / 5 / 7 / 9)
# ===========================================================================
BACKCHANNEL_MAX_SLOT_SEC = 0.65
BACKCHANNEL_MAX_WORDS = 3
BACKCHANNEL_MONOLOGUE_MIN_SEC = 2.0
BACKCHANNEL_NEIGHBOUR_TOLERANCE_SEC = 0.75
BACKCHANNEL_GAIN_DB = -2.5
BACKCHANNEL_DUCK_RELEASE_MS = 90.0

# Reactive particles/acknowledgements (Hindi/Urdu transliterations as spoken).
_BACKCHANNEL_SINGLE_TOKENS = {
    "हम्म",
    "हम्म्म",
    "हूँ",
    "जी",
    "बिल्कुल",
    "क्या",
    "सच",
    "हाँ",
    "हूँ",
    "जीहाँ",
}
_BACKCHANNEL_PHRASES = (
    "ठी क है",
    "ठीक है",
    "जी हाँ",
    "जी हाँ",
    "बिल्कुल जी",
    "हम्म जी",
)


def _normalise_backchannel_text(text: Any) -> str:
    raw = str(text or "")
    raw = raw.replace("।", " ").replace("|", " ")
    raw = re.sub(r"[^\w\sऀ-ॿ؀-ۿ]", " ", raw, flags=re.UNICODE)
    return " ".join(raw.split())


def is_backchannel_text(text: Any) -> bool:
    """True for <=3-word reactive acknowledgements. Never raises."""
    try:
        norm = _normalise_backchannel_text(text)
        tokens = [t for t in norm.split() if t]
        if not tokens or len(tokens) > BACKCHANNEL_MAX_WORDS:
            return False
        if any(token in _BACKCHANNEL_SINGLE_TOKENS for token in tokens):
            return True
        compact = " ".join(tokens)
        for phrase in _BACKCHANNEL_PHRASES:
            if phrase in compact:
                return True
        return False
    except Exception:
        return False


def backchannel_gain_factor() -> float:
    """Linear factor for the -2.5 dB backchannel dialogue duck."""
    try:
        return float(10.0 ** (BACKCHANNEL_GAIN_DB / 20.0))
    except Exception:
        return 0.75


def _row_timing(row: dict) -> tuple[float, float, str, str, str]:
    try:
        start = _finite(row.get("start"), -1.0)
        end = _finite(row.get("end"), -1.0)
    except Exception:
        start, end = -1.0, -1.0
    speaker = str(row.get("speaker_id") or row.get("speaker") or "")
    addressee = str(row.get("addressed_speaker_id") or row.get("addressee") or "")
    text = str(row.get("translation") or row.get("text") or "")
    return start, end, speaker, addressee, text


def detect_backchannel_rows(rows: list, candidates: list | None = None) -> list:
    """Tag reactive micro-turns with ``backchannel_cue=True`` (in place).

    A row qualifies when its slot is <= 0.65 s, it carries <= 3 words from the
    acknowledgement lexicon, and it sits right after (or overlapping) another
    speaker's >= 2.0 s monologue. Stage-2 diarization candidates, when present,
    act as supporting evidence for the monologue side. Returns the tagged
    indices; never raises.
    """
    tagged: list = []
    try:
        if not rows:
            return tagged
        parsed: list[dict] = []
        for index, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            start, end, speaker, addressee, text = _row_timing(row)
            parsed.append(
                {
                    "pos": index,
                    "row": row,
                    "start": start,
                    "end": end,
                    "speaker": speaker,
                    "addressee": addressee,
                    "text": text,
                }
            )
        cand_starts: list[float] = []
        try:
            for cand in candidates or []:
                if isinstance(cand, dict):
                    cand_starts.append(_finite(cand.get("start"), -1.0))
        except Exception:
            cand_starts = []
        for entry in parsed:
            if entry["start"] < 0.0 or entry["end"] <= entry["start"]:
                continue
            slot = entry["end"] - entry["start"]
            if slot > BACKCHANNEL_MAX_SLOT_SEC:
                continue
            if not is_backchannel_text(entry["text"]):
                continue
            monologue_ok = False
            for other in parsed:
                if other is entry:
                    continue
                if other["start"] < 0.0 or other["end"] <= other["start"]:
                    continue
                if (other["end"] - other["start"]) < BACKCHANNEL_MONOLOGUE_MIN_SEC:
                    continue
                if other["speaker"] and entry["speaker"] and other["speaker"] == entry["speaker"]:
                    continue
                # Right after the monologue, or overlapping its tail/head.
                if other["start"] <= entry["start"] and other["end"] >= (
                    entry["start"] - BACKCHANNEL_NEIGHBOUR_TOLERANCE_SEC
                ):
                    monologue_ok = True
                    break
            if not monologue_ok and cand_starts:
                for cand_start in cand_starts:
                    if abs(cand_start - entry["start"]) <= BACKCHANNEL_NEIGHBOUR_TOLERANCE_SEC:
                        monologue_ok = True
                        break
            if monologue_ok:
                try:
                    entry["row"]["backchannel_cue"] = True
                    tagged.append(entry["row"].get("index", entry["pos"]))
                except Exception:
                    continue
    except Exception as exc:
        _warn(f"Round-20 backchannel detection skipped ({type(exc).__name__}: {exc}).")
    return tagged


def detect_backchannel_candidates(segments: list) -> list:
    """Stage-2 source-side candidates from diarization segments (timing only).

    A segment qualifies when it is short (<= 0.65 s slot budget) and follows
    another speaker's >= 2.0 s monologue with <= 0.75 s gap / overlap.
    Never raises.
    """
    out: list = []
    try:
        rows: list[dict] = []
        for seg in segments or []:
            if not isinstance(seg, dict):
                continue
            start = _finite(seg.get("start"), -1.0)
            end = _finite(seg.get("end"), -1.0)
            if start < 0.0 or end <= start:
                continue
            rows.append(
                {
                    "start": start,
                    "end": end,
                    "speaker": str(seg.get("speaker") or seg.get("speaker_id") or ""),
                }
            )
        rows.sort(key=lambda r: r["start"])
        for prev, curr in zip(rows, rows[1:]):
            prev_dur = prev["end"] - prev["start"]
            if prev_dur < BACKCHANNEL_MONOLOGUE_MIN_SEC:
                continue
            if prev["speaker"] and curr["speaker"] and prev["speaker"] == curr["speaker"]:
                continue
            gap = curr["start"] - prev["end"]
            overlaps = gap < 0.0
            if not overlaps and gap > BACKCHANNEL_NEIGHBOUR_TOLERANCE_SEC:
                continue
            curr_dur = curr["end"] - curr["start"]
            if curr_dur > BACKCHANNEL_MAX_SLOT_SEC:
                continue
            out.append(
                {
                    "start": round(curr["start"], 4),
                    "end": round(curr["end"], 4),
                    "prev_speaker": prev["speaker"],
                    "prev_duration_sec": round(prev_dur, 4),
                    "gap_sec": round(max(0.0, gap), 4),
                    "speaker": curr["speaker"],
                }
            )
    except Exception as exc:
        _warn(f"Round-20 stage2 backchannel candidates skipped ({type(exc).__name__}: {exc}).")
    return out


def load_stage2_candidates() -> list:
    """Read prepare/backchannel_candidates.json when present. Never raises."""
    try:
        path = Path(_stage_dirs().get("prepare", ".")) / "backchannel_candidates.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data = data.get("candidates") or []
            if isinstance(data, list):
                return [c for c in data if isinstance(c, dict)]
    except Exception:
        pass
    return []


def backchannel_windows_from_items(items: list) -> list:
    """Placed-time windows (start/end seconds) for tagged Stage-7 items."""
    windows: list = []
    try:
        for item in items or []:
            if not isinstance(item, dict) or not item.get("backchannel_cue"):
                continue
            start = _finite(item.get("start"), -1.0)
            end = _finite(item.get("end"), -1.0)
            if start < 0.0 or end <= start:
                continue
            windows.append(
                {
                    "index": item.get("index"),
                    "start": round(start, 4),
                    "end": round(end, 4),
                }
            )
    except Exception as exc:
        _warn(f"Round-20 backchannel window export failed ({type(exc).__name__}: {exc}).")
    return windows


def load_backchannel_windows(path: Any = None) -> list[tuple[float, float]]:
    """Load placed backchannel windows as [(start, end), ...]. Never raises."""
    try:
        if path is None:
            path = Path(_stage_dirs().get("alignment", ".")) / "backchannel_windows.json"
        path = Path(path)
        if not path.is_file():
            return []
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("windows") or []
        out: list[tuple[float, float]] = []
        for row in data or []:
            if not isinstance(row, dict):
                continue
            start = _finite(row.get("start"), -1.0)
            end = _finite(row.get("end"), -1.0)
            if start >= 0.0 and end > start:
                out.append((start, end))
        return out
    except Exception:
        return []


def apply_backchannel_dialogue_duck(
    audio: Any, sample_rate: int, windows: list, *, gain_db: float = BACKCHANNEL_GAIN_DB
):
    """Apply the -2.5 dB duck inside placed windows with 10 ms raised-cosine
    edges. Returns the (possibly new) array; never raises."""
    if np is None or not windows:
        return audio
    try:
        arr = _as_array(audio)
        if arr is None or int(sample_rate) <= 0:
            return audio
        sr = int(sample_rate)
        gain = float(10.0 ** (float(gain_db) / 20.0))
        edge = max(1, int(round(0.010 * sr)))
        env = np.ones(arr.shape[0], dtype=np.float32)
        ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
        for start, end in windows:
            i0 = max(0, int(round(_finite(start, -1.0) * sr)))
            i1 = min(arr.shape[0], int(round(_finite(end, -1.0) * sr)))
            if i1 - i0 < 2:
                continue
            window_gain = np.full(i1 - i0, gain, dtype=np.float32)
            span = min(edge, (i1 - i0) // 2)
            if span >= 1:
                window_gain[:span] = gain + (1.0 - gain) * ramp[:span]
                window_gain[-span:] = 1.0 - (1.0 - gain) * ramp[:span]
            env[i0:i1] = np.minimum(env[i0:i1], window_gain)
        out = (arr * env).astype(np.float32)
        if out.shape != np.asarray(audio).shape:
            return audio
        return np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception as exc:
        _warn(f"Round-20 backchannel dialogue duck failed ({type(exc).__name__}: {exc}).")
        return audio


# ===========================================================================
# Engine 2 - formant brightness guard (Stages 4 / 6 / 8)
# ===========================================================================
BRIGHTNESS_BAND_HIGH = (1500.0, 4000.0)
BRIGHTNESS_BAND_LOW = (100.0, 450.0)
FORMANT_SHELF_HZ = 1600.0
FORMANT_SHELF_TOLERANCE_DB = 1.5
FORMANT_SHELF_MAX_DB = 1.5


def _band_energy(spectrum: Any, freqs: Any, band: tuple[float, float]) -> float:
    try:
        mask = (freqs >= band[0]) & (freqs < band[1])
        if not bool(mask.any()):
            return 0.0
        return float(np.sum(np.abs(spectrum[mask]) ** 2))
    except Exception:
        return 0.0


def brightness_ratio_db(audio: Any, sample_rate: int) -> float | None:
    """R = E(1500-4000) / E(100-450) expressed in dB for one clip."""
    arr = _as_array(audio)
    if arr is None or int(sample_rate) <= 0:
        return None
    try:
        sr = int(sample_rate)
        if arr.shape[0] < int(0.05 * sr):
            return None
        windowed = arr[: min(arr.shape[0], sr * 30)] * np.hanning(
            min(arr.shape[0], sr * 30)
        ).astype(np.float32)
        spectrum = np.fft.rfft(windowed)
        freqs = np.fft.rfftfreq(windowed.shape[0], d=1.0 / sr)
        high = _band_energy(spectrum, freqs, BRIGHTNESS_BAND_HIGH)
        low = _band_energy(spectrum, freqs, BRIGHTNESS_BAND_LOW)
        ratio = (high + 1e-12) / (low + 1e-12)
        value = 10.0 * math.log10(max(ratio, 1e-12))
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return float(value)
    except Exception:
        return None


def measure_brightness_baseline(excerpts: Any, sample_rate: int) -> float | None:
    """Mean R_src (dB) over clean-reference excerpts for one speaker."""
    try:
        parts = []
        for excerpt in list(excerpts or [])[:8]:
            arr = _as_array(excerpt)
            if arr is not None and arr.shape[0] >= int(0.05 * max(1, int(sample_rate))):
                parts.append(arr)
        if not parts:
            return None
        joined = np.concatenate(parts, axis=0)
        value = brightness_ratio_db(joined, int(sample_rate))
        if value is None:
            return None
        return float(round(value, 3))
    except Exception as exc:
        _warn(f"Round-20 brightness baseline measure failed ({type(exc).__name__}: {exc}).")
        return None


def compute_formant_shelf_db(r_src: Any, r_tts: Any) -> float | None:
    """delta = R_src - R_tts; |delta| > 1.5 dB -> clamped high-shelf gain."""
    try:
        src = _finite(r_src, float("nan"))
        tts = _finite(r_tts, float("nan"))
        if src != src or tts != tts:
            return None
        delta = src - tts
        if abs(delta) <= FORMANT_SHELF_TOLERANCE_DB:
            return 0.0
        gain = max(-FORMANT_SHELF_MAX_DB, min(FORMANT_SHELF_MAX_DB, delta))
        return float(round(gain, 2))
    except Exception:
        return None


def apply_formant_shelf(
    audio: Any,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    gain_db: float,
    *,
    shelf_hz: float = FORMANT_SHELF_HZ,
):
    """Zero-phase high-shelf on [start, end): x + hp(x) * (10^(g/20) - 1)."""
    if np is None:
        return audio
    try:
        from scipy import signal as sp_signal

        arr = _as_array(audio)
        sr = int(sample_rate)
        if arr is None or sr <= 0 or abs(_finite(gain_db, 0.0)) < 0.05:
            return audio
        i0 = max(0, int(round(_finite(start_sec, -1.0) * sr)))
        i1 = min(arr.shape[0], int(round(_finite(end_sec, -1.0) * sr)))
        if i1 - i0 < int(0.05 * sr):
            return audio
        segment = arr[i0:i1].copy()
        sos = sp_signal.butter(2, shelf_hz, btype="highpass", fs=sr, output="sos")
        high = sp_signal.sosfiltfilt(sos, segment)
        factor = 10.0 ** (_finite(gain_db, 0.0) / 20.0) - 1.0
        shaped = segment + high.astype(np.float32) * np.float32(factor)
        edge = max(1, int(round(0.080 * sr)))
        if shaped.shape[0] >= 2 * edge:
            ramp = np.linspace(0.0, 1.0, edge, dtype=np.float32)
            shaped[:edge] = segment[:edge] * (1.0 - ramp) + shaped[:edge] * ramp
            shaped[-edge:] = segment[-edge:] * (1.0 - ramp[::-1]) + shaped[-edge:] * ramp[::-1]
        shaped = np.nan_to_num(shaped, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        out = arr.copy()
        out[i0:i1] = shaped.astype(np.float32)
        return out
    except Exception as exc:
        _warn(f"Round-20 formant shelf failed ({type(exc).__name__}: {exc}).")
        return audio


def load_brightness_baseline() -> dict:
    """Read stage-4 vocal_brightness_baseline.json {speaker: R_src_db}."""
    try:
        path = Path(_stage_dirs().get("profile", ".")) / "vocal_brightness_baseline.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): _finite(v, float("nan")) for k, v in data.items()}
    except Exception:
        pass
    return {}


def load_cloned_lines() -> dict:
    """Read stage-6 cloned_lines.json {index: bool}."""
    try:
        path = Path(_stage_dirs().get("tts", ".")) / "cloned_lines.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): bool(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def load_speaker_line_map() -> dict:
    """Read speaker_mapping.json {cue: speaker_id} (OUTPUT root layout)."""
    try:
        dirs = _stage_dirs()
        root = Path(dirs.get("alignment", ".")).parent
        path = root / "speaker_mapping.json"
        if not path.is_file():
            path = Path(dirs.get("alignment", ".")) / "speaker_mapping.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            lines = data.get("lines") if isinstance(data, dict) else None
            out: dict = {}
            for row in lines or []:
                if isinstance(row, dict):
                    out[str(row.get("cue"))] = str(row.get("speaker_id") or "")
            return out
    except Exception:
        pass
    return {}


def load_plosive_lines() -> dict:
    """Read stage-6 plosive_line_flags.json {index: bool}."""
    try:
        path = Path(_stage_dirs().get("tts", ".")) / "plosive_line_flags.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): bool(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def load_alignment_lines() -> list:
    """Read alignment_report.json lines (placed windows + cue index)."""
    try:
        path = Path(_stage_dirs().get("alignment", ".")) / "alignment_report.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            lines = data.get("lines") if isinstance(data, dict) else None
            if isinstance(lines, list):
                return [row for row in lines if isinstance(row, dict)]
    except Exception:
        pass
    return []


def formant_shelf_fragments_for_lines(
    lines: list,
    audio_path: Any,
    baseline: dict,
    cloned: dict,
    speaker_map: dict,
    sample_rate: int,
) -> list[str]:
    """Per-line time-enabled high-shelf graph fragments (unified DSP graph)."""
    frags: list[str] = []
    if np is None:
        return frags
    try:
        import soundfile as sf

        if not lines or not baseline:
            return frags
        fallback_src = None
        try:
            values = [v for v in baseline.values() if v == v]
            if values:
                fallback_src = sum(values) / len(values)
        except Exception:
            fallback_src = None
        if fallback_src is None:
            return frags
        data, sr_read = sf.read(
            str(audio_path), dtype="float32", always_2d=True
        )
        sr_file = int(sr_read) or int(sample_rate)
        mono = np.nan_to_num(
            np.asarray(data, dtype=np.float32).mean(axis=1), copy=False,
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        for row in lines[:512]:
            try:
                index = str(row.get("index"))
                if not cloned.get(index, False):
                    continue
                start = _finite(row.get("placed_start_seconds"), -1.0)
                end = _finite(row.get("placed_end_seconds"), -1.0)
                if start < 0.0 or end <= start:
                    continue
                i0 = max(0, int(round(start * sr_file)))
                i1 = min(mono.shape[0], int(round(end * sr_file)))
                if i1 - i0 < int(0.10 * sr_file):
                    continue
                r_tts = brightness_ratio_db(mono[i0:i1], sr_file)
                if r_tts is None:
                    continue
                speaker = speaker_map.get(index, "")
                r_src = baseline.get(str(speaker), float("nan"))
                if r_src != r_src:
                    r_src = fallback_src
                shelf = compute_formant_shelf_db(r_src, r_tts)
                if not shelf:
                    continue
                gen = f"between(t,{round(start, 3)},{round(end, 3)})"
                frags.append(
                    f"treble=g={round(shelf, 2)}:f={round(FORMANT_SHELF_HZ, 1)}:enable='{gen}'"
                )
            except Exception:
                continue
    except Exception as exc:
        _warn(f"Round-20 formant shelf fragments failed ({type(exc).__name__}: {exc}).")
    return frags


# ===========================================================================
# Engine 3 - kinship title consistency (Stage 5 / theatrical_postprod)
# ===========================================================================
KINSHIP_TITLE_SETS: dict[str, tuple[str, ...]] = {
    "brother": ("भाईजान", "भैया", "भाई", "दादा"),
    "sister": ("आपा", "बाजी", "दीदी", "बहन"),
    "mother": ("अम्मी", "वालिदा", "माँ", "माताश्री"),
    "father": ("अब्बू", "वालिद", "पिताजी", "बाबा"),
    "royal": ("सुल्तान", "हुज़ूर", "जहाँपनाह", "महाराज", "अमीर", "बेग", "सरदार"),
}

_kinship_cache: dict[str, Any] = {"path": None, "mtime": -1.0, "locks": {}}


def detect_kinship_title(text: Any) -> tuple[str, str] | None:
    """First (category, variant) present in the text; longest variant first."""
    try:
        raw = str(text or "")
        if not raw:
            return None
        for category, variants in KINSHIP_TITLE_SETS.items():
            for variant in sorted(variants, key=len, reverse=True):
                if variant and variant in raw:
                    return category, variant
        return None
    except Exception:
        return None


def pair_key(speaker_a: Any, speaker_b: Any) -> str:
    return f"{str(speaker_a or '?')} -> {str(speaker_b or '?')}"


def load_kinship_locks(ledger: dict | None = None) -> dict:
    """Locks dict {(speaker_a -> speaker_b): {category, title}}."""
    try:
        if isinstance(ledger, dict):
            locks = ledger.get("kinship_titles")
            if isinstance(locks, dict):
                return dict(locks)
        path = Path(_stage_dirs().get("translation", ".")) / "relationship_honorific_map.json"
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                locks = data.get("kinship_titles")
                if isinstance(locks, dict):
                    return dict(locks)
        # Episode-2+ seed from the series vault ledger.
        try:
            vault_dir = os.environ.get("AHSAN_SERIES_VAULT_DIR", "").strip()
            if vault_dir:
                vpath = Path(vault_dir) / "series_honorific_ledger.json"
                if vpath.is_file():
                    vdata = json.loads(vpath.read_text(encoding="utf-8"))
                    if isinstance(vdata, dict):
                        vlocks = vdata.get("kinship_titles")
                        if isinstance(vlocks, dict):
                            return dict(vlocks)
        except Exception:
            pass
    except Exception:
        pass
    return {}


def kinship_prompt_context(
    speaker_a: Any, speaker_b: Any, relationship_path: Any = None
) -> dict:
    """Prompt key carrying the locked kinship title for this speaker pair."""
    try:
        locks: dict = {}
        if relationship_path is not None:
            path = Path(relationship_path)
            mtime = -1.0
            try:
                mtime = path.stat().st_mtime if path.is_file() else -1.0
            except Exception:
                mtime = -1.0
            cached = _kinship_cache
            if cached.get("path") == str(path) and cached.get("mtime") == mtime:
                locks = dict(cached.get("locks") or {})
            else:
                locks = {}
                try:
                    if path.is_file():
                        data = json.loads(path.read_text(encoding="utf-8"))
                        if isinstance(data, dict) and isinstance(
                            data.get("kinship_titles"), dict
                        ):
                            locks = dict(data["kinship_titles"])
                except Exception:
                    locks = {}
                if not locks:
                    locks = load_kinship_locks()
                _kinship_cache.update({"path": str(path), "mtime": mtime, "locks": dict(locks)})
        else:
            locks = load_kinship_locks()
        entry = locks.get(pair_key(speaker_a, speaker_b))
        if isinstance(entry, dict) and entry.get("title"):
            return {
                "kinship_title_context": (
                    f"When speaker '{speaker_a}' addresses '{speaker_b}', use the "
                    f"locked kinship title '{entry.get('title')}' "
                    f"({entry.get('category', '')}) exactly; never substitute a "
                    "different sibling/parent/royal address."
                )
            }
        return {}
    except Exception:
        return {}


def enforce_kinship_consistency(rows: list, relationship_path: Any = None) -> dict:
    """Detect + lock + deterministically replace kinship variants (in place).

    First canonical form of the detected category is locked per speaker pair;
    every other variant of the same category inside that pair's rows is
    replaced with the locked form. Persists ``kinship_titles`` into the
    relationship map and the series-vault ledger. Returns
    {"locks": ..., "changed": n, "pairs": [...]}; never raises.
    """
    result: dict = {"locks": {}, "changed": 0, "pairs": []}
    try:
        if not rows:
            return result
        locks: dict = {}
        try:
            if relationship_path is not None and Path(relationship_path).is_file():
                _prior = json.loads(
                    Path(relationship_path).read_text(encoding="utf-8")
                )
                if isinstance(_prior, dict) and isinstance(
                    _prior.get("kinship_titles"), dict
                ):
                    locks = dict(_prior["kinship_titles"])
        except Exception:
            locks = {}
        if not locks:
            locks = load_kinship_locks()
        changed = 0
        touched: list[str] = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            text = str(row.get("translation") or row.get("text") or "")
            detected = detect_kinship_title(text)
            if not detected:
                continue
            category, _variant = detected
            pair = pair_key(row.get("speaker_id"), row.get("addressed_speaker_id"))
            canonical = KINSHIP_TITLE_SETS[category][0]
            entry = locks.get(pair)
            if not isinstance(entry, dict) or not entry.get("title"):
                locks[pair] = {"category": category, "title": canonical}
                entry = locks[pair]
            target = canonical if entry.get("category") == category else KINSHIP_TITLE_SETS[category][0]
            if entry.get("category") == category:
                target = str(entry.get("title") or canonical)
            new_text = text
            try:
                variants = [
                    v
                    for v in KINSHIP_TITLE_SETS[category]
                    if v and v != target
                ]
                if variants:
                    # Protect existing locked forms, then one single-pass
                    # substitution so shorter variants can never cascade
                    # inside an already-replaced longer title.
                    _ph = "\u0001"
                    _protected = text.replace(target, _ph)
                    _pattern = "|".join(
                        sorted((re.escape(v) for v in variants), key=len, reverse=True)
                    )
                    new_text = re.sub(_pattern, target, _protected).replace(_ph, target)
            except Exception:
                new_text = text
            row["kinship_title"] = target
            row["kinship_category"] = category
            if new_text != text:
                row["translation"] = new_text
                changed += 1
            if pair not in touched:
                touched.append(pair)
        result["locks"] = locks
        result["changed"] = int(changed)
        result["pairs"] = touched
        if touched and relationship_path is not None:
            path = Path(relationship_path)
            payload: dict = {}
            try:
                if path.is_file():
                    existing = json.loads(path.read_text(encoding="utf-8"))
                    if isinstance(existing, dict):
                        payload = existing
            except Exception:
                payload = {}
            payload["kinship_titles"] = locks
            _atomic_write_json(path, payload)
        if touched:
            try:
                from theatrical_postprod import update_kinship_titles as _vault_kin

                _vault_kin(locks)
            except Exception:
                # Self-contained vault fallback (atomic, never raises).
                try:
                    vault_dir = os.environ.get("AHSAN_SERIES_VAULT_DIR", "").strip()
                    if vault_dir:
                        vpath = Path(vault_dir) / "series_honorific_ledger.json"
                        vpayload: dict = {}
                        try:
                            if vpath.is_file():
                                existing = json.loads(vpath.read_text(encoding="utf-8"))
                                if isinstance(existing, dict):
                                    vpayload = existing
                        except Exception:
                            vpayload = {}
                        vpayload["kinship_titles"] = locks
                        _atomic_write_json(vpath, vpayload)
                except Exception:
                    pass
    except Exception as exc:
        _warn(f"Round-20 kinship title consistency skipped ({type(exc).__name__}: {exc}).")
    return result


# ===========================================================================
# Engine 4 - plosive pop guard (Stage 8)
# ===========================================================================
PLOSIVE_ATTACK_MS = 3.0
PLOSIVE_RELEASE_MS = 35.0
PLOSIVE_MAX_REDUCE_DB = 3.0
PLOSIVE_TRIGGER_ABOVE_DB = 8.0
PLOSIVE_FLOOR_BAND = (85.0, 155.0)

_DEVANAGARI_PLOSIVES = tuple("फभथधठढखघछझ")
_URDU_PLOSIVE_GRAPHS = ("پھ", "بھ", "تھ", "دھ", "ٹھ", "ڈھ", "کھ", "گھ")


def has_plosive_burst(text: Any) -> bool:
    """True when the text carries an aspirated Devanagari/Urdu plosive."""
    try:
        raw = str(text or "")
        if not raw:
            return False
        if any(ch in raw for ch in _DEVANAGARI_PLOSIVES):
            return True
        if any(graph in raw for graph in _URDU_PLOSIVE_GRAPHS):
            return True
        return False
    except Exception:
        return False


def plosive_burst_guard(
    audio: Any,
    sample_rate: int,
    *,
    windows: list | None = None,
    attack_ms: float = PLOSIVE_ATTACK_MS,
    release_ms: float = PLOSIVE_RELEASE_MS,
    max_reduce_db: float = PLOSIVE_MAX_REDUCE_DB,
    trigger_above_db: float = PLOSIVE_TRIGGER_ABOVE_DB,
):
    """Fast 85-155 Hz transient burst guard (never raises).

    Inside the given aspirated-line windows (or globally when windows is
    None), frames whose 85-155 Hz energy sits > trigger_above_db above the
    clip-median floor are pulled down by at most max_reduce_db with a 3 ms
    attack / 35 ms release one-pole envelope.
    """
    if np is None:
        return audio
    try:
        from scipy import signal as sp_signal

        arr = _as_array(audio)
        sr = int(sample_rate)
        if arr is None or sr <= 0 or arr.shape[0] < sr:
            return audio
        band_lo = max(10.0, float(PLOSIVE_FLOOR_BAND[0]))
        band_hi = max(band_lo + 5.0, float(PLOSIVE_FLOOR_BAND[1]))
        sos = sp_signal.butter(2, [band_lo, band_hi], btype="bandpass", fs=sr, output="sos")
        band = sp_signal.sosfilt(sos, arr)
        power = np.square(band, dtype=np.float64)
        hop = max(1, int(round(sr * 0.001)))
        frames = power[: (power.shape[0] // hop) * hop].reshape(-1, hop).mean(axis=1)
        if frames.size == 0:
            return audio
        floor_db = 10.0 * math.log10(max(float(np.median(frames)), 1e-20))
        frame_db = 10.0 * np.log10(np.maximum(frames, 1e-20))
        active = frame_db > (floor_db + float(trigger_above_db))
        # Window mask (aspirated lines only).
        if windows:
            mask = np.zeros(frames.shape[0], dtype=bool)
            for start, end in windows or []:
                i0 = max(0, int(round(_finite(start, -1.0) * sr / hop)))
                i1 = min(mask.shape[0], int(round(_finite(end, -1.0) * sr / hop)))
                if i1 > i0:
                    mask[i0:i1] = True
            active = active & mask
        target_db = np.where(active, -abs(float(max_reduce_db)), 0.0).astype(np.float64)
        attack = math.exp(-1.0 / max(1.0, float(attack_ms)))
        release = math.exp(-1.0 / max(1.0, float(release_ms)))
        state = 0.0
        gain_db = np.empty(frames.shape[0], dtype=np.float64)
        for index in range(frames.shape[0]):
            desired = target_db[index]
            coeff = attack if desired < state else release
            state = desired + (state - desired) * coeff
            gain_db[index] = state
        sample_gain = np.repeat(np.power(10.0, gain_db / 20.0), hop)
        if sample_gain.shape[0] < arr.shape[0]:
            sample_gain = np.pad(sample_gain, (0, arr.shape[0] - sample_gain.shape[0]), mode="edge")
        else:
            sample_gain = sample_gain[: arr.shape[0]]
        out = (arr * sample_gain.astype(np.float32)).astype(np.float32)
        return np.nan_to_num(out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    except Exception as exc:
        _warn(f"Round-20 plosive burst guard failed ({type(exc).__name__}: {exc}).")
        return audio


def plosive_guard_windows() -> list[tuple[float, float]]:
    """Placed windows (start, end) for lines flagged with aspirated plosives."""
    windows: list[tuple[float, float]] = []
    try:
        flags = load_plosive_lines()
        if not flags:
            return windows
        for row in load_alignment_lines():
            index = str(row.get("index"))
            if not flags.get(index, False):
                continue
            start = _finite(row.get("placed_start_seconds"), -1.0)
            end = _finite(row.get("placed_end_seconds"), -1.0)
            if start >= 0.0 and end > start:
                windows.append((start, end))
    except Exception:
        return []
    return windows


def guard_plosive_bursts_file(in_path: Any, out_path: Any = None) -> Path | None:
    """Pre-pass guard on a WAV file (ahead of the unified graph compressor).

    Returns the guarded file path, or None when nothing was applied.
    Never raises.
    """
    if np is None:
        return None
    try:
        import soundfile as sf

        windows = plosive_guard_windows()
        if not windows:
            return None
        in_path = Path(in_path)
        if not in_path.is_file():
            return None
        data, sr = sf.read(str(in_path), dtype="float32", always_2d=True)
        mono = np.nan_to_num(
            np.asarray(data, dtype=np.float32).mean(axis=1), copy=False,
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        guarded = plosive_burst_guard(mono, int(sr), windows=windows)
        if guarded is None or np.allclose(guarded, mono, atol=1e-9):
            return None
        if out_path is None:
            out_path = in_path.with_name(f"{in_path.stem}_tr20_guard{in_path.suffix or '.wav'}")
        out_path = Path(out_path)
        stacked = np.stack([guarded, guarded], axis=1) if data.ndim == 2 and data.shape[1] >= 2 else guarded
        if data.ndim == 2 and data.shape[1] >= 2 and stacked.shape[1] != data.shape[1]:
            stacked = np.repeat(guarded[:, None], data.shape[1], axis=1)
        sf.write(str(out_path), np.asarray(stacked, dtype=np.float32), int(sr), subtype="PCM_16")
        return out_path
    except Exception as exc:
        _warn(f"Round-20 plosive burst file guard failed ({type(exc).__name__}: {exc}).")
        return None


# ===========================================================================
# Engine 5 - scene ambience cross-dissolve (Stage 9)
# ===========================================================================
SCENE_DISSOLVE_MS = 120.0


def equal_power_cross_dissolve(
    bed: Any, boundary_index: int, sample_rate: int, *, ms: float = SCENE_DISSOLVE_MS
):
    """120 ms sin/cos equal-power cross-dissolve across one boundary sample.

    Scene A's tail (the ms of bed ending at the boundary) fades out on cos
    while scene B's head (the ms starting at the boundary) fades in on sin,
    written over [boundary, boundary + N) - continuous at both edges because
    the blend starts from A's last sample and ends on B's own content.
    """
    if np is None:
        return bed
    try:
        arr = _as_array(bed)
        sr = int(sample_rate)
        if arr is None or sr <= 0:
            return bed
        n = int(round(sr * (float(ms) / 1000.0)))
        if n < 8:
            return bed
        f = int(boundary_index)
        if f - n < 0 or f + n > arr.shape[0]:
            return bed
        seg_a = arr[f - n : f].astype(np.float64)
        seg_b = arr[f : f + n].astype(np.float64)
        theta = np.linspace(0.0, math.pi / 2.0, n, dtype=np.float64)
        blended = seg_a * np.cos(theta) + seg_b * np.sin(theta)
        blended = np.nan_to_num(blended, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        out = arr.copy()
        out[f : f + n] = blended.astype(np.float32)
        return out
    except Exception as exc:
        _warn(f"Round-20 equal-power cross-dissolve failed ({type(exc).__name__}: {exc}).")
        return bed


def apply_scene_cross_dissolve(bed: Any, boundaries: Any, sample_rate: int) -> int:
    """Dissolve the continuous -49 dBFS bed at every scene boundary.

    ``boundaries`` accepts load_scene_boundaries() spans (list of
    (start_sec, end_sec) tuples/dicts) or bare seconds. Returns the number of
    dissolves applied; never raises (bed untouched on failure).
    """
    applied = 0
    if np is None:
        return applied
    try:
        arr = bed
        sr = int(sample_rate)
        if arr is None or sr <= 0:
            return applied
        boundary_secs: list[float] = []
        for entry in boundaries or []:
            try:
                if isinstance(entry, dict):
                    start = _finite(entry.get("start"), -1.0)
                    end = _finite(entry.get("end"), -1.0)
                    if end > start >= 0.0:
                        boundary_secs.append(end)
                elif isinstance(entry, (list, tuple)) and len(entry) >= 2:
                    start = _finite(entry[0], -1.0)
                    end = _finite(entry[1], -1.0)
                    if end > start >= 0.0:
                        boundary_secs.append(end)
                else:
                    value = _finite(entry, -1.0)
                    if value >= 0.0:
                        boundary_secs.append(value)
            except Exception:
                continue
        for sec in sorted(set(boundary_secs)):
            index = int(round(sec * sr))
            before = arr
            arr = equal_power_cross_dissolve(arr, index, sr, ms=SCENE_DISSOLVE_MS)
            if arr is not before:
                applied += 1
        return applied
    except Exception as exc:
        _warn(f"Round-20 scene ambience dissolve skipped ({type(exc).__name__}: {exc}).")
        return applied


# ===========================================================================
# Engine 6 - subtitle / audio sync gate (Stages 7 / 9 / final_srt_stage)
# ===========================================================================
MIN_CUE_SECONDS = 0.70
CUE_GAP_SECONDS = 0.01
SYNC_GATE_WARN_DRIFT_MS = 50.0

_SRT_TIME_RE = re.compile(
    r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
)


def collect_placements(items: list) -> dict:
    """{index: {placed_start_sec, placed_end_sec}} from Stage-7 items."""
    out: dict = {}
    try:
        for item in items or []:
            if not isinstance(item, dict):
                continue
            start = _finite(item.get("start"), -1.0)
            end = _finite(item.get("end"), -1.0)
            if start < 0.0 or end <= start:
                continue
            out[str(item.get("index"))] = {
                "placed_start_sec": round(start, 4),
                "placed_end_sec": round(end, 4),
            }
    except Exception as exc:
        _warn(f"Round-20 placement collection failed ({type(exc).__name__}: {exc}).")
    return out


def load_persisted_placements(alignment_dir: Any = None) -> dict:
    """Placements from audio_realism_diagnostics.json (persisted by Stage 7)."""
    try:
        if alignment_dir is None:
            alignment_dir = _stage_dirs().get("alignment", ".")
        root = Path(alignment_dir)
        path = root.parent / "audio_realism_diagnostics.json"
        if not path.is_file():
            path = root / "audio_realism_diagnostics.json"
        if not path.is_file():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        lines = data.get("lines") if isinstance(data, dict) else None
        out: dict = {}
        for key, row in (lines or {}).items() if isinstance(lines, dict) else []:
            if not isinstance(row, dict):
                continue
            start = row.get("placed_start_sec")
            end = row.get("placed_end_sec")
            if start is None or end is None:
                continue
            out[str(row.get("index", key))] = {
                "placed_start_sec": _finite(start, -1.0),
                "placed_end_sec": _finite(end, -1.0),
            }
        return out
    except Exception:
        return {}


def parse_srt_time(stamp: str) -> float | None:
    try:
        parts = str(stamp).strip().replace(",", ".").split(":")
        if len(parts) != 3:
            return None
        hours = int(parts[0])
        minutes = int(parts[1])
        seconds = float(parts[2])
        value = hours * 3600 + minutes * 60 + seconds
        if value != value or value < 0:
            return None
        return value
    except Exception:
        return None


def format_srt_time(seconds: float) -> str:
    try:
        total = max(0.0, _finite(seconds, 0.0))
        hours = int(total // 3600)
        minutes = int((total % 3600) // 60)
        secs = total % 60
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}".replace(".", ",")
    except Exception:
        return "00:00:00,000"


def remap_srt_to_placements(
    srt_path: Any,
    placements: dict | None = None,
    *,
    min_duration_sec: float = MIN_CUE_SECONDS,
    gap_sec: float = CUE_GAP_SECONDS,
) -> dict:
    """Re-map every cue onto the exact final placements. Never raises.

    Rules: cue duration >= 0.70 s; non-overlap curr_start >= prev_end + 0.01 s;
    when placements metadata is missing (or anything fails) the original file
    timestamps are kept untouched.
    """
    report: dict = {"status": "fallback", "remapped": 0, "path": str(srt_path)}
    try:
        path = Path(srt_path)
        if not path.is_file():
            report["status"] = "missing_file"
            return report
        if placements is None:
            placements = load_persisted_placements()
        if not placements:
            report["status"] = "missing_placements"
            return report
        original = path.read_text(encoding="utf-8")
        blocks = re.split(r"\n\s*\n", original.strip())
        parsed: list[dict] = []
        for block in blocks:
            lines = [ln for ln in block.splitlines() if ln.strip() != ""]
            if len(lines) < 2:
                continue
            time_line_index = None
            match = None
            for idx, line in enumerate(lines):
                match = _SRT_TIME_RE.search(line)
                if match:
                    time_line_index = idx
                    break
            if match is None or time_line_index is None:
                continue
            start = parse_srt_time(
                f"{match.group(1)}:{match.group(2)}:{match.group(3)}.{match.group(4)}"
            )
            end = parse_srt_time(
                f"{match.group(5)}:{match.group(6)}:{match.group(7)}.{match.group(8)}"
            )
            if start is None or end is None:
                continue
            cue_id = lines[0].strip() if time_line_index > 0 else str(len(parsed) + 1)
            text = "\n".join(lines[time_line_index + 1 :])
            parsed.append({"id": cue_id, "start": start, "end": end, "text": text})
        if not parsed:
            report["status"] = "no_cues"
            return report
        remapped = 0
        prev_end: float | None = None
        for cue in parsed:
            placement = placements.get(str(cue["id"])) or placements.get(cue["id"])
            if isinstance(placement, dict):
                new_start = _finite(placement.get("placed_start_sec"), -1.0)
                new_end = _finite(placement.get("placed_end_sec"), -1.0)
            elif isinstance(placement, (list, tuple)) and len(placement) >= 2:
                new_start = _finite(placement[0], -1.0)
                new_end = _finite(placement[1], -1.0)
            else:
                new_start, new_end = -1.0, -1.0
            if new_start < 0.0 or new_end <= new_start:
                new_start, new_end = cue["start"], cue["end"]
            else:
                remapped += 1
            if prev_end is not None and new_start < prev_end + gap_sec:
                new_start = prev_end + gap_sec
            if new_end < new_start + min_duration_sec:
                new_end = new_start + min_duration_sec
            cue["start"] = new_start
            cue["end"] = new_end
            prev_end = new_end
        rendered: list[str] = []
        for number, cue in enumerate(parsed, start=1):
            rendered.append(
                f"{number}\n{format_srt_time(cue['start'])} --> {format_srt_time(cue['end'])}\n"
                f"{cue['text'].strip()}"
            )
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write("\n\n".join(rendered) + "\n")
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        report["status"] = "ok" if remapped else "kept_original_placements"
        report["remapped"] = remapped
        report["cues"] = len(parsed)
        return report
    except Exception as exc:
        _warn(f"Round-20 SRT re-map failed ({type(exc).__name__}: {exc}); original kept.")
        report["status"] = "fallback"
        return report


def subtitle_sync_gate_report(alignment_dir: Any, mix_path: Any, video_duration: Any) -> dict:
    """Stage-9 gate: persisted cue placements vs the mixed audio timeline."""
    report: dict = {"status": "skipped", "drift_ms": None, "cues": 0}
    try:
        placements = load_persisted_placements(alignment_dir)
        if not placements:
            report["status"] = "missing_placements"
            return report
        last_end = max(
            (_finite(row.get("placed_end_sec"), -1.0) for row in placements.values()),
            default=-1.0,
        )
        audio_seconds = _finite(video_duration, -1.0)
        try:
            import soundfile as sf

            mix = Path(mix_path)
            if mix.is_file():
                info = sf.info(str(mix))
                if info and info.frames > 0 and info.samplerate > 0:
                    audio_seconds = info.frames / float(info.samplerate)
        except Exception:
            pass
        if last_end < 0.0 or audio_seconds <= 0.0:
            report["status"] = "insufficient_data"
            return report
        drift_ms = (last_end - audio_seconds) * 1000.0
        status = "ok" if abs(drift_ms) <= SYNC_GATE_WARN_DRIFT_MS else "warn"
        report = {
            "status": status,
            "drift_ms": round(drift_ms, 2),
            "cues": len(placements),
            "last_cue_end_sec": round(last_end, 4),
            "audio_seconds": round(audio_seconds, 4),
            "threshold_ms": SYNC_GATE_WARN_DRIFT_MS,
        }
        if status == "warn":
            _warn(
                "Round-20 subtitle/audio sync gate: last cue vs mix drift "
                f"{drift_ms:.1f} ms exceeds {SYNC_GATE_WARN_DRIFT_MS:.0f} ms."
            )
        return report
    except Exception as exc:
        _warn(f"Round-20 subtitle/audio sync gate failed ({type(exc).__name__}: {exc}).")
        return report


__all__ = [
    # Engine 1
    "BACKCHANNEL_MAX_SLOT_SEC",
    "BACKCHANNEL_MAX_WORDS",
    "BACKCHANNEL_MONOLOGUE_MIN_SEC",
    "BACKCHANNEL_GAIN_DB",
    "BACKCHANNEL_DUCK_RELEASE_MS",
    "is_backchannel_text",
    "backchannel_gain_factor",
    "detect_backchannel_rows",
    "detect_backchannel_candidates",
    "load_stage2_candidates",
    "backchannel_windows_from_items",
    "load_backchannel_windows",
    "apply_backchannel_dialogue_duck",
    # Engine 2
    "BRIGHTNESS_BAND_HIGH",
    "BRIGHTNESS_BAND_LOW",
    "FORMANT_SHELF_HZ",
    "FORMANT_SHELF_TOLERANCE_DB",
    "FORMANT_SHELF_MAX_DB",
    "brightness_ratio_db",
    "measure_brightness_baseline",
    "compute_formant_shelf_db",
    "apply_formant_shelf",
    "load_brightness_baseline",
    "load_cloned_lines",
    "load_speaker_line_map",
    "formant_shelf_fragments_for_lines",
    # Engine 3
    "KINSHIP_TITLE_SETS",
    "detect_kinship_title",
    "pair_key",
    "load_kinship_locks",
    "kinship_prompt_context",
    "enforce_kinship_consistency",
    # Engine 4
    "PLOSIVE_ATTACK_MS",
    "PLOSIVE_RELEASE_MS",
    "PLOSIVE_MAX_REDUCE_DB",
    "PLOSIVE_TRIGGER_ABOVE_DB",
    "PLOSIVE_FLOOR_BAND",
    "has_plosive_burst",
    "plosive_burst_guard",
    "plosive_guard_windows",
    "guard_plosive_bursts_file",
    # Engine 5
    "SCENE_DISSOLVE_MS",
    "equal_power_cross_dissolve",
    "apply_scene_cross_dissolve",
    # Engine 6
    "MIN_CUE_SECONDS",
    "CUE_GAP_SECONDS",
    "SYNC_GATE_WARN_DRIFT_MS",
    "collect_placements",
    "load_persisted_placements",
    "parse_srt_time",
    "format_srt_time",
    "remap_srt_to_placements",
    "subtitle_sync_gate_report",
]
