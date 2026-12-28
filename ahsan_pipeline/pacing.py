"""Timing/pacing guardrails for episode-wide dialogue segments.

Pure, deterministic, stdlib-only. Compares estimated or synthesized speech
duration against the segment window and flags overruns; designed to be merged
into timing reports and episode review summaries without breaking existing
schemas (all new fields are additive).
"""
from __future__ import annotations

import math
from typing import Any

SCHEMA = "pacing_v1"

# Rough natural speech rates (syllables per second) for plausible duration estimates.
_SYLLABLE_RATE = {
    "hi": 4.6,
    "hindi": 4.6,
    "ur": 4.0,
    "urdu": 4.0,
    "en": 4.8,
}


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except Exception:
        return default


def _safe_text(value: Any) -> str:
    try:
        return "" if value is None else str(value)
    except Exception:
        return ""


def estimate_speech_seconds(text: Any, language: str = "hi") -> float:
    """Heuristic speech-duration estimate in seconds (never raises).

    Prefers the syllable estimate from llm_utils; falls back to a conservative
    word-count estimate. Always returns a non-negative finite float.
    """
    language = _safe_text(language).strip().lower() or "hi"
    try:
        from llm_utils import estimate_syllables  # type: ignore

        syllables = estimate_syllables(_safe_text(text), language)
        rate = _SYLLABLE_RATE.get(language, _SYLLABLE_RATE.get("en", 4.6))
        seconds = float(syllables) / rate
        return max(0.05, round(seconds, 3))
    except Exception:
        pass
    words = max(1, len(_safe_text(text).split()))
    return max(0.05, round(words * 0.24, 3))


def compute_timing_overrun(
    window_seconds: float,
    rendered_seconds: float | None = None,
    estimated_seconds: float | None = None,
    *,
    max_ratio: float = 1.10,
    max_seconds: float = 0.15,
) -> dict[str, Any]:
    """Compare speech duration against the segment window.

    ``rendered_seconds`` (actual) wins over ``estimated_seconds``; a missing
    value falls back to 0.0, which never produces an overrun. Returns a
    JSON-safe dict; the segment can be flagged when ``overrun`` is True.
    """
    window = _safe_float(window_seconds)
    rendered = _safe_float(rendered_seconds)
    estimated = _safe_float(estimated_seconds)
    dur = rendered if rendered > 0 else estimated
    delta = max(0.0, dur - window) if window > 0 else (dur if dur > 0 else 0.0)
    ratio = (dur / window) if window > 0 else (1.0 if dur == 0 else None)
    overrun = bool(
        dur > 0
        and (
            delta > float(max_seconds)
            or (ratio is not None and ratio > float(max_ratio))
        )
    )
    return {
        "window_seconds": round(window, 3),
        "rendered_seconds": round(rendered, 3) if rendered else None,
        "estimated_seconds": round(estimated, 3) if estimated else None,
        "delta_seconds": round(delta, 3),
        "ratio": round(ratio, 4) if ratio is not None else None,
        "timing_overrun": overrun,
        "reason": (
            f"speech runs {delta:.2f}s over the {window:.2f}s window ({ratio:.2f}x)"
            if overrun and ratio is not None
            else ""
        ),
    }


def check_segment_timing(
    start_sec: Any,
    end_sec: Any,
    *,
    rendered_seconds: float | None = None,
    estimated_seconds: float | None = None,
    text: str = "",
    language: str = "hi",
    max_ratio: float = 1.10,
    max_seconds: float = 0.15,
) -> dict[str, Any]:
    """Timing check for one transcript segment (end_sec - start_sec = window)."""
    try:
        start = _safe_float(start_sec)
        end = _safe_float(end_sec)
        window = max(0.0, end - start)
        estimated = _safe_float(estimated_seconds)
        if estimated <= 0 and text:
            estimated = estimate_speech_seconds(text, language)
        result = compute_timing_overrun(
            window,
            rendered_seconds=rendered_seconds,
            estimated_seconds=estimated if estimated > 0 else None,
            max_ratio=max_ratio,
            max_seconds=max_seconds,
        )
        result["window_seconds"] = round(window, 3)
        return result
    except Exception:
        return {
            "window_seconds": 0.0,
            "rendered_seconds": None,
            "estimated_seconds": None,
            "delta_seconds": 0.0,
            "ratio": None,
            "timing_overrun": False,
            "reason": "",
        }


def reconcile_turn_boundaries(cues: list[dict]) -> list[dict]:
    """Reconcile per-cue windows with exclusive turn boundaries.

    Overlapping turns (same entity or any) are never allowed to exceed the
    adjacent start, so an absolute overrun cannot corrupt adjacent durations.
    Returns a list of {"index", "start", "end", "exclusive_start", "exclusive_end",
    "overlap", "overlap_with"} dicts (never raises).
    """
    try:
        ordered = sorted(
            [c for c in (cues or []) if isinstance(c, dict)],
            key=lambda c: _safe_float(c.get("start", c.get("slot_start", 0.0))),
        )
        out: list[dict] = []
        prev_end = None
        for pos, cue in enumerate(ordered):
            try:
                index = int(cue.get("index", pos))
            except Exception:
                index = pos
            start = _safe_float(cue.get("start", cue.get("slot_start", 0.0)))
            end = _safe_float(cue.get("end", cue.get("slot_end", 0.0)))
            next_start = _safe_float(ordered[pos + 1].get("start", ordered[pos + 1].get("slot_start", 0.0))) if pos + 1 < len(ordered) else None
            exclusive_start = start
            exclusive_end = end
            overlap = False
            overlap_with: list[str] = []
            if prev_end is not None and start < prev_end:
                exclusive_start = prev_end
                overlap = True
                overlap_with.append("previous")
            if next_start is not None and end > next_start:
                exclusive_end = next_start
                overlap = True
                overlap_with.append("next")
            out.append({
                "index": index,
                "start": round(start, 3),
                "end": round(end, 3),
                "exclusive_start": round(exclusive_start, 3),
                "exclusive_end": round(exclusive_end, 3),
                "overlap": overlap,
                "overlap_with": overlap_with,
                "speaker_id": _safe_text(cue.get("speaker_id")),
            })
            prev_end = max(prev_end or 0.0, end)
        return out
    except Exception:
        return []


# --- Word-snapped breath-pause segmentation (studio upgrade, cycle 2 stage 2) ---


def _word_field(word: object, *keys: str) -> str:
    if not isinstance(word, dict):
        return ""
    for key in keys:
        value = word.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _word_number(word: object, key: str) -> float | None:
    if not isinstance(word, dict):
        return None
    try:
        value = float(word.get(key))
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def split_segments_at_breath_pauses(
    items: list[dict],
    *,
    min_pause_sec: float = 0.35,
    min_part_sec: float = 0.45,
) -> tuple[list[dict], int]:
    """Split merged multi-sentence segments at word-level breath pauses.

    Uses ``item["word_timestamps"]`` (Whisper word dicts with start/end and
    text). A split fires between consecutive words where the gap is
    ``>= min_pause_sec`` and BOTH resulting sub-segments span
    ``>= min_part_sec`` with non-empty text. Items without usable word
    timestamps pass through unchanged. Returns ``(new_items, split_count)``.
    Never raises; strictly deterministic.
    """
    refined: list[dict] = []
    split_count = 0
    for item in items:
        words = item.get("word_timestamps")
        if not isinstance(words, list) or len(words) < 2:
            refined.append(item)
            continue
        usable = []
        for word in words:
            start = _word_number(word, "start")
            end = _word_number(word, "end")
            text = _word_field(word, "word", "text")
            if start is None or end is None or end < start or not text:
                continue
            usable.append({"text": text, "start": start, "end": end})
        if len(usable) < 2:
            refined.append(item)
            continue
        # Candidate cut points: natural breath pauses between words.
        cuts = []
        for index in range(len(usable) - 1):
            gap = usable[index + 1]["start"] - usable[index]["end"]
            if gap < min_pause_sec:
                continue
            first_span = usable[index]["end"] - usable[0]["start"]
            second_span = usable[-1]["end"] - usable[index + 1]["start"]
            if first_span < min_part_sec or second_span < min_part_sec:
                continue
            first_text = " ".join(row["text"] for row in usable[: index + 1])
            second_text = " ".join(row["text"] for row in usable[index + 1 :])
            if not first_text.strip() or not second_text.strip():
                continue
            cuts.append(index)
        if not cuts:
            refined.append(item)
            continue
        boundaries = [-1, *cuts, len(usable) - 1]
        split_count += len(cuts)
        for part in range(len(boundaries) - 1):
            first = boundaries[part] + 1
            last = boundaries[part + 1]
            if last < first:
                continue
            part_words = usable[first : last + 1]
            child = dict(item)
            child["start"] = part_words[0]["start"]
            child["end"] = part_words[-1]["end"]
            child["text"] = " ".join(row["text"] for row in part_words)
            child["word_timestamps"] = [
                {
                    "word": row["text"],
                    "start": row["start"],
                    "end": row["end"],
                }
                for row in part_words
            ]
            child["split_from_index"] = item.get("index")
            refined.append(child)
    return refined, split_count


def tighten_segment_boundaries(
    items: list[dict],
    *,
    padding_sec: float = 0.04,
    audio_duration: float | None = None,
) -> list[dict]:
    """Snap segment edges to [first_word.start - pad, last_word.end + pad].

    Clamped to [0, audio_duration] when known; enforces strict non-overlap
    (curr.start >= prev.end) without ever producing an empty segment.
    """
    tightened: list[dict] = []
    previous_end = 0.0
    for item in items:
        words = item.get("word_timestamps")
        row = dict(item)
        if isinstance(words, list) and words:
            starts = [
                value
                for value in (
                    _word_number(word, "start") for word in words
                )
                if value is not None
            ]
            ends = [
                value
                for value in (
                    _word_number(word, "end") for word in words
                )
                if value is not None
            ]
            if starts and ends:
                row["start"] = max(0.0, min(starts) - padding_sec)
                row["end"] = max(ends) + padding_sec
        try:
            start = float(row.get("start", 0.0))
            end = float(row.get("end", start))
        except (TypeError, ValueError):
            start, end = previous_end, previous_end
        if audio_duration is not None and audio_duration > 0:
            start = min(max(0.0, start), float(audio_duration))
            end = min(max(0.0, end), float(audio_duration))
        if end <= start:
            end = start + 0.05
        if start < previous_end:
            start = previous_end
            if end <= start:
                end = start + 0.05
        row["start"] = start
        row["end"] = end
        previous_end = end
        tightened.append(row)
    return tightened


def refine_segments_with_word_timestamps(
    items: list[dict],
    audio_duration: float | None = None,
) -> tuple[list[dict], dict]:
    """Full stage-2 refinement: breath-pause split then boundary tightening.

    Returns (items, report). Renumbers ``index`` sequentially, matching the
    parse_srt contract. Report fields are additive for diagnostics.
    """
    try:
        split_items, split_count = split_segments_at_breath_pauses(items)
        refined = tighten_segment_boundaries(
            split_items, audio_duration=audio_duration
        )
        for index, row in enumerate(refined):
            row["index"] = index
        report = {
            "input_segments": len(items),
            "output_segments": len(refined),
            "breath_pause_splits": split_count,
            "status": "ok",
        }
        return refined, report
    except Exception as exc:
        return list(items), {
            "input_segments": len(items),
            "output_segments": len(items),
            "breath_pause_splits": 0,
            "status": f"fallback:{type(exc).__name__}",
        }
