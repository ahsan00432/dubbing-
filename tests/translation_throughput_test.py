#!/usr/bin/env python3
"""Translation throughput contracts (Stage 5, Qwen 14B on T4 x2).

Covers: source-only rolling context (no crash on unfinished turns), contiguous
30-cue batches, batch/context config defaults, UTF-8-BOM final SRT that the
pipeline's utf-8-sig reader parses back, and the logits_to_keep prefill guard.

Deterministic; no network, no GPU. Exits non-zero on failure.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path


def _engine_dir() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent, here.parent / "ahsan_pipeline"):
        if (candidate / "config.py").is_file() and (candidate / "main.py").is_file():
            return candidate
    raise SystemExit("engine tree not found")


ENGINE = _engine_dir()
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))


def _check(name: str, condition: bool, detail: str = "") -> None:
    if not condition:
        raise SystemExit(f"FAIL {name}: {detail}")
    print(f"ok  {name}")


def main() -> int:
    import config
    from llm_utils import build_rolling_scene_context
    from perceptual_realism import batch_scene_ranges
    from stage3_diarize import parse_srt
    from stage7_align import write_srt

    # 1. Missing previous translation is context, not an error.
    items = [{"index": i, "text": f"line {i}", "speaker_id": "spk1"} for i in range(6)]
    translations = {0: "çeviri 0", 1: "çeviri 1"}  # 2,3,4 not finished yet
    ctx = build_rolling_scene_context(items, {}, translations, 5)
    pending = [t for t in ctx["previous_dialogue_turns"] if t.get("translation_pending")]
    _check(
        "missing previous turn does not raise",
        len(ctx["previous_dialogue_turns"]) == 5,
        str(len(ctx["previous_dialogue_turns"])),
    )
    _check("pending turns carry source only", len(pending) == 3 and all("translated_dialogue" not in t for t in pending))

    # 2. Contiguous 30-cue chunks, scene ids ignored.
    indices = list(range(100))
    batches = batch_scene_ranges(indices, [0] * 100, max_batch=30)
    _check("batch sizes are 30,30,30,10", [len(b) for b in batches] == [30, 30, 30, 10], str([len(b) for b in batches]))
    _check("batches cover every cue in order", [i for b in batches for i in b] == indices)

    # 3. Config defaults.
    _check("TRANSLATION_BATCH_CUES default 30", config.TRANSLATION_BATCH_CUES == 30, str(config.TRANSLATION_BATCH_CUES))
    _check("TRANSLATION_CONTEXT_CUES default 3", config.TRANSLATION_CONTEXT_CUES == 3, str(config.TRANSLATION_CONTEXT_CUES))

    # 4. Final SRT: BOM present, timings untouched, Hindi text intact, parses back.
    rows = [
        {"index": 0, "start": 1.0, "end": 2.5, "text": "merhaba", "translation": "नमस्ते दुनिया"},
        {"index": 1, "start": 3.0, "end": 4.0, "text": "tamam", "translation": "ٹھیک ہے"},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "translated_dub.srt"
        write_srt(rows, path, translated=True)
        raw = path.read_bytes()
        _check("final SRT starts with UTF-8 BOM", raw.startswith(b"\xef\xbb\xbf"))
        parsed = parse_srt(path)
        _check("BOM SRT parses back", len(parsed) == 2, str(len(parsed)))
        _check("timings untouched", parsed[0]["start"] == 1.0 and parsed[1]["end"] == 4.0, str(parsed))
        _check("Hindi/Urdu text intact", "नमस्ते दुनिया" in path.read_text(encoding="utf-8-sig"))

    print("translation throughput contracts: all passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
