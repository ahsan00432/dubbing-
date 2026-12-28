#!/usr/bin/env python3
"""Round-9 Stage 10 stays disabled: audio-only lipsync engine label, no
visual lip-sync launch, while ENABLE_VISUAL_DIARIZATION audio-visual
diarization remains independent and on.

Deterministic; no network, no GPU, no TTS, no ffmpeg. Exits non-zero on
failure.
"""
from __future__ import annotations

import sys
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

import re


def main() -> int:
    FAILURES: list[str] = []

    def check(ok: bool, label: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            FAILURES.append(label)

    cell = Path(__file__).resolve().parent.parent / (
        "refreshed_ahsan_dub_kaggle_cell_stage5_9_updated_IlyEfY.py"
    )
    check(cell.is_file(), "cell file present")
    src = cell.read_text(encoding="utf-8")

    m = re.search(r'LIPSYNC_ENGINE = "([^"]+)"', src)
    check(m is not None and "Audio-Only / Skip Stage 10" in m.group(1),
          f"LIPSYNC_ENGINE is audio-only (got {m.group(1) if m else None!r})")
    check("ENABLE_VISUAL_LIPSYNC" in src, "ENABLE_VISUAL_LIPSYNC present")
    m2 = re.search(r"ENABLE_VISUAL_LIPSYNC = (\w+)", src)
    check(m2 is not None and m2.group(1) == "False",
          f"ENABLE_VISUAL_LIPSYNC False (got {m2.group(1) if m2 else None!r})")
    check("AHSAN_VISUAL_DIARIZATION" in src,
          "AV diarization export present (independent of Stage 10)")

    # Stage 10 module ships but must not be launched while engine is audio-only.
    s10 = (ENGINE / "stage10_lipsync.py").read_text(encoding="utf-8")
    check(len(s10) > 1000, "stage10 module retained (not deleted)")

    if FAILURES:
        print(f"stage10_disabled_test: {len(FAILURES)} FAILURES")
        return 1
    print("stage10_disabled_test: ALL PASS")
    return 0



if __name__ == "__main__":
    sys.exit(main())
