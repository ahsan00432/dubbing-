#!/usr/bin/env python3
"""Round-9 emotion tags: ENABLE_MAYA2_EMOTION_TAGS gate, default allowlist of
exactly excited/frustrated/laughs/sighs/whispers, env override, and the
gated filter in local_tts_providers.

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

import json
import os
import subprocess
import sys


def main() -> int:
    import config

    FAILURES: list[str] = []

    def check(ok: bool, label: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            FAILURES.append(label)

    check(config.ENABLE_MAYA2_EMOTION_TAGS is True, "ENABLE_MAYA2_EMOTION_TAGS True")
    expected = ["excited", "frustrated", "laughs", "sighs", "whispers"]
    check(list(config.MAYA2_EMOTION_TAG_ALLOWLIST) == expected,
          f"allowlist == {expected}")

    # Env override in an isolated interpreter.
    env = dict(os.environ)
    env["AHSAN_MAYA2_EMOTION_TAG_ALLOWLIST"] = json.dumps(["calm", "sad"])
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]); import config; "
        "assert list(config.MAYA2_EMOTION_TAG_ALLOWLIST) == ['calm', 'sad'], "
        "config.MAYA2_EMOTION_TAG_ALLOWLIST; print('override-ok')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code, str(ENGINE)],
        capture_output=True, text=True, env=env, timeout=120,
    )
    check(proc.returncode == 0 and "override-ok" in proc.stdout,
          f"env allowlist override works ({proc.stderr.strip()[-160:]})")

    lt = (ENGINE / "local_tts_providers.py").read_text(encoding="utf-8")
    check("if ENABLE_MAYA2_EMOTION_TAGS:" in lt, "filter gated by ENABLE flag")
    check("ENABLE_MAYA2_EMOTION_TAGS, MAYA2_EMOTION_TAG_ALLOWLIST" in lt,
          "local_tts imports the gate + allowlist")

    cell = Path(__file__).resolve().parent.parent / (
        "refreshed_ahsan_dub_kaggle_cell_stage5_9_updated_IlyEfY.py"
    )
    if cell.is_file():
        src = cell.read_text(encoding="utf-8")
        check("AHSAN_ENABLE_MAYA2_EMOTION_TAGS" in src, "cell exports the gate")
        check("AHSAN_MAYA2_EMOTION_TAG_ALLOWLIST" in src, "cell exports the allowlist")

    if FAILURES:
        print(f"maya2_emotion_tags_test: {len(FAILURES)} FAILURES")
        return 1
    print("maya2_emotion_tags_test: ALL PASS")
    return 0



if __name__ == "__main__":
    sys.exit(main())
