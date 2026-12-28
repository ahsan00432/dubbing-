#!/usr/bin/env python3
"""Round-9 clone contract: VOICE_CLONING=True with the full flag set, no
VOICE_CLONING=False anywhere in the tree, Stage 3 caps/alignment, Stage 6
OmniVoice reference restore, and Maya2 clone settings wiring.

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

import ast
import re

FAILURES: list[str] = []


def check(ok: bool, label: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
    if not ok:
        FAILURES.append(label)


def main() -> int:
    import config

    check(config.VOICE_CLONING is True, "config.VOICE_CLONING is True")
    check(
        config.TTS_USES_VOICE_CLONING == config.VOICE_CLONING,
        "TTS_USES_VOICE_CLONING derives from VOICE_CLONING",
    )
    check(config.CLONE_FALLBACK_TO_NAMED_VOICE is True, "CLONE_FALLBACK_TO_NAMED_VOICE True")
    check(config.CLONE_MIN_CLEAN_SEC == 3.5, "CLONE_MIN_CLEAN_SEC == 3.5")
    check(config.CLONE_MAX_REF_CLIPS == 5, "CLONE_MAX_REF_CLIPS == 5")
    check(config.CLONE_PURITY_THRESHOLD == 12.0, "CLONE_PURITY_THRESHOLD == 12.0")
    check(config.CLONE_EMBEDDING_CONSISTENCY_MIN == 0.55, "consistency == 0.55")
    check(config.CLONE_ALIGN_REF_WITH_WHISPER is True, "CLONE_ALIGN_REF_WITH_WHISPER True")
    check(config.CLONE_MODEL_ID == "k2-fsa/OmniVoice", "CLONE_MODEL_ID OmniVoice")
    check(config.VOICE_REFERENCE_MIN_SEC == config.CLONE_MIN_CLEAN_SEC,
          "VOICE_REFERENCE_MIN_SEC aliases contract")

    banned = []
    for pth in sorted(ENGINE.glob("*.py")):
        for line_no, line in enumerate(
            pth.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            if line.strip().startswith("VOICE_CLONING = False"):
                banned.append(f"{pth.name}:{line_no}")
    check(not banned, f"no VOICE_CLONING = False line in tree (found {banned})")

    s3 = (ENGINE / "stage3_diarize.py").read_text(encoding="utf-8")
    check("CLONE_MAX_REF_CLIPS" in s3, "stage3 enforces clip cap")
    check("CLONE_ALIGN_REF_WITH_WHISPER" in s3, "stage3 word-snap gate present")
    check("CLONE_FALLBACK_TO_NAMED_VOICE" in s3, "stage3 fallback gate present")

    s6 = (ENGINE / "stage6_tts.py").read_text(encoding="utf-8")
    check("Quality-gated source-reference generation" in s6,
          "stage6 OmniVoice reference path restored")
    check("VOICE_CLONING=False is enforced" not in s6,
          "stage6 no longer claims cloning is enforced off")
    check("references and not VOICE_CLONING" in s6,
          "stage6 discards references only when cloning is off")
    check("references," in s6 and "_run_unified_tts_provider(" in s6,
          "stage6 unified runner receives references")

    lt = (ENGINE / "local_tts_providers.py").read_text(encoding="utf-8")
    check("maya2_clone_settings" in lt, "Maya2Provider records maya2_clone_settings")
    check("MAYA2_CLONE_CONDITIONING_MODE" in lt, "Maya2Provider reads conditioning mode")

    for name in ("character_discovery.py", "character_registry.py",
                 "diarization_profiling_audit.py"):
        check((ENGINE / name).is_file(), f"{name} present")

    if FAILURES:
        print(f"clone_contract_test: {len(FAILURES)} FAILURES")
        return 1
    print("clone_contract_test: ALL PASS")
    return 0



if __name__ == "__main__":
    sys.exit(main())
