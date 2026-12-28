#!/usr/bin/env python3
"""Round-9 clone fallback semantics: named-voice fallback gates in Stage 3/6,
honest sooktam2 messaging (no VOICE_CLONING=False claims), and the
_local_tts_clone_supported / _local_tts_reference implementations.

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


def main() -> int:
    import config

    FAILURES: list[str] = []

    def check(ok: bool, label: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            FAILURES.append(label)

    check(config.CLONE_FALLBACK_TO_NAMED_VOICE is True, "fallback flag True")

    s6 = (ENGINE / "stage6_tts.py").read_text(encoding="utf-8")
    check(s6.count("CLONE_FALLBACK_TO_NAMED_VOICE") >= 3,
          f"stage6 fallback gates present ({s6.count('CLONE_FALLBACK_TO_NAMED_VOICE')})")
    check("using named-voice instruct path" in s6,
          "OmniVoice falls back to named-voice instruct path")
    check("VOICE_CLONING=False" not in s6, "stage6 free of VOICE_CLONING=False claims")

    # _local_tts_clone_supported must derive from VOICE_CLONING (not hard False).
    tree = ast.parse(s6.replace("\r\n", "\n"))
    fn = next(
        (n for n in ast.walk(tree)
         if isinstance(n, ast.FunctionDef) and n.name == "_local_tts_clone_supported"),
        None,
    )
    check(fn is not None, "_local_tts_clone_supported exists")
    if fn is not None:
        src_fn = ast.get_source_segment(s6.replace("\r\n", "\n"), fn) or ""
        check("return False" not in src_fn, "clone-supported no longer hard-False")
        check("VOICE_CLONING" in src_fn, "clone-supported derives from VOICE_CLONING")
    fn2 = next(
        (n for n in ast.walk(tree)
         if isinstance(n, ast.FunctionDef) and n.name == "_local_tts_reference"),
        None,
    )
    if fn2 is not None:
        src_fn2 = ast.get_source_segment(s6.replace("\r\n", "\n"), fn2) or ""
        check("del item, references, stage_dir" not in src_fn2,
              "_local_tts_reference no longer discards inputs")
        check("references.get" in src_fn2, "_local_tts_reference looks up speaker ref")

    s3 = (ENGINE / "stage3_diarize.py").read_text(encoding="utf-8")
    check('if not CLONE_FALLBACK_TO_NAMED_VOICE:' in s3,
          "stage3 raises only when fallback disabled")

    for name, needle in (
        ("config.py", "'sooktam2' is disabled"),
        ("local_tts_providers.py", "quality-gated cloning path in this build"),
    ):
        src = (ENGINE / name).read_text(encoding="utf-8")
        check(needle in src, f"{name} honest sooktam2 messaging")
        check("Sooktam2 is disabled under VOICE_CLONING=False" not in src
              and "'sooktam2' is disabled under VOICE_CLONING=False" not in src,
              f"{name} free of sooktam2 VOICE_CLONING=False claim")

    cell = Path(__file__).resolve().parent.parent / (
        "refreshed_ahsan_dub_kaggle_cell_stage5_9_updated_IlyEfY.py"
    )
    if cell.is_file():
        src = cell.read_text(encoding="utf-8")
        check('if TTS_PROVIDER == "sooktam2" and not VOICE_CLONING:' in src,
              "cell sooktam2 gate is `and not VOICE_CLONING` (Round-10)")
        check("Sooktam2 is disabled while VOICE_CLONING is off" in src,
              "cell sooktam2 guard honest under cloning-off")
        check("VOICE_CLONING = False" not in src, "cell free of VOICE_CLONING = False")

    if FAILURES:
        print(f"clone_fallback_test: {len(FAILURES)} FAILURES")
        return 1
    print("clone_fallback_test: ALL PASS")
    return 0



if __name__ == "__main__":
    sys.exit(main())
