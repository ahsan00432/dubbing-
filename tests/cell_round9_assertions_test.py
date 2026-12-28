#!/usr/bin/env python3
"""Mandatory Round-9 self-audit assertions 1-5: VOICE_CLONING ban, hybrid
translation pins, AV diarization flags, jVf7BD layer items, and payload
zip >= 46 names with 100% ast/compile. (Assertion 6 = the full test suite
running with 0 failures, enforced by the runner.)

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
import io
import sys
import tokenize
import zipfile
from pathlib import Path


def main() -> int:
    workspace = Path(__file__).resolve().parent.parent
    cell_path = workspace / "kaggle_cell_maya2_full.py"
    FAILURES: list[str] = []

    def check(ok: bool, label: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            FAILURES.append(label)

    check(cell_path.is_file(), "cell file exists")
    cell_code = cell_path.read_text(encoding="utf-8")

    # Assertion 1: cloning on, no False line anywhere.
    check("VOICE_CLONING = True" in cell_code, "A1: VOICE_CLONING = True present")
    check("VOICE_CLONING = False" not in cell_code, "A1: no VOICE_CLONING = False")
    banned = []
    for pth in sorted((workspace / "ahsan_pipeline").glob("*.py")):
        for line_no, line in enumerate(
            pth.read_text(encoding="utf-8", errors="replace").splitlines(), 1
        ):
            if line.strip().startswith("VOICE_CLONING = False"):
                banned.append(f"{pth.name}:{line_no}")
    check(not banned, f"A1: no VOICE_CLONING = False line in tree (found {banned})")
    tree_text = "\n".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in sorted((workspace / "ahsan_pipeline").glob("*.py"))
    )

    # Assertion 2: hybrid translation pins.
    check("Qwen/Qwen3-14B" in cell_code, "A2: Qwen/Qwen3-14B present")
    check("TRANSLATION_BACKEND = \"hybrid\"" in cell_code, "A2: hybrid backend pinned")

    # Assertion 3: AV diarization flags.
    check("ENABLE_AV_DIARIZATION_MERGE = True" in cell_code, "A3: AV merge True")
    check("ENABLE_NONVERBAL_VOCAL_PASSTHROUGH = True" in cell_code,
          "A3: nonverbal passthrough True")

    # Assertion 4: jVf7BD layer items.
    check("DUCK_LOOKAHEAD_MS = 0.0" in cell_code, "A4: DUCK_LOOKAHEAD_MS = 0.0")
    check("OVERRUN_LADDER = True" in cell_code, "A4: OVERRUN_LADDER = True")
    check("_post_encode_tp_check" in cell_code, "A4: _post_encode_tp_check present")
    check("_assert_stage6_preflight" in cell_code, "A4: _assert_stage6_preflight present")

    # Assertion 5a: payload zip >= 46 names.
    sys.path.insert(0, str(workspace))
    import build_kaggle_cell as bk

    zip_bytes = bk.read_payload(cell_path)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        names = [info.filename for info in archive.infolist()]
    check(len(names) >= 46, f"A5: payload has >=46 names (got {len(names)})")
    check("tests/studio_upgrade_smoke.py" in names, "A5: studio smoke in payload")
    check("character_discovery.py" in names, "A5: character_discovery in payload")
    check("character_registry.py" in names, "A5: character_registry in payload")
    check("diarization_profiling_audit.py" in names,
          "A5: diarization_profiling_audit in payload")

    # Assertion 5b: 100% ast/compile of payload files (PEP-701-safe tokenizer).
    failures = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        for name in names:
            data = archive.read(name)
            try:
                text = data.decode("utf-8")
                ast.parse(text, filename=name)
                if name.endswith(".py"):
                    compile(text, name, "exec")
            except SyntaxError as exc:
                failures.append(f"{name}: {exc}")
    check(not failures, f"A5: ast+compile 100% ({len(names)} files)"
          + ("" if not failures else f" -> {failures[:3]}"))

    # Assertion 5c: outer cell itself parses (ast) and tokenizes.
    try:
        ast.parse(cell_code.replace("\r\n", "\n"), filename=str(cell_path))
        cell_ok = True
    except SyntaxError:
        cell_ok = False
    check(cell_ok, "A5: outer cell ast.parse OK")
    try:
        list(tokenize.generate_tokens(io.StringIO(cell_code).readline))
        tok_ok = True
    except Exception:
        tok_ok = False
    check(tok_ok, "A5: outer cell tokenize OK")

    if FAILURES:
        print(f"cell_round9_assertions_test: {len(FAILURES)} FAILURES")
        return 1
    print("cell_round9_assertions_test: ALL PASS")
    return 0



if __name__ == "__main__":
    sys.exit(main())
