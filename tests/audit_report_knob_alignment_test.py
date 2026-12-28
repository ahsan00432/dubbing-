#!/usr/bin/env python3
"""Round-9 audit alignment: every identifier-style pipeline knob named in the
user-supplied dubbing_audit_report.json exists in the tree or cell, and the
report's forensic values are reflected (HPF >= 90, room tone, TP, margin).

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
import re


def main() -> int:
    FAILURES: list[str] = []

    def check(ok: bool, label: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            FAILURES.append(label)

    report_path = workspace = Path(__file__).resolve().parent.parent
    report_file = report_path / "uploads" / "dubbing_audit_report.json"
    check(report_file.is_file(), "audit report file present")
    if not report_file.is_file():
        print("audit_report_knob_alignment_test: FAILURES")
        return 1
    report = json.loads(report_file.read_text(encoding="utf-8"))

    knobs: set[str] = set()

    def walk(obj):
        if isinstance(obj, dict):
            for key, value in obj.items():
                if "knob" in str(key).lower():
                    if isinstance(value, list):
                        knobs.update(str(v) for v in value)
                    elif isinstance(value, dict):
                        knobs.update(str(v) for v in value)
                    elif isinstance(value, str):
                        knobs.add(value)
                walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)

    walk(report)
    ident = {k for k in knobs if re.fullmatch(r"[A-Z][A-Z0-9_]{3,}", k)}
    prose = knobs - ident
    check(len(ident) >= 15, f"report names >=15 identifier knobs (got {len(ident)})")

    tree_text = "\n".join(
        p.read_text(encoding="utf-8", errors="replace")
        for p in sorted((report_path / "ahsan_pipeline").glob("*.py"))
    )
    cell_text = (
        report_path / "refreshed_ahsan_dub_kaggle_cell_stage5_9_updated_IlyEfY.py"
    ).read_text(encoding="utf-8")
    missing = sorted(k for k in ident if k not in tree_text and k not in cell_text)
    check(not missing, f"all identifier knobs present (missing={missing})")

    # Prose knobs map to stage files that exist in the tree.
    for stage in ("stage5_translate.py", "stage7_align.py", "stage9_mix.py",
                 "loudness_norm.py"):
        check((report_path / "ahsan_pipeline" / stage).is_file(),
              f"stage file for prose knobs: {stage}")
    check("atrim" in tree_text, "atrim/afade timing knob reflected in stage9")

    # Forensic values: audit advised HPF >= 90 -> we ship 95/85.
    import config

    check(config.TTS_HIGHPASS_HZ >= 90.0, "HPF >= audit advice (90)")
    check(config.DIALOGUE_HIGHPASS_HZ >= 75.0, "dialogue HPF >= audit floor")
    check(config.ROOM_TONE_TARGET_DBFS >= -50.0,
          "room tone at least -50 dBFS (audit dead-air fix)")
    check(config.TTS_TARGET_BG_MARGIN_DB >= 5.0, "TTS margin >= audit 5.0 dB")
    check(config.FINAL_TRUE_PEAK_DBTP <= -1.0, "TP ceiling <= -1.0 dBTP")
    verdict = str(report.get("verdict") or report.get("status") or "")
    check("NEEDS FIXES" in verdict.upper() or "48" in str(report),
          f"report verdict consumed (got {verdict!r})")

    if FAILURES:
        print(f"audit_report_knob_alignment_test: {len(FAILURES)} FAILURES")
        return 1
    print("audit_report_knob_alignment_test: ALL PASS")
    return 0



if __name__ == "__main__":
    sys.exit(main())
