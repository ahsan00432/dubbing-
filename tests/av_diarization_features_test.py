#!/usr/bin/env python3
"""Round-9 audio-visual diarization features: video/joint merge/profiling audit
flags, nonverbal vocal passthrough, and functional checks of the three new
modules (discovery, registry, profiling audit).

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
import tempfile


def main() -> int:
    import config

    FAILURES: list[str] = []

    def check(ok: bool, label: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            FAILURES.append(label)

    check(config.ENABLE_VIDEO_DIARIZATION is True, "ENABLE_VIDEO_DIARIZATION True")
    check(config.ENABLE_AV_DIARIZATION_MERGE is True, "ENABLE_AV_DIARIZATION_MERGE True")
    check(config.ENABLE_DIARIZATION_PROFILING_AUDIT is True, "profiling audit True")
    check(config.ENABLE_NONVERBAL_VOCAL_PASSTHROUGH is True, "nonverbal passthrough True")

    main_src = (ENGINE / "main.py").read_text(encoding="utf-8")
    check("character_registry" in main_src, "main writes character registry")
    check("diarization_profiling_audit" in main_src, "main writes profiling audit")
    check("save_registry(" in main_src, "main calls save_registry")
    check("write_audit(" in main_src, "main calls write_audit")

    import character_discovery as cd
    import character_registry as cr
    import diarization_profiling_audit as dpa

    items = [
        {"speaker_id": "spk1", "start": 0.0, "end": 2.0, "translation": "नमस्ते"},
        {"speaker_id": "spk2", "start": 2.5, "end": 4.0, "translation": ""},
        {"speaker_id": "spk2", "start": 4.2, "end": 4.6, "segment_emotion": "laughs"},
        {"speaker_id": "spk9", "start": 9.0, "end": 9.4, "translation": ""},
    ]
    segs = [
        {"speaker": "spk1", "start": 0.0, "end": 2.0},
        {"speaker": "spk2", "start": 2.5, "end": 4.6},
    ]
    found = cd.discover_characters(
        items=items, segments=segs,
        profiles={"spk1": {"voice_identity": "ep1"}},
        references={"spk1": {"audio": "x.wav"}},
    )
    by_id = {row["character_id"]: row for row in found}
    check(by_id.get("spk1", {}).get("status") == "discovered", "spk1 discovered")
    check(by_id.get("spk2", {}).get("status") == "discovered",
          "spk2 discovered via nonverbal cue")
    check(by_id.get("spk9", {}).get("status") == "low_confidence",
          "spk9 stays low-confidence (no diarization)")
    check(cd.discover_characters() == [], "discovery never raises on empty input")
    merged = cd.merge_with_registry({}, found)
    check("spk1" in merged.get("characters", {}), "merge_with_registry keeps entries")

    with tempfile.TemporaryDirectory() as td:
        reg_path = Path(td) / "character_registry.json"
        reg = cr.save_registry({"spk1": {"voice_identity": "ep1", "canonical_name": "H"}},
                               reg_path, items=items)
        check(reg_path.is_file(), "registry file written")
        loaded = cr.load_registry(reg_path)
        check(loaded["characters"]["spk1"]["line_count"] == 1, "registry line stats")
        check(cr.load_registry(Path(td) / "missing.json") == {}, "missing registry -> {}")
        check(cr.register_speaker(reg, "spk3", "X")["characters"]["spk3"]["character_id"] == "X",
              "register_speaker helper")

        audit_path = Path(td) / "diarization_profiling_audit.json"
        audit = dpa.write_audit(items, audit_path,
                                visual_diag={"status": "ok", "segments": 2},
                                joint_diag=None)
        check(audit_path.is_file(), "audit file written")
        loaded_audit = json.loads(audit_path.read_text(encoding="utf-8"))
        check(loaded_audit["line_count"] == 4, "audit line count")
        check(loaded_audit["per_speaker"]["spk1"]["line_count"] == 1, "audit per-speaker")
        check(loaded_audit["visual_diagram"]["status"] == "ok", "visual diag summary")
        check(dpa.write_audit(None, Path(td) / "empty.json")["line_count"] == 0,
              "audit never raises on None")

    if FAILURES:
        print(f"av_diarization_features_test: {len(FAILURES)} FAILURES")
        return 1
    print("av_diarization_features_test: ALL PASS")
    return 0



if __name__ == "__main__":
    sys.exit(main())
