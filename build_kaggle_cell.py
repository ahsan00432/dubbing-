#!/usr/bin/env python3
"""Rebuild kaggle_cell_maya2_full.py from the authoritative tree.

The Kaggle cell is a single self-contained script: it embeds the pipeline tree as
a base64-encoded ZIP inside a triple-quoted payload string. This script:
  1. Assembles a fresh ZIP from the current tree (fixed timestamps -> deterministic)
  2. Replaces the payload block in the cell file (AST-verified)
  3. Verifies the rebuilt payload: every file matches the tree byte-for-byte

Run:  python3 build_kaggle_cell.py [--check]
  --check   verify without rewriting the cell
"""
from __future__ import annotations

import argparse
import base64
import ast
import hashlib
import io
import re
import sys
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
CELL = _ROOT / "kaggle_cell_maya2_full.py"
# fetch_and_run_kaggle.py runs this copy, so it must always mirror CELL.
CELL_LATEST = _ROOT / "kaggle_cell_latest.py"
TREE = _ROOT / "ahsan_pipeline"
TESTS = _ROOT / "tests"
ZIP_DATE_TIME = (2026, 12, 15, 0, 0, 0)  # deterministic zip entry date

# Files shipped to Kaggle, in payload order. The order is part of the contract:
# dubbing_logic_engine.py must sit next to main.py (imported by it), the new
# visual_diarization.py ships next to main.py as well (imported by it), and the
# smoke tests ship as tests/*.py for auditability.
MODULES = [
    "audio_quality_checks.py",
    "audio_realism.py",
    "config.py",
    "final_srt_stage.py",
    "llm_utils.py",
    "local_tts_providers.py",
    "main.py",
    "pipeline_ui.py",
    "pre_tts_cleanup.py",
    "stage10_lipsync.py",
    "stage1_separate.py",
    "stage2_prepare.py",
    "stage3_diarize.py",
    "stage4_profile.py",
    "stage5_translate.py",
    "stage6_tts.py",
    "stage7_align.py",
    "stage8_restore.py",
    "stage9_mix.py",
    "acoustic_mastery.py",
    "perceptual_realism.py",
    "theatrical_postprod.py",
    "theatrical_realism.py",
    "utils_gpu.py",
    "voice_profiles.py",
    "dubbing_logic_engine.py",
    "visual_diarization.py",
    "episode_diarization.py",
    "frozen_voice_map.py",
    "text_normalizer.py",
    "pacing.py",
    "loudness_norm.py",
    "episode_summary.py",
    "character_discovery.py",
    "character_registry.py",
    "diarization_profiling_audit.py",
    "stage2_9_theatrical_plus.py",
    "stage2_9_cinematic_finish.py",
    "stage2_9_actor_realism.py",
    "runtime_stability_plus.py",
    "dialogue_acting_realism.py",
    "broadcast_polish_realism.py",
    "deep_research_realism.py",
]
EXTRA_FILES = [
    ("tests/logic_engine_smoke.py", TESTS / "logic_engine_smoke.py"),
    ("tests/visual_diarization_smoke.py", TESTS / "visual_diarization_smoke.py"),
    ("tests/episode_diarization_smoke.py", TESTS / "episode_diarization_smoke.py"),
    ("tests/episode_assurance_smoke.py", TESTS / "episode_assurance_smoke.py"),
    ("tests/studio_upgrade_smoke.py", TESTS / "studio_upgrade_smoke.py"),
    ("tests/clone_contract_test.py", TESTS / "clone_contract_test.py"),
    ("tests/hybrid_translation_test.py", TESTS / "hybrid_translation_test.py"),
    ("tests/av_diarization_features_test.py", TESTS / "av_diarization_features_test.py"),
    ("tests/audit_fixes_test.py", TESTS / "audit_fixes_test.py"),
    ("tests/clone_fallback_test.py", TESTS / "clone_fallback_test.py"),
    ("tests/maya2_emotion_tags_test.py", TESTS / "maya2_emotion_tags_test.py"),
    ("tests/stage10_disabled_test.py", TESTS / "stage10_disabled_test.py"),
    ("tests/cell_round9_assertions_test.py", TESTS / "cell_round9_assertions_test.py"),
    ("tests/audit_report_knob_alignment_test.py", TESTS / "audit_report_knob_alignment_test.py"),
    ("tests/memory_hardening_test.py", TESTS / "memory_hardening_test.py"),
    ("tests/theatrical_realism_test.py", TESTS / "theatrical_realism_test.py"),
    ("tests/theatrical_postprod_test.py", TESTS / "theatrical_postprod_test.py"),
    ("tests/perceptual_realism_test.py", TESTS / "perceptual_realism_test.py"),
    ("tests/acoustic_mastery_test.py", TESTS / "acoustic_mastery_test.py"),
    ("tests/zero_bug_regression_test.py", TESTS / "zero_bug_regression_test.py"),
    ("tests/stage2_9_theatrical_plus_test.py", TESTS / "stage2_9_theatrical_plus_test.py"),
    ("tests/stage2_9_cinematic_finish_test.py", TESTS / "stage2_9_cinematic_finish_test.py"),
    ("tests/stage2_9_actor_realism_test.py", TESTS / "stage2_9_actor_realism_test.py"),
    ("tests/runtime_stability_plus_test.py", TESTS / "runtime_stability_plus_test.py"),
    ("tests/dialogue_acting_realism_test.py", TESTS / "dialogue_acting_realism_test.py"),
    ("tests/broadcast_polish_realism_test.py", TESTS / "broadcast_polish_realism_test.py"),
    ("tests/deep_research_realism_test.py", TESTS / "deep_research_realism_test.py"),
]


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_payload() -> tuple[bytes, list[dict]]:
    entries: list[tuple[str, bytes]] = []
    for name in MODULES:
        path = TREE / name
        if not path.is_file():
            raise FileNotFoundError(f"Missing tree module: {path}")
        data = path.read_bytes()
        ast.parse(data.decode("utf-8"), filename=name)  # syntax gate
        entries.append((name, data))
    for arcname, path in EXTRA_FILES:
        if not path.is_file():
            raise FileNotFoundError(f"Missing file: {path}")
        data = path.read_bytes()
        ast.parse(data.decode("utf-8"), filename=arcname)
        entries.append((arcname, data))
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for arcname, data in entries:
            info = zipfile.ZipInfo(arcname, date_time=ZIP_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            archive.writestr(info, data)
    return buf.getvalue(), entries


def splice_payload(cell_path: Path, zip_bytes: bytes) -> None:
    src = cell_path.read_text(encoding="utf-8")
    m = re.search(r'payload = \(\s*"""[^"]*"""\s*\)', src, flags=re.DOTALL)
    if not m:
        raise RuntimeError("Could not find payload block in cell file")
    encoded = base64.b64encode(zip_bytes).decode("ascii")
    indented_lines = ["    " + encoded[i:i + 76] for i in range(0, len(encoded), 76)]
    new_block = 'payload = (\n    """\n' + "\n".join(indented_lines) + '\n    """\n)'
    src = src[: m.start()] + new_block + src[m.end():]
    ast.parse(src, filename=str(cell_path))  # syntax gate (top-level await: ast.parse, not compile)
    cell_path.write_text(src, encoding="utf-8")


def read_payload(cell_path: Path) -> bytes:
    src = cell_path.read_text(encoding="utf-8")
    m = re.search(r'payload = \(\s*"""([^"]*)"""\s*\)', src, flags=re.DOTALL)
    if not m:
        raise RuntimeError("Could not find payload block in cell file")
    payload_text = "".join(line.strip() for line in m.group(1).splitlines() if line.strip())
    return base64.b64decode(payload_text)


def verify_payload(cell_path: Path) -> list[dict]:
    zip_bytes = read_payload(cell_path)
    tree_entries: dict[str, Path] = {name: TREE / name for name in MODULES}
    for arcname, path in EXTRA_FILES:
        tree_entries[arcname] = path
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        names = sorted(info.filename for info in archive.infolist())
        expected = sorted(tree_entries)
        if names != expected:
            raise RuntimeError(f"Payload content mismatch: missing={set(expected)-set(names)} extra={set(names)-set(expected)}")
        results = []
        for name in expected:
            payload_sha = hashlib.sha256(archive.read(name)).hexdigest()
            tree_sha = _sha256_file(tree_entries[name])
            results.append({
                "file": name,
                "payload_sha256": payload_sha,
                "tree_sha256": tree_sha,
                "match": payload_sha == tree_sha,
            })
        return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Rebuild/verify the Kaggle cell payload")
    parser.add_argument("--check", action="store_true", help="Verify without rewriting the cell")
    args = parser.parse_args()

    old_sha = hashlib.sha256(CELL.read_bytes()).hexdigest()
    old_size = CELL.stat().st_size
    print(f"old payload file: {CELL}  size={old_size} sha256={old_sha}")

    if not args.check:
        zip_bytes, entries = build_payload()
        splice_payload(CELL, zip_bytes)
        print(f"payload rebuilt: {len(entries)} files, zip={len(zip_bytes)} bytes")

    if not args.check:
        import shutil

        shutil.copyfile(CELL, CELL_LATEST)
        print(f"mirrored to {CELL_LATEST.name}")
    results = verify_payload(CELL)
    if CELL_LATEST.read_bytes() != CELL.read_bytes():
        print("ERROR: kaggle_cell_latest.py differs from kaggle_cell_maya2_full.py", file=sys.stderr)
        return 1
    mismatch = [r for r in results if not r["match"]]
    for r in results:
        print(f"  {'OK ' if r['match'] else 'MISMATCH'} {r['file']}  ({r['payload_sha256'][:16]})")
    if mismatch:
        print("ERROR: payload does not match tree", file=sys.stderr)
        return 1

    new_sha = hashlib.sha256(CELL.read_bytes()).hexdigest()
    new_size = CELL.stat().st_size
    ast.parse(CELL.read_text(encoding="utf-8"), filename=str(CELL))
    print(f"new payload: size={new_size} sha256={new_sha}")
    print("VERIFY OK: every file in the payload matches the authoritative tree")
    return 0


if __name__ == "__main__":
    sys.exit(main())
