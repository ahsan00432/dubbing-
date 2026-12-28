#!/usr/bin/env python3
"""Golden-logic regression harness (CPU-only, deterministic).

Plays the role of a golden-episode check for everything that can be
verified without a GPU: scholar translation fidelity on a fixed
Turkish fixture, frozen voice distinctness/continuity, the production
quality gate thresholds, effective-config secret masking, and the
runtime-budget helper.  The full GPU golden episode (recorded clip ->
metrics) remains a manual Kaggle step documented in PRODUCTION.md.

Runs both under pytest (test_golden_episode_logic) and directly.
Exits non-zero on any failure when run as a script.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ahsan_pipeline"))

FIXTURE_SRT = (
    "1\n00:00:00,000 --> 00:00:02,500\nAhmed'i gördüm, Sultan Melikşah üç gün sonra İsfahan'a gelecek mi?\n\n"
    "2\n00:00:03,000 --> 00:00:05,000\nHayır, bu yalanı kabul etmiyorum, asla!\n"
)
FAITHFUL_HI = (
    "मैंने अहमद को देखा, सुल्तान मलिक शाह तीन दिन बाद इस्फ़हान आएगा क्या? "
    "नहीं, मैं यह झूठ बिल्कुल नहीं मानता!"
)
DROPPED_HI = "मैंने उसे देखा, वह बाद में आएगा। मैं यह झूठ मानता हूँ।"


def run_checks() -> list[str]:
    errors: list[str] = []

    def check(cond, message):
        if not cond:
            errors.append(message)

    import stage5_translate as s5
    import frozen_voice_map as fvm

    profiles = {
        "spk1": {"canonical_name": "Ahmed Sencer", "display_name": "Ahmed Sencer", "aliases": ["Ahmed"]},
        "spk2": {"canonical_name": "Terken Hatun", "display_name": "Terken Hatun", "aliases": []},
    }
    first_cue = FIXTURE_SRT.split("\n\n")[0]
    src_line = first_cue.splitlines()[-1]
    locked = s5._locked_names_for_item({"text": src_line}, profiles, "hi")
    targets = {entry["target_form"] for entry in locked}
    check({"अहमद", "मलिक शाह", "इस्फ़हान"} <= targets, f"golden locked names missing: {locked}")
    check(s5._scholar_problems(src_line, FAITHFUL_HI.split(" नहीं,")[0] + "?", locked, "hi") == [],
          "golden faithful line flagged by scholar gate")
    dropped_problems = s5._scholar_problems(src_line, DROPPED_HI, locked, "hi")
    check(any(p.startswith("missing locked") for p in dropped_problems),
          f"golden dropped-name line not flagged: {dropped_problems}")
    check(s5._has_source_negation("Hayır, bu yalanı kabul etmiyorum, asla!"),
          "golden negation source not detected")
    check(not s5._has_target_negation(FAITHFUL_HI.split("? ")[-1], "hi") is False,
          "golden faithful negation target not detected")

    resolved = fvm.resolve_episode_voices(
        ["Ahmed Sencer", "Terken Hatun"],
        list(fvm.__dict__.get("DEFAULT_VOICES", [])) or
        ["Akshat", "Ishwari", "Ahana", "Vaidehi", "Kabir", "Meera"],
        existing_map={"Ahmed Sencer": "Akshat", "Terken Hatun": "Ishwari"},
        explicit_overrides={},
        roles_by_id={},
    )
    check(resolved["resolved"].get("Ahmed Sencer") == "Akshat", f"golden frozen Ahmed lock lost: {resolved}")
    check(resolved["resolved"].get("Terken Hatun") == "Ishwari", f"golden frozen Terken lock lost: {resolved}")
    check(resolved["collisions"] == [], f"golden voice collisions: {resolved['collisions']}")

    import main as prod

    verdict = prod._evaluate_production_gate({
        "scholar_flagged_lines": 0, "needs_review_count": 0,
        "final_integrated_lufs": -16.1, "target_lufs": -16.0, "tts_coverage_ratio": 1.0,
    })
    check(verdict["verdict"] == "PASS", f"golden gate should PASS: {verdict}")
    verdict_bad = prod._evaluate_production_gate({
        "scholar_flagged_lines": 2, "needs_review_count": 0,
        "final_integrated_lufs": -16.1, "target_lufs": -16.0, "tts_coverage_ratio": 1.0,
    })
    check(verdict_bad["verdict"] == "NEEDS_REVIEW", f"golden gate should NEEDS_REVIEW: {verdict_bad}")
    _saved_golden_env = {k: os.environ.get(k) for k in ("AHSAN_REQUIRE_PINNED_MODELS", "AHSAN_WARNING_BUDGET", "AHSAN_MAX_STAGE_SEC", "HF_TOKEN")}
    try:
        os.environ["AHSAN_REQUIRE_PINNED_MODELS"] = "1"
        _pin_verdict = prod._evaluate_production_gate({
            "scholar_flagged_lines": 0, "needs_review_count": 0,
            "final_integrated_lufs": -16.1, "target_lufs": -16.0, "tts_coverage_ratio": 1.0,
            "unpinned_models": ["some/model"],
        })
        check(_pin_verdict["verdict"] == "NEEDS_REVIEW", f"golden require-pinned gate failed: {_pin_verdict}")
        os.environ["AHSAN_REQUIRE_PINNED_MODELS"] = "0"
        os.environ["AHSAN_WARNING_BUDGET"] = "2"
        _warn_verdict = prod._evaluate_production_gate({
            "scholar_flagged_lines": 0, "needs_review_count": 0,
            "final_integrated_lufs": -16.1, "target_lufs": -16.0, "tts_coverage_ratio": 1.0,
            "diagnostic_issue_count": 3,
        })
        check(_warn_verdict["verdict"] == "NEEDS_REVIEW", f"golden warning-budget gate failed: {_warn_verdict}")
        os.environ["HF_TOKEN"] = "hf_GOLDEN_BLOCK_SECRET_123456"
        _redacted_golden = prod._redact_secret_values({"note": "x hf_GOLDEN_BLOCK_SECRET_123456 y"})
        check("hf_GOLDEN_BLOCK_SECRET_123456" not in json.dumps(_redacted_golden),
              "golden secret redaction failed")
        _cfg_golden = prod.pipeline_config
        check(_cfg_golden._unknown_run_config_keys({"run_mode": "smoke_test", "nope_key": 1}) == ["nope_key"],
              "golden run-config unknown-key detection failed")
    finally:
        for _k, _v in _saved_golden_env.items():
            if _v is None:
                os.environ.pop(_k, None)
            else:
                os.environ[_k] = _v
    check(prod._runtime_budget_exceeded(100.0, 200.0, 50.0) is True, "runtime budget helper broken")
    check(prod._runtime_budget_exceeded(100.0, 9999.0, 0.0) is False, "runtime budget disabled case broken")

    tmp = Path(tempfile.mkdtemp())
    previous_output = prod.OUTPUT_ROOT
    previous_token = os.environ.get("HF_TOKEN")
    try:
        os.environ["HF_TOKEN"] = "hf_GOLDEN_SECRET_DO_NOT_LEAK"
        prod.OUTPUT_ROOT = tmp
        probe = tmp / "probe.mp4"
        probe.write_bytes(b"x" * 8)
        dump_path = prod._write_effective_config_dump(
            "goldenrun1234567", duration_sec=600.0, dialogue_lines=120, input_files=[probe]
        )
        dump_text = dump_path.read_text(encoding="utf-8")
        check("hf_GOLDEN_SECRET_DO_NOT_LEAK" not in dump_text, "effective config dump leaked HF_TOKEN")
        check(json.loads(dump_text)["secrets"]["HF_TOKEN"] == "set", "dump secret presence flag wrong")
    finally:
        prod.OUTPUT_ROOT = previous_output
        if previous_token is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = previous_token
    return errors


def test_golden_episode_logic():
    errors = run_checks()
    assert not errors, "\n".join(errors)


if __name__ == "__main__":
    _errors = run_checks()
    if _errors:
        print("GOLDEN EPISODE LOGIC: FAIL")
        for _e in _errors:
            print(" -", _e)
        sys.exit(1)
    print("GOLDEN EPISODE LOGIC: ALL PASS")
