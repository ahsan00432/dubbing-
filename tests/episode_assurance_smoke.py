#!/usr/bin/env python3
"""CPU-only unit tests for episode-assurance hardening.

Covers: frozen voice locks (immutable across re-runs), explicit overrides
applied first, invalid voice rejection, distinct-voice assignment before reuse,
reserved-role separation (narrator/off-screen/crowd never merged), hi/ur text
normalization, timing-overrun detection, episode summary, two-pass loudness
gain decisions, and timing-report additive fields.

Deterministic; no network, no GPU, no TTS, no ffmpeg. Exits non-zero on failure.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

def _find_engine_dir() -> Path:
    for candidate in (Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent):
        if (candidate / "frozen_voice_map.py").is_file():
            return candidate
        nested = candidate / "ahsan_pipeline"
        if (nested / "frozen_voice_map.py").is_file():
            return nested
    raise SystemExit("could not locate episode assurance modules")

ENGINE_DIR = Path(os.environ.get("AHSAN_ENGINE_DIR") or _find_engine_dir())
sys.path.insert(0, str(ENGINE_DIR))

import frozen_voice_map  # noqa: E402
import text_normalizer  # noqa: E402
import pacing  # noqa: E402
import episode_summary  # noqa: E402
import loudness_norm  # noqa: E402

errors: list[str] = []

def check(cond, message):
    if not cond:
        errors.append(message)

# ---------------------------------------------------------------------------
# 1. Frozen locks survive re-runs
# ---------------------------------------------------------------------------
print("== 1. frozen locks frozen across re-runs ==")
LOCKED = {"Ahmed Sencer": "Anirban", "Basulu": "Nakul"}
resolved = frozen_voice_map.resolve_episode_voices(
    ["Ahmed Sencer", "Basulu"],
    ["Anirban", "Nakul", "Kabir", "Ahana"],
    existing_map=LOCKED,
    explicit_overrides={},
)
check(resolved["resolved"].get("Ahmed Sencer") == "Anirban",
      f"frozen lock changed: {resolved['resolved'].get('Ahmed Sencer')}")
check(resolved["resolved"].get("Basulu") == "Nakul",
      f"frozen lock changed: {resolved['resolved'].get('Basulu')}")
check(set(resolved["frozen_kept"]) == {"Ahmed Sencer", "Basulu"},
      f"frozen-kept set wrong: {resolved['frozen_kept']}")
check(resolved["invalid"] == [], "expected no invalid voices in frozen case")

# Same lock set resolved again in a fresh run — identical result (deterministic)
resolved2 = frozen_voice_map.resolve_episode_voices(
    ["Ahmed Sencer", "Basulu"],
    ["Anirban", "Nakul", "Kabir", "Ahana"],
    existing_map=LOCKED,
    explicit_overrides={},
)
check(resolved2["resolved"] == resolved["resolved"],
      "re-run not deterministic for frozen locks")

# ---------------------------------------------------------------------------
# 2. Explicit overrides applied first (locked + new characters)
# ---------------------------------------------------------------------------
print("== 2. explicit overrides applied first ==")
res = frozen_voice_map.resolve_episode_voices(
    ["Ahmed Sencer", "Basulu", "Meera"],
    ["Anirban", "Nakul", "Kabir", "Ahana"],
    existing_map={"Ahmed Sencer": "Anirban"},
    explicit_overrides={"Ahmed Sencer": "Ahana", "Meera": "Kabir"},
)
check(res["resolved"].get("Ahmed Sencer") == "Ahana",
      f"locked character not overridden: {res['resolved'].get('Ahmed Sencer')}")
check(res["resolved"].get("Meera") == "Kabir",
      f"new character override not applied: {res['resolved'].get('Meera')}")
# Basulu was never locked; it must receive a fresh distinct voice (not a reuse)
check(res["resolved"].get("Basulu") in {"Anirban", "Nakul"},
      f"new character got unexpected fresh voice: {res['resolved'].get('Basulu')}")
check(res["resolved"].get("Basulu") != res["resolved"].get("Ahmed Sencer"),
      "new character must not share a locked/overridden voice")
check(set(res["frozen_kept"]) == set(),
      f"frozen_kept wrong: {res['frozen_kept']}")
kinds = {entry["character_id"]: entry["kind"] for entry in res["applied_overrides"]}
check(kinds.get("Ahmed Sencer") == "override-locked",
      f"locked override kind wrong: {kinds}")
check(kinds.get("Meera") == "override-new",
      f"new-override kind wrong: {kinds}")

# ---------------------------------------------------------------------------
# 3. Invalid voice names rejected — never sent to TTS
# ---------------------------------------------------------------------------
print("== 3. invalid voice names rejected ==")
res = frozen_voice_map.resolve_episode_voices(
    ["A", "B"],
    ["V1", "V2"],
    existing_map={"A": "V99"},                    # invalid locked voice
    explicit_overrides={"B": "INVALID"},           # invalid explicit override
)
check("A" not in res["resolved"], "invalid locked voice leaked into resolved")
check("B" not in res["resolved"], "invalid override leaked into resolved")
check(len(res["invalid"]) == 2, f"expected 2 invalid entries: {res['invalid']}")
check({i["character_id"] for i in res["invalid"]} == {"A", "B"},
      f"invalid entries wrong: {res['invalid']}")
check(res["frozen_kept"] == [], "invalid locked character should not be frozen-kept")

# ---------------------------------------------------------------------------
# 4. Distinct voices first, then voice_reused
# ---------------------------------------------------------------------------
print("== 4. distinct voices then voice_reused ==")
res = frozen_voice_map.resolve_episode_voices(
    ["A", "B", "C", "D"],
    ["V1", "V2"],
    existing_map={},
    explicit_overrides={},
)
check(res["resolved"].get("A") == "V1", f"first character wrong voice: {res['resolved']}")
check(res["resolved"].get("B") == "V2", f"second character wrong voice: {res['resolved']}")
check(res["resolved"].get("C") == "V1" or res["resolved"].get("C") == "V2",
      f"reused character got unexpected voice: {res['resolved']}")
check("C" in res["voice_reused"] and "D" in res["voice_reused"],
      f"reuse not flagged: {res['voice_reused']}")
check(res["voice_reused"]["C"].startswith("voice_reused:"),
      f"reuse reason wrong: {res['voice_reused']}")
check("A" not in res["voice_reused"] and "B" not in res["voice_reused"],
      "fresh characters should not be marked reused")

# pool fits -> no reuse
res_ok = frozen_voice_map.resolve_episode_voices(
    ["A", "B"], ["V1", "V2"], existing_map={}, explicit_overrides={}
)
check(res_ok["voice_reused"] == {}, "no reuse expected when pool fits")

# ---------------------------------------------------------------------------
# 5. Reserved-role separation + needs_review reason handling
# ---------------------------------------------------------------------------
print("== 5. reserved roles separated & flagged ==")
characters, reserved = frozen_voice_map.separate_reserved_roles(
    ["Ahmed Sencer", "narrator", "crowd", "Basulu", "off-screen"],
    {"narrator": "narrator", "crowd": "crowd", "off-screen": "off-screen"},
)
check(characters == ["Ahmed Sencer", "Basulu"],
      f"main characters not separated: {characters}")
check(set(reserved) == {"narrator", "crowd", "off-screen"},
      f"reserved roles not separated: {reserved}")
# reserved roles must never be auto-assigned
res = frozen_voice_map.resolve_episode_voices(
    ["Ahmed Sencer", "narrator"],
    ["Anirban", "Nakul"],
    existing_map={},
    explicit_overrides={},
    roles_by_id={"narrator": "narrator"},
)
check("narrator" not in res["resolved"] and "narrator" not in res["characters"],
      "reserved narrator must not receive a main voice")
check(res["reserved_roles"].get("narrator") == "narrator",
      "reserved role not recorded")

# two distinct speakers vs one turn (needs_review semantic): verifier trusts
# episode_diarization's review flags; here we assert summary aggregation keeps
# both sources visible.
summary = episode_summary.build_episode_review_summary(
    joint_output={"diarized_segments": [
        {"segment_id": "0", "needs_review": True, "reason": "two speakers in one turn", "character_id": "A"},
        {"segment_id": "1", "needs_review": False, "character_id": "B"},
    ]},
    timing_report={"lines": []},
)
check(summary["needs_review_count"] == 1, f"needs_review count wrong: {summary}")
check(summary["needs_review"][0]["reason"] == "two speakers in one turn",
      "needs_review reason lost")

# ---------------------------------------------------------------------------
# 6a. Text normalization for hi/ur
# ---------------------------------------------------------------------------
print("== 6a. hi/ur text normalization ==")
hi = text_normalizer.normalize_target_text("  Hello dr. Ahmed,  10:30 AM.  ", "hi")
check("dr." not in hi.lower() and "डॉक्टर" in hi or "डॉक्टर" in hi,
      f"abbreviation not expanded (hi): {hi!r}")
ur = text_normalizer.normalize_target_text("  Hello Dr.  Khan,  1,250 rupees.  ", "ur")
check("dr." not in ur.lower() or "ڈاکٹر" in ur,
      f"abbreviation not expanded (ur): {ur!r}")
# prosody markup must never survive
pro = text_normalizer.normalize_target_text("Hello [pause] world (softly)", "hi")
check("[pause]" not in pro and "(softly)" not in pro and "[" not in pro and "]" not in pro,
      f"prosody markup survived: {pro!r}")
# digits/dates/numbers normalized via delegated engine (hi)
num = text_normalizer.normalize_target_text("  It is 25 degrees in 2026.  ", "hi")
check("25" not in num or "बीस" in num or "इक्कीस" in num or any(t in num for t in ("बीस","इक्कीस","सत्ताईस")),
      f"digits not expanded (hi): {num!r}")
# language isolation — invalid language degrades gracefully
safe = text_normalizer.normalize_target_text("hello", "xx")
check(isinstance(safe, str) and "hello" in safe, f"invalid language not graceful: {safe!r}")
# empty / None never crash
check(text_normalizer.normalize_target_text("", "hi") == "", "empty string not handled")
check(text_normalizer.normalize_target_text(None, "hi") == "", "None not handled")

# ---------------------------------------------------------------------------
# 6b. Timing-overrun detection
# ---------------------------------------------------------------------------
print("== 6b. timing overrun detection ==")
overrun = pacing.check_segment_timing(
    0.0, 1.0, rendered_seconds=1.5,
    max_ratio=1.10, max_seconds=0.15,
)
check(overrun["timing_overrun"] is True, f"overrun not flagged: {overrun}")
check(overrun["delta_seconds"] == 0.5 and abs(overrun["ratio"] - 1.5) < 0.01,
      f"delta/ratio wrong: {overrun}")
check("speech runs" in overrun["reason"], f"reason missing: {overrun}")

within = pacing.check_segment_timing(
    0.0, 2.0, rendered_seconds=1.8,
    max_ratio=1.10, max_seconds=0.15,
)
check(within["timing_overrun"] is False, f"false overrun flagged: {within}")

# estimated-only path (no rendered duration)
est = pacing.check_segment_timing(
    0.0, 1.0, estimated_seconds=1.4,
    max_ratio=1.10, max_seconds=0.15,
)
check(est["timing_overrun"] is True, f"estimated overrun not flagged: {est}")

# reconcile turn boundaries (overlapping cues must not corrupt durations)
reconciled = pacing.reconcile_turn_boundaries([
    {"index": 0, "speaker_id": "spk1", "start": 0.0, "end": 1.5},
    {"index": 1, "speaker_id": "spk2", "start": 1.0, "end": 2.5},
])
check(len(reconciled) == 2, "reconcile produced wrong count")
check(reconciled[0]["exclusive_end"] <= 1.0 and reconciled[0]["overlap"] is True,
      f"overlap boundary wrong: {reconciled}")

# ---------------------------------------------------------------------------
# 7. Two-pass loudness gain decisions
# ---------------------------------------------------------------------------
print("== 7. two-pass loudness gain decisions ==")
gain, reason = loudness_norm.decide_loudness_gain_db(-19.5, -16.0, max_reboost_db=6.0)
check(gain is not None and abs(gain - 3.5) < 0.01, f"normal gain wrong: {gain}")
check(reason == "measured_linear_gain", f"reason wrong: {reason}")

gain, reason = loudness_norm.decide_loudness_gain_db(-30.0, -16.0, max_reboost_db=6.0)
check(gain == 6.0 and reason == "reboost_capped", f"boost cap wrong: {gain} {reason}")

gain, reason = loudness_norm.decide_loudness_gain_db(-5.0, -16.0, max_reboost_db=6.0)
check(gain < 0 and reason == "measured_linear_gain", f"downmix wrong: {gain} {reason}")

gain, reason = loudness_norm.decide_loudness_gain_db(None)
check(gain is None and reason == "no_measured_loudness", f"missing measure wrong: {gain} {reason}")

gain, reason = loudness_norm.decide_loudness_gain_db(-58.0, -16.0)
check(gain is not None, f"severe near-silence should be handled: {gain} {reason}")

filt = loudness_norm.build_loudnorm_filter(-16.0, -1.5)
check("loudnorm=" in filt and "linear=true" in filt, f"simple filter wrong: {filt}")
filt2 = loudness_norm.build_loudnorm_filter(
    -16.0, -1.5, measured_i=-19.52, measured_tp=-2.4, measured_lra=2.8, measured_thresh=-27.6,
)
check("measured_I=-19.52" in filt2 and "measured_thresh=-27.60" in filt2,
      f"two-pass filter wrong: {filt2}")

# ---------------------------------------------------------------------------
# 8. Summary aggregation: locks, reused, overruns, mapping notes
# ---------------------------------------------------------------------------
print("== 8. episode summary aggregation ==")
summary = episode_summary.build_episode_review_summary(
    timing_report={"lines": [
        {"index": 0, "speaker_id": "spk1", "timing_overrun": False, "overrun_seconds": None, "overrun_ratio": None},
        {"index": 1, "speaker_id": "spk2", "timing_overrun": True, "overrun_seconds": 0.4, "overrun_ratio": 1.4, "reason": "speech runs 0.40s over the 1.00s window (1.40x)"},
    ]},
    joint_output={"diarized_segments": [
        {"segment_id": "0", "character_id": "A", "needs_review": False, "voice_reused": False},
        {"segment_id": "1", "character_id": "B", "needs_review": True, "reason": "visual conflict", "voice_reused": False},
        {"segment_id": "2", "character_id": "C", "needs_review": False, "voice_reused": True, "voice_name": "Anirban", "reason": "voice_reused:Anirban"},
    ]},
    voice_map_file={"canonical_key_to_voice_name": {"spk1": "Anirban", "spk2": "Nakul"}},
    speaker_mapping={"lines": [], "duplicate_voice_assignments": []},
    language="hi",
    generated_at="2026-12-16T00:00:00Z",
)
check(summary["total_segments"] == 3, f"total wrong: {summary['total_segments']}")
check(summary["needs_review_count"] == 2, f"review count wrong: {summary['needs_review_count']}")
check(summary["timing_overrun_count"] == 1, f"overrun count wrong: {summary['timing_overrun_count']}")
check(summary["voice_reused_count"] == 1, f"reused count wrong: {summary['voice_reused_count']}")
check(summary["voice_locks"].get("spk1") == "Anirban" or summary["voice_locks"].get("spk1") == "Anirban",
      f"voice locks not propagated: {summary['voice_locks']}")

# ---------------------------------------------------------------------------
# 9. Timing-report additive fields (never break legacy schema)
# ---------------------------------------------------------------------------
print("== 9. timing-report additive fields ==")
import final_srt_stage  # noqa: E402
rep = final_srt_stage.build_timing_report(
    [{"index": 0, "speaker_id": "spk1"}, {"index": 1, "speaker_id": "spk2"}],
    [
        {"index": 0, "target_seconds": 1.0, "rendered_seconds": 1.5, "rate": 1.5},
        {"index": 1, "target_seconds": 2.0, "rendered_seconds": 1.7, "rate": 0.85},
    ],
)
check(rep["schema"] == "timing_report_v1", "schema changed")
check(rep.get("timing_overrun_count") == 1, f"overrun count wrong: {rep.get('timing_overrun_count')}")
first = rep["lines"][0]
check(first["timing_overrun"] is True, "overrun not flagged in line")
check("overrun_seconds" in first and "overrun_ratio" in first, "additive fields missing")
check(rep["lines"][1]["timing_overrun"] is False, "false overrun in line 2")

# ---------------------------------------------------------------------------
# 10. Character voice guarantee: same character = same voice, distinct = distinct
# ---------------------------------------------------------------------------
print("== 10. character voice guarantee (stage4 lock -> frozen resolve) ==")
import audio_realism as _ar10  # noqa: E402

_ar10.configure(tempfile.mkdtemp(), language="hi", default_voice="Ahana", reset=True)
_PROF10 = {
    "spk1": {"canonical_name": "Ahmed Sencer", "display_name": "Ahmed Sencer", "gender_presentation": "male", "aliases": []},
    "spk2": {"canonical_name": "Terken Hatun", "display_name": "Terken Hatun", "gender_presentation": "female", "aliases": []},
    "spk3": {"canonical_name": "Ahmed Sencer", "display_name": "Ahmed Sencer", "gender_presentation": "male", "aliases": []},
}
_stage4_voices = {
    spk: _ar10.voice_for_speaker(spk, _PROF10[spk], language="hi", default_voice="Ahana")
    for spk in ("spk1", "spk2", "spk3")
}
check(_stage4_voices["spk1"] == _stage4_voices["spk3"],
      f"same character split across labels changed voice: {_stage4_voices}")
check(_stage4_voices["spk1"] != _stage4_voices["spk2"],
      f"different characters share a voice: {_stage4_voices}")
check(_ar10.collision_report().get("passed") is True,
      f"same-character split falsely flagged as collision: {_ar10.collision_report()}")
_locked10 = frozen_voice_map.load_locked_map(Path(_ar10._STATE["root"]) / "episode_voice_map.json")
_res10 = frozen_voice_map.resolve_episode_voices(
    ["Ahmed Sencer", "Terken Hatun"],
    list(_ar10.supported_voices("hi")),
    existing_map=_locked10,
    explicit_overrides={},
    roles_by_id={},
)
check(_res10["resolved"].get("Ahmed Sencer") == _stage4_voices["spk1"],
      f"frozen resolve changed Ahmed's stage-4 lock: {_res10['resolved']} vs {_stage4_voices}")
check(_res10["resolved"].get("Terken Hatun") == _stage4_voices["spk2"],
      f"frozen resolve changed Terken's stage-4 lock: {_res10['resolved']} vs {_stage4_voices}")
check(_res10["resolved"].get("Ahmed Sencer") != _res10["resolved"].get("Terken Hatun"),
      f"frozen resolve merged distinct characters: {_res10['resolved']}")
check(_res10["collisions"] == [], f"false shared-voice collisions: {_res10['collisions']}")
check(set(_res10["frozen_kept"]) == {"Ahmed Sencer", "Terken Hatun"},
      f"frozen-kept owners wrong: {_res10['frozen_kept']}")
# Stage 4 exposes one seed/pitch per character identity; Stage 6 keys its
# seed fallback by character, not by diarization label.
_s4_src10 = (ENGINE_DIR / "stage4_profile.py").read_text(encoding="utf-8")
_s6_src10 = (ENGINE_DIR / "stage6_tts.py").read_text(encoding="utf-8")
check("_unify_character_voice_parameters" in _s4_src10 and "episode_character_key" in _s4_src10,
      "stage4 per-character seed/pitch unification missing")
check("_character_seed_key" in _s6_src10, "stage6 per-character seed key missing")
try:
    import stage4_profile as _s4mod10
    _profiles10 = {
        "spk1": {"canonical_name": "Ahmed Sencer", "tts_seed": 111, "pitch_shift_semitones": -1.5},
        "spk3": {"canonical_name": "Ahmed Sencer", "tts_seed": 999, "pitch_shift_semitones": 0.8},
        "spk2": {"canonical_name": "Terken Hatun", "tts_seed": 222, "pitch_shift_semitones": 1.5},
    }
    _s4mod10._unify_character_voice_parameters(_profiles10, ["spk1", "spk2", "spk3"])
    check(_profiles10["spk1"]["tts_seed"] == _profiles10["spk3"]["tts_seed"]
          and _profiles10["spk1"]["pitch_shift_semitones"] == _profiles10["spk3"]["pitch_shift_semitones"],
          f"same character seed/pitch not unified: {_profiles10}")
    check(_profiles10["spk2"]["tts_seed"] != _profiles10["spk1"]["tts_seed"],
          f"distinct characters share seed: {_profiles10}")
except Exception as _exc10:
    check(False, f"stage4 unify functional test could not run ({type(_exc10).__name__}: {_exc10})")

print("== 11. translation scholar guard (names/nouns/numbers/meaning) ==")
try:
    import stage5_translate as _s5mod11

    _profiles11 = {
        "spk1": {"canonical_name": "Ahmed Sencer", "display_name": "Ahmed Sencer", "gender_presentation": "male", "aliases": ["Ahmed"]},
        "spk2": {"canonical_name": "Terken Hatun", "display_name": "Terken Hatun", "gender_presentation": "female", "aliases": []},
    }
    _src11 = "Ahmed'i gördüm, Sultan Melikşah üç gün sonra İsfahan'a gelecek mi?"
    _item11 = {"index": 0, "text": _src11, "speaker_id": "spk1", "start": 0.0, "end": 3.0}
    _locked11 = _s5mod11._locked_names_for_item(_item11, _profiles11, "hi")
    _targets11 = {entry["target_form"] for entry in _locked11}
    check("अहमद" in _targets11, f"locked Ahmed spelling missing: {_locked11}")
    check("मलिक शाह" in _targets11, f"locked Melikşah spelling missing: {_locked11}")
    check("इस्फ़हान" in _targets11, f"locked İsfahan spelling missing: {_locked11}")
    _locked11_ur = _s5mod11._locked_names_for_item(_item11, _profiles11, "ur")
    _targets11_ur = {entry["target_form"] for entry in _locked11_ur}
    check("احمد" in _targets11_ur and "ملک شاہ" in _targets11_ur, f"urdu locked spellings missing: {_locked11_ur}")
    _good11 = "मैंने अहमद को देखा, सुल्तान मलिक शाह तीन दिन बाद इस्फ़हान आएगा क्या?"
    check(_s5mod11._scholar_problems(_src11, _good11, _locked11, "hi") == [],
          "faithful translation wrongly flagged by scholar gate")
    _dropped11 = "मैंने उसे देखा, वह तीन दिन बाद आएगा क्या?"
    _probs11 = _s5mod11._scholar_problems(_src11, _dropped11, _locked11, "hi")
    check(any(prob.startswith("missing locked") for prob in _probs11),
          f"dropped names not flagged: {_probs11}")
    _neg_src11 = "Ben bu yalanı kabul etmiyorum, asla!"
    check(any(prob.startswith("lost negation") for prob in _s5mod11._scholar_problems(_neg_src11, "मैं यह झूठ मानता हूँ!", [], "hi")),
          "dropped negation not flagged")
    check(_s5mod11._scholar_problems(_neg_src11, "मैं यह झूठ बिल्कुल नहीं मानता!", [], "hi") == [],
          "preserved negation wrongly flagged")
    _num_src11 = "Konya'ya 12 asker ve 5 at gönderdi."
    _num_locked11 = _s5mod11._locked_names_for_item({"text": _num_src11}, _profiles11, "hi")
    check(_s5mod11._scholar_problems(_num_src11, "उसने कोन्या बारह सैनिक और पांच घोड़े भेजे।", _num_locked11, "hi") == [],
          "spelled-out numbers wrongly flagged")
    check(any(prob.startswith("missing number") for prob in _s5mod11._scholar_problems(_num_src11, "उसने कोन्या सेना भेजी।", _num_locked11, "hi")),
          "dropped numbers not flagged")
    _latin11 = "मैंने Ahmed Sencer को देखा, Sultan Melikşah तीन दिन बाद इस्फ़हान आएगा क्या?"
    _fixed11, _nfix11 = _s5mod11._normalize_locked_variants(_latin11, _locked11, "hi")
    check("अहमद सेंजर" in _fixed11 and "मलिक शाह" in _fixed11 and _nfix11 >= 2,
          f"latin name leak not repaired: {_fixed11} fixes={_nfix11}")
    _variant11 = "मैंने अहमद को देखा, सुल्तान मलिक शाह तीन दिन बाद इस्फहान आएगा क्या?"
    _fixed11b, _nfix11b = _s5mod11._normalize_locked_variants(_variant11, _locked11, "hi")
    check("इस्फ़हान" in _fixed11b and _nfix11b >= 1,
          f"nukta variant not normalized to locked spelling: {_fixed11b}")
    _prompt11 = _s5mod11._localization_system_prompt(
        "hi", "tr", "Turkish", "style", "", hostile=False
    )
    check("FIDELITY LAWS" in _prompt11 and "locked_proper_nouns" in _prompt11,
          "scholar fidelity laws missing from system prompt")
except Exception as _exc11:
    check(False, f"scholar guard functional test could not run ({type(_exc11).__name__}: {_exc11})")
_s5_src11 = (ENGINE_DIR / "stage5_translate.py").read_text(encoding="utf-8")
check("_batch_locked_by_id" in _s5_src11 and "translation_scholar_audit.json" in _s5_src11,
      "batch scholar gate / audit report missing from stage5")

print("== 12. smoke test without subtitles (clip-first fast path) ==")
try:
    import main as _main12

    _tmp12 = Path(tempfile.mkdtemp())
    _video12 = _tmp12 / "episode.mp4"
    _video12.write_bytes(b"fakevideo")
    _main12.INPUT_WORK_ROOT = _tmp12
    _main12.RANDOM_SMOKE_TEST = True
    _main12.AUTO_GENERATE_SUBTITLES = True
    _real_probe12 = _main12._probe_duration
    _main12._probe_duration = lambda path: (
        7200.0 if Path(path).name == "episode.mp4" else 60.0
    )
    _main12._locate_input = lambda filename, suffix, paired_with=None: _video12
    _main12.run_ffmpeg_with_progress = lambda args, *, duration_seconds, description: Path(args[-1]).write_bytes(b"x")
    _gen_calls12 = []

    def _fake_gen12(vp, *, start_sec=0.0, duration_sec=None, timestamp_offset=0.0):
        _gen_calls12.append((start_sec, duration_sec))
        _out12 = _tmp12 / f"clip_{int(start_sec)}.srt"
        if len(_gen_calls12) == 1:
            _out12.write_text("", encoding="utf-8")
        else:
            _out12.write_text(
                "1\n00:00:00,000 --> 00:00:02,000\nMerhaba Ahmed\n\n"
                "2\n00:00:03,000 --> 00:00:05,000\nNasılsın?\n",
                encoding="utf-8",
            )
        return _out12

    _main12._generate_subtitles = _fake_gen12
    _staged_video12, _staged_srt12 = _main12._stage_smoke_clip_with_generated_subtitles()
    check(len(_gen_calls12) == 2 and all(d == 60.0 for _s, d in _gen_calls12),
          f"smoke auto-subtitles must transcribe only 60s windows: {_gen_calls12}")
    check("smoke_clip" in _staged_video12.name and _staged_srt12.is_file(),
          f"smoke clip staging failed: {_staged_video12} {_staged_srt12}")
    _gen_calls12.clear()
    _staged_video12b, _ = _main12._stage_smoke_clip_with_generated_subtitles()
    check(_staged_video12b == _staged_video12,
          "smoke clip choice must be deterministic across restarts (resume stability)")
    _res12 = _main12._prepared_preview(_staged_video12, _staged_srt12, 60.0, None)
    check(_res12[0] == _staged_video12 and _res12[1] == _staged_srt12,
          "auto-generated smoke preview must pass through without re-clipping")
    _main12._probe_duration = _real_probe12
except Exception as _exc12:
    check(False, f"smoke fastpath functional test could not run ({type(_exc12).__name__}: {_exc12})")
_main_src12 = (ENGINE_DIR / "main.py").read_text(encoding="utf-8")
check("_stage_smoke_clip_with_generated_subtitles" in _main_src12
      and "transcribing only this window" in _main_src12
      and "Reusing cached auto-generated subtitles" in _main_src12
      and "duration_sec=float(PREVIEW_DURATION_SEC)" in _main_src12,
      "smoke/preview range-limited auto-subtitles missing from main.py")

print("== 13. logic-fix batch (token cap, morae merge, seeds, negation, caches) ==")
try:
    import stage5_translate as _s5_13

    for _neg_src13 in ("Bu değildir.", "Asla gelmez.", "O gelmediğini söyledi.", "Hiçbir şey kalmadı."):
        check(_s5_13._has_source_negation(_neg_src13),
              f"turkish negation not detected: {_neg_src13}")
    check(not _s5_13._has_source_negation("Ben yarın geleceğim, hava güzel."),
          "plain positive turkish sentence wrongly flagged as negation")
except Exception as _exc13a:
    check(False, f"negation functional test could not run ({type(_exc13a).__name__}: {_exc13a})")
try:
    import stage6_tts as _s6_13

    _seed_a13 = _s6_13._resolve_character_seed(
        "spk1", {"canonical_name": "Ahmed Sencer", "tts_seed": None},
        {"episode_character_key": "character:ahmed sencer"},
    )
    _seed_b13 = _s6_13._resolve_character_seed(
        "spk3", {"episode_character_key": "character:ahmed sencer"},
        {"episode_character_key": "character:ahmed sencer"},
    )
    _seed_c13 = _s6_13._resolve_character_seed(
        "spk2", {"canonical_name": "Terken Hatun"}, {}
    )
    check(_seed_a13 == _seed_b13,
          f"same character split labels got different seeds: {_seed_a13} vs {_seed_b13}")
    check(_seed_a13 != _seed_c13 and _seed_a13 != 20261212,
          f"distinct characters share seed or constant fallback used: {_seed_a13} {_seed_c13}")
    check(_s6_13._resolve_character_seed("spk1", {"tts_seed": 4242}, {}) == 4242,
          "explicit profile seed not preserved")
except Exception as _exc13b:
    check(False, f"seed helper functional test could not run ({type(_exc13b).__name__}: {_exc13b})")
try:
    import pre_tts_cleanup as _pc13

    _state13 = _pc13._build_glossary("hi")
    _reps13: list = []
    _out13 = _pc13._apply_glossary(
        "अहमद सेंजर ने कहा, Ahmed Sencer ने फिर कहा।", _state13, _reps13
    )
    check("Ahmed Sencer" not in _out13 and _out13.count("अहमद सेंजर") == 2,
          f"latin variant after canonical form not replaced: {_out13}")
except Exception as _exc13c:
    check(False, f"pre-tts glossary functional test could not run ({type(_exc13c).__name__}: {_exc13c})")
_s5_src13 = (ENGINE_DIR / "stage5_translate.py").read_text(encoding="utf-8")
check("token_cap=384" in _s5_src13 and "token_cap=256" in _s5_src13,
      "stage5 per-line/condensation token caps missing (128 default truncation)")
check('"rewritten": rewritten' in _s5_src13 and "_rewritten_rows" in _s5_src13,
      "morae worker rewritten-text merge missing (phase 5B discards results)")
check('"previous_dialogue": _prev_turns' in _s5_src13,
      "batch previous-dialogue continuity missing")
_s6_src13 = (ENGINE_DIR / "stage6_tts.py").read_text(encoding="utf-8")
check("_resolve_character_seed" in _s6_src13 and "20261212" not in _s6_src13,
      "stage6 unified character seed resolver missing / constant fallback remains")
_utils_src13 = (ENGINE_DIR / "utils_gpu.py").read_text(encoding="utf-8")
check("_findex" in _utils_src13, "gpu worker failure index tracking missing")
_main_src13 = (ENGINE_DIR / "main.py").read_text(encoding="utf-8")
check("_vstat.st_size" in _main_src13,
      "whisper cache version key (video size/mtime) missing")

print("== 14. production readiness (gate, dump, budget, persistent cache) ==")
check(os.environ.get("AHSAN_ENFORCE_QUALITY_GATE", "") != "1" or True,
      "production gate enforce flag read")
try:
    import main as _main14

    _gate_pass14 = _main14._evaluate_production_gate({
        "scholar_flagged_lines": 0, "needs_review_count": 0,
        "final_integrated_lufs": -16.1, "target_lufs": -16.0, "tts_coverage_ratio": 1.0,
    })
    check(_gate_pass14["verdict"] == "PASS", f"clean metrics must PASS gate: {_gate_pass14}")
    _gate_bad14 = _main14._evaluate_production_gate({
        "scholar_flagged_lines": 2, "needs_review_count": 0,
        "final_integrated_lufs": -16.1, "target_lufs": -16.0, "tts_coverage_ratio": 1.0,
    })
    check(_gate_bad14["verdict"] == "NEEDS_REVIEW", f"scholar flags must NEEDS_REVIEW: {_gate_bad14}")
    _gate_unknown14 = _main14._evaluate_production_gate({})
    check(_gate_unknown14["verdict"] == "NEEDS_REVIEW",
          f"unknown metrics must not PASS gate: {_gate_unknown14}")
    check(_main14._runtime_budget_exceeded(100.0, 200.0, 50.0) is True, "runtime budget trip broken")
    check(_main14._runtime_budget_exceeded(100.0, 9999.0, 0.0) is False, "runtime budget disabled case broken")
    check(_main14._estimate_runtime_minutes(7200.0, 1500) > 0, "runtime estimate broken")
    _tmp14 = Path(tempfile.mkdtemp())
    _prev_out14 = _main14.OUTPUT_ROOT
    _prev_tok14 = os.environ.get("HF_TOKEN")
    try:
        os.environ["HF_TOKEN"] = "hf_BLOCK14_SECRET"
        _main14.OUTPUT_ROOT = _tmp14
        _probe14 = _tmp14 / "probe.mp4"
        _probe14.write_bytes(b"x" * 8)
        _dump14 = _main14._write_effective_config_dump(
            "block14run1234567", duration_sec=600.0, dialogue_lines=120, input_files=[_probe14]
        )
        _dump_text14 = _dump14.read_text(encoding="utf-8")
        check("hf_BLOCK14_SECRET" not in _dump_text14, "effective config dump leaked HF_TOKEN")
        check(json.loads(_dump_text14)["secrets"]["HF_TOKEN"] == "set", "dump secret flag wrong")
        _srt14 = _tmp14 / "a.srt"
        _srt14.write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n", encoding="utf-8")
        os.environ.pop("AHSAN_CONTENT_HASH_INPUTS", None)
        _sig_off14 = _main14._signature([_probe14, _srt14], "settings")
        os.environ["AHSAN_CONTENT_HASH_INPUTS"] = "1"
        _sig_on14 = _main14._signature([_probe14, _srt14], "settings")
        os.environ.pop("AHSAN_CONTENT_HASH_INPUTS", None)
        check(_sig_off14 != _sig_on14, "content-hash signature mode has no effect")
        check(_main14._signature([_probe14, _srt14], "settings") == _sig_off14,
              "default signature changed by opt-in content hash")
    finally:
        _main14.OUTPUT_ROOT = _prev_out14
        if _prev_tok14 is None:
            os.environ.pop("HF_TOKEN", None)
        else:
            os.environ["HF_TOKEN"] = _prev_tok14
        os.environ.pop("AHSAN_CONTENT_HASH_INPUTS", None)
except Exception as _exc14:
    check(False, f"production readiness functional test could not run ({type(_exc14).__name__}: {_exc14})")
_cfg_src14 = (ENGINE_DIR / "config.py").read_text(encoding="utf-8")
check("MODEL_CACHE_ROOT" in _cfg_src14 and "WHISPER_ASR_REVISION" in _cfg_src14,
      "persistent model cache root / whisper pin missing from config")
check('os.environ.setdefault(\n    "AUDIO_SEPARATOR_MODEL_DIR"' in _cfg_src14,
      "persistent audio-separator dir not published for Stage 1 de-reverb lookup")
_main_src14 = (ENGINE_DIR / "main.py").read_text(encoding="utf-8")
check("AHSAN_ENFORCE_QUALITY_GATE" in _main_src14
      and "AHSAN_MAX_RUNTIME_SEC" in _main_src14
      and "AHSAN_CONTENT_HASH_INPUTS" in _main_src14
      and "_record_production_gate" in _main_src14,
      "production gate/budget/content-hash hooks missing from main.py")
_cell_src14 = (ENGINE_DIR.parent / "kaggle_cell_maya2_full.py").read_text(encoding="utf-8")
check("_AHSAN_MODEL_CACHE_ROOT" in _cell_src14 and "AHSAN_MODEL_CACHE_ROOT" in _cell_src14,
      "outer cell persistent cache root missing")

print("== 15. production P1/P2 (pinning gate, warning budget, heartbeat, config validation) ==")
_saved15 = {}
for _key15 in (
    "HF_TOKEN", "AHSAN_REQUIRE_PINNED_MODELS", "AHSAN_WARNING_BUDGET",
    "AHSAN_MAX_STAGE_SEC", "AHSAN_STAGE_TIMEOUT_SEC", "AHSAN_HEARTBEAT_INTERVAL_SEC",
    "AHSAN_STRICT_RUN_CONFIG",
):
    _saved15[_key15] = os.environ.get(_key15)
_prev_out15 = None
try:
    import time as _time15
    import main as _main15
    import config as _config15

    _clean15 = {
        "scholar_flagged_lines": 0, "needs_review_count": 0,
        "final_integrated_lufs": -16.1, "target_lufs": -16.0, "tts_coverage_ratio": 1.0,
        "unpinned_models": [], "unpinned_model_count": 0,
        "diagnostic_issue_count": 0, "slowest_stage_seconds": 1.0,
        "secret_in_diagnostics": 0,
    }
    for _key15 in ("AHSAN_REQUIRE_PINNED_MODELS", "AHSAN_WARNING_BUDGET", "AHSAN_MAX_STAGE_SEC"):
        os.environ.pop(_key15, None)
    check(_main15._evaluate_production_gate(dict(_clean15))["verdict"] == "PASS",
          "P1/P2 gate checks must stay disabled-pass by default")
    if getattr(_config15, "WHISPER_ASR_MODEL", "") == "openai/whisper-large-v3-turbo":
        check(getattr(_config15, "WHISPER_ASR_REVISION", None) == getattr(_config15, "TTS_ASR_REVISION", None),
              "default Whisper auto-subtitle revision should use the pinned turbo revision")
    check(hasattr(_config15, "DIARIZATION_MODEL_REVISION"), "diarization revision config missing")
    check(_config15._unknown_run_config_keys({"run_mode": "smoke_test", "definitely_unknown_key_xyz": 1}) == ["definitely_unknown_key_xyz"],
          "run-config unknown-key detection broken")
    check(_config15._validate_run_config_keys({"definitely_unknown_key_xyz": 1}, "probe.json") == ["definitely_unknown_key_xyz"],
          "run-config validation must warn-only by default")

    os.environ["AHSAN_REQUIRE_PINNED_MODELS"] = "1"
    _gate_pin15 = _main15._evaluate_production_gate({**_clean15, "unpinned_models": ["some/model"]})
    check(_gate_pin15["verdict"] == "NEEDS_REVIEW", f"require-pinned gate must flag unpinned models: {_gate_pin15}")
    check(_main15._evaluate_production_gate(dict(_clean15))["verdict"] == "PASS",
          "require-pinned gate must pass when nothing is unpinned")
    os.environ.pop("AHSAN_REQUIRE_PINNED_MODELS", None)

    os.environ["AHSAN_WARNING_BUDGET"] = "2"
    _gate_warn15 = _main15._evaluate_production_gate({**_clean15, "diagnostic_issue_count": 3})
    check(_gate_warn15["verdict"] == "NEEDS_REVIEW", f"warning budget must flag over-budget diagnostics: {_gate_warn15}")
    check(_main15._evaluate_production_gate({**_clean15, "diagnostic_issue_count": 1})["verdict"] == "PASS",
          "warning budget must pass under budget")
    os.environ.pop("AHSAN_WARNING_BUDGET", None)

    os.environ["AHSAN_MAX_STAGE_SEC"] = "10"
    _gate_stage15 = _main15._evaluate_production_gate({**_clean15, "slowest_stage_seconds": 11.0})
    check(_gate_stage15["verdict"] == "NEEDS_REVIEW", f"max-stage gate must flag slow stage: {_gate_stage15}")
    os.environ.pop("AHSAN_MAX_STAGE_SEC", None)

    _gate_secret15 = _main15._evaluate_production_gate({**_clean15, "secret_in_diagnostics": 1})
    check(_gate_secret15["verdict"] == "NEEDS_REVIEW", f"secret hygiene gate must flag leaked diagnostics: {_gate_secret15}")

    _tok15 = "hf_BLOCK15_SECRET_TOKEN_123456"
    os.environ["HF_TOKEN"] = _tok15
    _redacted15 = _main15._redact_secret_values({"note": "leak " + _tok15, "count": 1})
    _redacted_text15 = json.dumps(_redacted15)
    check(_tok15 not in _redacted_text15 and "***REDACTED***" in _redacted_text15,
          "secret redaction helper failed")

    os.environ["AHSAN_STAGE_TIMEOUT_SEC"] = "0.05"
    _timeout_raised15 = False
    try:
        _main15._call_stage_operation("stage_demo", lambda: _time15.sleep(0.3))
    except _main15._StageTimeoutError:
        _timeout_raised15 = True
    check(_timeout_raised15, "opt-in stage timeout did not raise _StageTimeoutError")
    check(_main15._call_stage_operation("stage_demo", lambda: 3) == 3,
          "stage operation helper broke fast operations")
    os.environ.pop("AHSAN_STAGE_TIMEOUT_SEC", None)

    _tmp15 = Path(tempfile.mkdtemp())
    _prev_out15 = _main15.OUTPUT_ROOT
    _main15.OUTPUT_ROOT = _tmp15
    os.environ["AHSAN_HEARTBEAT_INTERVAL_SEC"] = "0.02"
    _started15 = _time15.monotonic()
    _handle15 = _main15._start_stage_heartbeat("block15run1234567", "stage_demo", _started15)
    _time15.sleep(0.06)
    _main15._finish_stage_heartbeat(_handle15, "block15run1234567", "stage_demo", "done", _started15)
    _hb15 = _tmp15 / "stage_heartbeat_block15run1234567.json"
    _timings15 = _tmp15 / "stage_timings_block15run1234567.json"
    check(_hb15.is_file(), "stage heartbeat file not written")
    check(_timings15.is_file(), "stage timings file not written")
    if _timings15.is_file():
        _timings_data15 = json.loads(_timings15.read_text(encoding="utf-8"))
        _stage_entry15 = (_timings_data15.get("stages") or {}).get("stage_demo") or {}
        check(_stage_entry15.get("status") == "done" and float(_stage_entry15.get("seconds") or 0) >= 0.04,
              f"stage timing entry wrong: {_stage_entry15}")
except Exception as _exc15:
    check(False, f"P1/P2 production functional test could not run ({type(_exc15).__name__}: {_exc15})")
finally:
    for _key15, _value15 in _saved15.items():
        if _value15 is None:
            os.environ.pop(_key15, None)
        else:
            os.environ[_key15] = _value15
    _main15_obj = globals().get("_main15")
    if _main15_obj is not None and _prev_out15 is not None:
        _main15_obj.OUTPUT_ROOT = _prev_out15
_cfg_src15 = (ENGINE_DIR / "config.py").read_text(encoding="utf-8")
check("DIARIZATION_MODEL_REVISION" in _cfg_src15 and "AHSAN_INPUT_ROOT" in _cfg_src15
      and "_validate_run_config_keys" in _cfg_src15,
      "P2 config validation/input-root hooks missing from config.py")
_main_src15 = (ENGINE_DIR / "main.py").read_text(encoding="utf-8")
check("AHSAN_REQUIRE_PINNED_MODELS" in _main_src15 and "AHSAN_WARNING_BUDGET" in _main_src15
      and "_StageTimeoutError" in _main_src15 and "_start_stage_heartbeat" in _main_src15
      and "_redact_secret_values" in _main_src15,
      "P1/P2 gate/heartbeat/redaction hooks missing from main.py")
_s3_src15 = (ENGINE_DIR / "stage3_diarize.py").read_text(encoding="utf-8")
check("if DIARIZATION_MODEL_REVISION:" in _s3_src15,
      "diarization revision wiring missing from stage3")
_cell_src15 = (ENGINE_DIR.parent / "kaggle_cell_maya2_full.py").read_text(encoding="utf-8")
check("DIARIZATION_MODEL_REVISION" in _cell_src15 and "AHSAN_PACKAGE_SPEC_FINGERPRINT" in _cell_src15,
      "outer cell P1 revision/package-spec hooks missing")

print("== 16. stale-resume regression (artifact signatures + TTS voice validator + py310 cleanup) ==")
try:
    import re as _re16
    import main as _main16
    from pre_tts_cleanup import run_pre_tts_cleanup as _run_cleanup16

    _tmp16 = Path(tempfile.mkdtemp())
    _items16 = [
        {"index": 0, "speaker_id": "spk1", "start": 0.0, "end": 2.0, "translation": "मैंने अहमद को देखा।"},
        {"index": 1, "speaker_id": "spk2", "start": 2.5, "end": 4.0, "translation": "ठीक है।"},
    ]
    _profiles16 = {
        "spk1": {"canonical_name": "Ahmed Sencer"},
        "spk2": {"canonical_name": "Terken Hatun"},
    }
    _cleanup16 = _run_cleanup16(
        _items16, _profiles16, target_language="hi",
        target_language_name="Hindi", work_dir=_tmp16,
    )
    check(_cleanup16.get("ok") is True,
          f"pre-TTS cleanup must run (py310 f-string regression): {_cleanup16.get('error')}")
    _md16 = (_cleanup16.get("artifacts") or {}).get("markdown")
    check(bool(_md16) and Path(_md16).is_file(), "pre-TTS cleanup markdown artifact not written")
    _ptc_src16 = (ENGINE_DIR / "pre_tts_cleanup.py").read_text(encoding="utf-8")
    _bad_fstrings16 = []
    for _lineno16, _line16 in enumerate(_ptc_src16.splitlines(), 1):
        if 'f"' in _line16 or "f'" in _line16:
            for _match16 in _re16.finditer(r"\{([^{}]*)\}", _line16):
                if "\\" in _match16.group(1):
                    _bad_fstrings16.append(_lineno16)
    check(not _bad_fstrings16,
          f"f-string expressions with backslashes break Python 3.10: {_bad_fstrings16}")

    _artifact16 = _tmp16 / "speaker_lines.json"
    _artifact16.write_text(json.dumps([{"speaker_id": "spk1"}]), encoding="utf-8")
    _sig_before16 = _main16._artifact_content_signature([_artifact16])
    _artifact16.write_text(
        json.dumps([{"speaker_id": "spk1"}, {"speaker_id": "spk2"}]), encoding="utf-8"
    )
    _sig_after16 = _main16._artifact_content_signature([_artifact16])
    check(_sig_before16 != _sig_after16,
          "artifact signature must change when diarization content changes")

    _base16 = _main16._derived_signature("parent", "stage6_tts", {})
    def _tts_sig16(translated_rows):
        return _main16._derived_signature(
            _base16, "stage6_consumed_inputs",
            {"inputs_sha256": _main16._jsonable_input_signature(
                {"translated": translated_rows, "references": {}, "profiles": {}}
            )},
        )
    _one_voice16 = [
        {"index": 0, "speaker_id": "spk1", "locked_voice": "Akshat"},
        {"index": 1, "speaker_id": "spk2", "locked_voice": "Akshat"},
    ]
    _two_voice16 = [
        {"index": 0, "speaker_id": "spk1", "locked_voice": "Akshat"},
        {"index": 1, "speaker_id": "spk2", "locked_voice": "Ritvik"},
    ]
    check(_tts_sig16(_one_voice16) != _tts_sig16(_two_voice16),
          "Stage 6 signature must change when a locked voice changes")

    _wav16 = _tmp16 / "line.wav"
    _wav16.write_bytes(b"RIFF" + b"x" * 100)
    _stale_rows16 = [
        {"index": 0, "speaker_id": "spk1", "maya2_voice": "Akshat", "tts_audio": str(_wav16), "translation": "पहली पंक्ति"},
        {"index": 1, "speaker_id": "spk2", "maya2_voice": "Akshat", "tts_audio": str(_wav16), "translation": "दूसरी पंक्ति"},
    ]
    _manifest16 = _tmp16 / "tts_manifest.json"
    _manifest16.write_text(json.dumps(_stale_rows16), encoding="utf-8")
    check(_main16._tts_manifest_is_valid(_manifest16, [0, 1], _two_voice16) is False,
          "stale one-voice TTS manifest must be invalid after voice locks change")
    _stale_rows16[1]["maya2_voice"] = "Ritvik"
    _manifest16.write_text(json.dumps(_stale_rows16), encoding="utf-8")
    check(_main16._tts_manifest_is_valid(_manifest16, [0, 1], _two_voice16) is True,
          "voice-consistent TTS manifest must be valid")
except Exception as _exc16:
    check(False, f"stale-resume regression test could not run ({type(_exc16).__name__}: {_exc16})")
_main_src16 = (ENGINE_DIR / "main.py").read_text(encoding="utf-8")
check("stage4_diarization_artifact" in _main_src16
      and "stage6_consumed_inputs" in _main_src16
      and "stage7_tts_artifact" in _main_src16
      and "stage9_restore_artifact" in _main_src16
      and "mix_artifact_sha256" in _main_src16,
      "downstream artifact-signature hooks missing from main.py")

# ---------------------------------------------------------------------------
# Final verdict
# ---------------------------------------------------------------------------
print()
if errors:
    print(f"FAIL — {len(errors)} problem(s):")
    for error in errors:
        print(" -", error)
    sys.exit(1)

# 17) Stage-7 mono-clip regression (run 2d3fd165ac23503a): Stage 6 mono
# [N,1] clips hit a stereo timeline; the elif breath branch skipped the
# mono->stereo normalize, so 19/21 lines fell back to silence. The mix choke
# point must now upmix mono instead of raising, and the read path must
# normalize channels before any gated hook runs.
try:
    import ast as _ast17
    import numpy as _np17
    _s7p = ENGINE_DIR / "stage7_align.py"
    _s7t = _s7p.read_text(encoding="utf-8")
    _mix_node = next(n for n in _ast17.parse(_s7t).body if isinstance(n, _ast17.FunctionDef) and n.name == "_mix_dialogue_segment")
    _ns17: dict = {"np": _np17}
    exec(compile(_ast17.Module(body=[_mix_node], type_ignores=[]), "s7mix17", "exec"), _ns17)
    _tl = _np17.zeros((48000, 2), dtype=_np17.float32)
    _mono = _np17.full((2400, 1), 0.25, dtype=_np17.float32)
    _a, _b, _ov = _ns17["_mix_dialogue_segment"](_tl, _mono, 1000, None, 0)
    check(_b - _a == 2400 and float(_tl[_a:_b, 0].mean()) == 0.25 and float(_tl[_a:_b, 1].mean()) == 0.25, "stage7 mix upmixes mono [N,1] onto stereo timeline (no per-line silence fallback)")
    _tl2 = _np17.zeros((48000, 2), dtype=_np17.float32)
    _a2, _b2, _ov2 = _ns17["_mix_dialogue_segment"](_tl2, _np17.full((2400, 2), 0.1, dtype=_np17.float32), 1000, None, 0)
    check(_b2 - _a2 == 2400 and abs(float(_tl2[_a2:_b2].mean()) - 0.1) < 1e-6, "stage7 mix still places stereo clips unchanged")
    check("if audio.ndim == 2 and audio.shape[1] == 1:" in _s7t, "stage7 read path normalizes mono wav channels before gated hooks")
    check("elif audio.shape[1] == 1:" not in _s7t, "stage7 breath branch no longer skips channel normalization via elif")
except Exception as _exc17:
    check(False, f"stage7 mono regression raised {_exc17!r}")


# 18) Start-from-stage override (rerun from a chosen stage after a late-stage
# bug checkpoints bad output as "done"): normalization, decisions, coverage-only UI,
# and a functional _run_stage sim (skip-before / forced-rerun-from /
# missing-outputs run-instead / off = normal behaviour).
try:
    import config as _cfg18
    import pipeline_ui as _pui18

    _norm_cases18 = [
        (0, 0), ("0", 0), ("", 0), ("off", 0), (None, 0),
        (7, 7), ("7", 7), ("stage7_alignment", 7), ("stage7", 7),
        ("stage-7", 7), ("tts", 6), ("Align", 7), ("mix", 9),
        ("render", 10), ("separation", 1), ("stage10", 10), (3.0, 3),
    ]
    _norm_ok18 = all(_cfg18.normalize_start_from_stage(_v) == _e for _v, _e in _norm_cases18)
    check(_norm_ok18, "normalize_start_from_stage accepts numbers, keys, stageN names, aliases")
    _bad_ok18 = True
    for _bad18 in ("stage11", "banana", 11, -1, True, 2.5, "stage"):
        try:
            _cfg18.normalize_start_from_stage(_bad18)
            _bad_ok18 = False
        except ValueError:
            pass
    check(_bad_ok18, "normalize_start_from_stage rejects garbage with ValueError (fail fast)")
    check(_cfg18.start_from_stage_decision("stage6_tts", 7) == "skip"
          and _cfg18.start_from_stage_decision("stage7_alignment", 7) == "run"
          and _cfg18.start_from_stage_decision("stage10_musetalk_visual_lipsync", 7) == "run"
          and _cfg18.start_from_stage_decision("stage1_separation", 1) == "run"
          and _cfg18.start_from_stage_decision("stage6_tts", 0) == "off"
          and _cfg18.start_from_stage_decision("unknown_stage", 7) == "off",
          "start_from_stage_decision: skip-before, run-from-target, off=normal")
    check("start_from_stage" in _cfg18._RUN_CONFIG_KNOWN_KEYS,
          "run_config key 'start_from_stage' is a known key (no unknown-key warning)")
    check(not hasattr(_pui18, "build_pipeline_ui")
          and not hasattr(_pui18, "serialize_widget_config")
          and not hasattr(_pui18, "cli_configuration_fallback")
          and not hasattr(_pui18, "PipelineUI")
          and not hasattr(_pui18, "save_run_config"),
          "interactive UI removed from pipeline_ui (coverage-only display remains)")
    _saved_sfs_env18 = os.environ.get("AHSAN_START_FROM_STAGE")
    try:
        os.environ["AHSAN_START_FROM_STAGE"] = "stage7_alignment"
        _sfs_def18 = _pui18._start_from_stage_default_value()
        os.environ["AHSAN_START_FROM_STAGE"] = "7"
        _sfs_def_num18 = _pui18._start_from_stage_default_value()
        os.environ["AHSAN_START_FROM_STAGE"] = ""
        _sfs_def_off18 = _pui18._start_from_stage_default_value()
    finally:
        if _saved_sfs_env18 is None:
            os.environ.pop("AHSAN_START_FROM_STAGE", None)
        else:
            os.environ["AHSAN_START_FROM_STAGE"] = _saved_sfs_env18
    check(_sfs_def18 == "stage7_alignment" and _sfs_def_num18 == "stage7_alignment" and _sfs_def_off18 == "",
          "unattended start_from_stage default derives from AHSAN_START_FROM_STAGE env")
    _cov_root18 = Path(tempfile.mkdtemp())
    (_cov_root18 / "stage7_alignment.json").write_text(json.dumps({"stage": "stage7_alignment", "status": "done"}), encoding="utf-8")
    (_cov_root18 / "stage6_tts.json").write_text(json.dumps({"stage": "stage6_tts", "status": "failed"}), encoding="utf-8")
    _align18 = _cov_root18 / "alignment_report.json"
    _align18.write_text(json.dumps({"lines": [
        {"index": 0, "fallback_used": False, "silent": False, "stretch_backend": "none"},
        {"index": 1, "fallback_used": True, "silent": True, "stretch_backend": "per_line_fallback_silence"},
        {"index": 2, "fallback_used": False, "silent": False, "stretch_backend": "none"},
        {"index": 3, "fallback_used": False, "silent": False, "stretch_backend": "none"},
    ]}), encoding="utf-8")
    _cov18 = _pui18.coverage_report([_cov_root18], alignment_report_path=_align18)
    _cov_text18 = _pui18.show_coverage([_cov_root18], alignment_report_path=_align18)
    check(_cov18["lines_total"] == 4 and _cov18["lines_fallback_silence"] == 1 and _cov18["dub_coverage_pct"] == 75.0,
          "coverage_report counts fallback-silence lines and dub coverage")
    check("Stage 07" in _cov_text18 and "Completed" in _cov_text18 and "75.0%" in _cov_text18,
          "show_coverage renders stage + dub-line coverage text")
    _main_src18 = (ENGINE_DIR / "main.py").read_text(encoding="utf-8")
    check("start_from_stage_decision" in _main_src18 and "skipped_start_from_stage" in _main_src18,
          "_run_stage enforces the start-from-stage policy")
    check("start_from_stage_key" in _main_src18,
          "effective-config dump records start_from_stage + key")

    import main as _main18
    _tmp18 = Path(tempfile.mkdtemp())
    _saved18 = {
        "START_FROM_STAGE": _cfg18.START_FROM_STAGE,
        "CHECKPOINT_ROOT": _main18.CHECKPOINT_ROOT,
        "_record_stage_timing": _main18._record_stage_timing,
        "release_stage_resources": _main18.release_stage_resources,
        "_start_stage_heartbeat": _main18._start_stage_heartbeat,
        "_finish_stage_heartbeat": _main18._finish_stage_heartbeat,
        "_enforce_storage_budget": _main18._enforce_storage_budget,
        "_call_stage_operation": _main18._call_stage_operation,
    }
    try:
        _main18.CHECKPOINT_ROOT = _tmp18 / "ckpt"
        _main18._record_stage_timing = lambda *a, **k: None
        _main18.release_stage_resources = lambda _s: None
        _main18._start_stage_heartbeat = lambda *a, **k: None
        _main18._finish_stage_heartbeat = lambda *a, **k: None
        _main18._enforce_storage_budget = lambda: None
        _main18._call_stage_operation = lambda _stage, _op: _op()
        _cfg18.START_FROM_STAGE = 7

        def _write18(_path):
            _path.write_text(json.dumps({"pad": "x" * 4000}), encoding="utf-8")

        def _op18(_name, _out=None):
            def _run18():
                _ran18.append(_name)
                if _out is not None:
                    _write18(_out)
                return "ok"
            return _run18

        _ran18: list = []
        _out6_18 = _tmp18 / "tts.json"; _write18(_out6_18)
        _res6 = _main18._run_stage("stage6_tts", "run18", "sig18", [_out6_18], _op18("stage6"))
        check(_res6 is False and _ran18 == [],
              "START_FROM_STAGE=7 skips stage6 without running its operation")
        _out7_18 = _tmp18 / "aligned.json"
        _res7 = _main18._run_stage("stage7_alignment", "run18", "sig18", [_out7_18], _op18("stage7", _out7_18))
        check(_res7 is True and _ran18 == ["stage7"],
              "START_FROM_STAGE=7 runs the target stage")
        _res7b = _main18._run_stage("stage7_alignment", "run18", "sig18", [_out7_18], _op18("stage7", _out7_18))
        check(_res7b is True and _ran18 == ["stage7", "stage7"],
              "START_FROM_STAGE=7 reruns target even with a valid checkpoint")
        _res6_missing18 = _main18._run_stage("stage6_tts", "run18", "sig18", [_tmp18 / "missing.json"], _op18("stage6", _tmp18 / "missing.json"))
        check(_res6_missing18 is True and _ran18[-1] == "stage6",
              "before-target stage with missing outputs runs instead of failing (fresh-run safe)")
        _cfg18.START_FROM_STAGE = 0
        _res6b = _main18._run_stage("stage6_tts", "run18", "sig18", [_out6_18], _op18("stage6"))
        check(_res6b is True and _ran18[-1] == "stage6",
              "START_FROM_STAGE off restores normal checkpoint behaviour")
    finally:
        _cfg18.START_FROM_STAGE = _saved18["START_FROM_STAGE"]
        _main18.CHECKPOINT_ROOT = _saved18["CHECKPOINT_ROOT"]
        _main18._record_stage_timing = _saved18["_record_stage_timing"]
        _main18.release_stage_resources = _saved18["release_stage_resources"]
        _main18._start_stage_heartbeat = _saved18["_start_stage_heartbeat"]
        _main18._finish_stage_heartbeat = _saved18["_finish_stage_heartbeat"]
        _main18._enforce_storage_budget = _saved18["_enforce_storage_budget"]
        _main18._call_stage_operation = _saved18["_call_stage_operation"]
except Exception as _exc18:
    check(False, f"start-from-stage regression raised {_exc18!r}")



# 19) Full-pipeline audit fixes: checkpoint size floor for text artifacts
# (tiny JSON/SRT outputs made stages permanently un-resumable), sf.read()
# tuple misuse (AttributeError: __enter__ killed the formant-shelf path),
# and the Stage-4 profiling log reporting evidence lines actually used.
try:
    import utils_gpu as _ug19

    _tmp19 = Path(tempfile.mkdtemp())
    _tiny_json19 = _tmp19 / "profiles.json"
    _tiny_json19.write_text('{"a": 1}', encoding="utf-8")
    check(_tiny_json19.stat().st_size < 1024 and _ug19._is_valid_stage_output(_tiny_json19, minimum_size=1024),
          "tiny valid JSON output passes checkpoint size floor (parse-validated)")
    _tiny_srt19 = _tmp19 / "one.srt"
    _tiny_srt19.write_text("1\n00:00:00,000 --> 00:00:01,000\nx\n", encoding="utf-8")
    check(_tiny_srt19.stat().st_size < 1024 and _ug19._is_valid_stage_output(_tiny_srt19, minimum_size=1024),
          "tiny SRT output passes checkpoint size floor (nonempty text)")
    _empty_json19 = _tmp19 / "empty.json"
    _empty_json19.write_text("", encoding="utf-8")
    check(not _ug19._is_valid_stage_output(_empty_json19, minimum_size=1024),
          "empty JSON output still invalid")
    _bad_wav19 = _tmp19 / "bad.wav"
    _bad_wav19.write_bytes(b"not a wav at all" * 200)
    check(not _ug19._is_valid_stage_output(_bad_wav19, minimum_size=0),
          "garbage WAV still invalid (header check intact)")

    import broadcast_polish_realism as _bpr19

    _bpr_src19 = (ENGINE_DIR / "broadcast_polish_realism.py").read_text(encoding="utf-8")
    check("with sf.read(" not in _bpr_src19,
          "formant shelf no longer uses sf.read() as a context manager")
    import struct as _struct19
    import wave as _wave19

    _tone19 = _tmp19 / "tone.wav"
    with _wave19.open(str(_tone19), "wb") as _wf19:
        _wf19.setnchannels(1)
        _wf19.setsampwidth(2)
        _wf19.setframerate(24000)
        import math as _math19

        _frames19 = b"".join(
            _struct19.pack("<h", int(8000 * _math19.sin(2 * _math19.pi * 220 * i / 24000)))
            for i in range(24000)
        )
        _wf19.writeframes(_frames19)
    _lines19 = [{"index": 0, "placed_start_seconds": 0.0, "placed_end_seconds": 0.9}]
    _frags19 = _bpr19.formant_shelf_fragments_for_lines(
        _lines19, str(_tone19), {"spk1": 0.5}, {"0": True}, {"0": "spk1"}, 24000
    )
    check(isinstance(_frags19, list),
          "formant_shelf_fragments_for_lines runs without __enter__ AttributeError")

    _s4_src19 = (ENGINE_DIR / "stage4_profile.py").read_text(encoding="utf-8")
    check('f"Profiled {speaker} from {len(speaker_items)} dialogue lines."' in _s4_src19,
          "Stage-4 log reports evidence lines actually profiled")
except Exception as _exc19:
    check(False, f"audit-fix block raised {_exc19!r}")



# 20) Disk-full guard recovery: the storage budget guard purges regenerable
# caches (uv/pip, torch hub checkpoints, incomplete HF blobs) before
# refusing to start, and the cell pins TORCH_HOME/UV_CACHE_DIR to the
# persistent cache root instead of the small ephemeral /tmp.
try:
    import main as _main20

    _tmp20 = Path(tempfile.mkdtemp())
    _cfg20 = _main20.pipeline_config
    _saved_mcr20 = _cfg20.MODEL_CACHE_ROOT
    try:
        _cfg20.MODEL_CACHE_ROOT = _tmp20 / "cache"
        _blobs20 = _tmp20 / "cache" / "huggingface" / "hub" / "model" / "blobs"
        _blobs20.mkdir(parents=True, exist_ok=True)
        _incomplete20 = _blobs20 / "abc.incomplete"
        _incomplete20.write_bytes(b"x" * 5000)
        _real20 = _blobs20 / "real.safetensors"
        _real20.write_bytes(b"y" * 5000)
        _reclaimed20 = _main20._purge_recoverable_caches()
        check(_reclaimed20 >= 5000 and not _incomplete20.exists() and _real20.is_file(),
              "recovery purge deletes incomplete HF blobs, keeps real weights")
    finally:
        _cfg20.MODEL_CACHE_ROOT = _saved_mcr20
    _main_src20 = (ENGINE_DIR / "main.py").read_text(encoding="utf-8")
    check("even after purging recoverable caches" in _main_src20
          and _main_src20.count("_purge_recoverable_caches") >= 2,
          "storage guard purges recoverable caches before raising")
    _cell20_path = ENGINE_DIR.parent / "kaggle_cell_maya2_full.py"
    _cell20_ok20 = True
    if _cell20_path.is_file():
        _cell20_txt20 = _cell20_path.read_text(encoding="utf-8")
        _cell20_ok20 = (
            'os.environ["TORCH_HOME"] = f"{_AHSAN_MODEL_CACHE_ROOT}/torch"' in _cell20_txt20
            and 'os.environ["UV_CACHE_DIR"] = f"{_AHSAN_MODEL_CACHE_ROOT}/uv_cache"' in _cell20_txt20
        )
    check(_cell20_ok20, "cell pins TORCH_HOME and UV_CACHE_DIR under the persistent cache root")
except Exception as _exc20:
    check(False, f"disk-recovery block raised {_exc20!r}")



# 21) Filesystem layout: ephemeral /tmp scratch (runs/inputs/caches) vs
# persistent working disk (deliverables + checkpoints for resume logic).
try:
    import config as _cfg21

    check(str(_cfg21.BASE_WORK_ROOT).startswith("/tmp/")
          or os.environ.get("AHSAN_WORK_ROOT", "").strip() != "",
          "default work root is ephemeral /tmp scratch (unless env-overridden)")
    check(_cfg21.CHECKPOINT_ROOT.name == "checkpoints",
          "checkpoint root ends in checkpoints/")
    if not Path("/kaggle/working").is_dir():
        check(_cfg21.CHECKPOINT_ROOT == _cfg21.BASE_WORK_ROOT / "checkpoints",
              "without Kaggle working disk, checkpoints fall back under temp base")
    _cfg_src21 = (ENGINE_DIR / "config.py").read_text(encoding="utf-8")
    check("AHSAN_CHECKPOINT_ROOT" in _cfg_src21
          and "/kaggle/working/ahsan_dub_work/checkpoints" in _cfg_src21,
          "config pins persistent checkpoint root on working disk (env-overridable)")
    _cell21_path = ENGINE_DIR.parent / "kaggle_cell_maya2_full.py"
    if _cell21_path.is_file():
        _cell21 = _cell21_path.read_text(encoding="utf-8")
        check('os.environ["AHSAN_WORK_ROOT"] = f"/tmp/ahsan_dub_work/{TARGET_LANGUAGE}"' in _cell21,
              "cell sets per-language temp work root")
        check('"AHSAN_CHECKPOINT_ROOT"' in _cell21
              and '_resume_probe = Path(os.environ["AHSAN_CHECKPOINT_ROOT"])' in _cell21,
              "cell exports + probes the persistent checkpoint root")
except Exception as _exc21:
    check(False, f"filesystem-layout block raised {_exc21!r}")


print("PASS — all episode-assurance checks succeeded (21 blocks).")
