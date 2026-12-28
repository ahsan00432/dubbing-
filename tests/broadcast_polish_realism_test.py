"""Round-20 tests: broadcast polish / subtitle sync engines (6 directives).

Covers broadcast_polish_realism helpers, the six config flags, the in-tree
hook presence for engines 1-6 (text-based for heavyweight files), the cell's
four Round-20 surfaces, and the payload/zero-deletion gates against the
Round-19 snapshot.
"""

import ast
import base64
import io
import json
import re
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "ahsan_pipeline"
if str(PIPE) not in sys.path:
    sys.path.insert(0, str(PIPE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import broadcast_polish_realism as bp  # noqa: E402
from config import (  # noqa: E402
    ENABLE_BACKCHANNEL_REACTIONS,
    ENABLE_FORMANT_BRIGHTNESS_GUARD,
    ENABLE_KINSHIP_TITLE_CONSISTENCY,
    ENABLE_PLOSIVE_POP_GUARD,
    ENABLE_SCENE_AMBIENCE_DISSOLVE,
    ENABLE_SUBTITLE_AUDIO_SYNC_GATE,
)

SR = 48000
RNG = np.random.default_rng(2020)

FLAGS = (
    ENABLE_BACKCHANNEL_REACTIONS,
    ENABLE_FORMANT_BRIGHTNESS_GUARD,
    ENABLE_KINSHIP_TITLE_CONSISTENCY,
    ENABLE_PLOSIVE_POP_GUARD,
    ENABLE_SCENE_AMBIENCE_DISSOLVE,
    ENABLE_SUBTITLE_AUDIO_SYNC_GATE,
)


def _read(relpath: str) -> str:
    return (PIPE / relpath).read_text(encoding="utf-8")


def _tone(sec: float, freq: float = 440.0, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(sec * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


class BackchannelTest(unittest.TestCase):
    def test_is_backchannel_text(self):
        self.assertTrue(bp.is_backchannel_text("जी"))
        self.assertTrue(bp.is_backchannel_text("हम्म"))
        self.assertTrue(bp.is_backchannel_text("ठी क है"))
        self.assertTrue(bp.is_backchannel_text("बिल्कुल"))
        self.assertTrue(bp.is_backchannel_text("क्या?"))
        self.assertTrue(bp.is_backchannel_text("सच"))
        self.assertTrue(bp.is_backchannel_text("जी हाँ"))
        self.assertFalse(bp.is_backchannel_text("नमस्ते दोस्तो कैसे हो तुम लोग आज"))
        self.assertFalse(bp.is_backchannel_text(""))
        self.assertFalse(bp.is_backchannel_text(None))

    def test_gain_factor_is_minus_2_5_db(self):
        self.assertAlmostEqual(bp.backchannel_gain_factor(), 10 ** (-2.5 / 20), places=6)

    def test_detect_tags_reactive_turn(self):
        rows = [
            {
                "index": 1,
                "speaker_id": "A",
                "addressed_speaker_id": "B",
                "start": 0.0,
                "end": 3.0,
                "translation": "मैंने कहा था सब ठीक हो जाएगा और तुम चिंता मत करो कभी भी यहाँ",
            },
            {
                "index": 2,
                "speaker_id": "B",
                "addressed_speaker_id": "A",
                "start": 3.1,
                "end": 3.5,
                "translation": "जी",
            },
        ]
        tagged = bp.detect_backchannel_rows(rows)
        self.assertEqual(tagged, [2])
        self.assertTrue(rows[1].get("backchannel_cue"))

    def test_detect_skips_long_slot_or_no_monologue(self):
        long_slot = [
            {
                "index": 1,
                "speaker_id": "A",
                "start": 0.0,
                "end": 1.0,
                "translation": "ठी क है और फिर हम सब चले जाएँगे",
            },
            {
                "index": 2,
                "speaker_id": "B",
                "start": 1.1,
                "end": 2.5,
                "translation": "जी",
            },
        ]
        self.assertEqual(bp.detect_backchannel_rows(long_slot), [])
        no_monologue = [
            {
                "index": 1,
                "speaker_id": "A",
                "start": 0.0,
                "end": 1.0,
                "translation": "बस यहीं रुक जाओ",
            },
            {
                "index": 2,
                "speaker_id": "B",
                "start": 1.1,
                "end": 1.5,
                "translation": "जी",
            },
        ]
        self.assertEqual(bp.detect_backchannel_rows(no_monologue), [])

    def test_candidates_from_segments(self):
        segments = [
            {"speaker": "A", "start": 0.0, "end": 2.5},
            {"speaker": "B", "start": 2.7, "end": 3.2},
        ]
        cands = bp.detect_backchannel_candidates(segments)
        self.assertEqual(len(cands), 1)
        self.assertAlmostEqual(cands[0]["prev_duration_sec"], 2.5, places=3)
        self.assertEqual(bp.detect_backchannel_candidates([]), [])

    def test_windows_from_items_and_duck(self):
        items = [
            {"index": 1, "start": 0.0, "end": 2.0},
            {"index": 2, "start": 2.1, "end": 2.5, "backchannel_cue": True},
        ]
        windows = bp.backchannel_windows_from_items(items)
        self.assertEqual(len(windows), 1)
        audio = np.ones(SR * 3, dtype=np.float32)
        ducked = bp.apply_backchannel_dialogue_duck(audio, SR, [(2.1, 2.5)])
        self.assertEqual(ducked.shape, audio.shape)
        inside = ducked[int(2.25 * SR)]
        outside = ducked[int(1.0 * SR)]
        self.assertLess(inside, 0.85)
        self.assertAlmostEqual(float(outside), 1.0, places=5)
        # Empty windows -> identity.
        same = bp.apply_backchannel_dialogue_duck(audio, SR, [])
        self.assertTrue(np.array_equal(same, audio))

    def test_load_windows_missing_file(self):
        self.assertEqual(bp.load_backchannel_windows("/nonexistent/x.json"), [])


class FormantBrightnessTest(unittest.TestCase):
    def test_brightness_ratio_finite(self):
        value = bp.brightness_ratio_db(_tone(1.0, freq=2500.0), SR)
        self.assertIsNotNone(value)
        self.assertTrue(np.isfinite(value))
        self.assertIsNone(bp.brightness_ratio_db(np.zeros(0, dtype=np.float32), SR))
        self.assertIsNone(bp.brightness_ratio_db(None, SR))

    def test_shelf_delta_gates(self):
        self.assertEqual(bp.compute_formant_shelf_db(10.0, 9.5), 0.0)
        self.assertEqual(bp.compute_formant_shelf_db(10.0, 10.0), 0.0)
        self.assertEqual(bp.compute_formant_shelf_db(6.0, 10.0), -1.5)
        self.assertEqual(bp.compute_formant_shelf_db(20.0, 10.0), 1.5)
        self.assertIsNone(bp.compute_formant_shelf_db(None, 10.0))

    def test_shelf_applies_and_locks_length(self):
        rng = np.random.default_rng(7)
        audio = (rng.standard_normal(SR * 2) * 0.05).astype(np.float32)
        out = bp.apply_formant_shelf(audio, SR, 0.5, 1.5, 1.5)
        self.assertEqual(out.shape, audio.shape)
        self.assertTrue(np.isfinite(out).all())
        untouched = bp.apply_formant_shelf(audio, SR, 0.5, 1.5, 0.0)
        self.assertTrue(np.array_equal(untouched, audio))
        short = bp.apply_formant_shelf(audio, SR, 0.5, 0.51, 1.5)
        self.assertTrue(np.array_equal(short, audio))

    def test_measure_baseline_over_excerpts(self):
        excerpt = _tone(1.0, freq=2500.0, amp=0.1)
        value = bp.measure_brightness_baseline([excerpt, excerpt], SR)
        self.assertIsNotNone(value)
        self.assertTrue(np.isfinite(value))
        self.assertIsNone(bp.measure_brightness_baseline([], SR))

    def test_stage4_and_stage6_hooks(self):
        s4 = _read("stage4_profile.py")
        self.assertIn("ENABLE_FORMANT_BRIGHTNESS_GUARD", s4)
        self.assertIn("measure_brightness_baseline", s4)
        self.assertIn("vocal_brightness_baseline.json", s4)
        s6 = _read("stage6_tts.py")
        self.assertIn("_tr20_write_broadcast_line_flags", s6)
        self.assertEqual(s6.count("_tr20_write_broadcast_line_flags(generated, stage_dir)"), 2)
        self.assertIn("cloned_lines.json", s6)
        self.assertIn("plosive_line_flags.json", s6)

    def test_stage8_shelf_hooks(self):
        s8 = _read("stage8_restore.py")
        self.assertIn("formant_shelf_fragments_for_lines", s8)
        self.assertIn("round20_shelf_graph.json", s8)
        self.assertIn("apply_formant_shelf", s8)


class KinshipTitleTest(unittest.TestCase):
    def test_detect_all_categories(self):
        self.assertEqual(bp.detect_kinship_title("भैया जी"), ("brother", "भैया"))
        self.assertEqual(bp.detect_kinship_title("दीदी यह लीजिए"), ("sister", "दीदी"))
        self.assertEqual(bp.detect_kinship_title("अम्मी ठीक हैं"), ("mother", "अम्मी"))
        self.assertEqual(bp.detect_kinship_title("अब्बू आ रहे हैं"), ("father", "अब्बू"))
        self.assertEqual(bp.detect_kinship_title("जहाँपनाह आदेश दें"), ("royal", "जहाँपनाह"))
        self.assertIsNone(bp.detect_kinship_title("सरल वाक्य है यह"))

    def test_enforce_locks_first_canonical_and_replaces(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel = Path(tmp) / "relationship_honorific_map.json"
            rows = [
                {
                    "index": 1,
                    "speaker_id": "s1",
                    "addressed_speaker_id": "s2",
                    "translation": "भैया यह लीजिए",
                },
                {
                    "index": 2,
                    "speaker_id": "s1",
                    "addressed_speaker_id": "s2",
                    "translation": "भाई जल्दी आओ",
                },
            ]
            res = bp.enforce_kinship_consistency(rows, rel)
            self.assertEqual(res["changed"], 2)
            locks = res["locks"]
            entry = locks["s1 -> s2"]
            self.assertEqual(entry["category"], "brother")
            self.assertEqual(entry["title"], "भाईजान")
            # First row locked (kept as-is on first sighting? variant kept ->
            # replaced only when variant != locked; "भैया" != "भाईजान" so it
            # must have been replaced).
            self.assertEqual(rows[0]["translation"], "भाईजान यह लीजिए")
            self.assertEqual(rows[1]["translation"], "भाईजान जल्दी आओ")
            self.assertTrue(rel.is_file())
            payload = json.loads(rel.read_text(encoding="utf-8"))
            self.assertIn("kinship_titles", payload)
            self.assertEqual(payload["kinship_titles"]["s1 -> s2"]["title"], "भाईजान")

    def test_enforce_empty_rows(self):
        res = bp.enforce_kinship_consistency([], None)
        self.assertEqual(res["changed"], 0)

    def test_prompt_context_uses_locks(self):
        with tempfile.TemporaryDirectory() as tmp:
            rel = Path(tmp) / "relationship_honorific_map.json"
            rel.write_text(
                json.dumps(
                    {
                        "kinship_titles": {
                            "a -> b": {"category": "brother", "title": "भाईजान"}
                        }
                    }
                ),
                encoding="utf-8",
            )
            ctx = bp.kinship_prompt_context("a", "b", rel)
            self.assertIn("kinship_title_context", ctx)
            self.assertIn("भाईजान", ctx["kinship_title_context"])
            self.assertEqual(bp.kinship_prompt_context("x", "y", rel), {})

    def test_hooks_present(self):
        s5 = _read("stage5_translate.py")
        self.assertIn("kinship_prompt_context", s5)
        self.assertIn("enforce_kinship_consistency", s5)
        self.assertIn("ENABLE_KINSHIP_TITLE_CONSISTENCY", s5)
        tp = _read("theatrical_postprod.py")
        self.assertIn("def update_kinship_titles", tp)
        self.assertIn('"kinship_titles"', tp)


class PlosiveGuardTest(unittest.TestCase):
    def test_has_plosive_burst(self):
        self.assertTrue(bp.has_plosive_burst("फिर से आना"))
        self.assertTrue(bp.has_plosive_burst("धीरे बोलो"))
        self.assertTrue(bp.has_plosive_burst("پھول کھلا"))
        self.assertTrue(bp.has_plosive_burst("کھانا"))
        self.assertFalse(bp.has_plosive_burst("सरल वाक्य है"))
        self.assertFalse(bp.has_plosive_burst(""))

    def test_guard_reduces_burst_and_keeps_shape(self):
        # Low-frequency rumble floor + a loud 120 Hz burst segment.
        base = (RNG.standard_normal(SR * 3) * 0.002).astype(np.float32)
        t = np.arange(SR) / SR
        burst = (0.3 * np.sin(2 * np.pi * 120.0 * t)).astype(np.float32)
        audio = base.copy()
        audio[SR : 2 * SR] += burst
        out = bp.plosive_burst_guard(audio, SR)
        self.assertEqual(out.shape, audio.shape)
        self.assertTrue(np.isfinite(out).all())
        before = float(np.abs(audio[SR + 1000 : 2 * SR - 1000]).mean())
        after = float(np.abs(out[SR + 1000 : 2 * SR - 1000]).mean())
        self.assertLess(after, before)
        # Quiet region outside the trigger stays essentially untouched.
        self.assertLess(
            float(np.abs(out[: SR // 2] - audio[: SR // 2]).mean()), 1e-4
        )

    def test_guard_window_scoped(self):
        base = (RNG.standard_normal(SR * 2) * 0.002).astype(np.float32)
        t = np.arange(SR) / SR
        base[SR : 2 * SR] += (0.3 * np.sin(2 * np.pi * 120.0 * t)).astype(np.float32)
        scoped = bp.plosive_burst_guard(base, SR, windows=[(0.0, 0.5)])
        self.assertEqual(scoped.shape, base.shape)
        # The burst at 1.0-2.0 s is outside the window -> untouched there.
        self.assertLess(
            float(np.abs(scoped[SR + 500 : 2 * SR - 500] - base[SR + 500 : 2 * SR - 500]).mean()),
            1e-4,
        )

    def test_guard_never_raises(self):
        same = bp.plosive_burst_guard(None, SR)
        self.assertIsNone(same)
        same2 = bp.plosive_burst_guard(_tone(0.2), 0)
        self.assertIsNotNone(same2)

    def test_stage8_hooks(self):
        s8 = _read("stage8_restore.py")
        self.assertIn("guard_plosive_bursts_file", s8)
        self.assertIn("round20_plosive_guarded.json", s8)
        self.assertIn("plosive_guard_windows", s8)
        self.assertIn("_apply_studio_mix_chain(restored, restored_rate", s8)


class SceneDissolveTest(unittest.TestCase):
    def test_cross_dissolve_shape_and_blend(self):
        n = SR // 2
        a = np.ones(n, dtype=np.float32)
        b = np.full(n, 0.0, dtype=np.float32)
        bed = np.concatenate([a, b]).astype(np.float32)
        boundary = n
        out = bp.equal_power_cross_dissolve(bed, boundary, SR, ms=120.0)
        self.assertEqual(out.shape, bed.shape)
        # Before the window: untouched.
        win = int(0.12 * SR)
        self.assertTrue(np.allclose(out[: boundary - win], 1.0))
        # After the dissolve region: untouched (zeros).
        self.assertTrue(np.allclose(out[boundary + win :], 0.0))
        # Inside: equal-power blend of 1.0 and 0.0 -> cos(theta) in (0, 1).
        mid = out[boundary + win // 2]
        self.assertLess(float(mid), 1.0)
        self.assertGreater(float(mid), 0.0)
        # Power conservation at the midpoint: cos^2 + sin^2 = 1 with a=1,b=0.
        theta = np.linspace(0.0, np.pi / 2.0, win)
        expected = (1.0 * np.cos(theta) + 0.0 * np.sin(theta))[win // 2]
        self.assertAlmostEqual(float(mid), float(expected), places=5)

    def test_apply_counts_boundaries_and_bounds(self):
        bed = (RNG.standard_normal(SR * 4) * 0.003).astype(np.float32)
        original = bed.copy()
        applied = bp.apply_scene_cross_dissolve(bed, [(1.9, 2.1)], SR)
        self.assertEqual(applied, 1)
        # Out-of-range boundary -> no crash, zero applied.
        self.assertEqual(bp.apply_scene_cross_dissolve(original, [(90.0, 91.0)], SR), 0)
        self.assertEqual(bp.apply_scene_cross_dissolve(original, [], SR), 0)

    def test_dissolve_never_raises(self):
        self.assertIsNone(bp.equal_power_cross_dissolve(None, 10, SR))
        self.assertEqual(bp.apply_scene_cross_dissolve(None, [(0.0, 0.1)], SR), 0)

    def test_stage9_hooks(self):
        s9 = _read("stage9_mix.py")
        self.assertIn("ENABLE_SCENE_AMBIENCE_DISSOLVE", s9)
        self.assertIn("apply_scene_cross_dissolve", s9)
        self.assertIn("load_scene_boundaries", s9)
        self.assertIn("tr20_e5_fenced_dialogue.wav", s9)


class SubtitleSyncGateTest(unittest.TestCase):
    def _write_srt(self, path: Path) -> None:
        path.write_text(
            "1\n00:00:00,000 --> 00:00:00,400\nFirst cue\n\n"
            "2\n00:00:00,300 --> 00:00:00,900\nSecond cue\n",
            encoding="utf-8",
        )

    def test_remap_applies_placements_and_rules(self):
        with tempfile.TemporaryDirectory() as tmp:
            srt = Path(tmp) / "translated_dub.srt"
            self._write_srt(srt)
            placements = {
                "1": {"placed_start_sec": 0.0, "placed_end_sec": 0.5},
                "2": {"placed_start_sec": 0.4, "placed_end_sec": 0.9},
            }
            report = bp.remap_srt_to_placements(srt, placements)
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["remapped"], 2)
            text = srt.read_text(encoding="utf-8")
            # Cue 1 stretched to the 0.70 s minimum; cue 2 pushed to
            # prev_end + 0.01 s with its own minimum duration.
            self.assertIn("00:00:00,000 --> 00:00:00,700", text)
            self.assertIn("00:00:00,710 --> 00:00:01,410", text)

    def test_remap_missing_placements_keeps_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            srt = Path(tmp) / "translated_dub.srt"
            self._write_srt(srt)
            before = srt.read_text(encoding="utf-8")
            report = bp.remap_srt_to_placements(srt, None)
            self.assertEqual(report["status"], "missing_placements")
            self.assertEqual(srt.read_text(encoding="utf-8"), before)

    def test_remap_missing_file_and_garbage(self):
        report = bp.remap_srt_to_placements("/nonexistent/x.srt", {"1": (0.0, 1.0)})
        self.assertEqual(report["status"], "missing_file")
        with tempfile.TemporaryDirectory() as tmp:
            srt = Path(tmp) / "bad.srt"
            srt.write_text("not an srt at all", encoding="utf-8")
            report2 = bp.remap_srt_to_placements(srt, {"1": {"placed_start_sec": 0.0, "placed_end_sec": 1.0}})
            self.assertIn(report2["status"], {"no_cues", "fallback"})

    def test_time_roundtrip(self):
        stamp = bp.format_srt_time(3661.5)
        self.assertEqual(stamp, "01:01:01,500")
        self.assertAlmostEqual(bp.parse_srt_time("01:01:01,500"), 3661.5, places=3)
        self.assertIsNone(bp.parse_srt_time("junk"))

    def test_collect_placements(self):
        items = [
            {"index": 1, "start": 0.0, "end": 1.2},
            {"index": 2, "start": -1.0, "end": 1.0},
            {"index": 3, "start": 1.4, "end": 2.0},
        ]
        placed = bp.collect_placements(items)
        self.assertEqual(set(placed), {"1", "3"})
        self.assertEqual(placed["1"]["placed_end_sec"], 1.2)

    def test_gate_report_missing_placements(self):
        report = bp.subtitle_sync_gate_report("/nonexistent/dir", "/nonexistent.wav", 10.0)
        self.assertEqual(report["status"], "missing_placements")

    def test_stage7_stage9_final_srt_hooks(self):
        s7 = _read("stage7_align.py")
        self.assertIn("placed_start_sec", s7)
        self.assertIn("placement_source", s7)
        self.assertIn("remap_srt_to_placements", s7)
        self.assertIn("backchannel_windows.json", s7)
        self.assertIn("round20_backchannel_gain.json", s7)
        s9 = _read("stage9_mix.py")
        self.assertIn("subtitle_sync_gate_report", s9)
        fs = _read("final_srt_stage.py")
        self.assertIn("def remap_srt_to_placements", fs)
        self.assertIn("min_duration_sec", fs)


class FlagsAndCellTest(unittest.TestCase):
    def test_six_flags_default_on(self):
        self.assertEqual(len(FLAGS), 6)
        # User profile (ducking OFF): backchannel reactions default OFF;
        # the other five Round-20 engines stay default ON.
        self.assertFalse(ENABLE_BACKCHANNEL_REACTIONS)
        self.assertTrue(all(f for f in FLAGS if f is not ENABLE_BACKCHANNEL_REACTIONS))

    def test_tr20_flag_env_override(self):
        import os

        import config

        old = os.environ.get("AHSAN_ENABLE_BACKCHANNEL_REACTIONS")
        try:
            os.environ["AHSAN_ENABLE_BACKCHANNEL_REACTIONS"] = "0"
            self.assertFalse(config._tr20_flag("AHSAN_ENABLE_BACKCHANNEL_REACTIONS"))
            os.environ["AHSAN_ENABLE_BACKCHANNEL_REACTIONS"] = "1"
            self.assertTrue(config._tr20_flag("AHSAN_ENABLE_BACKCHANNEL_REACTIONS"))
            del os.environ["AHSAN_ENABLE_BACKCHANNEL_REACTIONS"]
            self.assertTrue(config._tr20_flag("AHSAN_ENABLE_BACKCHANNEL_REACTIONS"))
        finally:
            if old is not None:
                os.environ["AHSAN_ENABLE_BACKCHANNEL_REACTIONS"] = old

    def test_stage2_stage5_stage7_engine_hooks(self):
        s2 = _read("stage2_prepare.py")
        self.assertIn("detect_backchannel_candidates", s2)
        self.assertIn("backchannel_candidates.json", s2)
        s5 = _read("stage5_translate.py")
        self.assertIn("detect_backchannel_rows", s5)
        self.assertIn("backchannel_cue", s5)
        s7 = _read("stage7_align.py")
        self.assertIn("backchannel_gain_factor", s7)
        self.assertIn("round20_backchannel_gain_db", s7)

    def test_duck_release_hook(self):
        s9 = _read("stage9_mix.py")
        self.assertIn("BACKCHANNEL_DUCK_RELEASE_MS", s9)
        self.assertIn("_tr20_release_alpha", s9)
        self.assertIn("_tr20_bc_windows", s9)


class CellAndPayloadTest(unittest.TestCase):
    CELL = ROOT / "kaggle_cell_maya2_full.py"

    @classmethod
    def setUpClass(cls):
        if not cls.CELL.is_file():
            raise unittest.SkipTest("cell file absent")
        cls.text = cls.CELL.read_text(encoding="utf-8")

    def test_top_level_flags(self):
        # User profile (ducking OFF): backchannel defaults OFF ("0");
        # the other five Round-20 engines keep default ON ("1").
        for name in (
            "ENABLE_FORMANT_BRIGHTNESS_GUARD",
            "ENABLE_KINSHIP_TITLE_CONSISTENCY",
            "ENABLE_PLOSIVE_POP_GUARD",
            "ENABLE_SCENE_AMBIENCE_DISSOLVE",
            "ENABLE_SUBTITLE_AUDIO_SYNC_GATE",
        ):
            self.assertIn(f'{name} = _theatrical_flag("{name}", "1")', self.text)
        self.assertIn(
            'ENABLE_BACKCHANNEL_REACTIONS = _theatrical_flag("ENABLE_BACKCHANNEL_REACTIONS", "0")',
            self.text,
        )

    def test_env_sync(self):
        for name in (
            "ENABLE_BACKCHANNEL_REACTIONS",
            "ENABLE_FORMANT_BRIGHTNESS_GUARD",
            "ENABLE_KINSHIP_TITLE_CONSISTENCY",
            "ENABLE_PLOSIVE_POP_GUARD",
            "ENABLE_SCENE_AMBIENCE_DISSOLVE",
            "ENABLE_SUBTITLE_AUDIO_SYNC_GATE",
        ):
            self.assertIn(
                f'os.environ["AHSAN_{name}"] = "1" if {name} else "0"', self.text
            )

    def test_run_config_keys(self):
        for key in (
            "enable_backchannel_reactions",
            "enable_formant_brightness_guard",
            "enable_kinship_title_consistency",
            "enable_plosive_pop_guard",
            "enable_scene_ambience_dissolve",
            "enable_subtitle_audio_sync_gate",
        ):
            self.assertIn(f'"{key}":', self.text)

    def test_card_section(self):
        self.assertIn("Broadcast polish & subtitle sync (Round 20)", self.text)
        for label in (
            "Backchannel reactions",
            "Formant brightness guard",
            "Kinship title consistency",
            "Plosive pop guard",
            "Scene ambience dissolve",
            "Subtitle audio sync gate",
        ):
            self.assertIn(f'row("{label}"', self.text)

    def test_cell_compiles(self):
        compile(self.text, str(self.CELL), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)

    def test_payload_68_files(self):
        m = re.search(r"payload\s*=\s*\(\s*\"\"\"(.*?)\"\"\"", self.text, re.S)
        if not m:
            self.skipTest("payload not found")
        blob = re.sub(r"\s+", "", m.group(1))
        data = base64.b64decode(blob)
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            names = zf.namelist()
        self.assertGreaterEqual(len(names), 68, len(names))
        self.assertIn("broadcast_polish_realism.py", names)
        self.assertIn("tests/broadcast_polish_realism_test.py", names)

    def test_manifest_entries(self):
        manifest = (ROOT / "build_kaggle_cell.py").read_text(encoding="utf-8")
        self.assertIn('"broadcast_polish_realism.py",', manifest)
        self.assertIn(
            '("tests/broadcast_polish_realism_test.py", TESTS / "broadcast_polish_realism_test.py"),',
            manifest,
        )

    def test_zero_deletion_vs_r19(self):
        import io as _io

        snap_dir = ROOT / "r19_payload_snapshot"
        symbols_path = ROOT / "r19_symbols.json"
        if not snap_dir.is_dir() or not symbols_path.is_file():
            self.skipTest("r19 snapshot/symbols absent")
        m = re.search(r"payload\s*=\s*\(\s*\"\"\"(.*?)\"\"\"", self.text, re.S)
        if not m:
            self.skipTest("payload not found")
        blob = re.sub(r"\s+", "", m.group(1))
        data = base64.b64decode(blob)
        baseline = json.loads(symbols_path.read_text(encoding="utf-8"))
        with zipfile.ZipFile(_io.BytesIO(data)) as zf:
            for name, expected in baseline.items():
                self.assertIn(name, zf.namelist(), name)
                new_src = zf.read(name).decode("utf-8")
                new_names = set(_top_level_names(new_src))
                for sym in expected:
                    self.assertIn(sym, new_names, f"{name}:{sym}")


def _top_level_names(src: str) -> set:
    tree = ast.parse(src)
    names: set = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if alias.name != "*":
                    names.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
                elif isinstance(target, (ast.Tuple, ast.List)):
                    for elt in target.elts:
                        if isinstance(elt, ast.Name):
                            names.add(elt.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
    return names


if __name__ == "__main__":
    unittest.main()
