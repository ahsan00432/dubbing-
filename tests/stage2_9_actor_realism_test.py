"""Round-17 Stage 2-9 tests: actor-performance & psychoacoustic realism."""

import importlib.util
import json
import sys
import unittest
from pathlib import Path

import numpy as np

STAGE2_9_DIR = Path(__file__).resolve().parents[1] / "ahsan_pipeline"
if str(STAGE2_9_DIR) not in sys.path:
    sys.path.insert(0, str(STAGE2_9_DIR))
if str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import stage2_9_actor_realism  # noqa: E402
from config import (  # noqa: E402
    ENABLE_ADAPTIVE_SPEAKER_DYNAMICS,
    ENABLE_CHARACTER_GRAVITY_EQ,
    ENABLE_CONSPIRACY_INTIMACY_MODE,
    ENABLE_QA_MELODY_COUPLING,
    ENABLE_TURN_TAKING_MOMENTUM,
    ENABLE_VOCAL_STRAIN_SIMULATOR,
    ENABLE_VOCODER_RING_TAMER,
    ENABLE_ASPIRATION_PROTECT_STRETCH,
)


SR = 48000
RNG = np.random.default_rng(3301)


def _tone(sec: float, freq: float = 180.0) -> np.ndarray:
    t = np.arange(int(sec * SR)) / SR
    x = 0.3 * np.sin(2 * np.pi * freq * t) + 0.15 * np.sin(2 * np.pi * 2 * freq * t)
    return np.stack([x, x], axis=1).astype(np.float32)


class Stage29ActorRealismTest(unittest.TestCase):
    maxDiff = None

    # ---------------- module + flags ----------------
    def test_module_imports_and_flags(self):
        self.assertTrue(hasattr(stage2_9_actor_realism, "__all__"))
        for flag in (
            ENABLE_VOCAL_STRAIN_SIMULATOR,
            ENABLE_TURN_TAKING_MOMENTUM,
            ENABLE_ASPIRATION_PROTECT_STRETCH,
            ENABLE_CHARACTER_GRAVITY_EQ,
            ENABLE_CONSPIRACY_INTIMACY_MODE,
            ENABLE_VOCODER_RING_TAMER,
            ENABLE_QA_MELODY_COUPLING,
            ENABLE_ADAPTIVE_SPEAKER_DYNAMICS,
        ):
            self.assertIsInstance(flag, bool)

    def test_round17_import_invariance(self):
        config_path = STAGE2_9_DIR / "config.py"
        original = config_path.read_bytes()
        spec = importlib.util.spec_from_file_location("_cfg_probe_r17", config_path)
        try:
            module = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(module)
        finally:
            config_path.write_bytes(original)

    def test_round17_card_section(self):
        cell_candidates = [
            Path("/home/user/kaggle_cell_maya2_full.py"),
            Path(__file__).resolve().parents[1] / "kaggle_cell_maya2_full.py",
        ]
        cell_src = None
        for cand in cell_candidates:
            if cand.is_file():
                cell_src = cand.read_text(encoding="utf-8")
                break
        self.assertIsNotNone(cell_src, "kaggle cell file not present")
        self.assertIn("Actor & psychoacoustic realism (Round 17)", cell_src)
        for label in (
            "Vocal strain simulator",
            "Turn-taking momentum",
            "Aspiration-protected stretch",
            "Character gravity EQ",
            "Conspiracy intimacy",
            "Vocoder ring tamer",
            "QA melody coupling",
            "Adaptive speaker dynamics",
        ):
            self.assertIn(label, cell_src)
        # every prior section remains intact
        self.assertIn("Cinematic realism (Round 16)", cell_src)
        self.assertIn("Theatrical realism (Round 15)", cell_src)
        self.assertIn("Perceptual & speed realism (Round 13)", cell_src)
        self.assertIn("Acoustic & linguistic mastery (Round 14)", cell_src)

    def test_stage_list_and_out_of_scope_untouched(self):
        # zero-deletion sentinels: main.py still imports every stage in
        # order, and Stage 1 / Stage 10 carry no Round-17 code.
        main_src = (STAGE2_9_DIR / "main.py").read_text(encoding="utf-8")
        order = [
            "from stage1_separate import run",
            "from stage2_prepare import run",
            "from stage3_diarize import",
            "from stage4_profile import run",
            "from stage5_translate import (",
            "from stage6_tts import run",
            "from stage7_align import run",
            "from stage8_restore import run",
            "from stage9_mix import run",
        ]
        positions = [main_src.index(needle) for needle in order]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("from stage10_lipsync import run", main_src)
        s1 = (STAGE2_9_DIR / "stage1_separate.py").read_text(encoding="utf-8")
        s10 = (STAGE2_9_DIR / "stage10_lipsync.py").read_text(encoding="utf-8")
        self.assertNotIn("Round-17", s1)
        self.assertNotIn("Round-17", s10)
        self.assertIn("def run", s1)
        self.assertIn("ENABLE_VISUAL_LIPSYNC", s10)

    # ---------------- engine 1: strain ----------------
    def test_strain_measure_flutter_gasp(self):
        seg = np.zeros((int(2.0 * SR), 2), dtype=np.float32)
        t = np.arange(int(2.0 * SR)) / SR
        f0 = 180 + 12 * np.sin(2 * np.pi * 7 * t)
        phase = 2 * np.pi * np.cumsum(f0) / SR
        seg[:, 0] = 0.3 * np.sin(phase)
        seg[:, 1] = seg[:, 0]
        rows = stage2_9_actor_realism.measure_strain(
            seg, SR, [{"start": 0.0, "end": 2.0, "speaker": "spk1"}]
        )
        self.assertEqual(len(rows), 1)
        self.assertGreater(rows[0]["jitter"], 0.005)
        self.assertIn(rows[0]["tag"], ("wounded_strained", "breathless_action", ""))
        json.dumps(rows)

        breath = np.zeros(SR * 3, dtype=np.float32)
        tt = np.arange(SR * 3) / SR
        env = np.clip(0.5 + 0.5 * np.sin(2 * np.pi * 1.0 * tt), 0.05, 1.0)
        breath = (0.3 * np.sin(2 * np.pi * 200 * tt) * env).astype(np.float32)
        rows2 = stage2_9_actor_realism.measure_strain(
            breath, SR, [{"start": 0.0, "end": 3.0, "speaker": "s"}]
        )
        self.assertGreater(rows2[0]["breath_rate"], 0.4)
        self.assertEqual(rows2[0]["tag"], "breathless_action")

        x = _tone(1.0, 190.0)
        y = stage2_9_actor_realism.strain_flutter(x, SR, 1.0)
        self.assertEqual(y.shape, x.shape)
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(np.abs(y - x).max(), 1e-4)
        np.testing.assert_array_equal(stage2_9_actor_realism.strain_flutter(x, SR, 0.0), x)

        clip = np.zeros((int(1.5 * SR), 2), dtype=np.float32)
        clip[: int(0.6 * SR)] = (0.3 * np.sin(2 * np.pi * 200 * np.arange(int(0.6 * SR)) / SR))[:, None]
        clip[int(0.7 * SR) :] = (0.3 * np.sin(2 * np.pi * 200 * np.arange(int(0.8 * SR)) / SR))[:, None]
        out, report = stage2_9_actor_realism.insert_gasp(clip, SR, 1.0)
        self.assertEqual(report["status"], "ok")
        self.assertGreaterEqual(report["gasp_ms"], 95.0)
        self.assertLessEqual(report["gasp_ms"], 130.0)
        self.assertEqual(out.shape, clip.shape)
        self.assertGreater(np.abs(out - clip).max(), 1e-4)

        out2, report2 = stage2_9_actor_realism.insert_gasp(_tone(0.5), SR, 1.0)
        self.assertEqual(report2["status"], "no_clause_pause")
        self.assertEqual(stage2_9_actor_realism.load_strain_rows(), [])
        self.assertIsNotNone(
            stage2_9_actor_realism.row_for_time([{"start": 1.0, "end": 2.0}], 1.5)
        )
        self.assertIsNone(stage2_9_actor_realism.row_for_time(None, 1.5))
        # degenerate never raises
        self.assertEqual(stage2_9_actor_realism.measure_strain(None, SR, None), [])
        self.assertEqual(stage2_9_actor_realism.measure_strain(_tone(1.0), 0, []), [])

    # ---------------- engine 2: turn taking ----------------
    def test_turn_taking_latency_map(self):
        import tempfile

        with tempfile.TemporaryDirectory() as td:
            dia = Path(td) / "diarization.json"
            dia.write_text(json.dumps([
                {"speaker": "A", "start": 0.0, "end": 1.0},
                {"speaker": "B", "start": 1.04, "end": 2.0},
                {"speaker": "A", "start": 3.5, "end": 4.0},
            ]), encoding="utf-8")
            res = stage2_9_actor_realism.measure_turn_taking(None, SR, diarization_path=dia)
            self.assertEqual(res["source"], "diarization")
            self.assertEqual(res["count"], 2)
            kinds = {r["kind"] for r in res["rows"]}
            self.assertIn("rapid", kinds)
            self.assertIn("silence", kinds)
            json.dumps(res)

        dry = np.zeros(SR * 6, dtype=np.float32)
        for a, b, f in ((0.5, 1.5, 220.0), (1.56, 2.5, 900.0), (4.0, 5.0, 200.0)):
            i0, i1 = int(a * SR), int(b * SR)
            dry[i0:i1] = 0.3 * np.sin(2 * np.pi * f * np.arange(i1 - i0) / SR)
        proxy = stage2_9_actor_realism.measure_turn_taking(
            dry, SR, diarization_path="/nonexistent/diarization.json"
        )
        self.assertEqual(proxy["source"], "audio_proxy")
        json.dumps(proxy)

        rows = [{"time": 1.0, "gap_sec": 0.05, "kind": "rapid"}]
        self.assertIsNotNone(stage2_9_actor_realism.momentum_for_start(rows, 1.1))
        self.assertIsNone(stage2_9_actor_realism.momentum_for_start(rows, 5.0))
        self.assertEqual(stage2_9_actor_realism.load_turn_taking_rows(), [])
        self.assertEqual(stage2_9_actor_realism.measure_turn_taking(None, 0), {
            "rows": [], "source": "none", "count": 0,
        })

    # ---------------- engine 3: aspiration protect ----------------
    def test_aspiration_protected_stretch(self):
        n = int(1.2 * SR)
        sig = np.zeros(n, dtype=np.float32)
        sig[: int(0.4 * SR)] = 0.3 * np.sin(2 * np.pi * 200 * np.arange(int(0.4 * SR)) / SR)
        hf = np.diff(RNG.standard_normal(int(0.15 * SR)).astype(np.float32), prepend=0)
        sig[int(0.4 * SR) : int(0.55 * SR)] = 0.12 * hf
        sig[int(0.7 * SR) :] = 0.3 * np.sin(2 * np.pi * 220 * np.arange(n - int(0.7 * SR)) / SR)
        out = stage2_9_actor_realism.aspiration_protected_stretch(sig, 1.25, SR)
        self.assertIsNotNone(out)
        self.assertLessEqual(abs(out.shape[0] - int(round(n / 1.25))), 4)
        # identity / degenerate -> None (caller keeps base stretch)
        self.assertIsNone(stage2_9_actor_realism.aspiration_protected_stretch(sig, 1.0, SR))
        self.assertIsNone(stage2_9_actor_realism.aspiration_protected_stretch(None, 1.2, SR))
        self.assertIsNone(stage2_9_actor_realism.aspiration_protected_stretch(sig, 1.2, 0))
        self.assertIsNone(stage2_9_actor_realism.aspiration_protected_stretch(sig, 1.0, 1))

    # ---------------- engine 4: gravity ----------------
    def test_character_gravity_eq(self):
        self.assertEqual(
            stage2_9_actor_realism.classify_gravity(110.0, 1500.0, 500.0), "elder_authority"
        )
        self.assertEqual(
            stage2_9_actor_realism.classify_gravity(220.0, 2600.0, 900.0), "youth_light"
        )
        self.assertEqual(
            stage2_9_actor_realism.classify_gravity(160.0, 2100.0, 850.0), "warrior_lead"
        )
        self.assertEqual(
            stage2_9_actor_realism.classify_gravity(None, None, None), "warrior_lead"
        )
        disp = stage2_9_actor_realism.formant_dispersion(_tone(1.0, 150.0), SR)
        self.assertTrue(disp is None or disp > 0)
        self.assertEqual(stage2_9_actor_realism.load_gravity_rows(), [])

    # ---------------- engine 5: conspiracy ----------------
    def test_conspiracy_intimacy(self):
        dry = np.zeros(SR * 8, dtype=np.float32)
        for a, b, amp, f in (
            (0.5, 1.5, 0.4, 220.0),
            (2.0, 2.6, 0.02, 220.0),
            (2.7, 3.3, 0.02, 300.0),
        ):
            i0, i1 = int(a * SR), int(b * SR)
            dry[i0:i1] = amp * np.sin(2 * np.pi * f * np.arange(i1 - i0) / SR)
        segs = [
            {"start": 0.5, "end": 1.5, "speaker": "A"},
            {"start": 2.0, "end": 2.6, "speaker": "A"},
            {"start": 2.7, "end": 3.3, "speaker": "B"},
        ]
        cues = [
            {"speaker_id": "A", "slot_start": 2.0, "slot_end": 2.6,
             "face_active": True, "x_center": 0.45},
            {"speaker_id": "B", "slot_start": 2.7, "slot_end": 3.3,
             "face_active": True, "x_center": 0.55},
        ]
        res = stage2_9_actor_realism.detect_conspiracy_scene(segs, dry, SR, cues=cues)
        self.assertTrue(res["conspiracy_whisper_scene"])
        self.assertGreaterEqual(res["count"], 1)
        json.dumps(res)
        env = stage2_9_actor_realism.conspiracy_envelope(res["rows"], SR * 8, SR)
        self.assertIsNotNone(env)
        self.assertEqual(float(env.max()), 1.0)

        far = [dict(cues[0], x_center=0.1), dict(cues[1], x_center=0.9)]
        res_far = stage2_9_actor_realism.detect_conspiracy_scene(segs, dry, SR, cues=far)
        self.assertFalse(res_far["conspiracy_whisper_scene"])
        self.assertEqual(stage2_9_actor_realism.load_conspiracy_rows(), [])
        self.assertIsNone(stage2_9_actor_realism.conspiracy_envelope([], 100, SR))
        self.assertFalse(
            stage2_9_actor_realism.detect_conspiracy_scene(None, None, SR)[
                "conspiracy_whisper_scene"
            ]
        )

    # ---------------- engine 6: ring tamer ----------------
    def test_vocoder_ring_tamer(self):
        n = SR * 2
        tt = np.arange(n) / SR
        vowel = (0.5 * np.sin(2 * np.pi * 180 * tt) + 0.35 * np.sin(2 * np.pi * 3050 * tt)).astype(
            np.float32
        )
        out, report = stage2_9_actor_realism.vocoder_ring_tamer(vowel, SR)
        self.assertEqual(report["status"], "ok")
        a, b = SR // 2, SR // 2 + 8192
        freqs = np.fft.rfftfreq(8192, 1 / SR)
        k = int(np.argmin(np.abs(freqs - 3050.0)))
        e_in = np.abs(np.fft.rfft(vowel[a:b] * np.hanning(8192)))[k]
        e_out = np.abs(np.fft.rfft(out[a:b] * np.hanning(8192)))[k]
        self.assertLess(e_out, e_in)

        quiet = (vowel * 0.001).astype(np.float32)
        out_q, rep_q = stage2_9_actor_realism.vocoder_ring_tamer(quiet, SR)
        self.assertEqual(rep_q["status"], "below_gate")
        np.testing.assert_array_equal(out_q, quiet)
        self.assertEqual(stage2_9_actor_realism.vocoder_ring_tamer(None, SR)[1]["status"],
                         "unavailable")

    # ---------------- engine 7: QA melody ----------------
    def test_qa_melody_coupling(self):
        self.assertTrue(stage2_9_actor_realism.is_question_text("क्या तुमने देखा?"))
        self.assertTrue(stage2_9_actor_realism.is_question_text("کیا تم نے دیکھا؟"))
        self.assertFalse(stage2_9_actor_realism.is_question_text("मैंने देखा।"))
        self.assertFalse(stage2_9_actor_realism.is_question_text(""))

        tt = np.arange(SR) / SR
        f0 = np.where(tt > 0.4, 240 - 25 * (tt - 0.4), 240)
        fall = (0.3 * np.sin(2 * np.pi * np.cumsum(f0) / SR)).astype(np.float32)
        slope = stage2_9_actor_realism.terminal_f0_slope(fall, SR)
        self.assertIsNotNone(slope)
        self.assertLess(slope, 0)
        score = stage2_9_actor_realism.qa_cadence_score(fall, SR)
        self.assertGreater(score, 0.5)
        self.assertLessEqual(score, 1.0)

        flat = (0.3 * np.sin(2 * np.pi * 220 * tt)).astype(np.float32)
        flat_score = stage2_9_actor_realism.qa_cadence_score(flat, SR)
        self.assertGreaterEqual(flat_score, 0.0)
        self.assertEqual(stage2_9_actor_realism.qa_cadence_score(None, SR), 0.0)
        self.assertEqual(stage2_9_actor_realism.terminal_f0_slope(None, SR), None)

    # ---------------- engine 8: dynamics ----------------
    def test_adaptive_speaker_dynamics(self):
        crest = stage2_9_actor_realism.measure_crest_factor(_tone(1.0, 200.0) * 0.3, SR)
        spec = stage2_9_actor_realism.dynamics_spec_for_crest(crest)
        self.assertIn(spec["class"], ("soft", "warrior"))
        warrior = stage2_9_actor_realism.dynamics_spec_for_crest(20.0)
        self.assertEqual(warrior["class"], "warrior")
        self.assertEqual(warrior["threshold_db"], -25.0)
        self.assertEqual(warrior["ratio"], 3.0)
        soft = stage2_9_actor_realism.dynamics_spec_for_crest(8.0)
        self.assertEqual(soft["threshold_db"], -22.0)
        self.assertEqual(soft["ratio"], 2.0)
        self.assertEqual(stage2_9_actor_realism.dynamics_spec_for_crest(None), soft)

        shout = (RNG.standard_normal(SR * 4) * 0.5).astype(np.float32)
        rows = [{"start": 0.0, "end": 4.0, "threshold_db": -25.0, "ratio": 3.0}]
        out, report = stage2_9_actor_realism.adaptive_compress(shout, SR, rows)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(out.shape, shout.shape)
        self.assertTrue(np.isfinite(out).all())
        self.assertLess(np.abs(out).max(), np.abs(shout).max())

        unchanged, report_u = stage2_9_actor_realism.adaptive_compress(shout, SR, [])
        self.assertEqual(report_u["status"], "unchanged")
        np.testing.assert_array_equal(unchanged, shout)
        self.assertEqual(stage2_9_actor_realism.load_dynamics_rows(), [])
        self.assertEqual(stage2_9_actor_realism.adaptive_compress(None, 0, rows)[1]["status"],
                         "unchanged")

    # ---------------- shared DSP helpers ----------------
    def test_biquad_and_gate_helpers(self):
        ident = stage2_9_actor_realism.biquad_apply(_tone(0.5), SR, "unknown", 1000.0, 0.0, 1.0)
        np.testing.assert_allclose(ident, _tone(0.5))
        for kind, fg, g in (("peaking", 3050.0, -6.0), ("lowshelf", 135.0, 1.5),
                            ("highshelf", 160.0, -1.5), ("highshelf", 4200.0, 1.0),
                            ("bandpass", 3050.0, 0.0)):
            out = stage2_9_actor_realism.biquad_apply(_tone(0.5, 300.0), SR, kind, fg, g, 1.0)
            self.assertEqual(out.shape, _tone(0.5).shape)
            self.assertTrue(np.isfinite(out).all())
        self.assertEqual(
            stage2_9_actor_realism.biquad_apply(None, SR, "peaking", 1000.0, -3.0, 1.0).size, 0
        )
        n = SR
        loud = (0.5 * np.sin(2 * np.pi * 3050 * np.arange(n) / SR)).astype(np.float32)
        g1 = stage2_9_actor_realism.level_gate_envelope(loud, SR, -18.0)
        g2 = stage2_9_actor_realism.level_gate_envelope(loud * 0.001, SR, -18.0)
        self.assertGreater(float(g1.max()), 0.9)
        self.assertEqual(float(g2.max()), 0.0)


if __name__ == "__main__":
    unittest.main()
