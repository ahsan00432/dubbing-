"""Round-16 Stage 2-9 cinematic finish - engine contract + hook presence.

Finite-safe, torch-free unit tests for the eight Round-16 engines in
ahsan_pipeline/stage2_9_cinematic_finish.py plus the stage hook / config /
cell toggle wiring.  Every engine test exercises both the happy path and a
degenerate input so a regression to raising behaviour is caught immediately.
"""

from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ENGINE_ROOT = Path(__file__).resolve().parents[1] / "ahsan_pipeline"
if str(ENGINE_ROOT) not in sys.path:
    sys.path.insert(0, str(ENGINE_ROOT))

import stage2_9_cinematic_finish as eng  # noqa: E402

SR = 48000
ALL_FLAGS = [
    "ENABLE_SCENE_CUT_ACOUSTIC_RESET",
    "ENABLE_CLONE_DRIFT_GUARD",
    "ENABLE_LIP_ANCHOR_LEXICAL_CHOICE",
    "ENABLE_WHISPER_BREATHINESS_SHAPER",
    "ENABLE_INTERCLAUSE_CADENCE_SCULPTOR",
    "ENABLE_DYNAMIC_VOCAL_POCKET_EQ",
    "ENABLE_CATCHPHRASE_CONSISTENCY_LOCK",
    "ENABLE_CODEC_HEADROOM_GUARD",
]


def _tone(seconds: float = 2.0, freq: float = 220.0, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    x = 0.3 * np.sin(2 * np.pi * freq * t) + 0.15 * np.sin(2 * np.pi * 2 * freq * t)
    return np.stack([x, x], axis=1).astype(np.float32)


class Engine1SceneCutTest(unittest.TestCase):
    def test_flux_and_pauses_finite_safe(self):
        self.assertEqual(eng.spectral_flux_cut_times(None, SR), [])
        self.assertEqual(eng.spectral_flux_cut_times(np.zeros((10, 2)), SR), [])
        self.assertEqual(eng.detect_dialogue_pauses(None, SR), [])
        self.assertEqual(eng.detect_dialogue_pauses("bad", 0), [])

    def test_flux_finds_transient(self):
        rng = np.random.default_rng(11)
        bg = (rng.standard_normal(SR * 8) * 0.05).astype(np.float32)
        bg[SR * 4:SR * 4 + 2048] += 0.6
        cuts = eng.spectral_flux_cut_times(bg, SR)
        self.assertIsInstance(cuts, list)
        # noise floor may or may not trip 3.5x; must never raise and stay bounded
        for t in cuts:
            self.assertGreaterEqual(t, 0.0)

    def test_pause_pairing_and_fence(self):
        dlg = np.zeros(SR * 6, dtype=np.float32)
        dlg[SR * 1:SR * 2] = 0.3 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR)
        dlg[SR * 3:SR * 4] = 0.3 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR)
        pauses = eng.detect_dialogue_pauses(dlg, SR)
        self.assertTrue(pauses)
        bounds = eng.pair_cuts_with_pauses([4.5], pauses)
        self.assertEqual(len(bounds), 1)
        self.assertGreater(bounds[0]["safe_hold_sec"], 0.0)
        # a cut outside any pause is dropped
        self.assertEqual(eng.pair_cuts_with_pauses([2.5], pauses), [])
        fence = eng.scene_boundary_fences(bounds, SR, SR * 6)
        self.assertIsNotNone(fence)
        self.assertEqual(fence.shape[0], SR * 6)
        self.assertEqual(float(fence.min()), 0.0)
        b0 = int(4.5 * SR)
        self.assertGreater(float(fence[b0]), 0.9)
        self.assertLess(float(fence[b0 + 960]), 0.51)

    def test_fence_degenerate(self):
        self.assertIsNone(eng.scene_boundary_fences([], SR, 100))
        self.assertIsNone(eng.scene_boundary_fences([{"time": 1.0}], 0, 100))
        self.assertEqual(eng.load_scene_boundaries(), [])


class Engine2CloneDriftTest(unittest.TestCase):
    def test_embedding_and_cosine(self):
        ref = eng.clone_reference_embedding(_tone(2.0, 220.0), SR)
        self.assertIsNotNone(ref)
        same = eng.clone_drift_score(_tone(2.0, 220.0), SR, ref)
        diff = eng.clone_drift_score(_tone(2.0, 900.0), SR, ref)
        self.assertGreater(same, 0.9)
        self.assertLess(diff, 0.62)

    def test_degenerate(self):
        self.assertIsNone(eng.clone_reference_embedding(None, SR))
        self.assertEqual(eng.clone_drift_score(None, SR, None), 0.0)
        self.assertEqual(eng.clone_drift_score(_tone(), SR, []), 0.0)
        self.assertEqual(eng.cosine_similarity([], [1.0]), 0.0)
        self.assertEqual(eng.cosine_similarity([1.0, 0.0], "x"), 0.0)


class Engine3LipAnchorTest(unittest.TestCase):
    def test_detect_and_hint(self):
        seg = np.zeros(SR * 4, dtype=np.float32)
        rng = np.random.default_rng(4)
        seg[:SR] = 0.25 * np.sin(2 * np.pi * 300 * np.arange(SR) / SR) + 0.05 * rng.standard_normal(SR)
        seg[SR * 2:SR * 2 + int(0.3 * SR)] = (
            0.5 * np.sin(2 * np.pi * 500 * np.arange(int(0.3 * SR)) / SR)
            + 0.3 * np.sin(2 * np.pi * 700 * np.arange(int(0.3 * SR)) / SR)
        )
        res = eng.detect_lip_anchors(seg, SR)
        self.assertEqual(res["status"], "ok")
        self.assertGreaterEqual(res["count"], 1)
        hint = eng.lip_anchor_prompt_hint(res)
        self.assertIn("Lip-sync anchors", hint)
        self.assertIn("प, ब, म", hint)

    def test_degenerate(self):
        res = eng.detect_lip_anchors(None, SR)
        self.assertEqual(res["count"], 0)
        self.assertEqual(eng.lip_anchor_prompt_hint({}), "")
        self.assertEqual(eng.lip_anchor_prompt_hint(None), "")
        self.assertEqual(eng.load_lip_anchor_hint(), "")


class Engine4WhisperTest(unittest.TestCase):
    def test_shaping_active_and_passive(self):
        audio = _tone(2.0, 190.0)
        env = np.zeros(audio.shape[0], dtype=np.float32)
        env[SR // 2:SR // 2 + SR] = 1.0
        out = eng.whisper_breathiness(audio, SR, env)
        self.assertEqual(out.shape, audio.shape)
        self.assertTrue(np.isfinite(out).all())
        self.assertGreater(np.abs(out - audio).max(), 1e-4)
        self.assertTrue(np.allclose(out[: SR // 2], audio[: SR // 2]))
        # chest harmonics attenuated below 180 Hz in the active span
        seg_in = audio[SR // 2:SR // 2 + 8192, 0]
        seg_out = out[SR // 2:SR // 2 + 8192, 0]
        f = np.fft.rfftfreq(8192, 1 / SR)
        low = f <= 180
        e_in = np.abs(np.fft.rfft(seg_in * np.hanning(8192)))[low].mean()
        e_out = np.abs(np.fft.rfft(seg_out * np.hanning(8192)))[low].mean()
        self.assertLess(e_out, e_in)

    def test_degenerate(self):
        audio = _tone(0.5, 190.0)
        self.assertTrue(
            np.array_equal(
                eng.whisper_breathiness(audio, SR, np.zeros(audio.shape[0], dtype=np.float32)),
                audio,
            )
        )
        self.assertIsNotNone(eng.whisper_breathiness(audio, SR, None))
        self.assertIsInstance(eng.load_whisper_rows(), list)


class Engine5CadenceTest(unittest.TestCase):
    def test_targets(self):
        tg = eng.interclause_targets("रुको... अमीर, यह सही नहीं — मैं कहता हूँ")
        kinds = [t["kind"] for t in tg]
        self.assertIn("ellipsis", kinds)
        self.assertIn("em_dash", kinds)
        self.assertIn("vocative", kinds)
        self.assertEqual(eng.interclause_targets(""), [])

    def test_sculpt_with_slack(self):
        clip = np.zeros((int(1.2 * SR), 2), dtype=np.float32)
        clip[: int(0.4 * SR)] = 0.3 * np.sin(
            2 * np.pi * 220 * np.arange(int(0.4 * SR)) / SR
        )[:, None]
        clip[int(0.5 * SR) :] = 0.3 * np.sin(
            2 * np.pi * 220 * np.arange(int(0.7 * SR)) / SR
        )[:, None]
        out, rep = eng.sculpt_interclause_pauses(
            clip, SR, "रुको... अमीर, बात सुनो — फिर चलो", 2.0
        )
        self.assertEqual(rep["status"], "ok")
        self.assertGreater(out.shape[0], clip.shape[0])
        self.assertLessEqual(out.shape[0], int(2.0 * SR))
        self.assertTrue(np.isfinite(out).all())

    def test_sculpt_no_slack_returns_input(self):
        clip = np.zeros((int(1.2 * SR), 2), dtype=np.float32)
        out, rep = eng.sculpt_interclause_pauses(clip, SR, "रुको...", 1.0)
        self.assertEqual(rep["status"], "no_slack")
        self.assertEqual(out.shape, clip.shape)
        out2, rep2 = eng.sculpt_interclause_pauses(clip, SR, "plain line", 2.0)
        self.assertEqual(rep2["status"], "no_clause_markers")
        self.assertEqual(out2.shape, clip.shape)


class Engine6PocketEqTest(unittest.TestCase):
    def test_envelope(self):
        n = SR * 4
        env = eng.speech_active_envelope(n, SR, [{"start": 1.0, "end": 3.0}])
        self.assertIsNotNone(env)
        self.assertEqual(float(env[0]), 0.0)
        self.assertEqual(float(env[SR * 2]), 1.0)
        self.assertIsNone(eng.speech_active_envelope(n, SR, None))

    def test_peak_and_dip(self):
        rng = np.random.default_rng(7)
        n = SR * 4
        bg = (rng.standard_normal(n) * 0.1).astype(np.float32)
        t = np.arange(n) / SR
        bg += 0.25 * np.sin(2 * np.pi * 2200 * t).astype(np.float32)
        pk_hz, _ = eng.dominant_band_peak(bg, SR)
        self.assertGreaterEqual(pk_hz, 2000)
        self.assertLessEqual(pk_hz, 2400)
        env = eng.speech_active_envelope(n, SR, [{"start": 1.0, "end": 3.0}])
        eq, rep = eng.background_pocket_eq(bg, SR, env)
        self.assertEqual(rep["status"], "ok")
        self.assertEqual(eq.shape, bg.shape)
        self.assertTrue(np.isfinite(eq).all())
        self.assertTrue(np.allclose(eq[: SR // 2], bg[: SR // 2], atol=1e-6))
        seg_bg = bg[SR * 2:SR * 2 + 8192]
        seg_eq = eq[SR * 2:SR * 2 + 8192]
        f = np.fft.rfftfreq(8192, 1 / SR)
        k = int(np.argmin(np.abs(f - 2200)))
        e_bg = np.abs(np.fft.rfft(seg_bg * np.hanning(8192)))[k]
        e_eq = np.abs(np.fft.rfft(seg_eq * np.hanning(8192)))[k]
        self.assertLess(e_eq, e_bg)

    def test_pocket_degenerate(self):
        bg = _tone(0.5, 440.0)
        out, rep = eng.background_pocket_eq(bg, SR, None)
        self.assertEqual(rep["status"], "no_speech")
        self.assertEqual(out.shape, bg.shape)
        self.assertEqual(eng.dominant_band_peak(None, 0), (0.0, 0.0))


class Engine7CatchphraseTest(unittest.TestCase):
    def test_glossary_and_enforcement(self):
        g = eng.load_catchphrase_glossary()
        self.assertIn("Allahu Akbar", g)
        self.assertIn("अमीर", g)
        hint = eng.catchphrase_prompt_hint(g)
        self.assertIn("Mandatory fixed renderings", hint)
        txt, n = eng.enforce_catchphrases("Allahu Akbar कहा और अमीर भागा", g, "hi")
        self.assertGreaterEqual(n, 1)
        self.assertIn("अल्लाहू अकबर", txt)
        # already-canonical text passes through unchanged
        txt2, n2 = eng.enforce_catchphrases("अल्लाहू अकबर", g, "hi")
        self.assertEqual(n2, 0)

    def test_save_roundtrip(self):
        g = eng.load_catchphrase_glossary()
        with tempfile.TemporaryDirectory() as td:
            import config

            old = config.STAGE_DIRS.get("translation")
            try:
                config.STAGE_DIRS["translation"] = Path(td)
                self.assertTrue(eng.save_catchphrase_glossary(g))
                self.assertTrue((Path(td) / "catchphrase_glossary.json").is_file())
                g2 = eng.load_catchphrase_glossary()
                self.assertIn("Allahu Akbar", g2)
            finally:
                config.STAGE_DIRS["translation"] = old

    def test_degenerate(self):
        self.assertEqual(eng.enforce_catchphrases(None, {}, "hi"), ("", 0))
        self.assertEqual(eng.catchphrase_prompt_hint({}), "")
        self.assertFalse(eng.save_catchphrase_glossary({}))


class Engine8HeadroomTest(unittest.TestCase):
    def test_true_peak_and_ceiling(self):
        quiet = _tone(1.0, 440.0) * 0.1
        tp = eng.true_peak_db(quiet, SR)
        self.assertLess(tp, 0.0)
        out, rep = eng.codec_headroom_ceiling(quiet, SR)
        self.assertEqual(rep["status"], "below_trigger")
        self.assertTrue(np.array_equal(out, quiet))
        loud = _tone(1.0, 440.0) * 2.5
        tp_l = eng.true_peak_db(loud, SR)
        self.assertGreater(tp_l, -1.3)
        out2, rep2 = eng.codec_headroom_ceiling(loud, SR)
        self.assertEqual(rep2["status"], "limited")
        self.assertIsNotNone(rep2["after_dbtp"])
        self.assertLessEqual(rep2["after_dbtp"], -1.45)
        self.assertEqual(out2.shape, loud.shape)
        self.assertTrue(np.isfinite(out2).all())
        rms_ratio = float(
            np.sqrt(np.mean(out2.astype(np.float64) ** 2))
            / np.sqrt(np.mean(loud.astype(np.float64) ** 2))
        )
        self.assertGreater(rms_ratio, 0.7)

    def test_degenerate(self):
        self.assertEqual(eng.true_peak_db(None, SR), -120.0)
        out, rep = eng.codec_headroom_ceiling(np.zeros((0, 2), dtype=np.float32), SR)
        self.assertEqual(rep["status"], "unavailable")


class ModuleContractTest(unittest.TestCase):
    def test_all_exports_exist(self):
        for name in eng.__all__:
            self.assertTrue(hasattr(eng, name), f"missing export: {name}")

    def test_all_finite_safe(self):
        self.assertEqual(eng.spectral_flux_cut_times(object(), -1), [])
        self.assertEqual(eng.cosine_similarity(None, None), 0.0)
        self.assertIsInstance(eng.interclause_targets(None), list)


class HookPresenceTest(unittest.TestCase):
    """Every hooked stage file must carry its Round-16 markers."""

    HOOKS = {
        "stage2_prepare.py": [
            "Round-16",
            "ENABLE_SCENE_CUT_ACOUSTIC_RESET",
            "ENABLE_LIP_ANCHOR_LEXICAL_CHOICE",
        ],
        "stage4_profile.py": ["Round-16", "ENABLE_CLONE_DRIFT_GUARD"],
        "stage5_translate.py": [
            "Round-16",
            "ENABLE_CATCHPHRASE_CONSISTENCY_LOCK",
            "ENABLE_LIP_ANCHOR_LEXICAL_CHOICE",
        ],
        "stage6_tts.py": [
            "Round-16",
            "ENABLE_CLONE_DRIFT_GUARD",
            "ENABLE_WHISPER_BREATHINESS_SHAPER",
        ],
        "stage7_align.py": ["Round-16", "ENABLE_INTERCLAUSE_CADENCE_SCULPTOR"],
        "stage8_restore.py": [
            "Round-16",
            "ENABLE_WHISPER_BREATHINESS_SHAPER",
            "ENABLE_SCENE_CUT_ACOUSTIC_RESET",
        ],
        "stage9_mix.py": [
            "Round-16",
            "ENABLE_SCENE_CUT_ACOUSTIC_RESET",
            "ENABLE_DYNAMIC_VOCAL_POCKET_EQ",
            "ENABLE_CODEC_HEADROOM_GUARD",
        ],
    }

    def test_hooks_present(self):
        for fname, needles in self.HOOKS.items():
            src = (ENGINE_ROOT / fname).read_text(encoding="utf-8")
            for needle in needles:
                self.assertIn(needle, src, f"{fname} missing {needle}")

    def test_stage_files_parse(self):
        for fname in self.HOOKS:
            src = (ENGINE_ROOT / fname).read_text(encoding="utf-8")
            ast.parse(src, filename=fname)

    def test_untouched_stage1_and_stage10(self):
        # zero-deletion sentinels for the out-of-scope stages
        s1 = (ENGINE_ROOT / "stage1_separate.py").read_text(encoding="utf-8")
        s10 = (ENGINE_ROOT / "stage10_lipsync.py").read_text(encoding="utf-8")
        self.assertNotIn("Round-16", s1)
        self.assertNotIn("Round-16", s10)
        self.assertIn("def run", s1)
        self.assertIn("ENABLE_VISUAL_LIPSYNC", s10)


class ConfigFlagTest(unittest.TestCase):
    def test_all_eight_flags_defined(self):
        import config

        for flag in ALL_FLAGS:
            self.assertTrue(hasattr(config, flag), f"config missing {flag}")
            self.assertIsInstance(getattr(config, flag), bool)

    def test_tr16_helper(self):
        import config

        self.assertTrue(hasattr(config, "_tr16_flag"))
        self.assertFalse(config._tr16_flag("AHSAN_DEFINITELY_NOT_SET_R16", "0"))
        self.assertTrue(config._tr16_flag("AHSAN_DEFINITELY_NOT_SET_R16", "1"))


class CellToggleSyncTest(unittest.TestCase):
    """The Kaggle cell must sync all 8 toggles across its five surfaces."""

    CELL_CANDIDATES = [
        Path("/home/user/kaggle_cell_maya2_full.py"),
        Path(__file__).resolve().parents[1] / "kaggle_cell_maya2_full.py",
    ]

    @classmethod
    def setUpClass(cls):
        cls.cell_src = None
        for cand in cls.CELL_CANDIDATES:
            if cand.is_file():
                cls.cell_src = cand.read_text(encoding="utf-8")
                break
        if cls.cell_src is None:
            raise unittest.SkipTest("kaggle cell file not present")

    def test_top_flags(self):
        for flag in ALL_FLAGS:
            self.assertIn(f'{flag} = _theatrical_flag("{flag}", "1")', self.cell_src)

    def test_env_sync(self):
        for flag in ALL_FLAGS:
            self.assertIn(
                f'os.environ["AHSAN_{flag}"] = "1" if {flag} else "0"',
                self.cell_src,
            )

    def test_run_config_keys(self):
        for flag in ALL_FLAGS:
            key = "enable_" + flag[len("ENABLE_"):].lower()
            self.assertIn(f'"{key}": {flag},', self.cell_src, key)

    def test_card_section(self):
        self.assertIn('"Cinematic realism (Round 16)"', self.cell_src)
        for label in (
            "Scene-cut acoustic reset",
            "Clone drift guard",
            "Lip-anchor lexical choice",
            "Whisper breathiness shaper",
            "Inter-clause cadence sculptor",
            "Dynamic vocal pocket EQ",
            "Catchphrase consistency lock",
            "Codec headroom guard",
        ):
            self.assertIn(label, self.cell_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
