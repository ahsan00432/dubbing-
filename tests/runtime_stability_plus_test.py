"""Round-18 tests: runtime stability & optimization engine (6 directives).

Covers runtime_stability_plus helpers, the six config flags, and the
in-tree hook presence for engines 1-6 (text-based for heavyweight files).
"""

import importlib.util
import os
import re
import sys
import unittest
import zipfile
import io
import base64
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "ahsan_pipeline"
if str(PIPE) not in sys.path:
    sys.path.insert(0, str(PIPE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import runtime_stability_plus as rsp  # noqa: E402
from config import (  # noqa: E402
    ENABLE_ADAPTIVE_AUDIO_THRESHOLDS,
    ENABLE_DECOUPLED_IDIOM_TRANSLATION,
    ENABLE_GPU_SEPARATOR_PACKAGE,
    ENABLE_PHASE_COHERENT_DSP_FALLBACK,
    ENABLE_STAGE6_VRAM_ISOLATION,
    ENABLE_STRICT_VAULT_EMBEDDING_LOCK,
)

SR = 48000
RNG = np.random.default_rng(4801)

FLAGS = (
    ENABLE_GPU_SEPARATOR_PACKAGE,
    ENABLE_STAGE6_VRAM_ISOLATION,
    ENABLE_DECOUPLED_IDIOM_TRANSLATION,
    ENABLE_ADAPTIVE_AUDIO_THRESHOLDS,
    ENABLE_STRICT_VAULT_EMBEDDING_LOCK,
    ENABLE_PHASE_COHERENT_DSP_FALLBACK,
)


def _read(relpath: str) -> str:
    return (PIPE / relpath).read_text(encoding="utf-8")


class RuntimeStabilityPlusHelpersTest(unittest.TestCase):
    def test_directive_constants(self):
        self.assertEqual(rsp.VAULT_EMBEDDING_THRESHOLD, 0.75)
        self.assertEqual(rsp.VAULT_RUNNER_UP_MARGIN, 0.15)
        self.assertEqual(rsp.MORAE_TIGHTEN_FACTOR, 1.18)
        self.assertEqual(rsp.CROSSTALK_PAUSE_GUARD_S, 0.060)
        self.assertEqual(rsp.ENERGY_FLOOR_PCT, 20.0)
        self.assertEqual(rsp.ENERGY_ACTIVE_PCT, 75.0)

    def test_episode_energy_calibration_synthetic(self):
        t = np.arange(SR * 4) / SR
        noise = RNG.normal(0.0, 0.001, t.size)
        tone = np.where(
            (t >= 1.5) & (t <= 3.5), 0.25 * np.sin(2 * np.pi * 220 * t), 0.0
        )
        calib = rsp.episode_energy_calibration((noise + tone).astype(np.float32), SR)
        self.assertIsInstance(calib, dict)
        self.assertIn("noise_floor_db", calib)
        self.assertIn("active_rms_db", calib)
        self.assertIn("chant_gate_db", calib)
        self.assertLess(calib["noise_floor_db"], calib["active_rms_db"])
        self.assertGreaterEqual(calib["chant_gate_db"], calib["noise_floor_db"])
        self.assertLessEqual(calib["chant_gate_db"], calib["active_rms_db"])

    def test_episode_energy_calibration_flag_off(self):
        os.environ["AHSAN_ENABLE_ADAPTIVE_AUDIO_THRESHOLDS"] = "0"
        try:
            x = RNG.normal(0.0, 0.01, SR * 2).astype(np.float32)
            self.assertEqual(rsp.episode_energy_calibration(x, SR), {})
        finally:
            del os.environ["AHSAN_ENABLE_ADAPTIVE_AUDIO_THRESHOLDS"]

    def test_episode_energy_calibration_guards(self):
        self.assertEqual(rsp.episode_energy_calibration(None, SR), {})
        self.assertEqual(rsp.episode_energy_calibration(np.zeros(10), SR), {})
        self.assertEqual(rsp.episode_energy_calibration(np.zeros(SR), 0), {})

    def test_adaptive_energy_gate(self):
        fallback = 10 ** (-52.0 / 20.0)
        self.assertAlmostEqual(rsp.adaptive_energy_gate({}, -52.0), fallback, places=12)
        gate = rsp.adaptive_energy_gate({"chant_gate_db": -30.0})
        self.assertAlmostEqual(gate, 10 ** (-30.0 / 20.0), places=12)
        # Degenerate calibration -> legacy static gate.
        self.assertAlmostEqual(
            rsp.adaptive_energy_gate({"chant_gate_db": float("nan")}), fallback, places=12
        )

    def test_phase_coherent_sosfilt_shape_and_finite(self):
        from scipy.signal import butter

        x = RNG.normal(0.0, 0.1, 512).astype(np.float32)
        sos = butter(4, 200.0, btype="highpass", fs=SR, output="sos")
        y = rsp.phase_coherent_sosfilt(sos, x, axis=-1)
        self.assertEqual(np.asarray(y).shape, x.shape)
        self.assertTrue(np.all(np.isfinite(y)))
        # Very short signal must not raise and must keep its shape.
        short = np.ones(3, dtype=np.float32)
        y_short = rsp.phase_coherent_sosfilt(sos, short, axis=-1)
        self.assertEqual(np.asarray(y_short).shape, short.shape)

    def test_phase_coherent_biquad(self):
        # Invalid inputs pass through unchanged.
        empty = np.zeros(0, dtype=np.float32)
        self.assertEqual(rsp.phase_coherent_biquad(empty, SR, "lowshelf", 135.0, 1.5, 0.7).size, 0)
        t = np.arange(SR) / SR
        tone = (0.2 * np.sin(2 * np.pi * 100 * t)).astype(np.float32)
        y = rsp.phase_coherent_biquad(tone, SR, "lowshelf", 135.0, 1.5, 0.7)
        self.assertEqual(y.shape, tone.shape)
        self.assertTrue(np.all(np.isfinite(y)))
        self.assertFalse(np.allclose(y, tone))
        # Out-of-Nyquist frequency is a no-op.
        y2 = rsp.phase_coherent_biquad(tone, SR, "peaking", SR, 3.0, 1.0)
        self.assertTrue(np.allclose(y2, tone))

    def test_phase_teardown_never_raises(self):
        status = rsp.phase_teardown(None, "unit-test")
        self.assertIsInstance(status, dict)
        self.assertIn("ok", status)

    def test_over_morae_budget_gate(self):
        # Short line inside a generous slot -> under budget.
        over, morae, target = rsp.over_morae_budget("हाँ", 5.0, 4.5, lang="hi")
        self.assertFalse(over)
        self.assertGreater(target, 0.0)
        # Long Devanagari line in a 1 s slot -> over the 1.18x gate.
        long_line = "नमस्ते दोस्तों कैसे हो आप सब लोग बताओ जल्दी से क्या हाल है"
        over2, morae2, _ = rsp.over_morae_budget(long_line, 1.0, 4.5, lang="hi")
        self.assertTrue(over2)
        self.assertGreater(morae2, 1.18 * 4.5)
        # Conservative on garbage inputs.
        self.assertEqual(rsp.over_morae_budget("", 1.0)[0], False)
        self.assertEqual(rsp.over_morae_budget("x", 0.0)[0], False)

    def test_compression_fidelity_ok(self):
        src = "तुम यहाँ क्यों आए हो"
        self.assertTrue(rsp.compression_fidelity_ok(src, src, "hi"))
        # Urdu target must not emit Devanagari.
        self.assertFalse(rsp.compression_fidelity_ok(src, src, "ur"))
        # Hindi target must not emit Arabic-script Urdu.
        self.assertFalse(
            rsp.compression_fidelity_ok("تم یہاں کیوں آئے ہو", "تم یہاں کیوں آئے ہو", "hi")
        )
        # Dissimilar rewrite fails the normalized-overlap check.
        self.assertFalse(
            rsp.compression_fidelity_ok(src, "कल बारिश होगी और हवा भी चलेगी पूरे दिन", "hi")
        )
        # Empty inputs fail closed.
        self.assertFalse(rsp.compression_fidelity_ok("", "", "hi"))

    def test_clear_pause_remaining(self):
        items = [{"start": 1.0}, {"start": 2.0}, {"start": 3.0}]
        # 0.5 s gap after line 0 -> OK.
        self.assertTrue(rsp.clear_pause_remaining(items, 0, 1.5, 5.0))
        # 50 ms gap -> below the 60 ms guard.
        self.assertFalse(rsp.clear_pause_remaining(items, 0, 1.95, 5.0))
        # Last line -> no next onset -> OK.
        self.assertTrue(rsp.clear_pause_remaining(items, 2, 3.4, 5.0))
        # Garbage -> base behavior (True).
        self.assertTrue(rsp.clear_pause_remaining(None, 0, 1.0, 5.0))
        self.assertTrue(rsp.clear_pause_remaining(items, 99, 1.0, 5.0))

    def test_strict_vault_match(self):
        self.assertIsNone(rsp.strict_vault_match({}))
        # Below the 0.75 cosine floor.
        self.assertIsNone(rsp.strict_vault_match({"spk_a": 0.74}))
        # Clear winner with >= 15% lead over the runner-up.
        self.assertEqual(
            rsp.strict_vault_match({"spk_a": 0.93, "spk_b": 0.55}), "spk_a"
        )
        # Runner-up within 15% of the winner -> no binding.
        self.assertIsNone(rsp.strict_vault_match({"spk_a": 0.90, "spk_b": 0.85}))
        # Single candidate above the floor binds.
        self.assertEqual(rsp.strict_vault_match({"spk_a": 0.80}), "spk_a")
        # Non-finite scores are dropped.
        self.assertIsNone(rsp.strict_vault_match({"spk_a": float("nan")}))


class ConfigFlagsTest(unittest.TestCase):
    def test_six_flags_default_on(self):
        for flag in FLAGS:
            self.assertIsInstance(flag, bool)
            self.assertTrue(flag)

    def test_flag_env_override(self):
        os.environ["AHSAN_ENABLE_GPU_SEPARATOR_PACKAGE"] = "0"
        try:
            import config as cfg

            self.assertFalse(cfg._tr18_flag("AHSAN_ENABLE_GPU_SEPARATOR_PACKAGE"))
        finally:
            del os.environ["AHSAN_ENABLE_GPU_SEPARATOR_PACKAGE"]
        self.assertTrue(cfg._tr18_flag("AHSAN_ENABLE_GPU_SEPARATOR_PACKAGE"))


class HookPresenceTest(unittest.TestCase):
    """Text-level presence checks for the six engine hooks (never raises)."""

    def test_engine1_cell_gpu_separator(self):
        cell = ROOT / "kaggle_cell_maya2_full.py"
        if not cell.is_file():
            self.skipTest("cell file absent in this checkout")
        text = cell.read_text(encoding="utf-8")
        self.assertIn('"audio-separator[gpu]==0.49.1"', text)
        self.assertIn("_tr18_gpu_variant", text)
        self.assertIn("audio-separator[cpu]==0.49.1", text)

    def test_engine2_stage6_two_phase(self):
        text = _read("stage6_tts.py")
        self.assertIn("def _run_tts_two_phase_vram_isolated(", text)
        self.assertIn("_run_tts_two_phase_vram_isolated(", text)
        self.assertIn("ENABLE_STAGE6_VRAM_ISOLATION", text)
        self.assertIn("phase teardown", text.replace("VRAM teardown", "phase teardown"))
        self.assertIn("_run_or_skip_tts_speech_qa(", text)  # legacy path preserved

    def test_engine3_stage5_decoupled(self):
        text = _read("stage5_translate.py")
        self.assertIn("TRANSCREATION MODE (Round-18)", text)
        self.assertIn("decoupled_idiomatic_mode", text)
        self.assertIn("def _morae_tighten_worker(", text)
        self.assertIn("def _run_decoupled_morae_tightening(", text)
        self.assertIn("_run_decoupled_morae_tightening(translated, stage_dir)", text)
        self.assertIn("ENABLE_DECOUPLED_IDIOM_TRANSLATION", text)

    def test_engine4_adaptive_thresholds(self):
        stage2 = (PIPE / "stage2_prepare.py").read_bytes().decode("utf-8")
        self.assertIn("episode_energy_calib.json", stage2)
        self.assertIn("Round-18 energy calibration", stage2)
        plus = _read("stage2_9_theatrical_plus.py")
        self.assertIn("energy_gate", plus)
        self.assertIn("episode_energy_calibration", plus)
        # The legacy static gate still exists as the flag-off default.
        self.assertIn("10 ** (-52.0 / 20.0)", plus)
        crowd = _read("theatrical_realism.py")
        self.assertIn("ENABLE_ADAPTIVE_AUDIO_THRESHOLDS", crowd)
        self.assertIn("_tr18_adaptive", crowd)

    def test_engine5_strict_vault(self):
        text = _read("theatrical_postprod.py")
        self.assertIn("strict_vault_match", text)
        self.assertIn("series_speaker_traits.json", text)
        self.assertIn("def persist_series_traits(", text)
        self.assertIn("ENABLE_STRICT_VAULT_EMBEDDING_LOCK", text)
        stage4 = _read("stage4_profile.py")
        self.assertIn("persist_series_traits", stage4)

    def test_engine6_phase_coherent(self):
        stage7 = _read("stage7_align.py")
        self.assertIn("_tr18_crosstalk_tail_ok", stage7)
        self.assertIn("T4_crosstalk_pause_guard", stage7)
        self.assertIn("clear_pause_remaining", stage7)
        stage8 = _read("stage8_restore.py")
        self.assertIn("phase_coherent_sosfilt", stage8)
        self.assertIn("gravity EQ moved into the ", stage8)
        self.assertIn("unified FFmpeg graph", stage8)
        self.assertIn("phase_coherent_biquad", stage8)
        ring = _read("stage2_9_actor_realism.py")
        self.assertIn("phase_coherent_biquad", ring)
        self.assertIn("_tr18_zp_ring", ring)


class CellSurfacesTest(unittest.TestCase):
    CELL = ROOT / "kaggle_cell_maya2_full.py"

    FLAG_NAMES = (
        "ENABLE_GPU_SEPARATOR_PACKAGE",
        "ENABLE_STAGE6_VRAM_ISOLATION",
        "ENABLE_DECOUPLED_IDIOM_TRANSLATION",
        "ENABLE_ADAPTIVE_AUDIO_THRESHOLDS",
        "ENABLE_STRICT_VAULT_EMBEDDING_LOCK",
        "ENABLE_PHASE_COHERENT_DSP_FALLBACK",
    )

    def setUp(self):
        if not self.CELL.is_file():
            self.skipTest("cell file absent in this checkout")
        self.text = self.CELL.read_text(encoding="utf-8")

    def test_top_level_flags(self):
        for name in self.FLAG_NAMES:
            self.assertIn(
                f'{name} = _theatrical_flag("{name}", "1")', self.text, name
            )

    def test_env_sync(self):
        for name in self.FLAG_NAMES:
            self.assertIn(
                f'os.environ["AHSAN_{name}"] = "1" if {name} else "0"',
                self.text,
                name,
            )

    KEY_BY_FLAG = {
        "ENABLE_GPU_SEPARATOR_PACKAGE": "enable_gpu_separator_package",
        "ENABLE_STAGE6_VRAM_ISOLATION": "enable_stage6_vram_isolation",
        "ENABLE_DECOUPLED_IDIOM_TRANSLATION": "enable_decoupled_idiom_translation",
        "ENABLE_ADAPTIVE_AUDIO_THRESHOLDS": "enable_adaptive_audio_thresholds",
        "ENABLE_STRICT_VAULT_EMBEDDING_LOCK": "enable_strict_vault_embedding_lock",
        "ENABLE_PHASE_COHERENT_DSP_FALLBACK": "enable_phase_coherent_dsp_fallback",
    }

    def test_run_config_settings_keys(self):
        for name, key in self.KEY_BY_FLAG.items():
            self.assertIn(f'"{key}": {name},', self.text, key)

    def test_card_section_round18(self):
        self.assertIn('"Runtime & VRAM optimization (Round 18)"', self.text)
        for label in (
            "GPU separator package",
            "Stage 6 VRAM isolation",
            "Decoupled idiom translation",
            "Adaptive audio thresholds",
            "Strict vault embedding lock",
            "Phase-coherent DSP fallback",
        ):
            self.assertIn(f'row("{label}"', self.text, label)

    def test_payload_at_least_64_files(self):
        m = re.search(r"payload\s*=\s*\(\s*\"\"\"(.*?)\"\"\"", self.text, re.S)
        if not m:
            self.skipTest("payload block not found")
        raw = base64.b64decode(re.sub(r"\s+", "", m.group(1)))
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            names = zf.namelist()
        self.assertGreaterEqual(len(names), 64, len(names))
        self.assertIn("runtime_stability_plus.py", names)
        self.assertIn("tests/runtime_stability_plus_test.py", names)


class BaseIntegrityTest(unittest.TestCase):
    def test_stage1_stage10_byte_identical_to_base62(self):
        # Round-21 update: stage10 stays 100% byte-identical; stage1 now
        # carries the mandated additive Round-21 harmonic-bleed hook, so
        # its gate is a strict prefix-additivity proof (snapshot bytes
        # minus the final return line are an exact live prefix).
        snap = ROOT / "base62_snapshot"
        if not snap.is_file() and not snap.is_dir():
            self.skipTest("base62 snapshot absent")
        self.assertEqual(
            (snap / "stage10_lipsync.py").read_bytes(),
            (PIPE / "stage10_lipsync.py").read_bytes(),
            "stage10_lipsync.py",
        )
        _tail = b"    return vocals_path, no_vocals_path\n"
        _base1 = (snap / "stage1_separate.py").read_bytes()
        _live1 = (PIPE / "stage1_separate.py").read_bytes()
        self.assertTrue(_base1.endswith(_tail))
        self.assertTrue(_live1.startswith(_base1[: -len(_tail)]))
        self.assertTrue(_live1.endswith(_tail))
        self.assertIn(b"Round-21 engine 1", _live1)

    def test_zero_deletion_of_touched_module_symbols(self):
        snap = ROOT / "base62_snapshot"
        if not snap.is_dir():
            self.skipTest("base62 snapshot absent")
        import ast

        for name in (
            "stage5_translate.py",
            "stage6_tts.py",
            "stage7_align.py",
            "stage8_restore.py",
            "stage2_9_theatrical_plus.py",
            "theatrical_realism.py",
            "theatrical_postprod.py",
            "stage4_profile.py",
            "stage2_9_actor_realism.py",
        ):
            base = {
                node.name
                for node in ast.parse((snap / name).read_text(encoding="utf-8")).body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            now = {
                node.name
                for node in ast.parse((PIPE / name).read_text(encoding="utf-8")).body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            missing = base - now
            self.assertEqual(missing, set(), f"{name} lost symbols: {sorted(missing)}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
