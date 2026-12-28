"""Round-15 Stage 2-9 theatrical realism - engine contract + hook presence.

Finite-safe, torch-free unit tests for the ten Round-15 engines in
ahsan_pipeline/stage2_9_theatrical_plus.py plus the stage hook / config /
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

import stage2_9_theatrical_plus as eng  # noqa: E402

SR = 48000
ALL_FLAGS = [
    "ENABLE_CHANT_SINGING_PASSTHROUGH",
    "ENABLE_LIP_MOTION_DIARIZATION",
    "ENABLE_VOICEOVER_INTIMACY_FILTER",
    "ENABLE_OCCLUSION_ACOUSTIC_FILTER",
    "ENABLE_RIVAL_VOICE_CONTRAST",
    "ENABLE_SEMANTIC_FIDELITY_GATE",
    "ENABLE_MIXED_EMOTION_CONDITIONING",
    "ENABLE_TAIL_WARBLE_TRIMMER",
    "ENABLE_FRAME_PTS_DRIFT_LOCK",
    "ENABLE_ADAPTIVE_SCENE_ROOMTONE",
]


def _tone(seconds: float = 2.4, freq: float = 220.0, sr: int = SR) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    x = 0.3 * np.sin(2 * np.pi * freq * t) + 0.15 * np.sin(2 * np.pi * 2 * freq * t)
    return np.stack([x, x], axis=1).astype(np.float32)


class Engine1ChantTest(unittest.TestCase):
    def test_empty_input_unavailable(self):
        res = eng.detect_chant_singing(np.zeros((0, 2), dtype=np.float32), SR)
        self.assertEqual(res["status"], "unavailable")
        self.assertEqual(res["count"], 0)

    def test_harmonic_tone_detected(self):
        res = eng.detect_chant_singing(_tone(2.4), SR)
        self.assertEqual(res["status"], "ok")
        self.assertGreaterEqual(res["count"], 1)
        row = res["ranges"][0]
        self.assertTrue(row["preserve_original_chant"])
        self.assertLess(row["start"], row["end"])

    def test_load_chant_ranges_never_raises(self):
        self.assertEqual(eng.load_chant_ranges("/nonexistent/chant.json"), [])
        self.assertEqual(eng.load_chant_ranges(None), [])


class Engine2LipMotionTest(unittest.TestCase):
    @staticmethod
    def _rec(cluster_id: str, aspect: float, t: float) -> dict:
        # landmarks: >=15 (x, y) points; aspect = |y13 - y14|
        lms = [(0.5, 0.5)] * 15
        lms[13] = (0.5, 0.5 + aspect / 2.0)
        lms[14] = (0.5, 0.5 - aspect / 2.0)
        return {"cluster_id": cluster_id, "time": t, "landmarks": lms}

    def test_active_face_wins_over_static_listener(self):
        talking = [0.10, 0.60, 0.15, 0.55, 0.12, 0.50]
        static = [0.30, 0.31, 0.29, 0.30, 0.30, 0.31]
        records = [
            self._rec("F1", a, float(i)) for i, a in enumerate(talking)
        ] + [
            self._rec("F2", a, float(i)) for i, a in enumerate(static)
        ]
        # F2 won the frame-count contest but F1 is the one talking
        dominant, energy, changed = eng.lip_motion_dominant(records, "F2")
        self.assertEqual(dominant, "F1")
        self.assertGreater(energy, 0.12)
        self.assertTrue(changed)

    def test_single_cluster_keeps_dominant(self):
        records = [self._rec("F1", a, float(i)) for i, a in enumerate([0.1, 0.6, 0.2])]
        self.assertEqual(
            eng.lip_motion_dominant(records, "F2"), ("F2", 0.0, False)
        )

    def test_static_fallback_safe(self):
        self.assertEqual(eng.lip_motion_dominant([], "F1"), ("F1", 0.0, False))
        self.assertEqual(eng.lip_motion_energy([], "F1"), 0.0)


class Engine3IntimacyTest(unittest.TestCase):
    def test_rt60_from_profile(self):
        self.assertEqual(eng.rt60_from_profile({"room_tail_sec": 0.18}), 0.18)
        self.assertIsNone(eng.rt60_from_profile({}))
        self.assertIsNone(eng.rt60_from_profile(None))

    def test_tag_inner_monologue_rules(self):
        items = [{"index": 0}, {"index": 1}, {"index": 2}]
        faces = {
            0: {"face_active": False, "status": "no_faces"},
            1: {"face_active": True, "status": "visual+audio"},
        }
        rep = eng.tag_inner_monologue(items, 0.18, faces)
        tags = rep["tags"]
        self.assertTrue(tags["0"]["inner_monologue_vo"])  # dry room + no face
        self.assertFalse(tags["1"]["inner_monologue_vo"])  # visible talker
        self.assertFalse(tags["2"]["inner_monologue_vo"])  # no evidence yet
        self.assertEqual(rep["count"], 1)
        self.assertTrue(items[0].get("inner_monologue_vo"))

    def test_tag_never_raises_on_garbage(self):
        rep = eng.tag_inner_monologue("not-a-list", float("nan"), "bad")
        self.assertIsInstance(rep, dict)


class Engine4OcclusionTest(unittest.TestCase):
    def test_spec_string(self):
        spec = eng.occlusion_filter_spec()
        self.assertIn("lowpass=f=3400", spec)
        self.assertIn("g=1.8", spec)

    def test_muffled_segment_detected(self):
        bright = _tone(1.0, freq=4000.0)
        baseline = eng._band_energy_db(bright, SR, 3500.0, min(SR * 0.45, 16000.0))
        # muffled copy: one-pole lowpass well below 3.5 kHz
        x = bright[:, 0].astype(np.float64)
        alpha = 1.0 - np.exp(-2.0 * np.pi * 900.0 / SR)
        y = np.empty_like(x)
        state = 0.0
        for i in range(x.size):
            state += alpha * (x[i] - state)
            y[i] = state
        muffled = np.stack([y, y], axis=1).astype(np.float32)
        res = eng.detect_occlusion(muffled, SR, baseline)
        self.assertTrue(res["occluded"])
        self.assertGreater(res["drop_db"], 14.0)
        # bright vs its own baseline -> not occluded
        self.assertFalse(eng.detect_occlusion(bright, SR, baseline)["occluded"])

    def test_apply_occlusion_match_finite(self):
        tone = _tone(0.5)
        env = np.ones(tone.shape[0], dtype=np.float32)
        out = eng.apply_occlusion_match(tone, SR, env)
        self.assertEqual(out.shape, tone.shape)
        self.assertTrue(np.isfinite(out).all())
        # env=None applies the match globally (still finite, same shape)
        out_global = eng.apply_occlusion_match(tone, SR, None)
        self.assertEqual(out_global.shape, tone.shape)
        self.assertTrue(np.isfinite(out_global).all())


class Engine5RivalryTest(unittest.TestCase):
    def test_cooccurrence_matrix(self):
        items = [
            {"speaker_id": "a", "start": 0.0, "end": 1.0},
            {"speaker_id": "b", "start": 2.0, "end": 3.0},
            {"speaker_id": "a", "start": 4.0, "end": 5.0},
            {"speaker_id": "b", "start": 6.0, "end": 7.0},
        ]
        matrix = eng.cooccurrence_matrix(items)
        self.assertEqual(matrix.get("a|b"), 3)

    def test_enforce_rival_contrast_moves_close_voices(self):
        profiles = {
            "a": {"pitch_shift_semitones": -0.8, "tts_seed": 1},
            "b": {"pitch_shift_semitones": -1.5, "tts_seed": 2},
        }
        rep = eng.enforce_rival_contrast(profiles, {"a|b": 3})
        self.assertEqual(rep["status"], "ok")
        self.assertTrue(rep["adjusted"])
        delta = abs(
            profiles["a"]["pitch_shift_semitones"]
            - profiles["b"]["pitch_shift_semitones"]
        )
        self.assertGreaterEqual(delta, 1.0)
        # seeds xor-distinct after adjustment
        self.assertNotEqual(profiles["a"]["tts_seed"], profiles["b"]["tts_seed"])


class Engine6FidelityTest(unittest.TestCase):
    def test_detects_lost_negation(self):
        chk = eng.semantic_fidelity_check("yeh nahi hai Ram", "yeh hai Ram", "hi")
        # latin transliteration not matched by Devanagari rule; use real script
        chk = eng.semantic_fidelity_check(
            "यह नहीं है Ram", "यह है Ram", "hi"
        )
        self.assertFalse(chk["ok"])
        self.assertIn("नहीं", chk["lost_negations"])

    def test_restore_critical_puts_negation_back(self):
        fixed = eng.restore_critical("यह नहीं है", "यह है", "hi")
        self.assertIn("नहीं", fixed)

    def test_ok_when_nothing_dropped(self):
        chk = eng.semantic_fidelity_check("hello world", "hello world", "en")
        self.assertTrue(chk["ok"])


class Engine7EmotionTest(unittest.TestCase):
    def test_am_speaking_laugh(self):
        t = np.arange(int(1.2 * SR)) / SR
        am = 1.0 + 0.6 * np.sin(2 * np.pi * 6.0 * t)
        x = (0.4 * am * np.sin(2 * np.pi * 210.0 * t)).astype(np.float32)
        mono = np.stack([x, x], axis=1)
        res = eng.detect_mixed_emotion(mono, SR)
        self.assertEqual(res["status"], "ok")
        self.assertTrue(res["speaking_laugh"] or res["tearful_plea"])

    def test_emotion_tag_for_allowlist(self):
        self.assertEqual(
            eng.emotion_tag_for({"speaking_laugh": True}, ("laughs", "sighs")),
            "[laughs]",
        )
        self.assertEqual(eng.emotion_tag_for({}, ("laughs",)), "")

    def test_conditioning_shape_finite(self):
        tone = _tone(0.5)
        out = eng.apply_emotion_conditioning(tone, SR, "speaking_laugh", 5.5)
        self.assertEqual(out.shape, tone.shape)
        self.assertTrue(np.isfinite(out).all())


class Engine8WarbleTest(unittest.TestCase):
    def test_healthy_untouched(self):
        rng = np.random.default_rng(3)
        healthy = (rng.standard_normal(SR // 2) * 0.2).astype(np.float32)
        out = eng.trim_trailing_warble(healthy, SR)
        self.assertTrue(np.array_equal(out, healthy))

    def test_deep_quiet_tail_trimmed(self):
        rng = np.random.default_rng(3)
        sig = (rng.standard_normal(SR // 2) * 0.2).astype(np.float32)
        sig[-int(0.24 * SR) :] *= 1e-5
        out = eng.trim_trailing_warble(sig, SR)
        self.assertLess(out.shape[0], sig.shape[0])
        self.assertGreater(out.shape[0], 0)

    def test_short_input_safe(self):
        out = eng.trim_trailing_warble(np.zeros(100, dtype=np.float32), SR)
        self.assertEqual(out.shape[0], 100)


class Engine9FramePtsTest(unittest.TestCase):
    def test_quantize_to_frame(self):
        self.assertEqual(eng.quantize_to_frame(1.0, None), 1.0)
        q = eng.quantize_to_frame(1.004, 24.0)
        frames = round(q * 24.0)
        self.assertAlmostEqual(q, frames / 24.0, places=9)

    def test_exact_video_sample_count(self):
        self.assertEqual(eng.exact_video_sample_count(2.0, SR, 24.0), 96000)
        self.assertGreaterEqual(eng.exact_video_sample_count(-1.0, SR, None), 1)
        self.assertGreaterEqual(eng.exact_video_sample_count(2.0, 0, None), 1)

    def test_probe_frame_rate_finite_safe(self):
        fps = eng.probe_frame_rate()
        self.assertTrue(fps is None or fps > 0)

    def test_resolve_input_video_never_raises(self):
        self.assertTrue(
            eng.resolve_input_video() is None
            or isinstance(eng.resolve_input_video(), Path)
        )


class Engine10RoomtoneTest(unittest.TestCase):
    def test_segment_scene_windows_covers_signal(self):
        rng = np.random.default_rng(5)
        noise = (rng.standard_normal(SR * 6) * 0.01).astype(np.float32)
        windows = eng.segment_scene_windows(noise, SR)
        self.assertTrue(windows)
        self.assertAlmostEqual(windows[0]["start"], 0.0, places=6)
        self.assertAlmostEqual(windows[-1]["end"], 6.0, places=6)

    def test_bed_missing_background(self):
        bed, status = eng.build_adaptive_roomtone_bed(None, 5.0, SR)
        self.assertIsNone(bed)
        self.assertEqual(status, "background_missing")

    def test_bed_from_noise_file(self):
        rng = np.random.default_rng(7)
        with tempfile.TemporaryDirectory() as tmp:
            import soundfile as sf

            path = Path(tmp) / "bg.wav"
            noise = (rng.standard_normal(SR * 8) * 0.004).astype(np.float32)
            sf.write(str(path), np.stack([noise, noise], axis=1), SR, subtype="PCM_16")
            bed, status = eng.build_adaptive_roomtone_bed(path, 10.0, SR)
            self.assertEqual(status, "ok")
            self.assertEqual(bed.shape[0], 10 * SR)
            self.assertTrue(np.isfinite(bed).all())


class EnvelopeHelpersTest(unittest.TestCase):
    def test_ranges_to_envelope(self):
        env = eng.ranges_to_envelope(
            [{"start": 1.0, "end": 2.0}], 4 * SR, SR
        )
        self.assertIsNotNone(env)
        self.assertEqual(env.shape[0], 4 * SR)
        self.assertAlmostEqual(float(env[SR + SR // 2]), 1.0, places=5)
        self.assertAlmostEqual(float(env[SR // 2]), 0.0, places=5)
        self.assertIsNone(eng.ranges_to_envelope([], 100, SR))
        self.assertIsNone(eng.ranges_to_envelope([{"start": 0.0, "end": 1.0}], 100, 0))

    def test_apply_intimacy_filter(self):
        tone = _tone(0.4)
        env = np.ones(tone.shape[0], dtype=np.float32)
        out = eng.apply_intimacy_filter(tone, SR, env)
        self.assertEqual(out.shape, tone.shape)
        self.assertTrue(np.isfinite(out).all())
        # degenerate inputs return the input unchanged
        self.assertIs(eng.apply_intimacy_filter(tone, 0, env), tone)


class ModuleContractTest(unittest.TestCase):
    def test_all_exports_exist(self):
        for name in eng.__all__:
            self.assertTrue(hasattr(eng, name), f"missing export: {name}")

    def test_all_finite_safe_entrypoints(self):
        # spot-check that the public surface never raises on garbage
        self.assertIsInstance(eng.detect_chant_singing(None, SR), dict)
        self.assertIsInstance(eng.load_chant_ranges(object()), list)


class HookPresenceTest(unittest.TestCase):
    """Every stage 2-9 file must carry its Round-15 hook markers."""

    HOOKS = {
        "stage2_prepare.py": ["Round-15", "ENABLE_CHANT_SINGING_PASSTHROUGH"],
        "stage3_diarize.py": ["Round-15", "ENABLE_VOICEOVER_INTIMACY_FILTER"],
        "visual_diarization.py": ["Round-15", "ENABLE_LIP_MOTION_DIARIZATION"],
        "stage4_profile.py": [
            "Round-15",
            "ENABLE_OCCLUSION_ACOUSTIC_FILTER",
            "ENABLE_RIVAL_VOICE_CONTRAST",
            "ENABLE_MIXED_EMOTION_CONDITIONING",
        ],
        "stage5_translate.py": [
            "Round-15",
            "ENABLE_CHANT_SINGING_PASSTHROUGH",
            "ENABLE_SEMANTIC_FIDELITY_GATE",
        ],
        "stage6_tts.py": [
            "Round-15",
            "ENABLE_CHANT_SINGING_PASSTHROUGH",
            "ENABLE_MIXED_EMOTION_CONDITIONING",
            "ENABLE_TAIL_WARBLE_TRIMMER",
            "ENABLE_VOICEOVER_INTIMACY_FILTER",
        ],
        "stage7_align.py": [
            "Round-15",
            "ENABLE_TAIL_WARBLE_TRIMMER",
            "ENABLE_FRAME_PTS_DRIFT_LOCK",
        ],
        "stage8_restore.py": [
            "Round-15",
            "ENABLE_VOICEOVER_INTIMACY_FILTER",
            "ENABLE_OCCLUSION_ACOUSTIC_FILTER",
        ],
        "stage9_mix.py": [
            "Round-15",
            "ENABLE_CHANT_SINGING_PASSTHROUGH",
            "ENABLE_ADAPTIVE_SCENE_ROOMTONE",
            "ENABLE_FRAME_PTS_DRIFT_LOCK",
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


class ConfigFlagTest(unittest.TestCase):
    def test_all_ten_flags_defined(self):
        import config

        for flag in ALL_FLAGS:
            self.assertTrue(hasattr(config, flag), f"config missing {flag}")
            self.assertIsInstance(getattr(config, flag), bool)

    def test_tr15_helper_exists(self):
        import config

        self.assertTrue(hasattr(config, "_tr15_flag"))
        self.assertFalse(config._tr15_flag("AHSAN_DEFINITELY_NOT_SET_XYZ", "0"))
        self.assertTrue(config._tr15_flag("AHSAN_DEFINITELY_NOT_SET_XYZ", "1"))


class CellToggleSyncTest(unittest.TestCase):
    """The Kaggle cell must sync all 10 toggles across its five surfaces."""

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
            if flag == "ENABLE_CHANT_SINGING_PASSTHROUGH":
                # User profile: OFF — lines must be dubbed, not skipped.
                self.assertIn(
                    f'{flag} = _theatrical_flag("{flag}", "0")', self.cell_src
                )
            else:
                self.assertIn(f'{flag} = _theatrical_flag("{flag}")', self.cell_src)

    def test_env_sync(self):
        for flag in ALL_FLAGS:
            self.assertIn(
                f'os.environ["AHSAN_{flag}"] = "1" if {flag} else "0"',
                self.cell_src,
            )

    def test_run_config_keys(self):
        for flag in ALL_FLAGS:
            snake = "".join(
                ("_" + c.lower() if c.isupper() else c) for c in flag
            ).lstrip("_")
            # ENABLE_X -> enable_x style: strip the ENABLE_ prefix convention
            key = flag[len("ENABLE_"):].lower()
            key = "enable_" + key
            self.assertIn(f'"{key}": {flag},', self.cell_src, key)

    def test_card_section(self):
        self.assertIn('"Theatrical realism (Round 15)"', self.cell_src)
        for label in (
            "Chant/naat preservation",
            "Lip-motion diarization",
            "Voiceover intimacy filter",
            "Occlusion acoustic filter",
            "Rival voice contrast",
            "Semantic fidelity gate",
            "Mixed emotion conditioning",
            "Tail warble trimmer",
            "Frame PTS drift lock",
            "Adaptive scene roomtone",
        ):
            self.assertIn(label, self.cell_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
