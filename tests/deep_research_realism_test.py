"""Round-21 tests: deep research realism engines (9 directives, Stages 1-9).

Covers deep_research_realism helpers for all nine engines, the nine config
flags, in-tree hook presence per stage (text-based for heavyweight files),
the cell's four Round-21 surfaces, and the payload/zero-deletion gates
against the Round-20 (68-file) snapshot.
"""

import ast
import base64
import io
import json
import os
import re
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PIPE = ROOT / "ahsan_pipeline"
if str(PIPE) not in sys.path:
    sys.path.insert(0, str(PIPE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import deep_research_realism as dr  # noqa: E402
import config  # noqa: E402

SR = 48000
RNG = np.random.default_rng(2021)

FLAG_NAMES = (
    "ENABLE_HARMONIC_BLEED_GUARD",
    "ENABLE_RHETORICAL_PROSODY_TAGGER",
    "ENABLE_ADDRESSEE_GAZE_TRACKING",
    "ENABLE_VOCAL_STATE_TIMBRE_SHIFT",
    "ENABLE_SYNTACTIC_LIP_REORDERING",
    "ENABLE_MICRO_CADENCE_STABILIZER",
    "ENABLE_SYLLABLE_NUCLEUS_WARPING",
    "ENABLE_EARLY_REFLECTION_GLUE",
    "ENABLE_PSYCHOACOUSTIC_LIMITER",
)

KEY_BY_FLAG = {
    "ENABLE_HARMONIC_BLEED_GUARD": "enable_harmonic_bleed_guard",
    "ENABLE_RHETORICAL_PROSODY_TAGGER": "enable_rhetorical_prosody_tagger",
    "ENABLE_ADDRESSES_GAZE_TRACKING": "enable_addressee_gaze_tracking",
    "ENABLE_ADDRESSEE_GAZE_TRACKING": "enable_addressee_gaze_tracking",
    "ENABLE_VOCAL_STATE_TIMBRE_SHIFT": "enable_vocal_state_timbre_shift",
    "ENABLE_SYNTACTIC_LIP_REORDERING": "enable_syntactic_lip_reordering",
    "ENABLE_MICRO_CADENCE_STABILIZER": "enable_micro_cadence_stabilizer",
    "ENABLE_SYLLABLE_NUCLEUS_WARPING": "enable_syllable_nucleus_warping",
    "ENABLE_EARLY_REFLECTION_GLUE": "enable_early_reflection_glue",
    "ENABLE_PSYCHOACOUSTIC_LIMITER": "enable_psychoacoustic_limiter",
}

CARD_ROWS = {
    "ENABLE_HARMONIC_BLEED_GUARD": "Harmonic bleed guard",
    "ENABLE_RHETORICAL_PROSODY_TAGGER": "Rhetorical prosody tagger",
    "ENABLE_ADDRESSEE_GAZE_TRACKING": "Addressee gaze tracking",
    "ENABLE_VOCAL_STATE_TIMBRE_SHIFT": "Vocal state timbre shift",
    "ENABLE_SYNTACTIC_LIP_REORDERING": "Syntactic lip reordering",
    "ENABLE_MICRO_CADENCE_STABILIZER": "Micro cadence stabilizer",
    "ENABLE_SYLLABLE_NUCLEUS_WARPING": "Syllable nucleus warping",
    "ENABLE_EARLY_REFLECTION_GLUE": "Early reflection glue",
    "ENABLE_PSYCHOACOUSTIC_LIMITER": "Psychoacoustic limiter",
}


def _read(relpath: str) -> str:
    return (PIPE / relpath).read_text(encoding="utf-8")


def _tone(sec: float, freq: float = 150.0, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(sec * SR)) / SR
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _rms(seg) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(seg, dtype=np.float64)))))


class HarmonicBleedTest(unittest.TestCase):
    def _bleed_audio(self) -> np.ndarray:
        audio = np.zeros(SR * 2, dtype=np.float32)
        audio[: SR // 2] = (RNG.standard_normal(SR // 2) * 0.2).astype(np.float32)
        t = np.arange(SR // 2, SR * 2) / SR
        audio[SR // 2 :] = (
            0.5 * np.sin(2 * np.pi * 800 * t) + 0.05 * np.sin(2 * np.pi * 100 * t)
        ).astype(np.float32)
        return audio

    def test_speech_intervals_detected(self):
        audio = self._bleed_audio()
        intervals = dr.speech_intervals_from_audio(audio, SR)
        self.assertTrue(intervals)
        self.assertLessEqual(intervals[0]["start"], 0.6)

    def test_attenuates_bleed_outside_speech(self):
        audio = self._bleed_audio()
        out, rep = dr.apply_harmonic_bleed_guard(audio, SR, [{"start": 0, "end": 0.5}])
        self.assertEqual(rep["status"], "applied")
        self.assertGreater(rep["attenuated_frames"], 0)
        before = _rms(audio[int(0.9 * SR) : int(1.4 * SR)])
        after = _rms(out[int(0.9 * SR) : int(1.4 * SR)])
        self.assertLess(after, before * 0.8)

    def test_speech_interval_protected(self):
        audio = self._bleed_audio()
        out, _rep = dr.apply_harmonic_bleed_guard(audio, SR, [{"start": 0, "end": 2.0}])
        self.assertTrue(np.allclose(out, audio, atol=1e-5))

    def test_transient_clicks_protected(self):
        click = np.zeros(SR * 2, dtype=np.float32)
        for i in range(0, SR * 2, int(SR * 0.2)):
            click[i : i + 50] = 0.8
        out, rep = dr.apply_harmonic_bleed_guard(click, SR, [{"start": 0, "end": 0.4}])
        self.assertEqual(rep["status"], "no_bleed_detected")
        self.assertAlmostEqual(float(np.max(np.abs(out))), 0.8, places=3)

    def test_stereo_shape_and_never_raises(self):
        seg = self._bleed_audio()
        stereo = np.stack([seg, seg], axis=1)
        out, _rep = dr.apply_harmonic_bleed_guard(stereo, SR, [{"start": 0, "end": 0.5}])
        self.assertEqual(out.shape, stereo.shape)
        empty_out, empty_rep = dr.apply_harmonic_bleed_guard([], SR)
        self.assertFalse(empty_rep["status"] == "applied")
        sil_out, _ = dr.apply_harmonic_bleed_guard(np.zeros(SR, dtype=np.float32), SR)
        self.assertTrue(np.isfinite(sil_out).all())

    def test_file_roundtrip_and_stage1_hook(self):
        import soundfile as sf

        with tempfile.TemporaryDirectory() as td:
            bed = Path(td) / "no_vocals.wav"
            voc = Path(td) / "vocals.wav"
            audio = self._bleed_audio()
            sf.write(str(bed), audio, SR, subtype="PCM_16")
            sf.write(str(voc), audio[: SR // 2], SR, subtype="PCM_16")
            rep = dr.apply_harmonic_bleed_guard_file(
                bed, voc, Path(td) / "harmonic_bleed_guard.json"
            )
            self.assertEqual(rep["status"], "applied")
            self.assertTrue(rep.get("written"))
            self.assertTrue((Path(td) / "harmonic_bleed_guard.json").is_file())
        stage1 = _read("stage1_separate.py")
        self.assertIn("ENABLE_HARMONIC_BLEED_GUARD as _tr21_bleed_on", stage1)
        self.assertIn("harmonic_bleed_guard.json", stage1)


class RhetoricalProsodyTest(unittest.TestCase):
    def _feat(self, **kw):
        base = dict(
            duration_sec=1.0,
            pitch_range_semitones=1.0,
            final_rise_semitones=0.0,
            fall_rise_db=0.0,
            dynamic_range_db=3.0,
            final_lengthening_ratio=1.0,
            f0_std_hz=5.0,
        )
        base.update(kw)
        return base

    def test_classify_all_intents(self):
        self.assertEqual(
            dr.classify_acting_intent(
                self._feat(dynamic_range_db=15.0, pitch_range_semitones=12.0, f0_std_hz=30.0)
            ),
            "urgent_warning",
        )
        self.assertEqual(
            dr.classify_acting_intent(
                self._feat(pitch_range_semitones=5.0, final_rise_semitones=3.0)
            ),
            "rhetorical_question",
        )
        self.assertEqual(
            dr.classify_acting_intent(
                self._feat(
                    pitch_range_semitones=2.0,
                    fall_rise_db=4.0,
                    final_lengthening_ratio=1.3,
                )
            ),
            "bitter_sarcasm",
        )
        self.assertEqual(
            dr.classify_acting_intent(self._feat(duration_sec=3.0)),
            "solemn_oath",
        )
        self.assertEqual(dr.classify_acting_intent(self._feat()), "neutral_statement")
        self.assertEqual(dr.classify_acting_intent(None), "neutral_statement")

    def test_features_and_tag_rows(self):
        audio = _tone(1.0, 150.0)
        feats = dr.prosody_features_from_segment(audio, SR)
        self.assertAlmostEqual(feats["f0_mean_hz"], 150.0, delta=8.0)
        self.assertAlmostEqual(feats["duration_sec"], 1.0, delta=0.05)
        rows = dr.tag_rhetorical_prosody_rows(
            audio, SR, [{"start": 0, "end": 1, "speaker": "spk1", "index": 3}]
        )
        self.assertEqual(len(rows), 1)
        self.assertIn(rows[0]["acting_intent"], dr.ACTING_INTENTS)
        self.assertEqual(rows[0]["index"], 3)

    def test_prompt_context_from_tags_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tags.json"
            path.write_text(
                json.dumps(
                    {
                        "tags": [
                            {
                                "index": 7,
                                "acting_intent": "bitter_sarcasm",
                                "start": 0.0,
                                "end": 1.0,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            ctx = dr.rhetorical_prompt_context({"index": 7}, path)
            self.assertIn("bitter_sarcasm", ctx.get("rhetorical_prosody_context", {}).get("guidance", "") + str(ctx))
            neutral = dr.rhetorical_prompt_context({"index": 99}, path)
            self.assertEqual(neutral, {})

    def test_stage2_and_stage5_hooks(self):
        stage2 = (PIPE / "stage2_prepare.py").read_bytes().decode("utf-8")
        self.assertIn("ENABLE_RHETORICAL_PROSODY_TAGGER", stage2)
        self.assertIn("rhetorical_prosody_tags.json", stage2)
        self.assertIn("\r\n", stage2)
        stage5 = _read("stage5_translate.py")
        self.assertIn("rhetorical_prompt_context(item)", stage5)
        self.assertIn('"acting_intent"', stage5)
        self.assertIn("ENABLE_RHETORICAL_PROSODY_TAGGER as _tr21_rh5", stage5)


class GazeTrackingTest(unittest.TestCase):
    def _landmarks(self, nose_x=0.5):
        lm = [[0.5, 0.5] for _ in range(468)]
        lm[1] = [nose_x, 0.5]
        lm[234] = [0.40, 0.5]
        lm[454] = [0.60, 0.5]
        return lm

    def test_classify_orientations(self):
        self.assertEqual(dr.classify_head_orientation(self._landmarks(0.50))[0], "facing_camera")
        label_r, yaw_r = dr.classify_head_orientation(self._landmarks(0.57))
        self.assertEqual(label_r, "turned_right")
        self.assertGreater(yaw_r, 0.22)
        label_l, yaw_l = dr.classify_head_orientation(self._landmarks(0.43))
        self.assertEqual(label_l, "turned_left")
        self.assertLess(yaw_l, -0.22)
        self.assertEqual(dr.classify_head_orientation(None, [0, 0, 10, 40])[0], "turned_away")
        self.assertEqual(dr.classify_head_orientation(None)[0], "unknown")
        self.assertEqual(dr.classify_head_orientation([])[0], "unknown")

    def test_majority_and_guidance(self):
        recs = [
            {"landmarks": self._landmarks(0.57)},
            {"landmarks": self._landmarks(0.58)},
            {"landmarks": self._landmarks(0.50)},
        ]
        label, _yaw = dr.orientation_from_face_records(recs)
        self.assertEqual(label, "turned_right")
        self.assertIn("screen-right", dr.addressee_guidance("turned_right"))
        self.assertIn("screen-left", dr.addressee_guidance("turned_left"))
        self.assertIn("off-camera", dr.addressee_guidance("turned_away"))
        self.assertEqual(dr.addressee_guidance("unknown"), "")

    def test_prompt_context_prefers_item_tag(self):
        ctx = dr.gaze_prompt_context({"index": 1, "gaze_orientation": "turned_left"})
        self.assertEqual(
            ctx["addressee_gaze_context"]["gaze_orientation"], "turned_left"
        )

    def test_air_rolloff_reduces_high_frequency(self):
        seg = _tone(1.0, 6000.0, amp=0.3)
        out = dr.apply_air_rolloff(seg, SR, 0.0, 1.0, -1.8, 4200.0)
        self.assertEqual(out.shape, seg.shape)
        self.assertLess(_rms(out[int(0.2 * SR) : int(0.8 * SR)]), _rms(seg[int(0.2 * SR) : int(0.8 * SR)]) * 0.9)
        untouched = dr.apply_air_rolloff(seg, SR, 5.0, 6.0)
        self.assertTrue(np.allclose(untouched, seg, atol=1e-6))

    def test_stage_hooks(self):
        visual = _read("visual_diarization.py")
        self.assertIn("gaze_orientation", visual)
        self.assertIn("gaze_orientation_map.json", visual)
        self.assertIn("orientation_from_face_records", visual)
        stage3 = _read("stage3_diarize.py")
        self.assertIn("ENABLE_ADDRESSEE_GAZE_TRACKING as _tr21_gaze3_on", stage3)
        self.assertIn("gaze_orientation", stage3)
        stage8 = _read("stage8_restore.py")
        self.assertIn("turned_away", stage8)
        self.assertIn("apply_air_rolloff", stage8)
        stage5 = _read("stage5_translate.py")
        self.assertIn("gaze_prompt_context(item)", stage5)


class VocalStateTest(unittest.TestCase):
    def test_infer_states(self):
        self.assertEqual(
            dr.infer_vocal_state(["after the battle we are exhausted", "blood everywhere"]),
            "battle_exhaustion",
        )
        self.assertEqual(
            dr.infer_vocal_state(["weeping with grief and tears"]), "weeping_grief"
        )
        self.assertEqual(dr.infer_vocal_state(["a calm court audience"]), "calm_court")
        self.assertEqual(dr.infer_vocal_state([]), "calm_court")
        self.assertEqual(dr.infer_vocal_state(None), "calm_court")

    def test_params_bounded(self):
        battle = dr.vocal_state_params("battle_exhaustion")
        self.assertLess(battle["pitch_shift_semitones"], 0.0)
        self.assertLess(battle["cadence_factor"], 1.0)
        calm = dr.vocal_state_params("calm_court")
        self.assertEqual(calm["cadence_factor"], 1.0)
        self.assertEqual(dr.vocal_state_params("unknown_state"), calm)

    def test_build_map(self):
        out = dr.build_vocal_state_map(
            [
                {"speaker_id": "spk1", "text": "we weep in grief"},
                {"speaker_id": "spk2", "text": "the court is calm"},
            ]
        )
        self.assertEqual(out["spk1"]["vocal_state"], "weeping_grief")
        self.assertEqual(out["spk2"]["vocal_state"], "calm_court")
        self.assertIn("params", out["spk1"])

    def test_breathiness(self):
        seg = _tone(0.5, 150.0)
        passthrough = dr.apply_breathiness(seg, SR, 0.0)
        self.assertTrue(np.allclose(passthrough, seg))
        breathy = dr.apply_breathiness(seg, SR, 0.6)
        self.assertEqual(breathy.shape, seg.shape)
        self.assertTrue(np.isfinite(breathy).all())
        self.assertFalse(np.allclose(breathy, seg))

    def test_stage_hooks(self):
        stage4 = _read("stage4_profile.py")
        self.assertIn("vocal_state_map.json", stage4)
        self.assertIn("build_vocal_state_map", stage4)
        stage6 = _read("stage6_tts.py")
        self.assertIn("def _tr21_apply_vocal_state_timbre", stage6)
        self.assertEqual(stage6.count("_tr21_apply_vocal_state_timbre(generated, stage_dir)"), 2)


class SyntacticLipReorderingTest(unittest.TestCase):
    def test_pause_fractions(self):
        fracs = dr.internal_pause_fractions("I came, I saw; and I conquered")
        self.assertGreaterEqual(len(fracs), 2)
        self.assertTrue(all(0.0 < f < 1.0 for f in fracs))
        self.assertEqual(dr.internal_pause_fractions(""), [])
        self.assertEqual(dr.internal_pause_fractions("hi"), [])

    def test_context_present_and_absent(self):
        ctx = dr.syntactic_lip_reordering_context(
            {"source_text": "Wait, listen; then strike!", "start": 0, "end": 2}
        )
        self.assertIn("syntactic_lip_reordering", ctx)
        self.assertIn("SOV", ctx["syntactic_lip_reordering"]["guidance"])
        empty = dr.syntactic_lip_reordering_context(
            {"source_text": "hello", "start": 0, "end": 0.5}
        )
        self.assertEqual(empty, {})

    def test_stage5_hook(self):
        stage5 = _read("stage5_translate.py")
        self.assertIn("syntactic_lip_reordering_context(item)", stage5)
        self.assertIn("ENABLE_SYNTACTIC_LIP_REORDERING as _tr21_sy5", stage5)


class MicroCadenceTest(unittest.TestCase):
    def test_monotone_detected_on_flat_tone(self):
        seg = _tone(3.0, 150.0)
        rep = dr.detect_monotone_flattening(seg, SR)
        self.assertTrue(rep["is_monotone"], rep)
        self.assertLess(rep["f0_std_hz"], 8.0)

    def test_varied_pitch_not_monotone(self):
        n = SR * 3
        f0 = np.linspace(120.0, 230.0, n)
        phase = np.cumsum(2 * np.pi * f0 / SR)
        seg = (0.3 * np.sin(phase)).astype(np.float32)
        rep = dr.detect_monotone_flattening(seg, SR)
        self.assertFalse(rep["is_monotone"], rep)

    def test_short_clip_not_monotone(self):
        rep = dr.detect_monotone_flattening(_tone(1.0, 150.0), SR)
        self.assertFalse(rep["is_monotone"])

    def test_glottal_glitch_detected(self):
        seg = _tone(1.0, 150.0, amp=0.3)
        seg[int(0.45 * SR) : int(0.48 * SR)] *= 0.003
        rep = dr.detect_glottal_glitches(seg, SR)
        self.assertGreaterEqual(rep["glitch_count"], 1)

    def test_variation_preserves_length_and_shape(self):
        seg = _tone(3.0, 150.0)
        out = dr.apply_micro_cadence_variation(seg, SR)
        self.assertEqual(out.shape, seg.shape)
        self.assertTrue(np.isfinite(out).all())

    def test_repair_report_and_file(self):
        import soundfile as sf

        seg = _tone(3.0, 150.0)
        rep = dr.micro_cadence_repair_report(seg, SR)
        self.assertTrue(rep["needs_repair"])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "line.wav"
            sf.write(str(path), seg, SR, subtype="PCM_16")
            frep = dr.stabilize_micro_cadence_file(path)
            self.assertEqual(frep["status"], "repaired")
            self.assertTrue(frep["applied"])
            back, _rate = sf.read(str(path), dtype="float32")
            self.assertEqual(len(back), len(seg))
            healthy = dr.stabilize_micro_cadence_file(path)
            self.assertIn(healthy["status"], {"healthy", "repaired"})

    def test_never_raises_and_hooks(self):
        self.assertEqual(dr.detect_monotone_flattening([], SR)["is_monotone"], False)
        self.assertIsNone(dr.apply_micro_cadence_variation([], SR))
        stage6 = _read("stage6_tts.py")
        self.assertIn("def _tr21_stabilize_micro_cadence", stage6)
        self.assertEqual(stage6.count("_tr21_stabilize_micro_cadence(generated, stage_dir)"), 2)
        self.assertIn("micro_cadence_report.json", stage6)


class NucleusWarpTest(unittest.TestCase):
    def _bursts(self) -> np.ndarray:
        audio = np.zeros(SR * 2, dtype=np.float32)
        for c in (0.2, 0.7, 1.2, 1.7):
            i = int(c * SR)
            n = int(0.15 * SR)
            audio[i : i + n] += (0.4 * np.sin(2 * np.pi * 300 * np.arange(n) / SR)).astype(
                np.float32
            )
        return audio

    def test_nuclei_found(self):
        nuclei = dr.locate_syllable_nuclei(self._bursts(), SR)
        self.assertGreaterEqual(len(nuclei), 3)

    def test_warp_speeds_and_slows_within_band(self):
        audio = self._bursts()
        fast = dr.apply_nucleus_anchor_warp(audio, SR, 1.18)
        self.assertAlmostEqual(len(audio) / len(fast), 1.18, delta=0.03)
        slow = dr.apply_nucleus_anchor_warp(audio, SR, 0.92)
        self.assertAlmostEqual(len(audio) / len(slow), 0.92, delta=0.03)
        self.assertTrue(np.isfinite(fast).all())
        self.assertTrue(np.isfinite(slow).all())

    def test_warp_clamps_out_of_band_rates(self):
        audio = self._bursts()
        warped = dr.apply_nucleus_anchor_warp(audio, SR, 2.0)
        self.assertLessEqual(len(audio) / len(warped), 1.21)
        self.assertGreaterEqual(len(audio) / len(warped), 1.15)

    def test_identity_and_empty(self):
        audio = self._bursts()
        same = dr.apply_nucleus_anchor_warp(audio, SR, 1.0)
        self.assertEqual(same.shape, audio.shape)
        self.assertIsNone(dr.apply_nucleus_anchor_warp([], SR, 1.1))

    def test_stage7_hook(self):
        stage7 = _read("stage7_align.py")
        self.assertIn("ENABLE_SYLLABLE_NUCLEUS_WARPING", stage7)
        self.assertIn('"nucleus_warp"', stage7)
        self.assertIn("apply_nucleus_anchor_warp", stage7)


class EarlyReflectionTest(unittest.TestCase):
    def test_taps_bounded(self):
        taps = dr.early_reflection_taps()
        self.assertTrue(taps)
        for delay, gain_db in taps:
            self.assertGreaterEqual(delay, 0.012)
            self.assertLessEqual(delay, 0.038)
            self.assertLessEqual(gain_db, -24.0)

    def test_apply_changes_audio_preserves_shape(self):
        seg = _tone(1.0, 150.0)
        out = dr.apply_early_reflections(seg, SR)
        self.assertEqual(out.shape, seg.shape)
        self.assertTrue(np.isfinite(out).all())
        self.assertGreater(float(np.max(np.abs(out - seg))), 1e-4)

    def test_excluded_windows_stay_dry(self):
        seg = _tone(1.0, 150.0)
        out = dr.apply_early_reflections(
            seg,
            SR,
            excluded_windows=[
                {"start": 0.0, "end": 1.0, "scene_type": "inner_monologue_vo"}
            ],
        )
        interior = slice(int(0.2 * SR), int(0.8 * SR))
        self.assertTrue(np.allclose(out[interior], seg[interior], atol=1e-5))

    def test_excluded_scene_predicate(self):
        self.assertTrue(dr.is_reflection_excluded("inner_monologue_vo"))
        self.assertTrue(dr.is_reflection_excluded("conspiracy_whisper_scene"))
        self.assertFalse(dr.is_reflection_excluded("calm_court"))
        self.assertFalse(dr.is_reflection_excluded(None))

    def test_stereo_shape(self):
        seg = _tone(0.5, 200.0)
        stereo = np.stack([seg, seg], axis=1)
        out = dr.apply_early_reflections(stereo, SR)
        self.assertEqual(out.shape, stereo.shape)

    def test_stage8_hook(self):
        stage8 = _read("stage8_restore.py")
        self.assertIn("ENABLE_EARLY_REFLECTION_GLUE as _tr21_er8", stage8)
        self.assertIn("apply_early_reflections", stage8)
        self.assertIn("voiceover_tags.json", stage8)


class PsychoLimiterTest(unittest.TestCase):
    def test_ceiling_respected_on_loud_audio(self):
        loud = np.clip(_tone(1.0, 150.0, amp=0.3) * 4.0, -1.0, 1.0).astype(np.float32)
        out, rep = dr.apply_psychoacoustic_limiter(loud, SR)
        self.assertEqual(rep["status"], "applied")
        self.assertLessEqual(float(np.max(np.abs(out))), 0.86)
        self.assertLessEqual(rep["after_true_peak_dbtp"], -1.35)
        self.assertEqual(out.shape, loud.shape)
        self.assertTrue(np.isfinite(out).all())

    def test_transient_retained(self):
        click = np.zeros(SR, dtype=np.float32)
        click[int(0.4 * SR) : int(0.4 * SR) + 200] = 1.0
        click[int(0.7 * SR) : int(0.7 * SR) + 200] = -1.0
        out, _rep = dr.apply_psychoacoustic_limiter(click, SR)
        self.assertLessEqual(float(np.max(np.abs(out))), 0.86)
        self.assertGreater(float(np.max(np.abs(out))), 0.5)

    def test_silence_and_empty(self):
        out, rep = dr.apply_psychoacoustic_limiter(np.zeros(SR, dtype=np.float32), SR)
        self.assertTrue(np.isfinite(out).all())
        self.assertEqual(rep["status"], "applied")
        _e_out, e_rep = dr.apply_psychoacoustic_limiter([], SR)
        self.assertNotEqual(e_rep["status"], "applied")

    def test_true_peak_estimate(self):
        seg = _tone(0.5, 440.0, amp=0.5)
        tp = dr.true_peak_estimate(seg)
        self.assertGreaterEqual(tp, 0.48)
        self.assertLess(tp, 0.62)

    def test_file_roundtrip_and_hook(self):
        import soundfile as sf

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "final_mix.wav"
            loud = np.clip(_tone(1.0, 150.0) * 4.0, -1.0, 1.0).astype(np.float32)
            sf.write(str(path), loud, SR, subtype="PCM_16")
            rep = dr.psychoacoustic_limiter_file(path)
            self.assertEqual(rep["status"], "applied")
            back, _rate = sf.read(str(path), dtype="float32")
            self.assertLessEqual(float(np.max(np.abs(back))), 0.87)
        stage9 = _read("stage9_mix.py")
        self.assertIn("ENABLE_PSYCHOACOUSTIC_LIMITER as _tr21_lim_on", stage9)
        self.assertIn("psychoacoustic_limiter_file", stage9)


class FlagsAndCellTest(unittest.TestCase):
    CELL = ROOT / "kaggle_cell_maya2_full.py"

    @classmethod
    def setUpClass(cls):
        cls.text = cls.CELL.read_text(encoding="utf-8")

    def test_config_flags_exist_and_default_on(self):
        for flag in FLAG_NAMES:
            self.assertTrue(hasattr(config, flag), flag)
            self.assertTrue(bool(getattr(config, flag)), flag)

    def test_tr21_flag_env_override(self):
        env_name = "AHSAN_ENABLE_HARMONIC_BLEED_GUARD"
        with mock.patch.dict(os.environ, {env_name: "0"}):
            self.assertFalse(config._tr21_flag(env_name))
        with mock.patch.dict(os.environ):
            os.environ.pop(env_name, None)
            self.assertTrue(config._tr21_flag(env_name))

    def test_top_level_flags(self):
        for flag in FLAG_NAMES:
            self.assertIn(f'{flag} = _theatrical_flag("{flag}", "1")', self.text)

    def test_env_sync(self):
        for flag in FLAG_NAMES:
            self.assertIn(f'os.environ["AHSAN_{flag}"]', self.text)

    def test_run_config_keys(self):
        for flag in FLAG_NAMES:
            key = KEY_BY_FLAG[flag]
            self.assertIn(f'"{key}": {flag}', self.text)

    def test_card_section(self):
        self.assertIn("Deep research realism (Round 21)", self.text)
        for flag, label in CARD_ROWS.items():
            key = KEY_BY_FLAG[flag]
            self.assertIn(f'row("{label}"', self.text)
            self.assertIn(f'"{key}"', self.text)

    def test_cell_compiles(self):
        compile(self.text, str(self.CELL), "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)


class CellAndPayloadTest(unittest.TestCase):
    CELL = ROOT / "kaggle_cell_maya2_full.py"

    @classmethod
    def setUpClass(cls):
        cls.text = cls.CELL.read_text(encoding="utf-8")
        m = re.search(r"payload\s*=\s*\(\s*\"\"\"(.*?)\"\"\"", cls.text, re.S)
        cls.payload_ok = m is not None
        cls.names: list = []
        cls.zf = None
        if cls.payload_ok:
            blob = re.sub(r"\s+", "", m.group(1))
            cls.zf = zipfile.ZipFile(io.BytesIO(base64.b64decode(blob)))
            cls.names = cls.zf.namelist()

    def test_payload_70_files(self):
        if not self.payload_ok:
            self.skipTest("payload not found")
        self.assertGreaterEqual(len(self.names), 70, len(self.names))
        self.assertIn("deep_research_realism.py", self.names)
        self.assertIn("tests/deep_research_realism_test.py", self.names)

    def test_manifest_entries(self):
        manifest = (ROOT / "build_kaggle_cell.py").read_text(encoding="utf-8")
        self.assertIn('"deep_research_realism.py",', manifest)
        self.assertIn(
            '("tests/deep_research_realism_test.py", TESTS / "deep_research_realism_test.py"),',
            manifest,
        )

    def test_stage10_byte_identical_to_r20(self):
        snap = ROOT / "r20_payload_snapshot" / "stage10_lipsync.py"
        if not snap.is_file():
            self.skipTest("r20 snapshot absent")
        base = snap.read_bytes()
        live = (PIPE / "stage10_lipsync.py").read_bytes()
        self.assertEqual(base, live)
        if self.payload_ok:
            self.assertEqual(base, self.zf.read("stage10_lipsync.py"))

    def test_original_68_files_subset(self):
        snap_dir = ROOT / "r20_payload_snapshot"
        if not snap_dir.is_dir() or not self.payload_ok:
            self.skipTest("r20 snapshot absent")
        base_names = {
            str(p.relative_to(snap_dir)) for p in snap_dir.rglob("*") if p.is_file()
        }
        self.assertEqual(len(base_names), 68)
        self.assertTrue(base_names.issubset(set(self.names)))

    def test_zero_deletion_vs_r20(self):
        symbols_path = ROOT / "r20_symbols.json"
        if not symbols_path.is_file() or not self.payload_ok:
            self.skipTest("r20 symbols absent")
        baseline = json.loads(symbols_path.read_text(encoding="utf-8"))
        for name, expected in baseline.items():
            self.assertIn(name, self.names, name)
            new_names = set(_top_level_names(self.zf.read(name).decode("utf-8")))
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
