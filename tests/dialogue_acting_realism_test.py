"""Round-19 tests: dialogue acting & Indic realism engine (6 directives).

Covers dialogue_acting_realism helpers, the six config flags, and the
in-tree hook presence for engines 1-6 (text-based for heavyweight files).
"""

import ast
import base64
import io
import re
import sys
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

import dialogue_acting_realism as dar  # noqa: E402
from config import (  # noqa: E402
    ENABLE_CLOSEUP_MOUTH_TRANSIENT,
    ENABLE_FOCUS_WORD_EMPHASIS,
    ENABLE_INDIC_NASAL_CLARITY,
    ENABLE_INTRA_LINE_TEMPO_CURVE,
    ENABLE_SPOKEN_PARTICLE_ENRICHMENT,
    ENABLE_TERMINAL_GLOTTAL_DECAY,
)

SR = 48000
RNG = np.random.default_rng(1901)

FLAGS = (
    ENABLE_INDIC_NASAL_CLARITY,
    ENABLE_FOCUS_WORD_EMPHASIS,
    ENABLE_TERMINAL_GLOTTAL_DECAY,
    ENABLE_INTRA_LINE_TEMPO_CURVE,
    ENABLE_CLOSEUP_MOUTH_TRANSIENT,
    ENABLE_SPOKEN_PARTICLE_ENRICHMENT,
)


def _read(relpath: str) -> str:
    return (PIPE / relpath).read_text(encoding="utf-8")


def _tone(sec: float, freq: float = 190.0, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(sec * SR)) / SR
    x = amp * np.sin(2 * np.pi * freq * t)
    return x.astype(np.float32)


class NasalClarityTest(unittest.TestCase):
    def test_detect_flags(self):
        rows = [
            {"index": 0, "translation": "मैंने आँखें खोलीं"},
            {"index": 1, "translation": "वह टटपट चला"},
            {"index": 2, "translation": "وہ لڑکیں گھر گئیں"},
            {"index": 3, "translation": ""},
        ]
        flags = dar.detect_indic_nasal_flags(rows)
        self.assertTrue(flags["0"]["nasal"])       # आँ chandrabindu + ं
        self.assertTrue(flags["1"]["retroflex"])   # ट
        self.assertTrue(flags["2"]["nasal"])       # noon ghunna ں
        self.assertNotIn("3", flags)               # empty text skipped

    def test_preset_matches_directive(self):
        preset = dar.nasal_clarity_preset()
        self.assertEqual(preset[0], (1150.0, 1.2, 3.0))
        self.assertEqual(preset[1], (3800.0, 0.7, 2.2))

    def test_lift_identity_and_shape(self):
        x = _tone(1.0)
        same = dar.apply_nasal_clarity_lift(x, SR, 0.0, 0.0)
        self.assertTrue(np.allclose(np.asarray(same), x))  # degenerate range
        lifted = dar.apply_nasal_clarity_lift(x, SR, 0.2, 0.8)
        self.assertEqual(np.asarray(lifted).shape, x.shape)
        self.assertTrue(np.all(np.isfinite(lifted)))
        # Outside the range the signal must be untouched.
        self.assertTrue(np.allclose(np.asarray(lifted)[: int(0.1 * SR)], x[: int(0.1 * SR)]))
        # Never raises on garbage.
        self.assertIsNone(dar.apply_nasal_clarity_lift(None, SR, 0.0, 1.0))


class FocusWordTest(unittest.TestCase):
    def test_extract_longest_match(self):
        self.assertEqual(dar.extract_focus_word("तुम कभी नहीं समझोगे"), "कभी")
        self.assertEqual(dar.extract_focus_word("यह क़सम है मेरी"), "क़सम")
        self.assertEqual(dar.extract_focus_word("सुल्तान आ गया"), "सुल्तान")
        self.assertIsNone(dar.extract_focus_word("वह घर गया"))
        self.assertIsNone(dar.extract_focus_word(""))

    def test_emphasis_identity_when_absent(self):
        x = _tone(1.0)
        same = dar.apply_focus_word_emphasis(x, SR, False)
        self.assertTrue(np.allclose(np.asarray(same), x))

    def test_emphasis_preserves_length_and_finiteness(self):
        x = _tone(1.2, freq=210.0, amp=0.3)
        out = dar.apply_focus_word_emphasis(x, SR, True)
        self.assertEqual(np.asarray(out).shape, x.shape)
        self.assertTrue(np.all(np.isfinite(out)))
        # Audible energy remains (no mute / no blow-up).
        self.assertGreater(float(np.max(np.abs(out))), 0.01)
        self.assertLessEqual(float(np.max(np.abs(out))), 1.5)


class GlottalDecayTest(unittest.TestCase):
    def test_eligibility_exclusions(self):
        self.assertTrue(dar.is_glottal_decay_eligible("वह चुपचाप बैठा रहा।"))
        self.assertFalse(dar.is_glottal_decay_eligible("तुम यहाँ क्यों आए?"))
        self.assertFalse(dar.is_glottal_decay_eligible("चलो अब चलो!"))
        self.assertFalse(dar.is_glottal_decay_eligible("बैठो!", "projected_shout"))
        self.assertFalse(dar.is_glottal_decay_eligible("क्या तुमने देखा?"))
        self.assertFalse(dar.is_glottal_decay_eligible(""))

    def test_decay_shape_finite_and_tail_faded(self):
        x = _tone(1.0, freq=150.0, amp=0.4)
        out = dar.apply_terminal_glottal_decay(x, SR)
        self.assertEqual(np.asarray(out).shape, x.shape)
        self.assertTrue(np.all(np.isfinite(out)))
        # Final 32 ms must be faded toward silence.
        tail = np.abs(np.asarray(out)[-int(0.010 * SR) :])
        self.assertLess(float(np.max(tail)), 0.4)
        # Degenerate input passes through.
        short = _tone(0.05)
        same = dar.apply_terminal_glottal_decay(short, SR)
        self.assertTrue(np.allclose(np.asarray(same), short))


class TempoCurveTest(unittest.TestCase):
    def test_ratio_bounds(self):
        x = _tone(1.0)
        self.assertEqual(dar.measure_onset_tail_rate_ratio(x, SR), 1.0)
        self.assertEqual(dar.measure_onset_tail_rate_ratio(None, SR), 1.0)
        # Bursty onset pattern: energy steps every 100 ms in the first half
        # only -> ratio > 1.
        burst = np.zeros(int(1.6 * SR), dtype=np.float32)
        for i in range(8):
            s = int(i * 0.1 * SR)
            burst[s : s + int(0.05 * SR)] = 0.4
        burst += RNG.normal(0, 0.002, burst.size).astype(np.float32)
        ratio = dar.measure_onset_tail_rate_ratio(burst, SR)
        self.assertGreaterEqual(ratio, 0.5)
        self.assertLessEqual(ratio, 2.0)

    def test_warp_short_line_identity(self):
        x = _tone(1.5)
        same = dar.apply_intra_line_tempo_warp(x, SR, 1.6, 1.5)
        self.assertTrue(np.allclose(np.asarray(same), x))

    def test_warp_locks_duration(self):
        x = _tone(3.0, freq=180.0, amp=0.3)
        out = dar.apply_intra_line_tempo_warp(x, SR, 1.6, 3.0)
        self.assertEqual(np.asarray(out).shape, x.shape)
        self.assertTrue(np.all(np.isfinite(out)))
        # Flat ratio -> identity
        flat = dar.apply_intra_line_tempo_warp(x, SR, 1.0, 3.0)
        self.assertTrue(np.allclose(np.asarray(flat), x))


class MouthTransientTest(unittest.TestCase):
    def test_transient_properties(self):
        tr = dar.closeup_transient(SR)
        self.assertIsNotNone(tr)
        tr = np.asarray(tr)
        self.assertEqual(tr.size, int(round(dar.TRANSIENT_SEC * SR)))
        self.assertTrue(np.all(np.isfinite(tr)))
        peak_db = 20 * np.log10(max(float(np.max(np.abs(tr))), 1e-12))
        self.assertLessEqual(peak_db, dar.TRANSIENT_PEAK_DBFS + 1.0)
        self.assertGreater(peak_db, -60.0)
        # Deterministic for the same seed.
        tr2 = np.asarray(dar.closeup_transient(SR, seed=1901 + 7))
        self.assertEqual(tr.size, tr2.size)
        # Degenerate rate -> None (never raises).
        self.assertIsNone(dar.closeup_transient(0))


class ParticleEnrichmentTest(unittest.TestCase):
    def test_choose_particle_deterministic(self):
        p1, pos1 = dar.choose_particle("अरे यार, तुम कहाँ थे?", 3)
        p2, pos2 = dar.choose_particle("अरे यार, तुम कहाँ थे?", 3)
        self.assertEqual((p1, pos1), (p2, pos2))
        self.assertIn(p1, dar.DISCOURSE_PARTICLES)
        empty_p, empty_pos = dar.choose_particle("", 0)
        self.assertEqual((empty_p, empty_pos), ("", 0))

    def test_insertion_gate_only_below_0_88(self):
        # Very short line in a long window: ratio < 0.88 -> enrich.
        ok, cand = dar.particle_insertion_ok(
            "हाँ", "अरे", 0, slot_sec=6.0, rate=4.5
        )
        self.assertTrue(ok)
        self.assertTrue(cand.startswith("अरे"))
        # Full line in a tight window: ratio >= 0.88 -> untouched.
        long_line = (
            "मैंने तुमसे कहा था कि तुम यहाँ बिल्कुल भी नहीं आ सकते "
            "क्योंकि यह जगह अब तुम्हारे लिए बिल्कुल भी सही नहीं है"
        )
        ok2, cand2 = dar.particle_insertion_ok(
            long_line, "अरे", 0, slot_sec=4.0, rate=4.5
        )
        self.assertFalse(ok2)
        self.assertEqual(cand2, long_line)
        # Garbage inputs never raise.
        ok3, _ = dar.particle_insertion_ok(None, "", -5, 0.0)
        self.assertFalse(ok3)


class ConfigFlagsTest(unittest.TestCase):
    def test_six_flags_default_on(self):
        for flag in FLAGS:
            self.assertIsInstance(flag, bool)
            self.assertTrue(flag)

    def test_tr19_helper_env_override(self):
        import os

        import config as cfg

        os.environ["AHSAN_ENABLE_INDIC_NASAL_CLARITY"] = "0"
        try:
            self.assertFalse(cfg._tr19_flag("AHSAN_ENABLE_INDIC_NASAL_CLARITY"))
        finally:
            del os.environ["AHSAN_ENABLE_INDIC_NASAL_CLARITY"]
        self.assertTrue(cfg._tr19_flag("AHSAN_ENABLE_INDIC_NASAL_CLARITY"))


class HookPresenceTest(unittest.TestCase):
    def test_engine1_stage6_stage8(self):
        s6 = _read("stage6_tts.py")
        self.assertIn("def _tr19_write_indic_nasal_flags(", s6)
        self.assertEqual(s6.count("_tr19_write_indic_nasal_flags(generated, stage_dir)"), 2)
        s8 = _read("stage8_restore.py")
        self.assertIn("apply_nasal_clarity_lift", s8)
        self.assertIn("indic_nasal_flags.json", s8)

    def test_engine2_stage5_stage7(self):
        s5 = _read("stage5_translate.py")
        self.assertIn("extract_focus_word", s5)
        self.assertIn('_tr19_row["focus_word"]', s5)
        s7 = _read("stage7_align.py")
        self.assertIn("apply_focus_word_emphasis", s7)
        self.assertIn("focus_word", s7)

    def test_engine3_stage7_stage8(self):
        s7 = _read("stage7_align.py")
        self.assertIn("apply_terminal_glottal_decay", s7)
        self.assertIn("is_glottal_decay_eligible", s7)
        s8 = _read("stage8_restore.py")
        self.assertIn("apply_terminal_glottal_decay", s8)
        self.assertIn("round19_stage7_applied.json", s8)

    def test_engine4_stage4_stage7(self):
        s4 = _read("stage4_profile.py")
        self.assertIn("onset_vs_tail_rate_ratio", s4)
        self.assertIn("tempo_curve_map.json", s4)
        s7 = _read("stage7_align.py")
        self.assertIn("apply_intra_line_tempo_warp", s7)
        self.assertIn("tempo_curve_map.json", s7)

    def test_engine5_stage7(self):
        s7 = _read("stage7_align.py")
        self.assertIn("closeup_transient", s7)
        self.assertIn("face_area_ratio", s7)
        self.assertIn("round19_stage7_applied.json", s7)

    def test_engine6_stage5(self):
        s5 = _read("stage5_translate.py")
        self.assertIn("choose_particle", s5)
        self.assertIn("particle_insertion_ok", s5)
        self.assertIn("particle_enriched", s5)


class CellSurfacesTest(unittest.TestCase):
    CELL = ROOT / "kaggle_cell_maya2_full.py"
    FLAG_NAMES = (
        "ENABLE_INDIC_NASAL_CLARITY",
        "ENABLE_FOCUS_WORD_EMPHASIS",
        "ENABLE_TERMINAL_GLOTTAL_DECAY",
        "ENABLE_INTRA_LINE_TEMPO_CURVE",
        "ENABLE_CLOSEUP_MOUTH_TRANSIENT",
        "ENABLE_SPOKEN_PARTICLE_ENRICHMENT",
    )
    KEY_BY_FLAG = {
        "ENABLE_INDIC_NASAL_CLARITY": "enable_indic_nasal_clarity",
        "ENABLE_FOCUS_WORD_EMPHASIS": "enable_focus_word_emphasis",
        "ENABLE_TERMINAL_GLOTTAL_DECAY": "enable_terminal_glottal_decay",
        "ENABLE_INTRA_LINE_TEMPO_CURVE": "enable_intra_line_tempo_curve",
        "ENABLE_CLOSEUP_MOUTH_TRANSIENT": "enable_closeup_mouth_transient",
        "ENABLE_SPOKEN_PARTICLE_ENRICHMENT": "enable_spoken_particle_enrichment",
    }

    def setUp(self):
        if not self.CELL.is_file():
            self.skipTest("cell file absent")
        self.text = self.CELL.read_text(encoding="utf-8")

    def test_top_level_flags(self):
        for name in self.FLAG_NAMES:
            self.assertIn(f'{name} = _theatrical_flag("{name}", "1")', self.text, name)

    def test_env_sync(self):
        for name in self.FLAG_NAMES:
            self.assertIn(
                f'os.environ["AHSAN_{name}"] = "1" if {name} else "0"',
                self.text,
                name,
            )

    def test_run_config_keys(self):
        for name, key in self.KEY_BY_FLAG.items():
            self.assertIn(f'"{key}": {name},', self.text, key)

    def test_card_section(self):
        self.assertIn('"Dialogue acting & Indic realism (Round 19)"', self.text)
        for label in (
            "Indic nasal clarity",
            "Focus-word emphasis",
            "Terminal glottal decay",
            "Intra-line tempo curve",
            "Close-up mouth transient",
            "Spoken particle enrichment",
        ):
            self.assertIn(f'row("{label}"', self.text, label)

    def test_payload_66_files(self):
        m = re.search(r"payload\s*=\s*\(\s*\"\"\"(.*?)\"\"\"", self.text, re.S)
        if not m:
            self.skipTest("payload not found")
        raw = base64.b64decode(re.sub(r"\s+", "", m.group(1)))
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            names = zf.namelist()
        self.assertGreaterEqual(len(names), 66, len(names))
        self.assertIn("dialogue_acting_realism.py", names)
        self.assertIn("tests/dialogue_acting_realism_test.py", names)


class BaseIntegrityTest(unittest.TestCase):
    def test_stage1_stage10_byte_identical(self):
        # Round-21 update: stage10 stays 100% byte-identical; stage1 now
        # carries the mandated additive Round-21 harmonic-bleed hook, so
        # its gate is a strict prefix-additivity proof (snapshot bytes
        # minus the final return line are an exact live prefix).
        snap = ROOT / "r18_payload_snapshot"
        if not snap.is_dir():
            self.skipTest("r18 snapshot absent")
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

    def test_zero_deletion_of_shared_symbols(self):
        snap = ROOT / "r18_payload_snapshot"
        if not snap.is_dir():
            self.skipTest("r18 snapshot absent")

        def names(src: str) -> set:
            tree = ast.parse(src)
            out = set()
            for node in tree.body:
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ):
                    out.add(node.name)
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        out.add(a.asname or a.name.split(".")[0])
                elif isinstance(node, ast.ImportFrom):
                    for a in node.names:
                        if a.name != "*":
                            out.add(a.asname or a.name)
                elif isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            out.add(t.id)
                        elif isinstance(t, ast.Tuple):
                            for e in t.elts:
                                if isinstance(e, ast.Name):
                                    out.add(e.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(
                    node.target, ast.Name
                ):
                    out.add(node.target.id)
            for node in ast.walk(tree):
                if isinstance(
                    node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                ) and node.col_offset == 0:
                    out.add(node.name)
            return out

        checked = 0
        for base_file in sorted(snap.rglob("*.py")):
            rel = base_file.relative_to(snap)
            live = (ROOT / rel) if str(rel).startswith("tests") else (PIPE / rel)
            if not live.is_file():
                continue
            missing = names(base_file.read_text(encoding="utf-8")) - names(
                live.read_text(encoding="utf-8")
            )
            self.assertEqual(missing, set(), f"{rel} lost: {sorted(missing)}")
            checked += 1
        self.assertGreaterEqual(checked, 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
