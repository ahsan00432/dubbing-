#!/usr/bin/env python3
"""Round-9 forensic audit fixes: HPF 95/85, room tone -49, TP -1.5,
compression -24 dB / 2.6:1, presence +1.1 dB, auto TTS BG gain 6.5 / max 8.0,
150 Hz mains notch, true-stereo background guard, and stage8 chain order.

Deterministic; no network, no GPU, no TTS, no ffmpeg. Exits non-zero on
failure.
"""
from __future__ import annotations

import sys
from pathlib import Path


def _engine_dir() -> Path:
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent, here.parent / "ahsan_pipeline"):
        if (candidate / "config.py").is_file() and (candidate / "main.py").is_file():
            return candidate
    raise SystemExit("engine tree not found")


ENGINE = _engine_dir()
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

import ast
import importlib
import math


def main() -> int:
    import config

    FAILURES: list[str] = []

    def check(ok: bool, label: str) -> None:
        print(f"  [{'PASS' if ok else 'FAIL'}] {label}")
        if not ok:
            FAILURES.append(label)

    check(config.TTS_HIGHPASS_HZ == 95.0, "TTS_HIGHPASS_HZ == 95.0")
    check(config.DIALOGUE_HIGHPASS_HZ == 85.0, "DIALOGUE_HIGHPASS_HZ == 85.0")
    check(config.ROOM_TONE_TARGET_DBFS == -49.0, "ROOM_TONE_TARGET_DBFS == -49.0")
    check(config.FINAL_TRUE_PEAK_DBTP == -1.5, "FINAL_TRUE_PEAK_DBTP == -1.5")
    check(config.ENABLE_CONTINUOUS_ROOM_TONE is True, "continuous room tone on")
    check(config.ENABLE_TTS_COMPRESSION is True, "TTS compression on")
    check(config.TTS_COMPRESSION_THRESHOLD_DB == -24.0, "threshold -24.0 dB")
    check(config.TTS_COMPRESSION_RATIO == 2.6, "ratio 2.6")
    check(config.TTS_PRESENCE_BOOST_DB == 1.1, "presence +1.1 dB")
    check(config.ENABLE_AUTO_TTS_BG_GAIN is True, "auto TTS BG gain on")
    check(config.TTS_TARGET_BG_MARGIN_DB == 7.5, "target margin 7.5 dB (user profile)")
    check(config.TTS_AUTO_GAIN_MAX_DB == 9.0, "auto gain max 9.0 dB (user profile)")
    check(config.TTS_TARGET_LOUDNESS_LUFS == -16.0, "target -16 LUFS")

    s8 = (ENGINE / "stage8_restore.py").read_text(encoding="utf-8")
    check("_apply_mains_hum_notch" in s8, "stage8 mains-notch function present")
    check("MAINS_HUM_HZ" in s8 and "MAINS_HUM_NOTCH_Q = 25.0" in s8
          and '"AHSAN_MAINS_HUM_HZ", 150.0' in (ENGINE / "config.py").read_text(encoding="utf-8"),
          "notch 150 Hz Q=25 from config AHSAN_MAINS_HUM_HZ (bandreject w=6)")
    check("if ENABLE_TTS_COMPRESSION:" in s8, "compressor gated by ENABLE_TTS_COMPRESSION")
    chain = s8[s8.find("def _apply_studio_mix_chain"):s8.find("def _apply_studio_mix_chain") + 900]
    check(chain.find("_apply_dialogue_highpass") < chain.find("_apply_mains_hum_notch")
          < chain.find("_apply_dynamic_deesser") < chain.find("_apply_dialogue_compressor")
          < chain.find("_apply_presence_bell") < chain.find("_apply_true_peak_ceiling"),
          "chain order HPF->notch->deesser->compressor->presence->ceiling")
    check("95.0" in s8 and "85.0" in s8, "stage8 HPF constants 95/85")

    s9 = (ENGINE / "stage9_mix.py").read_text(encoding="utf-8")
    check("def _auto_tts_gain_db(" in s9, "stage9 auto TTS gain helper")
    check("tts_gain_db: float = 0.0" in s9, "graph builder accepts tts_gain_db")
    check('"auto_tts_gain_db": float(tts_auto_gain)' in s9, "report field auto_tts_gain_db")
    check('"background_channels": int(background_channels)' in s9,
          "report field background_channels")
    check("TTS_TARGET_BG_MARGIN_DB" in s9 and "TTS_AUTO_GAIN_MAX_DB" in s9,
          "stage9 imports auto-gain contract")

    s1 = (ENGINE / "stage1_separate.py").read_text(encoding="utf-8")
    check("def _ensure_true_stereo_background(" in s1, "stage1 true-stereo guard present")
    check("_ensure_true_stereo_background(" in s1[s1.find("def run("):],
          "stage1 wires the guard into run()")

    # Functional: mains notch attenuates 150 Hz, passes 1 kHz.
    try:
        import numpy as np

        stage8 = importlib.import_module("stage8_restore")
        sr = 16000
        t = np.arange(sr * 2) / sr
        sig = (0.5 * np.sin(2 * np.pi * 150 * t)
               + 0.5 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
        out = stage8._apply_mains_hum_notch(sig, sr)

        def band_power(x, f0):
            spec = np.abs(np.fft.rfft(x * np.hanning(len(x))))
            freqs = np.fft.rfftfreq(len(x), 1.0 / sr)
            idx = np.abs(freqs - f0) < 4.0
            return float(np.sum(spec[idx] ** 2))

        check(band_power(out, 150.0) < 0.35 * band_power(sig, 150.0),
              "150 Hz band attenuated >= ~65%")
        check(band_power(out, 1000.0) > 0.75 * band_power(sig, 1000.0),
              "1 kHz band preserved")
    except Exception as exc:
        check(False, f"notch functional test ran ({type(exc).__name__}: {exc})")

    # Functional: auto TTS gain math.
    try:
        stage9 = importlib.import_module("stage9_mix")
        speech = {"rms": 10 ** (-20.0 / 20.0)}   # -20 dBFS
        bed = {"rms": 10 ** (-31.0 / 20.0)}      # -31 dBFS -> margin 11 dB
        gain_calm = stage9._auto_tts_gain_db(speech, bed)
        check(abs(gain_calm - 0.0) < 1e-6, f"no boost when margin ok (got {gain_calm})")
        loud_bed = {"rms": 10 ** (-18.0 / 20.0)}  # margin -2 dB -> capped at user-profile 9.0 dB
        gain_max = stage9._auto_tts_gain_db(speech, loud_bed)
        check(abs(gain_max - 9.0) < 1e-6, f"boost capped at 9.0 dB (user profile; got {gain_max})")
        check(stage9._auto_tts_gain_db({"rms": 0.0}, bed) == 0.0, "zero-speech -> 0.0")
    except Exception as exc:
        check(False, f"auto-gain functional test ran ({type(exc).__name__}: {exc})")

    if FAILURES:
        print(f"audit_fixes_test: {len(FAILURES)} FAILURES")
        return 1
    print("audit_fixes_test: ALL PASS")
    return 0



if __name__ == "__main__":
    sys.exit(main())
