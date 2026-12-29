# AUDIT/UPDATE NOTES (2026-12-15): Stage 6 uses gentle cadence bounds (0.95x-1.20x) preferring natural pacing and a safe retry slowdown; the global clamp is MAX_TTS_STRETCH=1.20/MIN_TTS_STRETCH=0.95 (config.py), and any effective stretch beyond 1.20x is audit-logged. Stage 6 keeps MAYA2_NORMALIZE_TEXT=False, sanitizer-only cleanup, quality-gated source-speaker cloning with named-voice fallback (VOICE_CLONING=True), deterministic named voices and finite fallbacks; stretch bounds are 0.92x-1.18x (config.py); per-line failure paths remain timed silence plus diagnostics.
# AUDIO-REALISM / STAGE 6 AUDIT + AUDIO-CLEANUP AUDIT
# Findings: the old unified loop reused one mutable item across chunks, allowed a
# reference object to reach Maya2Provider, overwrote line-level raw text with
# chunk-level text, could raise on malformed profiles/speaker IDs, and used
# process-local voice caching. QA retries could also replace clean WAVs with
# silent/non-finite candidates, while post-QA pitch separation rewrote WAVs
# without finite-sample guards. Cadence stretch and retry slowdown were broad,
# and several CUDA cleanup calls were unguarded.
# Fallback behavior: cloning is hard-disabled; an episode-level named-voice map
# is persisted by audio_realism.py; every line/chunk is isolated in a fresh dict
# with stale generation keys removed; text helpers catch Exception and preserve
# raw/pre-sanitized strings plus raw model WAVs; bad lines become finite timed
# silence; retries must pass a finite WAV check before replacing clean audio;
# stretch/pitch/QA/mix helpers fall back to the original clip; and diagnostics
# record raw/final durations, sanitizer diffs, stretch ratios, retries, voice
# collisions, and silent/non-finite clip checks. Fatal input/config validation
# outside per-line guards remains explicit. The active run() path discards any
# Stage 3 source references before dispatch; legacy reference-conditioned code
# is gated by VOICE_CLONING and the local-provider guards.
# AUDIO-CLEANUP FINDINGS: the old 115 Hz / 6th-order TTS high-pass had no
# exception guard and could thin vocal warmth; a failed SciPy import or edge case
# could abort a worker. Stage 6 now uses a guarded 1st-order 80 Hz zero-phase
# high-pass, skips silent/short clips, never applies make-up gain, and uses a
# soft peak limiter. All cleanup steps log warnings and fall back to the original
# finite clip or bounded timed silence.
from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
import re
import shutil
import time
import unicodedata
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
from tqdm.auto import tqdm

from config import MAYA2_DIRECT_ONLY as _MAYA2_DIRECT_ONLY  # Maya2-direct master switch
from config import (
    STAGE_DIRS,
    OUTPUT_ROOT,
    CHARACTER_ALIAS_MAP,
    AUDIO_TOKENIZER_MODEL,
    AUDIO_TOKENIZER_REVISION,
    TTS_BACKEND,
    LOCAL_TTS_PROVIDERS,
    TTS_PROVIDER,
    SOURCE_LANGUAGE,
    SOURCE_VOCALS_WAV,
    TTS_REFERENCE_LANGUAGE,
    CLONE_FALLBACK_TO_NAMED_VOICE,
    TTS_CHUNK_PAUSE_MS,
    TTS_FALLBACK_BACKEND,
    TTS_FALLBACK_MODEL,
    TTS_FALLBACK_MODEL_DIR,
    TTS_FALLBACK_MODEL_REVISION,
    TTS_MODEL,
    TTS_MODEL_DIR,
    TTS_MODEL_REVISION,
    TTS_ASR_MAX_CHAR_ERROR_RATE,
    TTS_ASR_NEAR_MISS_MAX_CHAR_ERROR_RATE,
    TTS_ASR_MODEL,
    TTS_ASR_MODEL_DIR,
    TTS_ASR_REVISION,
    MAX_CHARACTER_VOICES,
    TTS_SAMPLE_RATE,
    TARGET_LANGUAGE,
    TTS_GENERATION_STEPS,
    AUTO_REGENERATE_SILENT_TTS,
    TTS_SILENCE_REGENERATION_ATTEMPTS,
    ENABLE_TTS_SPEECH_QA,
    TTS_QA_REGENERATION_ATTEMPTS,
    TTS_QA_RETRY_STEP_INCREMENT,
    TTS_USES_VOICE_CLONING,
    VOICE_CLONING,  # Round-21 audit fix: clone gate referenced it unbound
    MAX_TTS_STRETCH,
    MIN_TTS_STRETCH,
    FINAL_LOUDNESS,
    TARGET_LOUDNESS_LUFS,
    TTS_HIGHPASS_HZ,
    GPU_EXECUTION_MODE,
    VOICE_REFERENCE_FALLBACK_MIN_SEC,
    VOICE_REFERENCE_MAX_SEC,
    ENABLE_MAYA2_EMOTION_TAGS,
    MAYA2_EMOTION_TAG_ALLOWLIST,
    ENABLE_PHONETIC_LEXICON,
    ENABLE_PROSODY_CONTOUR_TRANSFER,
    ENABLE_DRAMATIC_RERANKING,
    DRAMATIC_RERANK_CANDIDATES,
)
from stage5_translate import split_translation_for_tts
from utils_gpu import (
    GPUWorkerError,
    available_cuda_device_ids,
    balanced_speaker_partitions,
    configure_t4_inference,
    run_gpu_workers,
    safe_cuda_cleanup,
    safe_highpass_audio,
    safe_time_stretch,
    soft_limit_audio,
    write_json,
    release_stage_resources,
)
import audio_realism
from voice_profiles import bind_voice_references, save_voice_library
from llm_utils import estimate_syllables

_TTS_QA_REPORT_BATCH_SIZE = 25
# Gentle cadence bounds: prefer 0.95-1.20x (never exceed 1.20 in this normalization);
# only the outer global 0.95-1.20 clamp (config.py) is used when necessary. Wider jumps
# strain formants and swallow consonants.
_SOURCE_CADENCE_MIN_RATE = 0.95
_SOURCE_CADENCE_MAX_RATE = 1.20
_MAX_PITCH_SHIFT_SEMITONES = 1.5
_MAX_TTS_LINE_SECONDS = 120.0
_TTS_HIGHPASS_HZ = float(TTS_HIGHPASS_HZ)
_TTS_HIGHPASS_ORDER = 1
_TTS_PEAK_CEILING = 0.98
_TTS_LIMIT_KNEE = 0.90
_TTS_TRIM_TOP_DB = 36
_TTS_FADE_IN_SEC = 0.015
_TTS_FADE_OUT_SEC = 0.025


def _source_cadence_tts_rate(item: dict, profile: dict | None = None) -> float:
    """Return a bounded 0.96x-1.08x TTS rate for source-line cadence."""
    baseline = 4.0
    if isinstance(profile, dict):
        candidate = profile.get("speaking_rate_sps")
        try:
            candidate = float(candidate)
            if math.isfinite(candidate) and candidate > 0.5:
                baseline = candidate
        except (TypeError, ValueError):
            pass

    duration = float(item.get("end", 0.0)) - float(item.get("start", 0.0))
    if not math.isfinite(duration) or duration <= 0.25:
        return 1.0

    source_text = item.get("source_text")
    if not isinstance(source_text, str):
        source_text = item.get("text")
    if not isinstance(source_text, str):
        source_text = item.get("source", "")
    source_language = str(item.get("source_language", "en")).lower()

    syllables = 0
    if isinstance(source_text, str) and source_text.strip():
        try:
            syllables = int(estimate_syllables(source_text, source_language))
        except (TypeError, ValueError, AttributeError):
            syllables = 0
    if syllables <= 0:
        try:
            syllables = int(item.get("source_syllable_estimate", 0))
        except (TypeError, ValueError):
            syllables = 0
    if syllables <= 0:
        return 1.0

    line_rate = syllables / duration
    ratio = line_rate / baseline
    return float(np.clip(ratio, _SOURCE_CADENCE_MIN_RATE, _SOURCE_CADENCE_MAX_RATE))


def _finite_pitch_shift(value: object) -> float:
    try:
        pitch_shift = float(value) if value is not None else 0.0
    except Exception:
        return 0.0
    if not math.isfinite(pitch_shift):
        return 0.0
    pitch_shift = float(np.clip(pitch_shift, -_MAX_PITCH_SHIFT_SEMITONES, _MAX_PITCH_SHIFT_SEMITONES))
    return pitch_shift if abs(pitch_shift) >= 0.05 else 0.0


class TTSWorkerRecoveryError(RuntimeError):
    """Raised when parallel and serial GPU recovery both fail."""


class TTSQAUnavailableError(RuntimeError):
    """Raised when speech recognition cannot evaluate otherwise valid audio."""


_OMNIVOICE_BACKENDS = {"omnivoice", "omnivoice_fallback"}
_NUMBER_WORDS = {
    "hi": (
        "शून्य|एक|दो|तीन|चार|पाँच|छह|सात|आठ|नौ|दस|ग्यारह|बारह|तेरह|चौदह|"
        "पंद्रह|सोलह|सत्रह|अठारह|उन्नीस|बीस|इक्कीस|बाईस|तेईस|चौबीस|पच्चीस|"
        "छब्बीस|सत्ताईस|अट्ठाईस|उनतीस|तीस|इकतीस|बत्तीस|तैंतीस|चौंतीस|पैंतीस|"
        "छत्तीस|सैंतीस|अड़तीस|उनतालीस|चालीस|इकतालीस|बयालीस|तैंतालीस|चवालीस|"
        "पैंतालीस|छियालीस|सैंतालीस|अड़तालीस|उनचास|पचास|इक्यावन|बावन|तिरपन|"
        "चौवन|पचपन|छप्पन|सत्तावन|अट्ठावन|उनसठ|साठ|इकसठ|बासठ|तिरसठ|चौंसठ|"
        "पैंसठ|छियासठ|सड़सठ|अड़सठ|उनहत्तर|सत्तर|इकहत्तर|बहत्तर|तिहत्तर|चौहत्तर|"
        "पचहत्तर|छिहत्तर|सतहत्तर|अठहत्तर|उन्नासी|अस्सी|इक्यासी|बयासी|तिरासी|"
        "चौरासी|पचासी|छियासी|सतासी|अठासी|नवासी|नब्बे|इक्यानवे|बानवे|तिरानवे|"
        "चौरानवे|पचानवे|छियानवे|सत्तानवे|अट्ठानवे|निन्यानवे"
    ).split("|"),
    "ur": (
        "صفر|ایک|دو|تین|چار|پانچ|چھ|سات|آٹھ|نو|دس|گیارہ|بارہ|تیرہ|چودہ|"
        "پندرہ|سولہ|سترہ|اٹھارہ|انیس|بیس|اکیس|بائیس|تئیس|چوبیس|پچیس|چھبیس|"
        "ستائیس|اٹھائیس|انتیس|تیس|اکتیس|بتیس|تینتیس|چونتیس|پینتیس|چھتیس|سینتیس|"
        "اڑتیس|انتالیس|چالیس|اکتالیس|بیالیس|تینتالیس|چوالیس|پینتالیس|چھیالیس|"
        "سینتالیس|اڑتالیس|انچاس|پچاس|اکیاون|باون|ترپن|چَوّن|پچپن|چھپن|ستاون|"
        "اٹھاون|انسٹھ|ساٹھ|اکسٹھ|باسٹھ|تریسٹھ|چونسٹھ|پینسٹھ|چھیاسٹھ|سڑسٹھ|"
        "اڑسٹھ|انہتر|ستر|اکہتر|بہتر|تہتر|چوہتر|پچھتر|چھہتر|ستتر|اٹھہتر|اناسی|"
        "اسی|اکیاسی|بیاسی|تراسی|چوراسی|پچاسی|چھیاسی|ستاسی|اٹھاسی|نواسی|نوے|"
        "اکانوے|بانوے|ترانوے|چورانوے|پچانوے|چھیانوے|ستانوے|اٹھانوے|ننانوے"
    ).split("|"),
}
_NUMBER_SCALES = {
    "hi": ((10**7, "करोड़"), (10**5, "लाख"), (1000, "हज़ार"), (100, "सौ")),
    "ur": ((10**7, "کروڑ"), (10**5, "لاکھ"), (1000, "ہزار"), (100, "سو")),
}
_MONTH_WORDS = {
    "hi": (
        "जनवरी", "फ़रवरी", "मार्च", "अप्रैल", "मई", "जून",
        "जुलाई", "अगस्त", "सितंबर", "अक्टूबर", "नवंबर", "दिसंबर",
    ),
    "ur": (
        "جنوری", "فروری", "مارچ", "اپریل", "مئی", "جون",
        "جولائی", "اگست", "ستمبر", "اکتوبر", "نومبر", "دسمبر",
    ),
}


def _load_tts_backend(backend: str, model_dir: str, torch):
    if backend in _OMNIVOICE_BACKENDS:
        from omnivoice import OmniVoice

        return OmniVoice.from_pretrained(
            model_dir,
            device_map="cuda:0",
            dtype=torch.float16,
        )
    if backend == "indic_speak":
        import sys as _sys
        model_root = str(Path(model_dir))
        if model_root not in _sys.path:
            _sys.path.insert(0, model_root)
        from inference import TTS as IndicSpeakTTS
        engine = IndicSpeakTTS(model_root)
        for candidate in (
            engine,
            getattr(engine, "model", None),
            getattr(engine, "llm", None),
        ):
            move = getattr(candidate, "to", None)
            if callable(move):
                try:
                    move("cuda:0")
                except Exception:
                    pass
        return engine
    if backend == "indic_f5":
        from transformers import AutoModel

        model = AutoModel.from_pretrained(
            model_dir,
            trust_remote_code=True,
            torch_dtype=torch.float16,
        )
        model = model.to("cuda:0")
        model.eval()
        return model
    raise RuntimeError(f"Unsupported TTS backend: {backend!r}")


def _audio_samples(audio, torch) -> np.ndarray:
    if isinstance(audio, (list, tuple)) and audio:
        audio = audio[0]
    if isinstance(audio, dict):
        audio = audio.get("audio", audio.get("waveform"))
    if isinstance(audio, torch.Tensor):
        audio = audio.detach().float().cpu().numpy()
    samples = np.asarray(audio, dtype=np.float32).reshape(-1)
    if not np.isfinite(samples).all():
        raise RuntimeError("TTS returned non-finite audio samples.")
    if samples.size == 0 or float(np.sqrt(np.mean(np.square(samples)))) < 1e-5:
        raise RuntimeError("TTS returned empty or silent audio.")
    return samples


# ---------------------------------------------------------------------------
# Indic-Speak generation guard.
#
# Indic-Speak is an autoregressive codec LM (Llama-3.2 -> SNAC codes -> Vocos).
# On long lines or unusual proper nouns it can degenerate into a low-bandwidth
# buzz / repeated syllable that sounds like a "vibrating machine". Measured on
# three real stage-6 clips: a broken clip scored 0.058 (64% of energy in
# 80-250 Hz, RMS 0.0065, repetitive codec frames); clean clips scored 0.38-0.43.
# We score every generated clip, retry with different decoding settings only
# when it degenerates, always keep the BEST candidate, and level-match it.
# ---------------------------------------------------------------------------
_INDIC_SPEAK_MIN_CLIP_SCORE = 0.18


def _indic_speak_call_parameters(model) -> tuple[frozenset[str], bool]:
    try:
        params = inspect.signature(model.__call__).parameters
    except (TypeError, ValueError):
        return frozenset(), False
    variadic = any(p.kind == p.VAR_KEYWORD for p in params.values())
    return frozenset(params), variadic


def _indic_speak_decoding_kwargs(
    text: str,
    attempt: int,
    supported: frozenset[str],
    variadic: bool,
) -> dict:
    """Conservative decoding first; vary seed/temperature to escape loops."""
    presets = (
        {"temperature": 0.35, "top_p": 0.85, "top_k": 25},
        {"temperature": 0.65, "top_p": 0.95, "top_k": 50},
        {"temperature": 0.20, "top_p": 0.80, "top_k": 12},
    )
    preset = presets[min(attempt, len(presets) - 1)]
    seed = 1000 + attempt * 7919 + (
        int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:4], 16) % 10000
    )
    wanted = {
        **preset,
        "max_new_tokens": int(np.clip(len(text) * 10, 384, 1024)),
        "seed": seed,
    }
    if variadic:
        return wanted
    return {key: value for key, value in wanted.items() if key in supported}


def _indic_speak_samples(raw) -> np.ndarray:
    if isinstance(raw, (list, tuple)) and raw:
        raw = raw[0]
    if isinstance(raw, dict):
        raw = raw.get("audio", raw.get("waveform"))
    if hasattr(raw, "detach"):
        raw = raw.detach().float().cpu().numpy()
    samples = np.asarray(raw, dtype=np.float32).reshape(-1)
    if not np.isfinite(samples).all():
        raise RuntimeError("Indic-Speak returned non-finite audio samples.")
    return samples


def _indic_speak_clip_score(samples: np.ndarray, sample_rate: int) -> float:
    """Higher = cleaner speech. Combines bandwidth, frame repetition, level."""
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if sample_rate <= 0 or audio.size < int(sample_rate * 0.15) or not np.isfinite(audio).all():
        return 0.0
    rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    if rms < 1e-5:
        return 0.0
    # Use the largest power-of-two FFT that fits inside the clip. Rounding up
    # to the next power of two made audio[:fft_size] shorter than the Hann
    # window whenever the clip was not exactly a power-of-two length.
    available = min(int(audio.size), int(sample_rate))
    if available < 1:
        return 0.0
    fft_size = 1 << (available.bit_length() - 1)
    if fft_size < 512:
        return 0.5
    window = audio[:fft_size] * np.hanning(fft_size).astype(np.float32)
    power = np.abs(np.fft.rfft(window)) ** 2
    frequencies = np.fft.rfftfreq(fft_size, 1.0 / sample_rate)
    high_band = float(power[frequencies >= 250.0].sum()) / (float(power.sum()) + 1e-12)

    window_size, hop = int(sample_rate * 0.04), int(sample_rate * 0.02)
    frames = []
    for start in range(0, min(len(audio), 3 * sample_rate) - window_size, hop):
        segment = audio[start:start + window_size] * np.hanning(window_size)
        magnitude = np.abs(np.fft.rfft(segment, 1024))[:256] + 1e-8
        frames.append(magnitude / magnitude.max())
    repetition = 0.0
    if len(frames) > 15:
        matrix = np.asarray(frames, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1)
        similarities = []
        for lag in range(2, 13):
            left, right = matrix[:-lag], matrix[lag:]
            similarities.append(float(np.mean(
                np.sum(left * right, axis=1)
                / (norms[:-lag] * norms[lag:] + 1e-9)
            )))
        repetition = float(np.mean(similarities))
    level = min(1.0, rms / 0.015)
    return float(high_band * (1.0 - min(repetition, 0.95)) * level)


def _indic_speak_level_match(
    samples: np.ndarray,
    target_rms: float = 0.025,
    max_gain: float = 6.0,
) -> tuple[np.ndarray, float]:
    """Level-match clips so one quiet generation is not inaudible in the mix."""
    rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
    if rms < 1e-6:
        return samples, 1.0
    gain = float(np.clip(target_rms / rms, 0.5, max_gain))
    return np.clip(samples * gain, -0.95, 0.95).astype(np.float32), gain


def _indic_speak_generate(model, text: str, speaker: str, item: dict) -> np.ndarray:
    """Generate one chunk, regenerating only if the codec LM degenerated."""
    supported, variadic = _indic_speak_call_parameters(model)
    best_audio = None
    best_score = -1.0
    attempts = 0
    for attempt in range(3):
        kwargs = _indic_speak_decoding_kwargs(text, attempt, supported, variadic)
        try:
            raw = model(text, speaker=speaker, **kwargs)
        except TypeError:
            if not kwargs:
                raise
            raw = model(text, speaker=speaker)
        samples = _indic_speak_samples(raw)
        attempts = attempt + 1
        score = _indic_speak_clip_score(samples, TTS_SAMPLE_RATE)
        if score > best_score:
            best_audio, best_score = samples, score
        if score >= _INDIC_SPEAK_MIN_CLIP_SCORE:
            break
    if best_audio is None or best_audio.size == 0:
        raise RuntimeError("Indic-Speak returned no usable audio.")
    degraded = best_score < _INDIC_SPEAK_MIN_CLIP_SCORE
    matched, gain = _indic_speak_level_match(best_audio)
    item["tts_audio_diagnostics"] = {
        "clip_score": round(best_score, 4),
        "generation_attempts": attempts,
        "degeneracy_detected": degraded,
        "level_gain": round(gain, 3),
    }
    if degraded:
        print(
            f"WARNING: Indic-Speak produced a low-bandwidth/buzzy clip after "
            f"{attempts} attempt(s) (score {best_score:.3f}); keeping the best.",
            flush=True,
        )
    return matched


# OmniVoice `instruct` is a closed vocabulary of comma-separated tags. Free-form
# style prose from the character profiles is rejected with
# "Unsupported instruct items found ...". Map it onto supported tags instead.
_OMNIVOICE_INSTRUCT_TAGS = frozenset({
    "american accent", "australian accent", "british accent", "canadian accent",
    "child", "chinese accent", "elderly", "female", "high pitch", "indian accent",
    "japanese accent", "korean accent", "low pitch", "male", "middle-aged",
    "moderate pitch", "portuguese accent", "russian accent", "teenager",
    "very high pitch", "very low pitch", "whisper", "young adult",
})


def _omnivoice_instruct(item: dict) -> str:
    profile = item.get("character_profile")
    profile = profile if isinstance(profile, dict) else {}
    raw = " ".join(
        value.casefold()
        for value in (
            item.get("tts_instruct", ""),
            profile.get("gender_presentation", ""),
            profile.get("age_range", ""),
            profile.get("style_prompt", ""),
            profile.get("acoustic_voice_style", ""),
        )
        if isinstance(value, str)
    )
    tags = []
    if "female" in raw or "woman" in raw:
        tags.append("female")
    elif "male" in raw or "man" in raw:
        tags.append("male")
    if "middle-aged" in raw or "middle aged" in raw:
        tags.append("middle-aged")
    elif "elderly" in raw or "senior" in raw:
        tags.append("elderly")
    elif "teenager" in raw or "teen" in raw:
        tags.append("teenager")
    elif "child" in raw:
        tags.append("child")
    else:
        tags.append("young adult")
    try:
        pitch = float(item.get("pitch_shift_semitones", 0) or 0)
    except (TypeError, ValueError):
        pitch = 0.0
    if pitch >= 1.5:
        tags.append("very high pitch")
    elif pitch >= 0.5:
        tags.append("high pitch")
    elif pitch <= -1.5:
        tags.append("very low pitch")
    elif pitch <= -0.5:
        tags.append("low pitch")
    else:
        tags.append("moderate pitch")
    if "whisper" in raw:
        tags.append("whisper")
    instruct = ", ".join(tags)
    assert all(tag in _OMNIVOICE_INSTRUCT_TAGS for tag in tags)
    return instruct


def _generate_tts_chunks(
    model,
    backend: str,
    text_chunks: list[str],
    item: dict,
    reference: dict | None,
    instruct_only: bool,
    model_dir: str,
    generation_steps: int,
    torch,
) -> np.ndarray:
    generated_chunks = []
    chunk_pause_ms: list[float] = []
    for chunk_index, chunk in enumerate(text_chunks):
        if backend in _OMNIVOICE_BACKENDS:
            if instruct_only:
                omni_kwargs = {
                    "text": chunk,
                    "instruct": _omnivoice_instruct(item),
                    "num_step": generation_steps,
                }
            else:
                # Quality-gated source-reference generation (VOICE_CLONING=True):
                # pass the Stage 3/5 reference into OmniVoice.generate with
                # signature-probed kwargs; fall back to the named-voice
                # instruct path when CLONE_FALLBACK_TO_NAMED_VOICE allows it.
                omni_kwargs = {"text": chunk, "num_step": generation_steps}
                _ref_audio = str((reference or {}).get("audio") or "")
                _ref_text = str((reference or {}).get("text") or "")
                _ref_sent = False
                try:
                    import inspect as _inspect

                    _params = _inspect.signature(model.generate).parameters
                    _accepts_var = any(
                        pk.kind == pk.VAR_KEYWORD for pk in _params.values()
                    )
                    if _ref_audio and Path(_ref_audio).is_file():
                        for _name in (
                            "reference_audio",
                            "ref_audio",
                            "reference_wav",
                            "spk_ref_audio",
                        ):
                            if _name in _params:
                                omni_kwargs[_name] = _ref_audio
                                _ref_sent = True
                                break
                    if _ref_text:
                        for _name in (
                            "reference_text",
                            "ref_text",
                            "spk_ref_text",
                        ):
                            if _name in _params:
                                omni_kwargs[_name] = _ref_text
                                _ref_sent = True
                                break
                    if _accepts_var and _ref_audio and Path(_ref_audio).is_file():
                        omni_kwargs.setdefault("reference", reference or {})
                except (TypeError, ValueError, OSError):
                    _ref_sent = False
                if not _ref_sent:
                    if not CLONE_FALLBACK_TO_NAMED_VOICE:
                        raise RuntimeError(
                            "OmniVoice reference kwargs unavailable and "
                            "CLONE_FALLBACK_TO_NAMED_VOICE=False."
                        )
                    omni_kwargs = {
                        "text": chunk,
                        "instruct": _omnivoice_instruct(item),
                        "num_step": generation_steps,
                    }
                    print(
                        "WARNING: clone reference not accepted by "
                        "OmniVoice.generate; using named-voice instruct path.",
                        flush=True,
                    )
            style_prompt = item.get("tts_style_prompt")
            speaker_seed = item.get("tts_seed")
            try:
                omni_parameters = inspect.signature(model.generate).parameters
                if isinstance(style_prompt, str) and style_prompt.strip():
                    if "style_prompt" in omni_parameters or any(
                        parameter.kind == parameter.VAR_KEYWORD
                        for parameter in omni_parameters.values()
                    ):
                        omni_kwargs["style_prompt"] = style_prompt.strip()
                if speaker_seed is not None:
                    if "seed" in omni_parameters or any(
                        parameter.kind == parameter.VAR_KEYWORD
                        for parameter in omni_parameters.values()
                    ):
                        omni_kwargs["seed"] = int(speaker_seed)
                if "language" in omni_parameters:
                    omni_kwargs["language"] = TARGET_LANGUAGE
            except (TypeError, ValueError):
                pass
            generated = model.generate(**omni_kwargs)
            if not isinstance(generated, (list, tuple)) or not generated:
                raise RuntimeError("OmniVoice returned no audio.")
            audio = generated[0]
        elif backend == "indic_f5":
            raise RuntimeError(
                "IndicF5 is disabled: it requires a reference transcript/audio "
                "and has no quality-gated cloning path in this build."
            )
            indic_kwargs = {"text": chunk}
            style_prompt = item.get("tts_style_prompt")
            speaker_seed = item.get("tts_seed")
            try:
                indic_parameters = inspect.signature(model.__call__).parameters
                if isinstance(style_prompt, str) and style_prompt.strip():
                    if "style_prompt" in indic_parameters or any(
                        parameter.kind == parameter.VAR_KEYWORD
                        for parameter in indic_parameters.values()
                    ):
                        indic_kwargs["style_prompt"] = style_prompt.strip()
                if speaker_seed is not None:
                    if "seed" in indic_parameters or any(
                        parameter.kind == parameter.VAR_KEYWORD
                        for parameter in indic_parameters.values()
                    ):
                        indic_kwargs["seed"] = int(speaker_seed)
            except (TypeError, ValueError):
                pass
            audio = model(**indic_kwargs)
        elif backend == "indic_speak":
            speaker = str(item.get("tts_speaker") or "Amit")
            if speaker not in _INDIC_SPEAK_VALID_SPEAKERS:
                speaker = "Amit"
            audio = _indic_speak_generate(model, chunk, speaker, item)
        else:
            raise RuntimeError(f"Unsupported TTS backend: {backend!r}")
        chunk_samples = _trim_and_fade_tts(
            _audio_samples(audio, torch),
            TTS_SAMPLE_RATE,
            label=f"line_{item.get('index', 0)}_chunk_{chunk_index}",
        )
        generated_chunks.append(chunk_samples)
        if chunk_index < len(text_chunks) - 1:
            pause_ms = (
                max(TTS_CHUNK_PAUSE_MS, 280)
                if chunk.rstrip().endswith(("...", "…"))
                else TTS_CHUNK_PAUSE_MS
            )
            chunk_pause_ms.append(pause_ms)
    generated_chunks = _level_match_chunks(generated_chunks)
    return _stitch_chunks_with_crossfade(
        generated_chunks,
        chunk_pause_ms,
        TTS_SAMPLE_RATE,
    )


def _select_energy_reference(reference: dict, item: dict) -> tuple[dict, str]:
    variants = reference.get("energy_references")
    if not isinstance(variants, dict) or not variants:
        return reference, str(reference.get("primary_energy", "neutral"))

    if item.get("segment_emotion") == "angry/intense":
        intense_reference = variants.get("intense", variants.get("expressive"))
        if isinstance(intense_reference, dict):
            return intense_reference, (
                "intense" if "intense" in variants else "expressive"
            )

    try:
        source_rms_dbfs = float(item["source_vocal_rms_dbfs"])
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Subtitle {item.get('index', '?')} has no valid source-vocal RMS "
            "measurement for multi-energy voice conditioning."
        ) from exc

    usable = []
    for energy, candidate in variants.items():
        if not isinstance(candidate, dict) or not isinstance(candidate.get("audio"), str):
            raise RuntimeError(f"Voice reference for energy bucket {energy!r} is invalid.")
        try:
            candidate_rms_dbfs = float(candidate["rms_dbfs"])
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Voice reference for energy bucket {energy!r} has no valid RMS metadata."
            ) from exc
        usable.append(
            (abs(candidate_rms_dbfs - source_rms_dbfs), str(energy), candidate)
        )
    if not usable:
        raise RuntimeError(
            f"No energy-matched voice reference is available for subtitle {item.get('index', '?')}."
        )
    _, energy, selected = min(usable, key=lambda row: row[0])
    return selected, energy


def _validate_voice_reference_duration(
    speaker_id: str,
    energy: str,
    duration: float,
    reference_tier: str | None,
) -> None:
    if not VOICE_REFERENCE_FALLBACK_MIN_SEC <= duration <= VOICE_REFERENCE_MAX_SEC:
        raise RuntimeError(
            f"{energy} source voice reference for {speaker_id} is {duration:.2f}s; "
            f"the {reference_tier or 'standard'} reference tier requires a clean "
            f"{VOICE_REFERENCE_FALLBACK_MIN_SEC:.1f}–{VOICE_REFERENCE_MAX_SEC:.0f} "
            "second clip."
        )


def _tts_voice_design_instruct(profile: dict) -> str:
    age = profile.get("age_range", profile.get("age"))
    age_label = age.strip() if isinstance(age, str) and age.strip() else "adult"
    gender = str(profile.get("gender_presentation", "unknown")).casefold()
    style = profile.get("style_prompt") or profile.get("acoustic_voice_style")
    if isinstance(style, str) and style.strip():
        return f"{style.strip()}, {age_label}, natural conversational delivery"
    if gender not in {"female", "male"}:
        return f"{age_label} natural conversational voice"
    return f"{gender}, {age_label}, natural conversational voice"


def _integer_to_spoken_words(number: int, language: str) -> str:
    if number < 0:
        raise ValueError(f"Expected a non-negative integer, got {number}.")
    words = _NUMBER_WORDS[language]
    if number < len(words):
        return words[number]
    for scale, scale_word in _NUMBER_SCALES[language]:
        if number >= scale:
            quotient, remainder = divmod(number, scale)
            parts = [_integer_to_spoken_words(quotient, language), scale_word]
            if remainder:
                parts.append(_integer_to_spoken_words(remainder, language))
            return " ".join(parts)
    raise RuntimeError(f"Could not convert {number} to {language} spoken words.")


def _year_to_spoken_words(year: int, language: str) -> str:
    if 1900 <= year <= 1999:
        century, remainder = (("उन्नीस", "सौ") if language == "hi" else ("انیس", "سو"))
        parts = [century, remainder]
        if remainder_value := year % 100:
            parts.append(_integer_to_spoken_words(remainder_value, language))
        return " ".join(parts)
    if 2000 <= year <= 2099:
        thousand = "दो हज़ार" if language == "hi" else "دو ہزار"
        remainder = year % 100
        return (
            f"{thousand} {_integer_to_spoken_words(remainder, language)}"
            if remainder
            else thousand
        )
    return _integer_to_spoken_words(year, language)


def _spoken_number(value: str, language: str) -> str:
    value = value.replace(",", "")
    sign = ""
    if value.startswith(("-", "+")):
        sign, value = value[0], value[1:]
    if "." in value:
        whole, fraction = value.split(".", 1)
        decimal_word = "दशमलव" if language == "hi" else "اعشاریہ"
        result = " ".join(
            (
                _integer_to_spoken_words(int(whole or "0"), language),
                decimal_word,
                *(
                    _NUMBER_WORDS[language][int(digit)]
                    for digit in fraction
                ),
            )
        )
    else:
        result = _integer_to_spoken_words(int(value), language)
    if sign == "-":
        result = ("माइनस " if language == "hi" else "منفی ") + result
    return result


def apply_urdu_contextual_diacritics(text: str) -> str:
    text = re.sub(
        r"(?<![\u0600-\u06ff])اس(?=\s+(?:نے|کو|کا|کی|کے|سے|پر)(?![\u0600-\u06ff]))",
        "اُس",
        text,
    )
    text = re.sub(
        r"(?<![\u0600-\u06ff])ان(?=\s+(?:نے|کو|کا|کی|کے|سے|پر)(?![\u0600-\u06ff]))",
        "اُن",
        text,
    )
    text = re.sub(
        r"(?<![\u0600-\u06ff])اس(?=\s+(?:وقت|طرح|بار|بات|لئے|لیے)(?![\u0600-\u06ff]))",
        "اِس",
        text,
    )
    text = re.sub(
        r"(?<![\u0600-\u06ff])ان(?=\s+(?:وقت|طرح|بار|بات|لئے|لیے)(?![\u0600-\u06ff]))",
        "اِن",
        text,
    )
    text = re.sub(
        r"(?<![\u0600-\u06ff])اس(?=\s+(?!(?:وقت|طرح|بار|بات|لئے|لیے)(?![\u0600-\u06ff]))"
        r"[\u0600-\u06ff]+\s+(?:نے|کو|کا|کی|کے|سے|پر)(?![\u0600-\u06ff]))",
        "اُس",
        text,
    )
    text = re.sub(
        r"(?<![\u0600-\u06ff])ان(?=\s+(?!(?:وقت|طرح|بار|بات|لئے|لیے)(?![\u0600-\u06ff]))"
        r"[\u0600-\u06ff]+\s+(?:نے|کو|کا|کی|کے|سے|پر)(?![\u0600-\u06ff]))",
        "اُن",
        text,
    )
    text = re.sub(
        r"(?<![\u0600-\u06ff])کل(?=\s+(?:[0-9۰-۹٠-٩]+|ملا\s+کر|رقم|افراد|دنیا|"
        r"ایک|دو|تین|چار|پانچ|چھ|سات|آٹھ|نو|دس|سَو|ہزار|لاکھ|کروڑ)"
        r"(?![\u0600-\u06ff]))",
        "کُل",
        text,
    )
    country_context = re.compile(
        r"(?:^|[\s،,؛.!؟])(?:بھر|کے\s+لیے|کی\s+خاطر|دشمن|حکومت)"
        r"(?=$|[\s،,؛.!؟])"
    )

    def country_or_name(match: re.Match[str]) -> str:
        start, end = match.span()
        context = text[max(0, start - 28) : min(len(text), end + 32)]
        return "مُلک" if country_context.search(context) else match.group(0)

    text = re.sub(
        r"(?<![\u0600-\u06ff])ملک(?![\u0600-\u06ff])",
        country_or_name,
        text,
    )
    for plain, vocalized in (
        ("جان من", "جانِ من"),
        ("دل نادان", "دلِ نادان"),
        ("حد ادب", "حدِ ادب"),
    ):
        text = re.sub(
            rf"(?<![\u0600-\u06ff]){re.escape(plain)}(?=$|[\s،,؛.!؟])",
            vocalized,
            text,
        )
    return text


def _normalize_indic_text_unsafe(text: str, target_language: str) -> str:
    language = target_language.lower()
    if language not in {"hi", "ur"}:
        raise ValueError(f"Number normalization does not support {language!r}.")
    text = re.sub(r"\[[^\]]*\]", " ", text)
    text = re.sub(r"\*{1,2}", "", text)
    digit_translation = str.maketrans(
        "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫٬",
        "01234567890123456789.,",
    )
    text = text.translate(digit_translation)
    def date_replacement(match: re.Match[str]) -> str:
        first, second, third = match.groups()
        if len(first) == 4 or int(first) > 31:
            year, month, day = int(first), int(second), int(third)
        else:
            day, month, year = int(first), int(second), int(third)
        if not 1 <= month <= 12 or not 1 <= day <= 31:
            return match.group(0)
        if year < 100:
            year += 2000 if year < 50 else 1900
        return " ".join(
            (
                _integer_to_spoken_words(day, language),
                _MONTH_WORDS[language][month - 1],
                _year_to_spoken_words(year, language),
            )
        )

    text = re.sub(
        r"(?<!\d)(\d{1,4})[./-](\d{1,2})[./-](\d{1,4})(?!\d)",
        date_replacement,
        text,
    )

    def time_replacement(match: re.Match[str]) -> str:
        hour, minute, seconds, meridiem = match.groups()
        hour_value, minute_value = int(hour), int(minute)
        if hour_value > 23 or minute_value > 59:
            return match.group(0)
        if language == "hi":
            joiner, minute_word = "बजकर", "मिनट"
            period_words = {"am": "सुबह", "pm": "शाम"}
            clock_word = "बजे"
        else:
            joiner, minute_word = "بج کر", "منٹ"
            period_words = {"am": "صبح", "pm": "شام"}
            clock_word = "بجے"
        parts = [_integer_to_spoken_words(hour_value, language)]
        if minute_value:
            parts.extend(
                (
                    joiner,
                    _integer_to_spoken_words(minute_value, language),
                    minute_word,
                )
            )
        else:
            parts.append(clock_word)
        if seconds and int(seconds):
            parts.extend(
                (
                    _integer_to_spoken_words(int(seconds), language),
                    "सेकंड" if language == "hi" else "سیکنڈ",
                )
            )
        if meridiem:
            parts.append(period_words[meridiem.replace(".", "").lower()])
        return " ".join(parts)

    text = re.sub(
        r"(?<!\d)(\d{1,2}):(\d{2})(?::(\d{2}))?\s*(a\.m\.|p\.m\.|am|pm)?(?!\d)",
        time_replacement,
        text,
        flags=re.IGNORECASE,
    )

    def currency_replacement(match: re.Match[str]) -> str:
        prefix = match.group(1)
        amount = match.group(2) if prefix else match.group(3)
        suffix = match.group(4)
        currency = (prefix or suffix or "").strip().casefold()
        number = _spoken_number(amount, language)
        singular = amount.replace(",", "") in {"1", "1.0"}
        if currency in {"₹", "rs", "rs.", "rupee", "rupees"}:
            unit = (
                ("रुपया" if singular else "रुपये")
                if language == "hi"
                else ("روپیہ" if singular else "روپے")
            )
        else:
            unit = "डॉलर" if language == "hi" else "ڈالر"
        return f"{number} {unit}"

    text = re.sub(
        r"(?i)(₹|rs\.?\s*|rupees?\s*|\$\s*|usd\s*)"
        r"([+-]?\d[\d,]*(?:\.\d+)?)"
        r"|\b([+-]?\d[\d,]*(?:\.\d+)?)\s*(₹|rs\.?|rupees?)",
        currency_replacement,
        text,
    )

    def percentage_replacement(match: re.Match[str]) -> str:
        percent_word = "प्रतिशत" if language == "hi" else "فیصد"
        return f"{_spoken_number(match.group(1), language)} {percent_word}"

    text = re.sub(
        r"(?<!\w)([+-]?\d[\d,]*(?:\.\d+)?)\s*%(?!\w)",
        percentage_replacement,
        text,
    )

    def number_replacement(match: re.Match[str]) -> str:
        value = match.group(0)
        if value.isdigit() and len(value) == 4 and 1900 <= int(value) <= 2099:
            return _year_to_spoken_words(int(value), language)
        return _spoken_number(value, language)

    normalized = re.sub(
        r"(?<!\w)[+-]?\d[\d,]*(?:\.\d+)?(?!\w)",
        number_replacement,
        text,
    )
    if language == "ur":
        normalized = apply_urdu_contextual_diacritics(normalized)
    return normalized


def normalize_indic_text(text: object, target_language: object) -> str:
    """Exception-safe wrapper around the numeric/date/currency normalizer."""
    raw = "" if text is None else str(text)
    try:
        language = str(target_language or "").strip().lower()
        if language not in {"hi", "ur"}:
            raise ValueError(f"Number normalization does not support {language!r}.")
        return _normalize_indic_text_unsafe(raw, language)
    except Exception as exc:
        audio_realism.bump("text_fallbacks")
        audio_realism.warn(
            f"Indic text normalization failed; preserving original text: {type(exc).__name__}: {exc}"
        )
        return raw


def _normalize_numbers_for_tts(text: object, language: object) -> str:
    try:
        return normalize_indic_text("" if text is None else str(text), language)
    except Exception as exc:
        audio_realism.bump("text_fallbacks")
        audio_realism.warn(f"Number normalization wrapper failed: {type(exc).__name__}: {exc}")
        return "" if text is None else str(text)


def _apply_cadence_tts_rate(
    samples: np.ndarray, sample_rate: int, rate: float, *, max_rate: float | None = None
) -> np.ndarray:
    """Guarded cadence/duration stretch; returns original audio on failure.

    ``max_rate`` optionally widens the speed-up bound for the Stage 6
    duration-fit pass; the cadence byte-for-byte bounds apply otherwise.
    """
    try:
        audio = np.nan_to_num(
            np.asarray(samples, dtype=np.float32).reshape(-1),
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        if audio.size == 0:
            return audio
        _max_rate = _SOURCE_CADENCE_MAX_RATE
        try:
            if max_rate is not None and math.isfinite(float(max_rate)):
                _max_rate = float(max_rate)
        except Exception:
            pass
        stretched, backend, effective = safe_time_stretch(
            audio,
            sample_rate,
            rate,
            label="stage6 cadence",
            min_rate=_SOURCE_CADENCE_MIN_RATE,
            max_rate=_max_rate,
        )
        if backend not in {"none", "too_short"}:
            audio_realism.record(
                "cadence",
                backend=backend,
                requested_rate=round(float(rate), 4),
                effective_rate=round(float(effective), 4),
            )
        return np.asarray(stretched, dtype=np.float32).reshape(-1)
    except Exception as exc:
        audio_realism.warn(f"Cadence stretch failed; using original audio: {type(exc).__name__}: {exc}")
        return np.asarray(samples, dtype=np.float32).reshape(-1)


def _rubberband_pitch_shift(
    samples: np.ndarray,
    sample_rate: int,
    semitones: float,
) -> tuple[np.ndarray | None, str]:
    """Pitch-shift via Rubber Band (CLI, then pyrubberband); never raises.

    Returns ``(shifted, backend)`` on success or ``(None, reason)`` when no
    Rubber Band backend is usable, so callers can fall back to the legacy
    librosa phase vocoder. Rubber Band preserves formants/transients far
    better than a phase vocoder, which matters because every Stage 4
    speaker carries a small pitch offset.
    """
    try:
        audio = np.nan_to_num(
            np.asarray(samples, dtype=np.float32).reshape(-1),
            copy=False, nan=0.0, posinf=0.0, neginf=0.0,
        )
        sr = max(1, int(sample_rate))
        shift = float(semitones)
        if audio.size < 16 or not math.isfinite(shift) or shift == 0.0:
            return None, "rubberband_skipped"
        rubberband_binary = shutil.which("rubberband")
        if rubberband_binary:
            try:
                import subprocess
                import tempfile

                with tempfile.TemporaryDirectory(prefix="pitch_rb_") as tmp:
                    in_path = Path(tmp) / "input.wav"
                    out_path = Path(tmp) / "output.wav"
                    sf.write(str(in_path), audio, sr, subtype="PCM_16")
                    completed = subprocess.run(
                        [
                            rubberband_binary,
                            "-p", f"{shift:.4f}",
                            "--formant",
                            "-o", str(out_path), str(in_path),
                        ],
                        check=False, capture_output=True, text=True, timeout=120,
                    )
                    if completed.returncode == 0 and out_path.is_file():
                        shifted, shifted_rate = sf.read(
                            str(out_path), dtype="float32", always_2d=True
                        )
                        candidate = np.asarray(shifted, dtype=np.float32).reshape(-1)
                        if (
                            int(shifted_rate) == sr
                            and candidate.size >= 16
                            and abs(candidate.size - audio.size) <= max(16, int(0.10 * audio.size))
                            and np.isfinite(candidate).all()
                        ):
                            peak = float(np.max(np.abs(candidate)))
                            if peak > 0.999:
                                candidate = (candidate * (0.999 / peak)).astype(np.float32, copy=False)
                            return candidate, "rubberband_cli"
            except Exception:
                pass
        try:
            import pyrubberband as pyrb

            shifted = pyrb.pitch_shift(audio, sr, shift)
            candidate = np.nan_to_num(
                np.asarray(shifted, dtype=np.float32).reshape(-1),
                copy=False, nan=0.0, posinf=0.0, neginf=0.0,
            )
            if candidate.size >= 16 and abs(candidate.size - audio.size) <= max(16, int(0.10 * audio.size)):
                peak = float(np.max(np.abs(candidate))) if candidate.size else 0.0
                if peak > 0.999:
                    candidate = (candidate * (0.999 / peak)).astype(np.float32, copy=False)
                return candidate, "pyrubberband"
        except Exception:
            pass
        return None, "rubberband_unavailable"
    except Exception:
        return None, "rubberband_error"


def _apply_voice_pitch_shift(
    samples: np.ndarray,
    sample_rate: int,
    semitones: float,
) -> np.ndarray:
    """Best-effort bounded pitch shift; never raises or returns non-finite audio."""
    audio = np.nan_to_num(np.asarray(samples, dtype=np.float32).reshape(-1), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    try:
        shift = _finite_pitch_shift(semitones)
        if not shift or audio.size == 0 or int(sample_rate) <= 0:
            return audio
        shifted, backend = _rubberband_pitch_shift(audio, int(sample_rate), shift)
        if shifted is None:
            import librosa

            shifted = librosa.effects.pitch_shift(audio, sr=int(sample_rate), n_steps=shift)
            backend = "librosa_phase_vocoder"
        try:
            audio_realism.record(
                "pitch_shift",
                backend=backend,
                semitones=round(float(shift), 3),
            )
        except Exception:
            pass
        shifted = np.nan_to_num(np.asarray(shifted, dtype=np.float32).reshape(-1), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        if shifted.size == 0:
            return audio
        limited, limiter_status = soft_limit_audio(
            shifted,
            ceiling=_TTS_PEAK_CEILING,
            knee=_TTS_LIMIT_KNEE,
            label="stage6_pitch_shift",
        )
        limited = np.asarray(limited, dtype=np.float32).reshape(-1)
        if limiter_status.get("applied"):
            audio_realism.bump("peak_limited_clips")
        if str(limiter_status.get("reason", "")).startswith("limiter_exception"):
            audio_realism.bump("peak_limit_fallbacks")
        return limited
    except Exception as exc:
        audio_realism.warn(f"Pitch shift skipped; using original audio: {type(exc).__name__}: {exc}")
        return audio


def _highpass_tts_audio(
    samples: np.ndarray,
    sample_rate: int,
    cutoff_hz: float | None = None,
    *,
    label: str = "tts",
) -> tuple[np.ndarray, dict]:
    """Guarded gentle TTS high-pass; returns finite audio plus a status dict."""
    cutoff = _TTS_HIGHPASS_HZ if cutoff_hz is None else float(cutoff_hz)
    cleaned, status = safe_highpass_audio(
        samples,
        sample_rate,
        cutoff_hz=cutoff,
        order=_TTS_HIGHPASS_ORDER,
        label=label,
    )
    cleaned = np.nan_to_num(
        np.asarray(cleaned, dtype=np.float32).reshape(-1),
        copy=False,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    try:
        if status.get("applied"):
            audio_realism.bump("highpass_applied")
        else:
            audio_realism.bump("highpass_fallbacks")
            reason = str(status.get("reason", ""))
            if reason in {
                "input_conversion_failed",
                "invalid_cutoff_or_sample_rate",
                "scipy_unavailable",
                "filtered_output_unusable",
                "filter_exception",
            }:
                audio_realism.bump("highpass_filter_failures")
        audio_realism.record_audio(
            "stage6_highpass",
            label=label,
            highpass_hz=round(cutoff, 2),
            highpass_status=status,
            status="applied" if status.get("applied") else "fallback",
            fallback_used=not bool(status.get("applied")),
            voice_cloning=False,
        )
    except Exception as exc:
        audio_realism.warn(
            f"Stage 6 high-pass diagnostics failed: {type(exc).__name__}: {exc}"
        )
    return cleaned, status


def _stage6_audio_metrics(samples: np.ndarray) -> dict:
    """Small JSON-safe before/after metric helper that never raises."""
    try:
        audio = np.nan_to_num(
            np.asarray(samples, dtype=np.float32).reshape(-1),
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        rms = (
            float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
            if audio.size
            else 0.0
        )
        return {
            "peak": round(peak, 6),
            "rms": round(rms, 8),
            "peak_dbfs": float(round(20.0 * math.log10(max(peak, 1e-8)), 2)),
            "rms_dbfs": float(round(20.0 * math.log10(max(rms, 1e-8)), 2)),
            "silent": bool(audio.size == 0 or peak < 1e-5 or rms < 1e-7),
            "clipped": bool(peak >= 0.999),
            "finite": bool(audio.size and np.isfinite(audio).all()),
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "finite": False}


def _trim_and_fade_tts(
    samples: np.ndarray,
    sample_rate: int,
    *,
    label: str = "tts",
) -> np.ndarray:
    """Clean, trim, fade, and softly limit one TTS clip without ever raising."""
    try:
        original = np.nan_to_num(
            np.asarray(samples, dtype=np.float32).reshape(-1),
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        before = _stage6_audio_metrics(original)
        if original.size == 0 or before.get("silent"):
            audio_realism.record_audio(
                "stage6_cleanup",
                label=label,
                status="skipped_silent",
                before=before,
                after=before,
                fallback_used=False,
                voice_cloning=False,
            )
            return original
        audio, highpass_status = _highpass_tts_audio(
            original, sample_rate, label=label
        )
        cleanup_fallback = not bool(highpass_status.get("applied"))
        if audio.size == 0 or float(np.max(np.abs(audio))) <= 1e-8:
            audio = original.copy()
            cleanup_fallback = True
            highpass_status = {
                **highpass_status,
                "reason": "filtered_audio_silent_reverted",
                "applied": False,
            }
        # Best-effort leading/trailing trim. A missing librosa or any edge case
        # falls back to a bounded RMS trim, then to the untrimmed finite clip.
        try:
            import librosa

            trimmed, _bounds = librosa.effects.trim(
                audio, top_db=_TTS_TRIM_TOP_DB
            )
            audio = np.asarray(trimmed, dtype=np.float32).copy()
        except Exception as exc:
            audio_realism.warn(
                f"{label}: librosa trim unavailable; using bounded RMS trim: "
                f"{type(exc).__name__}: {exc}"
            )
            try:
                frame_size = max(1, int(round(sample_rate * 0.01)))
                frame_count = max(1, int(np.ceil(len(audio) / frame_size)))
                padded = np.pad(
                    audio, (0, frame_count * frame_size - len(audio))
                )
                frames = padded.reshape(frame_count, frame_size)
                frame_rms = np.sqrt(
                    np.mean(np.square(frames, dtype=np.float64), axis=1)
                )
                threshold = float(np.max(frame_rms)) * 10 ** (
                    -_TTS_TRIM_TOP_DB / 20
                )
                active = np.flatnonzero(frame_rms >= threshold)
                if active.size:
                    start = int(active[0]) * frame_size
                    end = min(len(audio), (int(active[-1]) + 1) * frame_size)
                    audio = audio[start:end].copy()
            except Exception:
                cleanup_fallback = True
        if audio.size == 0:
            audio = original.copy()
            cleanup_fallback = True
        # Very short edge fades prevent clicks without raising the noise floor.
        try:
            fade_in_samples = min(
                int(round(sample_rate * _TTS_FADE_IN_SEC)), len(audio) // 2
            )
            fade_out_samples = min(
                int(round(sample_rate * _TTS_FADE_OUT_SEC)), len(audio) // 2
            )
            if fade_in_samples:
                phase = np.linspace(
                    0.0,
                    np.pi,
                    fade_in_samples,
                    endpoint=True,
                    dtype=np.float32,
                )
                audio[:fade_in_samples] *= 0.5 * (1.0 - np.cos(phase))
            if fade_out_samples:
                phase = np.linspace(
                    0.0,
                    np.pi,
                    fade_out_samples,
                    endpoint=True,
                    dtype=np.float32,
                )
                audio[-fade_out_samples:] *= 0.5 * (1.0 + np.cos(phase))
            audio[0] = 0.0
            audio[-1] = 0.0
        except Exception as exc:
            cleanup_fallback = True
            audio_realism.warn(
                f"{label}: edge fades skipped: {type(exc).__name__}: {exc}"
            )
        limited, limiter_status = soft_limit_audio(
            audio,
            ceiling=_TTS_PEAK_CEILING,
            knee=_TTS_LIMIT_KNEE,
            label=label,
        )
        audio = np.nan_to_num(
            np.asarray(limited, dtype=np.float32).reshape(-1),
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        after = _stage6_audio_metrics(audio)
        if limiter_status.get("applied"):
            audio_realism.bump("peak_limited_clips")
        if str(limiter_status.get("reason", "")).startswith("limiter_exception"):
            audio_realism.bump("peak_limit_fallbacks")
            cleanup_fallback = True
        if cleanup_fallback:
            audio_realism.bump("audio_cleanup_fallbacks")
        clip_check = audio_realism.audio_check(audio, sample_rate, label=label)
        audio_realism.record_audio(
            "stage6_cleanup",
            label=label,
            status="ok" if not cleanup_fallback else "fallback",
            fallback_used=bool(cleanup_fallback),
            highpass_hz=round(_TTS_HIGHPASS_HZ, 2),
            highpass_status=highpass_status,
            limiter_status=limiter_status,
            before=before,
            after=after,
            clip_check=clip_check,
            clipped=bool(clip_check.get("clipped")),
            silent=bool(clip_check.get("silent")),
            target_loudness_lufs=TARGET_LOUDNESS_LUFS,
            voice_cloning=False,
        )
        return audio
    except Exception as exc:
        audio_realism.bump("audio_cleanup_fallbacks")
        audio_realism.warn(
            f"{label}: TTS cleanup failed; using finite original samples: "
            f"{type(exc).__name__}: {exc}"
        )
        try:
            return _safe_mono_samples(samples)
        except Exception:
            return np.zeros(1, dtype=np.float32)


def _tts_worker(
    gpu_id: str,
    items: list[dict],
    output_dir: str,
    model_dir: str,
    references: dict[str, dict[str, str]],
    generation_steps: int = TTS_GENERATION_STEPS,
    generation_attempt: int = 0,
) -> None:
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

    import torch

    if not _cuda_is_available(torch):
        raise RuntimeError(f"TTS worker could not access GPU {gpu_id}.")
    try:
        torch.cuda.set_device(0)
    except Exception as exc:
        raise RuntimeError(f"Could not select CUDA device 0: {type(exc).__name__}: {exc}") from exc
    configure_t4_inference(torch)

    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    model = None
    active_backend = items[0].get("tts_backend_override", TTS_BACKEND)
    active_model_dir = (
        str(TTS_FALLBACK_MODEL_DIR)
        if active_backend == TTS_FALLBACK_BACKEND
        else model_dir
    )
    try:
        try:
            model = _load_tts_backend(active_backend, active_model_dir, torch)
        except Exception as primary_error:
            if not TTS_FALLBACK_BACKEND or active_backend != TTS_BACKEND:
                raise RuntimeError(
                    f"Could not load {active_backend} TTS model from "
                    f"{active_model_dir}: {type(primary_error).__name__}: {primary_error}"
                ) from primary_error
            print(
                f"WARNING: Could not load primary {active_backend} TTS "
                f"({type(primary_error).__name__}: {primary_error}); switching to "
                f"{TTS_FALLBACK_BACKEND}.",
                flush=True,
            )
            active_backend = TTS_FALLBACK_BACKEND
            active_model_dir = str(TTS_FALLBACK_MODEL_DIR)
            try:
                model = _load_tts_backend(active_backend, active_model_dir, torch)
            except Exception as fallback_error:
                raise RuntimeError(
                    f"Both primary and fallback TTS models failed to load; primary: "
                    f"{type(primary_error).__name__}: {primary_error}; fallback: "
                    f"{type(fallback_error).__name__}: {fallback_error}"
                ) from fallback_error

        for item in tqdm(
            items,
            desc=f"GPU {gpu_id} synthesizing {TTS_MODEL}",
            unit="line",
            position=int(gpu_id) + 2,
            leave=False,
            dynamic_ncols=True,
        ):
            source_text = item.get("translation")
            if not isinstance(source_text, str):
                source_text = ""
            text = _normalize_numbers_for_tts(source_text, TARGET_LANGUAGE).strip()
            # Round-11 theatrical hook (additive): phonetic lexicon +
            # contour-driven emotion-tag prepend before chunking/synthesis.
            if ENABLE_PHONETIC_LEXICON or ENABLE_PROSODY_CONTOUR_TRANSFER:
                try:
                    text = _theatrical_prepare_tts_text(text, item).strip()
                except Exception as exc:
                    print(
                        f"WARNING: theatrical text hook failed for subtitle "
                        f"{item.get('index', 0) + 1} ({type(exc).__name__}: {exc}); "
                        "using the unmodified text.",
                        flush=True,
                    )
            # Round-13 emotional arc memory (additive, gated): momentum tag
            # so building/confrontation scenes never reset mood line-to-line;
            # skipped whenever a contour/phonetic tag is already present.
            try:
                from config import (
                    ENABLE_EMOTIONAL_ARC_MEMORY as _tr13_arc_on,
                    ENABLE_MAYA2_EMOTION_TAGS as _tr13_tags_on,
                )
                if (
                    _tr13_arc_on
                    and _tr13_tags_on
                    and text
                    and text.lstrip()[:1] != "["
                ):
                    from perceptual_realism import (
                        tension_emotion_tag as _tr13_tension_tag,
                    )
                    _tr13_state = ""
                    _tr13_trow = item.get("scene_tension")
                    if isinstance(_tr13_trow, dict):
                        _tr13_state = str(_tr13_trow.get("state") or "")
                    elif isinstance(_tr13_trow, str):
                        _tr13_state = _tr13_trow
                    _tr13_tag = _tr13_tension_tag(_tr13_state, None)
                    if _tr13_tag and f"[{_tr13_tag}]" not in text[:32]:
                        text = f"[{_tr13_tag}] {text}"
            except Exception as _tr13_exc:
                audio_realism.bump("round13_hook_fallbacks")
                audio_realism.warn(
                    f"Round-13 tension tag hook fallback "
                    f"({type(_tr13_exc).__name__}: {_tr13_exc})."
                )
            # Round-14 cadence & intonation polish (additive, gated): keep
            # interrogative/cliffhanger endings punctuated so the Hindi/Urdu
            # rising question cue survives into synthesis.
            try:
                from config import (
                    ENABLE_CADENCE_INTONATION_POLISH as _tr14_cad_on,
                )
                if _tr14_cad_on:
                    _tr14_cad_map = _theatrical_artifact(
                        STAGE_DIRS["profile"], "cadence_endings.json"
                    )
                    _tr14_row = None
                    if isinstance(_tr14_cad_map, dict):
                        _tr14_row = _tr14_cad_map.get(str(item.get("index")))
                        if _tr14_row is None:
                            _tr14_row = _tr14_cad_map.get(item.get("index"))
                    if (
                        isinstance(_tr14_row, dict)
                        and _tr14_row.get("ending") == "interrogative"
                    ):
                        from acoustic_mastery import (
                            ensure_interrogative_cue as _tr14_cue,
                        )
                        text = _tr14_cue(text)
            except Exception as _tr14_exc:
                audio_realism.bump("round14_hook_fallbacks")
                audio_realism.warn(
                    f"Round-14 cadence cue hook fallback "
                    f"({type(_tr14_exc).__name__}: {_tr14_exc})."
                )
            # Round-15 engine 7 (additive, gated): composite-emotion tag
            # injection ([sighs]/[laughs] from Stage 4's mixed-emotion map)
            # through the Maya2 allowlist before chunking/synthesis.
            try:
                from config import (
                    ENABLE_MIXED_EMOTION_CONDITIONING as _tr15_me_on,
                    ENABLE_MAYA2_EMOTION_TAGS as _tr15_tags_on,
                    MAYA2_EMOTION_TAG_ALLOWLIST as _tr15_allow,
                )
                if (
                    _tr15_me_on
                    and _tr15_tags_on
                    and text
                    and text.lstrip()[:1] != "["
                ):
                    _tr15_memap = _theatrical_artifact(
                        STAGE_DIRS["profile"], "mixed_emotion_map.json"
                    )
                    _tr15_row = None
                    if isinstance(_tr15_memap, dict):
                        _tr15_row = _tr15_memap.get(
                            str(item.get("index"))
                        ) or _tr15_memap.get(item.get("index"))
                    if isinstance(_tr15_row, dict):
                        from stage2_9_theatrical_plus import (
                            emotion_tag_for as _tr15_tagfn,
                        )
                        _tr15_tag = _tr15_tagfn(_tr15_row, _tr15_allow)
                        if _tr15_tag and _tr15_tag not in text[:48]:
                            text = f"{_tr15_tag} {text}"
            except Exception as _tr15_exc:
                audio_realism.bump("round15_hook_fallbacks")
                audio_realism.warn(
                    f"Round-15 emotion-tag hook fallback "
                    f"({type(_tr15_exc).__name__}: {_tr15_exc})."
                )
            item["tts_text"] = text
            # Round-15 engine 1 (additive, gated): chant/naat/azan lines get
            # timed silence here so Stage 9 passes the ORIGINAL melodic
            # vocal through at 0 dB (subtitles keep the translation).
            _tr15_chant_skip = False
            try:
                from config import (
                    ENABLE_CHANT_SINGING_PASSTHROUGH as _tr15_chant_on,
                )
                _tr15_chant_skip = bool(
                    _tr15_chant_on and item.get("preserve_original_chant")
                )
            except Exception:
                _tr15_chant_skip = False
            if _tr15_chant_skip:
                item["tts_generation_status"] = "chant_passthrough_silence"
                print(
                    f"Round-15: subtitle {item.get('index', 0) + 1} is "
                    "chant/naat; writing timed silence for Stage-9 "
                    "original-vocal passthrough.",
                    flush=True,
                )
                text_chunks = []
            elif not any(character.isalnum() for character in text):
                item["tts_generation_status"] = "untranslated_silence"
                print(
                    f"ERROR: Subtitle {item['index'] + 1} has no speakable "
                    "translation; writing a timed silent line to avoid repeating "
                    "source dialogue.",
                    flush=True,
                )
                text_chunks = []
            else:
                configured_chunks = item.get("tts_text_chunks")
                if text != source_text.strip():
                    text_chunks = split_translation_for_tts(text)
                elif (
                    isinstance(configured_chunks, list)
                    and configured_chunks
                    and all(
                        isinstance(chunk, str) and chunk.strip()
                        for chunk in configured_chunks
                    )
                ):
                    text_chunks = [chunk.strip() for chunk in configured_chunks]
                else:
                    text_chunks = split_translation_for_tts(text)
            # Round-14 punctuation pause pacing (additive, gated): keep every
            # multi-clause synthesis chunk ending at its pause punctuation so
            # breath groups survive into Stage 7's 90-180 ms gap check.
            try:
                from config import (
                    ENABLE_PUNCTUATION_PAUSE_PACING as _tr14_pace_on,
                )
                if _tr14_pace_on and text_chunks:
                    from acoustic_mastery import pace_chunks as _tr14_pace
                    text_chunks = _tr14_pace(text_chunks)
            except Exception as _tr14_exc:
                audio_realism.bump("round14_hook_fallbacks")
                audio_realism.warn(
                    f"Round-14 pace chunking hook fallback "
                    f"({type(_tr14_exc).__name__}: {_tr14_exc})."
                )
            speaker_id = str(item.get("speaker_id") or "spk1")
            voice_profile_id = speaker_id
            if not isinstance(voice_profile_id, str) or not voice_profile_id:
                voice_profile_id = str(item.get("speaker_id") or "spk1")
                print(
                    f"WARNING: Subtitle {item['index'] + 1} has no stable voice "
                    f"identity; using {voice_profile_id}.",
                    flush=True,
                )
            seed = _resolve_character_seed(
                speaker_id,
                item.get("character_profile")
                if isinstance(item.get("character_profile"), dict)
                else {},
                item,
            )
            torch.manual_seed(seed)
            try:
                torch.cuda.manual_seed_all(seed)
            except Exception as exc:
                print(f"WARNING: CUDA seed skipped: {type(exc).__name__}: {exc}", flush=True)

            reference = (
                references.get(item["speaker_id"])
                if TTS_USES_VOICE_CLONING
                else None
            )
            instruct_only = bool(
                active_backend in _OMNIVOICE_BACKENDS
                and (
                    not TTS_USES_VOICE_CLONING
                    or not isinstance(reference, dict)
                    or reference.get("instruct_only") is True
                    or reference.get("use_instruct_fallback") is True
                )
            )
            selected_reference = None
            if TTS_USES_VOICE_CLONING and not instruct_only:
                try:
                    if not isinstance(reference, dict):
                        raise RuntimeError("no speaker reference metadata")
                    selected_reference, energy = _select_energy_reference(reference, item)
                    candidate_audio = Path(selected_reference.get("audio", ""))
                    candidate_text = selected_reference.get("text")
                    if (
                        not candidate_audio.is_file()
                        or not isinstance(candidate_text, str)
                        or not candidate_text.strip()
                    ):
                        raise RuntimeError("speaker reference audio or text is incomplete")
                    selected_reference = {
                        **selected_reference,
                        "audio": str(candidate_audio),
                        "text": candidate_text,
                    }
                    item["voice_reference_energy"] = energy
                except (OSError, RuntimeError, TypeError, ValueError) as exc:
                    instruct_only = True
                    item["tts_instruct"] = item.get(
                        "tts_instruct",
                        "adult natural conversational voice",
                    )
                    print(
                        f"WARNING: Speaker {item['speaker_id']} has no usable clone "
                        f"reference; using OmniVoice voice design ({exc}).",
                        flush=True,
                    )
            samples = np.zeros(0, dtype=np.float32)
            generation_error = None
            backend_options = [active_backend]
            if (
                active_backend == TTS_BACKEND
                and TTS_FALLBACK_BACKEND
                and TTS_FALLBACK_BACKEND != active_backend
            ):
                backend_options.append(TTS_FALLBACK_BACKEND)
            for backend_name in backend_options:
                if backend_name != active_backend:
                    del model
                    import gc

                    gc.collect()
                    safe_cuda_cleanup(torch, label=" [stage6 backend switch]")
                    active_backend = backend_name
                    active_model_dir = str(TTS_FALLBACK_MODEL_DIR)
                    try:
                        model = _load_tts_backend(
                            active_backend,
                            active_model_dir,
                            torch,
                        )
                    except Exception as fallback_error:
                        generation_error = fallback_error
                        break
                    selected_reference = None
                    instruct_only = active_backend in _OMNIVOICE_BACKENDS
                    item["tts_backend_fallback"] = active_backend
                    print(
                        f"WARNING: Primary TTS failed for subtitle {item['index'] + 1}; "
                        f"retrying all chunks with {active_backend}.",
                        flush=True,
                    )
                oom_generation_steps = generation_steps
                for retry in range(4):
                    try:
                        retry_seed = (
                            seed + generation_attempt * 10_007 + retry
                        ) % (2**32)
                        torch.manual_seed(retry_seed)
                        try:
                            torch.cuda.manual_seed_all(retry_seed)
                        except Exception as exc:
                            print(f"WARNING: CUDA retry seed skipped: {type(exc).__name__}: {exc}", flush=True)
                        # Round-16 engine 2: after a second drift strike the
                        # retry runs with the clone reference disabled so the
                        # line lands on the speaker's locked named voice.
                        if item.get("clone_drift_force_named"):
                            selected_reference = None
                            instruct_only = active_backend in _OMNIVOICE_BACKENDS
                            item["tts_clone_voice_fallback"] = True
                            try:
                                _tr16_prof_n = item.get("character_profile")
                                item["tts_voice_named"] = str(
                                    _tr16_prof_n.get("maya2_voice", "")
                                    if isinstance(_tr16_prof_n, dict)
                                    else ""
                                )
                            except Exception:
                                pass
                            print(
                                f"Round-16 clone drift guard: subtitle "
                                f"{item.get('index', 0) + 1} falling back to the "
                                "locked named voice.",
                                flush=True,
                            )
                        if text_chunks:
                            samples = _generate_tts_chunks(
                                model,
                                active_backend,
                                text_chunks,
                                item,
                                selected_reference,
                                instruct_only,
                                active_model_dir,
                                max(1, oom_generation_steps),
                                torch,
                            )
                            cadence_rate = _source_cadence_tts_rate(
                                item,
                                item.get("character_profile")
                                if isinstance(item.get("character_profile"), dict)
                                else None,
                            )
                            samples = _apply_cadence_tts_rate(
                                samples,
                                TTS_SAMPLE_RATE,
                                cadence_rate,
                            )
                            item["source_cadence_tts_rate"] = round(cadence_rate, 4)
                            # Round-11 best-of-N dramatic take (additive,
                            # headroom-gated; failure keeps the first take).
                            if _theatrical_should_rerank(item):
                                samples = _theatrical_best_of_n(
                                    model,
                                    active_backend,
                                    text_chunks,
                                    item,
                                    selected_reference,
                                    instruct_only,
                                    active_model_dir,
                                    max(1, oom_generation_steps),
                                    torch,
                                    samples,
                                )
                            samples = _apply_voice_pitch_shift(
                                samples,
                                TTS_SAMPLE_RATE,
                                _finite_pitch_shift(
                                    item.get("pitch_shift_semitones")
                                ),
                            )
                            if generation_attempt > 0:
                                samples = _slow_tts_retry(samples, rate=0.98)
                                item["tts_retry_rate"] = 0.98
                        # Round-16 engine 2 (additive, gated): clone drift
                        # guard - cosine < 0.62 against the Stage-4 episode
                        # reference centroid retries synthesis once, then
                        # falls back to the locked named voice so a character
                        # never suddenly sounds like a stranger mid-scene.
                        try:
                            from config import (
                                ENABLE_CLONE_DRIFT_GUARD as _tr16_drift_on,
                            )
                            if (
                                _tr16_drift_on
                                and selected_reference is not None
                                and not item.get("clone_drift_force_named")
                            ):
                                from stage2_9_cinematic_finish import (
                                    clone_drift_score as _tr16_score,
                                )
                                _tr16_prof2 = item.get("character_profile")
                                _tr16_ref2 = (
                                    _tr16_prof2.get("clone_ref_embedding")
                                    if isinstance(_tr16_prof2, dict)
                                    else None
                                )
                                if _tr16_ref2:
                                    _tr16_cos = float(
                                        _tr16_score(
                                            samples, TTS_SAMPLE_RATE, _tr16_ref2
                                        )
                                    )
                                    item["tts_clone_drift_cosine"] = round(
                                        _tr16_cos, 4
                                    )
                                    if _tr16_cos < 0.62:
                                        if not item.get("clone_drift_retried"):
                                            item["clone_drift_retried"] = True
                                            raise RuntimeError(
                                                "Round-16 clone drift guard: cosine "
                                                f"{_tr16_cos:.3f} < 0.62; retrying "
                                                "synthesis once."
                                            )
                                        item["clone_drift_force_named"] = True
                                        raise RuntimeError(
                                            "Round-16 clone drift guard: second "
                                            "drift strike; switching to the locked "
                                            "named voice."
                                        )
                        except RuntimeError:
                            raise
                        except Exception as _tr16_exc:
                            audio_realism.bump("round16_hook_fallbacks")
                            audio_realism.warn(
                                f"Round-16 clone drift guard evaluation failed "
                                f"({type(_tr16_exc).__name__}: {_tr16_exc}); "
                                "keeping the take."
                            )
                        generation_error = None
                        break
                    except Exception as exc:
                        generation_error = exc
                        if retry < 3:
                            oom_error = isinstance(
                                exc,
                                getattr(torch.cuda, "OutOfMemoryError", RuntimeError),
                            ) or "out of memory" in str(exc).casefold()
                            if oom_error:
                                oom_generation_steps = max(
                                    1,
                                    oom_generation_steps // 2,
                                )
                                item["tts_oom_generation_steps"] = oom_generation_steps
                                print(
                                    f"WARNING: CUDA OOM for subtitle {item['index'] + 1}; "
                                    f"halving TTS generation steps to {oom_generation_steps}.",
                                    flush=True,
                                )
                            print(
                                f"WARNING: TTS subtitle {item['index'] + 1} attempt "
                                f"{retry + 1}/4 failed ({type(exc).__name__}: {exc}); "
                                "retrying this line.",
                                flush=True,
                            )
                            safe_cuda_cleanup(torch, label=" [stage6 TTS retry]")
                if generation_error is None:
                    break
                if generation_error is not None:
                    item["tts_generation_status"] = "unresolved_silent"
                    item["tts_generation_error"] = (
                        f"{type(generation_error).__name__}: {generation_error}"
                    )
                    print(
                        f"ERROR: TTS failed for subtitle {item['index'] + 1} after "
                        f"3 retries; writing timed silence and continuing.",
                        flush=True,
                    )

            if samples.size == 0:
                duration = max(0.5, float(item["end"]) - float(item["start"]))
                samples = np.zeros(
                    max(1, int(round(duration * TTS_SAMPLE_RATE))),
                    dtype=np.float32,
                )

            samples = _trim_and_fade_tts(
                samples,
                TTS_SAMPLE_RATE,
                label=f"line_{item.get('index', 0)}",
            )
            # Round-15 engines 7+8 (additive, gated): trailing-warble trim
            # on the final 250 ms + subtle F0/AM emotion conditioning for
            # tearful/laughing composite lines before the clip hits disk.
            try:
                from config import (
                    ENABLE_TAIL_WARBLE_TRIMMER as _tr15_warble_on,
                    ENABLE_MIXED_EMOTION_CONDITIONING as _tr15_me_on2,
                )
                if _tr15_warble_on:
                    from stage2_9_theatrical_plus import (
                        trim_trailing_warble as _tr15_wtrim,
                    )
                    _tr15_wav = _tr15_wtrim(samples, TTS_SAMPLE_RATE)
                    if _tr15_wav is not samples:
                        samples = _tr15_wav
                if _tr15_me_on2:
                    _tr15_memap2 = _theatrical_artifact(
                        STAGE_DIRS["profile"], "mixed_emotion_map.json"
                    )
                    _tr15_row2 = None
                    if isinstance(_tr15_memap2, dict):
                        _tr15_row2 = _tr15_memap2.get(
                            str(item.get("index"))
                        ) or _tr15_memap2.get(item.get("index"))
                    if isinstance(_tr15_row2, dict) and (
                        _tr15_row2.get("tearful_plea")
                        or _tr15_row2.get("speaking_laugh")
                    ):
                        from stage2_9_theatrical_plus import (
                            apply_emotion_conditioning as _tr15_econd,
                        )
                        _tr15_kind = (
                            "tearful_plea"
                            if _tr15_row2.get("tearful_plea")
                            else "speaking_laugh"
                        )
                        _tr15_hz = float(
                            _tr15_row2.get("tremor_hz")
                            or _tr15_row2.get("am_hz")
                            or 0.0
                        )
                        samples = _tr15_econd(
                            samples, TTS_SAMPLE_RATE, _tr15_kind, _tr15_hz
                        )
            except Exception as _tr15_exc:
                audio_realism.bump("round15_hook_fallbacks")
                audio_realism.warn(
                    f"Round-15 tail/emotion conditioning fallback "
                    f"({type(_tr15_exc).__name__}: {_tr15_exc})."
                )
            wav_path = output_root / f"line_{item['index']:06d}.wav"
            sf.write(str(wav_path), samples, TTS_SAMPLE_RATE, subtype="PCM_16")
            # Buffer hygiene: this line's float32 clip is on disk now.
            del samples
            item["tts_audio"] = str(wav_path)
            item["tts_backend_used"] = active_backend
            item["tts_generation_attempt"] = generation_attempt

        (output_root / f"manifest_gpu{gpu_id}.json").write_text(
            json.dumps(items, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        # Round-16 engine 4 (additive, gated): persist [whispers] /
        # whisper_soft text tags as global-time rows for Stage 8's
        # breathiness shaper (merged across GPU batches).  Never raises.
        try:
            from config import (
                ENABLE_WHISPER_BREATHINESS_SHAPER as _tr16_wh_on,
            )
            if _tr16_wh_on:
                _tr16_wrows = []
                for _tr16_it in items:
                    _tr16_tt = str(
                        _tr16_it.get("tts_text")
                        or _tr16_it.get("translation")
                        or ""
                    )
                    if "[whispers]" in _tr16_tt or "whisper_soft" in _tr16_tt:
                        try:
                            _tr16_s0 = float(_tr16_it.get("start", 0.0) or 0.0)
                            _tr16_e0 = float(_tr16_it.get("end", 0.0) or 0.0)
                        except (TypeError, ValueError):
                            continue
                        if _tr16_e0 > _tr16_s0 >= 0.0:
                            _tr16_wrows.append(
                                {"start": _tr16_s0, "end": _tr16_e0}
                            )
                if _tr16_wrows:
                    import json as _tr16_json
                    _tr16_mp = STAGE_DIRS["tts"] / "whisper_marks.json"
                    _tr16_prev = []
                    try:
                        if _tr16_mp.is_file():
                            _tr16_pd = _tr16_json.loads(
                                _tr16_mp.read_text(encoding="utf-8")
                            )
                            _tr16_prev = list(
                                _tr16_pd.get("rows", [])
                                if isinstance(_tr16_pd, dict)
                                else (_tr16_pd or [])
                            )
                    except Exception:
                        _tr16_prev = []
                    _tr16_prev.extend(_tr16_wrows)
                    _tr16_mp.parent.mkdir(parents=True, exist_ok=True)
                    _tr16_mp.write_text(
                        _tr16_json.dumps(
                            {"rows": _tr16_prev}, ensure_ascii=False
                        ),
                        encoding="utf-8",
                    )
        except Exception as _tr16_exc:
            audio_realism.warn(
                f"Round-16 whisper marks hook failed "
                f"({type(_tr16_exc).__name__}: {_tr16_exc})."
            )
    finally:
        if model is not None:
            del model
        import gc

        gc.collect()
        safe_cuda_cleanup(torch, label=" [stage6 worker final cleanup]")
        try:
            from config import ENABLE_STAGE6_VRAM_ISOLATION as _tr18_w_vram

            if _tr18_w_vram:
                from runtime_stability_plus import phase_teardown as _tr18_w_td

                _tr18_w_td(label="stage6 per-take worker teardown")
        except Exception:
            pass


def _normalize_asr_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        character
        for character in normalized
        if unicodedata.category(character)[0] in {"L", "M", "N"}
    )


def _character_error_rate(reference: str, hypothesis: str) -> float:
    if not reference:
        return 0.0 if not hypothesis else 1.0
    previous = list(range(len(hypothesis) + 1))
    for row, expected_char in enumerate(reference, start=1):
        current = [row]
        for column, actual_char in enumerate(hypothesis, start=1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (expected_char != actual_char),
                )
            )
        previous = current
    return previous[-1] / len(reference)


def _cuda_is_available(torch_module: object) -> bool:
    """Return False on any CUDA query failure instead of raising."""
    try:
        return bool(torch_module.cuda.is_available())  # type: ignore[attr-defined]
    except Exception as exc:
        audio_realism.warn(f"CUDA availability check failed: {type(exc).__name__}: {exc}")
        return False


def _tts_voice_seed(target_language: str, voice_profile_id: str) -> int:
    seed_payload = f"{target_language}\0{voice_profile_id}"
    return int.from_bytes(
        hashlib.sha256(seed_payload.encode("utf-8")).digest()[:4],
        "big",
    )


def _character_seed_key(speaker_id: object, profile: object, item: object = None) -> str:
    """Seed key per CHARACTER (not per diarization label).

    The same character split across speaker labels must reuse one seed along
    the whole episode; distinct characters get distinct seeds. Falls back to
    the speaker label only when no character identity is known.
    """
    try:
        if isinstance(item, dict):
            for _key in ("episode_character_key", "locked_character_id", "character_id"):
                _value = str(item.get(_key) or "").strip()
                if _value:
                    return _value
        if isinstance(profile, dict):
            for _key in ("episode_character_key", "locked_character_id", "voice_identity", "canonical_name", "display_name", "character_name"):
                _value = str(profile.get(_key) or "").strip()
                if _value and _value.casefold() not in {"unknown", "unknown character"}:
                    return _value
            try:
                _identity = audio_realism._profile_identity(profile)
                if _identity:
                    return _identity
            except Exception:
                pass
    except Exception:
        pass
    return str(speaker_id or "spk1")


def _coerce_seed_value(value: object) -> int | None:
    try:
        if value is None:
            return None
        return int(value)  # type: ignore[arg-type]
    except Exception:
        return None


def _resolve_character_seed(speaker_id: object, profile: object, item: object = None) -> int:
    """One character-keyed seed resolution for every TTS path.

    Profile seed wins, then the already-stamped item seed, then a
    character-keyed derived seed.  Never a shared constant, never
    keyed by diarization label when a character identity is known,
    and never raises on None/non-numeric legacy values.
    """
    for _src in (profile, item):
        if isinstance(_src, dict):
            _seed = _coerce_seed_value(_src.get("tts_seed"))
            if _seed is not None:
                return _seed
    return _tts_voice_seed(
        TARGET_LANGUAGE,
        _character_seed_key(
            speaker_id,
            profile if isinstance(profile, dict) else {},
            item if isinstance(item, dict) else None,
        ),
    )


def _evaluate_tts_transcript(
    expected_text: str,
    transcript: str,
    target_script: str,
) -> tuple[float, bool, bool]:
    expected = _normalize_asr_text(expected_text)
    recognized = _normalize_asr_text(transcript)
    error_rate = _character_error_rate(expected, recognized)
    has_expected_script = any(
        target_script in unicodedata.name(character, "")
        for character in transcript
        if unicodedata.category(character).startswith("L")
    )
    passed = bool(expected) and has_expected_script and (
        error_rate <= TTS_ASR_MAX_CHAR_ERROR_RATE
    )
    return error_rate, has_expected_script, passed


def _best_tts_transcript_attempt(attempts: list[dict]) -> dict:
    if not attempts:
        raise ValueError("At least one speech-recognition attempt is required.")
    return min(
        attempts,
        key=_tts_quality_key,
    )


def _tts_quality_key(result: object) -> tuple:
    def _number(key: str, default: float) -> float:
        try:
            value = float((result or {}).get(key, default))  # type: ignore[union-attr]
            return value if math.isfinite(value) else default
        except Exception:
            return default

    safe_result = result if isinstance(result, dict) else {}
    return (
        bool(safe_result.get("audio_degenerate", False)),
        not bool(safe_result.get("has_expected_script", False)),
        not bool(safe_result.get("duration_sanity_passed", True)),
        bool(safe_result.get("tail_clipping_detected", False)),
        _number("character_error_rate", 1.0),
        -_number("script_match_ratio", 0.0),
        _number("clipped_sample_fraction", 0.0),
    )


def _tts_duration_is_sane(audio_seconds: float, subtitle_seconds: float) -> bool:
    if (
        not math.isfinite(audio_seconds)
        or not math.isfinite(subtitle_seconds)
        or audio_seconds <= 0
        or subtitle_seconds <= 0
    ):
        return False
    ratio = audio_seconds / subtitle_seconds
    return 0.55 <= ratio <= 1.65


def _script_match_ratio(transcript: str, target_script: str) -> float:
    letters = [
        character
        for character in transcript
        if unicodedata.category(character).startswith("L")
    ]
    if not letters:
        return 0.0
    matching = sum(
        target_script in unicodedata.name(character, "")
        for character in letters
    )
    return matching / len(letters)


def _tail_clipping_metrics(
    samples: np.ndarray,
    sample_rate: int,
) -> tuple[float, bool]:
    tail_samples = max(1, int(round(sample_rate * 0.08)))
    tail = np.asarray(samples, dtype=np.float32).reshape(-1)[-tail_samples:]
    if tail.size == 0:
        return 0.0, True
    tail_rms = float(np.sqrt(np.mean(np.square(tail, dtype=np.float64))))
    near_full_scale = np.abs(tail) >= 0.98
    clipped_fraction = float(np.mean(np.abs(tail) >= 0.999))
    consecutive = 0
    longest_run = 0
    for value in near_full_scale:
        consecutive = consecutive + 1 if value else 0
        longest_run = max(longest_run, consecutive)
    return tail_rms, clipped_fraction > 0.0005 or longest_run >= 3


def _slow_tts_retry(samples: np.ndarray, rate: float = 0.98) -> np.ndarray:
    """Mild retry slowdown with a finite, unstretched fallback."""
    audio = np.nan_to_num(np.asarray(samples, dtype=np.float32).reshape(-1), copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    try:
        requested = float(np.clip(rate, 0.94, 1.0))
        stretched, backend, effective = safe_time_stretch(
            audio,
            TTS_SAMPLE_RATE,
            requested,
            label="stage6 retry slowdown",
            min_rate=0.94,
            max_rate=1.0,
        )
        audio_realism.record("retry", requested_rate=round(requested, 4), effective_rate=round(float(effective), 4), backend=backend)
        return np.asarray(stretched, dtype=np.float32).reshape(-1)
    except Exception as exc:
        audio_realism.warn(f"Retry slowdown skipped; using original audio: {type(exc).__name__}: {exc}")
        return audio


# ----- Round-11 theatrical helpers (additive; never raise; gated) -----
_theatrical_artifact_cache: dict = {}


def _theatrical_artifact(stage_dir: Path, name: str):
    """Cached, guarded JSON artifact reader (Stage 4/5 outputs)."""
    key = f"{stage_dir}/{name}"
    if key in _theatrical_artifact_cache:
        return _theatrical_artifact_cache[key]
    value = None
    try:
        path = Path(stage_dir) / name
        if path.is_file():
            value = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        value = None
    _theatrical_artifact_cache[key] = value
    return value


def _theatrical_tag_tokens(text: str) -> list:
    """Extract existing bracketed emotion tags from a TTS string."""
    tokens: list = []
    try:
        body = str(text or "")
        position = 0
        while position < len(body):
            open_at = body.find("[", position)
            if open_at < 0:
                break
            close_at = body.find("]", open_at)
            if close_at < 0:
                break
            name = body[open_at + 1 : close_at].strip().lower()
            if name and all(ch.isalpha() or ch == "_" for ch in name):
                if name not in tokens:
                    tokens.append(name)
            position = close_at + 1
    except Exception:
        return []
    return tokens


def _theatrical_prepare_tts_text(text: str, item: dict) -> str:
    """Stage-6 text hook: phonetic lexicon substitution + contour-driven
    emotion-tag prepend.  Additive only: existing tags/text are never removed."""
    try:
        from config import (
            ENABLE_MAYA2_EMOTION_TAGS,
            ENABLE_PHONETIC_LEXICON,
            ENABLE_PROSODY_CONTOUR_TRANSFER,
            MAYA2_EMOTION_TAG_ALLOWLIST,
            STAGE_DIRS,
        )
        from theatrical_realism import apply_phonetic_lexicon, classify_energy_tag

        out = str(text or "")
        if ENABLE_PHONETIC_LEXICON:
            lexicon = _theatrical_artifact(
                STAGE_DIRS["translation"], "proper_nouns_phonetic.json"
            )
            if isinstance(lexicon, dict) and lexicon:
                out = apply_phonetic_lexicon(out, lexicon)
        if ENABLE_PROSODY_CONTOUR_TRANSFER and ENABLE_MAYA2_EMOTION_TAGS:
            contour = _theatrical_artifact(
                STAGE_DIRS["profile"], "prosody_contour.json"
            )
            row = None
            if isinstance(contour, list):
                try:
                    start = float(item.get("start", -1.0))
                    end = float(item.get("end", -1.0))
                except (TypeError, ValueError):
                    start, end = -1.0, -1.0
                for candidate in contour:
                    if not isinstance(candidate, dict):
                        continue
                    try:
                        c_start = float(candidate.get("start", -1.0))
                        c_end = float(candidate.get("end", -1.0))
                    except (TypeError, ValueError):
                        continue
                    if start >= 0.0 and end > start and c_start < end and c_end > start:
                        row = candidate
                        break
            if isinstance(row, dict):
                tag = classify_energy_tag(
                    float(row.get("relative_energy_db", 0.0) or 0.0),
                    float(row.get("f0_slope_hz_per_sec", 0.0) or 0.0),
                )
                allowed = tuple(MAYA2_EMOTION_TAG_ALLOWLIST or ())
                if tag and (not allowed or tag in allowed) and f"[{tag}]" not in out:
                    out = f"[{tag}] {out}"
        return out
    except Exception:
        return text


def _theatrical_should_rerank(item: dict) -> bool:
    """Dramatic-line gate for best-of-N (flag + !/?/tags/high energy)."""
    try:
        from config import ENABLE_DRAMATIC_RERANKING

        if not ENABLE_DRAMATIC_RERANKING:
            return False
        from theatrical_realism import is_dramatic_line

        text = str(item.get("tts_text") or item.get("translation") or "")
        return is_dramatic_line(
            text,
            emotion_tags=_theatrical_tag_tokens(text),
            source_energy_db=item.get("source_relative_energy_db"),
        )
    except Exception:
        return False


def _theatrical_best_of_n(
    model,
    active_backend,
    text_chunks,
    item,
    selected_reference,
    instruct_only,
    active_model_dir,
    generation_steps,
    torch,
    first_samples,
):
    """Best-of-N dramatic take selection (additive; never raises).

    Second take uses a different seed; scoring = 0.50 intelligibility proxy
    (finite-safe clarity, full Whisper QA participates afterwards through the
    existing QA/retry loop) + 0.30 duration proximity to the 1.00x slot +
    0.20 source-matched F0 dynamism.  Any failure returns first_samples.
    """
    try:
        import numpy as np

        from config import DRAMATIC_RERANK_CANDIDATES, ENABLE_DRAMATIC_RERANKING
        from theatrical_realism import (
            dramatic_take_count,
            estimate_f0_series,
            score_dramatic_take,
            select_best_take,
        )
        from utils_gpu import parallel_worker_capacity

        try:
            headroom_ok = parallel_worker_capacity(2) >= 2
        except Exception:
            headroom_ok = False
        take_budget = dramatic_take_count(
            enabled=bool(ENABLE_DRAMATIC_RERANKING),
            candidates=DRAMATIC_RERANK_CANDIDATES,
            headroom_ok=headroom_ok,
            dramatic=_theatrical_should_rerank(item),
        )
        item["dramatic_take_budget"] = int(take_budget)
        if take_budget < 2:
            return first_samples
        try:
            torch.manual_seed((int(torch.initial_seed()) + 10_003) % (2**32))
        except Exception:
            pass
        second = _generate_tts_chunks(
            model,
            active_backend,
            text_chunks,
            item,
            selected_reference,
            instruct_only,
            active_model_dir,
            max(1, int(generation_steps)),
            torch,
        )
        if second is None:
            return first_samples

        def _stats(array):
            flat = np.asarray(array, dtype=np.float32)
            if flat.ndim > 1:
                flat = flat.mean(axis=1)
            duration = flat.size / float(TTS_SAMPLE_RATE) if flat.size else 0.0
            contour = [f for f in estimate_f0_series(flat, TTS_SAMPLE_RATE) if f > 0.0]
            dynamism = (max(contour) - min(contour)) / 200.0 if len(contour) >= 2 else 0.0
            rms = float(np.sqrt(np.mean(np.square(flat, dtype=np.float64)))) if flat.size else 0.0
            clarity = (20.0 * float(np.log10(rms + 1e-9)) + 40.0) / 40.0
            clarity = max(0.0, min(1.0, clarity))
            return duration, max(0.0, min(1.0, dynamism)), clarity

        first_duration, first_dyn, first_clarity = _stats(first_samples)
        second_duration, second_dyn, second_clarity = _stats(second)
        try:
            slot = max(0.05, float(item.get("end", 0.0)) - float(item.get("start", 0.0)))
        except (TypeError, ValueError):
            slot = 0.0
        ratio_a = (first_duration / slot) if slot > 0 else 1.0
        ratio_b = (second_duration / slot) if slot > 0 else 1.0
        score_a = score_dramatic_take(first_clarity, ratio_a, first_dyn)
        score_b = score_dramatic_take(second_clarity, ratio_b, second_dyn)
        item["dramatic_take_scores"] = [score_a, score_b]
        _tr14_best = select_best_take([score_a, score_b])
        # Round-14 cadence polish (additive, gated): reject a candidate take
        # with an unnatural flat monotone ending when the other take ends
        # naturally (dramatic reranking only; never raises).
        try:
            from config import (
                ENABLE_CADENCE_INTONATION_POLISH as _tr14_cad_on,
            )
            if _tr14_cad_on and _tr14_best == 1:
                from acoustic_mastery import (
                    is_unnatural_flat_ending as _tr14_flat,
                )
                if _tr14_flat(second, TTS_SAMPLE_RATE) and not _tr14_flat(
                    first_samples, TTS_SAMPLE_RATE
                ):
                    _tr14_best = 0
                    item["dramatic_take_flat_veto"] = True
        except Exception as _tr14_exc:
            audio_realism.bump("round14_hook_fallbacks")
            audio_realism.warn(
                f"Round-14 flat-ending veto hook fallback "
                f"({type(_tr14_exc).__name__}: {_tr14_exc})."
            )
        # Round-17 engine 7 (additive, gated): QA melody coupling - when the
        # PREVIOUS turn was a question, re-score both surviving takes on the
        # terminal F0 slope and prefer a confident downward cadence inside
        # the -15..-35 Hz/s answer band (ties keep the Round-14 verdict).
        try:
            from config import ENABLE_QA_MELODY_COUPLING as _tr17_qa_on3
            if _tr17_qa_on3 and item.get("prev_turn_is_question"):
                from stage2_9_actor_realism import qa_cadence_score as _tr17_qas
                _tr17_sa = _tr17_qas(first_samples, TTS_SAMPLE_RATE)
                _tr17_sb = _tr17_qas(second, TTS_SAMPLE_RATE)
                item["qa_cadence_scores"] = [
                    round(float(_tr17_sa), 4),
                    round(float(_tr17_sb), 4),
                ]
                if _tr17_sb > _tr17_sa + 0.05:
                    _tr14_best = 1
                elif _tr17_sa > _tr17_sb + 0.05:
                    _tr14_best = 0
                print(
                    "Round-17 QA melody coupling: answer cadence scores "
                    f"{item['qa_cadence_scores'][0]:.3f}/"
                    f"{item['qa_cadence_scores'][1]:.3f} -> take "
                    f"{_tr14_best + 1}.",
                    flush=True,
                )
        except Exception as _tr17_exc:
            audio_realism.bump("round17_hook_fallbacks")
            audio_realism.warn(
                "Round-17 QA melody coupling failed "
                f"({type(_tr17_exc).__name__}: {_tr17_exc}); "
                "keeping the previous take verdict."
            )
        return first_samples if _tr14_best == 0 else second
    except Exception:
        return first_samples


def _load_tts_qa_model():
    import torch
    from huggingface_hub import snapshot_download
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    model_dir = snapshot_download(
        repo_id=TTS_ASR_MODEL,
        revision=TTS_ASR_REVISION,
        local_dir=str(TTS_ASR_MODEL_DIR),
        token=os.environ.get("HF_TOKEN"),
    )
    processor = WhisperProcessor.from_pretrained(model_dir)
    model = WhisperForConditionalGeneration.from_pretrained(
        model_dir,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to("cuda:0")
    model.eval()
    return torch, processor, model


def _validate_tts_transcripts(
    generated: list[dict],
    stage_dir: Path,
    previous_results: dict[int, dict] | None = None,
    *,
    model=None,
    processor=None,
) -> tuple[list[dict], dict[int, dict]]:
    asr_language = {"hi": "hindi", "ur": "urdu"}.get(TARGET_LANGUAGE)
    target_script = {"hi": "DEVANAGARI", "ur": "ARABIC"}.get(TARGET_LANGUAGE)
    if asr_language is None or target_script is None:
        raise RuntimeError(f"Local speech QA does not support {TARGET_LANGUAGE!r}.")

    import torch
    import torchaudio
    owns_model = model is None and processor is None
    if owns_model:
        # Round-10 directive: Maya2/OmniVoice -> Whisper QA teardown.
        release_stage_resources("stage6 TTS -> Whisper QA")
        _, processor, model = _load_tts_qa_model()
    elif model is None or processor is None:
        raise ValueError("The speech-QA model and processor must be provided together.")

    report_path = stage_dir / "tts_quality_report.json"
    report = {
        "tts_backend": TTS_BACKEND,
        "tts_provider": TTS_PROVIDER,
        "tts_model": TTS_MODEL,
        "model": TTS_ASR_MODEL,
        "revision": TTS_ASR_REVISION,
        "target_language": TARGET_LANGUAGE,
        "max_character_error_rate": TTS_ASR_MAX_CHAR_ERROR_RATE,
        "near_miss_max_character_error_rate": TTS_ASR_NEAR_MISS_MAX_CHAR_ERROR_RATE,
        "regeneration_attempts": min(TTS_QA_REGENERATION_ATTEMPTS, 5),
        "candidate_selection_order": [
            "expected_script",
            "duration_sanity",
            "tail_clipping",
            "lowest_character_error_rate",
            "script_match_ratio",
            "clipped_sample_fraction",
        ],
        "unresolved_failure_policy": "continue_with_valid_audio_and_explicit_warning",
    }
    results_by_index = dict(previous_results or {})
    failed_items = []
    try:
        for item_number, item in enumerate(generated, start=1):
            try:
                if item.get("tts_generation_status") == "untranslated_silence":
                    subtitle_index = int(item["index"])
                    try:
                        subtitle_duration = float(item["end"]) - float(item["start"])
                    except (KeyError, TypeError, ValueError):
                        subtitle_duration = None
                    try:
                        silence_info = sf.info(str(item["tts_audio"]))
                        silence_duration = float(silence_info.duration)
                    except (OSError, RuntimeError, ValueError):
                        silence_duration = max(0.5, subtitle_duration or 0.5)
                    results_by_index[subtitle_index] = {
                        "subtitle_index": subtitle_index,
                        "expected_text": item.get("tts_text", item.get("translation", "")),
                        "recognized_text": "",
                        "character_error_rate": 0.0,
                        "script_match_ratio": 1.0,
                        "clipped_sample_fraction": 0.0,
                        "tail_80ms_rms": 0.0,
                        "tail_clipping_detected": False,
                        "audio_duration_seconds": round(silence_duration, 4),
                        "expected_duration_seconds": (
                            round(subtitle_duration, 4)
                            if subtitle_duration is not None
                            else None
                        ),
                        "duration_sanity_passed": True,
                        "audio_clip_score": 0.0,
                        "audio_degenerate": False,
                        "has_expected_script": True,
                        "passed": True,
                        "qa_status": "skipped_empty_subtitle",
                        "generation_attempt": item.get("tts_generation_attempt", 0),
                        "tts_audio": str(item["tts_audio"]),
                        "recognition_attempts": [],
                    }
                    continue
                wav_path = Path(item["tts_audio"])
                samples, sample_rate = sf.read(
                    str(wav_path),
                    dtype="float32",
                    always_2d=True,
                )
                if sample_rate != TTS_SAMPLE_RATE or samples.size == 0:
                    raise RuntimeError(
                        f"Cannot run speech QA on invalid TTS audio for subtitle {item['index'] + 1}."
                    )
                clipped_sample_fraction = float(np.mean(np.abs(samples) >= 0.999))
                audio_duration = len(samples) / sample_rate
                tail_80ms_rms, tail_clipping_detected = _tail_clipping_metrics(
                    np.mean(samples, axis=1),
                    sample_rate,
                )
                try:
                    subtitle_duration = float(item["end"]) - float(item["start"])
                except (KeyError, TypeError, ValueError):
                    subtitle_duration = None
                duration_sanity_passed = (
                    True
                    if subtitle_duration is None
                    else _tts_duration_is_sane(audio_duration, subtitle_duration)
                )
                mono = np.mean(samples, axis=1)
                audio_clip_score = _indic_speak_clip_score(mono, sample_rate)
                audio_degenerate = (
                    audio_clip_score < _INDIC_SPEAK_MIN_CLIP_SCORE
                )
                try:
                    waveform = torch.from_numpy(mono)
                    waveform = torchaudio.functional.resample(
                        waveform,
                        orig_freq=sample_rate,
                        new_freq=16_000,
                    )
                    inputs = processor(
                        waveform.numpy(),
                        sampling_rate=16_000,
                        return_tensors="pt",
                    )
                    input_features = inputs.input_features.to(
                        device="cuda:0",
                        dtype=torch.float16,
                    )
                except Exception as exc:
                    raise TTSQAUnavailableError(
                        f"Speech recognition failed for subtitle {item['index'] + 1}: "
                        f"{type(exc).__name__}: {exc}"
                    ) from exc

                attempts = []
                for decoding, num_beams in (("greedy", 1), ("beam_search", 5)):
                    try:
                        with torch.inference_mode():
                            predicted_ids = model.generate(
                                input_features,
                                language=asr_language,
                                task="transcribe",
                                max_new_tokens=256,
                                num_beams=num_beams,
                            )
                        candidate = processor.batch_decode(
                            predicted_ids,
                            skip_special_tokens=True,
                            clean_up_tokenization_spaces=False,
                        )[0].strip()
                    except Exception as exc:
                        raise TTSQAUnavailableError(
                            f"Speech recognition failed for subtitle {item['index'] + 1}: "
                            f"{type(exc).__name__}: {exc}"
                        ) from exc
                    candidate_error_rate, candidate_script, candidate_passed = (
                        _evaluate_tts_transcript(
                            item.get("tts_text", item["translation"]),
                            candidate,
                            target_script,
                        )
                    )
                    attempts.append(
                        {
                            "decoding": decoding,
                            "recognized_text": candidate,
                            "character_error_rate": round(candidate_error_rate, 4),
                            "has_expected_script": candidate_script,
                            "script_match_ratio": round(
                                _script_match_ratio(candidate, target_script),
                                4,
                            ),
                            "passed": candidate_passed,
                        }
                    )
                    if candidate_passed:
                        break

                best_attempt = _best_tts_transcript_attempt(attempts)
                transcript = best_attempt["recognized_text"]
                error_rate = best_attempt["character_error_rate"]
                has_expected_script = best_attempt["has_expected_script"]
                passed = (
                    best_attempt["passed"]
                    and duration_sanity_passed
                    and not audio_degenerate
                    and clipped_sample_fraction <= 0.005
                    and not tail_clipping_detected
                    and item.get("tts_silence_status") != "unresolved_silent"
                )
                previous_result = results_by_index.get(item["index"], {})
                recognition_attempts = list(
                    previous_result.get("recognition_attempts", [])
                )
                recognition_attempts.extend(
                    {
                        **attempt,
                        "generation_attempt": item.get("tts_generation_attempt", 0),
                    }
                    for attempt in attempts
                )
                results_by_index[item["index"]] = {
                    "subtitle_index": item["index"],
                    "expected_text": item.get("tts_text", item["translation"]),
                    "recognized_text": transcript,
                    "character_error_rate": error_rate,
                    "script_match_ratio": best_attempt["script_match_ratio"],
                    "clipped_sample_fraction": round(clipped_sample_fraction, 6),
                    "tail_80ms_rms": round(tail_80ms_rms, 6),
                    "tail_clipping_detected": tail_clipping_detected,
                    "audio_duration_seconds": round(audio_duration, 4),
                    "expected_duration_seconds": (
                        round(subtitle_duration, 4)
                        if subtitle_duration is not None
                        else None
                    ),
                    "duration_sanity_passed": duration_sanity_passed,
                    "audio_clip_score": round(audio_clip_score, 4),
                    "audio_degenerate": audio_degenerate,
                    "has_expected_script": has_expected_script,
                    "passed": passed,
                    "generation_attempt": item.get("tts_generation_attempt", 0),
                    "tts_audio": str(wav_path),
                    "recognition_attempts": recognition_attempts,
                }
                if not passed:
                    failed_items.append(item)
                if (
                    item_number % _TTS_QA_REPORT_BATCH_SIZE == 0
                    or item_number == len(generated)
                ):
                    report["results"] = [
                        results_by_index[index] for index in sorted(results_by_index)
                    ]
                    write_json(report_path, report)
            except Exception as exc:
                audio_realism.bump("qa_fallbacks")
                audio_realism.warn(
                    f"Whisper QA failed for one line; keeping its audio as unverified: "
                    f"{type(exc).__name__}: {exc}"
                )
                try:
                    index = int(item.get("index", item_number - 1))
                except Exception:
                    index = item_number - 1
                results_by_index[index] = {
                    "subtitle_index": index,
                    "expected_text": str(item.get("tts_text", item.get("translation", ""))),
                    "recognized_text": "",
                    "character_error_rate": 1.0,
                    "script_match_ratio": 0.0,
                    "has_expected_script": False,
                    "duration_sanity_passed": False,
                    "audio_degenerate": True,
                    "passed": False,
                    "qa_status": "qa_exception_best_effort",
                    "tts_audio": str(item.get("tts_audio", "")),
                    "generation_attempt": item.get("tts_generation_attempt", 0),
                    "recognition_attempts": [],
                }
                failed_items.append(item)
        try:
            report["results"] = [
                results_by_index[index] for index in sorted(results_by_index)
            ]
            write_json(report_path, report)
        except Exception as exc:
            audio_realism.warn(f"Could not flush QA report: {type(exc).__name__}: {exc}")
    finally:
        if owns_model:
            del model
            del processor
            import gc

            gc.collect()
            safe_cuda_cleanup(torch, label=" [stage6 Whisper QA cleanup]")
    return failed_items, results_by_index


def _run_tts_workers_with_fallback(
    jobs: tuple[tuple, ...],
    description: str,
) -> tuple[tuple, ...]:
    try:
        run_gpu_workers(
            _tts_worker,
            jobs,
            description=description,
            ram_reserve_gib=2.0,
            worker_ram_gib=4.0,
        )
        return jobs
    except GPUWorkerError as parallel_error:
        if not jobs:
            raise RuntimeError(
                f"{description} failed without any retry jobs to recover."
            ) from parallel_error
        all_items = [
            item
            for job in jobs
            for item in job[1]
        ]
        item_ids = [item["index"] for item in all_items]
        if len(item_ids) != len(set(item_ids)):
            raise RuntimeError(
                f"{description} returned duplicate subtitle IDs while preparing "
                "single-GPU recovery."
            ) from parallel_error
        all_items.sort(key=lambda item: item["index"])
        failed_gpus = set(parallel_error.failed_gpu_ids)
        fallback_gpu_ids = [
            gpu_id for gpu_id in ("1", "0") if gpu_id not in failed_gpus
        ]
        fallback_gpu_ids.extend(
            gpu_id for gpu_id in ("0", "1") if gpu_id not in fallback_gpu_ids
        )
        first_job = jobs[0]
        output_dir = Path(first_job[2])
        recovery_errors = []
        for fallback_gpu_id in fallback_gpu_ids:
            fallback_job = (
                fallback_gpu_id,
                all_items,
                *first_job[2:],
            )
            for job in jobs:
                (output_dir / f"manifest_gpu{job[0]}.json").unlink(
                    missing_ok=True
                )
            (output_dir / f"manifest_gpu{fallback_gpu_id}.json").unlink(
                missing_ok=True
            )
            print(
                f"WARNING: {description} had a GPU worker failure ({parallel_error}); "
                f"retrying {len(all_items)} line(s) serially on GPU "
                f"{fallback_gpu_id}.",
                flush=True,
            )
            try:
                run_gpu_workers(
                    _tts_worker,
                    (fallback_job,),
                    description=f"{description} recovery on GPU {fallback_gpu_id}",
                    ram_reserve_gib=2.0,
                    worker_ram_gib=4.0,
                )
            except GPUWorkerError as fallback_error:
                recovery_errors.append(
                    f"GPU {fallback_gpu_id}: {fallback_error}"
                )
                continue
            return (fallback_job,)

        raise TTSWorkerRecoveryError(
            f"{description} failed in parallel ({parallel_error}) and all serial "
            f"GPU recoveries failed: {'; '.join(recovery_errors)}."
        ) from parallel_error


def _synthesize_tts_items(
    items: list[dict],
    references: dict[str, dict[str, str]],
    output_dir: Path,
    generation_steps: int,
    generation_attempt: int,
    *,
    allow_silent_audio: bool = False,
) -> list[dict]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not items:
        return []
    _repair_report = _sanitize_tts_item_texts(items)
    if _repair_report.get("repaired_count"):
        print(
            "AUTO-QA-FIX: recovered clean translation text for subtitle(s) "
            + ", ".join(str(i) for i in _repair_report["repaired_subtitles"])
            + " before TTS synthesis; silence/QA retries will use the repaired text.",
            flush=True,
        )
    gpu_ids = available_cuda_device_ids(
        maximum=1 if GPU_EXECUTION_MODE == "single" else 2
    )
    if not gpu_ids:
        raise RuntimeError("TTS synthesis requires at least one available CUDA GPU.")
    worker_count = min(len(gpu_ids), len(items))
    partitions = balanced_speaker_partitions(items, worker_count)
    jobs = tuple(
        (
            gpu_id,
            partition,
            str(output_dir),
            str(TTS_MODEL_DIR),
            {
                speaker_id: references[speaker_id]
                for speaker_id in {
                    str(item.get("speaker_id") or "spk1")
                    for item in partition
                }
                if speaker_id in references
            },
            generation_steps,
            generation_attempt,
        )
        for gpu_id, partition in zip(gpu_ids, partitions)
        if partition
    )
    jobs = _run_tts_workers_with_fallback(
        jobs,
        description=f"{TARGET_LANGUAGE} TTS attempt {generation_attempt}",
    )
    manifest_paths = [
        output_dir / f"manifest_gpu{job[0]}.json"
        for job in jobs
    ]
    generated = [
        item
        for path in manifest_paths
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]
    generated.sort(key=lambda item: item["index"])
    expected = sorted(item["index"] for item in items)
    if [item["index"] for item in generated] != expected:
        raise RuntimeError(
            f"TTS workers returned missing or duplicated subtitle entries for attempt "
            f"{generation_attempt}."
        )
    for item in generated:
        wav_path = Path(item.get("tts_audio", ""))
        if not wav_path.is_file() or wav_path.stat().st_size <= 1024:
            raise RuntimeError(
                f"No synthesized WAV for subtitle {item['index'] + 1} "
                f"on generation attempt {generation_attempt}."
            )
        audio, sample_rate = sf.read(str(wav_path), dtype="float32")
        if (
            sample_rate != TTS_SAMPLE_RATE
            or audio.size == 0
            or not np.isfinite(audio).all()
            or (
                not allow_silent_audio
                and float(np.max(np.abs(audio))) < 1e-5
            )
        ):
            raise RuntimeError(
                f"Invalid or silent TTS WAV for subtitle {item['index'] + 1} "
                f"on generation attempt {generation_attempt}."
            )
    return generated


def _synthesize_tts_with_silence_recovery(
    items: list[dict],
    references: dict[str, dict[str, str]],
    output_dir: Path,
    generation_steps: int,
    generation_attempt: int,
) -> list[dict]:
    if _MAYA2_DIRECT_ONLY:
        # Maya2-direct: every subtitle line must yield audible speech.  Each
        # silent/empty line is re-rendered with a new seed (new attempt
        # number); after the bounded retries the run fails loudly instead of
        # shipping a gap.
        _direct_max_attempts = 3
        _direct_final: dict[int, dict] = {}
        _direct_pending = list(items)
        for _direct_try in range(_direct_max_attempts):
            if not _direct_pending:
                break
            _direct_dir = (
                output_dir
                if _direct_try == 0
                else output_dir / f"direct_retry_{_direct_try}"
            )
            _direct_generated = _synthesize_tts_items(
                _direct_pending,
                references,
                _direct_dir,
                generation_steps,
                generation_attempt + _direct_try,
                allow_silent_audio=True,
            )
            for _row in _direct_generated:
                _idx = int(_row["index"])
                _audio, _ = sf.read(str(_row["tts_audio"]), dtype="float32", always_2d=True)
                _audible = (
                    _audio.size > 0
                    and bool(np.isfinite(_audio).all())
                    and float(np.max(np.abs(_audio))) >= 1e-4
                )
                if _audible:
                    _direct_final[_idx] = _row
                else:
                    print(
                        f"[maya2-direct] line {_idx + 1} was silent on attempt "
                        f"{_direct_try + 1}; re-rendering with a new seed.",
                        flush=True,
                    )
            _direct_pending = [
                i for i in _direct_pending if int(i["index"]) not in _direct_final
            ]
        if _direct_pending:
            raise RuntimeError(
                "Maya2-direct: no audible speech after "
                f"{_direct_max_attempts} attempts for subtitle line(s) "
                f"{sorted(int(i['index']) + 1 for i in _direct_pending)}; "
                "refusing to ship a silent gap."
            )
        return [_direct_final[int(i["index"])] for i in sorted(items, key=lambda r: int(r["index"]))]
    generated = _synthesize_tts_items(
        items,
        references,
        output_dir,
        generation_steps,
        generation_attempt,
        allow_silent_audio=True,
    )

    generated_by_index = {item["index"]: item for item in generated}
    retry_history: dict[int, list[dict]] = {}

    def silent_items(candidates: list[dict]) -> list[dict]:
        silent = []
        for candidate in candidates:
            wav_path = Path(candidate["tts_audio"])
            audio, sample_rate = sf.read(str(wav_path), dtype="float32")
            if (
                sample_rate != TTS_SAMPLE_RATE
                or audio.size == 0
                or not np.isfinite(audio).all()
            ):
                raise RuntimeError(
                    f"Cannot recover invalid TTS WAV for subtitle "
                    f"{candidate['index'] + 1}."
                )
            if float(np.max(np.abs(audio))) < 1e-5:
                silent.append(candidate)
        return silent

    unresolved = silent_items(generated)
    if not unresolved:
        return generated

    initially_silent_indices = {item["index"] for item in unresolved}
    initial_items = {item["index"]: item for item in unresolved}
    for item in unresolved:
        retry_history[item["index"]] = [
            {
                "attempt": 0,
                "generation_steps": generation_steps,
                "tts_audio": item["tts_audio"],
                "silent": True,
            }
        ]

    report_path = STAGE_DIRS["tts"] / "silent_tts_recovery.json"

    recovery_enabled = AUTO_REGENERATE_SILENT_TTS or ENABLE_TTS_SPEECH_QA

    def write_recovery_report(remaining: list[dict]) -> None:
        unresolved_indices = {item["index"] for item in remaining}
        write_json(
            report_path,
            {
                "enabled": recovery_enabled,
                "speech_qa_enabled": ENABLE_TTS_SPEECH_QA,
                "max_regeneration_attempts": TTS_SILENCE_REGENERATION_ATTEMPTS,
                "resolved": not remaining,
                "continued": True,
                "results": [
                    {
                        "subtitle_index": index,
                        "dialogue": initial_items[index].get("translation", ""),
                        "speaker_id": initial_items[index].get("speaker_id"),
                        "initial_audio": retry_history[index][0]["tts_audio"],
                        "retries": retry_history[index][1:],
                        "final_audio": generated_by_index[index]["tts_audio"],
                        "recovered": index not in unresolved_indices,
                        "status": (
                            "unresolved_silent"
                            if index in unresolved_indices
                            else "recovered"
                        ),
                    }
                    for index in sorted(initially_silent_indices)
                ],
            },
        )

    if not recovery_enabled:
        for item in unresolved:
            item["tts_silence_status"] = "unresolved_silent"
        write_recovery_report(unresolved)
        print(
            "ERROR: Silent/near-silent TTS detected for subtitle(s) "
            + ", ".join(str(item["index"] + 1) for item in unresolved)
            + f"; regeneration is disabled, so the pipeline will continue. See {report_path}.",
            flush=True,
        )
        return [generated_by_index[index] for index in sorted(generated_by_index)]

    write_recovery_report(unresolved)
    print(
        f"WARNING: Detected {len(unresolved)} silent/near-silent TTS line(s); "
        f"regenerating each up to {TTS_SILENCE_REGENERATION_ATTEMPTS} time(s).",
        flush=True,
    )
    for retry_attempt in range(1, TTS_SILENCE_REGENERATION_ATTEMPTS + 1):
        if not unresolved:
            break
        _silent_repair = _sanitize_tts_item_texts(unresolved)
        if _silent_repair.get("repaired_count"):
            print(
                "AUTO-QA-FIX: recovered clean translation text for silent subtitle(s) "
                + ", ".join(str(i) for i in _silent_repair["repaired_subtitles"])
                + "; regenerating with repaired text.",
                flush=True,
            )
        retry_dir = output_dir / f"silent_retry_{retry_attempt}"
        retry_generated = _synthesize_tts_items(
            unresolved,
            references,
            retry_dir,
            generation_steps + retry_attempt * TTS_QA_RETRY_STEP_INCREMENT,
            generation_attempt,
            allow_silent_audio=True,
        )
        for candidate in retry_generated:
            index = candidate["index"]
            is_silent = bool(silent_items([candidate]))
            generated_by_index[index] = candidate
            retry_history.setdefault(index, []).append(
                {
                    "attempt": retry_attempt,
                    "generation_steps": (
                        generation_steps
                        + retry_attempt * TTS_QA_RETRY_STEP_INCREMENT
                    ),
                    "tts_audio": candidate["tts_audio"],
                    "silent": is_silent,
                }
            )
            if not is_silent:
                candidate["tts_silence_retry_attempts"] = retry_attempt
                candidate["tts_silence_status"] = "recovered"
                print(
                    f"Recovered silent TTS for subtitle {index + 1} "
                    f"on retry {retry_attempt}.",
                    flush=True,
                )
        unresolved = silent_items(
            [generated_by_index[item["index"]] for item in unresolved]
        )
        write_recovery_report(unresolved)

    if unresolved:
        subtitle_ids = ", ".join(
            str(item["index"] + 1) for item in unresolved
        )
        for item in unresolved:
            item["tts_silence_status"] = "unresolved_silent"
        print(
            "ERROR: Silent/near-silent TTS remained after "
            f"{TTS_SILENCE_REGENERATION_ATTEMPTS} regeneration attempt(s) "
            f"for subtitle(s) {subtitle_ids}; the pipeline will continue. "
            f"See {report_path}.",
            flush=True,
        )
    return [generated_by_index[index] for index in sorted(generated_by_index)]


def _repair_failed_tts(
    generated: list[dict],
    stage_dir: Path,
    synthesize_retry: Callable[[list[dict], int], list[dict]],
    validate: Callable[..., tuple[list[dict], dict[int, dict]]],
    retry_limit: int | None = None,
) -> tuple[list[dict], list[dict], dict[int, dict]]:
    generated_by_index = {item["index"]: item for item in generated}
    if len(generated_by_index) != len(generated):
        audio_realism.bump("qa_fallbacks")
        audio_realism.warn("Duplicate subtitle IDs before speech QA; keeping the first clean item per ID.")
        unique_items = []
        seen = set()
        for item in generated:
            index = item.get("index")
            if index in seen:
                continue
            seen.add(index)
            unique_items.append(item)
        generated = unique_items
        generated_by_index = {item["index"]: item for item in generated}

    failed_items, quality_results = validate(generated, stage_dir)
    _qa_repair_report = _sanitize_tts_item_texts(failed_items)
    if _qa_repair_report.get("repaired_count"):
        print(
            "AUTO-QA-FIX: recovered clean translation text for QA-failed subtitle(s) "
            + ", ".join(str(i) for i in _qa_repair_report["repaired_subtitles"])
            + "; re-queued for regeneration with repaired text.",
            flush=True,
        )
    quality_results = {
        index: dict(result) for index, result in quality_results.items()
    }
    retry_recovery_failures = []
    qa_retry_failures = []
    retry_limit = min(
        retry_limit if retry_limit is not None else TTS_QA_REGENERATION_ATTEMPTS,
        5,
    )
    for generation_attempt in range(1, retry_limit + 1):
        retryable_items = [
            item
            for item in failed_items
            if item.get("tts_silence_status") != "unresolved_silent"
        ]
        if not retryable_items:
            break
        try:
            retry_items = synthesize_retry(retryable_items, generation_attempt)
        except TTSWorkerRecoveryError as exc:
            recovery_failure = {
                "generation_attempt": generation_attempt,
                "error": str(exc),
                "action": "kept_best_valid_audio_and_stopped_retries",
            }
            retry_recovery_failures.append(recovery_failure)
            print(
                f"WARNING: TTS retry {generation_attempt} could not recover its GPU "
                f"workers; keeping the best valid audio for {len(failed_items)} "
                f"unresolved line(s). Details: {exc}",
                flush=True,
            )
            break
        expected_indices = sorted(item["index"] for item in retryable_items)
        retry_indices = [item["index"] for item in retry_items]
        if retry_indices != expected_indices:
            audio_realism.bump("qa_fallbacks")
            audio_realism.warn(
                f"TTS regeneration attempt {generation_attempt} returned mismatched "
                "subtitle IDs; keeping previously verified audio."
            )
            break
        try:
            retry_failed_items, updated_results = validate(
                retry_items,
                stage_dir,
                previous_results=quality_results,
            )
        except TTSQAUnavailableError as exc:
            qa_retry_failures.append(
                {
                    "generation_attempt": generation_attempt,
                    "error": f"{type(exc).__name__}: {exc}",
                    "action": "kept_best_previously_verified_audio",
                }
            )
            print(
                f"WARNING: Speech QA failed during retry {generation_attempt}; "
                "keeping the best previously evaluated audio. "
                f"Details: {type(exc).__name__}: {exc}",
                flush=True,
            )
            break
        for item in retry_items:
            index = item.get("index")
            candidate_result = updated_results.get(index, {})
            best_result = quality_results.get(index, {})
            if not _retry_audio_is_usable(item):
                audio_realism.bump("silent_or_nonfinite_clips")
                audio_realism.warn(
                    f"Rejecting silent/non-finite retry WAV for subtitle {int(index) + 1}; "
                    "keeping the previous clean audio."
                )
                continue
            audio_realism.bump("tts_retries")
            if _tts_quality_key(candidate_result) < _tts_quality_key(best_result):
                generated_by_index[index] = item
                quality_results[index] = candidate_result
            else:
                quality_results[index] = {
                    **best_result,
                    "recognition_attempts": candidate_result.get(
                        "recognition_attempts",
                        best_result.get("recognition_attempts", []),
                    ),
                }
        failed_indices = {item["index"] for item in retry_failed_items}
        failed_items = [
            item
            for item in failed_items
            if item.get("tts_silence_status") == "unresolved_silent"
        ] + [
            item for item in retry_items if item["index"] in failed_indices
        ]

    if retry_recovery_failures or qa_retry_failures:
        report_path = stage_dir / "tts_quality_report.json"
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            report = {"results": []}
        if retry_recovery_failures:
            report["retry_recovery"] = {
                "retries_stopped": True,
                "failures": retry_recovery_failures,
            }
        if qa_retry_failures:
            report["qa_retry_failures"] = {
                "retries_stopped": True,
                "failures": qa_retry_failures,
            }
        write_json(report_path, report)

    accepted_with_warning = []
    unresolved_failures = []
    for item in failed_items:
        result = quality_results.get(item.get("index"), {})
        try:
            error_rate = float(result.get("character_error_rate", 1.0))
        except Exception:
            error_rate = 1.0
        if (
            result.get("has_expected_script") is True
            and error_rate <= TTS_ASR_NEAR_MISS_MAX_CHAR_ERROR_RATE
            and result.get("duration_sanity_passed", True)
            and not result.get("audio_degenerate", False)
        ):
            result["passed"] = True
            result["accepted_with_warning"] = True
            result["qa_status"] = "accepted_with_warning"
            accepted_with_warning.append(item)
        else:
            unresolved_failures.append(item)
    failed_items = unresolved_failures

    final_generated = [
        generated_by_index[index] for index in sorted(generated_by_index)
    ]
    report_path = stage_dir / "tts_quality_report.json"
    if report_path.is_file():
        try:
            report = json.loads(report_path.read_text(encoding="utf-8"))
        except Exception:
            report = {"results": []}
        report["results"] = [
            quality_results[index] for index in sorted(quality_results)
        ]
        report["accepted_with_warning"] = [
            item["index"] for item in accepted_with_warning
        ]
        write_json(report_path, report)
    for item in accepted_with_warning:
        result = quality_results.get(item.get("index"), {})
        try:
            error_rate = float(result.get("character_error_rate", 1.0))
        except Exception:
            error_rate = 1.0
        print(
            f"WARNING: Accepting best TTS audio for subtitle {int(item.get('index', 0)) + 1} "
            f"after {retry_limit} retries: "
            f"{error_rate:.1%} CER "
            f"(target-script speech verified; near-miss limit "
            f"{TTS_ASR_NEAR_MISS_MAX_CHAR_ERROR_RATE:.0%}).",
            flush=True,
        )
    return final_generated, failed_items, quality_results



def _tr19_write_indic_nasal_flags(generated: list, stage_dir: Path) -> None:
    """Round-19 engine 1 (additive, gated): per-line nasal/retroflex flags.

    Scans the TTS text for Devanagari nasalization diacritics (chandrabindu
    / anusvara), Urdu noon-ghunna and retroflex consonants so Stage 8 can
    apply the targeted nasal-formant clarity lift.  Never raises.
    """
    try:
        from config import ENABLE_INDIC_NASAL_CLARITY as _tr19_nasal_on

        if not _tr19_nasal_on:
            return
        from dialogue_acting_realism import detect_indic_nasal_flags as _tr19_nasal_fn

        flags = _tr19_nasal_fn(generated or [])
        if flags:
            write_json(stage_dir / "indic_nasal_flags.json", flags)
            nasal_count = sum(1 for row in flags.values() if row.get("nasal"))
            print(
                f"Round-19 engine 1: Indic nasal/retroflex scan -> "
                f"{nasal_count} nasal, "
                f"{sum(1 for row in flags.values() if row.get('retroflex'))} "
                f"retroflex line(s) of {len(flags)}.",
                flush=True,
            )
    except Exception as exc:
        audio_realism.warn(
            f"Round-19 Indic nasal flag scan failed ({type(exc).__name__}: {exc}); "
            "Stage 8 keeps the neutral chain."
        )



def _tr20_write_broadcast_line_flags(generated: list, stage_dir: Path) -> None:
    """Round-20: persist per-line cloned-clip + aspirated-plosive flags.

    cloned_lines.json -> Stage 8 formant brightness guard (voice_cloning
    lines only); plosive_line_flags.json -> Stage 8 plosive pop guard
    windows. Never raises; any failure keeps the pre-Round-20 behaviour.
    """
    try:
        from config import (
            ENABLE_FORMANT_BRIGHTNESS_GUARD as _tr20_cl_on,
            ENABLE_PLOSIVE_POP_GUARD as _tr20_pl_on,
        )
        if not (_tr20_cl_on or _tr20_pl_on):
            return
        from broadcast_polish_realism import has_plosive_burst as _tr20_pl_fn
        cloned: dict = {}
        plosive: dict = {}
        for item in generated or []:
            if not isinstance(item, dict):
                continue
            try:
                index_key = str(int(item.get("index", 0)))
            except Exception:
                index_key = str(item.get("index", "0"))
            if _tr20_cl_on:
                status = str(item.get("tts_generation_status") or "")
                silence = str(item.get("tts_silence_status") or "")
                fallback = (
                    status
                    in {
                        "untranslated_silence",
                        "per_line_fallback_silence",
                        "unresolved_silent",
                        "fallback",
                    }
                    or silence in {"expected_silence", "unresolved_silent"}
                    or bool(item.get("fallback_used"))
                )
                cloned[index_key] = bool(TTS_USES_VOICE_CLONING and not fallback)
            if _tr20_pl_on:
                text = str(item.get("translation") or item.get("text") or "")
                plosive[index_key] = bool(_tr20_pl_fn(text))
        if _tr20_cl_on:
            write_json(stage_dir / "cloned_lines.json", cloned)
        if _tr20_pl_on:
            write_json(stage_dir / "plosive_line_flags.json", plosive)
    except Exception as exc:
        try:
            import audio_realism as _tr20_ar
            _tr20_ar.warn(
                f"Round-20 broadcast line flags skipped "
                f"({type(exc).__name__}: {exc})."
            )
        except Exception:
            pass

def _tr21_apply_vocal_state_timbre(generated: list, stage_dir: Path) -> None:
    """Round-21 engine 4: subtle per-speaker pitch/cadence/breath shift.

    Reads Stage 4's vocal_state_map.json and applies the bounded params
    (battle_exhaustion / weeping_grief) to each generated wav; calm lines
    are untouched. Never raises.
    """
    try:
        from config import ENABLE_VOCAL_STATE_TIMBRE_SHIFT as _tr21_state6_on

        if not _tr21_state6_on:
            return
        from deep_research_realism import (
            apply_breathiness as _tr21_breath6,
            load_vocal_state_map as _tr21_load_state6,
        )

        _tr21_states6 = _tr21_load_state6()
        if not _tr21_states6:
            return
        _tr21_applied6 = 0
        for item in generated or []:
            if not isinstance(item, dict):
                continue
            _spk6 = str(item.get("speaker_id") or item.get("speaker") or "")
            _info6 = _tr21_states6.get(_spk6) or {}
            _state6 = _info6.get("vocal_state")
            _params6 = _info6.get("params") or {}
            _path6 = item.get("tts_audio")
            if not _state6 or not _path6:
                continue
            item["vocal_state"] = _state6
            try:
                _cad6 = float(_params6.get("cadence_factor", 1.0) or 1.0)
            except Exception:
                _cad6 = 1.0
            try:
                _pitch6 = float(_params6.get("pitch_shift_semitones", 0.0) or 0.0)
            except Exception:
                _pitch6 = 0.0
            try:
                _breath6 = float(_params6.get("breathiness", 0.0) or 0.0)
            except Exception:
                _breath6 = 0.0
            if abs(_cad6 - 1.0) < 0.005 and abs(_pitch6) < 0.05 and _breath6 <= 0.06:
                continue
            try:
                _p6 = Path(str(_path6))
                if not _p6.is_file():
                    continue
                _samples6, _rate6 = sf.read(str(_p6), dtype="float32")
                _rate6 = int(_rate6 or TTS_SAMPLE_RATE)
                _arr6 = np.asarray(_samples6, dtype=np.float32)
                if abs(_cad6 - 1.0) >= 0.005:
                    _arr6 = _apply_cadence_tts_rate(_arr6, _rate6, _cad6)
                if abs(_pitch6) >= 0.05:
                    _arr6 = _apply_voice_pitch_shift(_arr6, _rate6, _pitch6)
                if _breath6 > 0.06:
                    _arr6 = _tr21_breath6(_arr6, _rate6, _breath6)
                _arr6 = np.nan_to_num(
                    np.asarray(_arr6, dtype=np.float32), copy=False
                )
                if _arr6.size and np.isfinite(_arr6).all():
                    sf.write(str(_p6), _arr6, _rate6, subtype="PCM_16")
                    item["vocal_state_applied"] = True
                    _tr21_applied6 += 1
            except Exception:
                continue
        if _tr21_applied6:
            print(
                f"Round-21 vocal-state timbre shift applied on "
                f"{_tr21_applied6} line(s).",
                flush=True,
            )
    except Exception as exc:
        try:
            import audio_realism as _tr21_ar6

            _tr21_ar6.warn(
                f"Round-21 vocal-state timbre shift skipped "
                f"({type(exc).__name__}: {exc})."
            )
        except Exception:
            pass


def _tr21_stabilize_micro_cadence(generated: list, stage_dir: Path) -> None:
    """Round-21 engine 6: monotone-flattening scan + micro-cadence repair.

    Flags lines whose F0 variance stays under 8 Hz across > 2.5 s of
    voicing (or that carry glottal dropouts) and applies the
    length-locked cadence-variation repair in place. Never raises.
    """
    try:
        from config import ENABLE_MICRO_CADENCE_STABILIZER as _tr21_mc_on

        if not _tr21_mc_on:
            return
        from deep_research_realism import (
            apply_micro_cadence_variation as _tr21_mc_warp,
            micro_cadence_repair_report as _tr21_mc_rep,
        )

        _tr21_report6: list = []
        _tr21_fixed6 = 0
        for item in generated or []:
            if not isinstance(item, dict):
                continue
            _path6 = item.get("tts_audio")
            if not _path6:
                continue
            try:
                _p6 = Path(str(_path6))
                if not _p6.is_file():
                    continue
                _samples6, _rate6 = sf.read(str(_p6), dtype="float32")
                _rate6 = int(_rate6 or TTS_SAMPLE_RATE)
                _arr6 = np.asarray(_samples6, dtype=np.float32)
                _rep6 = _tr21_mc_rep(_arr6, _rate6)
                item["micro_cadence_flag"] = {
                    "needs_repair": bool(_rep6.get("needs_repair")),
                    "recommended": _rep6.get("recommended", "none"),
                }
                _entry6 = {
                    "index": item.get("index"),
                    "needs_repair": bool(_rep6.get("needs_repair")),
                    "recommended": _rep6.get("recommended", "none"),
                    "repaired": False,
                }
                if _rep6.get("needs_repair"):
                    _fixed6 = _tr21_mc_warp(_arr6, _rate6)
                    if (
                        _fixed6 is not None
                        and np.asarray(_fixed6).shape == _arr6.shape
                        and np.isfinite(np.asarray(_fixed6)).all()
                    ):
                        sf.write(
                            str(_p6),
                            np.nan_to_num(np.asarray(_fixed6, dtype=np.float32), copy=False),
                            _rate6,
                            subtype="PCM_16",
                        )
                        _entry6["repaired"] = True
                        _tr21_fixed6 += 1
                _tr21_report6.append(_entry6)
            except Exception:
                continue
        if _tr21_report6:
            write_json(stage_dir / "micro_cadence_report.json", _tr21_report6)
        if _tr21_fixed6:
            print(
                f"Round-21 micro-cadence stabilizer repaired "
                f"{_tr21_fixed6} monotone/glitch line(s).",
                flush=True,
            )
    except Exception as exc:
        try:
            import audio_realism as _tr21_ar6b

            _tr21_ar6b.warn(
                f"Round-21 micro-cadence stabilization skipped "
                f"({type(exc).__name__}: {exc})."
            )
        except Exception:
            pass


def _record_best_effort_tts_fallback(
    generated: list[dict],
    failed_items: list[dict],
    quality_results: dict[int, dict],
    stage_dir: Path,
) -> None:
    if not failed_items:
        return
    report_path = stage_dir / "tts_quality_report.json"
    if not report_path.is_file():
        raise RuntimeError(
            f"TTS QA left unresolved lines but its diagnostic report is missing: {report_path}."
        )
    generated_by_index = {item["index"]: item for item in generated}
    fallback_records = []
    for failed_item in failed_items:
        index = failed_item["index"]
        candidate = generated_by_index.get(index)
        result = quality_results.get(index)
        if candidate is None or result is None:
            audio_realism.bump("qa_fallbacks")
            audio_realism.warn(
                f"Best-effort QA fallback skipped for subtitle {index + 1}: "
                "audio or quality result is missing."
            )
            continue
        audio_reference = candidate.get("tts_audio")
        if not isinstance(audio_reference, (str, os.PathLike)):
            raise RuntimeError(
                f"Cannot apply TTS best-effort fallback for subtitle {index + 1}: "
                "the selected audio path is invalid."
            )
        audio_path = Path(audio_reference)
        if not audio_path.is_file() or audio_path.stat().st_size <= 1024:
            raise RuntimeError(
                f"Cannot apply TTS best-effort fallback for subtitle {index + 1}: "
                "the selected audio file is missing or invalid."
            )
        silent_audio = candidate.get("tts_silence_status") == "unresolved_silent"
        result["passed"] = False
        result["best_effort_fallback"] = True
        result["qa_status"] = (
            "silent_audio_continued" if silent_audio else "best_effort_unverified"
        )
        result["audio_silent"] = silent_audio
        candidate["tts_qa_status"] = result["qa_status"]
        candidate["tts_qa_character_error_rate"] = result.get(
            "character_error_rate"
        )
        fallback_records.append(
            {
                "subtitle_index": index,
                "character_error_rate": result.get("character_error_rate"),
                "has_expected_script": result.get("has_expected_script", False),
                "tts_audio": str(audio_path),
                "audio_silent": silent_audio,
            }
        )

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception:
        report = {"results": []}
    report["results"] = [
        quality_results[index] for index in sorted(quality_results)
    ]
    report["best_effort_fallback"] = {
        "used": True,
        "reason": (
            "Speech QA thresholds remained unmet after regeneration; the pipeline "
            "continues with the best-ranked valid audio and marks it unverified."
        ),
        "items": fallback_records,
    }
    write_json(report_path, report)
    for record in fallback_records:
        if record["audio_silent"]:
            print(
                f"ERROR: Subtitle {record['subtitle_index'] + 1} has silent audio; "
                f"the pipeline is continuing as configured. Review {report_path}.",
                flush=True,
            )
        else:
            print(
                f"WARNING: Continuing with best valid TTS audio for subtitle "
                f"{record['subtitle_index'] + 1}; speech QA remains unverified "
                f"({float(record['character_error_rate']):.1%} CER, "
                f"target script detected={bool(record['has_expected_script'])}). "
                f"Review {report_path}.",
                flush=True,
            )


def _record_tts_qa_unavailable_fallback(
    generated: list[dict],
    stage_dir: Path,
    error: Exception,
) -> dict[int, dict]:
    results = {}
    fallback_items = []
    for item in generated:
        index = item["index"]
        audio_reference = item.get("tts_audio")
        if not isinstance(audio_reference, (str, os.PathLike)):
            raise RuntimeError(
                f"Cannot continue without speech QA for subtitle {index + 1}: "
                "the selected audio path is invalid."
            ) from error
        audio_path = Path(audio_reference)
        if not audio_path.is_file() or audio_path.stat().st_size <= 1024:
            raise RuntimeError(
                f"Cannot continue without speech QA for subtitle {index + 1}: "
                "the selected audio file is missing or invalid."
            ) from error
        audio, sample_rate = sf.read(str(audio_path), dtype="float32")
        is_silent = (
            audio.size > 0
            and float(np.max(np.abs(audio))) < 1e-5
        )
        if (
            sample_rate != TTS_SAMPLE_RATE
            or audio.size == 0
            or not np.isfinite(audio).all()
            or (
                is_silent
                and item.get("tts_silence_status") != "unresolved_silent"
            )
        ):
            raise RuntimeError(
                f"Cannot continue without speech QA for subtitle {index + 1}: "
                "the selected audio is invalid or silent."
            ) from error

        result = {
            "subtitle_index": index,
            "expected_text": item.get("translation", ""),
            "recognized_text": "",
            "character_error_rate": None,
            "has_expected_script": None,
            "passed": False,
            "qa_status": (
                "silent_audio_continued" if is_silent else "qa_unavailable"
            ),
            "qa_error": f"{type(error).__name__}: {error}",
            "audio_silent": is_silent,
            "generation_attempt": item.get("tts_generation_attempt", 0),
            "tts_audio": str(audio_path),
            "recognition_attempts": [],
        }
        item["tts_qa_status"] = result["qa_status"]
        item["tts_qa_character_error_rate"] = None
        results[index] = result
        fallback_items.append(
            {
                "subtitle_index": index,
                "tts_audio": str(audio_path),
                "audio_silent": is_silent,
            }
        )

    report_path = stage_dir / "tts_quality_report.json"
    write_json(
        report_path,
        {
            "tts_backend": TTS_BACKEND,
            "tts_model": TTS_MODEL,
            "model": TTS_ASR_MODEL,
            "revision": TTS_ASR_REVISION,
            "target_language": TARGET_LANGUAGE,
            "max_character_error_rate": TTS_ASR_MAX_CHAR_ERROR_RATE,
            "near_miss_max_character_error_rate": (
                TTS_ASR_NEAR_MISS_MAX_CHAR_ERROR_RATE
            ),
            "regeneration_attempts": min(TTS_QA_REGENERATION_ATTEMPTS, 5),
            "qa_unavailable_fallback": {
                "used": True,
                "error": f"{type(error).__name__}: {error}",
                "reason": (
                    "Speech QA could not complete; structurally valid TTS audio "
                    "was retained and marked unverified."
                ),
                "items": fallback_items,
            },
            "results": [results[index] for index in sorted(results)],
        },
    )
    print(
        f"WARNING: Speech QA could not complete ({type(error).__name__}: {error}). "
        f"Continuing with {len(fallback_items)} validated, unverified TTS line(s). "
        f"Review {report_path}.",
        flush=True,
    )
    return results


def _record_tts_qa_disabled(
    generated: list[dict],
    stage_dir: Path,
) -> dict[int, dict]:
    results = {}
    for item in generated:
        index = item["index"]
        audio_path = Path(item.get("tts_audio", ""))
        if not audio_path.is_file() or audio_path.stat().st_size <= 1024:
            raise RuntimeError(
                f"Cannot skip speech QA for subtitle {index + 1}: "
                "the generated audio file is missing or invalid."
            )
        audio, sample_rate = sf.read(str(audio_path), dtype="float32")
        if (
            sample_rate != TTS_SAMPLE_RATE
            or audio.size == 0
            or not np.isfinite(audio).all()
        ):
            raise RuntimeError(
                f"Cannot skip speech QA for subtitle {index + 1}: "
                "the generated audio file is invalid."
            )
        is_silent = float(np.max(np.abs(audio))) < 1e-5
        status = (
            "silent_audio_continued"
            if is_silent
            else "qa_disabled"
        )
        result = {
            "subtitle_index": index,
            "expected_text": item.get("translation", ""),
            "recognized_text": "",
            "character_error_rate": None,
            "has_expected_script": None,
            "passed": None,
            "qa_status": status,
            "audio_silent": is_silent,
            "generation_attempt": item.get("tts_generation_attempt", 0),
            "tts_audio": str(audio_path),
            "recognition_attempts": [],
        }
        item["tts_qa_status"] = status
        item["tts_qa_character_error_rate"] = None
        results[index] = result

    report_path = stage_dir / "tts_quality_report.json"
    write_json(
        report_path,
        {
            "enabled": False,
            "skipped": True,
            "reason": "Speech QA was disabled in the Kaggle run configuration.",
            "target_language": TARGET_LANGUAGE,
            "results": [results[index] for index in sorted(results)],
        },
    )
    print(
        f"WARNING: TTS speech QA is disabled; {len(results)} generated line(s) "
        f"are marked unverified. Review {report_path}.",
        flush=True,
    )
    return results


def _run_tts_speech_qa(
    generated: list[dict],
    stage_dir: Path,
    synthesize_retry: Callable[[list[dict], int], list[dict]],
) -> tuple[list[dict], list[dict], dict[int, dict]]:
    qa_model = None
    qa_processor = None
    torch = None
    try:
        # Round-10 directive: Maya2/OmniVoice -> Whisper QA teardown.
        release_stage_resources("stage6 TTS -> Whisper QA")
        try:
            torch, qa_processor, qa_model = _load_tts_qa_model()
        except Exception as exc:
            raise TTSQAUnavailableError(
                f"Could not load speech-QA model: {type(exc).__name__}: {exc}"
            ) from exc

        def validate_with_shared_model(
            candidates: list[dict],
            report_dir: Path,
            previous_results: dict[int, dict] | None = None,
        ) -> tuple[list[dict], dict[int, dict]]:
            return _validate_tts_transcripts(
                candidates,
                report_dir,
                previous_results,
                model=qa_model,
                processor=qa_processor,
            )

        return _repair_failed_tts(
            generated,
            stage_dir,
            synthesize_retry,
            validate_with_shared_model,
        )
    except TTSQAUnavailableError as exc:
        quality_results = _record_tts_qa_unavailable_fallback(
            generated,
            stage_dir,
            exc,
        )
        return generated, [], quality_results
    finally:
        if qa_model is not None:
            del qa_model
        if qa_processor is not None:
            del qa_processor
        if torch is not None:
            import gc

            gc.collect()
            try:
                safe_cuda_cleanup(torch, label=" [stage6 QA cleanup]")
            except Exception as cleanup_error:
                print(
                    "WARNING: Could not clear the speech-QA CUDA cache after "
                    f"processing: {cleanup_error}",
                    flush=True,
                )



def _run_tts_two_phase_vram_isolated(
    generated: list,
    stage_dir: Path,
    synthesize_retry: Any,
) -> tuple[list, list, dict]:
    """Round-18 engine 2 (additive, gated): two-phase VRAM isolation.

    Phase 6A: after the per-take CPU checks in ``_tts_worker`` (finiteness,
    RMS silence, runaway duration, clone-embed drift), run an explicit
    teardown (gc x2 + ``empty_cache`` + ``ipc_collect`` + ``malloc_trim(0)``)
    so the synthesis weights are fully released.  Phase 6B: load the Whisper
    QA model ONCE for the whole batch, collect the failed IDs, unload it,
    re-synthesize ONLY the failed takes (single TTS load), tear down, and run
    ONE final QA pass over the retry batch.  Any failure falls back to the
    legacy per-take path; never raises.
    """
    try:
        from runtime_stability_plus import phase_teardown as _tr18_td

        print(
            "Round-18 engine 2 phase 6A: post-synthesis VRAM teardown "
            "(gc x2, empty_cache, ipc_collect, malloc_trim).",
            flush=True,
        )
        _tr18_td(label="stage6 phase 6A (pre-QA)")
        qa_model = None
        qa_processor = None
        results: dict = {}
        try:
            from utils_gpu import load_model as _tr18_load

            qa_model, qa_processor = _tr18_load("qa_tts")
            results = _validate_tts_transcripts(
                generated, stage_dir, None, model=qa_model, processor=qa_processor
            ) or {}
        finally:
            try:
                del qa_model, qa_processor
            except Exception:
                pass
            _tr18_td(label="stage6 phase 6B (batch QA unload)")
        failed_list = [
            str(key)
            for key, row in results.items()
            if not isinstance(row, dict) or not row.get("usable")
        ]
        retry_items = [
            row
            for row in (generated or [])
            if str(row.get("speaker")) in failed_list
            and row.get("audio_path")
            and not row.get("unresolved_silent")
        ]
        if not failed_list or not retry_items:
            return (list(generated or []), failed_list, results)
        print(
            f"Round-18 engine 2 phase 6B: re-synthesizing only "
            f"{len(retry_items)}/{len(generated)} failed take(s) "
            "(single TTS load, no per-attempt churn).",
            flush=True,
        )
        resynth: dict = {}
        try:
            resynth = synthesize_retry(retry_items, 1) or {}
        except Exception as exc:
            audio_realism.warn(
                "Round-18 two-phase re-synthesis failed "
                f"({type(exc).__name__}: {exc}); keeping original takes."
            )
        _tr18_td(label="stage6 phase 6B (post-TTS)")
        retry_batch = []
        for row in (generated or []):
            replacement = resynth.get(str(row.get("speaker")))
            if isinstance(replacement, dict):
                retry_batch.append(dict(replacement))
        if not retry_batch:
            return (list(generated or []), failed_list, results)
        merged_results = dict(results)
        try:
            qa2_model = None
            qa2_processor = None
            try:
                from utils_gpu import load_model as _tr18_load2

                qa2_model, qa2_processor = _tr18_load2("qa_tts")
                retry_results = _validate_tts_transcripts(
                    retry_batch,
                    stage_dir,
                    results,
                    model=qa2_model,
                    processor=qa2_processor,
                ) or {}
            finally:
                try:
                    del qa2_model, qa2_processor
                except Exception:
                    pass
                _tr18_td(label="stage6 phase 6B (final QA unload)")
            for sid, rv in retry_results.items():
                if str(sid) not in failed_list or not isinstance(rv, dict):
                    continue
                if not _retry_audio_is_usable(rv):
                    continue
                previous = merged_results.get(str(sid))
                if not isinstance(previous, dict) or not _retry_audio_is_usable(previous):
                    merged_results[str(sid)] = rv
                elif _tts_quality_key(rv) > _tts_quality_key(previous):
                    merged_results[str(sid)] = rv
        except Exception as exc:
            audio_realism.warn(
                "Round-18 two-phase final QA merge failed "
                f"({type(exc).__name__}: {exc}); keeping batch-QA results."
            )
        final_failed = [
            str(key)
            for key, row in merged_results.items()
            if not isinstance(row, dict) or not row.get("usable")
        ]
        return (list(generated or []), final_failed, merged_results)
    except Exception as exc:
        audio_realism.warn(
            "Round-18 two-phase QA fell back to the legacy path "
            f"({type(exc).__name__}: {exc})."
        )
        return _run_tts_speech_qa(generated, stage_dir, synthesize_retry)


def _tts_output_embedding(audio_path: Path) -> np.ndarray | None:
    if not audio_path.is_file():
        return None
    try:
        audio, sample_rate = sf.read(str(audio_path), dtype="float32")
        if audio.ndim == 2:
            audio = np.mean(audio, axis=1)
        if len(audio) < int(sample_rate * 0.4) or float(np.max(np.abs(audio))) < 1e-5:
            return None
        import librosa

        if sample_rate != 16_000:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16_000)
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=16_000,
            n_mfcc=20,
            n_fft=1024,
            hop_length=256,
        )
        embedding = np.concatenate(
            (np.mean(mfcc, axis=1), np.std(mfcc, axis=1))
        ).astype(np.float64)
        norm = float(np.linalg.norm(embedding))
        return embedding / norm if norm > 0 else None
    except Exception:
        return None


def _post_stage6_voice_distinctiveness_check(
    generated: list[dict],
    stage_dir: Path,
) -> list[dict]:
    """Report acoustic similarity without overwriting generated audio.

    Distinct voices are now guaranteed by the episode-level named-voice map.
    The old in-place pitch rewrite could corrupt clean WAVs, so this check is
    diagnostic-only and fully exception-safe.
    """
    collisions = []
    try:
        embeddings: dict[str, list[np.ndarray]] = {}
        for item in generated:
            try:
                speaker_id = str(item.get("speaker_id") or "spk1")
                embedding = _tts_output_embedding(Path(item.get("tts_audio", "")))
                if embedding is not None:
                    embeddings.setdefault(speaker_id, []).append(embedding)
            except Exception:
                continue
        speaker_embeddings = {}
        for speaker_id, values in embeddings.items():
            mean = np.mean(np.stack(values, axis=0), axis=0)
            norm = float(np.linalg.norm(mean))
            speaker_embeddings[speaker_id] = mean / norm if norm > 0 else mean
        speakers = sorted(speaker_embeddings)
        for left_index, left in enumerate(speakers):
            for right in speakers[left_index + 1:]:
                similarity = float(np.dot(speaker_embeddings[left], speaker_embeddings[right]))
                if similarity > 0.85:
                    collisions.append({
                        "speaker_left": left,
                        "speaker_right": right,
                        "cosine_similarity": round(similarity, 4),
                        "action": "reported_only; episode named-voice map is authoritative",
                    })
        write_json(
            stage_dir / "voice_distinctiveness_report.json",
            {
                "threshold": 0.85,
                "speaker_count": len(speaker_embeddings),
                "collisions": collisions,
                "separated_speakers": [],
                "audio_rewrites": 0,
            },
        )
    except Exception as exc:
        audio_realism.warn(f"Voice distinctiveness report skipped: {type(exc).__name__}: {exc}")
    return generated


def _run_or_skip_tts_speech_qa(
    generated: list[dict],
    stage_dir: Path,
    synthesize_retry: Callable[[list[dict], int], list[dict]],
) -> tuple[list[dict], list[dict], dict[int, dict]]:
    if ENABLE_TTS_SPEECH_QA:
        return _run_tts_speech_qa(generated, stage_dir, synthesize_retry)
    return (
        generated,
        [],
        _record_tts_qa_disabled(generated, stage_dir),
    )


def _character_voice_identity(profile: dict) -> tuple[str, str] | None:
    if profile.get("auto_generated_name") is True:
        return None
    confidence = profile.get("confidence")
    if confidence is not None:
        try:
            confidence = float(confidence)
        except (TypeError, ValueError):
            return None
        if not 0.65 <= confidence <= 1.0:
            return None

    raw_name = profile.get("canonical_name") or profile.get("display_name")
    if not isinstance(raw_name, str) or not raw_name.strip():
        return None
    character_name = " ".join(unicodedata.normalize("NFKC", raw_name).split())
    aliases = profile.get("aliases", [])
    for alias, canonical in CHARACTER_ALIAS_MAP.items():
        if (
            isinstance(canonical, str)
            and (
                alias.casefold() == character_name.casefold()
                or isinstance(aliases, list)
                and any(
                    isinstance(value, str) and value.casefold() == alias.casefold()
                    for value in aliases
                )
            )
        ):
            character_name = " ".join(unicodedata.normalize("NFKC", canonical).split())
            break
    normalized_name = character_name.casefold()
    if normalized_name in {"unknown", "unknown character", "n/a", "na", "none"}:
        return None
    if re.fullmatch(r"(?:speaker|spk|character)[\s_-]*\d+", normalized_name):
        return None
    return character_name, normalized_name


def _indic_speak_voice(profile: dict, speaker_id: str) -> str:
    voices = {
        "hi": {"male": "Amit", "female": "Kavya"},
        "ur": {"male": "Zaid", "female": "Saba"},
    }.get(TARGET_LANGUAGE)
    if voices is None:
        raise RuntimeError(f"Indic-Speak does not support target language {TARGET_LANGUAGE!r}.")

    gender = str(profile.get("gender_presentation", "")).casefold()
    if "female" in gender or "woman" in gender:
        return voices["female"]
    if "male" in gender or "man" in gender:
        return voices["male"]

    identity = _character_voice_identity(profile)
    stable_name = identity[1] if identity else speaker_id
    choice = hashlib.sha256(stable_name.encode("utf-8")).digest()[0] % 2
    return tuple(voices.values())[choice]


# Indic-Speak ships a FIXED library of trained speaker names. It has no voice
# cloning and cannot synthesize a new voice from a description: `speaker=` must
# be one of these names, otherwise the model falls back to an averaged, worse
# voice. Diarization only supplies speaker IDs; _indic_speak_voice_cast() links
# each ID to one built-in voice, deterministically and without collisions.
# (name, gender, recorded language) -- published Bodhan AI voice list.
_INDIC_SPEAK_LIBRARY = (
    ("Amit", "male", "hi"), ("Kavya", "female", "hi"), ("Suhani", "female", "hi"),
    ("Prastuti", "female", "as"), ("Ankur", "male", "as"),
    ("Ishita", "female", "bn"), ("Sourav", "male", "bn"),
    ("Gwrbw", "female", "brx"), ("Sansuma", "male", "brx"),
    ("Preeti", "female", "doi"), ("Sham", "male", "doi"),
    ("Dhara", "female", "gu"), ("Parth", "male", "gu"),
    ("Deepika", "female", "kn"), ("Adarsh", "male", "kn"),
    ("Anjali", "female", "kok"), ("Sandeep", "male", "kok"),
    ("Zoon", "female", "ks"), ("Ishfaq", "male", "ks"),
    ("Vaidehi", "female", "mai"), ("Madhukar", "male", "mai"),
    ("Lakshmi", "female", "ml"), ("Kiran", "male", "ml"),
    ("Thoibi", "female", "mni"), ("Chaoba", "male", "mni"),
    ("Anagha", "female", "mr"), ("Chinmay", "male", "mr"),
    ("Srijana", "female", "ne"), ("Sagar", "male", "ne"),
    ("Itishree", "female", "or"), ("Akash", "male", "or"),
    ("Kaur", "female", "pa"), ("Manpreet", "male", "pa"),
    ("Bharati", "female", "sa"), ("Aryaman", "male", "sa"),
    ("Phulmani", "female", "sat"), ("Sibu", "male", "sat"),
    ("Moomal", "female", "sd"), ("Rano", "male", "sd"),
    ("Anitha", "female", "ta"), ("Arun", "male", "ta"),
    ("Sravani", "female", "te"), ("Vamsi", "male", "te"),
    ("Saba", "female", "ur"), ("Zaid", "male", "ur"),
)
_INDIC_SPEAK_VALID_SPEAKERS = frozenset(
    name for name, _gender, _language in _INDIC_SPEAK_LIBRARY
)


def _indic_speak_gender(profile: dict) -> str:
    """Only the gender already produced by diarization/character profiling."""
    for key in ("gender_presentation", "detected_gender"):
        value = str(profile.get(key, "")).strip().casefold()
        if value in {"male", "female"}:
            return value
    return "unknown"


def _indic_speak_cast_key(speaker_id: str, profile: dict) -> tuple[str, str]:
    """Stable identity so the same character keeps the same voice across runs."""
    identity = _character_voice_identity(profile)
    if identity:
        return identity[0], identity[1]
    name = str(profile.get("canonical_name") or "").strip()
    return (name or str(speaker_id)), f"speaker:{speaker_id}"


def _indic_speak_overrides() -> dict[str, str]:
    """Optional user pins: character name / speaker id -> built-in voice name."""
    raw = os.environ.get("AHSAN_CHARACTER_VOICE_OVERRIDES", "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except (TypeError, ValueError):
        print(
            "WARNING: AHSAN_CHARACTER_VOICE_OVERRIDES is not valid JSON; ignoring it.",
            flush=True,
        )
        return {}
    if not isinstance(parsed, dict):
        return {}
    overrides = {}
    for key, value in parsed.items():
        if not isinstance(key, str) or not isinstance(value, str):
            continue
        voice = value.strip()
        if voice not in _INDIC_SPEAK_VALID_SPEAKERS:
            print(
                f"WARNING: Voice override {key!r}={value!r} is not an "
                "Indic-Speak library voice; ignoring it.",
                flush=True,
            )
            continue
        overrides[key.strip().casefold()] = voice
    return overrides


def _indic_speak_speaker(profile: dict, profile_id: str) -> str:
    """Fallback used when the full cast is unavailable."""
    gender = _indic_speak_gender(profile)
    pool = [
        name for name, voice_gender, _language in _INDIC_SPEAK_LIBRARY
        if gender == "unknown" or voice_gender == gender
    ]
    index = int.from_bytes(
        hashlib.sha256(str(profile_id).encode("utf-8")).digest()[:4], "big"
    ) % len(pool)
    return pool[index]


def _indic_speak_voice_cast(
    speaker_ids: set[str],
    profiles: dict[str, dict],
) -> dict[str, dict]:
    """Link each diarized speaker to one built-in Indic-Speak voice.

    No reference audio, no cloning, no generated voices. Rules, in order:
      1. explicit user pins are reserved first;
      2. gender-matched library voices (from the existing character profile);
      3. unused voices before reused ones, so characters stay distinct;
      4. target-language-native voices before other library voices;
      5. a stable hash of the character identity breaks remaining ties.
    """
    overrides = _indic_speak_overrides()
    target = str(TARGET_LANGUAGE).strip().lower()
    entries = []
    for speaker_id in sorted(speaker_ids, key=str):
        profile = profiles.get(speaker_id, {})
        character_name, stable_key = _indic_speak_cast_key(speaker_id, profile)
        entries.append({
            "speaker_id": speaker_id,
            "character_name": character_name,
            "stable_key": stable_key,
            "gender": _indic_speak_gender(profile),
        })
    # Named/persistent characters are cast first; generated speaker IDs follow.
    entries.sort(key=lambda entry: (
        entry["stable_key"].startswith("speaker:"),
        entry["stable_key"],
        str(entry["speaker_id"]),
    ))

    used: dict[str, int] = {}
    for entry in entries:
        keys = (entry["character_name"].casefold(), str(entry["speaker_id"]).casefold())
        pinned = next((overrides[key] for key in keys if key in overrides), None)
        if pinned:
            entry["pinned"] = pinned
            used[pinned] = used.get(pinned, 0) + 1

    cast: dict[str, dict] = {}
    for entry in entries:
        stable_key = entry["stable_key"]
        gender = entry["gender"]

        def rank(voice: tuple[str, str, str]) -> tuple:
            name, voice_gender, language = voice
            jitter = int.from_bytes(
                hashlib.sha256(f"{stable_key}\0{name}".encode("utf-8")).digest()[:4],
                "big",
            )
            return (
                0 if gender == "unknown" or voice_gender == gender else 1,
                used.get(name, 0),
                0 if language == target else 1,
                jitter,
                name,
            )

        pool = [
            voice for voice in _INDIC_SPEAK_LIBRARY
            if gender == "unknown" or voice[1] == gender
        ] or list(_INDIC_SPEAK_LIBRARY)
        if entry.get("pinned"):
            voice_name = entry["pinned"]
            reason = "manual override"
        else:
            voice = min(pool, key=rank)
            voice_name = voice[0]
            before = used.get(voice_name, 0)
            used[voice_name] = before + 1
            reason = (
                f"gender={gender}, "
                f"{'native' if voice[2] == target else 'library'}, "
                f"{'unique' if before == 0 else 'shared'}"
            )
        cast[entry["speaker_id"]] = {
            "speaker": voice_name,
            "character_name": entry["character_name"],
            "gender": gender,
            "stable_key": stable_key,
            "reason": reason,
        }
    return cast


def _export_tts_preview(items: list[dict]) -> Path | None:
    """Copy RAW generated TTS clips (before alignment/stretch/mix) into the
    Kaggle working directory so voice quality can be judged by ear.

    This is diagnostics only: any failure is warned about and never aborts
    the dubbing run.
    """
    preview_dir = Path(
        os.environ.get("AHSAN_TTS_PREVIEW_DIR", "")
        or (OUTPUT_ROOT / "tts_preview")
    )
    preview_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    combined = []
    gap = np.zeros(int(round(TTS_SAMPLE_RATE * 0.35)), dtype=np.float32)
    for item in items:
        source = Path(str(item.get("tts_audio", "")))
        if not source.is_file():
            continue
        destination = preview_dir / f"line_{int(item['index']):06d}.wav"
        shutil.copy2(source, destination)
        entry = {
            "subtitle_index": item.get("index"),
            "file": destination.name,
            "speaker_id": item.get("speaker_id"),
            "character_name": item.get("character_name", ""),
            "voice": item.get("tts_speaker", ""),
            "backend": item.get("tts_backend_used", TTS_BACKEND),
            "text": str(item.get("translation") or item.get("text") or ""),
            "qa_status": item.get("tts_qa_status", ""),
            "character_error_rate": item.get("tts_qa_character_error_rate"),
            "audio_diagnostics": item.get("tts_audio_diagnostics", {}),
        }
        try:
            clip, clip_rate = sf.read(str(destination), dtype="float32", always_2d=True)
            entry["duration_seconds"] = round(len(clip) / clip_rate, 3)
            if clip_rate == TTS_SAMPLE_RATE and len(combined) < 40:
                combined.append(clip.mean(axis=1))
                combined.append(gap)
        except Exception:
            pass
        manifest.append(entry)
    if not manifest:
        return preview_dir
    write_json(preview_dir / "manifest.json", manifest)
    if combined:
        try:
            sf.write(
                str(preview_dir / "listen_all.wav"),
                np.concatenate(combined),
                TTS_SAMPLE_RATE,
                subtype="PCM_16",
            )
        except Exception as exc:
            print(f"WARNING: Could not build TTS preview reel: {exc}", flush=True)
    (preview_dir / "README.txt").write_text(
        "RAW generated TTS clips -- copied straight from stage 6, BEFORE time\n"
        "stretching, acoustic matching, ducking or final mixing.\n\n"
        "Listen here first to judge whether the TTS engine itself sounds good.\n"
        "  listen_all.wav  : first 40 lines joined with short gaps\n"
        "  line_XXXXXX.wav : one raw clip per subtitle\n"
        "  manifest.json   : character, built-in voice, Hindi text, QA CER\n\n"
        "If these sound clean but the final video sounds robotic, the problem\n"
        "is downstream (stage 7 alignment / stage 8 / stage 9 mix).\n",
        encoding="utf-8",
    )
    print(
        f"TTS PREVIEW: {len(manifest)} raw clips saved to {preview_dir} "
        "(listen to listen_all.wav to judge voice quality).",
        flush=True,
    )
    return preview_dir


def _validate_voice_assignments(
    assignments: dict[str, dict],
    voice_cloning: bool,
) -> None:
    """Non-breaking collision/assignment validation with safe defaults."""
    try:
        if not isinstance(assignments, dict):
            return
        if len(assignments) > MAX_CHARACTER_VOICES:
            audio_realism.warn(
                f"TTS received {len(assignments)} speakers, exceeding the "
                f"configured limit {MAX_CHARACTER_VOICES}; using deterministic "
                "named-voice reuse for overflow."
            )
        if voice_cloning:
            audio_realism.warn(
                "Source-actor cloning active: collisions keep the named-voice "
                "fallback for affected speakers."
            )
        identities_by_voice: dict[str, set[str]] = {}
        for speaker_id, raw_assignment in assignments.items():
            assignment = raw_assignment if isinstance(raw_assignment, dict) else {}
            voice = assignment.get("tts_voice")
            if not isinstance(voice, str) or not voice:
                voice = "Ahana"
                assignment["tts_voice"] = voice
                audio_realism.bump("voice_assignment_fallbacks")
            identity = assignment.get("profile_id")
            if not isinstance(identity, str) or not identity:
                identity = f"speaker:{speaker_id}"
                assignment["profile_id"] = identity
            assignments[speaker_id] = assignment
            identities_by_voice.setdefault(voice, set()).add(identity)
        duplicates = {
            voice: sorted(identities)
            for voice, identities in identities_by_voice.items()
            if len(identities) > 1
        }
        if duplicates:
            audio_realism.bump("voice_collisions", len(duplicates))
            audio_realism.warn(
                "Distinct legacy characters share a built-in voice; continuing "
                f"with logged collisions: {duplicates}"
            )
    except Exception as exc:
        audio_realism.warn(f"Voice assignment validation skipped: {type(exc).__name__}: {exc}")


def _bind_cloned_voice_profiles(
    references: dict[str, dict],
    profiles: dict[str, dict],
    speaker_ids: set[str],
    stage_dir: Path,
    run_id: str,
) -> tuple[dict[str, dict], dict[str, dict[str, str | bool]]]:
    references, library = bind_voice_references(profiles, references, run_id)
    save_voice_library(library)
    assignments: dict[str, dict[str, str | bool]] = {}
    for speaker_id in sorted(speaker_ids):
        profile = profiles[speaker_id]
        profile_id = profile["voice_identity"]
        assignments[speaker_id] = {
            "character_name": profile.get("canonical_name", ""),
            "profile_id": profile_id,
            "persistent": not profile_id.startswith("episode_"),
        }
    write_json(stage_dir / "character_voice_assignments.json", assignments)
    return references, assignments



def _local_tts_clone_supported() -> bool:
    """Quality-gated cloning gate: references flow when VOICE_CLONING=True."""
    return bool(VOICE_CLONING)


def _local_tts_reference(
    item: dict,
    references: dict[str, dict] | None,
    stage_dir: Path,
) -> dict | None:
    """Return the Stage 3/5 reference for this item's speaker, if present."""
    try:
        if not VOICE_CLONING or not references:
            return None
        speaker_id = str(item.get("speaker_id") or "spk1")
        reference = references.get(speaker_id)
        if not isinstance(reference, dict):
            return None
        if reference.get("instruct_only") is True:
            return None
        return reference
    except Exception:
        return None
    finally:
        del stage_dir


def _recover_translation_text(value) -> str:
    """Recover clean text if a cleanup (text, report) tuple leaked in.

    A Stage-5 batch-path bug once stored the cleanup tuple itself as the
    translation; it reaches Stage 6 as a tuple/list, a JSON list
    [text, report], or a repr string "('text', {...})". Extract element 0
    in every shape; plain strings pass through unchanged. Never raises.
    """
    try:
        if isinstance(value, str):
            _stripped = value.strip()
            if _stripped.startswith(("('", '("', "['", '["')):
                try:
                    import ast as _ast

                    _parsed = _ast.literal_eval(_stripped)
                    if (
                        isinstance(_parsed, (tuple, list))
                        and _parsed
                        and isinstance(_parsed[0], str)
                    ):
                        return _parsed[0]
                except Exception:
                    pass
            return value
        if isinstance(value, (tuple, list)) and value:
            return _recover_translation_text(value[0])
    except Exception:
        pass
    return value if isinstance(value, str) else ""


def _sanitize_tts_item_texts(items) -> dict:
    """Auto-repair corrupted translation payloads on dialogue items.

    A leaked cleanup (text, report) pair can reach Stage 6 as a tuple, a
    JSON list [text, report], or a repr string. Rewriting item fields in
    place (before worker partitioning) ensures worker manifests, speech-QA
    expected-text, and downstream stages all see the clean string. Items
    whose text is actually repaired also lose stale silent/QA failure
    markers so the QA retry loop re-synthesizes them instead of skipping
    them as unresolved_silent. Plain strings are untouched. Never raises.
    """
    repaired_indices: list = []
    try:
        for item in items or []:
            if not isinstance(item, dict):
                continue
            changed = False
            for field in ("translation", "tts_text", "text"):
                if field not in item:
                    continue
                original = item.get(field)
                recovered = _recover_translation_text(original)
                if recovered != original:
                    item[field] = recovered
                    changed = True
            if changed:
                for stale_key in (
                    "maya2_text_prepared",
                    "maya2_translation_raw",
                    "maya2_text_pre_sanitize",
                    "maya2_text_raw",
                    "tts_silence_retry_attempts",
                ):
                    item.pop(stale_key, None)
                if str(item.get("translation") or "").strip():
                    if item.get("tts_silence_status") == "unresolved_silent":
                        item.pop("tts_silence_status", None)
                    if item.get("tts_generation_status") == "untranslated_silence":
                        item.pop("tts_generation_status", None)
                repaired_indices.append(item.get("index"))
    except Exception:
        pass
    return {
        "repaired_count": len(repaired_indices),
        "repaired_subtitles": [
            int(i) + 1 for i in repaired_indices if isinstance(i, int)
        ],
    }


def _local_tts_silence_samples(item: dict) -> np.ndarray:
    """Return a finite bounded mono silence buffer for one subtitle slot."""
    try:
        duration = float(item.get("end", 0.0)) - float(item.get("start", 0.0))
        if not math.isfinite(duration):
            duration = 0.5
        duration = float(np.clip(duration, 0.1, _MAX_TTS_LINE_SECONDS))
    except Exception:
        duration = 0.5
    return np.zeros(max(1, int(round(duration * TTS_SAMPLE_RATE))), dtype=np.float32)


def _safe_mono_samples(samples: object, fallback_seconds: float = 0.5) -> np.ndarray:
    try:
        audio = np.nan_to_num(
            np.asarray(samples, dtype=np.float32).reshape(-1),
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    except Exception:
        audio = np.zeros(max(1, int(fallback_seconds * TTS_SAMPLE_RATE)), dtype=np.float32)
    if audio.size == 0:
        audio = np.zeros(max(1, int(fallback_seconds * TTS_SAMPLE_RATE)), dtype=np.float32)
    try:
        limited, status = soft_limit_audio(
            audio,
            ceiling=_TTS_PEAK_CEILING,
            knee=_TTS_LIMIT_KNEE,
            label="stage6_safe_mono",
        )
        audio = np.asarray(limited, dtype=np.float32).reshape(-1)
        if status.get("applied"):
            audio_realism.bump("peak_limited_clips")
        if str(status.get("reason", "")).startswith("limiter_exception"):
            audio_realism.bump("peak_limit_fallbacks")
    except Exception as exc:
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak > _TTS_PEAK_CEILING:
            audio = audio * (_TTS_PEAK_CEILING / peak)
        audio_realism.warn(
            f"Stage 6 soft limiter unavailable; hard-scaled finite audio: "
            f"{type(exc).__name__}: {exc}"
        )
    return np.ascontiguousarray(
        np.nan_to_num(audio, copy=False, nan=0.0, posinf=0.0, neginf=0.0),
        dtype=np.float32,
    )


def _wav_is_clean(path: object, expected_rate: int = TTS_SAMPLE_RATE) -> bool:
    """A retry WAV must exist and be finite, non-silent, and rate-correct."""
    try:
        import soundfile as sf

        wav_path = Path(str(path))
        if not wav_path.is_file() or wav_path.stat().st_size <= 1024:
            return False
        samples, sample_rate = sf.read(str(wav_path), dtype="float32", always_2d=True)
        if int(sample_rate) != int(expected_rate) or samples.size == 0:
            return False
        samples = np.nan_to_num(samples, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        peak = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(np.square(samples, dtype=np.float64))))
        return np.isfinite(samples).all() and peak >= 1e-5 and rms >= 1e-7
    except Exception:
        return False


def _retry_audio_is_usable(item: dict) -> bool:
    return _wav_is_clean(item.get("tts_audio", ""), TTS_SAMPLE_RATE)


# ---------------------------------------------------------------------------
# Audio-quality / tremor hardening (bounded, non-destructive).
#
# The biggest "rough" sources inside one spoken line are chunk-to-chunk
# discontinuities: per-chunk generation, independent trimming and hard silence
# gaps. The helpers below equalize chunk levels, crossfade tiny seams and apply
# a bounded line-level level match so one chunk cannot sit far above the rest.
# All of them are exception-safe and deterministic.
# ---------------------------------------------------------------------------
_QUALITY_CHUNK_RMS_TARGET = 0.045  # raised from 0.025: dialogue sat below the -24 dBFS compressor threshold and starved loudness headroom
_QUALITY_CHUNK_MAX_GAIN = 6.0
_QUALITY_CHUNK_MIN_GAIN = 0.5
_QUALITY_CROSSFADE_MS = 12.0


def _quality_chunk_rms(samples: object) -> float:
    try:
        audio = np.asarray(samples, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
    except Exception:
        return 0.0


def _level_match_chunks(
    chunks: list[np.ndarray],
    target_rms: float | None = None,
    max_gain: float = _QUALITY_CHUNK_MAX_GAIN,
    min_gain: float = _QUALITY_CHUNK_MIN_GAIN,
) -> list[np.ndarray]:
    """Equalize chunk RMS to the median chunk level (bounded, never raises)."""
    try:
        arrays = [
            np.nan_to_num(
                np.asarray(chunk, dtype=np.float32).reshape(-1),
                copy=False, nan=0.0, posinf=0.0, neginf=0.0,
            )
            for chunk in chunks
        ]
        arrays = [chunk for chunk in arrays if chunk.size >= 16]
        if not arrays:
            return []
        rmses = np.array([_quality_chunk_rms(chunk) for chunk in arrays], dtype=np.float64)
        non_silent = rmses[rmses > 1e-6]
        if non_silent.size == 0:
            return arrays
        shared = float(np.median(non_silent))
        if target_rms is not None:
            shared = float(np.clip(target_rms, 0.008, 0.08))
        matched = []
        for chunk in arrays:
            chunk_rms = _quality_chunk_rms(chunk)
            if chunk_rms <= 1e-6:
                matched.append(chunk)
                continue
            gain = float(np.clip(shared / chunk_rms, min_gain, max_gain))
            if abs(gain - 1.0) >= 0.02:
                chunk = (chunk * gain).astype(np.float32)
            matched.append(chunk)
        return matched
    except Exception:
        return [np.asarray(chunk, dtype=np.float32).reshape(-1) for chunk in chunks]


def _stitch_chunks_with_crossfade(
    chunks: list[np.ndarray],
    pause_ms_list: list[float] | None = None,
    sample_rate: int = TTS_SAMPLE_RATE,
    fade_ms: float = _QUALITY_CROSSFADE_MS,
) -> np.ndarray:
    """Concatenate chunks, blending tiny seams with a raised-cosine crossfade.

    Natural pauses (>= 2*fade) are kept as silence; tiny seams are
    overlap-crossfaded so the boundary cannot produce a hard step.
    """
    try:
        arrays = [
            np.nan_to_num(
                np.asarray(chunk, dtype=np.float32).reshape(-1),
                copy=False, nan=0.0, posinf=0.0, neginf=0.0,
            )
            for chunk in chunks
        ]
        arrays = [chunk for chunk in arrays if chunk.size >= 16]
        if not arrays:
            return np.zeros(0, dtype=np.float32)
        sr = max(1, int(sample_rate))
        fade_samples = max(1, int(round(sr * fade_ms / 1000.0)))
        out = np.ascontiguousarray(arrays[0], dtype=np.float32)
        pauses = pause_ms_list or []
        for chunk_index, chunk in enumerate(arrays[1:], start=1):
            pause_ms = float(pauses[chunk_index - 1]) if chunk_index - 1 < len(pauses) else 0.0
            pause_samples = max(0, int(round(sr * pause_ms / 1000.0)))
            if pause_samples <= 2 * fade_samples:
                # contiguous (or micro-silence) clause seam: overlap-crossfade
                overlap = min(fade_samples, len(out) // 2, len(chunk) // 2)
                if overlap >= 2:
                    weights = 0.5 + 0.5 * np.cos(np.linspace(0.0, np.pi, overlap, dtype=np.float32))
                    tail = out[-overlap:]
                    head = chunk[:overlap]
                    merged = tail * weights + head * (1.0 - weights)
                    out = np.concatenate([out[:-overlap], merged, chunk[overlap:]])
                else:
                    out = np.concatenate([out, chunk])
            else:
                out = np.concatenate([out, np.zeros(pause_samples, dtype=np.float32), chunk])
        return out
    except Exception:
        return np.zeros(0, dtype=np.float32)


def _level_match_audio(
    samples: object,
    target_rms: float = _QUALITY_CHUNK_RMS_TARGET,
    max_gain: float = _QUALITY_CHUNK_MAX_GAIN,
    min_gain: float = _QUALITY_CHUNK_MIN_GAIN,
) -> np.ndarray:
    """Bounded RMS level match for one full line (never raises)."""
    try:
        audio = np.nan_to_num(
            np.asarray(samples, dtype=np.float32).reshape(-1),
            copy=False, nan=0.0, posinf=0.0, neginf=0.0,
        )
        if audio.size == 0:
            return audio
        rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        if not math.isfinite(rms) or rms < 1e-6:
            return audio
        gain = float(np.clip(target_rms / rms, min_gain, max_gain))
        if abs(gain - 1.0) < 0.02:
            return audio
        return np.nan_to_num((audio * gain).astype(np.float32), copy=False,
                             nan=0.0, posinf=0.0, neginf=0.0)
    except Exception:
        return np.asarray(samples, dtype=np.float32).reshape(-1)


def _retry_audio_is_usable(item: dict) -> bool:
    return _wav_is_clean(item.get("tts_audio", ""), TTS_SAMPLE_RATE)



_STAGE6_SAMPLE_LOG_LIMIT = 5
_STAGE6_SAMPLE_COUNT = 0


def _sample_logging_enabled() -> bool:
    try:
        smoke = (
            os.environ.get("AHSAN_TTS_DRY_RUN", "0").strip().lower() in {"1", "true", "yes", "on"}
            or os.environ.get("AHSAN_RUN_MODE", "0").strip() == "3"
        )
        debug = os.environ.get("AHSAN_DEBUG", "").strip().lower() in {"1", "true", "yes", "on", "debug"}
        return smoke or debug
    except Exception:
        return False


def _log_stage6_sample(index, voice, raw_text, prepared_text, before_metrics, after_metrics,
                       raw_seconds, final_seconds, cadence_rate, generation_attempt):
    global _STAGE6_SAMPLE_COUNT
    try:
        if not _sample_logging_enabled():
            return
        if _STAGE6_SAMPLE_COUNT >= _STAGE6_SAMPLE_LOG_LIMIT:
            return
        _STAGE6_SAMPLE_COUNT += 1
        raw_metrics = before_metrics if isinstance(before_metrics, dict) else {}
        after_metrics_safe = after_metrics if isinstance(after_metrics, dict) else {}
        print(
            f"Stage 6 sample {index + 1}: voice={voice} "
            f"raw={str(raw_text)[:180]!r} -> prepared={str(prepared_text)[:180]!r} "
            f"| raw={float(raw_seconds or 0.0):.2f}s peak={raw_metrics.get('peak', 'n/a')} "
            f"rms={raw_metrics.get('rms', 'n/a')} -> processed={float(final_seconds or 0.0):.2f}s "
            f"peak={after_metrics_safe.get('peak', 'n/a')} rms={after_metrics_safe.get('rms', 'n/a')} "
            f"| cadence={cadence_rate} attempt={generation_attempt}",
            flush=True,
        )
    except Exception:
        pass


def _synthesize_unified_batch(
    items: list[dict],
    references: dict[str, dict],
    profiles: dict[str, dict],
    output_dir: Path,
    stage_dir: Path,
    generation_attempt: int,
) -> list[dict]:
    """Synthesize one batch with exactly one selected local provider."""
    from local_tts_providers import (
        LocalTTSConfig,
        build_tts_style_context,
        create_provider,
        has_speakable_text,
        maya2_voice_for_speaker,
        maya2_text_safety,
        prepare_maya2_dialogue_text,
        release_cuda_memory,
        resample_audio,
        write_pcm_wav,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    if not items:
        return []
    config = LocalTTSConfig.from_env()
    try:
        smoke_or_dry_run = (
            os.environ.get("AHSAN_TTS_DRY_RUN", "0").strip().lower()
            in {"1", "true", "yes", "on"}
            or os.environ.get("AHSAN_RUN_MODE", "0").strip() == "3"
        )
        audio_realism.configure(
            stage_dir.parent,
            run_id=os.environ.get("AHSAN_RUN_ID", stage_dir.parent.name),
            language=config.language,
            default_voice=config.maya2_voice,
        )
        audio_realism.configure_run(
            provider=config.provider,
            tts_provider=config.provider,
            voice_cloning=False,
            normalize_text=config.maya2_normalize_text,
            sanitize_dialogue=config.maya2_sanitize_dialogue,
            save_raw_output=config.maya2_save_raw_output,
            max_stretch=MAX_TTS_STRETCH,
            min_stretch=MIN_TTS_STRETCH,
            target_loudness_lufs=FINAL_LOUDNESS,
            smoke_or_dry_run=smoke_or_dry_run,
        )
        os.environ["AHSAN_VOICE_CLONING"] = "0"
        os.environ["AHSAN_TTS_USES_VOICE_CLONING"] = "0"
        os.environ["AHSAN_SOURCE_VOCALS_WAV"] = ""
        os.environ["AHSAN_TTS_REFERENCE_LANGUAGE"] = ""
    except Exception as exc:
        audio_realism.warn(f"Stage 6 diagnostics configuration skipped: {type(exc).__name__}: {exc}")
    print(
        f"Stage 6 local TTS: provider={config.provider}, model={config.model_id}, "
        f"language={config.language}, device={config.device}, "
        f"segments={len(items)}, attempt={generation_attempt}.",
        flush=True,
    )
    release_cuda_memory(f"before {config.provider} load")
    provider = None
    generated: list[dict] = []
    try:
        provider = create_provider(config)
        for source_item in tqdm(
            items,
            desc=f"{config.provider} synthesizing {config.model_id}",
            unit="line",
            position=1,
            leave=False,
            dynamic_ncols=True,
        ):
            try:
                item = dict(source_item) if isinstance(source_item, dict) else {}
                for stale_key in (
                    "maya2_raw_audio_chunks", "maya2_generation_info",
                    "maya2_chunk_text_raw", "maya2_chunk_text_prepared",
                    "tts_generation_error", "tts_generation_status",
                    "tts_silence_status", "tts_audio", "tts_retry_rate",
                    "source_cadence_tts_rate", "post_stage6_pitch_separation",
                ):
                    item.pop(stale_key, None)
                try:
                    index = int(item.get("index", 0))
                except Exception:
                    index = 0
                speaker_id = str(item.get("speaker_id") or "spk1").strip() or "spk1"
                profile = profiles.get(speaker_id, {}) if isinstance(profiles, dict) else {}
                profile = profile if isinstance(profile, dict) else {}
                item["speaker_id"] = speaker_id
                item["character_profile"] = profile
                try:
                    _style_context = build_tts_style_context(item, profile)
                    item["tts_style_directive"] = _style_context.get("directive", "")
                    item["tts_style_context"] = _style_context
                except Exception:
                    pass
                item["tts_seed"] = _resolve_character_seed(speaker_id, profile, item)
                item["pitch_shift_semitones"] = _finite_pitch_shift(
                    profile.get("pitch_shift_semitones")
                )
                translated = _recover_translation_text(item.get("translation"))
                item["translation"] = translated
                item["maya2_translation_raw"] = translated
                try:
                    # Full target-language text normalization (digits/currency/
                    # abbreviations/whitespace/prosody-markup stripping).
                    # Falls back to the numeric-only path when the option is off
                    # or the richer normalizer is unavailable.
                    if bool(getattr(config, "TEXT_NORMALIZE_ABBREV", True)):
                        try:
                            from text_normalizer import normalize_target_text as _normalize_text  # type: ignore

                            text = (_normalize_text(translated, config.language) or "").strip()
                        except Exception:
                            text = _normalize_numbers_for_tts(translated, config.language).strip()
                    else:
                        text = _normalize_numbers_for_tts(translated, config.language).strip()
                except Exception as exc:
                    audio_realism.bump("text_fallbacks")
                    text = translated.strip()
                    audio_realism.warn(f"Line {index + 1} number normalization skipped: {type(exc).__name__}: {exc}")
                raw_pre_sanitize = text
                text_safety = {}
                if config.provider == "maya2":
                    try:
                        text_safety = maya2_text_safety(translated, config.language)
                    except Exception as exc:
                        text_safety = {"safe": False, "reason": f"text_safety_exception:{type(exc).__name__}"}
                    if not text_safety.get("safe", False):
                        text = ""
                        item["maya2_text_safety"] = text_safety
                        audio_realism.bump("text_fallbacks")
                        audio_realism.warn(
                            f"Line {index + 1} has unsafe/mixed text ({text_safety.get('reason')}); "
                            "writing timed silence and preserving the raw translation."
                        )
                    else:
                        try:
                            text = prepare_maya2_dialogue_text(
                                text, config.maya2_sanitize_dialogue, config.language
                            )
                        except Exception as exc:
                            audio_realism.bump("text_fallbacks")
                            audio_realism.warn(f"Line {index + 1} sanitizer skipped: {type(exc).__name__}: {exc}")
                            text = raw_pre_sanitize
                    item["maya2_text_raw"] = raw_pre_sanitize
                    item["maya2_text_pre_sanitize"] = raw_pre_sanitize
                    item["maya2_text_prepared"] = text
                    item["maya2_text_safety"] = text_safety
                item["tts_text"] = text
                wav_path = output_dir / f"line_{index:06d}.wav"
                reference = None
                item["voice_cloning"] = False
                selected_voice = ""
                if config.provider == "maya2":
                    # Honor the pre-Stage-6 locked voice (frozen episode locks +
                    # explicit overrides propagated through the dialogue item).
                    # Stage 4 / audio_realism re-derivation is only a fallback for
                    # legacy runs that never went through frozen locking.
                    locked_voice = str(item.get("locked_voice") or "").strip()
                    default_voice = (
                        locked_voice
                        or str(profile.get("maya2_voice") or item.get("maya2_voice") or config.maya2_voice or "")
                    )
                    if locked_voice and locked_voice in set(audio_realism.supported_voices(config.language)):
                        item["maya2_voice"] = locked_voice
                        item["locked_voice"] = locked_voice
                        item["locked_voice_source"] = str(item.get("locked_voice_source") or "frozen_episode_lock")
                        selected_voice = locked_voice
                    else:
                        selected_voice = audio_realism.voice_for_speaker(
                            speaker_id,
                            profile,
                            overrides=config.maya2_voice_overrides,
                            default_voice=default_voice,
                            language=config.language,
                            auto_cast=config.maya2_auto_voice_cast,
                        )
                        item["maya2_voice"] = selected_voice
                    item["local_tts_voice"] = f"maya2:{selected_voice}"
                    item["tts_voice"] = f"maya2:{selected_voice}"
                    audio_realism.record(
                        index,
                        speaker_id=speaker_id,
                        voice_name=selected_voice,
                        raw_text=translated,
                        prepared_text=text,
                        sanitizer_changed=(translated != text),
                        text_safety=text_safety,
                        voice_cloning=False,
                    )
                generation_error = None
                raw_model_seconds = 0.0
                if not has_speakable_text(text):
                    item["tts_generation_status"] = "untranslated_silence"
                    item["tts_silence_status"] = "expected_silence"
                    samples = _local_tts_silence_samples(item)
                    audio_realism.bump("silent_or_nonfinite_clips")
                    print(
                        f"WARNING: Subtitle {index + 1} has no speakable translation; "
                        "writing a timed silent line.",
                        flush=True,
                    )
                else:
                    try:
                        text_chunks = split_translation_for_tts(text)
                    except Exception as exc:
                        audio_realism.bump("text_fallbacks")
                        text_chunks = [text]
                        audio_realism.warn(f"Line {index + 1} chunking skipped: {type(exc).__name__}: {exc}")
                    if not text_chunks:
                        text_chunks = [text]
                    chunk_samples: list[np.ndarray] = []
                    chunk_pause_ms: list[float] = []
                    for chunk_index, chunk in enumerate(text_chunks):
                        chunk_item = dict(item)
                        for stale_key in (
                            "maya2_chunk_text_raw", "maya2_chunk_text_prepared",
                            "maya2_generation_info", "local_tts_voice",
                        ):
                            chunk_item.pop(stale_key, None)
                        chunk_item["maya2_text_raw"] = chunk
                        chunk_item["index"] = index
                        try:
                            raw_samples, native_rate = provider.synthesize(
                                chunk,
                                chunk_item,
                                attempt=generation_attempt,
                            )
                            native_rate = max(1, int(native_rate))
                            raw_samples = _safe_mono_samples(raw_samples)
                            raw_model_seconds += len(raw_samples) / native_rate
                            if config.provider == "maya2" and config.maya2_save_raw_output:
                                raw_model_dir = output_dir / "raw_model"
                                raw_model_dir.mkdir(parents=True, exist_ok=True)
                                raw_model_path = (
                                    raw_model_dir
                                    / f"line_{index:06d}_chunk_{chunk_index:02d}.wav"
                                )
                                write_pcm_wav(raw_model_path, raw_samples, native_rate)
                                item.setdefault("maya2_raw_audio_chunks", []).append(
                                    str(raw_model_path)
                                )
                            if native_rate != TTS_SAMPLE_RATE:
                                native_dir = output_dir / "native_rate"
                                native_dir.mkdir(parents=True, exist_ok=True)
                                native_path = (
                                    native_dir
                                    / f"line_{index:06d}_chunk_{chunk_index:02d}_{native_rate}.wav"
                                )
                                write_pcm_wav(native_path, raw_samples, native_rate)
                            chunk_audio = resample_audio(raw_samples, native_rate, TTS_SAMPLE_RATE)
                            chunk_audio = _safe_mono_samples(
                                _trim_and_fade_tts(
                                    chunk_audio,
                                    TTS_SAMPLE_RATE,
                                    label=f"line_{index}_chunk_{chunk_index}",
                                )
                            )
                            chunk_samples.append(chunk_audio)
                            for diagnostic_key in (
                                "maya2_chunk_text_raw", "maya2_chunk_text_prepared",
                                "maya2_generation_info", "maya2_voice",
                                "local_tts_voice",
                            ):
                                if diagnostic_key in chunk_item:
                                    item[diagnostic_key] = chunk_item[diagnostic_key]
                            if chunk_index < len(text_chunks) - 1:
                                pause_ms = (
                                    max(TTS_CHUNK_PAUSE_MS, 280)
                                    if str(chunk).rstrip().endswith(("...", "…"))
                                    else TTS_CHUNK_PAUSE_MS
                                )
                                chunk_pause_ms.append(pause_ms)
                                raw_model_seconds += pause_ms / 1000.0
                        except Exception as exc:
                            generation_error = exc
                            item["tts_generation_status"] = "unresolved_silent"
                            item["tts_silence_status"] = "unresolved_silent"
                            item["tts_generation_error"] = f"{type(exc).__name__}: {exc}"
                            audio_realism.bump("tts_fallbacks")
                            audio_realism.warn(
                                f"{config.provider} failed for subtitle {index + 1} "
                                f"({type(exc).__name__}: {exc}); writing timed silence."
                            )
                            break
                    if generation_error is not None or not chunk_samples:
                        samples = _local_tts_silence_samples(item)
                    else:
                        chunk_samples = _level_match_chunks(chunk_samples)
                        samples = _safe_mono_samples(
                            _stitch_chunks_with_crossfade(
                                chunk_samples,
                                chunk_pause_ms,
                                TTS_SAMPLE_RATE,
                            )
                        )
                        samples = _level_match_audio(samples)
                        cadence_rate = (
                            1.0 if _MAYA2_DIRECT_ONLY else _source_cadence_tts_rate(item, profile)
                        )
                        if not _MAYA2_DIRECT_ONLY:
                            samples = _apply_cadence_tts_rate(samples, TTS_SAMPLE_RATE, cadence_rate)
                        item["source_cadence_tts_rate"] = round(cadence_rate, 4)
                        _pitch_ok = True
                        try:
                            _pitch_ok = config.provider != "maya2" or bool(
                                getattr(config, "maya2_enable_pitch_shift", False)
                            )
                        except Exception:
                            _pitch_ok = True
                        if _pitch_ok:
                            samples = _apply_voice_pitch_shift(
                                samples,
                                TTS_SAMPLE_RATE,
                                _finite_pitch_shift(item.get("pitch_shift_semitones")),
                            )
                        else:
                            item["maya2_pitch_shift_skipped"] = True
                        # Duration fit (additive): speed overlong lines
                        # toward the source slot here (Rubber Band via the
                        # guarded stretcher) so Stage 7 only micro-adjusts
                        # instead of capping every line at 1.18x and
                        # truncating tails on the overrun ladder.
                        try:
                            _slot_fit_sec = float(item.get("end", 0.0)) - float(item.get("start", 0.0))
                        except Exception:
                            _slot_fit_sec = 0.0
                        _dur_fit_sec = len(samples) / TTS_SAMPLE_RATE if TTS_SAMPLE_RATE else 0.0
                        if (
                            not _MAYA2_DIRECT_ONLY
                            and _slot_fit_sec > 0.25
                            and _dur_fit_sec > _slot_fit_sec * 1.08
                        ):
                            _fit_rate = float(min(_dur_fit_sec / (_slot_fit_sec * 1.02), 1.40))
                            if _fit_rate > 1.01:
                                samples = _apply_cadence_tts_rate(
                                    samples, TTS_SAMPLE_RATE, _fit_rate, max_rate=1.45
                                )
                                item["duration_fit_rate"] = round(_fit_rate, 4)
                        if generation_attempt > 0:
                            samples = _slow_tts_retry(samples, rate=0.98)
                            item["tts_retry_rate"] = 0.98
                            audio_realism.bump("tts_retries")
                _before_metrics = _stage6_audio_metrics(samples)
                samples = _safe_mono_samples(
                    _trim_and_fade_tts(
                        samples,
                        TTS_SAMPLE_RATE,
                        label=f"line_{index}",
                    )
                )
                _after_metrics = _stage6_audio_metrics(samples)
                write_pcm_wav(wav_path, samples, TTS_SAMPLE_RATE)
                item["tts_audio"] = str(wav_path)
                item["tts_backend_used"] = config.provider
                item["tts_provider"] = config.provider
                item["tts_voice"] = item.get("local_tts_voice") or (
                    f"maya2:{selected_voice}" if selected_voice else config.provider
                )
                item["tts_generation_attempt"] = generation_attempt
                clip_check = audio_realism.audio_check(samples, TTS_SAMPLE_RATE, label=f"line_{index}")
                final_seconds = len(samples) / TTS_SAMPLE_RATE
                _log_stage6_sample(
                    index,
                    selected_voice or item.get("tts_voice") or item.get("tts_backend_used") or config.provider,
                    item.get("maya2_text_pre_sanitize") or item.get("maya2_text_raw") or item.get("maya2_translation_raw") or _recover_translation_text(item.get("translation", "")),
                    item.get("maya2_text_prepared") or item.get("tts_text", ""),
                    _before_metrics,
                    _after_metrics,
                    raw_model_seconds or final_seconds,
                    final_seconds,
                    item.get("source_cadence_tts_rate"),
                    generation_attempt,
                )
                _stretch = round(final_seconds / raw_model_seconds, 4) if raw_model_seconds > 0 else None
                audio_realism.record(
                    index,
                    raw_seconds=round(raw_model_seconds or final_seconds, 4),
                    final_seconds=round(final_seconds, 4),
                    effective_stretch_ratio=_stretch,
                    cadence_rate=item.get("source_cadence_tts_rate"),
                    retry_rate=item.get("tts_retry_rate"),
                    generation_attempt=generation_attempt,
                    fallback_used=generation_error is not None,
                    clip_check=clip_check,
                    voice_name=selected_voice or item.get("tts_voice"),
                    raw_audio_chunks=item.get("maya2_raw_audio_chunks", []),
                )
                if _stretch is not None and _stretch > 1.20:
                    try:
                        audio_realism.warn(
                            f"Line {index + 1} stretched beyond the gentle 1.20x cap: "
                            f"{_stretch:.3f}x (global clamp {MAX_TTS_STRETCH}): "
                            f"{item.get('maya2_translation_raw', item.get('translation', ''))!r}"
                        )
                    except Exception:
                        pass
                generated.append(item)
            except Exception as exc:
                audio_realism.bump("per_line_exceptions")
                audio_realism.bump("tts_fallbacks")
                audio_realism.warn(
                    f"Per-line Stage 6 failure; writing timed silence: {type(exc).__name__}: {exc}"
                )
                fallback = dict(source_item) if isinstance(source_item, dict) else {}
                try:
                    fallback_index = int(fallback.get("index", len(generated)))
                except Exception:
                    fallback_index = len(generated)
                fallback_speaker = str(fallback.get("speaker_id") or "spk1") or "spk1"
                # Honor the pre-Stage-6 locked voice; never re-derive from a
                # stale profile default on the fallback path either.
                locked_fallback = str(fallback.get("locked_voice") or "").strip()
                fallback_voice = locked_fallback or ""
                if config.provider == "maya2" and locked_fallback:
                    try:
                        fallback_voice = audio_realism.voice_for_speaker(
                            fallback_speaker,
                            fallback.get("character_profile"),
                            default_voice=locked_fallback,
                            language=config.language,
                        )
                    except Exception:
                        fallback_voice = locked_fallback
                elif config.provider == "maya2":
                    try:
                        fallback_voice = audio_realism.voice_for_speaker(
                            fallback_speaker,
                            fallback.get("character_profile"),
                            default_voice=config.maya2_voice,
                            language=config.language,
                        )
                    except Exception:
                        fallback_voice = str(config.maya2_voice or "")
                fallback.update(
                    {
                        "index": fallback_index,
                        "speaker_id": fallback_speaker,
                        "maya2_voice": fallback_voice,
                        "local_tts_voice": f"maya2:{fallback_voice}",
                        "tts_voice": f"maya2:{fallback_voice}",
                        "voice_cloning": False,
                        "maya2_translation_raw": _recover_translation_text(fallback.get("translation", "")),
                        "maya2_text_raw": fallback.get("translation", ""),
                        "maya2_text_pre_sanitize": fallback.get("translation", ""),
                        "maya2_text_prepared": "",
                        "tts_text": "",
                        "tts_generation_status": "per_line_fallback_silence",
                        "tts_silence_status": "expected_silence",
                        "tts_generation_error": f"{type(exc).__name__}: {exc}",
                        "tts_generation_attempt": generation_attempt,
                    }
                )
                silence = _local_tts_silence_samples(fallback)
                fallback_path = output_dir / f"line_{fallback_index:06d}.wav"
                try:
                    write_pcm_wav(fallback_path, silence, TTS_SAMPLE_RATE)
                except Exception:
                    pass
                fallback["tts_audio"] = str(fallback_path)
                fallback["tts_backend_used"] = config.provider
                fallback["tts_provider"] = config.provider
                audio_realism.record(
                    fallback_index,
                    speaker_id=fallback_speaker,
                    voice_name=fallback_voice,
                    raw_text=_recover_translation_text(fallback.get("translation", "")),
                    prepared_text="",
                    sanitizer_changed=False,
                    raw_seconds=round(len(silence) / TTS_SAMPLE_RATE, 4),
                    final_seconds=round(len(silence) / TTS_SAMPLE_RATE, 4),
                    effective_stretch_ratio=1.0,
                    fallback_used=True,
                    clip_check=audio_realism.audio_check(silence, TTS_SAMPLE_RATE, label=f"fallback_{fallback_index}"),
                )
                generated.append(fallback)
        try:
            report_snapshot = audio_realism.snapshot()
            report_summary = report_snapshot.get("summary", {})
            audio_realism.record_audio(
                "stage6",
                status="complete",
                lines=len(generated),
                highpass_hz=round(_TTS_HIGHPASS_HZ, 2),
                highpass_status="guarded_1st_order_zero_phase_with_fallback",
                limiter_status="soft_peak_limiter_with_finite_fallback",
                target_loudness_lufs=TARGET_LOUDNESS_LUFS,
                silent_or_nonfinite_clip_count=report_summary.get(
                    "silent_or_nonfinite_clip_count", 0
                ),
                clipped_clip_count=report_summary.get("clipped_clip_count", 0),
                counters=report_snapshot.get("counters", {}),
                voice_cloning=False,
            )
        except Exception as exc:
            audio_realism.warn(
                f"Stage 6 audio diagnostics summary skipped: {type(exc).__name__}: {exc}"
            )
        try:
            audio_realism.write_report(stage_dir.parent / "audio_realism_diagnostics.json")
        except Exception as exc:
            print(f"AUDIO_REALISM_WARNING: Could not write Stage 6 diagnostics: {exc}", flush=True)
        return sorted(generated, key=lambda row: int(row.get("index", 0)))
    finally:
        if provider is not None:
            provider.close()
            del provider
        release_cuda_memory(f"after {config.provider} synthesis")



def _run_audio_quality_checks(
    generated: list[dict],
    stage_dir: Path,
    retry_synthesize: Callable[[list[dict], int], list[dict]] | None = None,
    *,
    max_regen_attempts: int = 1,
) -> tuple[list[dict], dict]:
    """Measure per-line audio quality (tremor, rolloff, loudness, clipping).

    Flagged lines are logged in ``audio_quality_report.json`` (written next to
    the tts manifest). Every flagged line is offered at most one bounded
    regeneration via ``retry_synthesize`` (at a distinct generation attempt);
    the regenerated item is accepted only when it is clean or strictly better
    than the original. Never raises; cue order/timestamps/indices are
    preserved across the whole flow, and every outcome is logged.
    """
    import audio_quality_checks as _aqc

    try:
        stage_dir = Path(stage_dir)
        report_path = stage_dir / "audio_quality_report.json"
    except Exception:
        report_path = Path("audio_quality_report.json")
    report = _aqc.default_quality_report()
    try:
        report["generated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    except Exception:
        report["generated_at"] = ""
    report["max_regen_attempts"] = int(max_regen_attempts)

    lines_report: list[dict] = []
    flagged: list[dict] = []
    seen_indices: set[int] = set()

    for item in generated:
        try:
            index = int(item.get("index", 0))
        except Exception:
            index = 0
        if index in seen_indices:
            continue
        seen_indices.add(index)
        row = {
            "index": index,
            "status": "unknown",
            "flags": [],
            "issues_repaired": False,
            "action": "none",
            "note": "",
            "metrics": None,
        }
        try:
            gen_status = str(item.get("tts_generation_status", ""))
            silence_status = str(item.get("tts_silence_status", ""))
            wav_path = item.get("tts_audio")
            expected_silence = (
                gen_status in {"untranslated_silence", "per_line_fallback_silence", "unresolved_silent"}
                or silence_status in {"expected_silence", "unresolved_silent"}
            )
            if expected_silence or not isinstance(wav_path, str) or not wav_path:
                row["status"] = "skipped_expected_silence"
                row["note"] = "expected silence; quality check skipped"
                lines_report.append(row)
                continue
            metrics = _aqc.assess_wav_file(wav_path, label=f"line_{index}")
            row["metrics"] = metrics
            flags = list(metrics.get("flags") or [])
            row["flags"] = flags
            row["status"] = "flagged" if flags else "passed"
            if flags:
                row["note"] = (
                    "flagged; bounded regen offered"
                    if retry_synthesize is not None
                    else "flagged; regeneration unavailable"
                )
                flagged.append(item)
            lines_report.append(row)
        except Exception as exc:
            row["status"] = "unavailable"
            row["note"] = f"measurement_skipped:{type(exc).__name__}"
            lines_report.append(row)

    # ------------------------------------------------------------------
    # Bounded regen (one attempt, distinct generation seed, strict accept).
    # ------------------------------------------------------------------
    accepted_replacements: dict[int, dict] = {}
    regen_attempted = False
    if flagged and retry_synthesize is not None and max_regen_attempts > 0:
        regen_attempted = True
        retry_items = None
        try:
            retry_items = retry_synthesize(flagged, 10)
        except Exception as exc:
            report["notes"].append(
                f"quality regen failed: {type(exc).__name__}: {exc}"
            )
        retry_by_index: dict[int, dict] = {}
        if isinstance(retry_items, list):
            for candidate in retry_items:
                try:
                    candidate_index = int(candidate.get("index", -1))
                except Exception:
                    continue
                if candidate_index >= 0:
                    retry_by_index[candidate_index] = candidate
        for item in flagged:
            row = next(
                (r for r in lines_report if int(r.get("index", -1)) == int(item.get("index", -1))),
                None,
            )
            if row is None:
                continue
            candidate = retry_by_index.get(int(item.get("index", -1)))
            if candidate is None:
                row["action"] = "kept_original"
                row["note"] = "retry did not return this line; kept original"
                continue
            candidate_metrics = None
            try:
                candidate_metrics = _aqc.assess_wav_file(
                    candidate.get("tts_audio"), label=f"line_{item.get('index', 0)}"
                )
            except Exception:
                candidate_metrics = None
            if not isinstance(candidate_metrics, dict):
                row["action"] = "kept_original"
                row["note"] = "retry audio unreadable; kept original"
                continue
            new_flags = list(candidate_metrics.get("flags") or [])
            new_silent = bool(candidate_metrics.get("silent"))
            old_flags = list(row.get("flags") or [])
            if new_silent:
                row["action"] = "kept_original"
                row["note"] = "regenerated line is silent; kept original"
                continue
            old_rms = float((row.get("metrics") or {}).get("rms") or 0.0)
            new_rms = float(candidate_metrics.get("rms") or 0.0)
            if not new_flags:
                accepted_replacements[int(item.get("index", 0))] = candidate
                row["issues_repaired"] = True
                row["action"] = "regenerated"
                row["note"] = "regenerated; flags cleared"
                row["status"] = "repaired"
                row["metrics"] = candidate_metrics
                row["flags"] = []
            elif len(new_flags) < len(old_flags):
                accepted_replacements[int(item.get("index", 0))] = candidate
                row["issues_repaired"] = True
                row["action"] = "regenerated_partial"
                row["note"] = f"regenerated; flags reduced {len(old_flags)} -> {len(new_flags)}"
                row["status"] = "repaired_partial"
                row["flags"] = new_flags
                row["metrics"] = candidate_metrics
            else:
                row["action"] = "kept_original"
                row["note"] = (
                    f"regen was not better ({len(new_flags)}/{len(old_flags)} flags); kept original"
                )
    if accepted_replacements:
        for row in lines_report:
            try:
                replacement = accepted_replacements.get(int(row.get("index", -1)))
            except Exception:
                replacement = None
            if replacement is not None:
                try:
                    replacement["audio_quality"] = row.get("metrics")
                    replacement["audio_quality_status"] = "repaired"
                    replacement["audio_quality_action"] = row.get("action")
                except Exception:
                    pass
        replaced_items: list[dict] = []
        for item in generated:
            try:
                idx = int(item.get("index", 0))
            except Exception:
                idx = -1
            replacement = accepted_replacements.get(idx)
            replaced_items.append(replacement if replacement is not None else item)
        generated = replaced_items
    # attach quality status to every remaining item
    for item in generated:
        try:
            idx = int(item.get("index", 0))
        except Exception:
            idx = -1
        row = next((r for r in lines_report if int(r.get("index", -1)) == idx), None)
        if row is not None and "audio_quality_status" not in item:
            item["audio_quality"] = row.get("metrics")
            item["audio_quality_status"] = (
                "repaired" if row.get("issues_repaired")
                else ("flagged" if row.get("flags") else "passed")
                if str(row.get("status", "")).startswith(("passed", "flagged", "repaired"))
                else str(row.get("status", "unknown"))
            )

    # counters (non-fatal)
    try:
        audio_realism.bump("audio_quality_flagged", len(flagged))
        audio_realism.bump("audio_quality_repaired", len(accepted_replacements))
    except Exception:
        pass

    flag_counts: dict[str, int] = {}
    for row in lines_report:
        for flag in (row.get("flags") or []):
            flag_counts[str(flag)] = int(flag_counts.get(str(flag), 0)) + 1
    report["lines"] = lines_report
    report["issues_repaired"] = [r for r in lines_report if r.get("issues_repaired")]
    report["flag_counts"] = flag_counts
    report["summary"] = {
        "total_lines": len(lines_report),
        "checked_lines": sum(
            1 for r in lines_report
            if not str(r.get("status", "")).startswith("skipped")
        ),
        "silent_lines": sum(1 for r in lines_report if str(r.get("status", "")).startswith("skipped")),
        "flagged_lines": len(flagged),
        "repaired_lines": sum(1 for r in lines_report if r.get("issues_repaired")),
        "unresolved_lines": len(flagged) - sum(1 for r in lines_report if r.get("issues_repaired")),
        "regen_attempted": regen_attempted,
        "unavailable_lines": sum(1 for r in lines_report if str(r.get("status", "")) == "unavailable"),
        "repaired_by_regen": len(accepted_replacements),
    }
    try:
        write_json(report_path, report)
    except Exception as exc:
        try:
            audio_realism.warn(f"Audio quality report write skipped: {type(exc).__name__}: {exc}")
        except Exception:
            pass
    return generated, report


def _run_local_tts_qa_sequential(
    generated: list[dict],
    stage_dir: Path,
    synthesize_retry: Callable[[list[dict], int], list[dict]],
) -> tuple[list[dict], list[dict], dict[int, dict]]:
    """Run Whisper QA and local TTS retries without both models on one GPU.

    The legacy QA loop keeps Whisper resident while retry synthesis reloads
    Maya2 / Veena / Sooktam2 / Indic Parler. On a 14.56 GiB T4 that can consume
    the whole GPU and fail on a tiny allocation. Here each validation owns and
    releases its own QA model, while each retry owns and releases the provider.
    """
    if not ENABLE_TTS_SPEECH_QA:
        return (
            generated,
            [],
            _record_tts_qa_disabled(generated, stage_dir),
        )

    from local_tts_providers import release_cuda_memory

    def validate_with_isolated_model(
        candidates: list[dict],
        report_dir: Path,
        previous_results: dict[int, dict] | None = None,
    ) -> tuple[list[dict], dict[int, dict]]:
        release_cuda_memory("before isolated speech QA")
        try:
            return _validate_tts_transcripts(
                candidates,
                report_dir,
                previous_results,
                model=None,
                processor=None,
            )
        except Exception as exc:
            audio_realism.bump("qa_fallbacks")
            audio_realism.warn(
                f"Isolated speech QA failed; keeping existing clean audio: "
                f"{type(exc).__name__}: {exc}"
            )
            raise TTSQAUnavailableError(
                "Speech QA could not run without risking existing audio: "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        finally:
            release_cuda_memory("after isolated speech QA")

    try:
        # Cap local-provider retries: each one reloads a multi-GB TTS model.
        # Two regeneration passes still preserve the existing quality repair.
        return _repair_failed_tts(
            generated,
            stage_dir,
            synthesize_retry,
            validate_with_isolated_model,
            retry_limit=2,
        )
    except TTSQAUnavailableError as exc:
        quality_results = _record_tts_qa_unavailable_fallback(
            generated,
            stage_dir,
            exc,
        )
        return generated, [], quality_results
    finally:
        release_cuda_memory("after sequential local TTS QA")


def _run_unified_tts_provider(
    items: list[dict],
    references: dict[str, dict],
    profiles: dict[str, dict],
    run_id: str,
    audio_dir: Path,
    stage_dir: Path,
) -> list[dict]:
    """Provider-agnostic Stage 6 entry point used by TTS_PROVIDER."""
    from local_tts_providers import LocalTTSConfig, release_cuda_memory

    # Quality-gated cloning: Stage 3/5 references flow into the provider when
    # VOICE_CLONING=True; they are discarded only when cloning is disabled.
    if references and not VOICE_CLONING:
        audio_realism.warn(
            "Discarding Stage 3 source references in unified TTS runner; "
            "VOICE_CLONING is disabled for this configuration."
        )
        references = {}
    config = LocalTTSConfig.from_env()
    print(
        f"Stage 6 unified TTS runner selected: {config.provider} "
        f"({config.model_id}); legacy model-download/fallback path is bypassed.",
        flush=True,
    )
    generated = _synthesize_unified_batch(
        items,
        references,
        profiles,
        audio_dir,
        stage_dir,
        generation_attempt=0,
    )

    def retry_synthesize(
        failed_items: list[dict],
        generation_attempt: int,
    ) -> list[dict]:
        retry_dir = audio_dir / f"qa_retry_{generation_attempt}"
        return _synthesize_unified_batch(
            failed_items,
            references,
            profiles,
            retry_dir,
            stage_dir,
            generation_attempt=generation_attempt,
        )

    generated, failed_items, quality_results = _run_local_tts_qa_sequential(
        generated,
        stage_dir,
        retry_synthesize,
    )
    release_cuda_memory("after Stage 6 speech QA")
    _record_best_effort_tts_fallback(
        generated,
        failed_items,
        quality_results,
        stage_dir,
    )
    try:
        generated, audio_quality_report = _run_audio_quality_checks(
            generated,
            stage_dir,
            retry_synthesize=retry_synthesize,
            max_regen_attempts=1,
        )
        release_cuda_memory("after audio quality gate")
    except Exception as exc:
        audio_realism.warn(
            f"Audio quality gate skipped; continuing with existing audio: "
            f"{type(exc).__name__}: {exc}"
        )
        audio_quality_report = None
    generated = _post_stage6_voice_distinctiveness_check(generated, stage_dir)
    for item in generated:
        quality = quality_results.get(item.get("index"), {}) if isinstance(quality_results, dict) else {}
        item.setdefault(
            "tts_qa_status",
            quality.get("qa_status", "passed" if quality.get("passed") else "unverified"),
        )
        item["tts_qa_character_error_rate"] = quality.get("character_error_rate")
    # Round-13 formant anchoring (additive, gated): persist per-line anchor
    # windows for named-voice cloning fallbacks (Stage 8 applies the gentle
    # vocal-tract EQ tilt matching the on-screen actor's resonance).
    try:
        from config import ENABLE_FORMANT_ANCHORING as _tr13_formant_on
        if _tr13_formant_on:
            from perceptual_realism import (
                formant_anchor_windows as _tr13_formant_windows,
            )
            _tr13_fmap = {}
            _tr13_fpath = STAGE_DIRS["profile"] / "formant_map.json"
            if _tr13_fpath.is_file():
                _tr13_fmap = json.loads(_tr13_fpath.read_text(encoding="utf-8"))
            _tr13_windows = _tr13_formant_windows(
                generated, _tr13_fmap, fallback_only=True
            )
            write_json(stage_dir / "formant_anchor_windows.json", _tr13_windows)
    except Exception as exc:
        print(
            f"WARNING: Round-13 formant anchor windows skipped "
            f"({type(exc).__name__}: {exc}); fallback keeps base timbre.",
            flush=True,
        )
    write_json(stage_dir / "tts_manifest.json", generated)
    _tr19_write_indic_nasal_flags(generated, stage_dir)
    _tr20_write_broadcast_line_flags(generated, stage_dir)
    _tr21_apply_vocal_state_timbre(generated, stage_dir)
    _tr21_stabilize_micro_cadence(generated, stage_dir)
    try:
        _export_tts_preview(generated)
    except Exception as preview_error:
        print(
            f"WARNING: Could not write the TTS preview folder: "
            f"{type(preview_error).__name__}: {preview_error}",
            flush=True,
        )
    try:
        audio_realism.bump("tts_retries", max(0, len(failed_items)))
        audio_realism.write_report(
            stage_dir.parent / "audio_realism_diagnostics.json",
            print_summary=True,
        )
        write_json(stage_dir / "episode_voice_map.json", audio_realism.voice_map_snapshot())
    except Exception as exc:
        print(f"AUDIO_REALISM_WARNING: Could not finalize Stage 6 diagnostics: {exc}", flush=True)
    print(
        f"Stage 6 local TTS complete: {len(generated)} segment(s) written "
        f"at {config.pipeline_sample_rate} Hz, mono PCM_16.",
        flush=True,
    )
    return generated


def run(
    items: list[dict],
    references: dict[str, dict] | None = None,
    profiles: dict[str, dict] | None = None,
    run_id: str = "standalone",
) -> list[dict]:
    stage_dir = STAGE_DIRS["tts"]
    audio_dir = stage_dir / "lines"
    audio_dir.mkdir(parents=True, exist_ok=True)
    if not items:
        raise RuntimeError("No translated dialogue lines are available for TTS.")
    try:
        speaker_ids = {
            str(item.get("speaker_id") or "spk1")
            for item in items
            if isinstance(item, dict)
        }
    except Exception:
        speaker_ids = {"spk1"}
    if len(speaker_ids) > MAX_CHARACTER_VOICES:
        audio_realism.warn(
            f"TTS input has {len(speaker_ids)} speakers, exceeding the configured "
            f"limit of {MAX_CHARACTER_VOICES}; the episode voice map will reuse "
            "supported named voices deterministically and log collisions."
        )

    # Round-15 engine 3 (additive, gated): finalize inner-monologue VO tags
    # now that the visual pass has produced face cues - Stage-3 rt60-only
    # candidates whose cue shows zero talking faces flip to
    # inner_monologue_vo=True for Stage 8's reverb bypass + intimacy EQ.
    try:
        from config import ENABLE_VOICEOVER_INTIMACY_FILTER as _tr15_vo_on
        if _tr15_vo_on:
            _tr15_tag_path = STAGE_DIRS["diarization"] / "voiceover_tags.json"
            if _tr15_tag_path.is_file():
                import json as _tr15_json
                _tr15_doc = _tr15_json.loads(
                    _tr15_tag_path.read_text(encoding="utf-8")
                )
                _tr15_tags = (
                    _tr15_doc.get("tags")
                    if isinstance(_tr15_doc, dict)
                    else None
                )
                _tr15_tags = _tr15_tags if isinstance(_tr15_tags, dict) else {}
                _tr15_faces = {}
                try:
                    _tr15_vp = Path(OUTPUT_ROOT) / "visual_diarization.json"
                    if _tr15_vp.is_file():
                        _vd = _tr15_json.loads(
                            _tr15_vp.read_text(encoding="utf-8")
                        )
                        _cues = (
                            _vd.get("cues") if isinstance(_vd, dict) else None
                        )
                        _tr15_faces = {
                            int(c.get("index", -1)): c
                            for c in (_cues or [])
                            if isinstance(c, dict)
                            and int(c.get("index", -1)) >= 0
                        }
                except Exception:
                    _tr15_faces = {}
                _tr15_flips = 0
                for _k, _row in list(_tr15_tags.items()):
                    if (
                        not isinstance(_row, dict)
                        or _row.get("inner_monologue_vo")
                        or not _row.get("rt60_ok")
                    ):
                        continue
                    try:
                        _idx = int(_k)
                    except (TypeError, ValueError):
                        continue
                    _cue = _tr15_faces.get(_idx)
                    if not isinstance(_cue, dict):
                        continue  # no visual cue yet -> stay an rt60 candidate
                    _no_face = (
                        not bool(_cue.get("face_active"))
                        or str(_cue.get("status") or "")
                        in ("no_faces", "off_screen")
                    )
                    if _no_face:
                        _row["inner_monologue_vo"] = True
                        _row["face_evidence"] = True
                        _row["zero_visible_faces"] = True
                        _tr15_flips += 1
                if _tr15_flips:
                    for _it in items:
                        _row = _tr15_tags.get(str(_it.get("index", "")))
                        if isinstance(_row, dict) and _row.get(
                            "inner_monologue_vo"
                        ):
                            _it["inner_monologue_vo"] = True
                    if isinstance(_tr15_doc, dict):
                        _tr15_doc["tags"] = _tr15_tags
                        _tr15_tag_path.write_text(
                            _tr15_json.dumps(
                                _tr15_doc, ensure_ascii=False, indent=2
                            ),
                            encoding="utf-8",
                        )
                    print(
                        f"Round-15 inner-monologue VO finalization: "
                        f"{_tr15_flips} line(s) tagged from visual cues.",
                        flush=True,
                    )
    except Exception as exc:
        print(
            f"WARNING: Round-15 VO-tag completion failed "
            f"({type(exc).__name__}: {exc}); keeping Stage-3 tags as written.",
            flush=True,
        )

    if TTS_USES_VOICE_CLONING and TTS_PROVIDER not in LOCAL_TTS_PROVIDERS:
        raise RuntimeError(
            "Reference-conditioned legacy TTS backends are disabled; "
            "use a named-voice local provider."
        )
    if references and not VOICE_CLONING:
        audio_realism.warn(
            "Discarding Stage 3 source references (VOICE_CLONING disabled); "
            "the active named-voice provider uses no reference audio/text."
        )
        references = {}
    if TTS_PROVIDER in LOCAL_TTS_PROVIDERS:
        return _run_unified_tts_provider(
            items,
            references,
            profiles or {},
            run_id,
            audio_dir,
            stage_dir,
        )
    raise RuntimeError(
        f"Legacy TTS provider {TTS_PROVIDER!r} is not wired into the "
        "quality-gated cloning path; select a named-voice local provider."
    )

    from huggingface_hub import snapshot_download

    TTS_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")

    def download_omnivoice_model(
        repo_id: str,
        revision: str,
        model_dir: Path,
    ) -> None:
        model_dir.mkdir(parents=True, exist_ok=True)
        allow_patterns = [
            "audio_tokenizer/**",
            "chat_template.jinja",
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
        ]
        snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_dir=str(model_dir),
            token=token,
            allow_patterns=allow_patterns,
        )
        snapshot_download(
            repo_id=AUDIO_TOKENIZER_MODEL,
            revision=AUDIO_TOKENIZER_REVISION,
            local_dir=str(model_dir),
            token=token,
            allow_patterns=["audio_tokenizer/**", "chat_template.jinja"],
        )
        required_files = [
            "model.safetensors",
            "config.json",
            "tokenizer.json",
            "chat_template.jinja",
            "audio_tokenizer/config.json",
            "audio_tokenizer/model.safetensors",
            "audio_tokenizer/preprocessor_config.json",
        ]
        missing = [
            filename for filename in required_files
            if not (model_dir / filename).is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{repo_id} download is incomplete in {model_dir}; missing: "
                f"{', '.join(missing)}."
            )

    selected_backend = TTS_BACKEND
    if TTS_BACKEND == "omnivoice":
        download_omnivoice_model(TTS_MODEL, TTS_MODEL_REVISION, TTS_MODEL_DIR)
        if TTS_FALLBACK_BACKEND and TTS_FALLBACK_MODEL:
            try:
                download_omnivoice_model(
                    TTS_FALLBACK_MODEL,
                    TTS_FALLBACK_MODEL_REVISION,
                    TTS_FALLBACK_MODEL_DIR,
                )
            except Exception as fallback_error:
                print(
                    f"WARNING: Primary {TTS_MODEL} is available, but fallback "
                    f"{TTS_FALLBACK_MODEL} could not be downloaded "
                    f"({type(fallback_error).__name__}: {fallback_error}); primary "
                    "generation will proceed without a model-load fallback.",
                    flush=True,
                )
    elif TTS_BACKEND == "indic_speak":
        snapshot_download(
            repo_id=TTS_MODEL,
            revision=TTS_MODEL_REVISION,
            local_dir=str(TTS_MODEL_DIR),
            token=token,
        )
        required_model_files = [
            "config.json",
            "model.safetensors",
            "inference.py",
        ]
        missing_model_files = [
            filename for filename in required_model_files
            if not (TTS_MODEL_DIR / filename).is_file()
        ]
        if missing_model_files:
            raise FileNotFoundError(
                f"{TTS_MODEL} download is incomplete in {TTS_MODEL_DIR}; "
                f"missing: {', '.join(missing_model_files)}. Accept the "
                "model license on Hugging Face before running."
            )
    elif TTS_BACKEND == "indic_f5":
        try:
            snapshot_download(
                repo_id=TTS_MODEL,
                revision=TTS_MODEL_REVISION,
                local_dir=str(TTS_MODEL_DIR),
                token=token,
            )
            required_model_files = [
                "config.json",
                "model.safetensors",
            ]
            missing_model_files = [
                filename for filename in required_model_files
                if not (TTS_MODEL_DIR / filename).is_file()
            ]
            if missing_model_files:
                raise FileNotFoundError(
                    f"{TTS_MODEL} download is incomplete in {TTS_MODEL_DIR}; missing: "
                    f"{', '.join(missing_model_files)}."
                )
        except Exception as primary_error:
            if not TTS_FALLBACK_BACKEND or not TTS_FALLBACK_MODEL:
                raise RuntimeError(
                    f"Could not download primary TTS model {TTS_MODEL}: "
                    f"{type(primary_error).__name__}: {primary_error}"
                ) from primary_error
            print(
                f"WARNING: Could not download primary TTS model {TTS_MODEL} "
                f"({type(primary_error).__name__}: {primary_error}); using "
                f"{TTS_FALLBACK_MODEL}.",
                flush=True,
            )
            selected_backend = TTS_FALLBACK_BACKEND
        if TTS_FALLBACK_BACKEND and TTS_FALLBACK_MODEL:
            try:
                download_omnivoice_model(
                    TTS_FALLBACK_MODEL,
                    TTS_FALLBACK_MODEL_REVISION,
                    TTS_FALLBACK_MODEL_DIR,
                )
            except Exception as fallback_error:
                if selected_backend != TTS_BACKEND:
                    raise RuntimeError(
                        f"Neither primary {TTS_MODEL} nor fallback "
                        f"{TTS_FALLBACK_MODEL} could be downloaded; fallback error: "
                        f"{type(fallback_error).__name__}: {fallback_error}"
                    ) from fallback_error
                print(
                    f"WARNING: Primary {TTS_MODEL} is available, but fallback "
                    f"{TTS_FALLBACK_MODEL} could not be downloaded "
                    f"({type(fallback_error).__name__}: {fallback_error}); primary "
                    "generation will proceed without a model-load fallback.",
                    flush=True,
                )
    else:
        raise RuntimeError(f"Unsupported TTS backend: {TTS_BACKEND!r}")

    if selected_backend != TTS_BACKEND:
        for item in items:
            item["tts_backend_override"] = selected_backend

    references = references or {}
    profiles = profiles or {}
    voice_assignments = {}
    if TTS_USES_VOICE_CLONING:
        if not references:
            raise RuntimeError("Voice cloning requires the source references from Stage 3.")
        missing_references = sorted(speaker_ids - references.keys())
        if missing_references:
            raise RuntimeError(
                "Source voice references are missing for speakers: "
                + ", ".join(missing_references)
            )
        references, voice_assignments = _bind_cloned_voice_profiles(
            references,
            profiles,
            speaker_ids,
            stage_dir,
            run_id,
        )
        reference_paths: dict[str, Path] = {}
        path_identities: dict[Path, str] = {}
        for speaker_id in sorted(speaker_ids):
            profile_id = voice_assignments[speaker_id].get("profile_id")
            if not isinstance(profile_id, str):
                raise RuntimeError(f"Voice identity is missing for speaker {speaker_id}.")
            reference = references[speaker_id]
            if reference.get("instruct_only") is True:
                continue
            variants = reference.get("energy_references")
            if not isinstance(variants, dict) or not variants:
                variants = {"neutral": reference}
            if len(variants) > 3:
                raise RuntimeError(
                    f"Speaker {speaker_id} has {len(variants)} energy references; at most 3 are allowed."
                )
            for energy, variant in variants.items():
                if not isinstance(variant, dict):
                    raise RuntimeError(
                        f"Energy reference {energy!r} for {speaker_id} is invalid."
                    )
                audio_path = Path(variant.get("audio", ""))
                text = variant.get("text")
                if not audio_path.is_file() or not isinstance(text, str) or not text.strip():
                    raise RuntimeError(
                        f"{energy} source voice reference for {speaker_id} is incomplete."
                    )
                resolved_audio = audio_path.resolve()
                existing_audio = reference_paths.get(profile_id)
                if existing_audio is not None and existing_audio == resolved_audio:
                    continue
                other_identity = path_identities.get(resolved_audio)
                if other_identity is not None and other_identity != profile_id:
                    isolated_dir = stage_dir / "isolated_references"
                    isolated_dir.mkdir(parents=True, exist_ok=True)
                    isolated_path = isolated_dir / f"ref_{speaker_id}_{energy}_24k.wav"
                    shutil.copy2(resolved_audio, isolated_path)
                    print(
                        f"WARNING: {speaker_id} shared a reference with {other_identity}; "
                        f"created isolated reference {isolated_path}.",
                        flush=True,
                    )
                    variant = dict(variant)
                    variant["audio"] = str(isolated_path)
                    variants[str(energy)] = variant
                    references[speaker_id]["energy_references"] = variants
                    resolved_audio = isolated_path.resolve()
                reference_audio, reference_rate = sf.read(
                    str(audio_path),
                    dtype="float32",
                    always_2d=True,
                )
                duration = len(reference_audio) / reference_rate
                _validate_voice_reference_duration(
                    speaker_id,
                    str(energy),
                    duration,
                    variant.get("reference_tier"),
                )
                if (
                    reference_rate != TTS_SAMPLE_RATE
                    or reference_audio.shape[1] != 1
                    or not np.isfinite(reference_audio).all()
                    or float(np.max(np.abs(reference_audio))) < 1e-5
                ):
                    raise RuntimeError(
                        f"{energy} source voice reference for {speaker_id} must be a "
                        f"non-silent, finite mono WAV at {TTS_SAMPLE_RATE} Hz."
                    )
                reference_paths[profile_id] = resolved_audio
                path_identities[resolved_audio] = profile_id
    else:
        voice_cast = (
            _indic_speak_voice_cast(speaker_ids, profiles)
            if TTS_BACKEND == "indic_speak"
            else {}
        )
        if voice_cast:
            print(
                "Indic-Speak voice cast (diarized speaker -> built-in voice)",
                flush=True,
            )
            for speaker_id in sorted(voice_cast, key=str):
                row = voice_cast[speaker_id]
                print(
                    f"  {speaker_id} | {row['character_name']} | "
                    f"{row['gender']} | {row['speaker']} | {row['reason']}",
                    flush=True,
                )
            write_json(stage_dir / "character_voice_cast.json", voice_cast)
        for speaker_id in sorted(speaker_ids):
            profile = profiles.get(speaker_id, {})
            identity = _character_voice_identity(profile)
            profile_id = (
                hashlib.sha256(identity[1].encode("utf-8")).hexdigest()[:20]
                if identity
                else f"speaker:{speaker_id}"
            )
            cast_speaker = (
                voice_cast.get(speaker_id, {}).get("speaker")
                or _indic_speak_speaker(profile, profile_id)
            )
            voice_assignments[speaker_id] = {
                "character_name": identity[0] if identity else "",
                "profile_id": profile_id,
                "persistent": bool(identity),
                "tts_voice": (
                    f"indic_f5_native_{speaker_id}"
                    if TTS_BACKEND == "indic_f5"
                    else (
                        f"indic_speak_{cast_speaker}_{profile_id}"
                        if voice_cast
                        else (
                            f"{_indic_speak_voice(profile, speaker_id)}"
                            f"_design_{profile_id}"
                        )
                    )
                ),
                "tts_speaker": cast_speaker,
            }
        write_json(stage_dir / "character_voice_assignments.json", voice_assignments)

    _validate_voice_assignments(voice_assignments, TTS_USES_VOICE_CLONING)
    for item in items:
        assignment = voice_assignments[item["speaker_id"]]
        item["voice_profile_id"] = str(item["speaker_id"])
        profile = profiles.get(item["speaker_id"], {})
        item["tts_seed"] = _resolve_character_seed(str(item["speaker_id"]), profile, item)
        item["pitch_shift_semitones"] = _finite_pitch_shift(
            profile.get("pitch_shift_semitones")
        )
        item["tts_style_prompt"] = (
            str(profile.get("style_prompt") or profile.get("acoustic_voice_style") or "")
            .strip()
        )
        item["tts_instruct"] = _tts_voice_design_instruct(profile)
        if item.get("segment_emotion") == "angry/intense":
            item["tts_instruct"] += (
                ", angry/intense, forceful and high-energy delivery; "
                "preserve clear diction and the character's established voice"
            )
        if (
            TTS_USES_VOICE_CLONING
            and references[item["speaker_id"]].get("instruct_only") is True
        ):
            item["tts_instruct"] = _tts_voice_design_instruct(
                profiles.get(item["speaker_id"], {})
            )
        if not TTS_USES_VOICE_CLONING:
            item["tts_voice"] = assignment["tts_voice"]
            item["tts_speaker"] = assignment.get("tts_speaker", "Amit")

    generated = _synthesize_tts_with_silence_recovery(
        items,
        references,
        audio_dir,
        generation_steps=TTS_GENERATION_STEPS,
        generation_attempt=0,
    )
    def _retry_synthesize(failed_items: list[dict], generation_attempt: int) -> list[dict]:
        retry_dir = audio_dir / f"qa_retry_{generation_attempt}"
        return _synthesize_tts_with_silence_recovery(
            failed_items,
            references,
            retry_dir,
            generation_steps=(
                TTS_GENERATION_STEPS
                + generation_attempt * TTS_QA_RETRY_STEP_INCREMENT
            ),
            generation_attempt=generation_attempt,
        )

    # Round-18 engine 2 (additive, gated): two-phase VRAM isolation - 6A
    # teardown then 6B load Whisper QA once / re-synthesize only failures.
    from config import ENABLE_STAGE6_VRAM_ISOLATION as _tr18_vram_on

    if _tr18_vram_on:
        generated, failed_items, quality_results = _run_tts_two_phase_vram_isolated(
            generated,
            stage_dir,
            _retry_synthesize,
        )
    else:
        generated, failed_items, quality_results = _run_or_skip_tts_speech_qa(
            generated,
            stage_dir,
            _retry_synthesize,
        )
    _record_best_effort_tts_fallback(
        generated,
        failed_items,
        quality_results,
        stage_dir,
    )
    try:
        _autoqa_unresolved = sorted(
            {
                int(item.get("index", 0)) + 1
                for item in (failed_items or [])
                if item.get("tts_silence_status") == "unresolved_silent"
                or str(
                    (quality_results or {}).get(item.get("index"), {}).get("qa_status") or ""
                )
                in {"silent_audio_continued", "best_effort_unverified"}
            }
        )
        write_json(
            stage_dir / "stage6_auto_qa_fix_report.json",
            {
                "auto_qa_fix": (
                    "Corrupted translation payloads are recovered to clean text "
                    "before synthesis; silent lines are regenerated; speech-QA "
                    "failures are regenerated and re-validated up to the retry "
                    "limit, keeping the best verified audio."
                ),
                "unresolved_subtitles": _autoqa_unresolved,
                "failed_after_retries": [
                    int(item.get("index", 0)) + 1 for item in (failed_items or [])
                ],
                "detail_reports": [
                    "tts_quality_report.json",
                    "silent_tts_recovery.json",
                ],
            },
        )
        print(
            "AUTO-QA-FIX: Stage 6 QA/repair finished; unresolved subtitle(s): "
            + (", ".join(str(i) for i in _autoqa_unresolved) or "none")
            + ". See stage6_auto_qa_fix_report.json.",
            flush=True,
        )
    except Exception as _autoqa_exc:
        print(
            f"WARNING: Stage 6 auto-QA-fix report skipped ({type(_autoqa_exc).__name__}: {_autoqa_exc}).",
            flush=True,
        )
    generated = _post_stage6_voice_distinctiveness_check(generated, stage_dir)
    for item in generated:
        quality = quality_results.get(item.get("index"), {}) if isinstance(quality_results, dict) else {}
        item.setdefault(
            "tts_qa_status",
            quality.get("qa_status", "passed" if quality.get("passed") else "unverified"),
        )
        item["tts_qa_character_error_rate"] = quality.get("character_error_rate")
    # Round-13 formant anchoring (additive, gated): persist per-line anchor
    # windows for named-voice cloning fallbacks (Stage 8 applies the gentle
    # vocal-tract EQ tilt matching the on-screen actor's resonance).
    try:
        from config import ENABLE_FORMANT_ANCHORING as _tr13_formant_on
        if _tr13_formant_on:
            from perceptual_realism import (
                formant_anchor_windows as _tr13_formant_windows,
            )
            _tr13_fmap = {}
            _tr13_fpath = STAGE_DIRS["profile"] / "formant_map.json"
            if _tr13_fpath.is_file():
                _tr13_fmap = json.loads(_tr13_fpath.read_text(encoding="utf-8"))
            _tr13_windows = _tr13_formant_windows(
                generated, _tr13_fmap, fallback_only=True
            )
            write_json(stage_dir / "formant_anchor_windows.json", _tr13_windows)
    except Exception as exc:
        print(
            f"WARNING: Round-13 formant anchor windows skipped "
            f"({type(exc).__name__}: {exc}); fallback keeps base timbre.",
            flush=True,
        )
    write_json(stage_dir / "tts_manifest.json", generated)
    _tr19_write_indic_nasal_flags(generated, stage_dir)
    _tr20_write_broadcast_line_flags(generated, stage_dir)
    _tr21_apply_vocal_state_timbre(generated, stage_dir)
    _tr21_stabilize_micro_cadence(generated, stage_dir)
    try:
        _export_tts_preview(generated)
    except Exception as preview_error:
        print(
            f"WARNING: Could not write the TTS preview folder: "
            f"{type(preview_error).__name__}: {preview_error}",
            flush=True,
        )
    return generated
