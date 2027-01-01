from __future__ import annotations

import json
import math
import os
from pathlib import Path


INPUT_ROOT = Path(os.environ.get("AHSAN_INPUT_ROOT", "/kaggle/input"))
def _default_base_work_root() -> Path:
    """Ephemeral scratch root: run outputs, staged inputs, model caches.

    Everything heavy lives in /tmp and is rebuilt each session; the Kaggle
    working disk keeps only deliverables (OUTPUT_ROOT) and checkpoints
    (CHECKPOINT_ROOT, see below). AHSAN_WORK_ROOT (set by the cell to the
    per-language temp root) always wins when present.
    """
    _env_root = os.environ.get("AHSAN_WORK_ROOT", "").strip()
    if _env_root:
        return Path(_env_root)
    return Path("/tmp/ahsan_dub_work")


BASE_WORK_ROOT = _default_base_work_root()
INPUT_WORK_ROOT = BASE_WORK_ROOT / "inputs"
OUTPUT_ROOT = Path(
    os.environ.get("AHSAN_OUTPUT_ROOT", "/kaggle/working/ahsan_dub")
)
# Checkpoints persist on the working disk (resume logic + audit trail);
# stage outputs under the temp scratch root are validated against them,
# so a cross-session resume safely reruns stages whose outputs are gone.
CHECKPOINT_ROOT = Path(
    os.environ.get("AHSAN_CHECKPOINT_ROOT")
    or (
        "/kaggle/working/ahsan_dub_work/checkpoints"
        if Path("/kaggle/working").is_dir()
        else str(BASE_WORK_ROOT / "checkpoints")
    )
)
WORK_ROOT = BASE_WORK_ROOT
# Model downloads live under the ephemeral temp work root (rebuilt each
# Kaggle session); only deliverables + checkpoints persist on disk.
# AHSAN_MODEL_CACHE_ROOT
# (set by the outer cell) always wins; every cache consumer keeps its own
# env override (AHSAN_TTS_MODEL_DIR etc.) on top of this default.
MODEL_CACHE_ROOT = Path(
    os.environ.get("AHSAN_MODEL_CACHE_ROOT", str(BASE_WORK_ROOT / "cache"))
)

VIDEO_NAME = os.environ.get("AHSAN_VIDEO_NAME", "")
SUBTITLE_NAME = os.environ.get("AHSAN_SUBTITLE_NAME", "")
SOURCE_LANGUAGE = os.environ.get("AHSAN_SOURCE_LANGUAGE", "auto").strip().lower()
SOURCE_LANGUAGE_NAME = os.environ.get("AHSAN_SOURCE_LANGUAGE_NAME", "Auto")
SUPPORTED_TARGET_LANGUAGES = {
    "ur": ("Urdu", "urd_Arab"),
    "hi": ("Hindi", "hin_Deva"),
}
TARGET_LANGUAGE = os.environ.get("AHSAN_TARGET_LANGUAGE", "hi").strip().lower()
if TARGET_LANGUAGE not in SUPPORTED_TARGET_LANGUAGES:
    raise ValueError(
        f"Unsupported target language {TARGET_LANGUAGE!r}; choose 'ur' (Urdu) or 'hi' (Hindi)."
    )
TARGET_LANGUAGE_NAME = SUPPORTED_TARGET_LANGUAGES[TARGET_LANGUAGE][0]
configured_target_name = os.environ.get("AHSAN_TARGET_LANGUAGE_NAME")
if configured_target_name and configured_target_name.casefold() != TARGET_LANGUAGE_NAME.casefold():
    raise ValueError(
        f"AHSAN_TARGET_LANGUAGE_NAME must be {TARGET_LANGUAGE_NAME!r} when "
        f"AHSAN_TARGET_LANGUAGE is {TARGET_LANGUAGE!r}."
    )

URDU_CHARACTER_GLOSSARY = {
    "Sencer": "سنجر",
    "Ahmed Sencer": "احمد سنجر",
    "Ahmed": "احمد",
    "Meliksah": "ملک شاہ",
    "Malik Shah": "ملک شاہ",
    "Melik Shah": "ملک شاہ",
    "Nizamulmulk": "نظام الملک",
    "Nizam ul-Mulk": "نظام الملک",
    "Tapar": "تپار",
    "Muhammed Tapar": "محمد تپار",
    "Berkyaruk": "برکیاروق",
    "Tekis": "تکش",
    "Terken Hatun": "ترکان خاتون",
    "Basulu": "باشولو",
    "Turna": "تُرنا",
    "Elcin": "ایلچن",
    "Zubeyde": "زبیدہ",
    "Gevher": "گوہر",
    "Bozkus": "بوزقش",
    "Arslantas": "ارسلان تاش",
    "Aydogdu": "آیدوغدو",
    "Ilteber": "ایلتیبر",
    "Korkut": "قورقوت",
    "Gazali": "امام غزالی",
    "Omer Hayyam": "عمر خیام",
    "Taculmulk": "تاج الملک",
    "Kemalettin": "کمال الدین",
    "Hasan Sabbah": "حسن صباح",
    "Marcus": "مارکوس",
    "Andreas": "اندریاس",
    "Yorgos": "یورگوس",
    "Faysal": "فیصل",
    "Behram": "بہرام",
    "Rustem": "رستم",
    "Sefra": "سفرا",
    "Leo": "لیو",
    "Selcuk": "سلجوق",
    "Kinik": "قنیق",
    "Isfahan": "اصفہان",
    "Merv": "مرو",
    "Atabey": "اتابک",
    "Hasan Sabbah": "حسن صباح",
}
HINDI_CHARACTER_GLOSSARY = {
    "Sencer": "सेंजर",
    "Ahmed Sencer": "अहमद सेंजर",
    "Ahmed": "अहमद",
    "Meliksah": "मलिक शाह",
    "Malik Shah": "मलिक शाह",
    "Melik Shah": "मलिक शाह",
    "Nizamulmulk": "निज़ामुलमुल्क",
    "Nizam ul-Mulk": "निज़ामुलमुल्क",
    "Tapar": "तपर",
    "Muhammed Tapar": "मुहम्मद तपर",
    "Berkyaruk": "बरकियारुक",
    "Tekis": "तेकीश",
    "Terken Hatun": "तरकान खातून",
    "Basulu": "बसुलु",
    "Turna": "तुरना",
    "Elcin": "एलचिन",
    "Zubeyde": "जुबैदा",
    "Gevher": "गोहर",
    "Bozkus": "बोज़कुश",
    "Arslantas": "अर्सलान ताश",
    "Aydogdu": "आयदोग्दू",
    "Ilteber": "इलतेबर",
    "Korkut": "कोरकुत",
    "Gazali": "इमाम ग़ज़ाली",
    "Omer Hayyam": "उमर ख़य्याम",
    "Taculmulk": "ताजुलमुल्क",
    "Kemalettin": "कमालुद्दीन",
    "Hasan Sabbah": "हसन सब्बाह",
    "Marcus": "मार्कस",
    "Andreas": "एंड्रियास",
    "Yorgos": "योरगोस",
    "Faysal": "फ़ैसल",
    "Behram": "बहराम",
    "Rustem": "रुस्तम",
    "Sefra": "सफ़रा",
    "Leo": "लियो",
    "Selcuk": "सेल्जुक",
    "Kinik": "क़िनिक",
    "Isfahan": "इस्फ़हान",
    "Atabey": "अताबेक",
}
CHARACTER_GLOSSARY = (
    HINDI_CHARACTER_GLOSSARY if TARGET_LANGUAGE == "hi" else URDU_CHARACTER_GLOSSARY
)
try:
    CHARACTER_ALIAS_MAP = json.loads(os.environ.get("AHSAN_CHARACTER_ALIAS_MAP", "{}"))
except json.JSONDecodeError as exc:
    raise RuntimeError("AHSAN_CHARACTER_ALIAS_MAP must be a JSON object.") from exc
if not isinstance(CHARACTER_ALIAS_MAP, dict) or not all(
    isinstance(key, str) and isinstance(value, str)
    for key, value in CHARACTER_ALIAS_MAP.items()
):
    raise RuntimeError("AHSAN_CHARACTER_ALIAS_MAP must map character-name strings to canonical-name strings.")

VOCAL_SEPARATION_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
VOCAL_SEPARATION_MODEL_DIR = Path(
    os.environ.get("AHSAN_VOCAL_MODEL_DIR", str(MODEL_CACHE_ROOT / "audio_separator"))
)
# Stage 1's existing de-reverb lookup searches AUDIO_SEPARATOR_MODEL_DIR.
# Default it (without overriding an explicit caller setting) to the same
# persistent directory used for vocal separation.
os.environ.setdefault(
    "AUDIO_SEPARATOR_MODEL_DIR", str(VOCAL_SEPARATION_MODEL_DIR)
)
DIARIZATION_MODEL = "pyannote/speaker-diarization-community-1"
DIARIZATION_MODEL_REVISION = (
    os.environ.get("AHSAN_DIARIZATION_MODEL_REVISION", "").strip() or None
)
# Audio-visual diarization feature gates (exported as AHSAN_VISUAL_DIARIZATION,
# AHSAN_JOINT_DIARIZATION, AHSAN_DIARIZATION_PROFILING_AUDIT by the outer cell).
ENABLE_VIDEO_DIARIZATION = (
    os.environ.get("AHSAN_VISUAL_DIARIZATION", "1").strip().lower()
    not in {"0", "false", "no", "off"}
)
ENABLE_AV_DIARIZATION_MERGE = (
    os.environ.get("AHSAN_JOINT_DIARIZATION", "1").strip().lower()
    not in {"0", "false", "no", "off"}
)
ENABLE_DIARIZATION_PROFILING_AUDIT = (
    os.environ.get("AHSAN_DIARIZATION_PROFILING_AUDIT", "1").strip().lower()
    not in {"0", "false", "no", "off"}
)
PROFILE_MODEL = os.environ.get("AHSAN_PROFILE_MODEL", "Qwen/Qwen2.5-7B-Instruct")
CHARACTER_PROFILE_PROMPT_VERSION = 4
# Translation Qwen is switchable: "7b" (fast default, Qwen2.5-7B-Instruct)
# or "14b" (Qwen3-14B). The Kaggle cell sets AHSAN_TRANSLATION_MODEL from its
# TRANSLATION_QWEN_SIZE toggle; a direct AHSAN_TRANSLATION_MODEL custom ID
# always wins over the size default. The 14B model is kept, not removed.
QWEN_TRANSLATION_MODEL_7B = "Qwen/Qwen2.5-7B-Instruct"
QWEN_TRANSLATION_MODEL_14B = "Qwen/Qwen3-14B"


def _normalize_qwen_size(value: object) -> str:
    _v = str(value or "").strip().lower().replace("_", "-")
    if _v in {"14", "14b", "qwen3-14b", "qwen2.5-14b", "qwen-14b"}:
        return "14b"
    return "7b"


def _translation_model_for_size(value: object) -> str:
    return (
        QWEN_TRANSLATION_MODEL_14B
        if _normalize_qwen_size(value) == "14b"
        else QWEN_TRANSLATION_MODEL_7B
    )


TRANSLATION_QWEN_SIZE = _normalize_qwen_size(
    os.environ.get("AHSAN_TRANSLATION_QWEN_SIZE", "7b")
)
TRANSLATION_MODEL = (
    os.environ.get("AHSAN_TRANSLATION_MODEL", "").strip()
    or _translation_model_for_size(TRANSLATION_QWEN_SIZE)
)
# Hybrid cross-cultural translation: NLLB-200 drafts + selected Qwen refine
# (7B by default for speed/VRAM; 14B via TRANSLATION_QWEN_SIZE="14b").
TRANSLATION_BACKEND = (
    os.environ.get("AHSAN_TRANSLATION_BACKEND", "hybrid").strip().lower() or "hybrid"
)
if TRANSLATION_BACKEND not in {"hybrid", "llm", "nllb"}:
    TRANSLATION_BACKEND = "hybrid"
CROSS_CULTURAL_MODEL = (
    os.environ.get("AHSAN_CROSS_CULTURAL_MODEL", "").strip() or TRANSLATION_MODEL
)
HYBRID_BASELINE_BACKEND = "nllb"
ENABLE_DUAL_GPU_TRANSLATION = (
    os.environ.get("AHSAN_ENABLE_DUAL_GPU_TRANSLATION", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
TRANSLATION_LOAD_IN_4BIT = (
    os.environ.get("AHSAN_TRANSLATION_LOAD_IN_4BIT", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
TRANSLATION_DEVICE_MAP = (
    os.environ.get("AHSAN_TRANSLATION_DEVICE_MAP", "balanced").strip() or "balanced"
)
# Qwen3-14B pinned-commit revision removed: that commit no longer exists
# on the Hub (RevisionNotFoundError 404 via transformers template listing).
# Default to the repo default branch; llm_utils.load_model also retries
# with revision=None if an env-provided pin ever 404s.
TRANSLATION_MODEL_REVISION = (
    os.environ.get("AHSAN_TRANSLATION_MODEL_REVISION", "").strip() or None
)
NLLB_TRANSLATION_MODEL = os.environ.get(
    "AHSAN_NLLB_TRANSLATION_MODEL", "facebook/nllb-200-distilled-600M"
)
NLLB_MODEL = NLLB_TRANSLATION_MODEL
# Auto-subtitle Whisper (main._generate_subtitles): pin via env for production
# reproducibility (AHSAN_WHISPER_ASR_MODEL / AHSAN_WHISPER_ASR_REVISION).
WHISPER_TURBO_REVISION = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
WHISPER_ASR_MODEL = os.environ.get(
    "AHSAN_WHISPER_ASR_MODEL", "openai/whisper-large-v3-turbo"
)
WHISPER_ASR_REVISION = (
    os.environ.get("AHSAN_WHISPER_ASR_REVISION", "").strip()
    or (
        WHISPER_TURBO_REVISION
        if WHISPER_ASR_MODEL == "openai/whisper-large-v3-turbo"
        else None
    )
)
NLLB_TRANSLATION_REVISION = (
    os.environ.get("AHSAN_NLLB_TRANSLATION_REVISION", "").strip() or None
)
# STUDIO UPGRADE: quality-gated source-actor voice cloning is ENABLED.
# Stage 3 builds purity/embedding-gated references (3.5-9.0 s, >=12 dB
# purity, >=0.55 embedding consistency); any failure falls back to named
# Maya2 voices via CLONE_FALLBACK_TO_NAMED_VOICE.
VOICE_CLONING = True
os.environ["AHSAN_VOICE_CLONING"] = "1"
os.environ["AHSAN_TTS_USES_VOICE_CLONING"] = "1"
INDIC_SPEAK_MODEL = "bodhan-ai/indic-speak-preview-v2"
INDIC_SPEAK_REVISION = "76e0814f189321efe550011850cd288dae366aad"
TTS_ASR_MODEL = "openai/whisper-large-v3-turbo"
TTS_ASR_REVISION = WHISPER_TURBO_REVISION
TTS_ASR_MAX_CHAR_ERROR_RATE = 0.35
TTS_ASR_NEAR_MISS_MAX_CHAR_ERROR_RATE = 0.45
TTS_ASR_MODEL_DIR = Path(
    os.environ.get("AHSAN_TTS_ASR_MODEL_DIR", str(MODEL_CACHE_ROOT / "tts_asr_whisper"))
)
HINDI_CLONING_MODEL = "k2-fsa/OmniVoice"
HINDI_CLONING_REVISION = "3fc979d1cd72492cd679c5ac2611e0d7ac047ba1"
INDIC_F5_MODEL = "ai4bharat/IndicF5"
INDIC_F5_REVISION = "fb652a96e508091045890dae5bb99fe511facbcf"
# AUDIO-CLEANUP / NO-CLONING HARDENING: unused legacy IndicF5 reference WAV/text
# constants were removed. No reference audio or reference transcript exists in
# the active Maya2 path, and VOICE_CLONING remains hard-pinned to False.
URDU_CLONING_MODEL = "mlwithabdullah/omnivoice-urdu-3h"
URDU_CLONING_REVISION = "e5743da1bd74997d1a73fa495cb6e7d63f261c69"
TTS_BACKEND, TTS_MODEL, TTS_MODEL_REVISION = (
    (
        ("omnivoice", HINDI_CLONING_MODEL, HINDI_CLONING_REVISION)
        if VOICE_CLONING
        else ("indic_f5", INDIC_F5_MODEL, INDIC_F5_REVISION)
    )
    if TARGET_LANGUAGE == "hi"
    else ("omnivoice", URDU_CLONING_MODEL, URDU_CLONING_REVISION)
)
TTS_FALLBACK_BACKEND = (
    "omnivoice"
    if TARGET_LANGUAGE == "hi" and TTS_BACKEND == "indic_f5"
    else None
    if TARGET_LANGUAGE == "hi"
    else "omnivoice_fallback"
)
TTS_FALLBACK_MODEL = (
    HINDI_CLONING_MODEL if TTS_FALLBACK_BACKEND else None
)
TTS_FALLBACK_MODEL_REVISION = (
    HINDI_CLONING_REVISION
    if TARGET_LANGUAGE == "hi" and TTS_FALLBACK_MODEL
    else None
)
TTS_USES_VOICE_CLONING = VOICE_CLONING
AUDIO_TOKENIZER_MODEL = "k2-fsa/OmniVoice"
AUDIO_TOKENIZER_REVISION = HINDI_CLONING_REVISION
TTS_MODEL_DIR = Path(
    os.environ.get("AHSAN_TTS_MODEL_DIR", f"{MODEL_CACHE_ROOT}/tts_{TARGET_LANGUAGE}")
)
TTS_FALLBACK_MODEL_DIR = Path(
    os.environ.get(
        "AHSAN_TTS_FALLBACK_MODEL_DIR",
        f"{MODEL_CACHE_ROOT}/tts_{TARGET_LANGUAGE}_fallback",
    )
)

LOCAL_TTS_PROVIDERS = frozenset({"maya2", "veena", "sooktam2", "indic_parler"})
_LOCAL_TTS_MODEL_IDS = {
    "maya2": "maya-research/maya2-native",
    "veena": "maya-research/Veena",
    "sooktam2": "bharatgenai/sooktam2",
    "indic_parler": "ai4bharat/indic-parler-tts",
}
# Local-TTS provider language support. Maya2 and Veena are Hindi/Indic-Latin
# only; Sooktam2 and Indic Parler support Urdu. Mirrors the tables in
# local_tts_providers.py (kept dependency-light here on purpose).
_PROVIDER_SUPPORTED_LANGUAGES = {
    "maya2": frozenset({"as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"}),
    "veena": frozenset({"hi", "en"}),
    "sooktam2": frozenset({"hi", "mr", "gu", "ta", "te", "kn", "bn", "ml", "or", "ur", "pa", "en"}),
    "indic_parler": frozenset({
        "as", "bn", "bo", "doi", "en", "gu", "hi", "kn", "ks", "kok",
        "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd",
        "ta", "te", "ur",
    }),
}
# Raw explicit choice (env). Empty means "not chosen by the user".
_EXPLICIT_PROVIDER_RAW = os.environ.get("AHSAN_TTS_PROVIDER", "").strip().lower()
if not _EXPLICIT_PROVIDER_RAW:
    # Default to the Hindi-capable Maya2 for Indic/Hindi targets, and to an
    # Urdu-capable provider for ur (Maya2 does not support Urdu).
    TTS_PROVIDER = "indic_parler" if TARGET_LANGUAGE == "ur" else "maya2"
else:
    TTS_PROVIDER = _EXPLICIT_PROVIDER_RAW
if TTS_PROVIDER not in LOCAL_TTS_PROVIDERS:
    raise ValueError(
        "AHSAN_TTS_PROVIDER must be 'maya2', 'veena', 'sooktam2', or "
        f"'indic_parler'; got {TTS_PROVIDER!r}."
    )
if TARGET_LANGUAGE not in _PROVIDER_SUPPORTED_LANGUAGES[TTS_PROVIDER]:
    raise ValueError(
        f"TTS provider {TTS_PROVIDER!r} does not support TARGET_LANGUAGE="
        f"{TARGET_LANGUAGE!r}; pick an Urdu-capable provider ('indic_parler'; "
        "'sooktam2' is disabled: its reference API is not wired into the "
        "quality-gated cloning path) or set "
        "AHSAN_TARGET_LANGUAGE to 'hi'."
    )
# TARGET_LANGUAGE is authoritative; TTS_LANGUAGE must never drift from it.
_TTS_LANGUAGE_ENV = os.environ.get("AHSAN_TTS_LANGUAGE", "").strip().lower()
if _TTS_LANGUAGE_ENV and _TTS_LANGUAGE_ENV != TARGET_LANGUAGE:
    raise ValueError(
        f"AHSAN_TTS_LANGUAGE={_TTS_LANGUAGE_ENV!r} must match "
        f"TARGET_LANGUAGE={TARGET_LANGUAGE!r}; drop AHSAN_TTS_LANGUAGE or set it "
        "to the target language."
    )
TTS_LANGUAGE = TARGET_LANGUAGE
os.environ["AHSAN_TTS_LANGUAGE"] = TARGET_LANGUAGE
TTS_DEVICE = os.environ.get("AHSAN_TTS_DEVICE", "cuda").strip() or "cuda"
MAYA2_VOICE = os.environ.get("AHSAN_MAYA2_VOICE", "").strip() or "Ahana"
VEENA_4BIT = os.environ.get("AHSAN_VEENA_4BIT", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
SOOKTAM2_DEFAULT_REF_WAV = str(
    os.environ.get("AHSAN_SOOKTAM2_DEFAULT_REF_WAV", "")
).strip()
SOOKTAM2_DEFAULT_REF_TEXT = str(
    os.environ.get("AHSAN_SOOKTAM2_DEFAULT_REF_TEXT", "")
).strip()
os.environ["AHSAN_SOOKTAM2_DEFAULT_REF_WAV"] = SOOKTAM2_DEFAULT_REF_WAV
os.environ["AHSAN_SOOKTAM2_DEFAULT_REF_TEXT"] = SOOKTAM2_DEFAULT_REF_TEXT
def _default_parler_style_prompt(language: str) -> str:
    lang = (language or "hi").strip().lower()
    voice_name = "Urdu" if lang == "ur" else "Hindi"
    return (
        f"A clear, expressive {voice_name} dubbing voice with natural "
        "conversational emotion, a moderate pace and pitch, and very clear "
        "close-up studio audio with no background noise."
    )


PARLER_STYLE_PROMPT = (
    os.environ.get("AHSAN_PARLER_STYLE_PROMPT", "").strip()
    or _default_parler_style_prompt(TARGET_LANGUAGE)
)
if not PARLER_STYLE_PROMPT:
    raise ValueError("PARLER_STYLE_PROMPT must not be empty.")
# Preserve user-supplied cloning reference inputs (never cleared).
SOURCE_VOCALS_WAV = str(os.environ.get("AHSAN_SOURCE_VOCALS_WAV", "")).strip()
TTS_REFERENCE_LANGUAGE = (
    str(os.environ.get("AHSAN_TTS_REFERENCE_LANGUAGE", "")).strip().lower()
)
os.environ["AHSAN_SOURCE_VOCALS_WAV"] = SOURCE_VOCALS_WAV
os.environ["AHSAN_TTS_REFERENCE_LANGUAGE"] = TTS_REFERENCE_LANGUAGE


def _configure_local_tts_provider() -> None:
    """Make the selected local provider authoritative over legacy backends."""
    global TTS_BACKEND, TTS_MODEL, TTS_MODEL_REVISION
    global TTS_FALLBACK_BACKEND, TTS_FALLBACK_MODEL
    global TTS_FALLBACK_MODEL_REVISION, TTS_USES_VOICE_CLONING
    global TTS_MODEL_DIR, TTS_FALLBACK_MODEL_DIR
    if TTS_PROVIDER not in LOCAL_TTS_PROVIDERS:
        return
    TTS_BACKEND = f"local_{TTS_PROVIDER}"
    TTS_MODEL = _LOCAL_TTS_MODEL_IDS[TTS_PROVIDER]
    TTS_MODEL_REVISION = ""
    TTS_FALLBACK_BACKEND = None
    TTS_FALLBACK_MODEL = None
    TTS_FALLBACK_MODEL_REVISION = None
    TTS_USES_VOICE_CLONING = True
    TTS_MODEL_DIR = Path(
        os.environ.get(
            "AHSAN_TTS_MODEL_DIR",
            f"{MODEL_CACHE_ROOT}/local_tts_{TTS_PROVIDER}",
        )
    )
    TTS_FALLBACK_MODEL_DIR = Path(
        os.environ.get(
            "AHSAN_TTS_FALLBACK_MODEL_DIR",
            f"{MODEL_CACHE_ROOT}/local_tts_{TTS_PROVIDER}_fallback",
        )
    )


_configure_local_tts_provider()

AUDIO_RATE = 48_000
SEPARATION_OVERLAP_SEC = 6.0
SEPARATION_CHUNK_MINUTES = float(
    os.environ.get("AHSAN_SEPARATION_CHUNK_MINUTES", "0.5")
)
if not 0.1 <= SEPARATION_CHUNK_MINUTES <= 60:
    raise ValueError("AHSAN_SEPARATION_CHUNK_MINUTES must be between 0.1 and 60.")
DIARIZATION_OVERLAP_SEC = 20.0
DIARIZATION_SAMPLE_RATE = 16_000
DIARIZATION_COSINE_THRESHOLD = 0.68
TTS_SAMPLE_RATE = 24_000
# Quality-gated source-speaker cloning contract (studio upgrade).
CLONE_FALLBACK_TO_NAMED_VOICE = (
    os.environ.get("AHSAN_CLONE_FALLBACK_TO_NAMED_VOICE", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
CLONE_MIN_CLEAN_SEC = 3.5
CLONE_MAX_REF_CLIPS = 5
CLONE_PURITY_THRESHOLD = 12.0
CLONE_EMBEDDING_CONSISTENCY_MIN = 0.55
CLONE_ALIGN_REF_WITH_WHISPER = (
    os.environ.get("AHSAN_CLONE_ALIGN_REF_WITH_WHISPER", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
CLONE_MODEL_ID = os.environ.get("AHSAN_CLONE_MODEL_ID", "k2-fsa/OmniVoice")
VOICE_REFERENCE_MIN_SEC = CLONE_MIN_CLEAN_SEC
VOICE_REFERENCE_MAX_SEC = 9.0
VOICE_REFERENCE_FRAGMENT_MIN_SEC = 0.7
VOICE_REFERENCE_FALLBACK_MIN_SEC = 0.4
VOICE_REFERENCE_STITCH_MAX_SEC = 7.5
VOICE_REFERENCE_CROSSFADE_MS = 50
VOICE_REFERENCE_SNR_WARNING_DB = 12.0
VOICE_REFERENCE_INSTRUCT_FALLBACK_SEC = 1.0
VOICE_REFERENCE_BANDPASS_LOW_HZ = 120
VOICE_REFERENCE_BANDPASS_HIGH_HZ = 7500
VOICE_REFERENCE_MAX_BACKGROUND_DBFS = -26.0
VOICE_REFERENCE_PEAK_DBFS = -3.0
TTS_GENERATION_STEPS = 32
AUTO_REGENERATE_SILENT_TTS = (
    os.environ.get("AHSAN_AUTO_REGENERATE_SILENT_TTS", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
TTS_SILENCE_REGENERATION_ATTEMPTS = 5
ENABLE_TTS_SPEECH_QA = (
    os.environ.get("AHSAN_ENABLE_TTS_SPEECH_QA", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
TTS_QA_REGENERATION_ATTEMPTS = 5
TTS_QA_RETRY_STEP_INCREMENT = 16
TRANSLATION_PROMPT_VERSION = 19
# --- Studio upgrade constants (audio_mixing_logic_spec / directive cycle 2) ---
# Stage 1 cascaded de-reverb subtraction (graceful fallback when model absent).
ENABLE_DEREVERB_SUBTRACTION = (
    os.environ.get("AHSAN_ENABLE_DEREVERB_SUBTRACTION", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
DEREVERB_MODEL_CANDIDATES = ("UVR-DeEcho-DeReverb.pth",)
# Stage 5 emotion-tag allowlist (anything bracketed outside this is stripped).
# Studio upgrade: bracketed emotion tags are filtered against the allowlist
# when ENABLE_MAYA2_EMOTION_TAGS is on (default); otherwise tags pass through.
ENABLE_MAYA2_EMOTION_TAGS = (
    os.environ.get("AHSAN_ENABLE_MAYA2_EMOTION_TAGS", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
MAYA2_EMOTION_TAG_ALLOWLIST = (
    "excited",
    "frustrated",
    "laughs",
    "sighs",
    "whispers",
)
try:
    import json as _json
    _allow_raw = os.environ.get("AHSAN_MAYA2_EMOTION_TAG_ALLOWLIST", "").strip()
    if _allow_raw:
        MAYA2_EMOTION_TAG_ALLOWLIST = tuple(
            str(tag) for tag in _json.loads(_allow_raw) if str(tag).strip()
        )
except Exception:
    pass
# Maya2 source-actor cloning knobs (icl_spk conditioning; additive request
# metadata consumed by Maya2Provider when VOICE_CLONING=True).
MAYA2_ENABLE_CLONING = (
    os.environ.get("AHSAN_MAYA2_ENABLE_CLONING", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
MAYA2_CLONE_CONDITIONING_MODE = (
    os.environ.get("AHSAN_MAYA2_CLONE_CONDITIONING_MODE", "icl_spk").strip()
    or "icl_spk"
)
MAYA2_ALLOW_CROSS_LINGUAL_CLONE = (
    os.environ.get("AHSAN_MAYA2_ALLOW_CROSS_LINGUAL_CLONE", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
# Maya2 raw-output quality (user profile): clean DC/50 Hz hum off every raw
# take and re-render trembling takes at a new seed (max two retries). Pitch
# shifting stays OFF for Maya2 by default: named voices already differ per
# speaker, and phase-vocoder shifting warbled the raw clips. Both reversible
# via AHSAN_ENABLE_MAYA2_RAW_CLEANUP / AHSAN_MAYA2_ENABLE_PITCH_SHIFT.
MAYA2_ENABLE_PITCH_SHIFT = (
    os.environ.get("AHSAN_MAYA2_ENABLE_PITCH_SHIFT", "0").strip().lower()
    in {"1", "true", "yes", "on"}
)
ENABLE_MAYA2_RAW_CLEANUP = (
    os.environ.get("AHSAN_ENABLE_MAYA2_RAW_CLEANUP", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
# Stage 6 quality-gated cloning thresholds (active whenever VOICE_CLONING=True).
CLONE_PURITY_THRESHOLD_DB = CLONE_PURITY_THRESHOLD
CLONE_EMBEDDING_CONSISTENCY_MIN = 0.55
CLONE_REFERENCE_MIN_SEC = 3.5
CLONE_REFERENCE_MAX_SEC = 9.0
# Stage 9 ghost-bleed suppression for non-verbal passthrough outside laughs.
GHOST_BLEED_DB = -18.0
# Stage 9 auto TTS-to-background clarity margin (clamped 0-6 dB).
AUTO_TTS_BACKGROUND_MARGIN_DB = 5.0
# Stage 6 QA reports for run adf0c19f83d787b0 showed Indic-Speak clips
# 1.73x-2.40x longer than their subtitle slots. The old 1.15 ceiling left
# them overlapping the next line, which sounds like garbled/trembling speech.
# FFmpeg atempo chains (2.0 x 1.2) compress up to 2.5x without the
# librosa phase vocoder's metallic artifacts.
# AUDIO-REALISM AUDIT: 2.5x speed-up and 0.88x slowdown produced obvious
# speech artifacts. Keep a narrow, prosody-safe range and let Stage 7 fall
# back to centered/serialized placement rather than extreme stretching.
def _safe_bounded_float(
    name: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    """Read a finite, bounded float from the environment without raising."""
    try:
        value = float(os.environ.get(name, str(default)))
        if not math.isfinite(value):
            raise ValueError(f"{name} is not finite")
        return float(min(maximum, max(minimum, value)))
    except Exception as exc:
        print(
            f"AUDIO_CLEANUP_WARNING: invalid {name}; using {default}: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return float(default)


def _safe_value_float(
    value: object,
    default: float,
    minimum: float,
    maximum: float,
    label: str,
) -> float:
    """Convert/clamp one run-config value; malformed values never abort a run."""
    try:
        candidate = float(value)  # type: ignore[arg-type]
        if not math.isfinite(candidate):
            raise ValueError(f"{label} is not finite")
        return float(min(maximum, max(minimum, candidate)))
    except Exception as exc:
        print(
            f"AUDIO_CLEANUP_WARNING: invalid {label}; using {default}: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return float(default)


def _ramp_ms(name: str, default: float) -> float:
    """Bounded millisecond ramp with a non-breaking fallback to its default."""
    try:
        value = float(os.environ.get(name, str(default)))
        if not math.isfinite(value):
            raise ValueError(f"{name} is not finite")
        if not 0.0 <= value <= 5000.0:
            raise ValueError(f"{name} must be between 0 and 5000 ms")
        return value
    except Exception as exc:
        print(
            f"AUDIO_CLEANUP_WARNING: invalid {name}; using {default} ms: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return float(default)


# AUDIO CLEANUP / MIX AUDIT FINDINGS
# Stage 6 used a 115 Hz, 6th-order high-pass with no exception guard; Stage 9
# applied no dialogue high-pass, used a 0.89 dialogue volume, only 3 dB of
# sidechain ducking, and could boost a low-level room-tone window to -48 dBFS.
# The new defaults use a gentle 80 Hz TTS filter, a 75 Hz dialogue filter,
# modest TTS presence gain, strong 8 dB smooth ducking, linear -16 LUFS normalization,
# and explicit true-peak/sample-peak safety. All audio DSP has a finite fallback.
try:
    # Studio bounds: 0.92-1.18. Avoid harsh compression that strains
    # formants and swallows consonants; never exceed 1.18.
    MAX_TTS_STRETCH = min(
        1.18,
        max(1.0, float(os.environ.get("AHSAN_MAX_TTS_STRETCH", "1.18"))),
    )
    MIN_TTS_STRETCH = min(
        1.0,
        max(0.92, float(os.environ.get("AHSAN_MIN_TTS_STRETCH", "0.92"))),
    )
except Exception:
    MAX_TTS_STRETCH = 1.18
    MIN_TTS_STRETCH = 0.92
MAX_TTS_CHUNK_CHARACTERS = 120
TTS_CHUNK_PAUSE_MS = 90

# TTS/dialogue cleanup and relative loudness. All values are clamped.
TTS_HIGHPASS_HZ = _safe_bounded_float("AHSAN_TTS_HIGHPASS_HZ", 95.0, 60.0, 100.0)
DIALOGUE_HIGHPASS_HZ = _safe_bounded_float(
    "AHSAN_DIALOGUE_HIGHPASS_HZ", 85.0, 60.0, 100.0
)
TTS_PRESENCE_GAIN = _safe_bounded_float(
    "AHSAN_TTS_PRESENCE_GAIN", 1.12, 0.80, 1.35
)
TTS_PRESENCE_TREBLE_DB = _safe_bounded_float(
    "AHSAN_TTS_PRESENCE_TREBLE_DB", 1.0, 0.0, 2.0
)

# Forensic mastering fixes (dubbing_audit_report.json on 1.mp4): TTS clip
# compression, presence boost, and auto TTS-vs-background gain so linear
# loudnorm can reach -16.0 LUFS from a -19.3 LUFS pre-master.
ENABLE_TTS_COMPRESSION = (
    os.environ.get("AHSAN_ENABLE_TTS_COMPRESSION", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
TTS_COMPRESSION_THRESHOLD_DB = _safe_bounded_float(
    "AHSAN_TTS_COMPRESSION_THRESHOLD_DB", -24.0, -60.0, -6.0
)
TTS_COMPRESSION_RATIO = _safe_bounded_float(
    "AHSAN_TTS_COMPRESSION_RATIO", 2.6, 1.0, 12.0
)
TTS_PRESENCE_BOOST_DB = _safe_bounded_float(
    "AHSAN_TTS_PRESENCE_BOOST_DB", 1.1, -6.0, 6.0
)
# Narrow mains-hum notch frequency (audit: +4.5 dB 150 Hz excess; Q=25 ==
# ffmpeg bandreject=f=150:width_type=h:w=6). Env-overridable per directive.
MAINS_HUM_HZ = _safe_bounded_float(
    "AHSAN_MAINS_HUM_HZ", 150.0, 100.0, 180.0
)

# ==========================================================================
# Theatrical studio realism (Round 11) - ten additive OTT/Netflix engines.
# Every flag defaults ON and is env-overridable; disabling a flag reverts the
# matching engine to the exact pre-Round-11 behaviour (helpers no-op).
# ==========================================================================
def _theatrical_flag(name: str, default: str = "1") -> bool:
    return os.environ.get(f"AHSAN_{name}", default).strip().lower() in {
        "1", "true", "yes", "on",
    }


ENABLE_ROOM_REVERB_MATCHING = _theatrical_flag("ENABLE_ROOM_REVERB_MATCHING")
ENABLE_PROSODY_CONTOUR_TRANSFER = _theatrical_flag("ENABLE_PROSODY_CONTOUR_TRANSFER")
ENABLE_HONORIFIC_LEDGER = _theatrical_flag("ENABLE_HONORIFIC_LEDGER")
ENABLE_SPECTRAL_DUCKING = _theatrical_flag("ENABLE_SPECTRAL_DUCKING", "0")  # User profile: OFF
ENABLE_BREATH_SYNTHESIS = _theatrical_flag("ENABLE_BREATH_SYNTHESIS")
ENABLE_PERSPECTIVE_FILTERING = _theatrical_flag("ENABLE_PERSPECTIVE_FILTERING")
ENABLE_MORAE_BUDGETING = _theatrical_flag("ENABLE_MORAE_BUDGETING")
ENABLE_CROWD_PASSTHROUGH = _theatrical_flag("ENABLE_CROWD_PASSTHROUGH")
ENABLE_PHONETIC_LEXICON = _theatrical_flag("ENABLE_PHONETIC_LEXICON")
ENABLE_DRAMATIC_RERANKING = _theatrical_flag("ENABLE_DRAMATIC_RERANKING")
DRAMATIC_RERANK_CANDIDATES = int(
    _safe_bounded_float("AHSAN_DRAMATIC_RERANK_CANDIDATES", 2.0, 1.0, 4.0)
)

# ==========================================================================
# Theatrical post-production (Round 12) - eight Dolby/IMAX-grade engines.
# Every flag defaults ON and is env-overridable; disabling a flag reverts the
# matching engine to the exact pre-Round-12 behaviour (helpers no-op).
# ==========================================================================
ENABLE_SPATIAL_STEREO_PANNING = _theatrical_flag("ENABLE_SPATIAL_STEREO_PANNING")
ENABLE_SERIES_CONTINUITY_VAULT = _theatrical_flag("ENABLE_SERIES_CONTINUITY_VAULT")
ENABLE_SCENE_DYNAMIC_LOUDNESS = _theatrical_flag("ENABLE_SCENE_DYNAMIC_LOUDNESS")
ENABLE_VOCAL_EFFORT_EQ = _theatrical_flag("ENABLE_VOCAL_EFFORT_EQ")
ENABLE_PLOSIVE_TRANSIENT_ALIGN = _theatrical_flag("ENABLE_PLOSIVE_TRANSIENT_ALIGN")
ENABLE_IDIOM_POLISH_GATE = _theatrical_flag("ENABLE_IDIOM_POLISH_GATE")
ENABLE_ADAPTIVE_DEESSER = _theatrical_flag("ENABLE_ADAPTIVE_DEESSER")
ENABLE_STEREO_AMBIENCE_WIDTH = _theatrical_flag("ENABLE_STEREO_AMBIENCE_WIDTH")
SERIES_VAULT_DIR = os.environ.get(
    "AHSAN_SERIES_VAULT_DIR", "/kaggle/working/ahsan_dub/series_vault"
).strip() or "/kaggle/working/ahsan_dub/series_vault"
ENABLE_AUTO_TTS_BG_GAIN = (
    os.environ.get("AHSAN_ENABLE_AUTO_TTS_BG_GAIN", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
TTS_TARGET_BG_MARGIN_DB = _safe_bounded_float(
    "AHSAN_TTS_TARGET_BG_MARGIN_DB", 7.5, 0.0, 20.0  # User profile: 7.5 (ducking off)
)
TTS_AUTO_GAIN_MAX_DB = _safe_bounded_float(
    "AHSAN_TTS_AUTO_GAIN_MAX_DB", 9.0, 0.0, 24.0  # User profile: 9.0 (ducking off)
)
TTS_VOCAL_GAIN_DB = _safe_bounded_float(
    "AHSAN_TTS_VOCAL_GAIN_DB", 0.0, -24.0, 24.0
)
TTS_TARGET_LOUDNESS_LUFS = _safe_bounded_float(
    "AHSAN_TTS_TARGET_LOUDNESS_LUFS", -16.0, -24.0, -10.0
)
BACKGROUND_DUCK_DEPTH_DB = _safe_bounded_float(
    "AHSAN_BACKGROUND_DUCK_DEPTH_DB", 0.0, 0.0, 10.0  # User profile: ducking OFF
)
# Ghost-bleed suppression (cycle 2 stage 9): original-speech residue in the
# background bed is pulled down by 18 dB.
ORIGINAL_SPEECH_SUPPRESSION_DB = _safe_bounded_float(
    "AHSAN_ORIGINAL_SPEECH_SUPPRESSION_DB", 18.0, 0.0, 24.0
)
ENABLE_ORIGINAL_SPEECH_SUPPRESSION = True
ENABLE_BACKGROUND_SIDECHAIN_DUCKING = False  # User profile: ducking OFF
ENABLE_CONTINUOUS_ROOM_TONE = (
    os.environ.get("AHSAN_CONTINUOUS_ROOM_TONE", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
ENABLE_NONVERBAL_VOCAL_PASSTHROUGH = (
    os.environ.get("AHSAN_NONVERBAL_VOCAL_PASSTHROUGH", "1").strip().lower()
    in {"1", "true", "yes", "on"}
)
ORIGINAL_SPEECH_ACTIVITY_THRESHOLD_DBFS = -40.0
ORIGINAL_SPEECH_MASK_DILATION_MS = 200
ORIGINAL_SPEECH_VAD_DILATION_MS = 150

# Fade the background back in slowly, in the dB domain, so music does not
# jump up at a line ending. Slower attack/release + a short hold avoids the
# abrupt pumping caused by a deep, fast gate.
ORIGINAL_SPEECH_SUPPRESSION_ATTACK_MS = _ramp_ms(
    "AHSAN_SUPPRESSION_ATTACK_MS", 140.0
)
ORIGINAL_SPEECH_SUPPRESSION_HOLD_MS = _ramp_ms(
    "AHSAN_SUPPRESSION_HOLD_MS", 180.0
)
ORIGINAL_SPEECH_SUPPRESSION_RELEASE_MS = _ramp_ms(
    "AHSAN_SUPPRESSION_RELEASE_MS", 650.0
)
BACKGROUND_DUCK_HOLD_MS = _ramp_ms("AHSAN_DUCK_HOLD_MS", 220.0)
BACKGROUND_DUCK_ATTACK_MS = _ramp_ms("AHSAN_BACKGROUND_DUCK_ATTACK_MS", 180.0)
BACKGROUND_DUCK_RELEASE_MS = _ramp_ms("AHSAN_BACKGROUND_DUCK_RELEASE_MS", 650.0)
SILERO_VAD_MODEL_VERSION = "silero-vad==6.2.0"
SILERO_VAD_THRESHOLD = 0.35
DIALOGUE_MIN_GAP_MS = _ramp_ms("AHSAN_DIALOGUE_MIN_GAP_MS", 70.0)
DIALOGUE_BOUNDARY_FADE_MS = 15
# Episode-assurance configuration (see audit doc): diarization bounds, natural
# inter-segment turn gap/padding, timing-overrun thresholds and two-pass
# loudness normalization. All bounded, non-breaking, env-overridable.
MIN_SPEAKERS = int(os.environ.get("AHSAN_MIN_SPEAKERS", "1"))
if MIN_SPEAKERS < 1:
    MIN_SPEAKERS = 1
MAX_SPEAKERS = int(os.environ.get("AHSAN_MAX_SPEAKERS", os.environ.get("AHSAN_MAX_CHARACTER_VOICES", "25")))
if not 1 <= MAX_SPEAKERS <= 32:
    raise ValueError("AHSAN_MAX_SPEAKERS must be between 1 and 32.")
if MAX_SPEAKERS < MIN_SPEAKERS:
    MAX_SPEAKERS = MIN_SPEAKERS
INTER_SEGMENT_GAP_MS = _ramp_ms("AHSAN_INTER_SEGMENT_GAP_MS", 70.0)
SEGMENT_PADDING_MS = _ramp_ms("AHSAN_SEGMENT_PADDING_MS", 0.0)
TIMING_OVERRUN_MAX_RATIO = _safe_bounded_float(
    "AHSAN_TIMING_OVERRUN_MAX_RATIO", 1.10, 1.0, 5.0
)
TIMING_OVERRUN_MAX_SECONDS = _safe_bounded_float(
    "AHSAN_TIMING_OVERRUN_MAX_SECONDS", 0.15, 0.0, 10.0
)
LOUDNESS_TWO_PASS = os.environ.get("AHSAN_LOUDNESS_TWO_PASS", "1").strip().lower() in {
    "1", "true", "yes", "on",
}
# Never boost near-silent dialogue beyond this many dB during two-pass normalization.
LOUDNESS_MAX_REBOOST_DB = _safe_bounded_float(
    "AHSAN_LOUDNESS_MAX_REBOOST_DB", 12.0, 0.0, 30.0
)
# Natural turn gaps for the episode pacing pass (defaults mirror DIALOGUE_MIN_GAP_MS).
TURN_GAP_MS = _ramp_ms("AHSAN_TURN_GAP_MS", 70.0)
TURN_GAP_MIN_MS = _ramp_ms("AHSAN_TURN_GAP_MIN_MS", 45.0)
ENDING_PADDING_MS = _ramp_ms("AHSAN_ENDING_PADDING_MS", 0.0)
TEXT_NORMALIZE_ABBREV = os.environ.get("AHSAN_TEXT_NORMALIZE_ABBREV", "1").strip().lower() in {
    "1", "true", "yes", "on",
}
ROOM_TONE_WINDOW_SEC = 1.5
# Room tone is only attenuated to this ceiling; quiet windows are never boosted.
ROOM_TONE_TARGET_DBFS = _safe_bounded_float(
    "AHSAN_ROOM_TONE_TARGET_DBFS", -49.0, -70.0, -30.0
)
ROOM_TONE_LOOP_CROSSFADE_MS = 20
SPEECH_ACTIVITY_THRESHOLD_DBFS = -45.0
EARLY_REFLECTION_MS = 20
EARLY_REFLECTION_WET = 0.08
ECHO_ROOM_REVERB_WET = _safe_bounded_float("AHSAN_ECHO_ROOM_WET", 0.0, 0.0, 1.0)
TARGET_LOUDNESS_LUFS = _safe_bounded_float(
    "AHSAN_TARGET_LOUDNESS_LUFS", -16.0, -24.0, -10.0
)
FINAL_TRUE_PEAK_DBTP = _safe_bounded_float(
    "AHSAN_FINAL_TRUE_PEAK_DBTP", -1.5, -3.0, -0.5
)
FINAL_PEAK_LIMIT = _safe_bounded_float(
    "AHSAN_FINAL_PEAK_LIMIT", 0.891, 0.70, 0.99
)
FINAL_LOUDNESS = str(int(round(TARGET_LOUDNESS_LUFS)))
try:
    MAX_CHARACTER_VOICES = int(os.environ.get("AHSAN_MAX_CHARACTER_VOICES", "25"))
except ValueError as exc:
    raise ValueError("AHSAN_MAX_CHARACTER_VOICES must be a positive integer.") from exc
if MAX_CHARACTER_VOICES < 1:
    raise ValueError("AHSAN_MAX_CHARACTER_VOICES must be a positive integer.")
FINAL_AUDIO_BITRATE = str(
    int(
        round(
            _safe_bounded_float(
                "AHSAN_FINAL_AUDIO_BITRATE_KBPS", 256.0, 128.0, 320.0
            )
        )
    )
) + "k"
ENABLE_VISUAL_LIPSYNC = (
    os.environ.get("AHSAN_VISUAL_LIPSYNC", "0").strip().lower()
    in {"1", "true", "yes", "on"}
)
MUSE_TALK_VERSION = "1.5"
MUSE_TALK_COMMIT = os.environ.get(
    "AHSAN_MUSETALK_COMMIT",
    "c7513c27150a86d8c11222a5058940269fd06196",
)
MUSE_TALK_REPO = Path(
    os.environ.get("AHSAN_MUSETALK_REPO", "/kaggle/working/models/MuseTalk-src")
)
MUSE_TALK_MODELS_DIR = Path(
    os.environ.get("AHSAN_MUSETALK_MODELS_DIR", "/kaggle/working/models")
)
MUSE_TALK_PYTHON = Path(
    os.environ.get("AHSAN_MUSETALK_PYTHON", "/tmp/musetalk-env/bin/python")
)
GFPGAN_MODEL_PATH = Path(
    os.environ.get("AHSAN_GFPGAN_MODEL_PATH", "/tmp/models/GFPGANv1.4.pth")
)
ACTIVE_SPEAKER_APERTURE_STD_MIN = 0.012
ACTIVE_SPEAKER_SCORE_MARGIN = 1.25
MUSE_TALK_FACE_EMA_ALPHA = 0.65
MUSE_TALK_LOWER_FACE_MASK_SIGMA = 17.0
MUSE_TALK_SPEECH_THRESHOLD_DBFS = -45.0
MUSE_TALK_SPEECH_PADDING_FRAMES = 4
MUSE_TALK_SPEECH_FADE_FRAMES = 4
GFPGAN_RESTORE_WEIGHT = 0.65
LIPSYNC_ENGINE = "Audio-Only / Skip Stage 10"
ENABLE_GFPGAN_RESTORATION = LIPSYNC_ENGINE == "MuseTalk 1.5 + GFPGAN"
MUSE_TALK_ACTIVE_SPEAKER_GATING = False
GPU_EXECUTION_MODE = "dual"

RESUME = os.environ.get("AHSAN_RESUME", "1").strip().lower() in {"1", "true", "yes", "on"}
USE_VOCAL_SEPARATION = os.environ.get("AHSAN_USE_VOCAL_SEPARATION", "1") == "1"
MAX_WORKING_GB = float(os.environ.get("AHSAN_MAX_WORKING_GB", "40"))
MAX_OUTPUT_GB = float(os.environ.get("AHSAN_MAX_OUTPUT_GB", "18"))
if not 0 < MAX_WORKING_GB <= 60:
    raise ValueError("AHSAN_MAX_WORKING_GB must be in (0, 60].")
if not 0 < MAX_OUTPUT_GB < MAX_WORKING_GB:
    raise ValueError(
        "AHSAN_MAX_OUTPUT_GB must be positive and smaller than the working budget."
    )
try:
    RUN_MODE = int(os.environ.get("AHSAN_RUN_MODE", "0").strip())
except ValueError as exc:
    raise ValueError(
        "AHSAN_RUN_MODE must be 0 (full episode), 2 (10 minutes), "
        "3 (smoke test), or 4 (custom range)."
    ) from exc
if RUN_MODE not in (0, 2, 3, 4):
    raise ValueError(
        "AHSAN_RUN_MODE must be 0 (full episode), 2 (10 minutes), "
        "3 (smoke test), or 4 (custom range)."
    )
PREVIEW_10_MIN = RUN_MODE == 2
PREVIEW_DURATION_SEC = 10 * 60
RANDOM_SMOKE_TEST = RUN_MODE == 3
RANDOM_SMOKE_DURATION_SEC = 60

STAGE_DIRS = {
    "separation": WORK_ROOT / "stage1",
    "prepare": WORK_ROOT / "stage2",
    "diarization": WORK_ROOT / "stage3",
    "profile": WORK_ROOT / "stage4",
    "translation": WORK_ROOT / "stage5",
    "tts": WORK_ROOT / "stage6",
    "alignment": WORK_ROOT / "stage7",
    "restore": WORK_ROOT / "stage8",
    "mix": WORK_ROOT / "stage9",
    "render": WORK_ROOT / "stage10",
}


# --- Start-from-stage override -------------------------------------------------
# Normal resume already skips stages whose checkpoints are valid.  This
# override exists for the "a later stage produced bad output" case (e.g. a
# Stage 7 bug silently mixed silence): pick a stage and every earlier stage
# is reused as-is from disk while that stage onward always reruns, even if
# its checkpoint looks valid.  Set via the AHSAN_START_FROM_STAGE env var
# (preset at the top of the Kaggle cell) or the run_config.json key
# "start_from_stage" (run_config wins).  0/off (default) = normal resume.
STAGE_ORDER = (
    "stage1_separation",
    "stage2_prepare",
    "stage3_diarization",
    "stage4_character_profiles",
    "stage5_context_translation",
    "stage6_tts",
    "stage7_alignment",
    "stage8_resample",
    "stage9_sidechain_mix",
    "stage10_musetalk_visual_lipsync",
)
_START_FROM_STAGE_ALIASES = {
    "separation": 1,
    "separate": 1,
    "prepare": 2,
    "diarization": 3,
    "diarize": 3,
    "diarise": 3,
    "profile": 4,
    "profiles": 4,
    "profiling": 4,
    "characters": 4,
    "translation": 5,
    "translate": 5,
    "tts": 6,
    "alignment": 7,
    "align": 7,
    "restore": 8,
    "resample": 8,
    "mix": 9,
    "render": 10,
    "lipsync": 10,
    "lip_sync": 10,
}
_START_FROM_STAGE_OFF = frozenset(("", "off", "none", "normal", "0"))


def normalize_start_from_stage(value: object) -> int:
    """Normalize a START_FROM_STAGE setting to 0 (off) or a stage number 1-10.

    Accepts ints, numeric strings, full stage keys ("stage7_alignment"),
    "stage7"-style names, and friendly aliases ("tts", "align", ...).
    Raises ValueError on anything else so a typo fails fast at startup
    instead of silently running (or skipping) the wrong stages.
    """
    if value is None:
        return 0
    if isinstance(value, bool):
        raise ValueError(
            f"Invalid START_FROM_STAGE {value!r}: use 0/off, a number 1-10, "
            "a stage key like 'stage7_alignment', or an alias like 'tts'/'align'."
        )
    if isinstance(value, int):
        number = value
    elif isinstance(value, float):
        if not float(value).is_integer():
            raise ValueError(
                f"Invalid START_FROM_STAGE {value!r}: stage numbers are whole "
                "numbers 0 (off) or 1-10."
            )
        number = int(value)
    else:
        text = str(value).strip().lower().replace("-", "_").replace(" ", "_")
        if text in _START_FROM_STAGE_OFF:
            return 0
        if text in STAGE_ORDER:
            return STAGE_ORDER.index(text) + 1
        suffix = text[5:].lstrip("_") if text.startswith("stage") else ""
        if suffix.isdigit():
            number = int(suffix)
        elif text.isdigit():
            number = int(text)
        elif text in _START_FROM_STAGE_ALIASES:
            return _START_FROM_STAGE_ALIASES[text]
        else:
            raise ValueError(
                f"Invalid START_FROM_STAGE {value!r}: use 0/off, a number "
                "1-10, a stage key like 'stage7_alignment', or an alias "
                "like 'tts'/'align'/'mix'/'render'."
            )
    if not 0 <= number <= 10:
        raise ValueError(
            f"Invalid START_FROM_STAGE {value!r}: stage number must be "
            "0 (off) or between 1 and 10."
        )
    return number


def start_from_stage_decision(stage_key: object, start_from: object = None) -> str:
    """Return "off", "skip", or "run" for *stage_key* under the override.

    "skip" = reuse previous outputs without running; "run" = always rerun
    (a valid checkpoint is overridden); "off" = normal checkpoint behaviour.
    Unknown stage keys always return "off" so future stages are unaffected.
    """
    target = (
        normalize_start_from_stage(start_from)
        if start_from is not None
        else int(START_FROM_STAGE or 0)
    )
    if not target:
        return "off"
    try:
        stage_no = STAGE_ORDER.index(str(stage_key)) + 1
    except ValueError:
        return "off"
    return "skip" if stage_no < target else "run"


START_FROM_STAGE = normalize_start_from_stage(
    os.environ.get("AHSAN_START_FROM_STAGE", "")
)


# --- Production P2: run-config key validation (report-first) ---
# Unknown top-level keys usually mean a stale run_config.json from an
# older cell.  Default: warn only.  AHSAN_STRICT_RUN_CONFIG=1 fails fast.
_RUN_CONFIG_KNOWN_KEYS = frozenset((
    "acoustic_character_profiling",
    "active_speaker_gating",
    "auto_generate_subtitles",
    "background_duck_depth_db",
    "background_sidechain_ducking",
    "clone_embedding_consistency_min",
    "clone_fallback_to_named_voice",
    "clone_purity_threshold",
    "continuous_room_tone",
    "cross_cultural_model",
    "dialogue_highpass_hz",
    "dramatic_rerank_candidates",
    "duck_attack_ms",
    "duck_hold_ms",
    "duck_lookahead_ms",
    "duck_release_ms",
    "echo_room_reverb_wet",
    "enable_adaptive_audio_thresholds",
    "enable_adaptive_deesser",
    "enable_adaptive_scene_roomtone",
    "enable_adaptive_speaker_dynamics",
    "enable_addressee_gaze_tracking",
    "enable_aspiration_protect_stretch",
    "enable_auto_tts_bg_gain",
    "enable_av_diarization_merge",
    "enable_backchannel_reactions",
    "enable_batch_scene_translation",
    "enable_breath_synthesis",
    "enable_builtin_quality_audit",
    "enable_cadence_intonation_polish",
    "enable_catchphrase_consistency_lock",
    "enable_chant_singing_passthrough",
    "enable_character_gravity_eq",
    "enable_clone_drift_guard",
    "enable_closeup_mouth_transient",
    "enable_codec_headroom_guard",
    "enable_conspiracy_intimacy_mode",
    "enable_crosstalk_weaving",
    "enable_crowd_passthrough",
    "enable_decoupled_idiom_translation",
    "enable_disk_watermark_guard",
    "enable_dramatic_reranking",
    "enable_dual_gpu_translation",
    "enable_dynamic_vocal_pocket_eq",
    "enable_early_reflection_glue",
    "enable_elastic_pause_warping",
    "enable_emotional_arc_memory",
    "enable_focus_word_emphasis",
    "enable_formant_anchoring",
    "enable_formant_brightness_guard",
    "enable_frame_pts_drift_lock",
    "enable_gpu_separator_package",
    "enable_harmonic_bleed_guard",
    "enable_hindi_urdu_register_guard",
    "enable_honorific_ledger",
    "enable_idiom_polish_gate",
    "enable_indic_nasal_clarity",
    "enable_interclause_cadence_sculptor",
    "enable_intra_line_tempo_curve",
    "enable_kinship_title_consistency",
    "enable_lip_anchor_lexical_choice",
    "enable_lip_motion_diarization",
    "enable_maya2_emotion_tags",
    "enable_maya2_raw_cleanup",
    "enable_mic_proximity_matching",
    "enable_micro_cadence_stabilizer",
    "enable_mixed_emotion_conditioning",
    "enable_morae_budgeting",
    "enable_multi_speaker_balance",
    "enable_music_sfx_stem_ducking",
    "enable_nonverbal_vocal_passthrough",
    "enable_occlusion_acoustic_filter",
    "enable_perspective_filtering",
    "enable_phase_coherent_dsp_fallback",
    "enable_phonetic_lexicon",
    "enable_plosive_pop_guard",
    "enable_plosive_transient_align",
    "enable_prosody_contour_transfer",
    "enable_psychoacoustic_limiter",
    "enable_punctuation_pause_pacing",
    "enable_qa_melody_coupling",
    "enable_rhetorical_prosody_tagger",
    "enable_rival_voice_contrast",
    "enable_room_reverb_matching",
    "enable_scene_ambience_dissolve",
    "enable_scene_cut_acoustic_reset",
    "enable_scene_dynamic_loudness",
    "enable_semantic_fidelity_gate",
    "enable_series_continuity_vault",
    "enable_source_dub_comparison",
    "enable_spatial_stereo_panning",
    "enable_spectral_ducking",
    "enable_spoken_particle_enrichment",
    "enable_stage6_vram_isolation",
    "enable_stereo_ambience_width",
    "enable_strict_vault_embedding_lock",
    "enable_subtitle_audio_sync_gate",
    "enable_syllable_nucleus_warping",
    "enable_syntactic_lip_reordering",
    "enable_tail_warble_trimmer",
    "enable_terminal_glottal_decay",
    "enable_tts_compression",
    "enable_turn_taking_momentum",
    "enable_unified_dsp_graph",
    "enable_video_diarization",
    "enable_vocal_effort_eq",
    "enable_vocal_state_timbre_shift",
    "enable_vocal_strain_simulator",
    "enable_vocoder_ring_tamer",
    "enable_voiceover_intimacy_filter",
    "enable_whisper_breathiness_shaper",
    "enable_zero_crossing_splice",
    "end_time_sec",
    "ending_padding_ms",
    "features",
    "final_peak_limit",
    "final_true_peak_dbtp",
    "force_continuous_room_tone",
    "ghost_bleed_suppression",
    "gpu_mode",
    "inter_segment_gap_ms",
    "lipsync_engine",
    "llm_model",
    "loudness_max_reboost_db",
    "loudness_two_pass",
    "mains_hum_hz",
    "max_speakers",
    "max_tts_stretch",
    "maya2_auto_voice_cast",
    "maya2_clone_conditioning_mode",
    "maya2_enable_cloning",
    "maya2_enable_pitch_shift",
    "maya2_log_generate_input",
    "maya2_normalize_text",
    "maya2_repetition_penalty",
    "maya2_sanitize_dialogue",
    "maya2_save_raw_output",
    "maya2_temperature",
    "maya2_top_k",
    "maya2_top_p",
    "maya2_voice",
    "maya2_voice_overrides",
    "min_speakers",
    "min_tts_stretch",
    "nllb_translation_model",
    "nonverbal_vocal_passthrough",
    "original_speech_attenuation_db",
    "output_dir",
    "overrun_ladder",
    "parler_style_prompt",
    "room_tone_target_dbfs",
    "run_mode",
    "segment_padding_ms",
    "separator_model",
    "series_vault_dir",
    "silent_tts_retries",
    "sooktam2_default_ref_text",
    "sooktam2_default_ref_wav",
    "source_language",
    "source_vocals_wav",
    "speaker_diarization",
    "start_from_stage",
    "start_time_sec",
    "subtitle_file",
    "suppression_release_ms",
    "target_language",
    "target_loudness_lufs",
    "text_normalize_abbrev",
    "timing_overrun_max_ratio",
    "timing_overrun_max_seconds",
    "translation",
    "translation_backend",
    "translation_load_in_4bit",
    "translation_qwen_size",
    "tts_auto_gain_max_db",
    "tts_backend",
    "tts_compression_ratio",
    "tts_compression_threshold_db",
    "tts_device",
    "tts_dry_run",
    "tts_highpass_hz",
    "tts_language",
    "tts_presence_boost_db",
    "tts_presence_gain",
    "tts_presence_treble_db",
    "tts_provider",
    "tts_reference_language",
    "tts_sanity_dir",
    "tts_speech_qa",
    "tts_target_bg_margin_db",
    "turn_gap_min_ms",
    "turn_gap_ms",
    "veena_4bit",
    "video_file",
    "visual_lipsync",
    "vocal_separation",
    "voice_cloning",
))


def _unknown_run_config_keys(run_config: object) -> list[str]:
    try:
        if not isinstance(run_config, dict):
            return []
        return sorted(
            str(key)
            for key in run_config.keys()
            if str(key) not in _RUN_CONFIG_KNOWN_KEYS
        )
    except Exception:
        return []


def _validate_run_config_keys(run_config: object, config_path: object = "") -> list[str]:
    unknown = _unknown_run_config_keys(run_config)
    if unknown:
        message = (
            "Unknown run_config key(s) in " + str(config_path) + ": " + ", ".join(unknown)
        )
        if os.environ.get("AHSAN_STRICT_RUN_CONFIG", "").strip().lower() in {
            "1", "true", "yes", "on"
        }:
            raise ValueError(message)
        print(f"WARNING: {message} (ignored; set AHSAN_STRICT_RUN_CONFIG=1 to fail).", flush=True)
    return unknown


def _apply_run_config() -> None:
    global VIDEO_NAME, SUBTITLE_NAME, OUTPUT_ROOT, SOURCE_LANGUAGE
    global TARGET_LANGUAGE, TARGET_LANGUAGE_NAME, CHARACTER_GLOSSARY
    global RUN_MODE, PREVIEW_10_MIN, RANDOM_SMOKE_TEST
    global CUSTOM_START_SEC, CUSTOM_END_SEC, VOCAL_SEPARATION_MODEL
    global ORIGINAL_SPEECH_SUPPRESSION_DB, ENABLE_ORIGINAL_SPEECH_SUPPRESSION
    global ENABLE_BACKGROUND_SIDECHAIN_DUCKING, ENABLE_CONTINUOUS_ROOM_TONE
    global ENABLE_NONVERBAL_VOCAL_PASSTHROUGH, ECHO_ROOM_REVERB_WET
    global FINAL_LOUDNESS, MAX_CHARACTER_VOICES, TRANSLATION_MODEL
    global TRANSLATION_QWEN_SIZE, CROSS_CULTURAL_MODEL
    global TTS_BACKEND, TTS_MODEL, TTS_MODEL_REVISION, TTS_FALLBACK_BACKEND
    global TTS_FALLBACK_MODEL, TTS_FALLBACK_MODEL_REVISION
    global TTS_USES_VOICE_CLONING, AUTO_REGENERATE_SILENT_TTS, VOICE_CLONING
    global TTS_PROVIDER, TTS_LANGUAGE, PARLER_STYLE_PROMPT
    global TTS_SILENCE_REGENERATION_ATTEMPTS, ENABLE_TTS_SPEECH_QA
    global ENABLE_VISUAL_LIPSYNC, ENABLE_GFPGAN_RESTORATION, LIPSYNC_ENGINE
    global MUSE_TALK_ACTIVE_SPEAKER_GATING
    global GPU_EXECUTION_MODE, STAGE_FEATURES, AUTO_GENERATE_SUBTITLES
    global USE_VOCAL_SEPARATION, RESUME, START_FROM_STAGE, TTS_MODEL_DIR, TTS_FALLBACK_MODEL_DIR
    global BACKGROUND_DUCK_DEPTH_DB, BACKGROUND_DUCK_ATTACK_MS
    global BACKGROUND_DUCK_RELEASE_MS, BACKGROUND_DUCK_HOLD_MS
    global MIN_SPEAKERS, MAX_SPEAKERS, INTER_SEGMENT_GAP_MS, SEGMENT_PADDING_MS
    global TIMING_OVERRUN_MAX_RATIO, TIMING_OVERRUN_MAX_SECONDS
    global LOUDNESS_TWO_PASS, LOUDNESS_MAX_REBOOST_DB
    global TURN_GAP_MS, TURN_GAP_MIN_MS, ENDING_PADDING_MS, TEXT_NORMALIZE_ABBREV
    global ORIGINAL_SPEECH_SUPPRESSION_RELEASE_MS
    global TTS_HIGHPASS_HZ, DIALOGUE_HIGHPASS_HZ, TTS_PRESENCE_GAIN
    global TTS_PRESENCE_TREBLE_DB, TARGET_LOUDNESS_LUFS
    global FINAL_TRUE_PEAK_DBTP, FINAL_PEAK_LIMIT, ROOM_TONE_TARGET_DBFS

    config_path = os.environ.get("AHSAN_RUN_CONFIG", "").strip()
    if not config_path:
        return
    path = Path(config_path)
    if not path.is_file():
        raise FileNotFoundError(f"Run configuration does not exist: {path}")
    try:
        run_config = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid run configuration JSON in {path}: {exc}") from exc
    if not isinstance(run_config, dict):
        raise ValueError("run_config.json must contain a JSON object.")
    _validate_run_config_keys(run_config, path)

    VIDEO_NAME = str(run_config.get("video_file", VIDEO_NAME) or "").strip()
    SUBTITLE_NAME = str(run_config.get("subtitle_file", SUBTITLE_NAME) or "").strip()
    AUTO_GENERATE_SUBTITLES = bool(run_config.get("auto_generate_subtitles", False))
    OUTPUT_ROOT = Path(run_config.get("output_dir") or OUTPUT_ROOT)
    SOURCE_LANGUAGE = str(run_config.get("source_language", SOURCE_LANGUAGE)).strip().lower()

    target_language = str(run_config.get("target_language", TARGET_LANGUAGE)).strip().lower()
    if target_language not in SUPPORTED_TARGET_LANGUAGES:
        raise ValueError(
            f"Unsupported target language {target_language!r}; choose 'ur' or 'hi'."
        )
    TARGET_LANGUAGE = target_language
    TARGET_LANGUAGE_NAME = SUPPORTED_TARGET_LANGUAGES[target_language][0]
    CHARACTER_GLOSSARY = (
        HINDI_CHARACTER_GLOSSARY if target_language == "hi" else URDU_CHARACTER_GLOSSARY
    )
    # Keep TTS language strictly synchronized with the (possibly overridden)
    # target language, and re-select the default provider for the new language.
    TTS_LANGUAGE = TARGET_LANGUAGE
    os.environ["AHSAN_TTS_LANGUAGE"] = TARGET_LANGUAGE
    if not _EXPLICIT_PROVIDER_RAW:
        TTS_PROVIDER = "indic_parler" if TARGET_LANGUAGE == "ur" else "maya2"
    elif TARGET_LANGUAGE not in _PROVIDER_SUPPORTED_LANGUAGES.get(TTS_PROVIDER, frozenset()):
        raise ValueError(
            f"TTS provider {TTS_PROVIDER!r} does not support TARGET_LANGUAGE="
            f"{TARGET_LANGUAGE!r}; pick an Urdu-capable provider or set "
            "AHSAN_TARGET_LANGUAGE to 'hi'."
        )
    if not os.environ.get("AHSAN_PARLER_STYLE_PROMPT", "").strip():
        PARLER_STYLE_PROMPT = _default_parler_style_prompt(TARGET_LANGUAGE)

    mode = str(run_config.get("run_mode", "smoke_test")).strip().lower()
    mode_values = {
        "full": 0,
        "preview_10min": 2,
        "custom": 4,
        "smoke_test": 3,
    }
    if mode not in mode_values:
        raise ValueError(
            "run_mode must be 'full', 'preview_10min', 'custom', or 'smoke_test'."
        )
    RUN_MODE = mode_values[mode]
    PREVIEW_10_MIN = RUN_MODE == 2
    RANDOM_SMOKE_TEST = RUN_MODE == 3
    if RUN_MODE == 4:
        try:
            CUSTOM_START_SEC = float(run_config.get("start_time_sec", 0))
            CUSTOM_END_SEC = float(run_config.get("end_time_sec", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "Custom time range requires finite end_time_sec > start_time_sec >= 0."
            ) from exc
        if (
            not math.isfinite(CUSTOM_START_SEC)
            or not math.isfinite(CUSTOM_END_SEC)
            or CUSTOM_START_SEC < 0
            or CUSTOM_END_SEC <= CUSTOM_START_SEC
        ):
            raise ValueError(
                "Custom time range requires finite end_time_sec > start_time_sec >= 0."
            )
    else:
        CUSTOM_START_SEC = 0.0
        CUSTOM_END_SEC = 0.0

    model_names = {
        "BS-RoFormer": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "HTDemucs-FT": "htdemucs_ft.yaml",
    }
    VOCAL_SEPARATION_MODEL = model_names.get(
        str(run_config.get("separator_model", "BS-RoFormer")),
        VOCAL_SEPARATION_MODEL,
    )
    features = run_config.get("features", {})
    if not isinstance(features, dict):
        raise ValueError("run_config.json 'features' must be a JSON object.")
    STAGE_FEATURES = {
        str(name): bool(enabled) for name, enabled in features.items()
    }
    USE_VOCAL_SEPARATION = STAGE_FEATURES.get("vocal_separation", True)
    ENABLE_ORIGINAL_SPEECH_SUPPRESSION = STAGE_FEATURES.get(
        "ghost_bleed_suppression", True
    )
    ORIGINAL_SPEECH_SUPPRESSION_DB = _safe_value_float(
        abs(_safe_value_float(
            run_config.get("original_speech_attenuation_db", -14.0),
            -14.0,
            -24.0,
            0.0,
            "original_speech_attenuation_db",
        )),
        ORIGINAL_SPEECH_SUPPRESSION_DB,
        0.0,
        24.0,
        "original_speech_suppression_db",
    )
    ENABLE_BACKGROUND_SIDECHAIN_DUCKING = STAGE_FEATURES.get(
        "background_sidechain_ducking", False
    )
    ENABLE_CONTINUOUS_ROOM_TONE = bool(
        run_config.get(
            "force_continuous_room_tone",
            run_config.get("continuous_room_tone", False),
        )
    )
    ENABLE_NONVERBAL_VOCAL_PASSTHROUGH = bool(
        run_config.get("nonverbal_vocal_passthrough", False)
    )
    # Audio cleanup / mix parameters are optional and individually clamped.
    # A malformed value logs a warning and keeps the safe default instead of
    # aborting the full pipeline.
    BACKGROUND_DUCK_DEPTH_DB = _safe_value_float(
        run_config.get("background_duck_depth_db", BACKGROUND_DUCK_DEPTH_DB),
        BACKGROUND_DUCK_DEPTH_DB,
        0.0,
        8.0,
        "background_duck_depth_db",
    )
    ORIGINAL_SPEECH_SUPPRESSION_RELEASE_MS = _safe_value_float(
        run_config.get(
            "suppression_release_ms", ORIGINAL_SPEECH_SUPPRESSION_RELEASE_MS
        ),
        ORIGINAL_SPEECH_SUPPRESSION_RELEASE_MS,
        0.0,
        5000.0,
        "suppression_release_ms",
    )
    BACKGROUND_DUCK_HOLD_MS = _safe_value_float(
        run_config.get("duck_hold_ms", BACKGROUND_DUCK_HOLD_MS),
        BACKGROUND_DUCK_HOLD_MS,
        0.0,
        5000.0,
        "duck_hold_ms",
    )
    BACKGROUND_DUCK_ATTACK_MS = _safe_value_float(
        run_config.get("duck_attack_ms", BACKGROUND_DUCK_ATTACK_MS),
        BACKGROUND_DUCK_ATTACK_MS,
        0.0,
        5000.0,
        "duck_attack_ms",
    )
    BACKGROUND_DUCK_RELEASE_MS = _safe_value_float(
        run_config.get("duck_release_ms", BACKGROUND_DUCK_RELEASE_MS),
        BACKGROUND_DUCK_RELEASE_MS,
        0.0,
        5000.0,
        "duck_release_ms",
    )
    TTS_HIGHPASS_HZ = _safe_value_float(
        run_config.get("tts_highpass_hz", TTS_HIGHPASS_HZ),
        TTS_HIGHPASS_HZ,
        60.0,
        100.0,
        "tts_highpass_hz",
    )
    DIALOGUE_HIGHPASS_HZ = _safe_value_float(
        run_config.get("dialogue_highpass_hz", DIALOGUE_HIGHPASS_HZ),
        DIALOGUE_HIGHPASS_HZ,
        60.0,
        100.0,
        "dialogue_highpass_hz",
    )
    TTS_PRESENCE_GAIN = _safe_value_float(
        run_config.get("tts_presence_gain", TTS_PRESENCE_GAIN),
        TTS_PRESENCE_GAIN,
        0.80,
        1.35,
        "tts_presence_gain",
    )
    TTS_PRESENCE_TREBLE_DB = _safe_value_float(
        run_config.get("tts_presence_treble_db", TTS_PRESENCE_TREBLE_DB),
        TTS_PRESENCE_TREBLE_DB,
        0.0,
        2.0,
        "tts_presence_treble_db",
    )
    FINAL_TRUE_PEAK_DBTP = _safe_value_float(
        run_config.get("final_true_peak_dbtp", FINAL_TRUE_PEAK_DBTP),
        FINAL_TRUE_PEAK_DBTP,
        -3.0,
        -0.5,
        "final_true_peak_dbtp",
    )
    FINAL_PEAK_LIMIT = _safe_value_float(
        run_config.get("final_peak_limit", FINAL_PEAK_LIMIT),
        FINAL_PEAK_LIMIT,
        0.70,
        0.99,
        "final_peak_limit",
    )
    ROOM_TONE_TARGET_DBFS = _safe_value_float(
        run_config.get("room_tone_target_dbfs", ROOM_TONE_TARGET_DBFS),
        ROOM_TONE_TARGET_DBFS,
        -70.0,
        -30.0,
        "room_tone_target_dbfs",
    )
    if "echo_room_reverb_wet" in run_config:
        ECHO_ROOM_REVERB_WET = _safe_value_float(
            run_config["echo_room_reverb_wet"],
            ECHO_ROOM_REVERB_WET,
            0.0,
            1.0,
            "echo_room_reverb_wet",
        )
    elif STAGE_FEATURES.get("synthetic_room_reverb", False):
        ECHO_ROOM_REVERB_WET = 0.0
    else:
        ECHO_ROOM_REVERB_WET = 0.0
    TARGET_LOUDNESS_LUFS = _safe_value_float(
        run_config.get("target_loudness_lufs", TARGET_LOUDNESS_LUFS),
        TARGET_LOUDNESS_LUFS,
        -24.0,
        -10.0,
        "target_loudness_lufs",
    )
    FINAL_LOUDNESS = str(int(round(TARGET_LOUDNESS_LUFS)))
    MAX_CHARACTER_VOICES = int(run_config.get("max_speakers", MAX_CHARACTER_VOICES))
    if not 1 <= MAX_CHARACTER_VOICES <= 25:
        raise ValueError("max_speakers must be between 1 and 25.")

    MIN_SPEAKERS = int(run_config.get("min_speakers", MIN_SPEAKERS) or MIN_SPEAKERS)
    if MIN_SPEAKERS < 1:
        MIN_SPEAKERS = 1
    MAX_SPEAKERS = int(run_config.get("max_speakers", MAX_SPEAKERS) or MAX_SPEAKERS)
    if not 1 <= MAX_SPEAKERS <= 32:
        raise ValueError("max_speakers must be between 1 and 32.")
    if MAX_SPEAKERS < MIN_SPEAKERS:
        MAX_SPEAKERS = MIN_SPEAKERS
    if isinstance(run_config.get("inter_segment_gap_ms"), (int, float)):
        INTER_SEGMENT_GAP_MS = _safe_value_float(run_config["inter_segment_gap_ms"], INTER_SEGMENT_GAP_MS, 0.0, 2000.0, "inter_segment_gap_ms")
    if isinstance(run_config.get("segment_padding_ms"), (int, float)):
        SEGMENT_PADDING_MS = _safe_value_float(run_config["segment_padding_ms"], SEGMENT_PADDING_MS, 0.0, 2000.0, "segment_padding_ms")
    if isinstance(run_config.get("timing_overrun_max_ratio"), (int, float)):
        TIMING_OVERRUN_MAX_RATIO = _safe_value_float(run_config["timing_overrun_max_ratio"], TIMING_OVERRUN_MAX_RATIO, 1.0, 5.0, "timing_overrun_max_ratio")
    if isinstance(run_config.get("timing_overrun_max_seconds"), (int, float)):
        TIMING_OVERRUN_MAX_SECONDS = _safe_value_float(run_config["timing_overrun_max_seconds"], TIMING_OVERRUN_MAX_SECONDS, 0.0, 10.0, "timing_overrun_max_seconds")
    if isinstance(run_config.get("loudness_two_pass"), bool):
        LOUDNESS_TWO_PASS = bool(run_config["loudness_two_pass"])
    if isinstance(run_config.get("loudness_max_reboost_db"), (int, float)):
        LOUDNESS_MAX_REBOOST_DB = _safe_value_float(run_config["loudness_max_reboost_db"], LOUDNESS_MAX_REBOOST_DB, 0.0, 30.0, "loudness_max_reboost_db")
    if isinstance(run_config.get("turn_gap_ms"), (int, float)):
        TURN_GAP_MS = _safe_value_float(run_config["turn_gap_ms"], TURN_GAP_MS, 0.0, 2000.0, "turn_gap_ms")
    if isinstance(run_config.get("turn_gap_min_ms"), (int, float)):
        TURN_GAP_MIN_MS = _safe_value_float(run_config["turn_gap_min_ms"], TURN_GAP_MIN_MS, 0.0, 2000.0, "turn_gap_min_ms")
    if isinstance(run_config.get("ending_padding_ms"), (int, float)):
        ENDING_PADDING_MS = _safe_value_float(run_config["ending_padding_ms"], ENDING_PADDING_MS, 0.0, 2000.0, "ending_padding_ms")
    if isinstance(run_config.get("text_normalize_abbrev"), bool):
        TEXT_NORMALIZE_ABBREV = bool(run_config["text_normalize_abbrev"])
    _llm_model = str(run_config.get("llm_model", TRANSLATION_MODEL) or TRANSLATION_MODEL).strip()
    if _llm_model:
        TRANSLATION_MODEL = _llm_model
    if isinstance(run_config.get("translation_qwen_size"), str) and run_config.get("translation_qwen_size", "").strip():
        TRANSLATION_QWEN_SIZE = _normalize_qwen_size(run_config.get("translation_qwen_size"))
    elif TRANSLATION_MODEL == QWEN_TRANSLATION_MODEL_7B:
        TRANSLATION_QWEN_SIZE = "7b"
    elif TRANSLATION_MODEL == QWEN_TRANSLATION_MODEL_14B:
        TRANSLATION_QWEN_SIZE = "14b"
    _cross_model = str(run_config.get("cross_cultural_model", "") or "").strip()
    if _cross_model and ("llm_model" not in run_config or _cross_model == TRANSLATION_MODEL):
        CROSS_CULTURAL_MODEL = _cross_model
    else:
        CROSS_CULTURAL_MODEL = TRANSLATION_MODEL

    selected_backend = str(run_config.get("tts_backend", "auto")).strip()
    if TTS_PROVIDER in LOCAL_TTS_PROVIDERS:
        # Local providers are authoritative. The legacy tts_backend field is
        # only a report/dashboard label; do not restore Indic-Speak/OmniVoice/
        # IndicF5 from an old run_config.json.
        pass
    else:
        backend_names = {
            "auto": None,
            "Auto: OmniVoice Hindi cloning / IndicF5 native; OmniVoice-Urdu for Urdu": None,
            "Auto: OmniVoice-Urdu for Urdu / IndicF5 for Hindi": None,
            "OmniVoice Multilingual": "omnivoice",
            "IndicF5": "indic_f5",
            "OmniVoice-Urdu-3h": "omnivoice_urdu",
            "Indic-Speak": "indic_speak",
        }
        backend = backend_names.get(selected_backend, selected_backend or None)
        if backend is None:
            if target_language == "hi":
                backend = (
                    "omnivoice"
                    if STAGE_FEATURES.get("voice_cloning", False)
                    else "indic_f5"
                )
            else:
                backend = "omnivoice_urdu"
        if backend == "indic_f5":
            TTS_BACKEND, TTS_MODEL, TTS_MODEL_REVISION = (
                "indic_f5", INDIC_F5_MODEL, INDIC_F5_REVISION
            )
        elif backend == "indic_speak":
            TTS_BACKEND, TTS_MODEL, TTS_MODEL_REVISION = (
                "indic_speak", INDIC_SPEAK_MODEL, INDIC_SPEAK_REVISION
            )
        elif backend in {"omnivoice", "omnivoice_urdu"}:
            is_urdu_native = backend == "omnivoice_urdu" or (
                backend == "omnivoice" and target_language == "ur"
            )
            TTS_BACKEND = "omnivoice"
            TTS_MODEL = URDU_CLONING_MODEL if is_urdu_native else HINDI_CLONING_MODEL
            TTS_MODEL_REVISION = (
                URDU_CLONING_REVISION if is_urdu_native else HINDI_CLONING_REVISION
            )
        else:
            raise ValueError(f"Unsupported TTS backend: {selected_backend!r}")

    TTS_USES_VOICE_CLONING = bool(VOICE_CLONING)
    STAGE_FEATURES["voice_cloning"] = bool(VOICE_CLONING)
    if TTS_BACKEND == "indic_speak":
        # Indic-Speak uses its own library of named voices; cloning is unavailable.
        TTS_USES_VOICE_CLONING = False
    if (
        target_language == "hi"
        and TTS_BACKEND == "indic_f5"
        and TTS_USES_VOICE_CLONING
    ):
        raise ValueError(
            "IndicF5 cannot use source-speaker references for Hindi voice cloning. "
            "Use the automatic or OmniVoice Multilingual backend for Hindi voice cloning, "
            "or disable voice cloning to use IndicF5's native Hindi prompt."
        )
    if target_language == "hi" and TTS_BACKEND == "indic_f5":
        TTS_FALLBACK_BACKEND = "omnivoice"
        TTS_FALLBACK_MODEL = HINDI_CLONING_MODEL
        TTS_FALLBACK_MODEL_REVISION = HINDI_CLONING_REVISION
    elif target_language == "hi":
        TTS_FALLBACK_BACKEND = None
        TTS_FALLBACK_MODEL = None
        TTS_FALLBACK_MODEL_REVISION = None
    else:
        TTS_FALLBACK_BACKEND = "omnivoice_fallback"
        TTS_FALLBACK_MODEL = HINDI_CLONING_MODEL
        TTS_FALLBACK_MODEL_REVISION = None
    TTS_MODEL_DIR = Path(
        os.environ.get("AHSAN_TTS_MODEL_DIR", f"{MODEL_CACHE_ROOT}/tts_{target_language}")
    )
    TTS_FALLBACK_MODEL_DIR = Path(
        os.environ.get(
            "AHSAN_TTS_FALLBACK_MODEL_DIR",
            f"{MODEL_CACHE_ROOT}/tts_{target_language}_fallback",
        )
    )
    AUTO_REGENERATE_SILENT_TTS = int(
        run_config.get("silent_tts_retries", TTS_SILENCE_REGENERATION_ATTEMPTS)
    ) > 0
    TTS_SILENCE_REGENERATION_ATTEMPTS = int(
        run_config.get("silent_tts_retries", TTS_SILENCE_REGENERATION_ATTEMPTS)
    )
    ENABLE_TTS_SPEECH_QA = STAGE_FEATURES.get("tts_speech_qa", True)
    LIPSYNC_ENGINE = str(
        run_config.get("lipsync_engine", "MuseTalk 1.5 + GFPGAN")
    ).strip()
    supported_lipsync_engines = {
        "MuseTalk 1.5 + GFPGAN",
        "MuseTalk 1.5 Fast",
        "Audio-Only / Skip Stage 10",
    }
    if LIPSYNC_ENGINE not in supported_lipsync_engines:
        raise ValueError(f"Unsupported lip-sync engine: {LIPSYNC_ENGINE!r}")
    ENABLE_GFPGAN_RESTORATION = LIPSYNC_ENGINE == "MuseTalk 1.5 + GFPGAN"
    ENABLE_VISUAL_LIPSYNC = (
        STAGE_FEATURES.get("visual_lipsync", True)
        and LIPSYNC_ENGINE != "Audio-Only / Skip Stage 10"
    )
    MUSE_TALK_ACTIVE_SPEAKER_GATING = STAGE_FEATURES.get(
        "active_speaker_gating", True
    )
    GPU_EXECUTION_MODE = (
        "single" if str(run_config.get("gpu_mode", "")).startswith("Single-GPU") else "dual"
    )
    RESUME = os.environ.get("AHSAN_RESUME", "0").strip().lower() in {
        "1", "true", "yes", "on"
    }
    if "start_from_stage" in run_config:
        try:
            START_FROM_STAGE = normalize_start_from_stage(
                run_config.get("start_from_stage")
            )
        except ValueError as exc:
            raise ValueError(f"Invalid run_config start_from_stage: {exc}") from exc

    # apply_run_config() can otherwise restore a legacy backend from
    # run_config.json; keep TTS_PROVIDER authoritative for Stage 6.
    _configure_local_tts_provider()
    # Re-assert the quality-gated source-actor cloning invariant after every
    # run-config override: cloning stays ENABLED with named-voice fallback,
    # and user-supplied reference inputs are preserved (never cleared).
    VOICE_CLONING = True
    _backend_now = str(globals().get("TTS_BACKEND", "") or "")
    TTS_USES_VOICE_CLONING = (
        VOICE_CLONING and _backend_now not in {"indic_f5", "indic_speak"}
    )
    STAGE_FEATURES["voice_cloning"] = bool(TTS_USES_VOICE_CLONING)
    for _key, _value in (
        ("AHSAN_VOICE_CLONING", "1" if VOICE_CLONING else "0"),
        ("AHSAN_TTS_USES_VOICE_CLONING", "1" if TTS_USES_VOICE_CLONING else "0"),
        ("AHSAN_SOURCE_VOCALS_WAV", str(SOURCE_VOCALS_WAV)),
        ("AHSAN_TTS_REFERENCE_LANGUAGE", str(TTS_REFERENCE_LANGUAGE)),
        ("AHSAN_SOOKTAM2_DEFAULT_REF_WAV", str(SOOKTAM2_DEFAULT_REF_WAV)),
        ("AHSAN_SOOKTAM2_DEFAULT_REF_TEXT", str(SOOKTAM2_DEFAULT_REF_TEXT)),
    ):
        os.environ[_key] = _value


CUSTOM_START_SEC = 0.0
CUSTOM_END_SEC = 0.0
AUTO_GENERATE_SUBTITLES = False
STAGE_FEATURES: dict[str, bool] = {}
_apply_run_config()


def set_run_directory(run_id: str) -> None:
    global WORK_ROOT
    WORK_ROOT = BASE_WORK_ROOT / "runs" / run_id
    STAGE_DIRS.clear()
    STAGE_DIRS.update(
        {
            "separation": WORK_ROOT / "stage1",
            "prepare": WORK_ROOT / "stage2",
            "diarization": WORK_ROOT / "stage3",
            "profile": WORK_ROOT / "stage4",
            "translation": WORK_ROOT / "stage5",
            "tts": WORK_ROOT / "stage6",
            "alignment": WORK_ROOT / "stage7",
            "restore": WORK_ROOT / "stage8",
            "mix": WORK_ROOT / "stage9",
            "render": WORK_ROOT / "stage10",
        }
    )

# Round-13 perceptual & speed realism flags (additive, env-overridable;
# default ON so the new engines run; OFF = exact pre-Round-13 behaviour).
def _tr13_flag(name: str, default: str = "1") -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default == "1"
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}

ENABLE_UNIFIED_DSP_GRAPH = _tr13_flag("AHSAN_ENABLE_UNIFIED_DSP_GRAPH")
ENABLE_EMOTIONAL_ARC_MEMORY = _tr13_flag("AHSAN_ENABLE_EMOTIONAL_ARC_MEMORY")
ENABLE_ELASTIC_PAUSE_WARPING = _tr13_flag("AHSAN_ENABLE_ELASTIC_PAUSE_WARPING")
ENABLE_FORMANT_ANCHORING = _tr13_flag("AHSAN_ENABLE_FORMANT_ANCHORING")
ENABLE_BATCH_SCENE_TRANSLATION = _tr13_flag("AHSAN_ENABLE_BATCH_SCENE_TRANSLATION")
ENABLE_CROSSTALK_WEAVING = _tr13_flag("AHSAN_ENABLE_CROSSTALK_WEAVING")
ENABLE_MUSIC_SFX_STEM_DUCKING = _tr13_flag("AHSAN_ENABLE_MUSIC_SFX_STEM_DUCKING", "0")  # User profile: OFF
ENABLE_BUILTIN_QUALITY_AUDIT = _tr13_flag("AHSAN_ENABLE_BUILTIN_QUALITY_AUDIT")

# Round-14 acoustic, linguistic & runtime reliability flags (additive,
# env-overridable; default ON so the new engines run; OFF = exact
# pre-Round-14 behavior).
def _tr14_flag(name: str, default: str = "1") -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default == "1"
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}

ENABLE_MIC_PROXIMITY_MATCHING = _tr14_flag("AHSAN_ENABLE_MIC_PROXIMITY_MATCHING")
ENABLE_CADENCE_INTONATION_POLISH = _tr14_flag("AHSAN_ENABLE_CADENCE_INTONATION_POLISH")
ENABLE_HINDI_URDU_REGISTER_GUARD = _tr14_flag("AHSAN_ENABLE_HINDI_URDU_REGISTER_GUARD")
ENABLE_ZERO_CROSSING_SPLICE = _tr14_flag("AHSAN_ENABLE_ZERO_CROSSING_SPLICE")
ENABLE_MULTI_SPEAKER_BALANCE = _tr14_flag("AHSAN_ENABLE_MULTI_SPEAKER_BALANCE")
ENABLE_PUNCTUATION_PAUSE_PACING = _tr14_flag("AHSAN_ENABLE_PUNCTUATION_PAUSE_PACING")
ENABLE_DISK_WATERMARK_GUARD = _tr14_flag("AHSAN_ENABLE_DISK_WATERMARK_GUARD")
ENABLE_SOURCE_DUB_COMPARISON = _tr14_flag("AHSAN_ENABLE_SOURCE_DUB_COMPARISON")

# Round-15 Stage 2-9 theatrical realism flags (additive, env-overridable;
# default ON so the new engines run; OFF = exact pre-Round-15 behavior).
def _tr15_flag(name: str, default: str = "1") -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default == "1"
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}

ENABLE_CHANT_SINGING_PASSTHROUGH = _tr15_flag("AHSAN_ENABLE_CHANT_SINGING_PASSTHROUGH", "0")  # User profile: OFF (lines must be dubbed, not skipped)
ENABLE_LIP_MOTION_DIARIZATION = _tr15_flag("AHSAN_ENABLE_LIP_MOTION_DIARIZATION")
ENABLE_VOICEOVER_INTIMACY_FILTER = _tr15_flag("AHSAN_ENABLE_VOICEOVER_INTIMACY_FILTER")
ENABLE_OCCLUSION_ACOUSTIC_FILTER = _tr15_flag("AHSAN_ENABLE_OCCLUSION_ACOUSTIC_FILTER")
ENABLE_RIVAL_VOICE_CONTRAST = _tr15_flag("AHSAN_ENABLE_RIVAL_VOICE_CONTRAST")
ENABLE_SEMANTIC_FIDELITY_GATE = _tr15_flag("AHSAN_ENABLE_SEMANTIC_FIDELITY_GATE")
ENABLE_MIXED_EMOTION_CONDITIONING = _tr15_flag("AHSAN_ENABLE_MIXED_EMOTION_CONDITIONING")
ENABLE_TAIL_WARBLE_TRIMMER = _tr15_flag("AHSAN_ENABLE_TAIL_WARBLE_TRIMMER")
ENABLE_FRAME_PTS_DRIFT_LOCK = _tr15_flag("AHSAN_ENABLE_FRAME_PTS_DRIFT_LOCK")
ENABLE_ADAPTIVE_SCENE_ROOMTONE = _tr15_flag("AHSAN_ENABLE_ADAPTIVE_SCENE_ROOMTONE")

# Round-16 Stage 2-9 cinematic finish flags (additive, env-overridable;
# default ON so the new engines run; OFF = exact pre-Round-16 behavior).
def _tr16_flag(name: str, default: str = "1") -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default == "1"
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}

ENABLE_SCENE_CUT_ACOUSTIC_RESET = _tr16_flag("AHSAN_ENABLE_SCENE_CUT_ACOUSTIC_RESET")
ENABLE_CLONE_DRIFT_GUARD = _tr16_flag("AHSAN_ENABLE_CLONE_DRIFT_GUARD")
ENABLE_LIP_ANCHOR_LEXICAL_CHOICE = _tr16_flag("AHSAN_ENABLE_LIP_ANCHOR_LEXICAL_CHOICE")
ENABLE_WHISPER_BREATHINESS_SHAPER = _tr16_flag("AHSAN_ENABLE_WHISPER_BREATHINESS_SHAPER")
ENABLE_INTERCLAUSE_CADENCE_SCULPTOR = _tr16_flag("AHSAN_ENABLE_INTERCLAUSE_CADENCE_SCULPTOR")
ENABLE_DYNAMIC_VOCAL_POCKET_EQ = _tr16_flag("AHSAN_ENABLE_DYNAMIC_VOCAL_POCKET_EQ")
ENABLE_CATCHPHRASE_CONSISTENCY_LOCK = _tr16_flag("AHSAN_ENABLE_CATCHPHRASE_CONSISTENCY_LOCK")
ENABLE_CODEC_HEADROOM_GUARD = _tr16_flag("AHSAN_ENABLE_CODEC_HEADROOM_GUARD")

# Round-17 Stage 2-9 actor-performance & psychoacoustic realism flags
# (additive, env-overridable; default ON so the new engines run; OFF =
# exact pre-Round-17 behavior).
def _tr17_flag(name: str, default: str = "1") -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default == "1"
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}

ENABLE_VOCAL_STRAIN_SIMULATOR = _tr17_flag("AHSAN_ENABLE_VOCAL_STRAIN_SIMULATOR", "0")  # User profile: OFF (FM flutter sounded like trembling)
ENABLE_TURN_TAKING_MOMENTUM = _tr17_flag("AHSAN_ENABLE_TURN_TAKING_MOMENTUM")
ENABLE_ASPIRATION_PROTECT_STRETCH = _tr17_flag("AHSAN_ENABLE_ASPIRATION_PROTECT_STRETCH")
ENABLE_CHARACTER_GRAVITY_EQ = _tr17_flag("AHSAN_ENABLE_CHARACTER_GRAVITY_EQ")
ENABLE_CONSPIRACY_INTIMACY_MODE = _tr17_flag("AHSAN_ENABLE_CONSPIRACY_INTIMACY_MODE")
ENABLE_VOCODER_RING_TAMER = _tr17_flag("AHSAN_ENABLE_VOCODER_RING_TAMER")
ENABLE_QA_MELODY_COUPLING = _tr17_flag("AHSAN_ENABLE_QA_MELODY_COUPLING")
ENABLE_ADAPTIVE_SPEAKER_DYNAMICS = _tr17_flag("AHSAN_ENABLE_ADAPTIVE_SPEAKER_DYNAMICS")

# Round-18 runtime-stability & optimization flags (additive, env-overridable;
# default ON so the new engines run; OFF = exact pre-Round-18 behavior).
def _tr18_flag(name: str, default: str = "1") -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default == "1"
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}

ENABLE_GPU_SEPARATOR_PACKAGE = _tr18_flag("AHSAN_ENABLE_GPU_SEPARATOR_PACKAGE")
ENABLE_STAGE6_VRAM_ISOLATION = _tr18_flag("AHSAN_ENABLE_STAGE6_VRAM_ISOLATION")
ENABLE_DECOUPLED_IDIOM_TRANSLATION = _tr18_flag("AHSAN_ENABLE_DECOUPLED_IDIOM_TRANSLATION")
ENABLE_ADAPTIVE_AUDIO_THRESHOLDS = _tr18_flag("AHSAN_ENABLE_ADAPTIVE_AUDIO_THRESHOLDS")
ENABLE_STRICT_VAULT_EMBEDDING_LOCK = _tr18_flag("AHSAN_ENABLE_STRICT_VAULT_EMBEDDING_LOCK")
ENABLE_PHASE_COHERENT_DSP_FALLBACK = _tr18_flag("AHSAN_ENABLE_PHASE_COHERENT_DSP_FALLBACK")

# Round-19 dialogue acting & Indic realism flags (additive, env-overridable;
# default ON so the new engines run; OFF = exact pre-Round-19 behavior).
def _tr19_flag(name: str, default: str = "1") -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default == "1"
    return str(raw).strip().lower() not in {"0", "false", "off", "no"}

ENABLE_INDIC_NASAL_CLARITY = _tr19_flag("AHSAN_ENABLE_INDIC_NASAL_CLARITY")
ENABLE_FOCUS_WORD_EMPHASIS = _tr19_flag("AHSAN_ENABLE_FOCUS_WORD_EMPHASIS")
ENABLE_TERMINAL_GLOTTAL_DECAY = _tr19_flag("AHSAN_ENABLE_TERMINAL_GLOTTAL_DECAY")
ENABLE_INTRA_LINE_TEMPO_CURVE = _tr19_flag("AHSAN_ENABLE_INTRA_LINE_TEMPO_CURVE")
ENABLE_CLOSEUP_MOUTH_TRANSIENT = _tr19_flag("AHSAN_ENABLE_CLOSEUP_MOUTH_TRANSIENT")
ENABLE_SPOKEN_PARTICLE_ENRICHMENT = _tr19_flag("AHSAN_ENABLE_SPOKEN_PARTICLE_ENRICHMENT")

# Round-20 broadcast polish / subtitle sync flags (additive, env-overridable;
# default ON so the new engines run; OFF = exact pre-Round-20 behavior).
def _tr20_flag(name: str, default: str = "1") -> bool:
    """Round-20 toggle: env AHSAN_{name} (default ON, mirrors _tr19_flag)."""
    try:
        raw = os.environ.get(name)
        if raw is None:
            return default == "1"
        return str(raw).strip().lower() not in {"0", "false", "off", "no"}
    except Exception:
        return True


ENABLE_BACKCHANNEL_REACTIONS = _tr20_flag("AHSAN_ENABLE_BACKCHANNEL_REACTIONS", "0")  # User profile: OFF
ENABLE_FORMANT_BRIGHTNESS_GUARD = _tr20_flag("AHSAN_ENABLE_FORMANT_BRIGHTNESS_GUARD")
ENABLE_KINSHIP_TITLE_CONSISTENCY = _tr20_flag("AHSAN_ENABLE_KINSHIP_TITLE_CONSISTENCY")
ENABLE_PLOSIVE_POP_GUARD = _tr20_flag("AHSAN_ENABLE_PLOSIVE_POP_GUARD")
ENABLE_SCENE_AMBIENCE_DISSOLVE = _tr20_flag("AHSAN_ENABLE_SCENE_AMBIENCE_DISSOLVE")
ENABLE_SUBTITLE_AUDIO_SYNC_GATE = _tr20_flag("AHSAN_ENABLE_SUBTITLE_AUDIO_SYNC_GATE")

# Round-21 deep-research realism flags (additive, env-overridable;
# default ON so the new engines run; OFF = exact pre-Round-21 behavior).
def _tr21_flag(name: str, default: str = "1") -> bool:
    """Round-21 toggle: env AHSAN_{name} (default ON, mirrors _tr20_flag)."""
    try:
        raw = os.environ.get(name)
        if raw is None:
            return default == "1"
        return str(raw).strip().lower() not in {"0", "false", "off", "no"}
    except Exception:
        return True


ENABLE_HARMONIC_BLEED_GUARD = _tr21_flag("AHSAN_ENABLE_HARMONIC_BLEED_GUARD")
ENABLE_RHETORICAL_PROSODY_TAGGER = _tr21_flag("AHSAN_ENABLE_RHETORICAL_PROSODY_TAGGER")
ENABLE_ADDRESSEE_GAZE_TRACKING = _tr21_flag("AHSAN_ENABLE_ADDRESSEE_GAZE_TRACKING")
ENABLE_VOCAL_STATE_TIMBRE_SHIFT = _tr21_flag("AHSAN_ENABLE_VOCAL_STATE_TIMBRE_SHIFT")
ENABLE_SYNTACTIC_LIP_REORDERING = _tr21_flag("AHSAN_ENABLE_SYNTACTIC_LIP_REORDERING")
ENABLE_MICRO_CADENCE_STABILIZER = _tr21_flag("AHSAN_ENABLE_MICRO_CADENCE_STABILIZER")
ENABLE_SYLLABLE_NUCLEUS_WARPING = _tr21_flag("AHSAN_ENABLE_SYLLABLE_NUCLEUS_WARPING")
ENABLE_EARLY_REFLECTION_GLUE = _tr21_flag("AHSAN_ENABLE_EARLY_REFLECTION_GLUE")
ENABLE_PSYCHOACOUSTIC_LIMITER = _tr21_flag("AHSAN_ENABLE_PSYCHOACOUSTIC_LIMITER")


# ---------------------------------------------------------------------------
# MAYA2-DIRECT MODE (master switch, evaluated last so it overrides the run
# configuration and every per-round flag above).  When on, every realism /
# enhancement ENABLE_* flag is forced off and the stages take their direct
# paths: Stage 6 = one raw Maya2 pass per line (no QA/silence regeneration,
# no cadence or duration stretch, no raw-take tremor retries); Stage 7 = each
# line placed at its subtitle start, unstretched; Stage 8 = resample only;
# Stage 9 = plain dialogue + background mix (no ducking, no suppression).
# Stage 10 (mux) is untouched.  Set AHSAN_MAYA2_DIRECT_ONLY=0 to restore the
# full realism chain.
# ---------------------------------------------------------------------------
MAYA2_DIRECT_ONLY = os.environ.get(
    "AHSAN_MAYA2_DIRECT_ONLY", "0"
).strip().lower() in {"1", "true", "yes", "on"}

# Structural (non-realism) switches that must keep their values.
_MAYA2_DIRECT_KEEP_FLAGS = frozenset({
    "ENABLE_DUAL_GPU_TRANSLATION",
    "ENABLE_VIDEO_DIARIZATION",
    "ENABLE_AV_DIARIZATION_MERGE",
    "ENABLE_DIARIZATION_PROFILING_AUDIT",
})

if MAYA2_DIRECT_ONLY:
    for _direct_name in list(globals()):
        if (
            _direct_name.startswith("ENABLE_")
            and _direct_name not in _MAYA2_DIRECT_KEEP_FLAGS
            and isinstance(globals()[_direct_name], bool)
        ):
            globals()[_direct_name] = False
    ENABLE_VISUAL_LIPSYNC = False
    print(
        "[maya2-direct] MAYA2_DIRECT_ONLY=1: all realism upgrades disabled; "
        "raw Maya2 TTS placed directly.",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Translation throughput (Stage 5).  Cues are translated in batches of
# TRANSLATION_BATCH_CUES per request; each request carries
# TRANSLATION_CONTEXT_CUES preceding SOURCE lines as read-only context
# (never translations, so two GPU workers never wait on each other).
# ---------------------------------------------------------------------------
TRANSLATION_BATCH_CUES = max(
    1, int(os.environ.get("AHSAN_TRANSLATION_BATCH_CUES", "30") or 30)
)
TRANSLATION_CONTEXT_CUES = max(
    0, int(os.environ.get("AHSAN_TRANSLATION_CONTEXT_CUES", "3") or 3)
)

# Pre-translated subtitles: SRT already in TARGET_LANGUAGE -> skip translation.
SUBTITLE_ALREADY_TRANSLATED = os.environ.get(
    "AHSAN_SUBTITLE_ALREADY_TRANSLATED", "0"
).strip().lower() in {"1", "true", "yes", "on"}
