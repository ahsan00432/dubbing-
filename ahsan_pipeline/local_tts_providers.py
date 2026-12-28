from __future__ import annotations

import hashlib
import importlib
import json
import importlib.util
import inspect
import math
import os
import re
import subprocess
import unicodedata
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf


LOCAL_TTS_PROVIDERS = frozenset({"maya2", "veena", "sooktam2", "indic_parler"})

_MAYA2_LANGUAGES = frozenset(
    {"as", "bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"}
)
# From maya-research/maya2-native voices/voices.json. Only Hindi-capable
# named voices are included; "Kayal" is en/ta only and is deliberately omitted.
_MAYA2_VOICES: tuple[tuple[str, str, frozenset[str]], ...] = (
    ("Ahana", "female", frozenset({"bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"})),
    ("Vaidehi", "female", frozenset({"bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"})),
    ("Malini", "female", frozenset({"bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"})),
    ("Charvi", "female", frozenset({"bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"})),
    ("Jahnavi", "female", frozenset({"bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "ta", "te"})),
    ("Nivedita", "female", frozenset({"en", "hi"})),
    ("Ishwari", "female", frozenset({"hi"})),
    ("Vrinda", "female", frozenset({"hi"})),
    ("Tanushree", "female", frozenset({"en", "hi"})),
    ("Anirban", "male", frozenset({"bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"})),
    ("Nakul", "male", frozenset({"bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"})),
    ("Vasant", "male", frozenset({"bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "ta", "te"})),
    ("Siddhant", "male", frozenset({"bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"})),
    ("Satvik", "male", frozenset({"bn", "en", "gu", "hi", "kn", "ml", "mr", "or", "pa", "ta", "te"})),
    ("Abhay", "male", frozenset({"en", "hi"})),
    ("Ritvik", "male", frozenset({"hi"})),
    ("Sreekar", "male", frozenset({"en", "hi", "te"})),
    ("Shaunak", "male", frozenset({"en", "hi"})),
    ("Akshat", "male", frozenset({"en", "hi"})),
)
_MAYA2_SPEAKER_VOICE_CACHE: dict[str, str] = {}
_VEENA_LANGUAGES = frozenset({"hi", "en"})
_SOOKTAM2_LANGUAGE_NAMES = {
    "hi": "hindi",
    "mr": "marathi",
    "gu": "gujarati",
    "ta": "tamil",
    "te": "telugu",
    "kn": "kannada",
    "bn": "bengali",
    "ml": "malayalam",
    "or": "odia",
    "ur": "urdu",
    "pa": "punjabi",
    "en": "english",
}
_INDIC_PARLER_LANGUAGES = frozenset(
    {
        "as", "bn", "bo", "doi", "en", "gu", "hi", "kn", "ks", "kok",
        "mai", "ml", "mni", "mr", "ne", "or", "pa", "sa", "sat", "sd",
        "ta", "te", "ur",
    }
)
_PROVIDER_LANGUAGES = {
    "maya2": _MAYA2_LANGUAGES,
    "veena": _VEENA_LANGUAGES,
    "sooktam2": frozenset(_SOOKTAM2_LANGUAGE_NAMES),
    "indic_parler": _INDIC_PARLER_LANGUAGES,
}
_PROVIDER_MODEL_IDS = {
    "maya2": "maya-research/maya2-native",
    "veena": "maya-research/Veena",
    "sooktam2": "bharatgenai/sooktam2",
    "indic_parler": "ai4bharat/indic-parler-tts",
}
_SOOKTAM2_FALLBACK_REF_TEXT = (
    "सर, मैं तब से यह कह रहा हूँ कि मैंने अपना टिकट कैंसल कर दिया है, "
    "लेकिन अब तक मेरे पैसे वापस नहीं आए हैं। आप इस मामले को देखेंगे भी या नहीं?"
)
_SANITY_TEXT_HI = "नमस्ते, यह एक संक्षिप्त हिंदी डबिंग जांच है।"
_SANITY_TEXT_UR = "السلام علیکم، یہ ایک مختصر اردو ڈبنگ ٹیسٹ ہے۔"
_SANITY_TEXT_EN = "Hello, this is a brief dubbing sanity check."


def _sanity_text(language: str = "hi") -> str:
    """Speakable sanity-check line for the selected target language."""
    lang = (language or "").strip().lower()
    if lang == "ur":
        return _SANITY_TEXT_UR
    if lang in {"en", "eng", "english"}:
        return _SANITY_TEXT_EN
    return _SANITY_TEXT_HI
_DEVANAGARI = "\u0900-\u097f"
_MAYA2_TERMINALS = "।.!?;॥؟۔"
_MAYA2_DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2015\u2212"


def _optional_env_float(name: str, low: float, high: float) -> float | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number between {low} and {high}.") from exc
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}; got {value!r}.")
    return value


def _optional_env_int(name: str, low: int, high: int) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer between {low} and {high}.") from exc
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}; got {value!r}.")
    return value


def prepare_maya2_dialogue_text(
    text: object,
    sanitize: bool = True,
    language: str = "hi",
) -> str:
    """Clean dialogue without heavy rewrites; never raises on unusual text.

    Findings: the previous helper appended a danda to every fragment and
    rewrote every Devanagari hyphen, which distorted short interjections and
    hyphenated names. This version removes control characters / manual named
    voice prefixes, caps pathological inputs, leaves short fragments alone,
    and only adds terminal punctuation to longer complete-looking lines.
    """
    try:
        raw = "" if text is None else str(text)
        raw = "".join(character for character in raw if character.isprintable() or character.isspace())
        prepared = unicodedata.normalize("NFC", raw)
        # Nukta-safe handling: unify decomposed Devanagari nukta sequences
        # (base + U+093C) to their precomposed forms (U+0958-U+095F) so all
        # downstream TTS/normalization sees one canonical representation.
        for _decomposed, _precomposed in (
            ("\u0915\u093c", "\u0958"),
            ("\u0916\u093c", "\u0959"),
            ("\u0917\u093c", "\u095a"),
            ("\u091c\u093c", "\u095b"),
            ("\u0921\u093c", "\u095c"),
            ("\u0922\u093c", "\u095d"),
            ("\u092b\u093c", "\u095e"),
            ("\u092c\u093c", "\u095f"),
        ):
            prepared = prepared.replace(_decomposed, _precomposed)
        prepared = " ".join(prepared.split())
        if len(prepared) > 600:
            clipped = prepared[:600].rsplit(" ", 1)[0].rstrip()
            prepared = clipped or prepared[:600]
            print(
                "AUDIO_REALISM_WARNING: Maya2 dialogue input exceeded 600 "
                "characters; truncated at a word boundary.",
                flush=True,
            )
        try:
            _voices = maya2_supported_voices(language or "hi")
            if _voices:
                voice_pattern = "|".join(re.escape(name) for name in _voices)
                prepared = re.sub(
                    rf"^\s*(?:{voice_pattern})\s*[:：-]\s*",
                    "",
                    prepared,
                    flags=re.IGNORECASE,
                )
        except Exception:
            pass
        # Emotion-tag allowlist (gated by ENABLE_MAYA2_EMOTION_TAGS): keep only
        # bracketed tags whose content is in MAYA2_EMOTION_TAG_ALLOWLIST; strip
        # every other bracketed tag. Disabled -> tags pass through untouched.
        try:
            from config import ENABLE_MAYA2_EMOTION_TAGS, MAYA2_EMOTION_TAG_ALLOWLIST

            if ENABLE_MAYA2_EMOTION_TAGS:
                _allowed = {
                    str(tag).strip().casefold()
                    for tag in MAYA2_EMOTION_TAG_ALLOWLIST
                }

                def _keep_emotion_tag(match: re.Match) -> str:
                    inner = match.group(1).strip()
                    cleaned = inner.casefold().rstrip("!.").strip()
                    return f"[{inner}]" if cleaned in _allowed else ""

                prepared = re.sub(
                    r"\[([^\[\]]{1,40})\]", _keep_emotion_tag, prepared
                )
                prepared = " ".join(prepared.split())
        except Exception:
            pass
        if not sanitize or not prepared:
            return prepared
        words = prepared.split()
        ends_like_fragment = prepared[-1] in ",;:-/—…" if prepared else True
        short_or_fragment = len(words) <= 3 or len(prepared) <= 14 or ends_like_fragment
        if not short_or_fragment:
            dash_class = re.escape(_MAYA2_DASHES)
            prepared = re.sub(
                rf"(?<=[{_DEVANAGARI}])[{dash_class}](?=[{_DEVANAGARI}])",
                ", ",
                prepared,
            )
            prepared = re.sub(r"(?:,\s*){2,}", ", ", prepared)
        prepared = re.sub(r"\s+([,.!?;:।॥])", r"\1", prepared)
        prepared = " ".join(prepared.split()).strip()
        stripped = prepared.rstrip()
        while stripped and stripped[-1] in "\"')]}":
            stripped = stripped[:-1]
        if (
            not short_or_fragment
            and len(words) >= 5
            and len(prepared) >= 24
            and stripped
            and stripped[-1] not in _MAYA2_TERMINALS
        ):
            prepared = stripped.rstrip(",;:") + "।"
        return prepared
    except Exception as exc:
        print(
            "AUDIO_REALISM_WARNING: Maya2 dialogue sanitizer failed; using "
            f"the original string: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return "" if text is None else str(text)


def maya2_text_safety(text: object, language: str = "hi") -> dict:
    """Report empty/mixed-script/replacement-character risk without raising."""
    try:
        raw = "" if text is None else str(text)
        cleaned = " ".join(unicodedata.normalize("NFC", raw).split())
        letters = [character for character in cleaned if character.isalpha()]
        devanagari = sum(1 for character in letters if 0x0900 <= ord(character) <= 0x097F)
        latin = sum(1 for character in letters if "LATIN" in unicodedata.name(character, ""))
        replacement = "\ufffd" in cleaned
        speakable = any(character.isalnum() for character in cleaned)
        arabic = sum(1 for character in letters if 0x0600 <= ord(character) <= 0x06FF)
        lang = language.lower()
        script_mix = bool(latin and (devanagari or arabic))
        # Hindi must use Devanagari; Urdu must use Arabic/Urdu script (not Devanagari/Latin).
        if lang in {"hi", "hindi"}:
            no_target_script = bool(letters and not devanagari)
            target_script_reason = "no_devanagari_script"
        elif lang in {"ur", "urdu"}:
            no_target_script = bool(letters and not arabic)
            target_script_reason = "no_urdu_script"
        else:
            no_target_script = False
            target_script_reason = ""
        safe = bool(speakable and not replacement and not no_target_script)
        reason = ""
        if not speakable:
            reason = "empty_or_punctuation_only"
        elif replacement:
            reason = "unicode_replacement_character"
        elif no_target_script:
            reason = target_script_reason
        elif script_mix:
            reason = "mixed_script_warning"
        return {
            "safe": safe,
            "reason": reason,
            "cleaned": cleaned,
            "devanagari_letters": devanagari,
            "latin_letters": latin,
            "mixed_script": script_mix,
            "length": len(cleaned),
        }
    except Exception as exc:
        return {
            "safe": False,
            "reason": f"text_safety_exception:{type(exc).__name__}",
            "cleaned": "" if text is None else str(text),
            "error": str(exc),
        }


@dataclass(frozen=True)
class LocalTTSConfig:
    provider: str
    language: str
    device: str
    maya2_voice: str
    maya2_auto_voice_cast: bool
    maya2_voice_overrides: dict[str, str]
    maya2_normalize_text: bool
    maya2_sanitize_dialogue: bool
    maya2_save_raw_output: bool
    maya2_temperature: float | None
    maya2_top_k: int | None
    maya2_top_p: float | None
    maya2_repetition_penalty: float | None
    maya2_enable_pitch_shift: bool
    maya2_raw_cleanup: bool
    veena_4bit: bool
    parler_style_prompt: str
    sanity_dir: str
    model_dir: Path
    pipeline_sample_rate: int

    @classmethod
    def from_env(cls) -> "LocalTTSConfig":
        _explicit_provider = os.environ.get("AHSAN_TTS_PROVIDER", "").strip().lower()
        language = (
            os.environ.get("AHSAN_TTS_LANGUAGE", "").strip().lower()
            or os.environ.get("AHSAN_TARGET_LANGUAGE", "").strip().lower()
            or "hi"
        )
        if not _explicit_provider:
            # Default to the Hindi-capable Maya2 for Indic/Hindi targets, and
            # to an Urdu-capable provider for ur (Maya2 does not support ur).
            provider = "indic_parler" if language == "ur" else "maya2"
        else:
            provider = _explicit_provider
        if provider not in LOCAL_TTS_PROVIDERS:
            raise ValueError(
                "AHSAN_TTS_PROVIDER must be 'maya2', 'veena', 'sooktam2', "
                f"or 'indic_parler'; got {provider!r}."
            )
        if language not in _PROVIDER_LANGUAGES[provider]:
            raise ValueError(
                f"TTS_LANGUAGE={language!r} is not supported by {provider!r}."
            )
        device = os.environ.get("AHSAN_TTS_DEVICE", "cuda").strip() or "cuda"
        maya2_voice = os.environ.get("AHSAN_MAYA2_VOICE", "").strip() or (
            "" if language == "ur" else "Ahana"
        )
        _supported_voices = maya2_supported_voices(language)
        if _supported_voices and maya2_voice not in _supported_voices:
            print(
                f"AUDIO_REALISM_WARNING: Unsupported Maya2 voice {maya2_voice!r}; "
                "using the first supported voice.",
                flush=True,
            )
            maya2_voice = "Ahana" if "Ahana" in _supported_voices else _supported_voices[0]
        elif not _supported_voices:
            # No named Maya2 voices for this target language (e.g. ur); keep an
            # empty voice rather than inventing a Hindi-only fallback.
            maya2_voice = ""
        maya2_auto_voice_cast = _env_flag("AHSAN_MAYA2_AUTO_VOICE_CAST", True)
        raw_voice_overrides = os.environ.get(
            "AHSAN_MAYA2_VOICE_OVERRIDES", "{}"
        ).strip() or "{}"
        try:
            parsed_voice_overrides = json.loads(raw_voice_overrides)
        except (TypeError, ValueError):
            print(
                "WARNING: AHSAN_MAYA2_VOICE_OVERRIDES is not valid JSON; ignoring it.",
                flush=True,
            )
            parsed_voice_overrides = {}
        if not isinstance(parsed_voice_overrides, dict):
            parsed_voice_overrides = {}
        maya2_voice_overrides = {
            str(key).strip().casefold(): str(value).strip()
            for key, value in parsed_voice_overrides.items()
            if isinstance(key, str) and isinstance(value, str)
        }
        maya2_normalize_text = _env_flag("AHSAN_MAYA2_NORMALIZE_TEXT", False)
        maya2_sanitize_dialogue = _env_flag("AHSAN_MAYA2_SANITIZE_DIALOGUE", True)
        maya2_save_raw_output = _env_flag("AHSAN_MAYA2_SAVE_RAW_OUTPUT", True)
        maya2_temperature = _optional_env_float("AHSAN_MAYA2_TEMPERATURE", 0.05, 2.0)
        maya2_top_k = _optional_env_int("AHSAN_MAYA2_TOP_K", 1, 2049)
        maya2_top_p = _optional_env_float("AHSAN_MAYA2_TOP_P", 1e-6, 1.0)
        maya2_repetition_penalty = _optional_env_float(
            "AHSAN_MAYA2_REPETITION_PENALTY", 0.0, 5.0
        )
        maya2_enable_pitch_shift = _env_flag("AHSAN_MAYA2_ENABLE_PITCH_SHIFT", False)
        maya2_raw_cleanup = _env_flag("AHSAN_ENABLE_MAYA2_RAW_CLEANUP", True)
        veena_4bit = _env_flag("AHSAN_VEENA_4BIT", False)
        _default_parler_prompt = (
            "A clear, expressive Urdu dubbing voice with natural conversational "
            "emotion, a moderate pace and pitch, and very clear close-up studio "
            "audio with no background noise."
            if language == "ur"
            else "A clear, expressive Hindi dubbing voice with natural conversational "
            "emotion, a moderate pace and pitch, and very clear close-up studio "
            "audio with no background noise."
        )
        parler_style_prompt = os.environ.get(
            "AHSAN_PARLER_STYLE_PROMPT", _default_parler_prompt
        ).strip()
        if not parler_style_prompt:
            raise ValueError("PARLER_STYLE_PROMPT must not be empty.")
        for _no_clone_key in (
            "AHSAN_VOICE_CLONING",
            "AHSAN_TTS_USES_VOICE_CLONING",
            "AHSAN_SOURCE_VOCALS_WAV",
            "AHSAN_TTS_REFERENCE_LANGUAGE",
            "AHSAN_SOOKTAM2_DEFAULT_REF_WAV",
            "AHSAN_SOOKTAM2_DEFAULT_REF_TEXT",
        ):
            os.environ[_no_clone_key] = "0" if _no_clone_key.endswith("VOICE_CLONING") else ""
        sanity_dir = os.environ.get("AHSAN_TTS_SANITY_DIR", "").strip()
        model_dir = Path(
            os.environ.get(
                "AHSAN_TTS_MODEL_DIR",
                f"{os.environ.get('AHSAN_MODEL_CACHE_ROOT', '/tmp/ai_cache')}/local_tts_{provider}",
            )
        )
        try:
            pipeline_sample_rate = int(
                os.environ.get("AHSAN_TTS_SAMPLE_RATE", "24000")
            )
        except ValueError as exc:
            raise ValueError("AHSAN_TTS_SAMPLE_RATE must be a positive integer.") from exc
        if pipeline_sample_rate <= 0:
            raise ValueError("AHSAN_TTS_SAMPLE_RATE must be a positive integer.")
        return cls(
            provider=provider,
            language=language,
            device=device,
            maya2_voice=maya2_voice,
            maya2_auto_voice_cast=maya2_auto_voice_cast,
            maya2_voice_overrides=maya2_voice_overrides,
            maya2_normalize_text=maya2_normalize_text,
            maya2_sanitize_dialogue=maya2_sanitize_dialogue,
            maya2_save_raw_output=maya2_save_raw_output,
            maya2_temperature=maya2_temperature,
            maya2_top_k=maya2_top_k,
            maya2_top_p=maya2_top_p,
            maya2_repetition_penalty=maya2_repetition_penalty,
            maya2_enable_pitch_shift=maya2_enable_pitch_shift,
            maya2_raw_cleanup=maya2_raw_cleanup,
            veena_4bit=veena_4bit,
            parler_style_prompt=parler_style_prompt,
            sanity_dir=sanity_dir,
            model_dir=model_dir,
            pipeline_sample_rate=pipeline_sample_rate,
        )

    @property
    def model_id(self) -> str:
        return _PROVIDER_MODEL_IDS[self.provider]

    @property
    def sooktam2_cls_language(self) -> str:
        return _SOOKTAM2_LANGUAGE_NAMES[self.language]


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name, "1" if default else "0").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _module_available(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, AttributeError):
        return False


def _import_module(module_name: str):
    try:
        return importlib.import_module(module_name)
    except Exception as exc:
        raise RuntimeError(
            f"Could not import {module_name!r} for local TTS: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _install_packages(packages: list[str], reason: str) -> None:
    if not packages:
        return
    unique_packages = list(dict.fromkeys(packages))
    print(
        f"Installing local TTS dependencies for {reason}: "
        f"{', '.join(unique_packages)}",
        flush=True,
    )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-cache-dir", *unique_packages],
        check=True,
    )


_SOOKTAM2_ROOT_CACHE: dict[str, Path] = {}


def _bootstrap_sooktam2_model_root(config: LocalTTSConfig) -> Path:
    """Download the gated Sooktam 2 source once and expose its vendored f5_tts."""
    from huggingface_hub import snapshot_download

    root = config.model_dir / "sooktam2"
    cache_key = str(root.resolve())
    cached = _SOOKTAM2_ROOT_CACHE.get(cache_key)
    if cached is not None and (cached / "config.json").is_file():
        source_dir = cached / "src"
        if source_dir.is_dir() and str(source_dir) not in sys.path:
            sys.path.insert(0, str(source_dir))
        return cached
    root.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN") or None
    model_root = Path(
        snapshot_download(
            repo_id="bharatgenai/sooktam2",
            local_dir=str(root),
            token=token,
        )
    )
    _SOOKTAM2_ROOT_CACHE[cache_key] = model_root
    source_dir = model_root / "src"
    if source_dir.is_dir() and str(source_dir) not in sys.path:
        sys.path.insert(0, str(source_dir))
    # Do not run the gated repository's build hooks. The provider's explicit
    # dependency list above is installed from trusted package indexes instead;
    # this snapshot is used only as local model code/weights.
    infer_utils = source_dir / "f5_tts" / "infer" / "utils_infer.py"
    if infer_utils.is_file():
        try:
            source = infer_utils.read_text(encoding="utf-8")
            if "weights_only=True" in source:
                infer_utils.write_text(
                    source.replace("weights_only=True", "weights_only=False"),
                    encoding="utf-8",
                )
        except (OSError, UnicodeError) as exc:
            print(
                "WARNING: Could not patch Sooktam 2's torch.load default: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
    return model_root


def ensure_provider_dependencies(
    provider: str,
    config: LocalTTSConfig,
) -> None:
    """Install only the selected provider's missing direct dependencies."""
    if provider not in LOCAL_TTS_PROVIDERS:
        raise ValueError(f"Unsupported local TTS provider: {provider!r}")
    if provider in {"sooktam2", "indic_parler"} and not os.environ.get(
        "HF_TOKEN", ""
    ).strip():
        print(
            f"WARNING: {provider} uses a gated Hugging Face repository. "
            "Set HF_TOKEN and accept the model license if downloads return 401/403.",
            flush=True,
        )
    checks: dict[str, list[tuple[str, str]]] = {
        "maya2": [
            ("maya3", "maya3 @ git+https://github.com/MayaResearch/maya2-native"),
            ("speechbrain", "speechbrain==1.1.2"),
        ],
        "veena": [
            ("snac", "snac"),
            ("accelerate", "accelerate"),
        ],
        "sooktam2": [
            ("accelerate", "accelerate"),
            ("omegaconf", "omegaconf"),
            ("hydra", "hydra-core"),
            ("einops", "einops"),
            ("einx", "einx"),
            ("x_transformers", "x-transformers"),
            ("jieba", "jieba"),
            ("pypinyin", "pypinyin"),
            ("unidecode", "unidecode"),
            ("pydub", "pydub"),
            ("vocos", "vocos"),
        ],
        "indic_parler": [
            ("parler_tts", "git+https://github.com/huggingface/parler-tts.git"),
        ],
    }
    packages = [
        package
        for module_name, package in checks[provider]
        if not _module_available(module_name)
    ]
    if provider == "veena" and config.veena_4bit and not _module_available(
        "bitsandbytes"
    ):
        packages.append("bitsandbytes")
    _install_packages(packages, provider)





def maya2_supported_voices(language: str = "hi") -> tuple[str, ...]:
    code = str(language or "").strip().lower()
    return tuple(
        name for name, _gender, languages in _MAYA2_VOICES
        if code in languages
    )


def maya2_voice_for_speaker(
    item: dict | None,
    default_voice: str = "",
    overrides: dict[str, str] | None = None,
    auto_cast: bool = True,
    language: str = "hi",
) -> str:
    """Return a supported, episode-locked named voice; never raises."""
    try:
        import audio_realism

        safe_item = item if isinstance(item, dict) else {}
        speaker_id = str(safe_item.get("speaker_id") or "spk1").strip() or "spk1"
        profile = safe_item.get("character_profile")
        safe_overrides = overrides if isinstance(overrides, dict) else {}
        return audio_realism.voice_for_speaker(
            speaker_id,
            profile,
            overrides=safe_overrides,
            default_voice=default_voice,
            language=language,
            auto_cast=auto_cast,
        )
    except Exception as exc:
        try:
            import audio_realism

            audio_realism.bump("voice_assignment_fallbacks")
            audio_realism.warn(
                f"Maya2 named-voice lookup failed; falling back: {type(exc).__name__}: {exc}"
            )
        except Exception:
            pass
        supported = maya2_supported_voices(language)
        candidate = str(default_voice or "").strip()
        # Never return an invalid voice: only the candidate if it is actually
        # in the catalog; otherwise the first supported voice (if any).
        if candidate and candidate in supported:
            return candidate
        if supported:
            return "Ahana" if "Ahana" in supported else supported[0]
        return ""


def build_tts_style_context(item: dict | None, profile: dict | None) -> dict:
    """Combine line-level tone/energy/emotion/hostile context into a style directive.

    The directive is intentionally plain English (short, one line) — providers
    that support a style prompt (e.g. indic_parler) splice it into the base style
    prompt, while providers without documented per-line style conditioning simply
    record it. Never raises: malformed data yields a conservative default.
    """
    try:
        item = item if isinstance(item, dict) else {}
        profile = profile if isinstance(profile, dict) else (
            item.get("character_profile") if isinstance(item.get("character_profile"), dict) else {}
        )
        tone = str(profile.get("delivery_tone") or "").strip()
        energy = str(profile.get("delivery_energy") or "").strip()
        emotion = str(item.get("segment_emotion") or "").strip()
        hostile_cues = item.get("hostile_source_cues") or []
        hostile = bool(hostile_cues) or emotion.casefold() in {"angry/intense", "hostile", "angry"}
        parts = []
        if tone:
            parts.append(f"tone: {tone}")
        if energy:
            parts.append(f"energy: {energy}")
        if emotion:
            parts.append(f"emotion: {emotion}")
        if hostile:
            parts.append("confrontational/hostile delivery")
        directive = "; ".join(parts)
        return {
            "directive": directive,
            "tone": tone,
            "energy": energy,
            "emotion": emotion,
            "hostile": hostile,
        }
    except Exception:
        return {"directive": "", "tone": "", "energy": "", "emotion": "", "hostile": False}


def has_speakable_text(text: object) -> bool:
    try:
        return any(character.isalnum() for character in ("" if text is None else str(text)))
    except Exception:
        return False


def _as_float_mono(samples: Any) -> np.ndarray:
    try:
        if hasattr(samples, "detach"):
            samples = samples.detach().float().cpu().numpy()
        array = np.asarray(samples, dtype=np.float32)
        if array.ndim == 2:
            array = np.mean(array, axis=0 if array.shape[0] < array.shape[1] else 1)
        return np.nan_to_num(
            np.asarray(array, dtype=np.float32).reshape(-1),
            copy=False,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: Could not convert TTS samples; using silence: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return np.zeros(1, dtype=np.float32)


def _prepare_samples(samples: Any, provider: str) -> np.ndarray:
    array = _as_float_mono(samples)
    if array.size == 0:
        raise RuntimeError(f"{provider} returned empty audio.")
    if not np.isfinite(array).all():
        print(
            f"AUDIO_REALISM_WARNING: {provider} returned non-finite samples; sanitizing them.",
            flush=True,
        )
        array = np.nan_to_num(array, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(array)))
    if peak <= 1e-5:
        raise RuntimeError(f"{provider} returned empty or silent audio.")
    try:
        from utils_gpu import soft_limit_audio

        limited, _status = soft_limit_audio(
            array,
            ceiling=0.98,
            knee=0.90,
            label=f"{provider}_prepare_samples",
        )
        array = np.asarray(limited, dtype=np.float32).reshape(-1)
    except Exception as exc:
        print(
            f"AUDIO_CLEANUP_WARNING: {provider} soft limiter unavailable; "
            f"hard-scaling finite audio: {type(exc).__name__}: {exc}",
            flush=True,
        )
        peak = float(np.max(np.abs(array))) if array.size else 0.0
        if peak > 0.98:
            array = (array * (0.98 / peak)).astype(np.float32, copy=False)
    return array


def resample_audio(samples: Any, original_rate: int, target_rate: int) -> np.ndarray:
    array = _as_float_mono(samples)
    try:
        original_rate = max(1, int(original_rate))
        target_rate = max(1, int(target_rate))
    except Exception:
        return array.astype(np.float32, copy=False)
    if original_rate == target_rate or array.size == 0:
        return array.astype(np.float32, copy=False)
    try:
        from scipy.signal import resample_poly

        divisor = math.gcd(original_rate, target_rate)
        return resample_poly(
            array,
            target_rate // divisor,
            original_rate // divisor,
        ).astype(np.float32)
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: Resample failed; using linear interpolation: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        target_length = max(1, int(round(array.size * target_rate / original_rate)))
        old_positions = np.linspace(0.0, 1.0, array.size, endpoint=False)
        new_positions = np.linspace(0.0, 1.0, target_length, endpoint=False)
        return np.interp(new_positions, old_positions, array).astype(np.float32)


def write_pcm_wav(path: str | Path, samples: Any, sample_rate: int) -> Path:
    """Write a finite mono PCM_16 WAV; malformed arrays become timed silence."""
    destination = Path(path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        array = _as_float_mono(samples)
        try:
            sample_rate = max(1, int(sample_rate))
        except Exception:
            sample_rate = 24_000
        if array.size == 0:
            array = np.zeros(max(1, sample_rate // 2), dtype=np.float32)
        array = np.nan_to_num(array, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        try:
            from utils_gpu import soft_limit_audio

            limited, _status = soft_limit_audio(
                array,
                ceiling=0.98,
                knee=0.90,
                label="write_pcm_wav",
            )
            array = np.asarray(limited, dtype=np.float32).reshape(-1)
        except Exception as exc:
            print(
                f"AUDIO_CLEANUP_WARNING: WAV soft limiter unavailable; "
                f"hard-scaling finite audio: {type(exc).__name__}: {exc}",
                flush=True,
            )
            peak = float(np.max(np.abs(array))) if array.size else 0.0
            if peak > 0.98:
                array = (array * (0.98 / peak)).astype(np.float32)
        sf.write(str(destination), array, sample_rate, subtype="PCM_16")
        try:
            info = sf.info(str(destination))
            if (
                int(info.samplerate) != sample_rate
                or int(info.channels) != 1
                or str(info.subtype) != "PCM_16"
            ):
                print(
                    f"AUDIO_REALISM_WARNING: Unexpected WAV format for {destination}: "
                    f"rate={info.samplerate}, channels={info.channels}, subtype={info.subtype}.",
                    flush=True,
                )
        except Exception:
            pass
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: Could not write {destination}; attempting "
            f"a silent PCM fallback: {type(exc).__name__}: {exc}",
            flush=True,
        )
        try:
            sf.write(
                str(destination),
                np.zeros(max(1, sample_rate // 2), dtype=np.float32),
                max(1, int(sample_rate)),
                subtype="PCM_16",
            )
        except Exception:
            pass
    return destination


def release_cuda_memory(label: str) -> None:
    """Never let CUDA cache cleanup abort a generation or QA retry."""
    try:
        import gc

        collected = gc.collect()
        try:
            from utils_gpu import safe_cuda_cleanup

            safe_cuda_cleanup(label=f" [{label}]")
        except Exception as exc:
            print(
                f"AUDIO_REALISM_WARNING: CUDA cleanup helper unavailable ({label}): "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
        print(
            f"Released local TTS CUDA cache ({label}); {collected} objects collected.",
            flush=True,
        )
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: Unexpected CUDA cleanup failure ({label}): "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )


def _unpack_infer_result(result: Any) -> tuple[Any, int]:
    if isinstance(result, dict):
        waveform = (
            result.get("wav")
            or result.get("audio")
            or result.get("waveform")
        )
        sample_rate = (
            result.get("sample_rate")
            or result.get("sr")
            or result.get("sampling_rate")
            or 24000
        )
    elif isinstance(result, (tuple, list)):
        waveform = result[0] if result else None
        sample_rate = result[1] if len(result) > 1 else 24000
    else:
        raise RuntimeError("Sooktam 2 returned an unsupported inference result.")
    if waveform is None:
        raise RuntimeError("Sooktam 2 returned no audio waveform.")
    return waveform, int(sample_rate)


def _veena_speaker(item: dict | None) -> str:
    item = item or {}
    profile = item.get("character_profile")
    gender = ""
    if isinstance(profile, dict):
        gender = str(profile.get("gender", "")).strip().lower()
    if "female" in gender or gender in {"f", "woman"}:
        voices = ("kavya", "maitri")
    elif "male" in gender or gender in {"m", "man"}:
        voices = ("agastya", "vinaya")
    else:
        voices = ("kavya", "agastya", "maitri", "vinaya")
    key = str(item.get("speaker_id") or item.get("voice_profile_id") or "spk1")
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return voices[int(digest[:8], 16) % len(voices)]


def _decode_veena_snac(
    snac_tokens: list[int],
    snac_model,
    torch,
    device,
) -> np.ndarray:
    frame_count = len(snac_tokens) // 7
    if frame_count < 1:
        raise RuntimeError("Veena generated no complete SNAC frames.")
    snac_tokens = snac_tokens[: frame_count * 7]
    offsets = [128266 + index * 4096 for index in range(7)]
    levels: list[list[int]] = [[], [], []]
    for start in range(0, len(snac_tokens), 7):
        slot = snac_tokens[start : start + 7]
        levels[0].append(slot[0] - offsets[0])
        levels[1].extend((slot[1] - offsets[1], slot[4] - offsets[4]))
        levels[2].extend(
            (
                slot[2] - offsets[2],
                slot[3] - offsets[3],
                slot[5] - offsets[5],
                slot[6] - offsets[6],
            )
        )
    code_tensors = []
    for level in levels:
        tensor = torch.tensor(level, dtype=torch.int32, device=device).unsqueeze(0)
        if bool(torch.any((tensor < 0) | (tensor > 4095))):
            raise RuntimeError("Veena generated invalid SNAC token values.")
        code_tensors.append(tensor)
    with torch.no_grad():
        audio = snac_model.decode(code_tensors)
    return audio.detach().squeeze().clamp(-1.0, 1.0).cpu().numpy().astype(np.float32)


class LocalTTSProvider:
    """Common interface for the four selectable local TTS engines."""

    def __init__(self, config: LocalTTSConfig):
        self.config = config
        self.sample_rate = config.pipeline_sample_rate

    @property
    def model_id(self) -> str:
        return self.config.model_id

    def _seed(self, item: dict | None, attempt: int) -> None:
        item = item or {}
        try:
            base_seed = int(item.get("tts_seed") or 0)
        except (TypeError, ValueError):
            base_seed = 0
        if base_seed <= 0:
            key = "|".join(
                (
                    self.config.provider,
                    self.config.language,
                    str(item.get("speaker_id") or "spk1"),
                    str(attempt),
                )
            )
            base_seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:8], 16)
        seed = (base_seed + int(attempt) * 10007) % (2**32)
        try:
            import torch
        except ImportError:
            return
        try:
            torch.manual_seed(seed)
            try:
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
            except Exception as exc:
                print(
                    f"WARNING: CUDA TTS seed skipped: {type(exc).__name__}: {exc}",
                    flush=True,
                )
        except Exception as exc:
            print(
                f"AUDIO_REALISM_WARNING: CUDA seeding skipped: {type(exc).__name__}: {exc}",
                flush=True,
            )

    def synthesize(
        self,
        text: str,
        item: dict | None = None,
        attempt: int = 0,
    ) -> tuple[np.ndarray, int]:
        raise NotImplementedError

    def voice_label(self, item: dict | None = None) -> str:
        return self.config.provider

    def close(self) -> None:
        return None



def _clean_raw_tts_samples(samples: Any, sample_rate: int, label: str = "maya2_raw") -> np.ndarray:
    """Remove DC offset and sub-80 Hz hum/rumble from one raw TTS clip.

    Raw codec output can carry a faint mains hum and DC offset that only
    become audible after Stage 6 level-matching. A gentle zero-phase
    75 Hz high-pass (utils_gpu.safe_highpass_audio) removes that floor
    without thinning speech; a NumPy one-pole forward/backward fallback
    covers missing SciPy. The result is energy-guarded (never accepted
    below 50% of the input RMS), peak-guarded to 0.99, and any failure
    returns the finite DC-removed input. Never raises.
    """
    try:
        audio = np.nan_to_num(
            np.asarray(samples, dtype=np.float32).reshape(-1),
            copy=False, nan=0.0, posinf=0.0, neginf=0.0,
        )
    except Exception:
        return np.zeros(0, dtype=np.float32)
    if audio.size < 16:
        return audio
    try:
        sr = max(1, int(sample_rate))
    except Exception:
        sr = 24000
    try:
        dc = float(np.mean(audio, dtype=np.float64))
        if math.isfinite(dc):
            audio = (audio - np.float32(dc)).astype(np.float32, copy=False)
    except Exception:
        pass
    cleaned = None
    try:
        rms_before = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        try:
            from utils_gpu import safe_highpass_audio

            filtered, status = safe_highpass_audio(
                audio, sr, cutoff_hz=75.0, order=2, label=label
            )
            candidate = np.asarray(filtered, dtype=np.float32).reshape(-1)
            if (
                isinstance(status, dict)
                and status.get("applied")
                and candidate.size == audio.size
                and np.isfinite(candidate).all()
            ):
                cleaned = candidate
        except Exception:
            cleaned = None
        if cleaned is None:
            # NumPy one-pole high-pass fallback (forward+backward = zero
            # phase), used only when SciPy filtering is unavailable.
            fc = 75.0
            alpha = 1.0 - math.exp(-2.0 * math.pi * fc / float(sr))

            def _onepole(values: np.ndarray) -> np.ndarray:
                out = np.empty_like(values)
                state = 0.0
                prev_in = 0.0
                for idx in range(values.size):
                    current = float(values[idx])
                    state = alpha * (state + current - prev_in)
                    out[idx] = np.float32(state)
                    prev_in = current
                return out

            cleaned = np.ascontiguousarray(
                _onepole(_onepole(audio)[::-1])[::-1], dtype=np.float32
            )
        if cleaned is not None and rms_before > 1e-9:
            rms_after = float(np.sqrt(np.mean(np.square(cleaned, dtype=np.float64))))
            if not math.isfinite(rms_after) or rms_after < 0.5 * rms_before:
                cleaned = None
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: {label} hum cleanup skipped: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        cleaned = None
    if cleaned is None:
        return audio
    try:
        peak = float(np.max(np.abs(cleaned))) if cleaned.size else 0.0
        if math.isfinite(peak) and peak > 0.99:
            cleaned = (cleaned * np.float32(0.99 / peak)).astype(np.float32, copy=False)
    except Exception:
        pass
    return np.nan_to_num(cleaned, copy=False, nan=0.0, posinf=0.0, neginf=0.0)


def _stabilize_tts_envelope(samples: Any, sample_rate: int, label: str = "maya2_raw_agc") -> np.ndarray:
    """Bounded slow AGC: ride short-time RMS toward the clip median.

    Codec takes can swell/pulse at 3-5 Hz (audible vibration) and jump
    between syllables. Each pass computes gains on 30 ms frames, smooths
    them over ~120 ms, clips to +/-5 dB, and interpolates per sample, so
    the correction removes slow pulsing without chopping syllable attacks
    or pumping the noise floor (inactive frames keep unity gain). Two
    passes are applied: the second sees only the residual wobble, which
    halves the remaining modulation with gentler gains than widening the
    bounds. Energy is guarded (|RMS| stays within 0.7x-1.4x of the input)
    and any failure returns the finite input. Never raises.
    """
    try:
        audio = np.nan_to_num(
            np.asarray(samples, dtype=np.float32).reshape(-1),
            copy=False, nan=0.0, posinf=0.0, neginf=0.0,
        )
    except Exception:
        return np.zeros(0, dtype=np.float32)
    if audio.size < 16:
        return audio
    try:
        sr = max(1, int(sample_rate))
        if audio.size < int(sr * 0.3):
            return audio

        def _agc_pass(values: np.ndarray) -> np.ndarray:
            frame = max(16, int(sr * 0.030))
            hop = max(8, int(sr * 0.010))
            sq = np.square(values, dtype=np.float64)
            csum = np.concatenate(([0.0], np.cumsum(sq)))
            starts = np.arange(0, max(1, values.size - frame + 1), hop)
            ends = starts + frame
            rms = np.sqrt(np.maximum((csum[ends] - csum[starts]) / float(frame), 1e-12))
            if rms.size < 8:
                return values
            active = rms > (0.08 * float(np.max(rms)))
            if int(np.count_nonzero(active)) < 8:
                return values
            target = float(np.median(rms[active]))
            if not math.isfinite(target) or target <= 0:
                return values
            gain = np.clip(target / np.maximum(rms, 1e-6), 0.56, 1.78)
            gain[~active] = 1.0
            width = max(1, int(round((sr * 0.12) / float(hop))))
            if width > 1:
                kernel = np.ones(width, dtype=np.float64) / float(width)
                gain = np.convolve(gain, kernel, mode="same")
            centers = (starts + frame // 2).astype(np.float64)
            sample_gain = np.interp(
                np.arange(values.size, dtype=np.float64), centers, gain
            ).astype(np.float32)
            return np.nan_to_num(
                (values * sample_gain).astype(np.float32),
                copy=False, nan=0.0, posinf=0.0, neginf=0.0,
            )

        out = _agc_pass(_agc_pass(audio))
        rms_in = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        rms_out = float(np.sqrt(np.mean(np.square(out, dtype=np.float64))))
        if (
            not math.isfinite(rms_out)
            or rms_in <= 1e-9
            or not (0.7 * rms_in <= rms_out <= 1.4 * rms_in)
        ):
            return audio
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if math.isfinite(peak) and peak > 0.99:
            out = (out * np.float32(0.99 / peak)).astype(np.float32, copy=False)
        return out
    except Exception as exc:
        print(
            f"AUDIO_REALISM_WARNING: {label} envelope stabilization skipped: "
            f"{type(exc).__name__}: {exc}",
            flush=True,
        )
        return np.nan_to_num(audio, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

def _maya2_raw_quality_penalty(report: Any) -> float:
    """Deterministic badness score for one raw Maya2 take (lower is better)."""
    try:
        if not isinstance(report, dict):
            return 0.0
        weights = {
            "f0_tremor_instability": 3.0,
            "amp_tremor_instability": 3.0,
            "suppressed_high_freq_rolloff": 2.0,
            "clipping": 2.0,
            "uneven_rms": 1.0,
            "low_loudness": 1.0,
        }
        penalty = 0.0
        for flag in report.get("flags") or []:
            penalty += weights.get(str(flag), 1.0)
        try:
            penalty += 4.0 * float(report.get("f0_tremor_ratio") or 0.0)
        except Exception:
            pass
        try:
            penalty += 1.5 * float(report.get("amp_tremor_ratio") or 0.0)
        except Exception:
            pass
        return float(penalty) if math.isfinite(penalty) else 0.0
    except Exception:
        return 0.0


class Maya2Provider(LocalTTSProvider):
    def __init__(self, config: LocalTTSConfig):
        super().__init__(config)
        self.sample_rate = 24000
        maya3 = _import_module("maya3")
        self.tts = maya3.Maya3TTS.from_pretrained(
            "maya-research/maya2-native",
            max_seats=1,
        )
        self._warned_normalize = False
        print(
            f"Loaded selected local TTS provider 'maya2' ({self.model_id}, "
            f"lang={self.config.language}, voice={self.config.maya2_voice}).",
            flush=True,
        )

    def synthesize(
        self,
        text: str,
        item: dict | None = None,
        attempt: int = 0,
    ) -> tuple[np.ndarray, int]:
        self._seed(item, attempt)
        item = item or {}
        _ctx = item.get("tts_style_directive")
        if isinstance(_ctx, str) and _ctx.strip():
            try:
                import audio_realism as _ar

                _ar.record(item.get("index", 0), tts_style_directive=_ctx.strip())
            except Exception:
                pass
        log_inputs = os.environ.get(
            "AHSAN_MAYA2_LOG_GENERATE_INPUT", "1"
        ).strip().lower() in {"1", "true", "yes", "on"}
        raw_text = str(text or "")
        prepared_text = prepare_maya2_dialogue_text(
            raw_text, self.config.maya2_sanitize_dialogue, self.config.language
        )
        if prepared_text != raw_text:
            item["maya2_chunk_text_raw"] = raw_text
            item["maya2_chunk_text_prepared"] = prepared_text
            try:
                import audio_realism

                audio_realism.record(
                    item.get("index", 0),
                    maya2_chunk_text_raw=raw_text,
                    maya2_chunk_text_prepared=prepared_text,
                    sanitizer_changed=True,
                )
            except Exception:
                pass
            if log_inputs:
                print(
                    "MAYA2_TEXT_TRANSFORM "
                    + json.dumps(
                        {
                            "index": int(item.get("index", 0)) + 1,
                            "speaker_id": str(item.get("speaker_id") or ""),
                            "raw": raw_text,
                            "prepared": prepared_text,
                        },
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                    flush=True,
                )
        if self.config.maya2_normalize_text and not self._warned_normalize:
            print(
                "WARNING: Maya2 internal normalize=True will fold Hindi nukta "
                "and re-normalize text that Stage 6 already expanded. Set "
                "MAYA2_NORMALIZE_TEXT=False unless you are testing raw input.",
                flush=True,
            )
            self._warned_normalize = True
        base_kwargs = {
            "text": prepared_text,
            "lang": self.config.language,
            "normalize": self.config.maya2_normalize_text,
        }
        for key, value in (
            ("temperature", self.config.maya2_temperature),
            ("top_k", self.config.maya2_top_k),
            ("top_p", self.config.maya2_top_p),
            ("repetition_penalty", self.config.maya2_repetition_penalty),
        ):
            if value is not None:
                base_kwargs[key] = value

        # Source-actor cloning contract (VOICE_CLONING=True): record the Maya2
        # clone settings on the audit item and pass them as request metadata
        # ONLY when the exact kwarg exists on the maya3 generate callable.
        try:
            from config import (
                MAYA2_ALLOW_CROSS_LINGUAL_CLONE,
                MAYA2_CLONE_CONDITIONING_MODE,
                MAYA2_ENABLE_CLONING,
                VOICE_CLONING,
            )

            if VOICE_CLONING and MAYA2_ENABLE_CLONING:
                item["maya2_clone_settings"] = {
                    "maya2_enable_cloning": True,
                    "clone_conditioning_mode": MAYA2_CLONE_CONDITIONING_MODE,
                    "allow_cross_lingual_clone": MAYA2_ALLOW_CROSS_LINGUAL_CLONE,
                }
                try:
                    import inspect as _inspect

                    _gen = getattr(self.tts, "generate", None)
                    _params = (
                        _inspect.signature(_gen).parameters if _gen else {}
                    )
                    for _key, _val in (
                        ("conditioning_mode", MAYA2_CLONE_CONDITIONING_MODE),
                        ("allow_cross_lingual", MAYA2_ALLOW_CROSS_LINGUAL_CLONE),
                    ):
                        if _key in _params and _val is not None:
                            base_kwargs[_key] = _val
                    if (
                        MAYA2_CLONE_CONDITIONING_MODE == "icl_spk"
                        and "icl_spk" in _params
                    ):
                        base_kwargs["icl_spk"] = True
                except (TypeError, ValueError):
                    pass
        except Exception:
            pass
        try:
            seed = int(item.get("tts_seed") or 0)
        except (TypeError, ValueError):
            seed = 0
        seed = (seed + int(attempt) * 10007) % (2**31 - 1) or 20261212
        supported = maya2_supported_voices(self.config.language)
        if not supported:
            # No named Maya2 voices for this language (e.g. ur via indic_parler).
            # Never silently produce a broken "maya2:" label — fail loudly.
            raise RuntimeError(
                "maya2 provider has no supported voices for language "
                f"{self.config.language!r}; select an Urdu-capable provider "
                "(indic_parler) or set AHSAN_TARGET_LANGUAGE to 'hi'."
            )
        # Honor the pre-Stage-6 locked voice (frozen episode locks + explicit
        # overrides propagated into the dialogue item). Do not re-cast over it.
        locked_voice = ""
        try:
            locked_voice = str((item or {}).get("locked_voice") or (item or {}).get("maya2_voice") or "").strip()
        except Exception:
            locked_voice = ""
        if locked_voice and locked_voice in supported:
            selected_voice = locked_voice
            item["maya2_voice"] = selected_voice
        else:
            selected_voice = maya2_voice_for_speaker(
                item,
                default_voice=self.config.maya2_voice,
                overrides=self.config.maya2_voice_overrides,
                auto_cast=self.config.maya2_auto_voice_cast,
                language=self.config.language,
            )
            if not selected_voice or selected_voice not in supported:
                # Fresh-assignment failure: fall back to the catalog default,
                # never an invented name.
                selected_voice = "Ahana" if "Ahana" in supported else supported[0]
            item["maya2_voice"] = selected_voice

        def call_generate(seed_override=None, **kwargs):
            exact_kwargs = dict(kwargs)
            exact_kwargs["seed"] = seed if seed_override is None else int(seed_override)
            exact_kwargs["return_info"] = True
            if log_inputs:
                print(
                    "MAYA2_GENERATE_INPUT "
                    + json.dumps(
                        exact_kwargs,
                        ensure_ascii=False,
                        sort_keys=True,
                        default=str,
                    ),
                    flush=True,
                )
            try:
                result = self.tts.generate(**exact_kwargs)
            except TypeError:
                exact_kwargs.pop("return_info", None)
                if log_inputs:
                    print(
                        "MAYA2_GENERATE_INPUT_FALLBACK "
                        + json.dumps(
                            exact_kwargs,
                            ensure_ascii=False,
                            sort_keys=True,
                            default=str,
                        ),
                        flush=True,
                    )
                result = self.tts.generate(**exact_kwargs)
            if isinstance(result, tuple) and len(result) == 2:
                waveform, info = result
                item["maya2_generation_info"] = str(info)[:1000]
                if log_inputs:
                    print(
                        "MAYA2_GENERATE_INFO "
                        + json.dumps(
                            {
                                "index": int(item.get("index", 0)) + 1,
                                "speaker_id": str(item.get("speaker_id") or ""),
                                "voice": selected_voice,
                                "info": str(info)[:1000],
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        ),
                        flush=True,
                    )
            else:
                waveform = result
            return waveform

        item["voice_cloning"] = False
        named_kwargs = {**base_kwargs, "voice": selected_voice}

        def _render_take(seed_value: int) -> np.ndarray:
            nonlocal selected_voice
            try:
                rendered = call_generate(seed_override=seed_value, **named_kwargs)
            except Exception as exc:
                fallback_voice = "Ahana" if "Ahana" in supported else supported[0]
                if fallback_voice == selected_voice:
                    raise
                print(
                    f"AUDIO_REALISM_WARNING: Named voice {selected_voice!r} failed "
                    f"({type(exc).__name__}: {exc}); retrying once with {fallback_voice!r}.",
                    flush=True,
                )
                selected_voice = fallback_voice
                item["maya2_voice"] = selected_voice
                named_kwargs["voice"] = fallback_voice
                rendered = call_generate(
                    seed_override=seed_value,
                    **{**base_kwargs, "voice": selected_voice},
                )
            prepared = _prepare_samples(rendered, "maya2")
            if self.config.maya2_raw_cleanup:
                prepared = _clean_raw_tts_samples(prepared, 24000, label="maya2_raw")
            return prepared

        waveform_samples = _render_take(seed)
        if self.config.maya2_raw_cleanup:
            # Best-take guard: a trembling/buzzy codec take is re-rendered at
            # a different seed (max two retries) and the cleanest take kept.
            # Measurement failure keeps the first take; never raises.
            try:
                import audio_quality_checks as _aqc

                _tremor_flags = {"f0_tremor_instability", "amp_tremor_instability"}
                _best_report = _aqc.measure_audio_quality(
                    waveform_samples, 24000, label="maya2_raw"
                )
                _best_penalty = _maya2_raw_quality_penalty(_best_report)
                _attempts = 1
                _retry_index = 0
                while (
                    _tremor_flags & set(_best_report.get("flags") or [])
                    and _retry_index < 5
                ):
                    _retry_index += 1
                    _attempts += 1
                    _candidate = _render_take(seed + 7919 * _retry_index)
                    _candidate_report = _aqc.measure_audio_quality(
                        _candidate, 24000, label="maya2_raw_retry"
                    )
                    _candidate_penalty = _maya2_raw_quality_penalty(_candidate_report)
                    if _candidate_penalty < _best_penalty:
                        waveform_samples = _candidate
                        _best_report = _candidate_report
                        _best_penalty = _candidate_penalty
                    if not (_tremor_flags & set(_candidate_report.get("flags") or [])):
                        break
                _agc_applied = False
                _best_flags_set = set(_best_report.get("flags") or [])
                if _tremor_flags & _best_flags_set or "uneven_rms" in _best_flags_set:
                    # Stubborn take (every seed pulses): bounded slow AGC
                    # toward the clip median RMS; accepted only when the
                    # re-measured penalty actually improves.
                    _stabilized = _stabilize_tts_envelope(
                        waveform_samples, 24000, label="maya2_raw_agc"
                    )
                    _stab_report = _aqc.measure_audio_quality(
                        _stabilized, 24000, label="maya2_raw_agc"
                    )
                    if _maya2_raw_quality_penalty(_stab_report) < _best_penalty:
                        waveform_samples = _stabilized
                        _best_report = _stab_report
                        _best_penalty = _maya2_raw_quality_penalty(_stab_report)
                        _agc_applied = True
                item["maya2_raw_quality"] = {
                    "attempts": int(_attempts),
                    "flags": list(_best_report.get("flags") or []),
                    "f0_tremor_ratio": _best_report.get("f0_tremor_ratio"),
                    "amp_tremor_ratio": _best_report.get("amp_tremor_ratio"),
                    "penalty": round(float(_best_penalty), 4),
                    "envelope_stabilized": bool(_agc_applied),
                }
                if _tremor_flags & set(_best_report.get("flags") or []):
                    print(
                        "AUDIO_REALISM_WARNING: Maya2 raw take still trembling "
                        f"after {_attempts} attempt(s) "
                        f"(flags={list(_best_report.get('flags') or [])}); "
                        "keeping the best-scoring take.",
                        flush=True,
                    )
                try:
                    import audio_realism as _ar_maya2

                    _ar_maya2.record(
                        item.get("index", 0),
                        maya2_raw_quality=item["maya2_raw_quality"],
                    )
                except Exception:
                    pass
            except Exception as exc:
                print(
                    "AUDIO_REALISM_WARNING: Maya2 raw quality retry skipped: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
        item["local_tts_voice"] = f"maya2:{selected_voice}" if selected_voice else "maya2:"
        item["voice_cloning"] = False
        return waveform_samples, 24000


    def voice_label(self, item: dict | None = None) -> str:
        item = item or {}
        voice = str(item.get("maya2_voice") or self.config.maya2_voice).strip()
        return f"maya2:{voice}" if voice else "maya2:"

    def close(self) -> None:
        tts = getattr(self, "tts", None)
        close = getattr(tts, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:
                print(
                    f"WARNING: Could not close Maya2 cleanly: "
                    f"{type(exc).__name__}: {exc}",
                    flush=True,
                )
        self.tts = None


class VeenaProvider(LocalTTSProvider):
    def __init__(self, config: LocalTTSConfig):
        super().__init__(config)
        self.sample_rate = 24000
        torch = _import_module("torch")
        transformers = _import_module("transformers")
        snac_module = _import_module("snac")
        model_kwargs: dict[str, Any] = {
            "trust_remote_code": True,
            "device_map": "auto",
        }
        if config.veena_4bit:
            model_kwargs["quantization_config"] = transformers.BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
        else:
            try:
                parameters = inspect.signature(
                    transformers.AutoModelForCausalLM.from_pretrained
                ).parameters
                dtype_key = (
                    "dtype"
                    if "dtype" in parameters
                    or any(
                        parameter.kind == parameter.VAR_KEYWORD
                        for parameter in parameters.values()
                    )
                    else "torch_dtype"
                )
            except (TypeError, ValueError):
                dtype_key = "torch_dtype"
            model_kwargs[dtype_key] = torch.float16
        self.torch = torch
        self.model = transformers.AutoModelForCausalLM.from_pretrained(
            "maya-research/Veena",
            **model_kwargs,
        )
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(
            "maya-research/Veena",
            trust_remote_code=True,
        )
        self.snac = snac_module.SNAC.from_pretrained(
            "hubertsiuzdak/snac_24khz"
        ).eval().to(config.device)
        self.snac_device = next(self.snac.parameters()).device
        self.model.eval()
        print(
            f"Loaded selected local TTS provider 'veena' ({self.model_id}, "
            f"4-bit={config.veena_4bit}, lang={config.language}).",
            flush=True,
        )

    def synthesize(
        self,
        text: str,
        item: dict | None = None,
        attempt: int = 0,
    ) -> tuple[np.ndarray, int]:
        self._seed(item, attempt)
        item = item or {}
        _ctx = item.get("tts_style_directive")
        if isinstance(_ctx, str) and _ctx.strip():
            try:
                import audio_realism

                audio_realism.record(item.get("index", 0), tts_style_directive=_ctx.strip())
            except Exception:
                pass
        speaker = _veena_speaker(item)
        prompt_tokens = self.tokenizer.encode(
            f"<spk_{speaker}> {text}",
            add_special_tokens=False,
        )
        input_tokens = [
            128259,  # START_OF_HUMAN_TOKEN
            *prompt_tokens,
            128260,  # END_OF_HUMAN_TOKEN
            128261,  # START_OF_AI_TOKEN
            128257,  # START_OF_SPEECH_TOKEN
        ]
        input_ids = self.torch.tensor([input_tokens], device=self.model.device)
        max_tokens = min(int(len(text) * 1.3) * 7 + 21, 700)
        with self.torch.no_grad():
            output = self.model.generate(
                input_ids,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=0.4,
                top_p=0.9,
                repetition_penalty=1.05,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=[128258, 128262],
            )
        generated_ids = output[0][len(input_tokens) :].tolist()
        snac_tokens = [
            token_id
            for token_id in generated_ids
            if 128266 <= token_id < 128266 + 7 * 4096
        ]
        waveform = _decode_veena_snac(
            snac_tokens,
            self.snac,
            self.torch,
            self.snac_device,
        )
        item["local_tts_voice"] = f"veena:{speaker}"
        return _prepare_samples(waveform, "veena"), 24000

    def close(self) -> None:
        self.model = None
        self.tokenizer = None
        self.snac = None
        self.torch = None


class Sooktam2Provider(LocalTTSProvider):
    def __init__(self, config: LocalTTSConfig):
        super().__init__(config)
        self.model_root = _bootstrap_sooktam2_model_root(config)
        transformers = _import_module("transformers")
        self.model_id_used = "bharatgenai/sooktam2"
        try:
            self.model = transformers.AutoModel.from_pretrained(
                str(self.model_root),
                trust_remote_code=True,
                device_map="auto",
            )
        except Exception as local_error:
            print(
                "WARNING: Could not load Sooktam 2 from the patched local "
                f"snapshot ({type(local_error).__name__}: {local_error}); "
                "retrying the official repository id.",
                flush=True,
            )
            self.model = transformers.AutoModel.from_pretrained(
                "bharatgenai/sooktam2",
                trust_remote_code=True,
                device_map="auto",
            )
        eval_method = getattr(self.model, "eval", None)
        if callable(eval_method):
            eval_method()
        self._default_warning_printed = False
        print(
            f"Loaded selected local TTS provider 'sooktam2' ({self.model_id}, "
            f"cls_language={config.sooktam2_cls_language}).",
            flush=True,
        )

    def synthesize(
        self,
        text: str,
        item: dict | None = None,
        attempt: int = 0,
    ) -> tuple[np.ndarray, int]:
        """Sooktam2 is disabled because its API requires reference conditioning."""
        del text, item, attempt
        raise RuntimeError(
            "Sooktam2 requires a reference transcript/audio; its API is not "
            "integrated with the quality-gated cloning path in this build. "
            "Select Maya2, Veena, or Indic Parler."
        )


    def close(self) -> None:
        self.model = None


class IndicParlerProvider(LocalTTSProvider):
    def __init__(self, config: LocalTTSConfig):
        super().__init__(config)
        parler_tts = _import_module("parler_tts")
        transformers = _import_module("transformers")
        self.model = parler_tts.ParlerTTSForConditionalGeneration.from_pretrained(
            "ai4bharat/indic-parler-tts"
        ).to(config.device)
        self.prompt_tokenizer = transformers.AutoTokenizer.from_pretrained(
            "ai4bharat/indic-parler-tts"
        )
        self.description_tokenizer = transformers.AutoTokenizer.from_pretrained(
            self.model.config.text_encoder._name_or_path
        )
        self.sample_rate = int(self.model.config.sampling_rate)
        self.model.eval()
        print(
            f"Loaded selected local TTS provider 'indic_parler' "
            f"({self.model_id}, rate={self.sample_rate} Hz).",
            flush=True,
        )

    def synthesize(
        self,
        text: str,
        item: dict | None = None,
        attempt: int = 0,
    ) -> tuple[np.ndarray, int]:
        self._seed(item, attempt)
        item = item or {}
        base_prompt = self.config.parler_style_prompt
        directive = str(item.get("tts_style_directive") or "").strip()
        style_prompt = base_prompt if not directive else f"{base_prompt} {directive}."
        try:
            import audio_realism

            audio_realism.record(
                item.get("index", 0),
                tts_style_directive=directive or None,
                tts_style_tone=item.get("tts_style_context", {}).get("tone") if isinstance(item.get("tts_style_context"), dict) else None,
                tts_style_energy=item.get("tts_style_context", {}).get("energy") if isinstance(item.get("tts_style_context"), dict) else None,
                tts_style_hostile=bool(item.get("tts_style_context", {}).get("hostile")) if isinstance(item.get("tts_style_context"), dict) else None,
            )
        except Exception:
            pass
        description_inputs = self.description_tokenizer(
            style_prompt,
            return_tensors="pt",
        ).to(self.config.device)
        prompt_inputs = self.prompt_tokenizer(
            text,
            return_tensors="pt",
        ).to(self.config.device)
        generation = self.model.generate(
            input_ids=description_inputs.input_ids,
            attention_mask=description_inputs.attention_mask,
            prompt_input_ids=prompt_inputs.input_ids,
            prompt_attention_mask=prompt_inputs.attention_mask,
        )
        if hasattr(generation, "sequences"):
            generation = generation.sequences
        item["local_tts_voice"] = "indic_parler:style_prompt"
        return _prepare_samples(generation, "indic_parler"), self.sample_rate

    def close(self) -> None:
        self.model = None
        self.prompt_tokenizer = None
        self.description_tokenizer = None


def create_provider(config: LocalTTSConfig | None = None) -> LocalTTSProvider:
    """Factory: import and load only the provider selected by TTS_PROVIDER."""
    selected = config or LocalTTSConfig.from_env()
    if selected.provider == "sooktam2":
        raise RuntimeError(
            "Sooktam2 is disabled because its reference-audio API is not "
            "integrated with the quality-gated cloning path in this build. "
            "Select Maya2, Veena, or Indic Parler instead."
        )
    ensure_provider_dependencies(selected.provider, selected)
    if selected.provider == "maya2":
        return Maya2Provider(selected)
    if selected.provider == "veena":
        return VeenaProvider(selected)
    if selected.provider == "indic_parler":
        return IndicParlerProvider(selected)
    raise RuntimeError(f"Unsupported local TTS provider: {selected.provider!r}")


def run_single_segment_sanity_check(
    config: LocalTTSConfig | None = None,
    output_dir: str | Path | None = None,
) -> dict:
    """Synthesize one short sanity line and stop; writes only under /tmp."""
    selected = config or LocalTTSConfig.from_env()
    destination = Path(
        output_dir
        or selected.sanity_dir
        or (
            f"/tmp/ahsan_dub_work/{selected.language}/tts_sanity_check/{selected.provider}"
        )
    )
    destination.mkdir(parents=True, exist_ok=True)
    item = {
        "index": 0,
        "start": 0.0,
        "end": 3.0,
        "text": "Local TTS sanity check",
        "translation": _sanity_text(selected.language),
        "speaker_id": "spk_00",
        "tts_seed": 20261212,
    }
    provider = None
    try:
        provider = create_provider(selected)
        waveform, native_rate = provider.synthesize(
            _sanity_text(selected.language),
            item,
            attempt=0,
        )
        native_path = write_pcm_wav(
            destination / f"native_{native_rate}.wav",
            waveform,
            native_rate,
        )
        pipeline_waveform = resample_audio(
            waveform,
            native_rate,
            selected.pipeline_sample_rate,
        )
        final_path = write_pcm_wav(
            destination / "line_000000.wav",
            pipeline_waveform,
            selected.pipeline_sample_rate,
        )
        info = sf.info(str(final_path))
        return {
            "status": "passed",
            "provider": selected.provider,
            "model": selected.model_id,
            "language": selected.language,
            "device": selected.device,
            "native_sample_rate": int(native_rate),
            "pipeline_sample_rate": int(info.samplerate),
            "channels": int(info.channels),
            "subtype": str(info.subtype),
            "duration_seconds": round(float(info.duration), 3),
            "native_wav": str(native_path),
            "pipeline_wav": str(final_path),
            "text": _sanity_text(selected.language),
        }
    finally:
        if provider is not None:
            provider.close()
            del provider
        release_cuda_memory("after single-segment sanity check")
