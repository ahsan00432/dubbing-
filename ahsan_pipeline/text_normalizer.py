"""Text normalization for target-language (hi/ur) TTS preparation.

Deterministic, stdlib-only at import time, never raises. Applies, in order:
  1. whitespace / formatting cleanup (control chars, stray prosody or markup
     tokens — never emits prosody markup downstream),
  2. abbreviation expansion for common indic/urdu abbreviations,
  3. digits / numbers / currency / time / dates -> spoken words (delegated to the
     stage-6 numeric normalizer when available; otherwise a self-contained
     fallback keeps digits intact and never raises),
  4. punctuation cleanup (collapse runs of punctuation, remove stray leading
     punctuation, normalize straight quotes / ellipses).

All output is plain natural dialogue text — exactly what the TTS provider expects.
"""
from __future__ import annotations

import re
from typing import Any

_VALID_LANG = {"hi", "ur"}

# Abbreviation -> spoken-word expansions (longest match wins, case-insensitive).
_ABBREVIATIONS: tuple[tuple[str, str, str], ...] = (
    ("prof.", "फ़्रॉफेसर", "پروفیسور"),
    ("prof", "फ़्रॉफेसर", "پروفیسور"),
    ("Dr.", "डॉक्टर", "ڈاکٹر"),
    ("doctor", "डॉक्टर", "ڈاکٹر"),
    ("dr.", "डॉक्टर", "ڈاکٹر"),
    ("Mr.", "श्रीमान", "جناب"),
    ("mister", "श्रीमान", "جناب"),
    ("Mrs.", "श्रीमती", "محترمہ"),
    ("Ms.", "श्रीमती", "محترمہ"),
    ("Miss", "मुश्री", "مصری"),
    ("Sir", "श्रीमान", "جناب"),
    ("Shri", "श्री", "جناب"),
    ("Prof.", "फ़्रॉफेसर", "پروفیسور"),
    ("Vol.", "संस्करण", "جلد"),
    ("vol.", "संस्करण", "جلد"),
    ("Page", "पृष्ठ", "صفحہ"),
    ("pp.", "पृष्ठ", "صفحہ"),
    ("pg.", "पृष्ठ", "صفحہ"),
    ("No.", "नंबर", "نمبر"),
    ("no.", "नंबर", "نمبر"),
    ("Mrs.", "श्रीमती", "محترمہ"),
    ("Miss", "मुश्री", "مصری"),
    ("Mr", "श्रीमान", "جناب"),
    ("Mrs", "श्रीमती", "محترمہ"),
    ("Ms", "श्रीमती", "محترمہ"),
    ("Dr", "डॉक्टर", "ڈاکٹر"),
    ("Sir", "श्रीमान", "جناب"),
    ("Prof", "फ़्रॉफेसर", "پروفیسور"),
)

_PROSODY_MARKUP = re.compile(
    r"(\[[^\]]*\]|\([^)]*\)|<[^>]*>|\*|\|)",
    re.UNICODE,
)
_WHITESPACE_RUN = re.compile(r"\s+")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_PUNCT = re.compile(r"([?!.,।])\1+")
_ELLIPSIS = re.compile(r"(?<=\S)\.\.\.|…|\.\.|\.{3,}(?=\s|\.|$)")
_LEADING_PUNCT = re.compile(r"^[\s,;:.!?।]+(?=\S)")
_STRAY_MARKUP_WORDS = re.compile(r"(?i)\b(pause|breath|sigh|laughter|emphasis|whisper|shout|sobbing?|softly|loudly|speak|hesitant|interrupt)\b")

_VALID_ARABIC_DIGITS = re.compile(r"[0-9٠-٩۰-۹]")


def _safe_text(value: Any) -> str:
    try:
        return "" if value is None else str(value)
    except Exception:
        return ""


def _language_token(language: Any) -> str:
    try:
        token = str(language or "").strip().lower()
        return token if token in _VALID_LANG else ""
    except Exception:
        return ""


def _strip_prosody_markup(text: str) -> str:
    try:
        cleaned = _CONTROL_CHARS.sub(" ", text)
        cleaned = _PROSODY_MARKUP.sub(" ", cleaned)
        # remove stray prosody directive words
        cleaned = _STRAY_MARKUP_WORDS.sub(" ", cleaned)
        return cleaned
    except Exception:
        return text


def _expand_abbreviations(text: str, language: str) -> str:
    try:
        if not text:
            return text
        # longest match first so "Prof." wins over "Prof"
        for src, hi_repl, ur_repl in _ABBREVIATIONS:
            replacement = ur_repl if language == "ur" else hi_repl
            # word-boundary match; require that src is not followed by a letter
            pattern = re.compile(r"(?<![A-Za-z])" + re.escape(src) + r"(?![A-Za-z])", re.IGNORECASE)
            text = pattern.sub(replacement, text)
        return text
    except Exception:
        return text


def _collapse_punctuation(text: str) -> str:
    try:
        text = _MULTI_PUNCT.sub(lambda m: m.group(1), text)
        text = _ELLIPSIS.sub("…", text)
        text = _LEADING_PUNCT.sub("", text)
        text = text.replace("...", "…")
        return text.strip()
    except Exception:
        return text


def _flatten_text(text: str) -> str:
    try:
        text = _strip_prosody_markup(text)
        text = _WHITESPACE_RUN.sub(" ", text)
        text = _collapse_punctuation(text)
        return _WHITESPACE_RUN.sub(" ", text).strip()
    except Exception:
        return text


def _local_digit_expansion(text: str) -> str:
    """Fallback: normalize Indic digits to ASCII digits; keep rest intact."""
    try:
        translation = str.maketrans(
            "۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩٫٬",
            "01234567890123456789.,",
        )
        return text.translate(translation)
    except Exception:
        return text


def _number_normalize(text: str, language: str) -> str:
    """Delegate to the stage-6 numeric engine when available."""
    try:
        from stage6_tts import normalize_indic_text  # type: ignore

        return normalize_indic_text(text, language)
    except Exception:
        pass
    try:
        return _local_digit_expansion(text)
    except Exception:
        return text


def normalize_target_text(text: object, language: str, *, expand_abbreviations: bool = True) -> str:
    """Return clean, natural target-language text suitable for TTS synthesis.

    Never raises. ``expand_abbreviations`` toggles the abbreviation pass.
    """
    try:
        raw = _safe_text(text)
        if not raw:
            return ""
        lang = _language_token(language)
        if not lang:
            return raw.strip()
        cleaned = _flatten_text(raw)
        if not cleaned:
            return ""
        if expand_abbreviations:
            cleaned = _expand_abbreviations(cleaned, lang)
        cleaned = _number_normalize(cleaned, lang)
        # final cleanup pass (whitespace + punctuation) so numbers don't leave
        # trailing marks behind
        cleaned = _flatten_text(cleaned)
        return cleaned
    except Exception:
        return _safe_text(text).strip()


# Backwards-compatible alias used by callers that already think of this as
# "text normalization".
def normalize_text_for_tts(text: object, language: str) -> str:
    return normalize_target_text(text, language)


def normalize_register_purity(text: object, language: str) -> str:
    """Round-14 Hindi/Urdu register guard (additive, never raises).

    Enforces target-register purity: nukta-accurate Devanagari for Hindi
    (listed court terms + stray Arabic-Script cleanup) and clean Urdu
    Nastaliq orthography (stray Devanagari cleanup) while preserving
    intentional modern Latin loanwords.  Delegates to acoustic_mastery;
    returns the input unchanged on any issue.
    """
    try:
        from acoustic_mastery import normalize_register_purity as _core
        return _core(text, language)
    except Exception:
        return str(text if text is not None else "")
