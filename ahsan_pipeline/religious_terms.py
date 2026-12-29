"""Religious / sacred vocabulary that must keep its established pronunciation.

These words are locked in Stage 5 the same way curated character names are:
the translator must write the listed target-script spelling (which preserves
the original pronunciation) instead of translating the meaning or guessing a
transliteration.  Matching is token-based on folded text (case, diacritics and
Turkish dotless/dotted i folded), so "İnşallah", "Inşallah" and "inshallah"
share one entry and "hac" never matches inside "hacı".

Entries are (folded source token sequence, Urdu spelling, Hindi spelling).
"""

from __future__ import annotations

import re
import unicodedata

# (source tokens as they appear in Turkish / Arabic-origin subtitles, ur, hi)
RELIGIOUS_TERM_ENTRIES: tuple[tuple[tuple[str, ...], str, str], ...] = (
    # Formulaic phrases first so longer sequences win over their parts.
    (("allahu", "ekber"), "اللہ اکبر", "अल्लाहु अकबर"),
    (("allahu", "akbar"), "اللہ اکبر", "अल्लाहु अकबर"),
    (("insallah",), "انشاء اللہ", "इंशाअल्लाह"),
    (("inshallah",), "انشاء اللہ", "इंशाअल्लाह"),
    (("masallah",), "ماشاء اللہ", "माशाअल्लाह"),
    (("mashallah",), "ماشاء اللہ", "माशाअल्लाह"),
    (("bismillah",), "بسم اللہ", "बिस्मिल्लाह"),
    (("allah",), "اللہ", "अल्लाह"),
    (("kuran",), "قرآن", "क़ुरआन"),
    (("quran",), "قرآن", "क़ुरआन"),
    (("namaz",), "نماز", "नमाज़"),
    (("ramazan",), "رمضان", "रमज़ान"),
    (("ramadan",), "رمضان", "रमज़ान"),
    (("iftar",), "افطار", "इफ़्तार"),
    (("hadis",), "حدیث", "हदीस"),
    (("hadith",), "حدیث", "हदीस"),
    (("ayet",), "آیت", "आयत"),
    (("kabe",), "کعبہ", "काबा"),
    (("cennet",), "جنت", "जन्नत"),
    (("cehennem",), "جہنم", "जहन्नम"),
    (("peygamber",), "پیغمبر", "पैगंबर"),
    (("cuma",), "جمعہ", "जुमा"),
    (("bayram",), "عید", "ईद"),
    (("ezan",), "اذان", "अज़ान"),
    (("dua",), "دعا", "दुआ"),
    (("imam",), "امام", "इमाम"),
    (("hac",), "حج", "हज"),
)

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def _fold_token(token: str) -> str:
    raw = token.replace("İ", "i").replace("I", "i").replace("ı", "i")
    decomposed = unicodedata.normalize("NFKD", raw)
    out = []
    for character in decomposed:
        if unicodedata.category(character).startswith("M"):
            continue
        folded = character.casefold()
        if folded.isalnum():
            out.append(folded)
    return "".join(out)


def religious_term_hits(source_text: str, target_language: str) -> list[dict]:
    """Return locked religious terms found in one source line.

    Each hit: {"source_form", "target_form", "kind": "religious", "_pos"}.
    Overlapping entries are resolved longest-first; a token is used once.
    """
    try:
        is_urdu = str(target_language or "").casefold() in {"ur", "urdu"}
        raw_tokens = _TOKEN_RE.findall(str(source_text or ""))
        folded = [_fold_token(t) for t in raw_tokens]
        used = [False] * len(folded)
        hits: list[dict] = []
        for seq, ur_form, hi_form in sorted(
            RELIGIOUS_TERM_ENTRIES, key=lambda e: -len(e[0])
        ):
            n = len(seq)
            for start in range(0, len(folded) - n + 1):
                if tuple(folded[start:start + n]) != seq:
                    continue
                if any(used[start:start + n]):
                    continue
                for i in range(start, start + n):
                    used[i] = True
                hits.append({
                    "source_form": " ".join(raw_tokens[start:start + n]),
                    "target_form": ur_form if is_urdu else hi_form,
                    "kind": "religious",
                    "_pos": start,
                })
        hits.sort(key=lambda h: h["_pos"])
        return hits
    except Exception:
        return []
