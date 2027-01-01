"""Persian text normalization used by the classic ML baseline."""

from __future__ import annotations

import re
from functools import lru_cache

from hazm import Normalizer

_WHITESPACE_RE = re.compile(r"\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_LATIN_DIGIT_RE = re.compile(r"[0-9]")
_ARABIC_DIGIT_RE = re.compile(r"[٠-٩]")

# Fallback maps if a caller wants a lightweight normalize without hazm extras.
_ARABIC_TO_PERSIAN = str.maketrans(
    {
        "ي": "ی",
        "ك": "ک",
        "ة": "ه",
        "ۀ": "ه",
        "ؤ": "و",
        "إ": "ا",
        "أ": "ا",
        "ٱ": "ا",
    }
)
_DIGIT_TO_PERSIAN = str.maketrans("0123456789٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹۰۱۲۳۴۵۶۷۸۹")


@lru_cache(maxsize=1)
def _hazm_normalizer() -> Normalizer:
    return Normalizer()


def normalize_persian(text: str, *, use_hazm: bool = True) -> str:
    """Normalize Persian text for modeling and demo inference.

    Steps:
    - coerce to string and strip
    - drop URLs
    - map Arabic yeh/kaf and related letters to Persian forms
    - optionally run Hazm's normalizer (ZWNJ, spacing, character variants)
    - unify digits to Persian digits
    - collapse repeated whitespace
    """
    if text is None:
        return ""
    cleaned = str(text).strip()
    if not cleaned:
        return ""

    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = cleaned.translate(_ARABIC_TO_PERSIAN)

    if use_hazm:
        cleaned = _hazm_normalizer().normalize(cleaned)

    cleaned = cleaned.translate(_DIGIT_TO_PERSIAN)
    cleaned = _LATIN_DIGIT_RE.sub(lambda m: "۰۱۲۳۴۵۶۷۸۹"[int(m.group())], cleaned)
    cleaned = _ARABIC_DIGIT_RE.sub(
        lambda m: "۰۱۲۳۴۵۶۷۸۹"["٠١٢٣٤٥٦٧٨٩".index(m.group())], cleaned
    )
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_corpus(texts: list[str], *, use_hazm: bool = True) -> list[str]:
    """Normalize a list of documents."""
    return [normalize_persian(text, use_hazm=use_hazm) for text in texts]
