"""Label maps between SnappFood tags and human-readable sentiment."""

from __future__ import annotations

SENTIMENT_LABELS: tuple[str, str] = ("negative", "positive")

# SnappFood uses HAPPY / SAD. The public ParsBERT checkpoint uses the same ids.
SNAPFOOD_TO_SENTIMENT: dict[str, str] = {
    "HAPPY": "positive",
    "SAD": "negative",
    "LABEL_0": "positive",
    "LABEL_1": "negative",
    "positive": "positive",
    "negative": "negative",
}

LABEL_TO_ID: dict[str, int] = {"negative": 0, "positive": 1}
ID_TO_LABEL: dict[int, str] = {0: "negative", 1: "positive"}

PERSIAN_LABELS: dict[str, str] = {
    "negative": "منفی",
    "positive": "مثبت",
}


def to_sentiment(label: str) -> str:
    """Map a dataset or model label onto ``positive`` / ``negative``."""
    key = str(label).strip()
    if key not in SNAPFOOD_TO_SENTIMENT:
        raise ValueError(f"Unknown sentiment label: {label!r}")
    return SNAPFOOD_TO_SENTIMENT[key]


def to_label_id(label: str) -> int:
    """Return the integer id used by scikit-learn metrics."""
    return LABEL_TO_ID[to_sentiment(label)]
