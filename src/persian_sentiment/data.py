"""Download and load the official SnappFood sentiment splits."""

from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests

from persian_sentiment.config import (
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    SNAPPFOOD_DRIVE_URL,
    SNAPPFOOD_GITHUB_BASE,
)
from persian_sentiment.labels import to_sentiment

SPLIT_FILES = {
    "train": "train.csv",
    "dev": "dev.csv",
    "validation": "dev.csv",
    "test": "test.csv",
}
VALID_SNAPFOOD_LABELS = {"HAPPY", "SAD"}


def _download(url: str, timeout: int = 120) -> bytes:
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    return response.content


def _looks_like_zip(payload: bytes) -> bool:
    return payload[:2] == b"PK"


def download_snappfood(raw_dir: Path | None = None, force: bool = False) -> Path:
    """Download the official SnappFood CSVs into ``data/raw/snappfood``."""
    raw_dir = Path(raw_dir) if raw_dir is not None else RAW_DATA_DIR
    raw_dir.mkdir(parents=True, exist_ok=True)
    expected = [raw_dir / name for name in ("train.csv", "dev.csv", "test.csv")]
    if not force and all(path.exists() and path.stat().st_size > 0 for path in expected):
        return raw_dir

    try:
        payload = _download(SNAPPFOOD_DRIVE_URL)
        if _looks_like_zip(payload):
            with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                archive.extractall(raw_dir.parent)
            extracted = raw_dir.parent / "snappfood"
            if extracted.exists():
                return extracted
    except requests.RequestException:
        pass

    # Fallback mirror used only if the original archive is unavailable.
    for split_name in ("train.csv", "dev.csv", "test.csv"):
        dest = raw_dir / split_name
        dest.write_bytes(_download(f"{SNAPPFOOD_GITHUB_BASE}/{split_name}"))
    return raw_dir


def _read_table(path: Path) -> pd.DataFrame:
    """Read a SnappFood CSV/TSV, recovering rows with unquoted commas if needed."""
    with path.open("r", encoding="utf-8") as handle:
        sample = handle.read(4096)
    dialect_sep = "\t" if sample.count("\t") >= sample.count(",") else ","
    frame = pd.read_csv(path, sep=dialect_sep)
    if "comment" in frame.columns and "label" in frame.columns:
        labels = set(frame["label"].dropna().astype(str).str.strip().unique())
        if labels <= VALID_SNAPFOOD_LABELS and frame["comment"].notna().all():
            return frame.loc[:, ["comment", "label"]].copy()
    return _recover_broken_csv(path)


def _recover_broken_csv(path: Path) -> pd.DataFrame:
    """Rebuild comment/label pairs from a CSV whose comments contain commas."""
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for raw in reader:
            parsed = _parse_broken_row(raw)
            if parsed is not None:
                rows.append(parsed)
    if not rows:
        raise ValueError(f"Could not parse any labeled rows from {path}")
    return pd.DataFrame(rows)


def _parse_broken_row(raw: list[str]) -> dict[str, str] | None:
    label_idx = None
    for idx, value in enumerate(raw):
        token = value.strip()
        if token not in VALID_SNAPFOOD_LABELS:
            continue
        nxt = raw[idx + 1].strip() if idx + 1 < len(raw) else ""
        if nxt in {"0", "1", "0.0", "1.0"}:
            label_idx = idx
            break
        if label_idx is None:
            label_idx = idx
    if label_idx is None or label_idx == 0:
        return None
    comment = ",".join(raw[1:label_idx]).strip()
    label = raw[label_idx].strip()
    if not comment or label not in VALID_SNAPFOOD_LABELS:
        return None
    return {"comment": comment, "label": label}


def load_split(
    split: str,
    *,
    raw_dir: Path | None = None,
    download: bool = True,
) -> pd.DataFrame:
    """Load one official split with ``text``, ``label``, and ``label_id`` columns."""
    if split not in SPLIT_FILES:
        raise ValueError(f"Unknown split {split!r}. Use train, dev, or test.")
    raw_dir = Path(raw_dir) if raw_dir is not None else RAW_DATA_DIR
    if download:
        raw_dir = download_snappfood(raw_dir)
    path = raw_dir / SPLIT_FILES[split]
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Run download_snappfood() or scripts/evaluate.py first."
        )

    frame = _read_table(path)
    frame = frame.rename(columns={"comment": "text"})
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = frame["label"].map(to_sentiment)
    frame = frame[frame["text"].str.len() > 0]
    frame["label_id"] = frame["label"].map({"negative": 0, "positive": 1}).astype(int)
    return frame.reset_index(drop=True)


def load_dataset_splits(
    splits: Iterable[str] = ("train", "dev", "test"),
    *,
    download: bool = True,
) -> dict[str, pd.DataFrame]:
    """Load several official splits as a name -> DataFrame mapping."""
    return {split: load_split(split, download=download) for split in splits}


def cache_processed_splits(output_dir: Path | None = None) -> dict[str, Path]:
    """Write cleaned CSVs under ``data/processed`` for faster reloads."""
    output_dir = Path(output_dir) if output_dir is not None else PROCESSED_DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    for split, frame in load_dataset_splits().items():
        path = output_dir / f"{split}.csv"
        frame.to_csv(path, index=False)
        written[split] = path
    return written
