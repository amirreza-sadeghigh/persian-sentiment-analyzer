#!/usr/bin/env python3
"""Download and cache the official SnappFood sentiment splits."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persian_sentiment.data import cache_processed_splits, download_snappfood, load_split


def main() -> None:
    raw_dir = download_snappfood()
    print(f"Raw files are in {raw_dir}")
    for split in ("train", "dev", "test"):
        frame = load_split(split)
        counts = frame["label"].value_counts().to_dict()
        print(f"{split:5s}  n={len(frame):6,d}  {counts}")
    written = cache_processed_splits()
    for split, path in written.items():
        print(f"Wrote {path}")


if __name__ == "__main__":
    main()
