#!/usr/bin/env python3
"""Train the TF-IDF + logistic regression baseline on the SnappFood train split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persian_sentiment.baseline import BaselineSentimentModel
from persian_sentiment.config import ARTIFACTS_DIR, BASELINE_MODEL_PATH
from persian_sentiment.data import load_split
from persian_sentiment.metrics import compute_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=BASELINE_MODEL_PATH,
        help="Where to save the fitted pipeline.",
    )
    parser.add_argument(
        "--eval-dev",
        action="store_true",
        help="Also score the official development split after training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train = load_split("train")
    model = BaselineSentimentModel()
    print(f"Training baseline on {len(train):,} SnappFood comments...")
    model.fit(train["text"].tolist(), train["label_id"].tolist())

    metadata = {
        "dataset": "SnappFood user comments (official ParsBERT split)",
        "n_train": int(len(train)),
        "features": "word 1-2 grams + char_wb 3-5 grams",
        "classifier": "LogisticRegression(alpha=0.25, solver=lbfgs)",
    }

    if args.eval_dev:
        dev = load_split("dev")
        preds = model.predict(dev["text"].tolist())
        metrics = compute_metrics(dev["label_id"].tolist(), preds)
        metadata["dev_metrics"] = {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
        }
        print(
            f"Dev accuracy={metrics['accuracy']:.4f}  "
            f"macro F1={metrics['macro_f1']:.4f}"
        )

    saved = model.save(args.output, metadata=metadata)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Saved baseline to {saved}")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
