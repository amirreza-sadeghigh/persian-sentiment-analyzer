#!/usr/bin/env python3
"""Evaluate the baseline and ParsBERT model on the same held-out test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from persian_sentiment.baseline import BaselineSentimentModel, baseline_is_available
from persian_sentiment.config import ARTIFACTS_DIR, BASELINE_MODEL_PATH, TRANSFORMER_MODEL_ID
from persian_sentiment.data import load_split
from persian_sentiment.metrics import compute_metrics
from persian_sentiment.plots import save_confusion_matrix
from persian_sentiment.transformer import TransformerSentimentModel


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--split",
        default="test",
        choices=["dev", "test"],
        help="Held-out split used for the comparison. Default: official test.",
    )
    parser.add_argument(
        "--skip-transformer",
        action="store_true",
        help="Evaluate only the classic baseline.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ARTIFACTS_DIR,
        help="Directory for metrics, predictions, and plots.",
    )
    return parser.parse_args()


def _ensure_baseline() -> BaselineSentimentModel:
    if not baseline_is_available():
        raise SystemExit(
            f"Baseline artifact missing at {BASELINE_MODEL_PATH}. "
            "Run `python scripts/train_baseline.py` first."
        )
    return BaselineSentimentModel.load()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_split(args.split)
    texts = frame["text"].tolist()
    y_true = frame["label_id"].to_numpy()
    print(f"Evaluating on official {args.split} split: {len(frame):,} comments")

    baseline = _ensure_baseline()
    baseline_pred = baseline.predict(texts)
    baseline_proba = baseline.predict_proba(texts)
    baseline_metrics = compute_metrics(y_true, baseline_pred)
    save_confusion_matrix(
        baseline_metrics["confusion_matrix"],
        output_dir / "confusion_matrix_baseline.png",
        title="Baseline: TF-IDF + logistic regression",
    )

    results: dict[str, object] = {
        "dataset": {
            "name": "SnappFood Persian user comments",
            "source": "Official split released with ParsBERT (HooshvareLab)",
            "hf_model": TRANSFORMER_MODEL_ID,
            "split": args.split,
            "n_samples": int(len(frame)),
            "label_definition": {
                "positive": "HAPPY",
                "negative": "SAD",
            },
        },
        "baseline": {
            "name": "Hazm + TF-IDF + logistic regression",
            **{k: baseline_metrics[k] for k in (
                "accuracy",
                "macro_f1",
                "macro_precision",
                "macro_recall",
                "confusion_matrix",
                "n_samples",
            )},
            "classification_report": baseline_metrics["classification_report"],
        },
    }

    predictions = pd.DataFrame(
        {
            "text": texts,
            "true_label": frame["label"].tolist(),
            "baseline_pred": ["negative" if p == 0 else "positive" for p in baseline_pred],
            "baseline_confidence": baseline_proba.max(axis=1),
        }
    )

    if not args.skip_transformer:
        print(f"Running transformer inference with {TRANSFORMER_MODEL_ID}...")
        transformer = TransformerSentimentModel()
        transformer_proba = transformer.predict_proba(texts)
        transformer_pred = transformer_proba.argmax(axis=1)
        transformer_metrics = compute_metrics(y_true, transformer_pred)
        save_confusion_matrix(
            transformer_metrics["confusion_matrix"],
            output_dir / "confusion_matrix_transformer.png",
            title="ParsBERT SnappFood sentiment model",
        )
        results["transformer"] = {
            "name": TRANSFORMER_MODEL_ID,
            **{k: transformer_metrics[k] for k in (
                "accuracy",
                "macro_f1",
                "macro_precision",
                "macro_recall",
                "confusion_matrix",
                "n_samples",
            )},
            "classification_report": transformer_metrics["classification_report"],
        }
        predictions["transformer_pred"] = [
            "negative" if p == 0 else "positive" for p in transformer_pred
        ]
        predictions["transformer_confidence"] = transformer_proba.max(axis=1)

    results_path = output_dir / "results.json"
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    predictions.to_csv(output_dir / f"{args.split}_predictions.csv", index=False)

    print("\n=== Results ===")
    print(
        f"Baseline     accuracy={results['baseline']['accuracy']:.4f}  "
        f"macro F1={results['baseline']['macro_f1']:.4f}"
    )
    if "transformer" in results:
        transformer_block = results["transformer"]
        print(
            f"Transformer  accuracy={transformer_block['accuracy']:.4f}  "
            f"macro F1={transformer_block['macro_f1']:.4f}"
        )
    print(f"Wrote {results_path}")


if __name__ == "__main__":
    main()
