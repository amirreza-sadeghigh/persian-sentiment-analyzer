"""Tests for label mapping and metric helpers."""

import numpy as np
import pytest

from persian_sentiment.labels import to_label_id, to_sentiment
from persian_sentiment.metrics import compute_metrics


def test_snappfood_labels_map_to_sentiment() -> None:
    assert to_sentiment("HAPPY") == "positive"
    assert to_sentiment("SAD") == "negative"
    assert to_label_id("HAPPY") == 1
    assert to_label_id("SAD") == 0


def test_unknown_label_raises() -> None:
    with pytest.raises(ValueError):
        to_sentiment("NEUTRAL")


def test_compute_metrics_perfect_predictions() -> None:
    y_true = np.array([0, 1, 0, 1])
    metrics = compute_metrics(y_true, y_true)
    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]
    assert metrics["n_samples"] == 4
