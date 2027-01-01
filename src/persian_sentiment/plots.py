"""Plot helpers for confusion matrices and demo figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from persian_sentiment.labels import SENTIMENT_LABELS


def save_confusion_matrix(
    matrix: list[list[int]] | np.ndarray,
    path: Path,
    *,
    title: str,
) -> Path:
    """Save a labeled confusion-matrix heatmap."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.asarray(matrix)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    sns.heatmap(
        values,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=list(SENTIMENT_LABELS),
        yticklabels=list(SENTIMENT_LABELS),
        ax=ax,
    )
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path
