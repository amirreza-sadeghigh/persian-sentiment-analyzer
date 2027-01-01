"""Classic ML baseline: Hazm normalization + TF-IDF + logistic regression."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from persian_sentiment.config import BASELINE_METADATA_PATH, BASELINE_MODEL_PATH, RANDOM_SEED
from persian_sentiment.labels import ID_TO_LABEL
from persian_sentiment.preprocess import normalize_corpus, normalize_persian


def build_baseline_pipeline(
    *,
    max_word_features: int = 60_000,
    max_char_features: int = 40_000,
    c_value: float = 4.0,
) -> Pipeline:
    """Create the unfitted TF-IDF + logistic regression pipeline."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=max_word_features,
                    sublinear_tf=True,
                    token_pattern=r"(?u)\b\w+\b",
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=max_char_features,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    # scikit-learn 1.10 replaced C with alpha (alpha = 1/C).
    classifier = LogisticRegression(
        alpha=1.0 / c_value,
        max_iter=1000,
        solver="lbfgs",
        random_state=RANDOM_SEED,
    )
    return Pipeline([("features", features), ("clf", classifier)])


class BaselineSentimentModel:
    """Trainable wrapper around the classic Persian sentiment pipeline."""

    def __init__(self, pipeline: Pipeline | None = None) -> None:
        self.pipeline = pipeline if pipeline is not None else build_baseline_pipeline()

    def fit(self, texts: list[str], labels: list[int]) -> "BaselineSentimentModel":
        normalized = normalize_corpus(texts)
        self.pipeline.fit(normalized, labels)
        return self

    def predict(self, texts: list[str]) -> np.ndarray:
        normalized = normalize_corpus(texts)
        return self.pipeline.predict(normalized)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        normalized = normalize_corpus(texts)
        return self.pipeline.predict_proba(normalized)

    def predict_one(self, text: str) -> dict[str, Any]:
        """Return label, confidence, and class probabilities for one string."""
        probabilities = self.predict_proba([text])[0]
        classes = list(self.pipeline.named_steps["clf"].classes_)
        scored = {
            ID_TO_LABEL[int(cls)]: float(prob) for cls, prob in zip(classes, probabilities)
        }
        label_id = int(classes[int(np.argmax(probabilities))])
        label = ID_TO_LABEL[label_id]
        return {
            "label": label,
            "confidence": scored[label],
            "probabilities": scored,
            "normalized_text": normalize_persian(text),
        }

    def save(self, model_path: Path | None = None, metadata: dict[str, Any] | None = None) -> Path:
        model_path = Path(model_path) if model_path is not None else BASELINE_MODEL_PATH
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, model_path)
        meta_path = model_path.with_name("metadata.json")
        payload = metadata or {}
        payload.setdefault("model_type", "tfidf_logreg")
        payload.setdefault("normalization", "hazm+persian-char-maps")
        meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return model_path

    @classmethod
    def load(cls, model_path: Path | None = None) -> "BaselineSentimentModel":
        model_path = Path(model_path) if model_path is not None else BASELINE_MODEL_PATH
        if not model_path.exists():
            raise FileNotFoundError(
                f"Baseline artifact not found at {model_path}. "
                "Run `python scripts/train_baseline.py` first."
            )
        pipeline = joblib.load(model_path)
        return cls(pipeline=pipeline)


def baseline_is_available(model_path: Path | None = None) -> bool:
    path = Path(model_path) if model_path is not None else BASELINE_MODEL_PATH
    return path.exists()


def load_baseline_metadata(path: Path | None = None) -> dict[str, Any]:
    meta_path = Path(path) if path is not None else BASELINE_METADATA_PATH
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))
