"""Inference wrapper around the public ParsBERT SnappFood sentiment model."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from persian_sentiment.config import (
    TRANSFORMER_BATCH_SIZE,
    TRANSFORMER_MAX_LENGTH,
    TRANSFORMER_MODEL_ID,
)
from persian_sentiment.labels import to_sentiment
from persian_sentiment.preprocess import normalize_persian


class TransformerSentimentModel:
    """CPU-friendly inference for ``HooshvareLab/bert-fa-base-uncased-sentiment-snappfood``."""

    def __init__(
        self,
        model_id: str = TRANSFORMER_MODEL_ID,
        *,
        max_length: int = TRANSFORMER_MAX_LENGTH,
        batch_size: int = TRANSFORMER_BATCH_SIZE,
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = {
            int(idx): to_sentiment(label) for idx, label in self.model.config.id2label.items()
        }

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Return an ``(n, 2)`` array with columns ``[negative, positive]``."""
        if not texts:
            return np.zeros((0, 2), dtype=np.float32)

        normalized = [normalize_persian(text) or " " for text in texts]
        chunks: list[np.ndarray] = []
        for start in range(0, len(normalized), self.batch_size):
            batch = normalized[start : start + self.batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.no_grad():
                logits = self.model(**encoded).logits
                probs = torch.softmax(logits, dim=-1).cpu().numpy()
            chunks.append(self._reorder_probabilities(probs))
        return np.vstack(chunks)

    def _reorder_probabilities(self, probs: np.ndarray) -> np.ndarray:
        """Align model columns to ``[negative, positive]``."""
        ordered = np.zeros_like(probs)
        for src_idx, label in self.id2label.items():
            dest_idx = 0 if label == "negative" else 1
            ordered[:, dest_idx] = probs[:, src_idx]
        return ordered

    def predict(self, texts: list[str]) -> np.ndarray:
        probabilities = self.predict_proba(texts)
        return np.argmax(probabilities, axis=1)

    def predict_one(self, text: str) -> dict[str, Any]:
        probabilities = self.predict_proba([text])[0]
        label_id = int(np.argmax(probabilities))
        label = "negative" if label_id == 0 else "positive"
        scored = {"negative": float(probabilities[0]), "positive": float(probabilities[1])}
        return {
            "label": label,
            "confidence": scored[label],
            "probabilities": scored,
            "normalized_text": normalize_persian(text),
        }
