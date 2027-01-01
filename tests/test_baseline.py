"""Smoke tests for the classic ML baseline."""

from pathlib import Path

from persian_sentiment.baseline import BaselineSentimentModel, build_baseline_pipeline


TOY_TEXTS = [
    "غذا عالی و خوشمزه بود",
    "خیلی راضی بودم ممنون",
    "کیفیت افتضاح و غذا سرد بود",
    "اصلا راضی نبودم دیر رسید",
    "عالی بود سریع رسید",
    "بدمزه و بی کیفیت بود",
]
TOY_LABELS = [1, 1, 0, 0, 1, 0]


def test_pipeline_has_expected_steps() -> None:
    pipeline = build_baseline_pipeline(max_word_features=1000, max_char_features=1000)
    assert "features" in pipeline.named_steps
    assert "clf" in pipeline.named_steps


def test_baseline_fit_predict_and_roundtrip(tmp_path: Path) -> None:
    model = BaselineSentimentModel(
        pipeline=build_baseline_pipeline(max_word_features=2000, max_char_features=2000)
    )
    model.fit(TOY_TEXTS, TOY_LABELS)
    prediction = model.predict_one("غذا خیلی خوشمزه بود")
    assert prediction["label"] in {"positive", "negative"}
    assert 0.0 <= prediction["confidence"] <= 1.0
    assert abs(sum(prediction["probabilities"].values()) - 1.0) < 1e-6

    artifact = tmp_path / "pipeline.joblib"
    model.save(artifact, metadata={"n_train": len(TOY_TEXTS)})
    loaded = BaselineSentimentModel.load(artifact)
    restored = loaded.predict_one("غذا خیلی خوشمزه بود")
    assert restored["label"] == prediction["label"]
