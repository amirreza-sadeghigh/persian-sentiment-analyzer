"""Gradio demo: compare the classic baseline with ParsBERT on Persian text."""

from __future__ import annotations

import sys
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from persian_sentiment.baseline import BaselineSentimentModel, baseline_is_available
from persian_sentiment.labels import PERSIAN_LABELS
from persian_sentiment.transformer import TransformerSentimentModel

EXAMPLES = [
    ["غذا خیلی خوشمزه بود و سریع به دستم رسید، ممنون از پیک محترم."],
    ["کیفیت افتضاح بود، غذا سرد و دیر رسید و اصلاً راضی نبودم."],
    ["پیتزا معمولی بود؛ نه عالی، نه خیلی بد."],
    ["بسته بندی تمیز بود ولی حجم غذا نسبت به قیمت خیلی کم بود."],
]

CSS = """
.rtl-box textarea, .rtl-box input { direction: rtl; text-align: right; font-size: 1.05rem; }
footer { display: none !important; }
"""

_baseline: BaselineSentimentModel | None = None
_transformer: TransformerSentimentModel | None = None


def _get_baseline() -> BaselineSentimentModel:
    global _baseline
    if _baseline is None:
        _baseline = BaselineSentimentModel.load()
    return _baseline


def _get_transformer() -> TransformerSentimentModel:
    global _transformer
    if _transformer is None:
        _transformer = TransformerSentimentModel()
    return _transformer


def _format_prediction(title: str, result: dict) -> str:
    label = result["label"]
    persian = PERSIAN_LABELS[label]
    confidence = result["confidence"] * 100
    pos = result["probabilities"]["positive"] * 100
    neg = result["probabilities"]["negative"] * 100
    return (
        f"### {title}\n"
        f"**{label} / {persian}**  \n"
        f"Confidence: **{confidence:.1f}%**  \n"
        f"Positive: {pos:.1f}% · Negative: {neg:.1f}%"
    )


def analyze(text: str) -> tuple[str, str, str]:
    cleaned = (text or "").strip()
    if not cleaned:
        empty = "Please enter a Persian sentence."
        return empty, empty, ""

    notes: list[str] = []
    if baseline_is_available():
        baseline_md = _format_prediction("Classic baseline", _get_baseline().predict_one(cleaned))
    else:
        baseline_md = (
            "### Classic baseline\n"
            "Model artifact not found. Run `python scripts/train_baseline.py`."
        )
        notes.append("Baseline artifact is missing.")

    try:
        transformer_md = _format_prediction(
            "ParsBERT transformer",
            _get_transformer().predict_one(cleaned),
        )
    except Exception as exc:  # pragma: no cover - demo fallback
        transformer_md = f"### ParsBERT transformer\nCould not load the model: `{exc}`"
        notes.append("Transformer weights are downloaded from Hugging Face on first run.")

    normalized = _get_baseline().predict_one(cleaned)["normalized_text"] if baseline_is_available() else cleaned
    detail = f"Normalized text: `{normalized}`"
    if notes:
        detail += "  \n" + " ".join(notes)
    return baseline_md, transformer_md, detail


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Persian Sentiment Analyzer") as demo:
        gr.Markdown(
            """
            # Persian Sentiment Analyzer
            Classify Persian (Farsi) text as **positive** or **negative**.
            Two models run side by side: a Hazm + TF-IDF logistic regression baseline,
            and the public ParsBERT SnappFood checkpoint.

            متن فارسی را وارد کنید تا هر دو مدل آن را مثبت یا منفی طبقه‌بندی کنند.
            """
        )
        with gr.Row():
            with gr.Column(scale=3):
                textbox = gr.Textbox(
                    label="Persian text / متن فارسی",
                    placeholder="مثلاً: غذا خیلی خوشمزه بود و سریع رسید",
                    lines=5,
                    elem_classes=["rtl-box"],
                    rtl=True,
                )
                submit = gr.Button("Analyze sentiment", variant="primary")
            with gr.Column(scale=2):
                gr.Examples(examples=EXAMPLES, inputs=textbox, label="Try an example")
        with gr.Row():
            baseline_out = gr.Markdown()
            transformer_out = gr.Markdown()
        detail_out = gr.Markdown()
        submit.click(analyze, inputs=textbox, outputs=[baseline_out, transformer_out, detail_out])
        textbox.submit(analyze, inputs=textbox, outputs=[baseline_out, transformer_out, detail_out])
        gr.Markdown(
            "Models are evaluated on the official SnappFood test split. "
            "See the README for measured accuracy and macro F1."
        )
    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(css=CSS, theme=gr.themes.Soft())
