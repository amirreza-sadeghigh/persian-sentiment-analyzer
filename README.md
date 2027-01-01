# Persian Sentiment Analyzer

Classify Persian (Farsi) text as **positive** or **negative**, and compare a classic machine-learning baseline with a pretrained ParsBERT model on the same held-out test split.

This repository is a portfolio project: clean Python packaging, measured evaluation numbers, a Gradio demo, tests, and a reproducible notebook.

![Gradio demo](artifacts/demo.png)

## Results

Both models were evaluated on the official SnappFood **test** split: **7,000** comments, balanced 3,500 / 3,500. Numbers below were measured in this repository; they are not copied from a paper.

| Model | Accuracy | Macro F1 | Macro precision | Macro recall |
| --- | ---: | ---: | ---: | ---: |
| Hazm + TF-IDF + logistic regression | 0.8597 | 0.8596 | 0.8604 | 0.8597 |
| ParsBERT SnappFood (`HooshvareLab/bert-fa-base-uncased-sentiment-snappfood`) | 0.8761 | 0.8761 | 0.8772 | 0.8761 |

The transformer is stronger on this split, especially on negative recall. The linear baseline is still competitive and much cheaper to train and serve.

### Confusion matrices

Rows are true labels, columns are predicted labels. Label order is `negative`, `positive`.

**Baseline** — `[[3085, 415], [567, 2933]]`

![Baseline confusion matrix](artifacts/confusion_matrix_baseline.png)

**ParsBERT** — `[[3161, 339], [528, 2972]]`

![ParsBERT confusion matrix](artifacts/confusion_matrix_transformer.png)

Full metrics, including per-class precision/recall, are in [`artifacts/results.json`](artifacts/results.json). Test-set predictions are in [`artifacts/test_predictions.csv`](artifacts/test_predictions.csv).

The original ParsBERT paper reports F1 **87.98** on SnappFood. The 87.61 macro F1 measured here is close; small gaps are expected across library versions, tokenization, and max sequence length (256 in this project).

## How it works

1. **Dataset.** Official SnappFood user comments released with ParsBERT: 56,700 train / 6,300 dev / 7,000 test. Labels are `HAPPY` (positive) and `SAD` (negative). The split has no neutral class, so the task stays binary.
2. **Normalization.** Persian text is cleaned with character maps (Arabic yeh/kaf → Persian yeh/kaf), URL removal, digit unification, and [Hazm](https://github.com/roshan-research/hazm).
3. **Baseline.** Word 1–2 gram TF-IDF plus character 3–5 gram TF-IDF, then logistic regression. Trained only on the official train split. The fitted pipeline is saved at `models/baseline/pipeline.joblib` (~5 MB).
4. **Transformer.** Inference with the public ParsBERT checkpoint fine-tuned on SnappFood. Weights are downloaded from Hugging Face at runtime and are not committed.
5. **Evaluation.** Both models score the same official test comments. Metrics: accuracy, macro F1, and confusion matrix.

The public transformer was originally fine-tuned on SnappFood by HooshvareLab. This project does **not** retrain it. The baseline is trained here, then both models are compared on the held-out official test split.

## Demo

```bash
python app.py
```

Open the local Gradio URL, type a Persian sentence, and compare both models with confidence scores.

Example input:

> غذا خیلی خوشمزه بود و سریع به دستم رسید، ممنون از پیک محترم.

## Setup

Python 3.10+ is required. CPU is enough.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

## Usage

```bash
# Download the official SnappFood splits
python scripts/download_data.py

# Train (or retrain) the classic baseline
python scripts/train_baseline.py --eval-dev

# Evaluate both models on the official test split
python scripts/evaluate.py

# Launch the web demo
python app.py

# Run tests
pytest
```

To reproduce the reported tables from saved artifacts, open [`notebooks/evaluation.ipynb`](notebooks/evaluation.ipynb). Set `RERUN_EVALUATION = True` in the notebook to recompute training and evaluation.

The first transformer run downloads `HooshvareLab/bert-fa-base-uncased-sentiment-snappfood` from Hugging Face.

## Project structure

```
.
├── app.py                      # Gradio demo
├── artifacts/                  # Measured metrics, plots, demo screenshot
├── data/                       # Downloaded SnappFood files (gitignored)
├── models/baseline/            # Saved TF-IDF + logistic regression pipeline
├── notebooks/evaluation.ipynb  # Reproducible evaluation notebook
├── scripts/
│   ├── download_data.py
│   ├── train_baseline.py
│   └── evaluate.py
├── src/persian_sentiment/      # Library code
│   ├── baseline.py
│   ├── data.py
│   ├── metrics.py
│   ├── preprocess.py
│   └── transformer.py
├── tests/
├── requirements.txt
├── pyproject.toml
├── LICENSE
└── README.md
```

## Dataset and model credit

- **SnappFood comments.** Persian food-delivery reviews labeled Happy / Sad. Distributed with the ParsBERT project by HooshvareLab: [dataset notes](https://hooshvare.github.io/docs/datasets/sa) and the [ParsBERT sentiment model card](https://huggingface.co/HooshvareLab/bert-fa-base-uncased-sentiment-snappfood).
- **ParsBERT.** Mehrdad Farahani, Mohammad Gharachorloo, Marzieh Farahani, and Mohammad Manthouri. *ParsBERT: Transformer-based Model for Persian Language Understanding.* arXiv:2005.12515, 2020.
- **Checkpoint used for inference.** [`HooshvareLab/bert-fa-base-uncased-sentiment-snappfood`](https://huggingface.co/HooshvareLab/bert-fa-base-uncased-sentiment-snappfood).
- **Hazm.** Persian NLP toolkit used for normalization.

Please cite the ParsBERT paper if you use the dataset or checkpoint in research.

## Future work

- Add a neutral class with a dataset that labels it cleanly, such as Digikala `recommended` / `no_idea` / `not_recommended`.
- Fine-tune ParsBERT (or a smaller DistilBERT-fa model) on the same train split and compare against the public checkpoint.
- Calibrate probabilities and add a reject option for low-confidence predictions.
- Export the baseline to ONNX and measure CPU latency in the demo.
- Evaluate on a second domain (product reviews vs. food delivery) to test robustness.

## خلاصه فارسی

این پروژه متن فارسی را به دو کلاس **مثبت** و **منفی** طبقه‌بندی می‌کند. دو روش روی یک مجموعه آزمون یکسان مقایسه شده‌اند:

1. مدل کلاسیک: نرمال‌سازی با Hazm، ویژگی TF-IDF، و رگرسیون لجستیک
2. مدل ترنسفورمر: ParsBERT آموزش‌دیده روی نظرات اسنپ‌فود

داده‌ها نظرات کاربران اسنپ‌فود هستند (مثبت = HAPPY، منفی = SAD). روی ۷۰۰۰ نظر آزمون، مدل کلاسیک به دقت **۸۵٫۹۷٪** و F1 ماکرو **۸۵٫۹۶٪** رسید و ParsBERT به دقت **۸۷٫۶۱٪** و F1 ماکرو **۸۷٫۶۱٪**. دموی Gradio هر دو مدل را همراه با میزان اطمینان نشان می‌دهد.

## License

MIT. See [LICENSE](LICENSE). Dataset and pretrained weights remain under their original licenses.
