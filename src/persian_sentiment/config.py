"""Project-wide paths and model settings."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw" / "snappfood"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
BASELINE_DIR = MODELS_DIR / "baseline"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Official SnappFood release distributed with the ParsBERT paper.
SNAPPFOOD_DRIVE_ID = "15J4zPN1BD7Q_ZIQ39VeFquwSoW8qTxgu"
SNAPPFOOD_DRIVE_URL = (
    f"https://drive.google.com/uc?export=download&id={SNAPPFOOD_DRIVE_ID}"
)
SNAPPFOOD_GITHUB_BASE = (
    "https://raw.githubusercontent.com/namazifard/persian_sentiment_snappfood/main"
)

TRANSFORMER_MODEL_ID = "HooshvareLab/bert-fa-base-uncased-sentiment-snappfood"
TRANSFORMER_MAX_LENGTH = 256
TRANSFORMER_BATCH_SIZE = 32

BASELINE_MODEL_PATH = BASELINE_DIR / "pipeline.joblib"
BASELINE_METADATA_PATH = BASELINE_DIR / "metadata.json"

RANDOM_SEED = 42
