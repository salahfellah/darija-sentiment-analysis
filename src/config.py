"""Chemins et constantes partagés par tout le projet."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_ANNOTATION = ROOT / "data" / "annotation"
FIGURES = ROOT / "reports" / "figures"
MODELS = ROOT / "models"

# Jeux de données annotés publics (Hugging Face)
SOURCES = {
    "algerian_sentiment": {
        "repo": "sepidmnorozy/Algerian_sentiment",
        "files": ["train.csv", "dev.csv", "test.csv"],
    },
    "ranim": {
        "repo": "ranim/Algerian-Arabic",
        "files": ["Algerian-Arabic1500.xlsx"],
    },
}
# Commentaires YouTube algériens non annotés (licence MIT), base du jeu de données personnel
UNLABELED_REPO = "touati-kamel/Algerian-Youtube-Comments"

LABELS = ["negatif", "positif"]
SPLITS_FILE = DATA_PROCESSED / "dataset.parquet"

TRANSFORMER_MODEL = "alger-ia/dziribert"
RANDOM_STATE = 42
