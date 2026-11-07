"""Téléchargement, fusion et découpage des jeux de données annotés.

Usage :
    python -m src.data
"""

import pandas as pd
from huggingface_hub import hf_hub_download
from sklearn.model_selection import train_test_split

from src.config import DATA_RAW, RANDOM_STATE, SOURCES, SPLITS_FILE
from src.preprocessing import normalize, script_of


def download() -> None:
    for name, source in SOURCES.items():
        for filename in source["files"]:
            hf_hub_download(source["repo"], filename, repo_type="dataset", local_dir=DATA_RAW / name)


def load_algerian_sentiment() -> pd.DataFrame:
    folder = DATA_RAW / "algerian_sentiment"
    frames = [pd.read_csv(folder / f) for f in SOURCES["algerian_sentiment"]["files"]]
    df = pd.concat(frames, ignore_index=True)
    # 1 = positif, 0 = négatif (vérifié à la lecture des exemples)
    return pd.DataFrame({"text": df["text"], "label": df["label"].astype(int), "source": "algerian_sentiment"})


def load_ranim() -> pd.DataFrame:
    df = pd.read_excel(DATA_RAW / "ranim" / SOURCES["ranim"]["files"][0])
    label = df["label"].str.strip().map({"pos": 1, "neg": 0})
    return pd.DataFrame({"text": df["text"], "label": label, "source": "ranim"})


def merge(frames: list[pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fusionne les sources, normalise, retire vides, doublons et textes aux étiquettes contradictoires.

    Renvoie (données, journal des étapes).
    """
    df = pd.concat(frames, ignore_index=True).dropna(subset=["text", "label"])
    log = [("Lignes brutes", len(df))]

    df["text"] = df["text"].astype(str).str.strip()
    df["text_norm"] = df["text"].map(normalize)
    df = df[df["text_norm"].str.len() > 1]
    log.append(("Après suppression des textes vides", len(df)))

    n_labels = df.groupby("text_norm")["label"].transform("nunique")
    df = df[n_labels == 1]
    log.append(("Après suppression des étiquettes contradictoires", len(df)))

    df = df.drop_duplicates(subset="text_norm")
    log.append(("Après suppression des doublons", len(df)))

    df["label"] = df["label"].astype(int)
    df["script"] = df["text"].map(script_of)
    return df.reset_index(drop=True), pd.DataFrame(log, columns=["Étape", "Lignes"])


def split(df: pd.DataFrame, test_size: float = 0.15, val_size: float = 0.15) -> pd.DataFrame:
    """Découpage stratifié train / validation / test (stratification sur l'étiquette et la source)."""
    strata = df["label"].astype(str) + "_" + df["source"]
    train_val, test = train_test_split(df, test_size=test_size, stratify=strata, random_state=RANDOM_STATE)
    strata_tv = strata.loc[train_val.index]
    train, val = train_test_split(train_val, test_size=val_size / (1 - test_size), stratify=strata_tv,
                                  random_state=RANDOM_STATE)
    out = pd.concat([train.assign(split="train"), val.assign(split="validation"), test.assign(split="test")])
    return out.reset_index(drop=True)


def build() -> pd.DataFrame:
    download()
    df, log = merge([load_algerian_sentiment(), load_ranim()])
    df = split(df)
    SPLITS_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(SPLITS_FILE, index=False)
    print(log.to_string(index=False))
    print(df.groupby(["split", "label"]).size().unstack())
    return df


if __name__ == "__main__":
    build()
