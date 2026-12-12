"""Évaluation par écriture : le modèle entraîné sur des commentaires en lettres arabes
fonctionne-t-il sur l'arabizi et les commentaires en lettres latines ?

Le jeu de test public ne contient presque que des commentaires en écriture arabe (331 sur 335) :
son F1 macro ne dit rien des autres écritures. Ce script évalue les modèles sur les commentaires
en lettres latines du jeu personnel, annotés avec `python -m src.annotate review`.

Seuls les commentaires étiquetés « positif » ou « négatif » sont évalués, car les modèles sont
binaires ; les commentaires neutres ou inutilisables sont comptés mais écartés.

Usage (après `python -m src.data` et `python -m src.train_transformer`) :
    python -m src.eval_by_script --annotator salah
"""

import argparse
import json

import numpy as np
import pandas as pd

from src.config import DATA_ANNOTATION, MODELS, ROOT, SPLITS_FILE, TRANSFORMER_MODEL
from src.metrics import classification_scores
from src.preprocessing import normalize

BINARY = {"positif": 1, "négatif": 0}
REPORTS = ROOT / "reports"


def build_eval_set(labels: pd.DataFrame, sample: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Associe les étiquettes de l'annotateur aux commentaires et garde les cas positifs / négatifs.

    Si un commentaire a été annoté plusieurs fois, seule la dernière étiquette compte.
    Renvoie (jeu d'évaluation, effectifs par étiquette).
    """
    labels = labels.drop_duplicates(subset="comment_id", keep="last")
    df = labels.merge(sample[["comment_id", "comment_text", "script"]], on="comment_id", how="inner")
    df = df[df["script"] != "arabe"]
    counts = df["label"].value_counts().to_dict()
    df = df[df["label"].isin(BINARY)].copy()
    df["y"] = df["label"].map(BINARY).astype(int)
    df["text_norm"] = df["comment_text"].map(normalize)
    return df.reset_index(drop=True), counts


def suggestion_agreement(labels: pd.DataFrame) -> dict:
    """Part des suggestions confirmées telles quelles par l'annotateur (traçabilité de la pré-annotation)."""
    if "suggestion" not in labels:
        return {}
    reviewed = labels.drop_duplicates(subset="comment_id", keep="last").dropna(subset=["suggestion"])
    reviewed = reviewed[reviewed["suggestion"] != ""]
    if reviewed.empty:
        return {}
    kept = (reviewed["label"] == reviewed["suggestion"]).mean()
    return {"n": len(reviewed), "confirmees": round(float(kept), 3), "corrigees": round(float(1 - kept), 3)}


def scores_by_script(df: pd.DataFrame, pred_col: str) -> dict:
    """F1 macro et effectifs, sur l'ensemble puis pour chaque écriture."""
    out = {"ensemble": {**classification_scores(df["y"], df[pred_col]), "n": len(df)}}
    for script, part in df.groupby("script"):
        out[script] = {**classification_scores(part["y"], part[pred_col]), "n": len(part)}
    return out


def predict_transformer(texts: list[str], model_dir, batch_size: int = 32) -> np.ndarray:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).float().to(device).eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = tokenizer(texts[i:i + batch_size], truncation=True, max_length=96,
                              padding=True, return_tensors="pt").to(device)
            probs.append(torch.softmax(model(**batch).logits, dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def predict_baseline(texts: list[str]) -> np.ndarray:
    """SVM linéaire TF-IDF (mots + n-grammes de caractères), entraîné sur le même jeu que DziriBERT."""
    from src.baselines import baseline_models

    data = pd.read_parquet(SPLITS_FILE)
    train = data[data["split"] == "train"]
    model = baseline_models()["SVM linéaire (TF-IDF)"]
    model.fit(train["text_norm"], train["label"])
    return model.predict(texts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--annotator", required=True)
    parser.add_argument("--model-dir", default=str(MODELS / TRANSFORMER_MODEL.split("/")[-1]))
    args = parser.parse_args()

    labels = pd.read_csv(DATA_ANNOTATION / f"labels_{args.annotator}.csv")
    sample = pd.read_csv(DATA_ANNOTATION / "sample_to_annotate.csv")
    df, counts = build_eval_set(labels, sample)
    print(f"{len(df)} commentaires positifs ou négatifs en lettres latines (étiquettes : {counts})")

    df["proba_dziribert"] = predict_transformer(df["text_norm"].tolist(), args.model_dir)
    df["pred_dziribert"] = (df["proba_dziribert"] >= 0.5).astype(int)
    df["pred_svm"] = predict_baseline(df["text_norm"].tolist())

    reference = json.loads((REPORTS / "metrics_dziribert.json").read_text(encoding="utf-8"))["test"]
    results = {
        "reference_test_public_ecriture_arabe": {"f1_macro": reference["f1_macro"]},
        "jeu_personnel_lettres_latines": {
            "dziribert": scores_by_script(df, "pred_dziribert"),
            "svm_tfidf": scores_by_script(df, "pred_svm"),
        },
        "etiquettes": counts,
        "pre_annotation": suggestion_agreement(labels),
        "annotateur": args.annotator,
    }
    (REPORTS / "metrics_by_script.json").write_text(json.dumps(results, indent=2, ensure_ascii=False),
                                                    encoding="utf-8")
    errors = df[df["pred_dziribert"] != df["y"]].sort_values("proba_dziribert")
    errors[["comment_text", "script", "label", "proba_dziribert"]].to_csv(
        REPORTS / "errors_latin_dziribert.csv", index=False, encoding="utf-8")

    rows = []
    for name in ["dziribert", "svm_tfidf"]:
        for script, s in results["jeu_personnel_lettres_latines"][name].items():
            rows.append({"modèle": name, "écriture": script, "n": s["n"], "F1 macro": round(s["f1_macro"], 3)})
    print(f"Référence (test public, écriture arabe) : F1 macro = {reference['f1_macro']:.3f}")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"{len(errors)} erreurs de DziriBERT enregistrées dans reports/errors_latin_dziribert.csv")


if __name__ == "__main__":
    main()
