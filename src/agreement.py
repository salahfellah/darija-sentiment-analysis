"""Accord inter-annotateurs (kappa de Cohen) sur les commentaires annotés par deux personnes.

Usage :
    python -m src.agreement salah ami
"""

import argparse

import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from src.config import DATA_ANNOTATION


def agreement(annotator_a: str, annotator_b: str) -> float:
    a = pd.read_csv(DATA_ANNOTATION / f"labels_{annotator_a}.csv")
    b = pd.read_csv(DATA_ANNOTATION / f"labels_{annotator_b}.csv")
    both = a.merge(b, on="comment_id", suffixes=("_a", "_b"))
    if both.empty:
        raise ValueError("Aucun commentaire annoté par les deux personnes.")

    kappa = cohen_kappa_score(both["label_a"], both["label_b"])
    labels = sorted(set(both["label_a"]) | set(both["label_b"]))
    matrix = pd.DataFrame(confusion_matrix(both["label_a"], both["label_b"], labels=labels),
                          index=[f"{annotator_a}: {x}" for x in labels], columns=[f"{annotator_b}: {x}" for x in labels])
    print(f"{len(both)} commentaires annotés par les deux personnes")
    print(f"Accord brut : {(both['label_a'] == both['label_b']).mean():.1%}")
    print(f"Kappa de Cohen : {kappa:.3f}")
    print(matrix)
    return kappa


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotator_a")
    parser.add_argument("annotator_b")
    args = parser.parse_args()
    agreement(args.annotator_a, args.annotator_b)
