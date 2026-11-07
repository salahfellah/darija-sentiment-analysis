import pandas as pd

from src.data import merge, split


def make(texts, labels, source):
    return pd.DataFrame({"text": texts, "label": labels, "source": source})


def test_merge_removes_duplicates_conflicts_and_empty_texts():
    a = make(["راني فرحان", "رَانِي فرحان", "خايب بزاف", "https://t.co/x"], [1, 1, 0, 1], "a")
    b = make(["خايب بزّاف", "عادي"], [1, 0], "b")
    df, log = merge([a, b])
    # « راني فرحان » avec ou sans diacritiques : même texte une fois normalisé -> gardé une fois
    # « خايب بزاف » : négatif dans a, positif dans b -> retiré (étiquettes contradictoires)
    # l'URL seule devient vide -> retirée
    assert sorted(df["text_norm"]) == sorted(["راني فرحان", "عادي"])
    assert log["Lignes"].tolist()[0] == 6


def test_split_is_disjoint_and_complete():
    n = 200
    df = make([f"texte {i}" for i in range(n)], [i % 2 for i in range(n)], "a")
    df["text_norm"] = df["text"]
    out = split(df)
    assert len(out) == n
    assert set(out["split"]) == {"train", "validation", "test"}
    assert out["text_norm"].is_unique
    test_share = (out["split"] == "test").mean()
    assert 0.13 < test_share < 0.17
