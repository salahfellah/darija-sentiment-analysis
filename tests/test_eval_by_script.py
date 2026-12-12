import pandas as pd

from src.eval_by_script import build_eval_set, scores_by_script, suggestion_agreement


def sample():
    return pd.DataFrame({
        "comment_id": ["a", "b", "c", "d", "e"],
        "comment_text": ["s7a 3lik", "khayba bzaf", "chhal soumtha ?", "merci bzaf", "راني فرحان"],
        "script": ["arabizi", "arabizi", "arabizi", "latin", "arabe"],
    })


def test_build_eval_set_keeps_last_label_and_binary_latin_only():
    labels = pd.DataFrame({
        "comment_id": ["a", "b", "b", "c", "d", "e"],
        "label": ["positif", "positif", "négatif", "neutre", "positif", "positif"],
    })
    df, counts = build_eval_set(labels, sample())
    # « b » corrigé en négatif (dernière étiquette), « c » neutre écarté, « e » en écriture arabe écarté
    assert dict(zip(df["comment_id"], df["y"])) == {"a": 1, "b": 0, "d": 1}
    assert counts == {"positif": 2, "négatif": 1, "neutre": 1}


def test_scores_by_script_reports_each_script():
    df = pd.DataFrame({"y": [1, 0, 1, 0], "pred": [1, 0, 0, 0], "script": ["arabizi", "arabizi", "latin", "latin"]})
    out = scores_by_script(df, "pred")
    assert out["ensemble"]["n"] == 4
    assert out["arabizi"]["f1_macro"] == 1.0
    assert out["latin"]["n"] == 2


def test_suggestion_agreement():
    labels = pd.DataFrame({"comment_id": ["a", "b", "c", "d"],
                           "label": ["positif", "négatif", "neutre", "positif"],
                           "suggestion": ["positif", "positif", "neutre", "positif"]})
    out = suggestion_agreement(labels)
    assert out == {"n": 4, "confirmees": 0.75, "corrigees": 0.25}
