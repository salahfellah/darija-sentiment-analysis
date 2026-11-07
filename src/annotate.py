"""Outil d'annotation des commentaires YouTube algériens (jeu de données personnel).

1. Tirer un échantillon de commentaires non annotés :
       python -m src.annotate sample --n 3000
2. Lancer l'interface d'annotation (une page web locale) :
       python -m src.annotate label --annotator salah
   Chaque clic est enregistré immédiatement dans data/annotation/labels_<annotateur>.csv :
   on peut s'arrêter et reprendre à tout moment.

Le guide d'annotation est dans data/annotation/GUIDE_ANNOTATION.md.
"""

import argparse
from datetime import datetime

import pandas as pd

from src.config import DATA_ANNOTATION, DATA_RAW, RANDOM_STATE, UNLABELED_REPO
from src.preprocessing import normalize, script_of

SAMPLE_FILE = DATA_ANNOTATION / "sample_to_annotate.csv"
CHOICES = ["positif", "négatif", "neutre", "pas de la darija / inutilisable"]


def sample(n: int) -> pd.DataFrame:
    from datasets import load_dataset

    comments = load_dataset(UNLABELED_REPO, split="train", cache_dir=str(DATA_RAW / "hf_cache")).to_pandas()
    comments["text_norm"] = comments["comment_text"].map(normalize)
    comments = comments[comments["text_norm"].str.len().between(10, 400)]
    comments = comments.drop_duplicates(subset="text_norm")
    comments["script"] = comments["comment_text"].map(script_of)
    comments = comments[comments["script"] != "autre"]

    out = comments.sample(n=min(n, len(comments)), random_state=RANDOM_STATE)
    out = out[["comment_id", "comment_text", "script"]].reset_index(drop=True)
    DATA_ANNOTATION.mkdir(parents=True, exist_ok=True)
    out.to_csv(SAMPLE_FILE, index=False)
    print(f"{len(out)} commentaires enregistrés dans {SAMPLE_FILE}")
    print(out["script"].value_counts())
    return out


def label(annotator: str) -> None:
    import gradio as gr

    todo = pd.read_csv(SAMPLE_FILE)
    labels_file = DATA_ANNOTATION / f"labels_{annotator}.csv"
    done = pd.read_csv(labels_file) if labels_file.exists() else pd.DataFrame(
        columns=["comment_id", "label", "annotator", "timestamp"])

    def next_item():
        remaining = todo[~todo["comment_id"].isin(done["comment_id"])]
        progress = f"{len(done)} / {len(todo)} annotés"
        if remaining.empty:
            return "", "Terminé, merci !", progress
        row = remaining.iloc[0]
        return row["comment_id"], row["comment_text"], progress

    def save(comment_id, choice):
        nonlocal done
        if comment_id:
            row = {"comment_id": comment_id, "label": choice, "annotator": annotator,
                   "timestamp": datetime.now().isoformat(timespec="seconds")}
            done = pd.concat([done, pd.DataFrame([row])], ignore_index=True)
            done.to_csv(labels_file, index=False)
        return next_item()

    def undo():
        nonlocal done
        done = done.iloc[:-1]
        done.to_csv(labels_file, index=False)
        return next_item()

    with gr.Blocks(title="Annotation darija") as ui:
        gr.Markdown(f"## Annotation du sentiment — annotateur : **{annotator}**\n"
                    "Lis le commentaire en entier, puis choisis l'émotion exprimée par son auteur "
                    "(voir GUIDE_ANNOTATION.md).")
        progress = gr.Markdown()
        comment_id = gr.Textbox(visible=False)
        text = gr.Textbox(label="Commentaire", lines=5, interactive=False, rtl=True)
        with gr.Row():
            buttons = [gr.Button(choice, variant="primary" if i < 3 else "secondary")
                       for i, choice in enumerate(CHOICES)]
        back = gr.Button("↩ Annuler le dernier choix", size="sm")

        for button, choice in zip(buttons, CHOICES):
            button.click(lambda cid, c=choice: save(cid, c), inputs=comment_id,
                         outputs=[comment_id, text, progress])
        back.click(undo, outputs=[comment_id, text, progress])
        ui.load(next_item, outputs=[comment_id, text, progress])

    ui.launch(inbrowser=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_sample = sub.add_parser("sample", help="tirer un échantillon de commentaires à annoter")
    p_sample.add_argument("--n", type=int, default=3000)
    p_label = sub.add_parser("label", help="lancer l'interface d'annotation")
    p_label.add_argument("--annotator", required=True)
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.n)
    else:
        label(args.annotator)


if __name__ == "__main__":
    main()
