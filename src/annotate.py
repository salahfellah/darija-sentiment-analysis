"""Outil d'annotation des commentaires YouTube algériens (jeu de données personnel).

1. Tirer un échantillon de commentaires non annotés :
       python -m src.annotate sample --n 3000
2. Lancer l'interface d'annotation (une page web locale) :
       python -m src.annotate label --annotator salah
   Chaque clic est enregistré immédiatement dans data/annotation/labels_<annotateur>.csv :
   on peut s'arrêter et reprendre à tout moment.
3. Vérifier des étiquettes pré-remplies (par exemple pour les commentaires en lettres latines) :
       python -m src.annotate review --annotator salah --suggestions data/annotation/suggestions_latin.csv
   Seuls les commentaires du fichier de suggestions sont présentés ; la suggestion est affichée et
   l'annotateur la confirme ou la corrige. La suggestion est conservée à côté du choix final,
   ce qui permet de mesurer combien de suggestions ont été corrigées.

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


def load_suggestions(path) -> pd.DataFrame:
    """Lit un fichier de suggestions (colonnes comment_id, suggestion) et vérifie les étiquettes."""
    suggestions = pd.read_csv(path)
    unknown = set(suggestions["suggestion"]) - set(CHOICES)
    if unknown:
        raise ValueError(f"Étiquettes inconnues dans {path} : {sorted(unknown)}")
    return suggestions


def label(annotator: str, suggestions_file=None) -> None:
    import gradio as gr

    todo = pd.read_csv(SAMPLE_FILE)
    suggestion_of = {}
    if suggestions_file:
        suggestions = load_suggestions(suggestions_file)
        todo = todo[todo["comment_id"].isin(suggestions["comment_id"])]
        suggestion_of = dict(zip(suggestions["comment_id"], suggestions["suggestion"]))
    labels_file = DATA_ANNOTATION / f"labels_{annotator}.csv"
    done = pd.read_csv(labels_file) if labels_file.exists() else pd.DataFrame(
        columns=["comment_id", "label", "annotator", "timestamp", "suggestion"])

    def next_item():
        remaining = todo[~todo["comment_id"].isin(done["comment_id"])]
        progress = f"{int(todo['comment_id'].isin(done['comment_id']).sum())} / {len(todo)} annotés"
        if remaining.empty:
            return "", "Terminé, merci !", progress, ""
        row = remaining.iloc[0]
        hint = suggestion_of.get(row["comment_id"], "")
        hint = f"Suggestion : **{hint}** — à confirmer ou corriger" if hint else ""
        return row["comment_id"], row["comment_text"], progress, hint

    def save(comment_id, choice):
        nonlocal done
        if comment_id:
            row = {"comment_id": comment_id, "label": choice, "annotator": annotator,
                   "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
                   "suggestion": suggestion_of.get(comment_id, "")}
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
        text = gr.Textbox(label="Commentaire", lines=5, interactive=False, rtl=not suggestion_of)
        hint = gr.Markdown()
        with gr.Row():
            buttons = [gr.Button(choice, variant="primary" if i < 3 else "secondary")
                       for i, choice in enumerate(CHOICES)]
        back = gr.Button("↩ Annuler le dernier choix", size="sm")

        for button, choice in zip(buttons, CHOICES):
            button.click(lambda cid, c=choice: save(cid, c), inputs=comment_id,
                         outputs=[comment_id, text, progress, hint])
        back.click(undo, outputs=[comment_id, text, progress, hint])
        ui.load(next_item, outputs=[comment_id, text, progress, hint])

    ui.launch(inbrowser=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_sample = sub.add_parser("sample", help="tirer un échantillon de commentaires à annoter")
    p_sample.add_argument("--n", type=int, default=3000)
    p_label = sub.add_parser("label", help="lancer l'interface d'annotation")
    p_label.add_argument("--annotator", required=True)
    p_review = sub.add_parser("review", help="confirmer ou corriger des étiquettes suggérées")
    p_review.add_argument("--annotator", required=True)
    p_review.add_argument("--suggestions", required=True, help="CSV avec les colonnes comment_id, suggestion")
    args = parser.parse_args()
    if args.command == "sample":
        sample(args.n)
    elif args.command == "label":
        label(args.annotator)
    else:
        label(args.annotator, args.suggestions)


if __name__ == "__main__":
    main()
