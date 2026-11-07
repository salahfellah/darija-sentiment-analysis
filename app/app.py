"""Démo web : analyse du sentiment d'un commentaire en darija algérienne.

Usage local (après l'entraînement) :
    python app/app.py
Sur Hugging Face Spaces, définir MODEL_PATH avec l'identifiant du modèle publié sur le Hub.
"""

import os
import sys
from pathlib import Path

import gradio as gr
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.preprocessing import normalize

MODEL_PATH = os.environ.get("MODEL_PATH", str(Path(__file__).resolve().parent.parent / "models" / "dziribert"))

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
# Les poids sont enregistrés en demi-précision ; on calcule en float32 pour la compatibilité CPU
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH, dtype=torch.float32).eval()

EXAMPLES = [
    "ربي يحفظك خويا، فيديو هايل وفادني بزاف",
    "خدمة خايبة، ضيعتولنا الوقت",
    "bravo 3lik khouya, s7a ftourek",
    "c'est nul, ma fhemt walou",
    "يا سلام على هاد الشعب كي يتحد 🇩🇿❤️",
]


def predict(text: str) -> dict:
    inputs = tokenizer(normalize(text), return_tensors="pt", truncation=True, max_length=96)
    with torch.no_grad():
        probs = torch.softmax(model(**inputs).logits, dim=-1)[0]
    return {model.config.id2label[i]: float(p) for i, p in enumerate(probs)}


demo = gr.Interface(
    fn=predict,
    inputs=gr.Textbox(label="Commentaire en darija (lettres arabes ou latines)", lines=3, rtl=True),
    outputs=gr.Label(label="Sentiment"),
    examples=EXAMPLES,
    title="Analyse de sentiment en darija algérienne",
    description="Modèle DziriBERT fine-tuné sur des commentaires algériens annotés (positif / négatif).",
)

if __name__ == "__main__":
    demo.launch()
