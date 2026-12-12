"""Fine-tuning d'un modèle Transformer (DziriBERT par défaut) pour la classification de sentiment.

Fonctionne sur CPU (environ 15 à 30 min) et beaucoup plus vite sur GPU (Google Colab, Kaggle).

Usage :
    python -m src.train_transformer
    python -m src.train_transformer --model bert-base-multilingual-cased --epochs 4
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from src.config import LABELS, MODELS, RANDOM_STATE, ROOT, SPLITS_FILE, TRANSFORMER_MODEL
from src.metrics import classification_scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=TRANSFORMER_MODEL)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=96)
    return parser.parse_args()


class KeepBestInMemory(TrainerCallback):
    """Garde en mémoire les poids de la meilleure époque (F1 macro sur la validation) et arrête
    l'entraînement après `patience` époques sans amélioration.

    Remplace les points de sauvegarde sur disque (≈ 1,5 Go chacun avec l'état de l'optimiseur).
    """

    def __init__(self, patience: int = 2):
        self.patience = patience
        self.best_score = -1.0
        self.best_epoch = None
        self.best_state = None
        self.bad_epochs = 0

    def on_evaluate(self, args, state, control, metrics=None, model=None, **kwargs):
        score = metrics["eval_f1_macro"]
        if score > self.best_score:
            self.best_score, self.best_epoch, self.bad_epochs = score, state.epoch, 0
            self.best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            self.bad_epochs += 1
            control.should_training_stop = self.bad_epochs >= self.patience


def to_dataset(df: pd.DataFrame, tokenizer, max_length: int) -> Dataset:
    ds = Dataset.from_pandas(df[["text_norm", "label"]].rename(columns={"label": "labels"}), preserve_index=False)
    return ds.map(lambda b: tokenizer(b["text_norm"], truncation=True, max_length=max_length), batched=True)


def main() -> None:
    args = parse_args()
    set_seed(RANDOM_STATE)
    short_name = args.model.split("/")[-1]
    out_dir = MODELS / short_name

    df = pd.read_parquet(SPLITS_FILE)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    datasets = {name: to_dataset(df[df["split"] == name], tokenizer, args.max_length)
                for name in ["train", "validation", "test"]}

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(LABELS),
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)})

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        return classification_scores(labels, np.argmax(logits, axis=-1))

    training_args = TrainingArguments(
        output_dir=str(out_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        weight_decay=0.01,
        warmup_steps=0.1,  # un float < 1 est un ratio du nombre total d'étapes (Transformers 5)
        eval_strategy="epoch",
        save_strategy="no",
        logging_steps=20,
        report_to="none",
        seed=RANDOM_STATE,
    )
    best = KeepBestInMemory(patience=2)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets["train"],
        eval_dataset=datasets["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[best],
    )
    trainer.train()
    model.load_state_dict(best.best_state)
    print(f"Meilleure époque : {best.best_epoch} (F1 macro validation = {best.best_score:.4f})")

    # Évaluation finale sur le jeu de test, jamais vu pendant l'entraînement ni le choix du modèle
    logits = trainer.predict(datasets["test"]).predictions
    probs = torch.softmax(torch.tensor(logits), dim=-1).numpy()
    test_df = df[df["split"] == "test"].copy()
    test_df["pred"] = probs.argmax(axis=1)
    test_df["proba_positif"] = probs[:, 1]
    scores = classification_scores(test_df["label"], test_df["pred"])

    # Demi-précision : ≈ 250 Mo au lieu de 500 Mo, sans perte mesurable pour l'inférence
    model.half().save_pretrained(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    reports = ROOT / "reports"
    test_df.to_parquet(reports / f"predictions_{short_name}.parquet", index=False)
    history = [h for h in trainer.state.log_history if "eval_f1_macro" in h or "loss" in h]
    (reports / f"metrics_{short_name}.json").write_text(json.dumps(
        {"model": args.model, "test": scores, "best_epoch": best.best_epoch, "args": vars(args),
         "history": history}, indent=2), encoding="utf-8")
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
