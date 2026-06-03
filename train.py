"""
Unified training script for financial sentiment classification.
Fine-tunes any HuggingFace encoder model on the FinancialPhraseBank dataset.

Usage:
    python train.py --model distilbert-base-uncased --output-dir outputs/distilbert
    python train.py --model ProsusAI/finbert --output-dir outputs/finbert --epochs 3
    python train.py --model bert-base-uncased --output-dir outputs/bert --lr 2e-5
"""

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
)
from sklearn.metrics import f1_score

LABEL2ID = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL = {0: "negative", 1: "neutral", 2: "positive"}
TRAIN_CSV = "data/processed/train.csv"
TEST_CSV = "data/processed/test.csv"


def parse_args():
    p = argparse.ArgumentParser(description="Fine-tune a classifier for financial sentiment")
    p.add_argument("--model", default="distilbert-base-uncased", help="HuggingFace model name or path")
    p.add_argument("--output-dir", default=None, help="Where to save checkpoints (default: outputs/<model-slug>)")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--warmup-ratio", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=0.01)
    return p.parse_args()


def load_datasets(tokenizer, max_length: int):
    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)

    for df in (train_df, test_df):
        df["label"] = df["label"].map(LABEL2ID)

    train_ds = Dataset.from_pandas(train_df, preserve_index=False)
    test_ds = Dataset.from_pandas(test_df, preserve_index=False)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=max_length)

    train_ds = train_ds.map(tokenize, batched=True)
    test_ds = test_ds.map(tokenize, batched=True)
    return train_ds, test_ds


def make_compute_metrics():
    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=1)
        accuracy = (preds == labels).mean()
        macro_f1 = f1_score(labels, preds, average="macro")
        weighted_f1 = f1_score(labels, preds, average="weighted")
        return {
            "accuracy": round(float(accuracy), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4),
        }
    return compute_metrics


def model_slug(model_name: str) -> str:
    return model_name.replace("/", "_").replace("-", "_").lower()


def main():
    args = parse_args()
    output_dir = args.output_dir or f"outputs/{model_slug(args.model)}"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Model      : {args.model}")
    print(f"  Output dir : {output_dir}")
    print(f"  Epochs     : {args.epochs}  |  LR: {args.lr}  |  Batch: {args.batch_size}")
    print(f"{'='*60}\n")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    train_ds, test_ds = load_datasets(tokenizer, args.max_length)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=3,
        id2label=ID2LABEL,
        label2id=LABEL2ID,
        ignore_mismatched_sizes=True,  # safe re-init of classifier head
    )

    training_args = TrainingArguments(
        output_dir=output_dir,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=50,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=test_ds,
        compute_metrics=make_compute_metrics(),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    trainer.train()
    results = trainer.evaluate()

    # Save eval results alongside the model for compare_models.py to read
    summary = {
        "model": args.model,
        "output_dir": output_dir,
        "accuracy": results.get("eval_accuracy"),
        "macro_f1": results.get("eval_macro_f1"),
        "weighted_f1": results.get("eval_weighted_f1"),
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size,
    }
    results_path = os.path.join(output_dir, "eval_summary.json")
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  RESULTS FOR {args.model}")
    print(f"  Accuracy   : {results.get('eval_accuracy', 0):.4f}")
    print(f"  Macro F1   : {results.get('eval_macro_f1', 0):.4f}")
    print(f"  Weighted F1: {results.get('eval_weighted_f1', 0):.4f}")
    print(f"  Saved to   : {results_path}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    main()
