"""
Full evaluation of the fine-tuned sentiment model on the held-out test set.
Outputs: classification report, confusion matrix PNG, and JSON results file.

Usage:
    python evaluate_model.py
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from predict import load_model, predict

TEST_CSV = "data/processed/test.csv"
RESULTS_DIR = "results"
LABEL_ORDER = ["negative", "neutral", "positive"]


def run_evaluation():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = pd.read_csv(TEST_CSV)
    texts = df["text"].tolist()
    true_labels = df["label"].tolist()

    print(f"Loaded {len(texts)} test samples.")
    print("Loading model...")
    model, tokenizer, device = load_model()
    print(f"Running on: {device}\n")

    # Batch inference
    BATCH = 32
    all_results = []
    for i in range(0, len(texts), BATCH):
        batch = texts[i : i + BATCH]
        all_results.extend(predict(batch, model, tokenizer, device))
        print(f"  Evaluated {min(i + BATCH, len(texts))}/{len(texts)}", end="\r")
    print()

    pred_labels = [r["label"] for r in all_results]
    confidences = [r["confidence"] for r in all_results]

    # --- Classification report ---
    report_str = classification_report(true_labels, pred_labels, labels=LABEL_ORDER, digits=4)
    report_dict = classification_report(
        true_labels, pred_labels, labels=LABEL_ORDER, output_dict=True
    )

    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(report_str)

    # --- Aggregate metrics ---
    macro_f1 = f1_score(true_labels, pred_labels, average="macro", labels=LABEL_ORDER)
    weighted_f1 = f1_score(true_labels, pred_labels, average="weighted", labels=LABEL_ORDER)
    accuracy = sum(t == p for t, p in zip(true_labels, pred_labels)) / len(true_labels)
    mean_confidence = np.mean(confidences)

    summary = {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "mean_confidence": round(mean_confidence, 4),
        "n_samples": len(texts),
        "per_class": {
            label: {
                "precision": round(report_dict[label]["precision"], 4),
                "recall": round(report_dict[label]["recall"], 4),
                "f1": round(report_dict[label]["f1-score"], 4),
                "support": int(report_dict[label]["support"]),
            }
            for label in LABEL_ORDER
        },
    }

    print(f"Accuracy        : {accuracy:.4f}  ({accuracy:.1%})")
    print(f"Macro F1        : {macro_f1:.4f}")
    print(f"Weighted F1     : {weighted_f1:.4f}")
    print(f"Mean Confidence : {mean_confidence:.4f}")

    # --- Save JSON ---
    json_path = os.path.join(RESULTS_DIR, "eval_report.json")
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved metrics → {json_path}")

    # --- Confusion matrix ---
    _plot_confusion_matrix(true_labels, pred_labels)

    # --- Save full predictions for error analysis ---
    pred_df = pd.DataFrame({
        "text": texts,
        "true_label": true_labels,
        "pred_label": pred_labels,
        "confidence": confidences,
        "correct": [t == p for t, p in zip(true_labels, pred_labels)],
    })
    pred_path = os.path.join(RESULTS_DIR, "predictions.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"Saved predictions → {pred_path}")

    return summary, pred_df


def _plot_confusion_matrix(true_labels, pred_labels):
    cm = confusion_matrix(true_labels, pred_labels, labels=LABEL_ORDER)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Raw counts
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=LABEL_ORDER, yticklabels=LABEL_ORDER, ax=axes[0]
    )
    axes[0].set_title("Confusion Matrix (counts)", fontsize=13)
    axes[0].set_ylabel("True Label")
    axes[0].set_xlabel("Predicted Label")

    # Normalized
    sns.heatmap(
        cm_norm, annot=True, fmt=".2%", cmap="Blues",
        xticklabels=LABEL_ORDER, yticklabels=LABEL_ORDER, ax=axes[1]
    )
    axes[1].set_title("Confusion Matrix (row-normalized)", fontsize=13)
    axes[1].set_ylabel("True Label")
    axes[1].set_xlabel("Predicted Label")

    plt.suptitle("DistilBERT Financial Sentiment — Test Set", fontsize=14, fontweight="bold")
    plt.tight_layout()

    out_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved confusion matrix → {out_path}")


if __name__ == "__main__":
    run_evaluation()
