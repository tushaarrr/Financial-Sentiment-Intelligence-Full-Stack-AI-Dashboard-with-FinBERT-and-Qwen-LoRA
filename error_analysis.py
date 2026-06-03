"""
Error analysis on wrong predictions.
Identifies failure patterns to explain model limitations in interviews / README.

Usage:
    python error_analysis.py
"""

import os
import pandas as pd

PREDICTIONS_CSV = "results/predictions.csv"
RESULTS_DIR = "results"
TOP_N = 30  # most confident wrong predictions to examine


def run_analysis():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df = pd.read_csv(PREDICTIONS_CSV)
    errors = df[~df["correct"]].copy()
    correct = df[df["correct"]]

    total = len(df)
    n_errors = len(errors)
    print(f"Total samples  : {total}")
    print(f"Correct        : {len(correct)}  ({len(correct)/total:.1%})")
    print(f"Wrong          : {n_errors}  ({n_errors/total:.1%})\n")

    # --- Error breakdown by confusion pair ---
    print("=" * 60)
    print("ERROR BREAKDOWN BY CONFUSION TYPE")
    print("=" * 60)
    errors["confusion_pair"] = errors["true_label"] + " → " + errors["pred_label"]
    pair_counts = errors["confusion_pair"].value_counts()
    print(pair_counts.to_string())
    print()

    # --- Most confident wrong predictions ---
    top_errors = errors.nlargest(TOP_N, "confidence")
    print("=" * 60)
    print(f"TOP {TOP_N} MOST CONFIDENT WRONG PREDICTIONS")
    print("=" * 60)
    for _, row in top_errors.iterrows():
        print(f"  TRUE: {row['true_label']:<10}  PRED: {row['pred_label']:<10}  CONF: {row['confidence']:.3f}")
        print(f"  TEXT: {row['text'][:110]}")
        print()

    # --- Per confusion-pair samples ---
    print("=" * 60)
    print("SAMPLE ERRORS PER CONFUSION TYPE (top 5 each)")
    print("=" * 60)
    for pair in pair_counts.index:
        subset = errors[errors["confusion_pair"] == pair].nlargest(5, "confidence")
        print(f"\n  [{pair}]  ({len(errors[errors['confusion_pair'] == pair])} total errors)")
        for _, row in subset.iterrows():
            print(f"    conf={row['confidence']:.3f}  |  {row['text'][:100]}")

    # --- Confidence distribution: errors vs correct ---
    print("\n" + "=" * 60)
    print("CONFIDENCE DISTRIBUTION")
    print("=" * 60)
    print(f"  Correct   — mean: {correct['confidence'].mean():.3f}  "
          f"median: {correct['confidence'].median():.3f}  "
          f"min: {correct['confidence'].min():.3f}")
    print(f"  Wrong     — mean: {errors['confidence'].mean():.3f}  "
          f"median: {errors['confidence'].median():.3f}  "
          f"max: {errors['confidence'].max():.3f}")

    # High-confidence errors are the most dangerous
    high_conf_errors = errors[errors["confidence"] >= 0.90]
    print(f"\n  High-confidence errors (≥90% conf): {len(high_conf_errors)} "
          f"({len(high_conf_errors)/n_errors:.1%} of all errors)")

    # --- Save error CSV for further inspection ---
    error_path = os.path.join(RESULTS_DIR, "errors.csv")
    errors.sort_values("confidence", ascending=False).to_csv(error_path, index=False)
    print(f"\nSaved all errors → {error_path}")

    # --- Summary interpretation (for README) ---
    top_pair = pair_counts.index[0]
    top_count = pair_counts.iloc[0]
    print("\n" + "=" * 60)
    print("KEY FINDINGS (use these in README / interviews)")
    print("=" * 60)
    print(f"  Most common error : {top_pair}  ({top_count} cases, "
          f"{top_count/n_errors:.1%} of all errors)")
    print(f"  High-conf errors  : {len(high_conf_errors)} — model is wrong AND certain")
    print(f"  Calibration       : correct predictions avg {correct['confidence'].mean():.1%} confidence, "
          f"errors avg {errors['confidence'].mean():.1%}")
    print()
    print("  Qualitative patterns to look for:")
    print("    - Neutral headlines that contain mild negative/positive language")
    print("    - Headlines about layoffs/restructuring (often neutral in FPB labeling)")
    print("    - Percentage/number changes without clear directional framing")
    print("    - Hedged language ('aims to', 'expects to', 'plans to')")


if __name__ == "__main__":
    run_analysis()
