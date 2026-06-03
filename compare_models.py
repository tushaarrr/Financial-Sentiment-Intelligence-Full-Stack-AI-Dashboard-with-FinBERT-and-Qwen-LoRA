"""
Reads eval_summary.json from each model's output directory and prints
a side-by-side comparison table. Add new model dirs to MODELS list.

Usage:
    python compare_models.py
"""

import json
from pathlib import Path

MODELS = [
    ("DistilBERT (baseline)",  "outputs/distilbert"),
    ("FinBERT (domain)",       "outputs/finbert"),
    ("Qwen2.5-0.5B LoRA (LLM)", "outputs/qwen_qwen2_5_0_5b_instruct"),
]

COL_W = 24


def load(path: str) -> dict | None:
    p = Path(path) / "eval_summary.json"
    if not p.exists():
        return None
    return json.loads(p.read_text())


def pct(v) -> str:
    return f"{v:.2%}" if v is not None else "—"


def delta(a, b) -> str:
    if a is None or b is None:
        return ""
    d = b - a
    sign = "+" if d >= 0 else ""
    return f"({sign}{d:.2%})"


def main():
    rows = [(label, load(path)) for label, path in MODELS]
    loaded = [(label, data) for label, data in rows if data is not None]

    if not loaded:
        print("No eval_summary.json files found. Run train.py first.")
        return

    header = f"{'Model':<{COL_W}}  {'Accuracy':>10}  {'Macro F1':>10}  {'Weighted F1':>12}"
    print("\n" + "=" * 62)
    print("  MODEL COMPARISON — Financial Sentiment")
    print("=" * 62)
    print(header)
    print("-" * 62)

    baseline_acc = loaded[0][1].get("accuracy") if loaded else None
    baseline_f1  = loaded[0][1].get("macro_f1") if loaded else None

    for label, data in loaded:
        acc = data.get("accuracy")
        f1  = data.get("macro_f1")
        wf1 = data.get("weighted_f1")
        d_acc = delta(baseline_acc, acc) if label != loaded[0][0] else ""
        d_f1  = delta(baseline_f1,  f1)  if label != loaded[0][0] else ""
        print(f"  {label:<{COL_W-2}}  {pct(acc):>10}  {pct(f1):>10}  {pct(wf1):>12}  {d_acc} {d_f1}")

    print("=" * 62)
    print("  delta = change vs DistilBERT baseline\n")

    # Detail block per model
    for label, data in loaded:
        print(f"  {label}")
        print(f"    checkpoint : {data.get('output_dir', '—')}")
        print(f"    epochs     : {data.get('epochs')}  lr: {data.get('lr')}  batch: {data.get('batch_size')}")
        print()


if __name__ == "__main__":
    main()
