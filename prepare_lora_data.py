"""
Converts train/test CSVs into instruction-format JSONL for LoRA fine-tuning.

Each example teaches the model to classify a headline into a sentiment label.
At inference time the same prompt + "Explain briefly." elicits a reasoning trace
from the model's pre-trained instruction-following capability.

Output:
    data/lora/train.jsonl
    data/lora/test.jsonl
"""

import json
import os
import pandas as pd

TRAIN_CSV = "data/processed/train.csv"
TEST_CSV  = "data/processed/test.csv"
OUT_DIR   = "data/lora"

SYSTEM = (
    "You are a financial news sentiment analyst. "
    "Classify financial headlines accurately as positive, neutral, or negative."
)

USER_TMPL = (
    "Classify the sentiment of the following financial headline "
    "as positive, neutral, or negative.\n\nHeadline: {text}"
)

ASST_TMPL = "Sentiment: {label}"


def format_example(text: str, label: str) -> dict:
    """Returns a dict with a single 'text' key containing the full chat string."""
    user = USER_TMPL.format(text=text.strip())
    asst = ASST_TMPL.format(label=label.strip())
    chat = (
        f"<|im_start|>system\n{SYSTEM}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{asst}<|im_end|>"
    )
    return {"text": chat}


def convert(csv_path: str, out_path: str) -> int:
    df = pd.read_csv(csv_path)
    rows = []
    for _, row in df.iterrows():
        rows.append(format_example(row["text"], row["label"]))
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    return len(rows)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    n_train = convert(TRAIN_CSV, f"{OUT_DIR}/train.jsonl")
    n_test  = convert(TEST_CSV,  f"{OUT_DIR}/test.jsonl")
    print(f"Wrote {n_train} train examples → {OUT_DIR}/train.jsonl")
    print(f"Wrote {n_test}  test examples  → {OUT_DIR}/test.jsonl")
    print("\nSample:")
    with open(f"{OUT_DIR}/train.jsonl") as f:
        sample = json.loads(f.readline())
    print(sample["text"])


if __name__ == "__main__":
    main()
