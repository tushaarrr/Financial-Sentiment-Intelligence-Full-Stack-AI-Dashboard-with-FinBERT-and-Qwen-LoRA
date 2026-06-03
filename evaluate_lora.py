"""
Generation-based evaluation of the LoRA fine-tuned Qwen model.
Prompts the model for each test headline, parses "Sentiment: <label>",
then computes accuracy / F1 — same metrics as evaluate_model.py.

Usage:
    python evaluate_lora.py
    python evaluate_lora.py --adapter outputs/qwen2_5_0_5b_instruct/adapter
"""

import argparse
import json
import os
import re
from pathlib import Path

import pandas as pd
import torch
from peft import PeftModel
from sklearn.metrics import classification_report, f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer

TEST_CSV       = "data/processed/test.csv"
RESULTS_DIR    = "results"
VALID_LABELS   = {"positive", "neutral", "negative"}
DEFAULT_ADAPTER = "outputs/qwen_qwen2_5_0_5b_instruct/adapter"

SYSTEM = (
    "You are a financial news sentiment analyst. "
    "Classify financial headlines accurately as positive, neutral, or negative."
)
USER_TMPL = (
    "Classify the sentiment of the following financial headline "
    "as positive, neutral, or negative.\n\nHeadline: {text}"
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", default=DEFAULT_ADAPTER)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=20)
    return p.parse_args()


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def build_prompt(tokenizer, text: str) -> str:
    """Builds the inference prompt — stops before assistant response so model generates it."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user",   "content": USER_TMPL.format(text=text)},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def parse_label(generated: str) -> str:
    """Extracts the sentiment label from model output. Falls back to 'neutral'."""
    text = generated.lower()
    match = re.search(r"sentiment[:\s]+(\w+)", text)
    if match and match.group(1) in VALID_LABELS:
        return match.group(1)
    # Fallback: scan for any valid label word
    for label in ("negative", "positive", "neutral"):
        if label in text:
            return label
    return "neutral"  # conservative fallback


def load_model_and_tokenizer(adapter_path: str, device: torch.device):
    adapter_path = str(Path(adapter_path).resolve())  # transformers requires absolute path for local dirs
    print(f"Loading adapter from {adapter_path} ...")
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # required for batch generation

    # Detect base model from adapter config
    adapter_config_path = os.path.join(adapter_path, "adapter_config.json")
    with open(adapter_config_path) as f:
        base_model_name = json.load(f)["base_model_name_or_path"]

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    base = AutoModelForCausalLM.from_pretrained(
        base_model_name, torch_dtype=dtype, trust_remote_code=True
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model.to(device)
    model.eval()
    return model, tokenizer


def run_evaluation(adapter_path: str, batch_size: int, max_new_tokens: int):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    device = get_device()
    print(f"Device: {device}\n")

    model, tokenizer = load_model_and_tokenizer(adapter_path, device)

    df = pd.read_csv(TEST_CSV)
    texts       = df["text"].tolist()
    true_labels = df["label"].tolist()

    print(f"Evaluating {len(texts)} test samples (batch_size={batch_size})...\n")

    pred_labels = []
    raw_outputs = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        prompts     = [build_prompt(tokenizer, t) for t in batch_texts]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=256,
        ).to(device)

        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,          # greedy — deterministic evaluation
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode only the newly generated tokens
        prompt_len = inputs["input_ids"].shape[1]
        for j, ids in enumerate(out_ids):
            generated = tokenizer.decode(ids[prompt_len:], skip_special_tokens=True)
            raw_outputs.append(generated)
            pred_labels.append(parse_label(generated))

        print(f"  {min(i + batch_size, len(texts))}/{len(texts)}", end="\r")

    print(f"\n\nSample outputs:")
    for i in range(3):
        print(f"  true={true_labels[i]:<10} pred={pred_labels[i]:<10} raw='{raw_outputs[i].strip()}'")

    # --- Metrics ---
    label_order = ["negative", "neutral", "positive"]
    accuracy    = sum(t == p for t, p in zip(true_labels, pred_labels)) / len(true_labels)
    macro_f1    = f1_score(true_labels, pred_labels, average="macro",    labels=label_order, zero_division=0)
    weighted_f1 = f1_score(true_labels, pred_labels, average="weighted", labels=label_order, zero_division=0)

    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(true_labels, pred_labels, labels=label_order, digits=4, zero_division=0))
    print(f"Accuracy   : {accuracy:.4f}  ({accuracy:.1%})")
    print(f"Macro F1   : {macro_f1:.4f}")
    print(f"Weighted F1: {weighted_f1:.4f}")

    # --- Update eval_summary.json ---
    summary_path = os.path.join(os.path.dirname(adapter_path), "eval_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            summary = json.load(f)
        summary["accuracy"]    = round(accuracy, 4)
        summary["macro_f1"]    = round(macro_f1, 4)
        summary["weighted_f1"] = round(weighted_f1, 4)
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\nUpdated metrics → {summary_path}")

    # --- Save full predictions ---
    pred_df = pd.DataFrame({
        "text":       texts,
        "true_label": true_labels,
        "pred_label": pred_labels,
        "raw_output": raw_outputs,
        "correct":    [t == p for t, p in zip(true_labels, pred_labels)],
    })
    pred_path = os.path.join(RESULTS_DIR, "qwen_predictions.csv")
    pred_df.to_csv(pred_path, index=False)
    print(f"Saved predictions → {pred_path}")

    return accuracy, macro_f1


if __name__ == "__main__":
    args = parse_args()
    run_evaluation(args.adapter, args.batch_size, args.max_new_tokens)
