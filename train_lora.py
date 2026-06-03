"""
LoRA fine-tuning of Qwen2.5-Instruct for financial sentiment classification.
Uses instruction format — the model learns to output "Sentiment: <label>".

At inference, the same prompt + "Explain briefly." elicits a reasoning trace.

Usage:
    python train_lora.py
    python train_lora.py --model Qwen/Qwen2.5-1.5B-Instruct --epochs 3

Run prepare_lora_data.py first.
"""

import argparse
import json
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from trl import SFTTrainer, SFTConfig

TRAIN_JSONL = "data/lora/train.jsonl"
TEST_JSONL  = "data/lora/test.jsonl"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    p.add_argument("--output-dir", default=None)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)   # effective batch = 16
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--max-length", type=int, default=256)
    return p.parse_args()


def get_device():
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def model_slug(name: str) -> str:
    return name.replace("/", "_").replace("-", "_").replace(".", "_").lower()


def main():
    args = parse_args()
    device = get_device()
    output_dir = args.output_dir or f"outputs/{model_slug(args.model)}"
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs("results", exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Model      : {args.model}")
    print(f"  Device     : {device}")
    print(f"  LoRA r     : {args.lora_r}  alpha: {args.lora_alpha}")
    print(f"  Eff. batch : {args.batch_size * args.grad_accum}  LR: {args.lr}")
    print(f"  Output     : {output_dir}")
    print(f"{'='*60}\n")

    # --- Tokenizer ---
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- Base model (full precision on MPS, no quantization needed for 0.5B) ---
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        trust_remote_code=True,
    )
    model.to(device)

    # --- LoRA config ---
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # --- Dataset ---
    dataset = load_dataset("json", data_files={"train": TRAIN_JSONL, "test": TEST_JSONL})

    # --- Trainer ---
    sft_config = SFTConfig(
        output_dir=output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.1,
        weight_decay=0.01,
        max_length=args.max_length,
        dataset_text_field="text",
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        logging_steps=25,
        report_to="none",
        use_cpu=(device == "cpu"),
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_config,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        processing_class=tokenizer,
    )

    trainer.train()

    # Save adapter weights
    adapter_path = os.path.join(output_dir, "adapter")
    model.save_pretrained(adapter_path)
    tokenizer.save_pretrained(adapter_path)
    print(f"\nAdapter saved → {adapter_path}")

    # Save training summary for compare_models.py
    summary = {
        "model": args.model,
        "output_dir": output_dir,
        "adapter_path": adapter_path,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "lr": args.lr,
        "batch_size": args.batch_size * args.grad_accum,
        # accuracy/macro_f1 filled in by evaluate_lora.py after generation
        "accuracy": None,
        "macro_f1": None,
        "weighted_f1": None,
    }
    summary_path = os.path.join(output_dir, "eval_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Summary saved → {summary_path}")
    print("\nNext step: run  python evaluate_lora.py  to compute accuracy metrics.")


if __name__ == "__main__":
    main()
