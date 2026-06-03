"""
Model registry and lazy loaders for the Financial Sentiment API.

FinBERT is loaded at startup as the production default. DistilBERT and Qwen
LoRA are loaded only when requested so local development stays fast.
"""

from __future__ import annotations

import json
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MAX_LENGTH = 128
DEFAULT_MODEL_ID = "finbert"
VALID_LABELS = {"negative", "neutral", "positive"}


@dataclass(frozen=True)
class ModelConfig:
    id: str
    display_name: str
    kind: str
    checkpoint: str
    tokenizer: str
    eval_summary: str
    parameters_label: str
    best_use_case: str
    description: str


MODEL_CONFIGS: dict[str, ModelConfig] = {
    "distilbert": ModelConfig(
        id="distilbert",
        display_name="DistilBERT Baseline",
        kind="encoder",
        checkpoint="outputs/model/checkpoint-486",
        tokenizer="distilbert-base-uncased",
        eval_summary="outputs/distilbert/eval_summary.json",
        parameters_label="66M",
        best_use_case="Lightweight baseline",
        description="General-purpose encoder classifier fine-tuned as the baseline.",
    ),
    "finbert": ModelConfig(
        id="finbert",
        display_name="FinBERT Domain Classifier",
        kind="encoder",
        checkpoint="outputs/finbert/checkpoint-729",
        tokenizer="ProsusAI/finbert",
        eval_summary="outputs/finbert/eval_summary.json",
        parameters_label="110M",
        best_use_case="Production classifier",
        description="Financial-domain encoder with the best accuracy and macro F1.",
    ),
    "qwen_lora": ModelConfig(
        id="qwen_lora",
        display_name="Qwen2.5-0.5B LoRA",
        kind="generative",
        checkpoint="outputs/qwen_qwen2_5_0_5b_instruct/adapter",
        tokenizer="outputs/qwen_qwen2_5_0_5b_instruct/adapter",
        eval_summary="outputs/qwen_qwen2_5_0_5b_instruct/eval_summary.json",
        parameters_label="500M",
        best_use_case="Sentiment with explanation",
        description="Instruction-tuned autoregressive LLM adapted with LoRA.",
    ),
}

SYSTEM_PROMPT = (
    "You are a financial news sentiment analyst. Classify financial headlines "
    "accurately as positive, neutral, or negative."
)
USER_TEMPLATE = (
    "Classify the sentiment of this financial headline as positive, neutral, "
    "or negative. Return exactly two lines:\n"
    "Sentiment: <positive|neutral|negative>\n"
    "Explanation: <brief reason>\n\n"
    "Headline: {text}"
)

_device: torch.device | None = None
_loaded: dict[str, dict[str, Any]] = {}
_lock = threading.Lock()


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _device_or_create() -> torch.device:
    global _device
    if _device is None:
        _device = get_device()
    return _device


def _normalize_model_id(model_id: str | None) -> str:
    selected = model_id or DEFAULT_MODEL_ID
    if selected not in MODEL_CONFIGS:
        valid = ", ".join(MODEL_CONFIGS)
        raise ValueError(f"Unknown model '{selected}'. Expected one of: {valid}.")
    return selected


def _load_eval_summary(path: str) -> dict[str, Any]:
    summary_path = Path(path)
    if not summary_path.exists():
        return {}
    return json.loads(summary_path.read_text())


def list_models() -> list[dict[str, Any]]:
    cards = []
    for config in MODEL_CONFIGS.values():
        metrics = _load_eval_summary(config.eval_summary)
        cards.append({
            "id": config.id,
            "display_name": config.display_name,
            "kind": config.kind,
            "checkpoint": config.checkpoint,
            "parameters": config.parameters_label,
            "best_use_case": config.best_use_case,
            "description": config.description,
            "accuracy": metrics.get("accuracy"),
            "macro_f1": metrics.get("macro_f1"),
            "weighted_f1": metrics.get("weighted_f1"),
            "loaded": config.id in _loaded,
        })
    return cards


def load(model_id: str | None = DEFAULT_MODEL_ID) -> None:
    selected = _normalize_model_id(model_id)
    with _lock:
        if selected in _loaded:
            return

        config = MODEL_CONFIGS[selected]
        device = _device_or_create()

        if config.kind == "encoder":
            tokenizer = AutoTokenizer.from_pretrained(config.tokenizer)
            model = AutoModelForSequenceClassification.from_pretrained(config.checkpoint)
            model.to(device)
            model.eval()
            _loaded[selected] = {
                "model": model,
                "tokenizer": tokenizer,
                "device": device,
                "config": config,
            }
            return

        if config.kind == "generative":
            from peft import PeftModel
            from transformers import AutoModelForCausalLM

            adapter_path = str(Path(config.checkpoint).resolve())
            tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "left"

            adapter_config_path = Path(adapter_path) / "adapter_config.json"
            base_model_name = json.loads(adapter_config_path.read_text())["base_model_name_or_path"]
            dtype = torch.float16 if device.type == "cuda" else torch.float32
            base_model = AutoModelForCausalLM.from_pretrained(
                base_model_name,
                torch_dtype=dtype,
                trust_remote_code=True,
            )
            model = PeftModel.from_pretrained(base_model, adapter_path)
            model.to(device)
            model.eval()
            _loaded[selected] = {
                "model": model,
                "tokenizer": tokenizer,
                "device": device,
                "config": config,
            }
            return

        raise ValueError(f"Unsupported model kind: {config.kind}")


def is_loaded(model_id: str | None = None) -> bool:
    if model_id is None:
        return bool(_loaded)
    return model_id in _loaded


def loaded_model_ids() -> list[str]:
    return sorted(_loaded)


def get(model_id: str | None = DEFAULT_MODEL_ID) -> tuple[Any, Any, torch.device, ModelConfig]:
    selected = _normalize_model_id(model_id)
    if selected not in _loaded:
        load(selected)
    handle = _loaded[selected]
    return handle["model"], handle["tokenizer"], handle["device"], handle["config"]


def predict(texts: list[str], model_id: str | None = DEFAULT_MODEL_ID) -> list[dict[str, Any]]:
    selected = _normalize_model_id(model_id)
    model, tokenizer, device, config = get(selected)

    if config.kind == "encoder":
        return _predict_encoder(texts, model, tokenizer, device, config)
    return _predict_generative(texts, model, tokenizer, device, config)


def _predict_encoder(
    texts: list[str],
    model: Any,
    tokenizer: Any,
    device: torch.device,
    config: ModelConfig,
) -> list[dict[str, Any]]:
    inputs = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=-1).cpu()
    id2label = model.config.id2label

    results = []
    for i, text in enumerate(texts):
        row = probs[i]
        pred_id = row.argmax().item()
        label = id2label[pred_id]
        results.append({
            "text": text,
            "model_id": config.id,
            "model_name": config.display_name,
            "kind": config.kind,
            "label": label,
            "confidence": round(row[pred_id].item(), 4),
            "scores": {
                id2label[j]: round(row[j].item(), 4)
                for j in range(len(id2label))
            },
            "explanation": None,
        })
    return results


def _predict_generative(
    texts: list[str],
    model: Any,
    tokenizer: Any,
    device: torch.device,
    config: ModelConfig,
) -> list[dict[str, Any]]:
    prompts = [_build_prompt(tokenizer, text) for text in texts]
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
            max_new_tokens=48,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    prompt_len = inputs["input_ids"].shape[1]
    results = []
    for i, ids in enumerate(out_ids):
        raw_output = tokenizer.decode(ids[prompt_len:], skip_special_tokens=True)
        label = _parse_label(raw_output)
        results.append({
            "text": texts[i],
            "model_id": config.id,
            "model_name": config.display_name,
            "kind": config.kind,
            "label": label,
            "confidence": None,
            "scores": None,
            "explanation": _parse_explanation(raw_output),
        })
    return results


def _build_prompt(tokenizer: Any, text: str) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(text=text)},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


def _parse_label(generated: str) -> str:
    lowered = generated.lower()
    match = re.search(r"sentiment[:\s]+(\w+)", lowered)
    if match and match.group(1) in VALID_LABELS:
        return match.group(1)
    for label in ("negative", "positive", "neutral"):
        if label in lowered:
            return label
    return "neutral"


def _parse_explanation(generated: str) -> str | None:
    match = re.search(r"explanation[:\s]+(.+)", generated, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return " ".join(match.group(1).strip().split())
    cleaned = " ".join(generated.strip().split())
    return cleaned or None
