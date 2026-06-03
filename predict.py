"""
Inference script for financial news sentiment classification.
Loads fine-tuned DistilBERT and predicts sentiment for one or more headlines.

Usage:
    python predict.py "Apple reports record quarterly earnings"
    python predict.py "Stocks fall amid recession fears" "Oil prices surge"
    python predict.py --file headlines.txt
"""

import argparse
import json
import sys
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "outputs/model/checkpoint-486"
BASE_MODEL = "distilbert-base-uncased"  # tokenizer source (not saved with checkpoint)
MAX_LENGTH = 128


def load_model(model_dir: str = MODEL_DIR):
    device = (
        torch.device("mps") if torch.backends.mps.is_available()
        else torch.device("cuda") if torch.cuda.is_available()
        else torch.device("cpu")
    )
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    return model, tokenizer, device


def predict(texts: list[str], model, tokenizer, device) -> list[dict]:
    if isinstance(texts, str):
        texts = [texts]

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
        prob_row = probs[i]
        pred_id = prob_row.argmax().item()
        results.append({
            "text": text,
            "label": id2label[pred_id],
            "confidence": round(prob_row[pred_id].item(), 4),
            "scores": {id2label[j]: round(prob_row[j].item(), 4) for j in range(len(id2label))},
        })
    return results


def main():
    parser = argparse.ArgumentParser(description="Financial news sentiment predictor")
    parser.add_argument("texts", nargs="*", help="Headlines to classify")
    parser.add_argument("--file", "-f", help="Text file with one headline per line")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args()

    texts = list(args.texts)
    if args.file:
        with open(args.file) as f:
            texts += [line.strip() for line in f if line.strip()]

    if not texts:
        parser.print_help()
        sys.exit(1)

    print("Loading model...", file=sys.stderr)
    model, tokenizer, device = load_model()
    print(f"Running on: {device}\n", file=sys.stderr)

    results = predict(texts, model, tokenizer, device)

    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            bar = _confidence_bar(r["confidence"])
            print(f"  Text      : {r['text'][:90]}")
            print(f"  Prediction: {r['label'].upper()}  {bar}  ({r['confidence']:.1%})")
            print(f"  Scores    : neg={r['scores']['negative']:.3f}  "
                  f"neu={r['scores']['neutral']:.3f}  "
                  f"pos={r['scores']['positive']:.3f}")
            print()


def _confidence_bar(score: float, width: int = 10) -> str:
    filled = round(score * width)
    return "[" + "█" * filled + "░" * (width - filled) + "]"


if __name__ == "__main__":
    main()
