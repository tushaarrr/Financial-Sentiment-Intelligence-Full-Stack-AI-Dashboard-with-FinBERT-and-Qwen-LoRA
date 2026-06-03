# Financial Sentiment Intelligence

Financial Sentiment Intelligence is a full-stack AI application for classifying
financial news headlines as positive, neutral, or negative. It combines
fine-tuned transformer classifiers, a Qwen2.5 LoRA-tuned LLM, a FastAPI model
serving backend, and a Next.js dashboard built for model comparison,
explainability, and production-style decision making.

This project is designed as a portfolio-ready AI engineering project for roles
that value full-stack product delivery, applied ML, LLM fine-tuning, API
development, and clear communication of model tradeoffs.

## Live Product Concept

The dashboard acts as a financial/news sentiment intelligence console:

- Analyze custom financial headlines.
- Select between DistilBERT, FinBERT, and Qwen2.5 LoRA.
- Compare model predictions side by side.
- View confidence scores, latency, and explanation-style LLM output.
- Surface model risk, calibration issues, and human-review signals.
- Demonstrate a forward-deployed workflow from user input to API response.

## Why This Project Matters

Financial, fintech, and communications teams often need to convert large volumes
of unstructured news into clear, actionable signals. This project shows how an
AI system can turn text into structured sentiment outputs while exposing the
model behavior needed for responsible production use.

The key engineering idea is not simply "train a model." The project shows how to
evaluate multiple model families, choose the right model for the task, serve it
through APIs, and build a user-facing product around model limitations.

## Dataset

The project uses FinancialPhraseBank, a human-annotated financial sentiment
dataset. The dataset license is included under `data/FinancialPhraseBank/`.
FinancialPhraseBank is licensed under Creative Commons
Attribution-NonCommercial-ShareAlike 3.0, so commercial use requires a separate
license from the dataset authors.

## Tech Stack

| Layer | Tools |
| --- | --- |
| Frontend | Next.js, React, TypeScript, Tailwind CSS |
| Backend | Python, FastAPI, Pydantic, Uvicorn |
| ML/NLP | PyTorch, Hugging Face Transformers, PEFT/LoRA |
| Models | DistilBERT, FinBERT, Qwen2.5-0.5B-Instruct LoRA |
| Evaluation | scikit-learn, F1, precision, recall, confusion matrix, error analysis |
| Hardware | Apple Silicon MPS acceleration |

## Model Results

| Model | Type | Parameters | Accuracy | Macro F1 | Best Use Case |
| --- | --- | ---: | ---: | ---: | --- |
| DistilBERT | Encoder classifier | 66M | 83.71% | 82.02% | Lightweight baseline |
| FinBERT | Domain-specific encoder | 110M | 87.01% | 85.68% | Production classifier |
| Qwen2.5-0.5B LoRA | Generative LLM + LoRA | 500M | 83.40% | 81.38% | Sentiment with explanation |

### Key Finding

FinBERT achieved the best classifier performance because domain pre-training
was more valuable than raw model size for this task. Qwen2.5 LoRA matched the
DistilBERT baseline while adding explanation-style generation, making it useful
when interpretability matters more than pure throughput.

## Error Analysis

The evaluation went beyond accuracy and included detailed misclassification
analysis.

Key findings:

- 108 of 158 errors came from the positive-neutral boundary.
- 44% of incorrect predictions were high-confidence errors.
- Several examples showed dataset label noise, especially short or
  context-dependent financial headlines.
- The most important production risk is not positive versus negative confusion,
  but confident mistakes near the positive-neutral boundary.

This became part of the product design: the UI exposes model confidence, routing
decisions, and risk gates instead of hiding uncertainty.

## Architecture

```text
User headline
    |
    v
Next.js dashboard
    |
    v
FastAPI backend
    |
    +--> FinBERT production classifier
    +--> DistilBERT baseline classifier
    +--> Qwen2.5 LoRA explanation model
    |
    v
Prediction, confidence, latency, explanation, and model metadata
```

## Repository Structure

```text
.
|-- api/
|   |-- main.py              # FastAPI routes
|   |-- model_loader.py      # Model registry and lazy loading
|   `-- schemas.py           # Request/response schemas
|-- frontend/
|   |-- src/app/page.tsx     # Main dashboard
|   |-- src/lib/api.ts       # Typed API client
|   `-- package.json
|-- data/
|   |-- processed/
|   `-- lora/
|-- outputs/
|   |-- distilbert/
|   |-- finbert/
|   `-- qwen_qwen2_5_0_5b_instruct/
|-- results/
|   |-- confusion_matrix.png
|   |-- errors.csv
|   |-- eval_report.json
|   `-- predictions.csv
|-- train.py
|-- train_lora.py
|-- evaluate_model.py
|-- evaluate_lora.py
|-- error_analysis.py
|-- compare_models.py
|-- predict.py
`-- requirements.txt
```

## Model Artifacts

Large generated artifacts are intentionally not committed to GitHub:

- `outputs/` contains trained checkpoints and LoRA adapter weights.
- `venv/`, `venv2/`, `frontend/node_modules/`, and `frontend/.next/` are local build/runtime folders.
- Raw dataset files are generated locally by the data preparation scripts.

This keeps the repository lightweight and reviewable. For production deployment,
model artifacts should be uploaded to a model registry or object storage such as
Hugging Face Hub, S3, or another artifact store, then loaded by the FastAPI
service at startup.

## Run Locally

### 1. Install Python Dependencies

From the project root:

```bash
python -m pip install -r requirements.txt
```

### 2. Start the FastAPI Backend

```bash
python -m uvicorn api.main:app --port 8000
```

Open the API docs:

```text
http://127.0.0.1:8000/docs
```

### 3. Start the Next.js Frontend

```bash
cd frontend
npm install
npm run dev -- --port 3001
```

Open the dashboard:

```text
http://localhost:3001
```

The frontend calls `http://localhost:8000` by default. For deployment, set:

```bash
NEXT_PUBLIC_API_URL=https://your-api-domain.com
```

## API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Check backend status and loaded models |
| GET | `/models` | Return model catalog and benchmark metrics |
| GET | `/model-info` | Alias for model metadata |
| POST | `/predict` | Predict sentiment for one headline |
| POST | `/batch-predict` | Predict sentiment for multiple headlines |
| POST | `/compare` | Run one headline across selected models |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text":"Shopify shares climb after stronger-than-expected revenue growth","model":"finbert"}'
```

Example response:

```json
{
  "text": "Shopify shares climb after stronger-than-expected revenue growth",
  "model_id": "finbert",
  "model_name": "FinBERT Domain Classifier",
  "kind": "encoder",
  "label": "positive",
  "confidence": 0.9583,
  "scores": {
    "negative": 0.0332,
    "neutral": 0.0084,
    "positive": 0.9583
  },
  "explanation": null,
  "latency_ms": 570.55
}
```

## Model Routing Strategy

| Route | Model | Why |
| --- | --- | --- |
| Production classifier | FinBERT | Best accuracy and macro F1 |
| Baseline/regression check | DistilBERT | Lightweight comparison point |
| Explanation path | Qwen2.5 LoRA | Generates reasoning-style output |

This routing strategy is important for real AI systems. The best production
choice is not always the largest or newest model. For this task, FinBERT is the
right default because it is faster and more accurate. Qwen is valuable when the
user needs an explanation.

## Forward-Deployed Engineering Angle

The app is framed as a system that could be adapted for customer-facing or
internal intelligence workflows:

- Gather ambiguous user input.
- Route the request to the right model.
- Return a structured prediction through an API.
- Display uncertainty and risk signals.
- Expose model metadata for debugging.
- Support future logging, review queues, and deployment monitoring.

This makes the project relevant to AI full-stack developer, AI solutions
engineer, ML engineer, and forward deployed engineer roles.

## Future Improvements

- Add Supabase/PostgreSQL prediction logging.
- Add user feedback collection for active learning.
- Add an analyst review queue for low-confidence cases.
- Add Docker support for backend deployment.
- Deploy frontend on Vercel.
- Deploy backend on Render, AWS, Coolify, or Railway.
- Add OpenAI-based summarization over model comparison results.
- Add authentication for saved analyses and team workflows.

## Resume Summary

Built a full-stack financial sentiment intelligence platform using React,
TypeScript, FastAPI, FinBERT, DistilBERT, and Qwen2.5 LoRA, enabling users to
analyze financial headlines, compare model outputs, inspect confidence and
latency, and understand production tradeoffs between fast classifiers and
explanation-capable LLMs.
