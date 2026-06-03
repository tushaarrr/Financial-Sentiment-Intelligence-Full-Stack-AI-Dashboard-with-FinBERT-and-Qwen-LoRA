"""
Financial Sentiment API

Run from project root:
    uvicorn api.main:app --reload --port 8000

Endpoints:
    GET  /health          liveness + loaded model status
    GET  /models          model catalog + benchmark metrics
    GET  /model-info      backwards-compatible alias for /models
    POST /predict         single headline prediction
    POST /batch-predict   up to 100 headlines in one call
    POST /compare         run one headline across selected models
"""

import asyncio
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from api import model_loader
from api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    CompareRequest,
    CompareResponse,
    HealthResponse,
    ModelCatalogResponse,
    Prediction,
    PredictRequest,
    PredictResponse,
    SentimentScores,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    print(f"Loading default model: {model_loader.DEFAULT_MODEL_ID}...")
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, model_loader.load, model_loader.DEFAULT_MODEL_ID)
    print("Default model ready.")
    yield


app = FastAPI(
    title="Financial Sentiment API",
    description="Classifies financial news headlines with DistilBERT, FinBERT, and Qwen LoRA.",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _to_prediction(raw: dict) -> Prediction:
    scores = SentimentScores(**raw["scores"]) if raw.get("scores") else None
    return Prediction(
        text=raw["text"],
        model_id=raw["model_id"],
        model_name=raw["model_name"],
        kind=raw["kind"],
        label=raw["label"],
        confidence=raw.get("confidence"),
        scores=scores,
        explanation=raw.get("explanation"),
    )


async def _predict_in_executor(texts: list[str], model_id: str) -> list[dict]:
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, model_loader.predict, texts, model_id)


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    device = str(model_loader.get_device())
    return HealthResponse(
        status="ok",
        default_model=model_loader.DEFAULT_MODEL_ID,
        loaded_models=model_loader.loaded_model_ids(),
        device=device,
    )


@app.get("/models", response_model=ModelCatalogResponse, tags=["System"])
async def models():
    return ModelCatalogResponse(
        default_model=model_loader.DEFAULT_MODEL_ID,
        models=model_loader.list_models(),
    )


@app.get("/model-info", response_model=ModelCatalogResponse, tags=["System"])
async def model_info():
    return await models()


@app.post("/predict", response_model=PredictResponse, tags=["Inference"])
async def predict(request: PredictRequest):
    t0 = time.perf_counter()
    try:
        results = await _predict_in_executor([request.text], request.model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    latency_ms = round((time.perf_counter() - t0) * 1000, 2)
    pred = _to_prediction(results[0])
    return PredictResponse(**pred.model_dump(), latency_ms=latency_ms)


@app.post("/batch-predict", response_model=BatchPredictResponse, tags=["Inference"])
async def batch_predict(request: BatchPredictRequest):
    t0 = time.perf_counter()
    try:
        results = await _predict_in_executor(request.texts, request.model)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    return BatchPredictResponse(
        predictions=[_to_prediction(r) for r in results],
        n_samples=len(results),
        total_latency_ms=total_ms,
    )


@app.post("/compare", response_model=CompareResponse, tags=["Inference"])
async def compare(request: CompareRequest):
    t0 = time.perf_counter()
    predictions: list[Prediction] = []

    for model_id in request.models:
        try:
            raw = await _predict_in_executor([request.text], model_id)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"{model_id}: {e}")
        predictions.append(_to_prediction(raw[0]))

    total_ms = round((time.perf_counter() - t0) * 1000, 2)
    return CompareResponse(
        predictions=predictions,
        n_models=len(predictions),
        total_latency_ms=total_ms,
    )
