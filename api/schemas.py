from typing import Literal

from pydantic import BaseModel, Field

ModelId = Literal["distilbert", "finbert", "qwen_lora"]


class PredictRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        examples=["Apple reports record quarterly earnings"],
    )
    model: ModelId = Field(default="finbert")


class BatchPredictRequest(BaseModel):
    texts: list[str] = Field(
        ...,
        min_length=1,
        max_length=100,
        examples=[["Apple beats estimates", "Stocks plunge on recession fears"]],
    )
    model: ModelId = Field(default="finbert")


class CompareRequest(BaseModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=1000,
        examples=["Tesla shares fall after weaker delivery numbers"],
    )
    models: list[ModelId] = Field(default_factory=lambda: ["distilbert", "finbert", "qwen_lora"])


class SentimentScores(BaseModel):
    negative: float
    neutral: float
    positive: float


class Prediction(BaseModel):
    text: str
    model_id: ModelId
    model_name: str
    kind: Literal["encoder", "generative"]
    label: str
    confidence: float | None
    scores: SentimentScores | None
    explanation: str | None = None


class PredictResponse(Prediction):
    latency_ms: float


class BatchPredictResponse(BaseModel):
    predictions: list[Prediction]
    n_samples: int
    total_latency_ms: float


class CompareResponse(BaseModel):
    predictions: list[Prediction]
    n_models: int
    total_latency_ms: float


class ModelCard(BaseModel):
    id: ModelId
    display_name: str
    kind: Literal["encoder", "generative"]
    checkpoint: str
    parameters: str
    best_use_case: str
    description: str
    accuracy: float | None
    macro_f1: float | None
    weighted_f1: float | None
    loaded: bool


class ModelCatalogResponse(BaseModel):
    default_model: ModelId
    models: list[ModelCard]


class HealthResponse(BaseModel):
    status: str
    default_model: ModelId
    loaded_models: list[ModelId]
    device: str
