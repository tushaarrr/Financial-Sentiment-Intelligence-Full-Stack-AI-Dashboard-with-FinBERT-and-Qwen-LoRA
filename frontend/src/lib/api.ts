export type ModelId = "distilbert" | "finbert" | "qwen_lora";

export type SentimentScores = {
  negative: number;
  neutral: number;
  positive: number;
};

export type Prediction = {
  text: string;
  model_id: ModelId;
  model_name: string;
  kind: "encoder" | "generative";
  label: string;
  confidence: number | null;
  scores: SentimentScores | null;
  explanation: string | null;
};

export type PredictResponse = Prediction & {
  latency_ms: number;
};

export type CompareResponse = {
  predictions: Prediction[];
  n_models: number;
  total_latency_ms: number;
};

export type ModelCard = {
  id: ModelId;
  display_name: string;
  kind: "encoder" | "generative";
  checkpoint: string;
  parameters: string;
  best_use_case: string;
  description: string;
  accuracy: number | null;
  macro_f1: number | null;
  weighted_f1: number | null;
  loaded: boolean;
};

export type ModelCatalogResponse = {
  default_model: ModelId;
  models: ModelCard[];
};

export type HealthResponse = {
  status: string;
  default_model: ModelId;
  loaded_models: ModelId[];
  device: string;
};

const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${API_BASE_URL}${path}`, {
    ...init,
    cache: "no-store",
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {})
    }
  });

  if (!response.ok) {
    const detail = await response.text();
    let message = detail;
    try {
      const parsed = JSON.parse(detail) as { detail?: unknown };
      if (typeof parsed.detail === "string") {
        message = parsed.detail;
      }
    } catch {
      message = detail;
    }
    if (message) {
      throw new Error(message);
    }
    throw new Error(`Request failed with status ${response.status}`);
  }

  return response.json() as Promise<T>;
}

export function getHealth() {
  return request<HealthResponse>("/health");
}

export function getModels() {
  return request<ModelCatalogResponse>("/models");
}

export function predictSentiment(text: string, model: ModelId) {
  return request<PredictResponse>("/predict", {
    method: "POST",
    body: JSON.stringify({ text, model })
  });
}

export function compareModels(text: string, models: ModelId[]) {
  return request<CompareResponse>("/compare", {
    method: "POST",
    body: JSON.stringify({ text, models })
  });
}
