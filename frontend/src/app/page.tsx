"use client";

import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  BarChart3,
  Brain,
  CheckCircle2,
  CircleAlert,
  Code2,
  Cpu,
  Database,
  FileText,
  Gauge,
  LayoutDashboard,
  Loader2,
  Search,
  Server,
  TrendingUp
} from "lucide-react";
import {
  compareModels,
  getHealth,
  getModels,
  ModelCard,
  ModelId,
  Prediction,
  PredictResponse,
  predictSentiment,
  type HealthResponse,
  type ModelCatalogResponse
} from "@/lib/api";

const fallbackModels: ModelCard[] = [
  {
    id: "distilbert",
    display_name: "DistilBERT Baseline",
    kind: "encoder",
    checkpoint: "outputs/model/checkpoint-486",
    parameters: "66M",
    best_use_case: "Lightweight baseline",
    description: "General-purpose encoder classifier fine-tuned as the baseline.",
    accuracy: 0.8371,
    macro_f1: 0.8202,
    weighted_f1: 0.8373,
    loaded: false
  },
  {
    id: "finbert",
    display_name: "FinBERT Domain Classifier",
    kind: "encoder",
    checkpoint: "outputs/finbert/checkpoint-729",
    parameters: "110M",
    best_use_case: "Production classifier",
    description: "Financial-domain encoder with the best accuracy and macro F1.",
    accuracy: 0.8701,
    macro_f1: 0.8568,
    weighted_f1: 0.8709,
    loaded: false
  },
  {
    id: "qwen_lora",
    display_name: "Qwen2.5-0.5B LoRA",
    kind: "generative",
    checkpoint: "outputs/qwen_qwen2_5_0_5b_instruct/adapter",
    parameters: "500M",
    best_use_case: "Sentiment with explanation",
    description: "Instruction-tuned autoregressive LLM adapted with LoRA.",
    accuracy: 0.834,
    macro_f1: 0.8138,
    weighted_f1: 0.8318,
    loaded: false
  }
];

const navItems = [
  { label: "Dashboard", icon: LayoutDashboard },
  { label: "Analyze Headline", icon: Brain },
  { label: "Model Comparison", icon: BarChart3 },
  { label: "Error Analysis", icon: CircleAlert },
  { label: "API Playground", icon: Code2 },
  { label: "Experiments", icon: Database },
  { label: "Docs", icon: FileText }
];

const sampleHeadlines = [
  "Shopify shares climb after the company reports stronger-than-expected revenue growth",
  "Tesla shares fall after weaker delivery numbers",
  "Royal Bank of Canada announces the date for its next quarterly earnings call"
];

const workflowSteps = [
  "Ingest headline",
  "Route model",
  "Score sentiment",
  "Flag risk",
  "Return API response"
];

const deploymentChecks = [
  "Typed React client",
  "FastAPI model registry",
  "Lazy Qwen LoRA loading",
  "MPS acceleration",
  "Vercel-ready frontend",
  "Supabase logging next"
];

const routingPolicies = [
  {
    title: "Production path",
    model: "FinBERT",
    body: "Use for low-latency classification, batch scoring, and reliable dashboard defaults."
  },
  {
    title: "Explanation path",
    model: "Qwen LoRA",
    body: "Use when the user needs a plain-language reason or follow-up analysis."
  },
  {
    title: "Regression path",
    model: "DistilBERT",
    body: "Keep as the lightweight baseline to catch model drift and compare gains."
  }
];

function cx(...classes: Array<string | false | null | undefined>) {
  return classes.filter(Boolean).join(" ");
}

function formatPercent(value: number | null | undefined) {
  if (value === null || value === undefined) {
    return "N/A";
  }
  return `${(value * 100).toFixed(2)}%`;
}

function formatMs(value: number | null | undefined) {
  if (value === null || value === undefined) {
    return "N/A";
  }
  return `${value.toFixed(0)} ms`;
}

function sentimentClass(label: string) {
  const normalized = label.toLowerCase();
  if (normalized === "positive") {
    return "border-emerald-200 bg-emerald-50 text-emerald-700";
  }
  if (normalized === "negative") {
    return "border-red-200 bg-red-50 text-red-700";
  }
  return "border-slate-200 bg-slate-100 text-slate-700";
}

function scoreColor(label: string) {
  if (label === "positive") {
    return "bg-emerald-600";
  }
  if (label === "negative") {
    return "bg-red-600";
  }
  return "bg-slate-500";
}

export default function DashboardPage() {
  const [headline, setHeadline] = useState(sampleHeadlines[0]);
  const [selectedModel, setSelectedModel] = useState<ModelId>("finbert");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [catalog, setCatalog] = useState<ModelCatalogResponse | null>(null);
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [comparison, setComparison] = useState<Prediction[]>([]);
  const [compareLatency, setCompareLatency] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isPredicting, setIsPredicting] = useState(false);
  const [isComparing, setIsComparing] = useState(false);

  useEffect(() => {
    let cancelled = false;

    async function loadDashboardData() {
      try {
        const [healthData, modelData] = await Promise.all([getHealth(), getModels()]);
        if (!cancelled) {
          setHealth(healthData);
          setCatalog(modelData);
        }
      } catch {
        if (!cancelled) {
          setHealth(null);
          setCatalog(null);
        }
      }
    }

    loadDashboardData();
    return () => {
      cancelled = true;
    };
  }, []);

  const models = catalog?.models ?? fallbackModels;
  const selectedModelCard = models.find((model) => model.id === selectedModel) ?? models[1];
  const bestModel = useMemo(
    () =>
      [...models].sort((a, b) => (b.accuracy ?? 0) - (a.accuracy ?? 0))[0] ?? fallbackModels[1],
    [models]
  );

  const metricCards = [
    {
      label: "Best Classifier",
      value: bestModel.display_name.replace(" Domain Classifier", ""),
      detail: `${formatPercent(bestModel.accuracy)} accuracy`,
      icon: CheckCircle2,
      tone: "text-emerald-700 bg-emerald-50"
    },
    {
      label: "LoRA LLM",
      value: "Qwen2.5-0.5B",
      detail: "83.40% accuracy",
      icon: Cpu,
      tone: "text-blue-700 bg-blue-50"
    },
    {
      label: "Primary Failure Mode",
      value: "Positive-neutral",
      detail: "68% of model errors",
      icon: Gauge,
      tone: "text-slate-700 bg-slate-100"
    },
    {
      label: "Serving Layer",
      value: "FastAPI",
      detail: health ? `${health.device.toUpperCase()} device` : "Connect backend",
      icon: Server,
      tone: health ? "text-emerald-700 bg-emerald-50" : "text-red-700 bg-red-50"
    }
  ];

  async function handleAnalyze() {
    const text = headline.trim();
    if (!text) {
      return;
    }

    setError(null);
    setIsPredicting(true);
    try {
      const result = await predictSentiment(text, selectedModel);
      setPrediction(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed");
    } finally {
      setIsPredicting(false);
    }
  }

  async function handleCompare() {
    const text = headline.trim();
    if (!text) {
      return;
    }

    setError(null);
    setIsComparing(true);
    try {
      const result = await compareModels(
        text,
        models.map((model) => model.id)
      );
      setComparison(result.predictions);
      setCompareLatency(result.total_latency_ms);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Model comparison failed");
    } finally {
      setIsComparing(false);
    }
  }

  const probabilityScores = prediction?.scores
    ? (Object.entries(prediction.scores) as Array<[keyof NonNullable<Prediction["scores"]>, number]>)
    : [];

  return (
    <main className="min-h-screen bg-canvas p-3 text-ink sm:p-4 lg:p-6">
      <div className="mx-auto grid max-w-[1800px] grid-cols-1 gap-4 lg:grid-cols-[280px_1fr]">
        <aside className="rounded-[8px] bg-[#07090D] p-5 text-white shadow-panel lg:min-h-[calc(100vh-48px)]">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 items-center justify-center rounded-[8px] bg-blue-600">
              <Activity className="h-5 w-5" />
            </div>
            <div>
              <p className="text-lg font-semibold leading-tight">FinSent AI</p>
              <p className="text-xs text-slate-400">Sentiment intelligence</p>
            </div>
          </div>

          <nav className="mt-8 grid gap-2">
            {navItems.map((item, index) => {
              const Icon = item.icon;
              const active = index === 0;
              return (
                <button
                  key={item.label}
                  className={cx(
                    "flex h-11 items-center gap-3 rounded-[8px] px-3 text-left text-sm font-medium transition",
                    active
                      ? "bg-white text-ink"
                      : "text-slate-300 hover:bg-white/10 hover:text-white"
                  )}
                >
                  <Icon className="h-4 w-4" />
                  <span>{item.label}</span>
                </button>
              );
            })}
          </nav>

          <div className="mt-8 rounded-[8px] border border-white/10 bg-white/[0.04] p-4">
            <p className="text-sm font-semibold">Portfolio focus</p>
            <p className="mt-2 text-sm leading-6 text-slate-400">
              Full-stack AI application using React, TypeScript, Python, FastAPI, and fine-tuned
              NLP models.
            </p>
          </div>
        </aside>

        <section className="min-w-0">
          <header className="flex flex-col gap-3 rounded-[8px] border border-line bg-panel p-4 shadow-panel xl:flex-row xl:items-center xl:justify-between">
            <div>
              <p className="text-sm font-medium text-muted">Dashboard</p>
              <h1 className="mt-1 text-2xl font-semibold tracking-normal sm:text-3xl">
                Financial Sentiment Intelligence
              </h1>
            </div>

            <div className="flex flex-col gap-3 sm:flex-row sm:items-center">
              <label className="relative block min-w-0 sm:w-[360px]">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
                <input
                  className="h-11 w-full rounded-[8px] border border-line bg-[#F8FAFC] pl-10 pr-3 text-sm outline-none transition focus:border-blue-500 focus:bg-white focus:ring-4 focus:ring-blue-100"
                  placeholder="Search headline, model, or report..."
                />
              </label>
              <div
                className={cx(
                  "flex h-11 items-center justify-center rounded-[8px] border px-3 text-sm font-medium",
                  health
                    ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                    : "border-red-200 bg-red-50 text-red-700"
                )}
              >
                {health ? "API Online" : "API Offline"}
              </div>
            </div>
          </header>

          <div className="mt-6 flex flex-col gap-4 xl:flex-row xl:items-end xl:justify-between">
            <div>
              <p className="text-sm font-medium text-muted">
                Full-stack AI delivery console for real financial news sentiment.
              </p>
              <h2 className="mt-2 max-w-4xl text-3xl font-semibold tracking-normal sm:text-4xl">
                Route models, inspect predictions, and explain production tradeoffs.
              </h2>
            </div>
            <div className="flex flex-col gap-2 sm:flex-row">
              <button
                onClick={handleAnalyze}
                disabled={isPredicting}
                className="inline-flex h-11 items-center justify-center gap-2 rounded-[8px] bg-ink px-4 text-sm font-semibold text-white transition hover:bg-black disabled:opacity-60"
              >
                {isPredicting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Brain className="h-4 w-4" />}
                Analyze Headline
              </button>
              <button
                onClick={handleCompare}
                disabled={isComparing}
                className="inline-flex h-11 items-center justify-center gap-2 rounded-[8px] border border-line bg-white px-4 text-sm font-semibold text-ink transition hover:border-slate-300 disabled:opacity-60"
              >
                {isComparing ? <Loader2 className="h-4 w-4 animate-spin" /> : <BarChart3 className="h-4 w-4" />}
                Compare Models
              </button>
            </div>
          </div>

          <section className="mt-6 grid gap-4 sm:grid-cols-2 xl:grid-cols-4">
            {metricCards.map((card) => {
              const Icon = card.icon;
              return (
                <article key={card.label} className="rounded-[8px] border border-line bg-panel p-5 shadow-panel">
                  <div className="flex items-start justify-between gap-4">
                    <div className={cx("flex h-11 w-11 items-center justify-center rounded-[8px]", card.tone)}>
                      <Icon className="h-5 w-5" />
                    </div>
                    <span className="rounded-full bg-slate-100 px-2.5 py-1 text-xs font-semibold text-slate-600">
                      live
                    </span>
                  </div>
                  <p className="mt-5 text-sm font-medium text-muted">{card.label}</p>
                  <p className="mt-2 truncate text-2xl font-semibold">{card.value}</p>
                  <p className="mt-1 text-sm text-muted">{card.detail}</p>
                </article>
              );
            })}
          </section>

          <section className="mt-4 grid gap-4 xl:grid-cols-[1fr_420px]">
            <article className="rounded-[8px] border border-line bg-panel p-5 shadow-panel">
              <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <h3 className="text-xl font-semibold">Forward-Deployed Workflow</h3>
                  <p className="mt-1 text-sm text-muted">
                    A product-facing flow from customer input to model response, risk flag, and API output.
                  </p>
                </div>
                <span className="rounded-full border border-blue-200 bg-blue-50 px-3 py-1 text-xs font-semibold text-blue-700">
                  client-ready
                </span>
              </div>

              <div className="mt-5 grid gap-3 md:grid-cols-5">
                {workflowSteps.map((step, index) => (
                  <div key={step} className="rounded-[8px] border border-line bg-[#F8FAFC] p-4">
                    <div className="flex h-8 w-8 items-center justify-center rounded-[8px] bg-ink text-sm font-semibold text-white">
                      {index + 1}
                    </div>
                    <p className="mt-3 text-sm font-semibold">{step}</p>
                  </div>
                ))}
              </div>
            </article>

            <article className="rounded-[8px] border border-line bg-panel p-5 shadow-panel">
              <h3 className="text-xl font-semibold">Deployment Readiness</h3>
              <p className="mt-1 text-sm text-muted">
                Built to discuss implementation, observability, and next production steps.
              </p>
              <div className="mt-5 grid grid-cols-2 gap-2">
                {deploymentChecks.map((check) => (
                  <div key={check} className="flex items-center gap-2 rounded-[8px] border border-line bg-[#F8FAFC] px-3 py-2 text-sm">
                    <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-600" />
                    <span>{check}</span>
                  </div>
                ))}
              </div>
            </article>
          </section>

          <section className="mt-4 grid gap-4 xl:grid-cols-3">
            {routingPolicies.map((policy) => (
              <article key={policy.title} className="rounded-[8px] border border-line bg-panel p-5 shadow-panel">
                <div className="flex items-center justify-between gap-3">
                  <h3 className="text-lg font-semibold">{policy.title}</h3>
                  <span className="rounded-full bg-slate-100 px-2.5 py-1 text-xs font-semibold text-slate-600">
                    {policy.model}
                  </span>
                </div>
                <p className="mt-3 text-sm leading-6 text-muted">{policy.body}</p>
              </article>
            ))}
          </section>

          <section className="mt-4 grid gap-4 xl:grid-cols-[1.15fr_0.85fr]">
            <article className="rounded-[8px] border border-line bg-panel p-5 shadow-panel">
              <div className="flex flex-col gap-2 sm:flex-row sm:items-start sm:justify-between">
                <div>
                  <h3 className="text-xl font-semibold">Headline Sentiment Analyzer</h3>
                  <p className="mt-1 text-sm text-muted">
                    Default model is FinBERT because domain pre-training produced the strongest classifier.
                  </p>
                </div>
                <div className="rounded-[8px] border border-line bg-[#F8FAFC] px-3 py-2 text-sm text-muted">
                  Selected: <span className="font-semibold text-ink">{selectedModelCard.display_name}</span>
                </div>
              </div>

              <div className="mt-5 grid gap-4">
                <textarea
                  value={headline}
                  onChange={(event) => setHeadline(event.target.value)}
                  className="min-h-[128px] w-full resize-none rounded-[8px] border border-line bg-[#F8FAFC] p-4 text-base leading-7 outline-none transition focus:border-blue-500 focus:bg-white focus:ring-4 focus:ring-blue-100"
                  placeholder="Enter a financial news headline..."
                />

                <div className="grid gap-3 lg:grid-cols-[1fr_auto]">
                  <div className="grid gap-2 sm:grid-cols-3">
                    {models.map((model) => (
                      <button
                        key={model.id}
                        onClick={() => setSelectedModel(model.id)}
                        className={cx(
                          "rounded-[8px] border p-3 text-left transition",
                          selectedModel === model.id
                            ? "border-blue-500 bg-blue-50 ring-4 ring-blue-100"
                            : "border-line bg-white hover:border-slate-300"
                        )}
                      >
                        <p className="text-sm font-semibold">{model.display_name}</p>
                        <p className="mt-1 text-xs text-muted">
                          {model.parameters} - {formatPercent(model.macro_f1)} macro F1
                        </p>
                      </button>
                    ))}
                  </div>

                  <button
                    onClick={handleAnalyze}
                    disabled={isPredicting}
                    className="inline-flex h-full min-h-14 items-center justify-center gap-2 rounded-[8px] bg-blue-600 px-5 text-sm font-semibold text-white transition hover:bg-blue-700 disabled:opacity-60"
                  >
                    {isPredicting ? <Loader2 className="h-4 w-4 animate-spin" /> : <TrendingUp className="h-4 w-4" />}
                    Analyze
                  </button>
                </div>

                <div className="flex flex-wrap gap-2">
                  {sampleHeadlines.map((sample) => (
                    <button
                      key={sample}
                      onClick={() => setHeadline(sample)}
                      className="rounded-full border border-line bg-white px-3 py-1.5 text-xs font-medium text-muted transition hover:border-slate-300 hover:text-ink"
                    >
                      {sample}
                    </button>
                  ))}
                </div>
              </div>
            </article>

            <article className="rounded-[8px] border border-line bg-panel p-5 shadow-panel">
              <div className="flex items-center justify-between gap-3">
                <h3 className="text-xl font-semibold">Prediction Result</h3>
                {prediction ? (
                  <span className={cx("rounded-full border px-3 py-1 text-xs font-semibold", sentimentClass(prediction.label))}>
                    {prediction.label.toUpperCase()}
                  </span>
                ) : (
                  <span className="rounded-full border border-line bg-slate-50 px-3 py-1 text-xs font-semibold text-muted">
                    Waiting
                  </span>
                )}
              </div>

              {error ? (
                <div className="mt-5 rounded-[8px] border border-red-200 bg-red-50 p-4 text-sm leading-6 text-red-700">
                  {error}
                </div>
              ) : prediction ? (
                <div className="mt-5">
                  <p className="text-sm font-medium text-muted">Model</p>
                  <p className="mt-1 text-2xl font-semibold">{prediction.model_name}</p>

                  <div className="mt-5 grid grid-cols-2 gap-3 sm:grid-cols-3">
                    <div className="rounded-[8px] border border-line bg-[#F8FAFC] p-4">
                      <p className="text-sm text-muted">Sentiment</p>
                      <p className="mt-2 text-2xl font-semibold capitalize">{prediction.label}</p>
                    </div>
                    <div className="rounded-[8px] border border-line bg-[#F8FAFC] p-4">
                      <p className="text-sm text-muted">Confidence</p>
                      <p className="mt-2 text-2xl font-semibold">
                        {prediction.confidence === null ? "N/A" : formatPercent(prediction.confidence)}
                      </p>
                    </div>
                    <div className="rounded-[8px] border border-line bg-[#F8FAFC] p-4">
                      <p className="text-sm text-muted">Latency</p>
                      <p className="mt-2 text-2xl font-semibold">{formatMs(prediction.latency_ms)}</p>
                    </div>
                  </div>

                  <div className="mt-3 grid gap-3 sm:grid-cols-2">
                    <div className="rounded-[8px] border border-line bg-[#F8FAFC] p-4">
                      <p className="text-sm font-semibold">Routing Decision</p>
                      <p className="mt-2 text-sm leading-6 text-muted">
                        {prediction.kind === "generative"
                          ? "Qwen LoRA selected for explanation-capable sentiment analysis."
                          : "Encoder classifier selected for fast, calibrated probability scoring."}
                      </p>
                    </div>
                    <div className="rounded-[8px] border border-line bg-[#F8FAFC] p-4">
                      <p className="text-sm font-semibold">Risk Gate</p>
                      <p className="mt-2 text-sm leading-6 text-muted">
                        {prediction.confidence !== null && prediction.confidence < 0.7
                          ? "Low confidence: route to review or compare all models."
                          : "No immediate escalation based on current confidence signal."}
                      </p>
                    </div>
                  </div>

                  <div className="mt-5">
                    <p className="text-sm font-semibold">Probability Breakdown</p>
                    {probabilityScores.length > 0 ? (
                      <div className="mt-3 grid gap-3">
                        {probabilityScores.map(([label, score]) => (
                          <div key={label}>
                            <div className="mb-1 flex items-center justify-between text-sm">
                              <span className="capitalize text-muted">{label}</span>
                              <span className="font-semibold">{formatPercent(score)}</span>
                            </div>
                            <div className="h-2.5 overflow-hidden rounded-full bg-slate-100">
                              <div
                                className={cx("h-full rounded-full", scoreColor(label))}
                                style={{ width: `${Math.max(score * 100, 2)}%` }}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                    ) : (
                      <p className="mt-3 rounded-[8px] border border-line bg-[#F8FAFC] p-3 text-sm leading-6 text-muted">
                        Generative LLM output does not expose calibrated classifier probabilities.
                      </p>
                    )}
                  </div>

                  {prediction.explanation ? (
                    <div className="mt-5 rounded-[8px] border border-line bg-[#F8FAFC] p-4">
                      <p className="text-sm font-semibold">LLM Explanation</p>
                      <p className="mt-2 text-sm leading-6 text-muted">{prediction.explanation}</p>
                    </div>
                  ) : null}
                </div>
              ) : (
                <div className="mt-5 rounded-[8px] border border-line bg-[#F8FAFC] p-5 text-sm leading-6 text-muted">
                  Run a headline through FinBERT, DistilBERT, or Qwen LoRA to view sentiment,
                  confidence, and model behavior.
                </div>
              )}
            </article>
          </section>

          <section className="mt-4 grid gap-4 xl:grid-cols-[1fr_360px]">
            <article className="rounded-[8px] border border-line bg-panel p-5 shadow-panel">
              <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                <div>
                  <h3 className="text-xl font-semibold">Model Benchmark Comparison</h3>
                  <p className="mt-1 text-sm text-muted">
                    Domain pre-training beats model size for this classification task.
                  </p>
                </div>
                <button
                  onClick={handleCompare}
                  disabled={isComparing}
                  className="inline-flex h-10 items-center justify-center gap-2 rounded-[8px] border border-line bg-white px-3 text-sm font-semibold transition hover:border-slate-300 disabled:opacity-60"
                >
                  {isComparing ? <Loader2 className="h-4 w-4 animate-spin" /> : <BarChart3 className="h-4 w-4" />}
                  {compareLatency ? `Compared in ${formatMs(compareLatency)}` : "Compare current headline"}
                </button>
              </div>

              <div className="mt-5 overflow-x-auto">
                <table className="w-full min-w-[760px] border-collapse text-left text-sm">
                  <thead>
                    <tr className="border-b border-line text-xs uppercase tracking-normal text-muted">
                      <th className="py-3 pr-4 font-semibold">Model</th>
                      <th className="py-3 pr-4 font-semibold">Type</th>
                      <th className="py-3 pr-4 font-semibold">Params</th>
                      <th className="py-3 pr-4 font-semibold">Accuracy</th>
                      <th className="py-3 pr-4 font-semibold">Macro F1</th>
                      <th className="py-3 pr-4 font-semibold">Best Use Case</th>
                    </tr>
                  </thead>
                  <tbody>
                    {models.map((model) => (
                      <tr key={model.id} className="border-b border-line last:border-0">
                        <td className="py-4 pr-4 font-semibold">{model.display_name}</td>
                        <td className="py-4 pr-4 capitalize text-muted">{model.kind}</td>
                        <td className="py-4 pr-4 text-muted">{model.parameters}</td>
                        <td className="py-4 pr-4 font-semibold">{formatPercent(model.accuracy)}</td>
                        <td className="py-4 pr-4 font-semibold">{formatPercent(model.macro_f1)}</td>
                        <td className="py-4 pr-4 text-muted">{model.best_use_case}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <div className="mt-5 grid gap-3">
                {models.map((model) => (
                  <div key={model.id} className="grid gap-2 sm:grid-cols-[190px_1fr_70px] sm:items-center">
                    <p className="text-sm font-medium">{model.display_name}</p>
                    <div className="h-2.5 overflow-hidden rounded-full bg-slate-100">
                      <div
                        className="h-full rounded-full bg-blue-600"
                        style={{ width: `${Math.max((model.accuracy ?? 0) * 100, 2)}%` }}
                      />
                    </div>
                    <p className="text-right text-sm font-semibold">{formatPercent(model.accuracy)}</p>
                  </div>
                ))}
              </div>

              {comparison.length > 0 ? (
                <div className="mt-6 grid gap-3 md:grid-cols-3">
                  {comparison.map((item) => (
                    <div key={item.model_id} className="rounded-[8px] border border-line bg-[#F8FAFC] p-4">
                      <p className="text-sm font-semibold">{item.model_name}</p>
                      <div className="mt-3 flex items-center justify-between gap-2">
                        <span className={cx("rounded-full border px-2.5 py-1 text-xs font-semibold", sentimentClass(item.label))}>
                          {item.label}
                        </span>
                        <span className="text-sm font-semibold">
                          {item.confidence === null ? "N/A" : formatPercent(item.confidence)}
                        </span>
                      </div>
                      <p className="mt-3 text-xs uppercase tracking-normal text-muted">{item.kind}</p>
                      {item.explanation ? (
                        <p className="mt-2 text-sm leading-6 text-muted">{item.explanation}</p>
                      ) : null}
                    </div>
                  ))}
                </div>
              ) : null}
            </article>

            <article className="rounded-[8px] border border-line bg-panel p-5 shadow-panel">
              <h3 className="text-xl font-semibold">FastAPI Model Serving</h3>
              <p className="mt-1 text-sm text-muted">
                Backend routes are structured for product integration and debugging.
              </p>

              <div className="mt-5 grid gap-2">
                {["GET /health", "GET /models", "POST /predict", "POST /batch-predict", "POST /compare"].map((endpoint) => (
                  <div
                    key={endpoint}
                    className="flex items-center justify-between rounded-[8px] border border-line bg-[#F8FAFC] px-3 py-2 text-sm"
                  >
                    <span className="font-mono text-xs">{endpoint}</span>
                    <span className="text-xs font-semibold text-emerald-700">ready</span>
                  </div>
                ))}
              </div>

              <div className="mt-5 border-t border-line pt-5">
                <div className="flex items-center justify-between text-sm">
                  <span className="text-muted">Default model</span>
                  <span className="font-semibold">FinBERT</span>
                </div>
                <div className="mt-3 flex items-center justify-between text-sm">
                  <span className="text-muted">Loaded models</span>
                  <span className="font-semibold">
                    {health?.loaded_models.length ? health.loaded_models.join(", ") : "N/A"}
                  </span>
                </div>
                <div className="mt-3 flex items-center justify-between text-sm">
                  <span className="text-muted">Runtime</span>
                  <span className="font-semibold">{health?.device ?? "offline"}</span>
                </div>
              </div>
            </article>
          </section>

          <section className="mt-4 grid gap-4 xl:grid-cols-3">
            {[
              {
                title: "Positive-neutral Boundary",
                body: "108 of 158 errors came from positive vs neutral confusion in factual business headlines."
              },
              {
                title: "Calibration Risk",
                body: "44% of incorrect predictions were high-confidence errors, which matters for production trust."
              },
              {
                title: "Dataset Noise",
                body: "Several short or context-dependent financial headlines were arguably mislabeled in the dataset."
              }
            ].map((insight) => (
              <article key={insight.title} className="rounded-[8px] border border-line bg-panel p-5 shadow-panel">
                <h3 className="text-lg font-semibold">{insight.title}</h3>
                <p className="mt-2 text-sm leading-6 text-muted">{insight.body}</p>
              </article>
            ))}
          </section>

          <section className="mt-4 grid gap-4 xl:grid-cols-[0.9fr_1.1fr]">
            <article className="rounded-[8px] border border-line bg-panel p-5 shadow-panel">
              <h3 className="text-xl font-semibold">Implementation Talking Points</h3>
              <div className="mt-5 grid gap-3">
                {[
                  "Built a typed React client over a Python model-serving API.",
                  "Separated fast classifier routing from explanation-capable LLM routing.",
                  "Exposed confidence, latency, model kind, and failure modes in the UI.",
                  "Validated Qwen LoRA as an advanced model path rather than the default production path."
                ].map((point) => (
                  <div key={point} className="flex gap-3 rounded-[8px] border border-line bg-[#F8FAFC] p-3 text-sm leading-6">
                    <CheckCircle2 className="mt-1 h-4 w-4 shrink-0 text-emerald-600" />
                    <span>{point}</span>
                  </div>
                ))}
              </div>
            </article>

            <article className="rounded-[8px] border border-line bg-panel p-5 shadow-panel">
              <h3 className="text-xl font-semibold">Next Production Increment</h3>
              <div className="mt-5 grid gap-3 md:grid-cols-2">
                {[
                  {
                    title: "Supabase Prediction Logs",
                    body: "Store headline, model, label, confidence, latency, and user feedback for analytics."
                  },
                  {
                    title: "Human Review Queue",
                    body: "Route low-confidence and positive-neutral boundary cases to a review workflow."
                  },
                  {
                    title: "OpenAI Summary Layer",
                    body: "Generate client-ready summaries from model comparison results and error insights."
                  },
                  {
                    title: "Deployment Hardening",
                    body: "Add Docker, environment secrets, health checks, and cloud model artifact storage."
                  }
                ].map((item) => (
                  <div key={item.title} className="rounded-[8px] border border-line bg-[#F8FAFC] p-4">
                    <p className="text-sm font-semibold">{item.title}</p>
                    <p className="mt-2 text-sm leading-6 text-muted">{item.body}</p>
                  </div>
                ))}
              </div>
            </article>
          </section>
        </section>
      </div>
    </main>
  );
}
