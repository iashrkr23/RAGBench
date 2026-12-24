"""Generation evaluation via RAGAS (optional, requires LLM credentials) and abstention checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from ragbench.core.logging_config import get_logger

logger = get_logger(__name__)

_ABSTENTION_PHRASES: tuple[str, ...] = (
    "cannot answer",
    "can't answer",
    "do not have enough information",
    "does not contain enough information",
    "not mentioned in the provided",
    "not provided in the context",
    "no information",
    "unable to answer",
    "insufficient information",
)


@dataclass
class GenerationEvalResult:
    """RAGAS generation metrics and unanswerable abstention rate."""

    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    unanswerable_abstention_rate: float | None = None
    evaluator_backend: str = "not_run"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-friendly dictionary."""
        return asdict(self)


def is_abstention(answer: str) -> bool:
    """Return True if an answer explicitly abstains due to missing context."""
    lower = answer.lower().strip()
    return any(phrase in lower for phrase in _ABSTENTION_PHRASES)


def compute_abstention_rate(unanswerable_answers: list[str]) -> float | None:
    """Compute fraction of unanswerable queries where the system properly abstained."""
    if not unanswerable_answers:
        return None
    abstained = sum(1 for ans in unanswerable_answers if is_abstention(ans))
    return abstained / float(len(unanswerable_answers))


def evaluate_generation_with_ragas(
    samples: list[dict[str, Any]],
    unanswerable_answers: list[str],
    api_key: str | None,
    llm_model: str = "gemini-2.5-flash",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> GenerationEvalResult:
    """Evaluate Faithfulness, Answer Relevancy, Context Precision, and Context Recall with RAGAS.

    Never fabricates scores: if no API key is configured, returns None for RAGAS metrics
    with evaluator_backend='skipped_no_api_key'.
    """
    abstention_rate = compute_abstention_rate(unanswerable_answers)

    if not api_key or not api_key.strip():
        return GenerationEvalResult(
            unanswerable_abstention_rate=abstention_rate,
            evaluator_backend="skipped_no_api_key",
            notes="GEMINI_API_KEY not configured; RAGAS LLM evaluation skipped.",
        )

    if not samples:
        return GenerationEvalResult(
            unanswerable_abstention_rate=abstention_rate,
            evaluator_backend="skipped_no_samples",
            notes="No answerable generated samples provided for RAGAS evaluation.",
        )

    try:
        from datasets import Dataset
        from google import genai
        from ragas import evaluate as ragas_evaluate
        from ragas.embeddings import HuggingFaceEmbeddings as RagasHFEmbeddings
        from ragas.llms import llm_factory
        try:
            from ragas.metrics.collections import (
                AnswerRelevancy,
                ContextPrecision,
                ContextRecall,
                Faithfulness,
            )
        except ImportError:
            from ragas.metrics import (
                AnswerRelevancy,
                ContextPrecision,
                ContextRecall,
                Faithfulness,
            )
    except Exception as exc:
        logger.warning("RAGAS dependencies unavailable: %s", exc)
        return GenerationEvalResult(
            unanswerable_abstention_rate=abstention_rate,
            evaluator_backend="unavailable",
            notes=f"RAGAS evaluation unavailable: {exc}",
        )

    try:
        client = genai.Client(api_key=api_key)
        ragas_llm = llm_factory(llm_model, provider="google", client=client)
        ragas_emb = RagasHFEmbeddings(model=embedding_model)
        dataset = Dataset.from_list(samples)
        result = ragas_evaluate(
            dataset=dataset,
            metrics=[
                Faithfulness(),
                AnswerRelevancy(),
                ContextPrecision(),
                ContextRecall(),
            ],
            llm=ragas_llm,
            embeddings=ragas_emb,
        )
        df = result.to_pandas()
        return _extract_ragas_means(df, abstention_rate)
    except Exception as exc:
        logger.exception("RAGAS evaluation failed: %s", exc)
        return GenerationEvalResult(
            unanswerable_abstention_rate=abstention_rate,
            evaluator_backend="error",
            notes=f"RAGAS evaluation failed: {exc}",
        )


def _extract_ragas_means(df: Any, abstention_rate: float | None) -> GenerationEvalResult:
    def _col_mean(candidates: tuple[str, ...]) -> float | None:
        for col in candidates:
            if col in df.columns:
                series = df[col].dropna()
                if len(series) > 0:
                    return float(series.mean())
        return None

    return GenerationEvalResult(
        faithfulness=_col_mean(("faithfulness",)),
        answer_relevancy=_col_mean(("answer_relevancy", "response_relevancy")),
        context_precision=_col_mean(("context_precision",)),
        context_recall=_col_mean(("context_recall",)),
        unanswerable_abstention_rate=abstention_rate,
        evaluator_backend="ragas",
        notes="Evaluated with RAGAS.",
    )
