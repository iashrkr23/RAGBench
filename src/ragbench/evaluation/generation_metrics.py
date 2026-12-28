"""Generation evaluation via RAGAS 0.4+ plus abstention and hallucination evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
    "insufficient retrieval evidence",
    "cannot be determined from the provided",
)

_PARTIAL_CAVEAT_PHRASES: tuple[str, ...] = (
    "not specified",
    "does not specify",
    "does not state",
    "not documented",
    "not mentioned",
    "not included",
    "not reported",
    "not disclosed",
    "no mention",
    "not stated",
    "however,",
    "missing from",
)


@dataclass
class AbstentionMetrics:
    """Abstention precision/recall, false answer rate, and hallucination rate."""

    total_evaluated: int = 0
    unanswerable_count: int = 0
    partially_answerable_count: int = 0
    answerable_count: int = 0
    abstention_tp: int = 0
    abstention_fp: int = 0
    abstention_fn: int = 0
    abstention_precision: float | None = None
    abstention_recall: float | None = None
    false_answer_rate: float | None = None
    false_abstention_rate: float | None = None
    partial_acknowledgment_rate: float | None = None
    hallucination_rate: float | None = None
    hallucination_method: str = "not_evaluated"

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return asdict(self)


@dataclass
class GenerationEvalResult:
    """RAGAS generation metrics paired with abstention and hallucination telemetry."""

    faithfulness: float | None = None
    answer_relevancy: float | None = None
    context_precision: float | None = None
    context_recall: float | None = None
    answer_correctness: float | None = None
    unanswerable_abstention_rate: float | None = None
    abstention_precision: float | None = None
    abstention_recall: float | None = None
    false_answer_rate: float | None = None
    hallucination_rate: float | None = None
    partial_acknowledgment_rate: float | None = None
    sample_count: int = 0
    evaluator_backend: str = "not_run"
    notes: str = ""
    per_sample_scores: list[dict[str, float | None]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-friendly dictionary."""
        return asdict(self)


def is_abstention(answer: str) -> bool:
    """Return True if an answer explicitly refuses/abstains due to missing context."""
    lower = answer.lower().strip()
    return any(phrase in lower for phrase in _ABSTENTION_PHRASES)


def acknowledges_partial_gap(answer: str) -> bool:
    """Return True if an answer flags missing sub-parts of a partially answerable query."""
    lower = answer.lower().strip()
    return is_abstention(answer) or any(phrase in lower for phrase in _PARTIAL_CAVEAT_PHRASES)


def compute_abstention_rate(unanswerable_answers: list[str]) -> float | None:
    """Compute fraction of unanswerable queries where the system properly abstained."""
    if not unanswerable_answers:
        return None
    abstained = sum(1 for ans in unanswerable_answers if is_abstention(ans))
    return abstained / float(len(unanswerable_answers))


def evaluate_abstention_and_hallucination(
    records: list[dict[str, Any]],
    faithfulness_threshold: float = 0.5,
) -> tuple[AbstentionMetrics, list[dict[str, Any]]]:
    """Compute abstention precision, recall, false answer rate, and hallucination rate.

    Each record dict should contain:
    - ``category``: question category
    - ``generated_answer``: str
    - ``retrieved_contexts``: list[str] (optional)
    - ``faithfulness``: float | None (optional, from RAGAS)
    """
    if not records:
        return AbstentionMetrics(), []

    unans_total = 0
    part_total = 0
    ans_total = 0
    tp = 0
    fp = 0
    fn = 0
    partial_ack = 0
    hallucinated_count = 0
    scored_non_abstain = 0
    has_ragas_faithfulness = any(r.get("faithfulness") is not None for r in records)

    annotated: list[dict[str, Any]] = []
    for rec in records:
        cat = str(rec.get("category", ""))
        answer = str(rec.get("generated_answer", ""))
        abstained = is_abstention(answer)
        partial_ok = acknowledges_partial_gap(answer)
        faith = rec.get("faithfulness")

        false_answer = False
        false_abstention = False
        hallucinated = False

        if cat == "unanswerable":
            unans_total += 1
            if abstained:
                tp += 1
            else:
                fn += 1
                false_answer = True
                hallucinated = True
                hallucinated_count += 1
                scored_non_abstain += 1
        elif cat == "partially_answerable":
            part_total += 1
            if partial_ok:
                partial_ack += 1
            if not abstained:
                scored_non_abstain += 1
                if faith is not None and float(faith) < faithfulness_threshold:
                    hallucinated = True
                    hallucinated_count += 1
                elif not has_ragas_faithfulness and not partial_ok:
                    # Answered a partially_answerable question without acknowledging missing facts
                    hallucinated = True
                    hallucinated_count += 1
        else:
            ans_total += 1
            if abstained:
                fp += 1
                false_abstention = True
            else:
                scored_non_abstain += 1
                if faith is not None and float(faith) < faithfulness_threshold:
                    hallucinated = True
                    hallucinated_count += 1

        annotated.append(
            {
                **rec,
                "abstained": abstained,
                "partial_acknowledged": partial_ok if cat == "partially_answerable" else None,
                "false_answer": false_answer,
                "false_abstention": false_abstention,
                "hallucinated": hallucinated,
            }
        )

    precision = (tp / float(tp + fp)) if (tp + fp) > 0 else None
    recall = (tp / float(unans_total)) if unans_total > 0 else None
    false_ans_rate = (fn / float(unans_total)) if unans_total > 0 else None
    false_abs_rate = (fp / float(ans_total)) if ans_total > 0 else None
    partial_rate = (partial_ack / float(part_total)) if part_total > 0 else None

    if has_ragas_faithfulness:
        method = f"ragas_faithfulness_below_{faithfulness_threshold}_or_unanswerable_false_answer"
        hall_rate = (
            hallucinated_count / float(len(records))
            if len(records) > 0
            else None
        )
    else:
        method = "unanswerable_false_answer_and_unacknowledged_partial_heuristic"
        denom = unans_total + part_total
        hall_rate = (hallucinated_count / float(denom)) if denom > 0 else None

    return (
        AbstentionMetrics(
            total_evaluated=len(records),
            unanswerable_count=unans_total,
            partially_answerable_count=part_total,
            answerable_count=ans_total,
            abstention_tp=tp,
            abstention_fp=fp,
            abstention_fn=fn,
            abstention_precision=precision,
            abstention_recall=recall,
            false_answer_rate=false_ans_rate,
            false_abstention_rate=false_abs_rate,
            partial_acknowledgment_rate=partial_rate,
            hallucination_rate=hall_rate,
            hallucination_method=method,
        ),
        annotated,
    )


def _score_ragas_collections(
    samples: list[dict[str, Any]],
    api_key: str,
    llm_model: str,
    embedding_model: str,
) -> list[dict[str, float | None]]:
    """Score samples with RAGAS 0.4+ collections metrics including AnswerCorrectness."""
    from google import genai
    from ragas.embeddings import HuggingFaceEmbeddings as RagasHFEmbeddings
    from ragas.llms import llm_factory
    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    client = genai.Client(api_key=api_key)
    ragas_llm = llm_factory(llm_model, provider="google", client=client)
    ragas_emb = RagasHFEmbeddings(model=embedding_model)

    m_faith = Faithfulness(llm=ragas_llm)
    m_rel = AnswerRelevancy(llm=ragas_llm, embeddings=ragas_emb)
    m_cp = ContextPrecision(llm=ragas_llm)
    m_cr = ContextRecall(llm=ragas_llm)
    m_corr = AnswerCorrectness(llm=ragas_llm, embeddings=ragas_emb)

    per_sample: list[dict[str, float | None]] = []
    for sample in samples:
        q = str(sample["user_input"])
        ans = str(sample["response"])
        ctxs = [str(c) for c in sample["retrieved_contexts"]]
        ref = str(sample["reference"])

        row: dict[str, float | None] = {}
        for name, fn, kwargs in (
            ("faithfulness", m_faith.score, {"user_input": q, "response": ans, "retrieved_contexts": ctxs}),
            ("answer_relevancy", m_rel.score, {"user_input": q, "response": ans}),
            ("context_precision", m_cp.score, {"user_input": q, "reference": ref, "retrieved_contexts": ctxs}),
            ("context_recall", m_cr.score, {"user_input": q, "retrieved_contexts": ctxs, "reference": ref}),
            ("answer_correctness", m_corr.score, {"user_input": q, "response": ans, "reference": ref}),
        ):
            try:
                res = fn(**kwargs)
                val = getattr(res, "value", res)
                row[name] = float(val) if val is not None else None
            except Exception as exc:
                logger.warning("RAGAS metric '%s' failed on sample: %s", name, exc)
                row[name] = None
        per_sample.append(row)
    return per_sample


def evaluate_generation_with_ragas(
    samples: list[dict[str, Any]],
    unanswerable_answers: list[str],
    api_key: str | None,
    llm_model: str = "gemini-2.5-flash",
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    scorer_fn: Any | None = None,
) -> GenerationEvalResult:
    """Evaluate Faithfulness, Answer Relevancy, Context Precision, Context Recall, and Answer Correctness.

    Never fabricates scores: if no API key is configured (and no test scorer_fn is injected),
    returns None for RAGAS metrics with evaluator_backend='skipped_no_api_key'.
    """
    abstention_rate = compute_abstention_rate(unanswerable_answers)

    if scorer_fn is None and (not api_key or not api_key.strip()):
        return GenerationEvalResult(
            unanswerable_abstention_rate=abstention_rate,
            sample_count=len(samples),
            evaluator_backend="skipped_no_api_key",
            notes="GEMINI_API_KEY not configured; RAGAS LLM evaluation skipped.",
        )

    if not samples:
        return GenerationEvalResult(
            unanswerable_abstention_rate=abstention_rate,
            sample_count=0,
            evaluator_backend="skipped_no_samples",
            notes="No answerable generated samples provided for RAGAS evaluation.",
        )

    try:
        if scorer_fn is not None:
            per_sample = scorer_fn(samples)
            backend = "ragas_injected"
        else:
            per_sample = _score_ragas_collections(
                samples=samples,
                api_key=api_key or "",
                llm_model=llm_model,
                embedding_model=embedding_model,
            )
            backend = "ragas"
    except Exception as exc:
        logger.exception("RAGAS evaluation failed: %s", exc)
        return GenerationEvalResult(
            unanswerable_abstention_rate=abstention_rate,
            sample_count=len(samples),
            evaluator_backend="error",
            notes=f"RAGAS evaluation failed: {exc}",
        )

    def _mean(key: str) -> float | None:
        vals = [float(row[key]) for row in per_sample if row.get(key) is not None]
        return (sum(vals) / float(len(vals))) if vals else None

    return GenerationEvalResult(
        faithfulness=_mean("faithfulness"),
        answer_relevancy=_mean("answer_relevancy"),
        context_precision=_mean("context_precision"),
        context_recall=_mean("context_recall"),
        answer_correctness=_mean("answer_correctness"),
        unanswerable_abstention_rate=abstention_rate,
        sample_count=len(samples),
        evaluator_backend=backend,
        notes=f"Evaluated {len(samples)} samples with {backend}.",
        per_sample_scores=per_sample,
    )
