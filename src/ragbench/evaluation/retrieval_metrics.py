"""Deterministic information-retrieval evaluation metrics (Precision@K, Recall@K, MRR, NDCG)."""

from __future__ import annotations

import math
import re
from typing import Iterable

from ragbench.core.models import Chunk, RetrievedChunk
from ragbench.evaluation.dataset import EvidenceReference

_WHITESPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _normalize_text(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text.lower()).strip()


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


def chunk_matches_evidence(chunk: Chunk, evidence: EvidenceReference) -> bool:
    """Determine whether a retrieved chunk's original content contains the evidence span.

    Always inspects ``chunk.metadata["raw_text"]`` when present (e.g. for contextualized
    chunks) so synthetic context headers never inflate evidence-matching recall.
    """
    if chunk.filename != evidence.filename:
        return False
    if evidence.page_number is not None and chunk.page_number != evidence.page_number:
        return False

    raw_text = str(chunk.metadata.get("raw_text", chunk.text))
    norm_chunk = _normalize_text(raw_text)
    norm_ev = _normalize_text(evidence.evidence)
    if not norm_ev:
        return False
    if norm_ev in norm_chunk:
        return True

    # Fallback for minor punctuation/hyphenation formatting differences across extractors
    ev_tokens = _tokenize(norm_ev)
    if len(ev_tokens) >= 4:
        chunk_tokens = _tokenize(norm_chunk)
        overlap_ratio = len(ev_tokens & chunk_tokens) / len(ev_tokens)
        return overlap_ratio >= 0.85
    return False


def evaluate_retrieval_for_query(
    retrieved: list[RetrievedChunk],
    relevant_sources: list[EvidenceReference],
    k_values: Iterable[int] = (1, 3, 5),
) -> dict[str, float]:
    """Compute Precision@K, Recall@K, MRR, and NDCG@K for a single answerable query."""
    if not relevant_sources:
        return {}

    sorted_ks = sorted(set(k_values))
    metrics: dict[str, float] = {}

    # Track which evidence indices each retrieved chunk satisfies
    chunk_matched_indices: list[set[int]] = []
    for item in retrieved:
        matched = {
            ev_idx
            for ev_idx, ev in enumerate(relevant_sources)
            if chunk_matches_evidence(item.chunk, ev)
        }
        chunk_matched_indices.append(matched)

    # MRR across the full retrieved list
    mrr = 0.0
    for rank_idx, matched in enumerate(chunk_matched_indices, start=1):
        if matched:
            mrr = 1.0 / rank_idx
            break
    metrics["mrr"] = mrr

    num_relevant = len(relevant_sources)
    for k in sorted_ks:
        top_matches = chunk_matched_indices[:k]
        relevant_chunks_in_top_k = sum(1 for m in top_matches if m)
        covered_evidence: set[int] = set()
        dcg = 0.0

        for rank_idx, matched in enumerate(top_matches, start=1):
            # Gain is 1.0 when chunk introduces at least one newly covered evidence unit
            newly_covered = matched - covered_evidence
            if newly_covered:
                dcg += 1.0 / math.log2(rank_idx + 1)
                covered_evidence.update(newly_covered)

        ideal_hits = min(k, num_relevant)
        idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_hits + 1))

        metrics[f"precision@{k}"] = relevant_chunks_in_top_k / float(k)
        metrics[f"recall@{k}"] = len(covered_evidence) / float(num_relevant)
        metrics[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 0.0

    return metrics


def aggregate_retrieval_metrics(per_query_metrics: list[dict[str, float]]) -> dict[str, float]:
    """Compute unweighted macro-average across all evaluated answerable queries."""
    valid = [m for m in per_query_metrics if m]
    if not valid:
        return {}
    keys = list(valid[0].keys())
    return {
        key: sum(item[key] for item in valid) / float(len(valid))
        for key in keys
    }
