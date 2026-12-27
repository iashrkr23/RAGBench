"""Adaptive retrieval router selecting strategies from observable query characteristics."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

_EXACT_CODE_RE = re.compile(
    r"(?:ERR-[A-Z0-9-]+|INC-\d{4}-\d+|SEC-POL-[\d.]+|MCP-[A-Z]+-\d{4}-\d+|"
    r"DEP-\d{4}-\d+|/v[23]/[a-z0-9/_-]+|helios_[a-z0-9_]+|--[a-z0-9-]+|"
    r"[a-z]+_[a-z0-9_]+\(\))",
    flags=re.IGNORECASE,
)
_COMPARATIVE_RE = re.compile(
    r"\b(?:compare|contrast|versus|vs\.?|difference between|interact|relate|both)\b",
    flags=re.IGNORECASE,
)
_CONCEPTUAL_RE = re.compile(
    r"^(?:how|why|when is|can an|does|were any|explain)\b",
    flags=re.IGNORECASE,
)


@dataclass(frozen=True)
class RoutingDecision:
    """Explainable routing choice emitted by AdaptiveQueryRouter."""

    query_type: str
    selected_strategy: str  # "baseline", "semantic", "hybrid", "hybrid_rerank"
    use_multi_query: bool
    use_hyde: bool
    dense_weight: float
    bm25_weight: float
    candidate_k: int
    reason: str
    matched_features: list[str]

    def to_dict(self) -> dict[str, Any]:
        """Serialize routing decision to a JSON-friendly dictionary."""
        return asdict(self)


class AdaptiveQueryRouter:
    """Deterministic rule-based query classifier routing queries to optimal RAG paths.

    Balances retrieval precision and CPU reranking latency by reserving expensive
    multi-query expansion and Cross-Encoder reranking for paraphrased, conceptual,
    and multi-document/comparative queries while sending exact identifier lookups
    and concise factual queries through fast Hybrid RRF.
    """

    def __init__(
        self,
        default_candidate_k: int = 20,
        enable_hyde_on_conceptual: bool = False,
        latency_sensitive: bool = False,
    ) -> None:
        self.default_candidate_k = default_candidate_k
        self.enable_hyde_on_conceptual = enable_hyde_on_conceptual
        self.latency_sensitive = latency_sensitive

    def route(self, query: str) -> RoutingDecision:
        """Analyze query text and return a structured RoutingDecision."""
        text = query.strip()
        lower = text.lower()
        words = re.findall(r"\S+", text)
        word_count = len(words)

        exact_matches = _EXACT_CODE_RE.findall(text)
        has_exact_code = len(exact_matches) > 0
        is_comparative = bool(_COMPARATIVE_RE.search(text))
        is_multi_clause = " and " in lower and word_count >= 12
        is_conceptual = bool(_CONCEPTUAL_RE.search(lower))
        has_multiple_codes = len(set(m.lower() for m in exact_matches)) >= 2

        features: list[str] = []
        if has_exact_code:
            features.append(f"exact_identifiers({len(exact_matches)})")
        if is_comparative:
            features.append("comparative_language")
        if is_multi_clause:
            features.append("multi_clause")
        if is_conceptual:
            features.append("conceptual_phrasing")
        features.append(f"word_count={word_count}")

        # 1. Multi-hop / comparative / multi-code queries benefit from multi-query + rerank
        if is_comparative or is_multi_clause or has_multiple_codes:
            return RoutingDecision(
                query_type="multi_hop_complex",
                selected_strategy="hybrid" if self.latency_sensitive else "hybrid_rerank",
                use_multi_query=True,
                use_hyde=False,
                dense_weight=0.5,
                bm25_weight=0.5,
                candidate_k=max(self.default_candidate_k, 25),
                reason="Comparative or multi-clause query routed to Multi-Query + Hybrid Rerank.",
                matched_features=features,
            )

        # 2. Single exact identifier/code lookup: lexical+dense RRF is fast and accurate
        if has_exact_code and word_count <= 16:
            return RoutingDecision(
                query_type="exact_identifier_lookup",
                selected_strategy="hybrid",
                use_multi_query=False,
                use_hyde=False,
                dense_weight=0.35,
                bm25_weight=0.65,
                candidate_k=self.default_candidate_k,
                reason="Exact error/ID/symbol token detected; routed to BM25-weighted Hybrid RRF.",
                matched_features=features,
            )

        # 3. Conceptual / paraphrased queries benefit most from Cross-Encoder reranking (+ optional HyDE)
        if is_conceptual or word_count > 13:
            return RoutingDecision(
                query_type="semantic_conceptual",
                selected_strategy="hybrid" if self.latency_sensitive else "hybrid_rerank",
                use_multi_query=False,
                use_hyde=self.enable_hyde_on_conceptual,
                dense_weight=0.6,
                bm25_weight=0.4,
                candidate_k=self.default_candidate_k,
                reason="Conceptual/paraphrased query routed to Hybrid + Cross-Encoder Rerank.",
                matched_features=features,
            )

        # 4. Short direct factual query
        return RoutingDecision(
            query_type="short_factual",
            selected_strategy="hybrid",
            use_multi_query=False,
            use_hyde=False,
            dense_weight=0.5,
            bm25_weight=0.5,
            candidate_k=self.default_candidate_k,
            reason="Concise factual query routed to fast Hybrid RRF.",
            matched_features=features,
        )
