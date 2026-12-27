"""Advanced modular retrieval techniques: HyDE, Multi-Query, and Contextual Retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from ragbench.core.logging_config import get_logger
from ragbench.core.models import Chunk, Document, RetrievedChunk
from ragbench.vectorstore.chroma_store import ChromaVectorStore

logger = get_logger(__name__)

_ACRONYM_EXPANSIONS: dict[str, str] = {
    "rpo": "recovery point objective backup data loss",
    "rto": "recovery time objective failover duration",
    "sla": "service level agreement monthly uptime credit",
    "qpm": "queries per minute rate limit burst",
    "wal": "write-ahead log replication",
    "pq8": "product quantization memory compression",
    "sq8": "scalar quantization 8-bit memory",
    "bq": "binary quantization v4.0",
    "kms": "key management service rotation",
    "gdpr": "article 17 erasure deletion compliance",
    "rbac": "role-based access control viewer indexer admin auditor",
    "mttr": "mean time to recovery incident",
    "hnsw": "hierarchical navigable small world graph index",
    "rrf": "reciprocal rank fusion",
}

_SPLIT_CLAUSES_RE = re.compile(
    r"\s+(?:and|versus|vs\.?|compared to|compared with)\s+|,\s+",
    flags=re.IGNORECASE,
)
_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "many",
        "much",
        "of",
        "on",
        "or",
        "per",
        "should",
        "that",
        "the",
        "their",
        "there",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "with",
        "would",
    }
)


class RetrieverBackend(Protocol):
    """Protocol for any single-query retriever returning RetrievedChunks."""

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve ranked chunks for a query."""


def fuse_ranked_lists(
    ranked_lists: list[list[RetrievedChunk]],
    rrf_k: int = 60,
    top_k: int = 5,
    retriever_name: str = "multi_query_rrf",
) -> list[RetrievedChunk]:
    """Fuse an arbitrary number of ranked chunk lists via Reciprocal Rank Fusion."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    appearances: dict[str, int] = {}
    exemplars: dict[str, RetrievedChunk] = {}

    for hit_list in ranked_lists:
        for item in hit_list:
            cid = item.chunk.chunk_id
            scores[cid] = scores.get(cid, 0.0) + (1.0 / (rrf_k + item.rank))
            best_rank[cid] = min(best_rank.get(cid, item.rank), item.rank)
            appearances[cid] = appearances.get(cid, 0) + 1
            if cid not in exemplars:
                exemplars[cid] = item

    ordered = sorted(
        scores.keys(),
        key=lambda cid: (-scores[cid], best_rank[cid], -appearances[cid]),
    )

    fused: list[RetrievedChunk] = []
    for rank_idx, cid in enumerate(ordered[:top_k], start=1):
        base = exemplars[cid]
        comp = dict(base.component_scores)
        comp["multi_rrf"] = scores[cid]
        comp["query_hits"] = float(appearances[cid])
        fused.append(
            RetrievedChunk(
                chunk=base.chunk,
                score=scores[cid],
                rank=rank_idx,
                retriever=retriever_name,
                component_scores=comp,
            )
        )
    return fused


class HyDERetriever:
    """Hypothetical Document Embeddings (HyDE) retriever.

    Uses Gemini to synthesize a hypothetical passage when an API key is available and
    `use_llm=True`; otherwise generates a deterministic domain-expanded pseudo-passage
    so offline experiments remain reproducible and zero-cost.
    """

    def __init__(
        self,
        embedder: Any,
        vector_store: ChromaVectorStore,
        generator: Any | None = None,
        blend_query_weight: float = 0.35,
        use_llm: bool = False,
    ) -> None:
        if not 0.0 <= blend_query_weight <= 1.0:
            raise ValueError("blend_query_weight must be between 0.0 and 1.0.")
        self.embedder = embedder
        self.vector_store = vector_store
        self.generator = generator
        self.blend_query_weight = blend_query_weight
        self.use_llm = use_llm

    def generate_hypothetical_document(self, query: str) -> tuple[str, str]:
        """Return (hypothetical_passage, mode) where mode is 'gemini' or 'offline_template'."""
        if self.use_llm and self.generator is not None and getattr(self.generator, "has_api_key", False):
            try:
                from google.genai import types

                client = self.generator._get_client()
                prompt = (
                    "Write a concise, factual 2-sentence technical documentation excerpt "
                    f"that directly answers the following question:\n\nQuestion: {query}\n\nExcerpt:"
                )
                resp = client.models.generate_content(
                    model=self.generator.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=160),
                )
                text = (getattr(resp, "text", None) or "").strip()
                if text:
                    return text, "gemini"
            except Exception as exc:
                logger.warning("Gemini HyDE fallback to offline template: %s", exc)

        # Deterministic offline pseudo-document synthesis with domain acronym expansion
        tokens = re.findall(r"[A-Za-z0-9_.\-/]+", query)
        expansions: list[str] = []
        for tok in tokens:
            low = tok.lower().strip(".,?!")
            if low in _ACRONYM_EXPANSIONS:
                expansions.append(_ACRONYM_EXPANSIONS[low])
        keywords = [t for t in tokens if t.lower().strip(".,?!") not in _STOPWORDS]
        expansion_clause = f" Related concepts: {'; '.join(expansions)}." if expansions else ""
        passage = (
            f"Technical specification addressing: {query.strip()} "
            f"Key terms: {', '.join(keywords[:10])}.{expansion_clause}"
        )
        return passage, "offline_template"

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Embed blended query + hypothetical passage and search vector store."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        hyde_doc, mode = self.generate_hypothetical_document(query)
        q_vec = self.embedder.embed_query(query)
        h_vec = self.embedder.embed_texts([hyde_doc])[0]

        blended = (
            self.blend_query_weight * q_vec + (1.0 - self.blend_query_weight) * h_vec
        )
        norm = float(np.linalg.norm(blended))
        if norm > 0:
            blended = blended / norm

        hits = self.vector_store.query(query_embedding=blended, top_k=top_k)
        for item in hits:
            item.retriever = f"hyde_{mode}"
            item.component_scores["hyde_blend_weight"] = self.blend_query_weight
        return hits


class MultiQueryRetriever:
    """Expands a query into multiple complementary sub-queries and fuses via RRF."""

    def __init__(
        self,
        base_retriever: RetrieverBackend,
        generator: Any | None = None,
        num_queries: int = 3,
        rrf_k: int = 60,
        use_llm: bool = False,
    ) -> None:
        if num_queries <= 0:
            raise ValueError("num_queries must be positive.")
        self.base_retriever = base_retriever
        self.generator = generator
        self.num_queries = num_queries
        self.rrf_k = rrf_k
        self.use_llm = use_llm

    def generate_queries(self, query: str) -> list[str]:
        """Generate up to num_queries distinct sub-queries (always including original)."""
        cleaned = query.strip()
        if not cleaned:
            return []

        if self.use_llm and self.generator is not None and getattr(self.generator, "has_api_key", False):
            try:
                from google.genai import types

                client = self.generator._get_client()
                prompt = (
                    f"Rewrite the search query below into {max(1, self.num_queries - 1)} "
                    "distinct, concise search queries (one per line) to improve document recall:\n\n"
                    f"Query: {cleaned}"
                )
                resp = client.models.generate_content(
                    model=self.generator.model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=150),
                )
                text = (getattr(resp, "text", None) or "").strip()
                lines = [ln.strip("-*0123456789. ").strip() for ln in text.splitlines() if ln.strip()]
                candidates = [cleaned] + [ln for ln in lines if ln and ln.lower() != cleaned.lower()]
                if len(candidates) > 1:
                    return candidates[: self.num_queries]
            except Exception as exc:
                logger.warning("Gemini Multi-Query fallback to deterministic splitter: %s", exc)

        # Deterministic offline decomposition + keyword/acronym reformulation
        variants: list[str] = [cleaned]
        clauses = [c.strip(" ?.") for c in _SPLIT_CLAUSES_RE.split(cleaned) if len(c.strip()) >= 8]
        for clause in clauses:
            if clause.lower() != cleaned.lower() and clause not in variants:
                variants.append(clause)

        # Keyword + acronym-expanded query
        tokens = re.findall(r"[A-Za-z0-9_.\-/]+", cleaned)
        keywords = [t for t in tokens if t.lower().strip(".,?!") not in _STOPWORDS]
        expanded_terms = []
        for t in keywords:
            low = t.lower().strip(".,?!")
            expanded_terms.append(t)
            if low in _ACRONYM_EXPANSIONS:
                expanded_terms.append(_ACRONYM_EXPANSIONS[low])
        keyword_query = " ".join(expanded_terms).strip()
        if keyword_query and keyword_query.lower() != cleaned.lower():
            variants.append(keyword_query)

        return variants[: self.num_queries]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        per_query_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Execute base_retriever across generated sub-queries and fuse via RRF."""
        if not query.strip():
            raise ValueError("Query cannot be empty.")
        sub_queries = self.generate_queries(query)
        fetch_k = max(top_k, per_query_k or (top_k * 2))
        ranked_lists = [self.base_retriever.retrieve(sq, top_k=fetch_k) for sq in sub_queries]
        return fuse_ranked_lists(
            ranked_lists=ranked_lists,
            rrf_k=self.rrf_k,
            top_k=top_k,
            retriever_name="multi_query_rrf",
        )


@dataclass
class ContextualChunkEnricher:
    """Prepends document and structural provenance context to chunks before indexing.

    Preserves the verbatim original chunk text inside the contextualized chunk so
    ground-truth evidence span matching and citation excerpts remain exact.
    """

    include_doc_lead: bool = True
    max_lead_chars: int = 160

    def enrich_chunks(
        self,
        chunks: list[Chunk],
        documents: list[Document] | None = None,
    ) -> list[Chunk]:
        """Return new Chunk objects enriched with structural & document context headers."""
        doc_map = {d.doc_id: d for d in (documents or [])}
        enriched: list[Chunk] = []

        for chunk in chunks:
            doc = doc_map.get(chunk.doc_id)
            title = ""
            lead = ""
            if doc is not None:
                title = str(doc.metadata.get("title", "")).strip()
                if self.include_doc_lead and doc.pages:
                    first_line = doc.pages[0].text.splitlines()[0].strip("# ").strip()
                    lead = first_line[: self.max_lead_chars]

            section = str(chunk.metadata.get("section", "")).strip()
            header_parts = [f"file={chunk.filename}", f"page={chunk.page_number}"]
            if title:
                header_parts.append(f"title={title}")
            if section and section != title:
                header_parts.append(f"section={section}")
            if lead and lead not in {title, section}:
                header_parts.append(f"lead={lead}")

            context_header = "[Context: " + " | ".join(header_parts) + "]"
            raw_text = chunk.metadata.get("raw_text", chunk.text)
            contextual_text = f"{context_header}\n{raw_text}"

            new_meta = dict(chunk.metadata)
            new_meta["raw_text"] = raw_text
            new_meta["contextualized"] = True
            enriched.append(
                Chunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    filename=chunk.filename,
                    page_number=chunk.page_number,
                    chunk_index=chunk.chunk_index,
                    text=contextual_text,
                    char_start=chunk.char_start,
                    char_end=chunk.char_end,
                    strategy=f"{chunk.strategy}_contextual",
                    metadata=new_meta,
                )
            )
        return enriched
