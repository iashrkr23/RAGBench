"""Unit and integration tests for HyDE, Multi-Query, and Contextual Retrieval."""

from __future__ import annotations

import numpy as np

from ragbench.core.config import AppConfig
from ragbench.core.models import Chunk, Document, DocumentPage, RetrievedChunk
from ragbench.evaluation import EvidenceReference, chunk_matches_evidence
from ragbench.generation import GeminiGenerator
from ragbench.pipeline import PipelineSettings, RAGPipeline
from ragbench.retrieval import (
    ContextualChunkEnricher,
    HyDERetriever,
    MultiQueryRetriever,
    fuse_ranked_lists,
)
from ragbench.vectorstore import ChromaVectorStore


class _KeywordVectorEmbedder:
    _DIM_KEYWORDS = (
        ("rpo", "recovery", "point", "backup", "snapshot", "minute", "hour"),
        ("err-409-dim", "dimension", "mismatch"),
        ("err-409-snapshot", "concurrent", "export"),
        ("gdpr", "erasure", "72", "article"),
    )

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        rows = []
        for text in texts:
            lower = text.lower()
            vec = np.asarray(
                [float(sum(1 for kw in kws if kw in lower)) + 0.05 for kws in self._DIM_KEYWORDS],
                dtype=np.float32,
            )
            norm = float(np.linalg.norm(vec))
            rows.append(vec / norm if norm > 0 else vec)
        return np.vstack(rows)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed_texts([query])[0]


def _sample_docs() -> list[Document]:
    return [
        Document(
            doc_id="d_dr",
            filename="07_backup_and_disaster_recovery.md",
            file_type="md",
            source_path="07_backup_and_disaster_recovery.md",
            content_hash="h_dr",
            pages=[
                DocumentPage(
                    doc_id="d_dr",
                    filename="07_backup_and_disaster_recovery.md",
                    file_type="md",
                    page_number=1,
                    text=(
                        "# Backup and Disaster Recovery\n\n"
                        "Platinum DR Add-On achieves Recovery Point Objective (RPO) under 30 seconds.\n\n"
                        "ERR-409-SNAPSHOT occurs on concurrent snapshot export conflict."
                    ),
                    metadata={"section": "Backup"},
                )
            ],
            metadata={"title": "Backup and Disaster Recovery Guide"},
        ),
        Document(
            doc_id="d_sec",
            filename="04_security_and_compliance.txt",
            file_type="txt",
            source_path="04_security_and_compliance.txt",
            content_hash="h_sec",
            pages=[
                DocumentPage(
                    doc_id="d_sec",
                    filename="04_security_and_compliance.txt",
                    file_type="txt",
                    page_number=1,
                    text="Formal GDPR Article 17 erasure requests are completed within 72 hours.",
                )
            ],
            metadata={"title": "Security Policy"},
        ),
    ]


def test_hyde_retriever_expands_acronyms_offline() -> None:
    embedder = _KeywordVectorEmbedder()
    store = ChromaVectorStore(collection_name="test_hyde", in_memory=True)
    chunk = Chunk(
        chunk_id="c1",
        doc_id="d_dr",
        filename="07_backup_and_disaster_recovery.md",
        page_number=1,
        chunk_index=0,
        text="Platinum DR achieves Recovery Point Objective under 30 seconds.",
        char_start=0,
        char_end=60,
        strategy="fixed",
    )
    chunk2 = Chunk(
        chunk_id="c2",
        doc_id="d_sec",
        filename="04_security_and_compliance.txt",
        page_number=1,
        chunk_index=0,
        text="GDPR erasure completes within 72 hours.",
        char_start=0,
        char_end=39,
        strategy="fixed",
    )
    store.add_chunks([chunk, chunk2], embedder.embed_texts([chunk.text, chunk2.text]))

    hyde = HyDERetriever(embedder=embedder, vector_store=store, use_llm=False)
    passage, mode = hyde.generate_hypothetical_document("What is the RPO?")
    assert mode == "offline_template"
    assert "recovery point objective" in passage.lower()

    hits = hyde.retrieve("What is the RPO?", top_k=2)
    assert hits[0].chunk.chunk_id == "c1"
    assert hits[0].retriever == "hyde_offline_template"


def test_multi_query_retriever_splits_and_fuses() -> None:
    class _StubBackend:
        def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
            if "rpo" in query.lower():
                c = Chunk("c_rpo", "d1", "f1.md", 1, 0, "RPO is 30 seconds.", 0, 18, "fixed")
                return [RetrievedChunk(c, 0.9, 1, "stub")]
            c = Chunk("c_gdpr", "d2", "f2.txt", 1, 0, "GDPR takes 72 hours.", 0, 20, "fixed")
            return [RetrievedChunk(c, 0.85, 1, "stub")]

    mq = MultiQueryRetriever(base_retriever=_StubBackend(), num_queries=3, use_llm=False)
    sub_qs = mq.generate_queries("Compare Platinum RPO and GDPR erasure SLA")
    assert len(sub_qs) >= 2

    hits = mq.retrieve("Compare Platinum RPO and GDPR erasure SLA", top_k=2)
    ids = {h.chunk.chunk_id for h in hits}
    assert ids == {"c_rpo", "c_gdpr"}
    assert hits[0].retriever == "multi_query_rrf"


def test_fuse_ranked_lists_combines_multiple_lists() -> None:
    c1 = Chunk("c1", "d1", "f.txt", 1, 0, "alpha", 0, 5, "fixed")
    c2 = Chunk("c2", "d1", "f.txt", 1, 1, "beta", 6, 10, "fixed")
    l1 = [RetrievedChunk(c1, 0.9, 1, "a"), RetrievedChunk(c2, 0.7, 2, "a")]
    l2 = [RetrievedChunk(c2, 0.95, 1, "b")]
    fused = fuse_ranked_lists([l1, l2], top_k=2)
    assert len(fused) == 2
    assert fused[0].component_scores["query_hits"] >= 1.0


def test_contextual_chunk_enricher_preserves_evidence_match() -> None:
    docs = _sample_docs()
    raw_chunk = Chunk(
        chunk_id="c1",
        doc_id="d_dr",
        filename="07_backup_and_disaster_recovery.md",
        page_number=1,
        chunk_index=0,
        text="ERR-409-SNAPSHOT occurs on concurrent snapshot export conflict.",
        char_start=0,
        char_end=63,
        strategy="fixed",
        metadata={"section": "Backup"},
    )
    enricher = ContextualChunkEnricher()
    enriched = enricher.enrich_chunks([raw_chunk], documents=docs)

    assert len(enriched) == 1
    assert enriched[0].text.startswith("[Context:")
    assert "Backup and Disaster Recovery Guide" in enriched[0].text
    assert enriched[0].metadata["contextualized"] is True
    assert chunk_matches_evidence(
        enriched[0],
        EvidenceReference("07_backup_and_disaster_recovery.md", "ERR-409-SNAPSHOT", 1),
    )


def test_pipeline_supports_hyde_multi_query_and_contextual_flags() -> None:
    docs = _sample_docs()
    cfg = AppConfig()
    settings = PipelineSettings.from_app_config(
        "hybrid",
        cfg,
        chunk_size=200,
        chunk_overlap=20,
        top_k=2,
        candidate_k=4,
        use_hyde=True,
        use_multi_query=True,
        use_contextual_chunks=True,
    )
    pipeline = RAGPipeline(
        settings=settings,
        app_config=cfg,
        embedder=_KeywordVectorEmbedder(),
        generator=GeminiGenerator(api_key=None),
        in_memory_store=True,
    )
    pipeline.index_documents(docs)
    resp = pipeline.query("Compare RPO and GDPR erasure")
    assert resp.retrieved_chunks
    assert resp.metadata["use_hyde"] is True
    assert resp.metadata["use_multi_query"] is True
    assert resp.metadata["use_contextual_chunks"] is True
