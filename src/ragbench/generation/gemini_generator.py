"""LLM answer generation using the Google Gemini API with citation grounding."""

from __future__ import annotations

import time
from dataclasses import dataclass

from ragbench.core.config import GenerationConfig
from ragbench.core.logging_config import get_logger
from ragbench.core.models import Citation, RetrievedChunk

logger = get_logger(__name__)

# Transparent USD per-1M-token pricing estimates for telemetry reporting.
# Updated for standard Gemini API tiers; 0.0 for unknown models.
GEMINI_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-1.5-flash": (0.075, 0.30),
    "gemini-1.5-pro": (1.25, 5.00),
}

SYSTEM_PROMPT = (
    "You are a precise, evidence-grounded technical assistant for RAGBench. "
    "Answer the user's question using ONLY the provided context excerpts. "
    "Cite supporting sources inline using the bracket format [filename p.page_number] "
    "(e.g., [rag_architecture.md p.1]). "
    "If the provided context does not contain enough information to answer the question, "
    "state clearly: 'I cannot answer this based on the provided documents.' "
    "Do not fabricate facts, numbers, dates, or citations."
)


@dataclass
class GenerationResult:
    """Output from an LLM generation call with token and cost accounting."""

    answer: str
    citations: list[Citation]
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    estimated_cost_usd: float
    latency_ms: float
    model_name: str
    generation_mode: str  # "gemini" or "extractive_offline"


def estimate_cost_usd(
    model_name: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    """Estimate API cost in USD from token counts and known model pricing."""
    normalized = model_name.lower().strip()
    rates = GEMINI_PRICING_PER_1M.get(normalized)
    if rates is None:
        for prefix, prefix_rates in GEMINI_PRICING_PER_1M.items():
            if normalized.startswith(prefix):
                rates = prefix_rates
                break
    if rates is None:
        return 0.0
    in_rate, out_rate = rates
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0


def build_citations(retrieved_chunks: list[RetrievedChunk]) -> list[Citation]:
    """Construct Citation objects from retrieved chunks."""
    citations: list[Citation] = []
    for item in retrieved_chunks:
        excerpt = item.chunk.text.strip()
        if len(excerpt) > 220:
            excerpt = excerpt[:217].rstrip() + "..."
        citations.append(
            Citation(
                chunk_id=item.chunk.chunk_id,
                doc_id=item.chunk.doc_id,
                filename=item.chunk.filename,
                page_number=item.chunk.page_number,
                excerpt=excerpt,
                score=float(item.score),
            )
        )
    return citations


def format_context_prompt(query: str, retrieved_chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with provenance headers into a grounded prompt."""
    if not retrieved_chunks:
        return (
            f"Question: {query}\n\n"
            "Context: No context documents were retrieved.\n\n"
            "Answer:"
        )

    sections: list[str] = []
    for idx, item in enumerate(retrieved_chunks, start=1):
        c = item.chunk
        section_tag = f" | section={c.metadata['section']}" if c.metadata.get("section") else ""
        sections.append(
            f"[Source {idx}: {c.filename} p.{c.page_number}{section_tag} | score={item.score:.4f}]\n"
            f"{c.text}"
        )
    context_block = "\n\n---\n\n".join(sections)
    return (
        f"Context Excerpts:\n\n{context_block}\n\n"
        f"Question: {query}\n\n"
        "Provide a concise, accurate answer grounded strictly in the context excerpts above, "
        "including inline citations like [filename p.page_number]."
    )


class GeminiGenerator:
    """Generates citation-grounded answers via Gemini API (with explicit offline mode)."""

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str = "gemini-2.5-flash",
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
    ) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self._client = None

    @classmethod
    def from_config(cls, config: GenerationConfig) -> GeminiGenerator:
        """Construct from GenerationConfig."""
        return cls(
            api_key=config.api_key,
            model_name=config.model_name,
            temperature=config.temperature,
            max_output_tokens=config.max_output_tokens,
        )

    @property
    def has_api_key(self) -> bool:
        """Return True when a live Gemini API credential is configured."""
        return bool(self.api_key and self.api_key.strip())

    def _get_client(self):
        if not self.has_api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. Set it in .env or environment variables."
            )
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def generate(
        self,
        query: str,
        retrieved_chunks: list[RetrievedChunk],
        allow_offline_fallback: bool = True,
    ) -> GenerationResult:
        """Generate an answer grounded in retrieved_chunks."""
        citations = build_citations(retrieved_chunks)
        prompt = format_context_prompt(query, retrieved_chunks)

        if not self.has_api_key:
            if not allow_offline_fallback:
                raise RuntimeError("GEMINI_API_KEY is missing and offline fallback is disabled.")
            return self._offline_extractive_response(
                retrieved_chunks=retrieved_chunks,
                citations=citations,
                prompt=prompt,
            )

        from google.genai import types

        t0 = time.perf_counter()
        client = self._get_client()
        response = client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=self.temperature,
                max_output_tokens=self.max_output_tokens,
            ),
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        answer_text = (getattr(response, "text", None) or "").strip()
        if not answer_text:
            answer_text = "I cannot answer this based on the provided documents."

        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        completion_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        total_tokens = int(
            getattr(usage, "total_token_count", 0) or (prompt_tokens + completion_tokens)
        )
        cost = estimate_cost_usd(self.model_name, prompt_tokens, completion_tokens)

        return GenerationResult(
            answer=answer_text,
            citations=citations,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost,
            latency_ms=latency_ms,
            model_name=self.model_name,
            generation_mode="gemini",
        )

    def _offline_extractive_response(
        self,
        retrieved_chunks: list[RetrievedChunk],
        citations: list[Citation],
        prompt: str,
    ) -> GenerationResult:
        """Deterministic extractive summary when GEMINI_API_KEY is absent."""
        t0 = time.perf_counter()
        if not retrieved_chunks:
            answer = (
                "No GEMINI_API_KEY configured (offline retrieval-only mode). "
                "No relevant context chunks were retrieved."
            )
        else:
            top = retrieved_chunks[0]
            snippet = top.chunk.text.strip()
            if len(snippet) > 360:
                snippet = snippet[:357].rstrip() + "..."
            answer = (
                f"[Offline Extractive Mode — set GEMINI_API_KEY for LLM synthesis]\n\n"
                f"{snippet} [{top.chunk.filename} p.{top.chunk.page_number}]"
            )
        latency_ms = (time.perf_counter() - t0) * 1000.0
        # Approximate token count by whitespace/chars for offline telemetry only
        approx_prompt = max(1, len(prompt) // 4)
        approx_comp = max(1, len(answer) // 4)
        return GenerationResult(
            answer=answer,
            citations=citations,
            prompt_tokens=approx_prompt,
            completion_tokens=approx_comp,
            total_tokens=approx_prompt + approx_comp,
            estimated_cost_usd=0.0,
            latency_ms=latency_ms,
            model_name="offline-extractive",
            generation_mode="extractive_offline",
        )
