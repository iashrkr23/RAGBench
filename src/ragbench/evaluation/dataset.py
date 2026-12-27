"""Benchmark dataset schema and loader with strict validation."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

VALID_CATEGORIES: frozenset[str] = frozenset(
    {
        "direct_factual",
        "semantic_paraphrase",
        "multi_document",
        "numerical_date",
        "partially_answerable",
        "ambiguous",
        "unanswerable",
    }
)

VALID_DIFFICULTIES: frozenset[str] = frozenset({"easy", "medium", "hard"})


@dataclass(frozen=True)
class EvidenceReference:
    """Chunk-agnostic ground-truth source reference for fair cross-chunker evaluation."""

    filename: str
    evidence: str
    page_number: int | None = None


@dataclass
class BenchmarkQuestion:
    """Single manually verifiable evaluation question with ground-truth provenance."""

    question_id: str
    category: str
    question: str
    expected_answer: str
    relevant_sources: list[EvidenceReference] = field(default_factory=list)
    difficulty: str = "medium"
    hard_negative_trap: str = ""

    @property
    def is_answerable(self) -> bool:
        """Return True if the question has verifiable ground-truth corpus evidence."""
        return self.category != "unanswerable" and len(self.relevant_sources) > 0


@dataclass
class BenchmarkDataset:
    """Versioned collection of ground-truth questions for reproducible experiments."""

    dataset_name: str
    dataset_version: str
    description: str
    questions: list[BenchmarkQuestion]

    @property
    def answerable_questions(self) -> list[BenchmarkQuestion]:
        """Return only answerable questions with ground-truth references."""
        return [q for q in self.questions if q.is_answerable]

    @property
    def unanswerable_questions(self) -> list[BenchmarkQuestion]:
        """Return questions whose answers are absent from the corpus."""
        return [q for q in self.questions if not q.is_answerable]

    def category_counts(self) -> dict[str, int]:
        """Return question counts per category."""
        counts: dict[str, int] = {}
        for q in self.questions:
            counts[q.category] = counts.get(q.category, 0) + 1
        return counts


def load_benchmark_dataset(path: Path | str) -> BenchmarkDataset:
    """Load and validate a JSON benchmark dataset file."""
    dataset_path = Path(path)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Benchmark dataset not found: {dataset_path}")

    raw: dict[str, Any] = json.loads(dataset_path.read_text(encoding="utf-8"))
    raw_questions = raw.get("questions", [])
    if not raw_questions:
        raise ValueError(f"Benchmark dataset '{dataset_path}' contains no questions.")

    seen_ids: set[str] = set()
    questions: list[BenchmarkQuestion] = []
    for item in raw_questions:
        qid = str(item["question_id"]).strip()
        if not qid or qid in seen_ids:
            raise ValueError(f"Invalid or duplicate question_id: '{qid}'.")
        seen_ids.add(qid)

        category = str(item["category"]).strip()
        if category not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid category '{category}' on {qid}. Must be one of {sorted(VALID_CATEGORIES)}."
            )

        refs = [
            EvidenceReference(
                filename=str(ref["filename"]).strip(),
                evidence=str(ref["evidence"]).strip(),
                page_number=(
                    int(ref["page_number"])
                    if ref.get("page_number") is not None
                    else None
                ),
            )
            for ref in item.get("relevant_sources", [])
        ]

        if category != "unanswerable" and not refs:
            raise ValueError(f"Answerable question '{qid}' must define relevant_sources.")
        if category == "unanswerable" and refs:
            raise ValueError(
                f"Unanswerable question '{qid}' must not define relevant_sources."
            )

        difficulty = str(item.get("difficulty", "medium")).strip().lower()
        if difficulty not in VALID_DIFFICULTIES:
            raise ValueError(
                f"Invalid difficulty '{difficulty}' on {qid}. Must be one of {sorted(VALID_DIFFICULTIES)}."
            )

        questions.append(
            BenchmarkQuestion(
                question_id=qid,
                category=category,
                question=str(item["question"]).strip(),
                expected_answer=str(item["expected_answer"]).strip(),
                relevant_sources=refs,
                difficulty=difficulty,
                hard_negative_trap=str(item.get("hard_negative_trap", "")).strip(),
            )
        )

    return BenchmarkDataset(
        dataset_name=str(raw.get("dataset_name", dataset_path.stem)),
        dataset_version=str(raw.get("dataset_version", "1.0.0")),
        description=str(raw.get("description", "")),
        questions=questions,
    )
