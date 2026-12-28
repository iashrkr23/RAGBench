"""Modular BEIR external benchmark loader and isolated retrieval evaluator."""

from __future__ import annotations

import json
import math
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ragbench.core.config import AppConfig
from ragbench.core.logging_config import get_logger
from ragbench.core.models import Document, DocumentPage, RetrievedChunk
from ragbench.evaluation.statistics import compute_latency_percentiles
from ragbench.pipeline import STRATEGY_LABELS, PipelineSettings, RAGPipeline, StrategyName

logger = get_logger(__name__)

BEIR_BASE_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets"


@dataclass
class BeirQuery:
    """Single BEIR query with graded corpus document relevance map."""

    query_id: str
    text: str
    qrels: dict[str, int]  # beir_doc_id -> relevance grade (>0 is relevant)


@dataclass
class BeirDataset:
    """Parsed BEIR benchmark dataset kept separate from custom RAGBench datasets."""

    dataset_name: str
    split: str
    corpus_size: int
    queries: list[BeirQuery]


@dataclass
class BeirEvaluationResult:
    """External BEIR retrieval benchmark result saved under benchmarks/results/external/."""

    run_id: str
    timestamp_utc: str
    benchmark_source: str  # "beir_external"
    dataset_name: str
    split: str
    strategy: str
    strategy_label: str
    corpus_doc_count: int
    query_count: int
    metrics: dict[str, float]
    operational_metrics: dict[str, Any]
    per_query_results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BeirEvaluationResult:
        """Reconstruct from parsed JSON dictionary."""
        known = set(cls.__dataclass_fields__.keys())
        return cls(**{k: v for k, v in data.items() if k in known})

    def save_json(self, output_dir: Path | str) -> Path:
        """Persist external BEIR result inside output_dir."""
        target = Path(output_dir)
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"{self.run_id}.json"
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        logger.info("Saved external BEIR result to '%s'", path)
        return path


def download_beir_dataset(dataset_name: str, target_root: Path | str) -> Path:
    """Download and safely extract a standard BEIR dataset archive (e.g. 'scifact')."""
    name = dataset_name.strip().lower()
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError(f"Invalid BEIR dataset name: '{dataset_name}'.")

    root = Path(target_root)
    root.mkdir(parents=True, exist_ok=True)
    dataset_dir = root / name
    if (dataset_dir / "corpus.jsonl").exists():
        return dataset_dir

    zip_path = root / f"{name}.zip"
    url = f"{BEIR_BASE_URL}/{name}.zip"
    logger.info("Downloading BEIR dataset '%s' from %s", name, url)
    import requests

    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with zip_path.open("wb") as handle:
            for chunk in resp.iter_content(chunk_size=8192):
                if chunk:
                    handle.write(chunk)

    with zipfile.ZipFile(zip_path, "r") as zf:
        root_resolved = root.resolve()
        for member in zf.infolist():
            dest = (root / member.filename).resolve()
            if not str(dest).startswith(str(root_resolved)):
                raise ValueError(f"Unsafe zip member path in BEIR archive: {member.filename}")
        zf.extractall(root)
    zip_path.unlink(missing_ok=True)
    return dataset_dir


def _read_qrels_tsv(qrels_path: Path) -> dict[str, dict[str, int]]:
    if not qrels_path.exists():
        raise FileNotFoundError(f"BEIR qrels file not found: {qrels_path}")
    qrels: dict[str, dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8") as handle:
        for line_idx, raw_line in enumerate(handle):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            if len(parts) < 3:
                continue
            qid, doc_id, score_str = parts[0], parts[1], parts[2]
            if line_idx == 0 and score_str.lower() in {"score", "rel", "relevance"}:
                continue
            score = int(float(score_str))
            if score > 0:
                qrels.setdefault(qid, {})[doc_id] = score
    return qrels


def load_beir_dataset(
    dataset_dir: Path | str,
    split: str = "test",
    max_queries: int | None = None,
    max_corpus_docs: int | None = None,
) -> tuple[list[Document], BeirDataset]:
    """Load a BEIR directory (corpus.jsonl, queries.jsonl, qrels/<split>.tsv) into Documents."""
    root = Path(dataset_dir)
    corpus_path = root / "corpus.jsonl"
    queries_path = root / "queries.jsonl"
    qrels_path = root / "qrels" / f"{split}.tsv"

    for required in (corpus_path, queries_path, qrels_path):
        if not required.exists():
            raise FileNotFoundError(f"Missing required BEIR file: {required}")

    qrels_map = _read_qrels_tsv(qrels_path)

    queries: list[BeirQuery] = []
    with queries_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            if not raw_line.strip():
                continue
            obj = json.loads(raw_line)
            qid = str(obj["_id"])
            if qid not in qrels_map:
                continue
            queries.append(
                BeirQuery(
                    query_id=qid,
                    text=str(obj["text"]).strip(),
                    qrels=qrels_map[qid],
                )
            )
            if max_queries is not None and len(queries) >= max_queries:
                break

    if not queries:
        raise ValueError(f"No queries with positive qrels found in {root} (split={split}).")

    # Preserve all relevant docs for selected queries when subsampling corpus
    required_doc_ids = {did for q in queries for did in q.qrels}
    selected_rows: dict[str, dict[str, Any]] = {}
    distractor_rows: list[dict[str, Any]] = []

    with corpus_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            if not raw_line.strip():
                continue
            obj = json.loads(raw_line)
            did = str(obj["_id"])
            if did in required_doc_ids:
                selected_rows[did] = obj
            elif max_corpus_docs is None or len(selected_rows) + len(distractor_rows) < max_corpus_docs:
                distractor_rows.append(obj)

    ordered_rows = list(selected_rows.values())
    if max_corpus_docs is None:
        ordered_rows.extend(distractor_rows)
    else:
        remaining = max(0, max_corpus_docs - len(ordered_rows))
        ordered_rows.extend(distractor_rows[:remaining])

    documents: list[Document] = []
    for row in ordered_rows:
        did = str(row["_id"])
        title = str(row.get("title", "")).strip()
        body = str(row.get("text", "")).strip()
        full_text = f"{title}\n\n{body}".strip() if title else body
        if not full_text:
            continue
        documents.append(
            Document(
                doc_id=did,
                filename=f"{did}.txt",
                file_type="txt",
                source_path=str(corpus_path),
                content_hash=did,
                pages=[
                    DocumentPage(
                        doc_id=did,
                        filename=f"{did}.txt",
                        file_type="txt",
                        page_number=1,
                        text=full_text,
                        metadata={"beir_doc_id": did, "title": title},
                    )
                ],
                metadata={"beir_doc_id": did, "title": title},
            )
        )

    beir_ds = BeirDataset(
        dataset_name=root.name,
        split=split,
        corpus_size=len(documents),
        queries=queries,
    )
    return documents, beir_ds


def deduplicate_doc_ids(retrieved: list[RetrievedChunk]) -> list[str]:
    """Extract ordered unique document IDs from retrieved chunks."""
    seen: set[str] = set()
    ordered: list[str] = []
    for item in retrieved:
        did = str(item.chunk.metadata.get("beir_doc_id") or item.chunk.doc_id)
        if did not in seen:
            seen.add(did)
            ordered.append(did)
    return ordered


def evaluate_beir_ranking(
    ranked_doc_ids: list[str],
    qrels: dict[str, int],
    k_values: tuple[int, ...] = (1, 5, 10),
) -> dict[str, float]:
    """Compute standard graded NDCG@K, Recall@K, Precision@K, and MRR@10 for BEIR."""
    if not qrels:
        return {}

    metrics: dict[str, float] = {}
    mrr_10 = 0.0
    for rank_idx, did in enumerate(ranked_doc_ids[:10], start=1):
        if qrels.get(did, 0) > 0:
            mrr_10 = 1.0 / rank_idx
            break
    metrics["mrr@10"] = mrr_10

    num_rel = sum(1 for grade in qrels.values() if grade > 0)
    ideal_grades = sorted((g for g in qrels.values() if g > 0), reverse=True)

    for k in sorted(set(k_values)):
        top_docs = ranked_doc_ids[:k]
        hits = sum(1 for did in top_docs if qrels.get(did, 0) > 0)
        dcg = sum(
            ((2 ** qrels[did] - 1) / math.log2(rank_idx + 1))
            for rank_idx, did in enumerate(top_docs, start=1)
            if qrels.get(did, 0) > 0
        )
        idcg = sum(
            ((2 ** grade - 1) / math.log2(rank_idx + 1))
            for rank_idx, grade in enumerate(ideal_grades[:k], start=1)
        )
        metrics[f"precision@{k}"] = hits / float(k)
        metrics[f"recall@{k}"] = hits / float(num_rel) if num_rel > 0 else 0.0
        metrics[f"ndcg@{k}"] = (dcg / idcg) if idcg > 0 else 0.0

    return metrics


def load_external_beir_results(external_dir: Path | str) -> list[BeirEvaluationResult]:
    """Load persisted external BEIR results from benchmarks/results/external/."""
    directory = Path(external_dir)
    if not directory.exists():
        return []
    results: list[BeirEvaluationResult] = []
    for path in sorted(directory.glob("beir_*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if raw.get("benchmark_source") == "beir_external":
                results.append(BeirEvaluationResult.from_dict(raw))
        except Exception as exc:
            logger.warning("Skipping unreadable BEIR result '%s': %s", path, exc)
    results.sort(key=lambda r: r.timestamp_utc, reverse=True)
    return results


def beir_summary_dataframe(results: list[BeirEvaluationResult]) -> pd.DataFrame:
    """Create comparison DataFrame across BEIR evaluation runs."""
    rows: list[dict[str, Any]] = []
    for r in results:
        m = r.metrics
        om = r.operational_metrics
        rows.append(
            {
                "run_id": r.run_id,
                "dataset_name": r.dataset_name,
                "split": r.split,
                "strategy": r.strategy,
                "strategy_label": r.strategy_label,
                "corpus_docs": r.corpus_doc_count,
                "queries": r.query_count,
                "ndcg@5": m.get("ndcg@5"),
                "ndcg@10": m.get("ndcg@10"),
                "recall@5": m.get("recall@5"),
                "recall@10": m.get("recall@10"),
                "mrr@10": m.get("mrr@10"),
                "p50_ms": om.get("p50_total_latency_ms"),
                "p95_ms": om.get("p95_total_latency_ms"),
            }
        )
    return pd.DataFrame(rows)


class BeirBenchmarkRunner:
    """Runs RAGBench retrieval strategies on external BEIR benchmarks."""

    def __init__(
        self,
        app_config: AppConfig,
        embedder: Any | None = None,
        reranker: Any | None = None,
        in_memory_store: bool = True,
    ) -> None:
        self.app_config = app_config
        self.embedder = embedder
        self.reranker = reranker
        self.in_memory_store = in_memory_store

    def run(
        self,
        strategy: StrategyName,
        documents: list[Document],
        beir_dataset: BeirDataset,
        k_values: tuple[int, ...] = (1, 5, 10),
        settings_overrides: dict[str, Any] | None = None,
        output_dir: Path | str | None = None,
    ) -> BeirEvaluationResult:
        """Index BEIR corpus and evaluate retrieval quality separately from custom corpus runs."""
        overrides = settings_overrides or {}
        top_k_needed = max(max(k_values), int(overrides.get("top_k", 10)))
        settings = PipelineSettings.from_app_config(
            strategy,
            self.app_config,
            top_k=top_k_needed,
            rerank_top_k=top_k_needed,
            candidate_k=max(top_k_needed * 2, int(overrides.get("candidate_k", 20))),
            **{
                k: v
                for k, v in overrides.items()
                if k not in {"top_k", "rerank_top_k", "candidate_k"}
            },
        )
        pipeline = RAGPipeline(
            settings=settings,
            app_config=self.app_config,
            embedder=self.embedder,
            reranker=self.reranker,
            in_memory_store=self.in_memory_store,
        )
        index_stats = pipeline.index_documents(documents, reset=True)

        per_query: list[dict[str, Any]] = []
        latencies: list[float] = []
        metric_rows: list[dict[str, float]] = []

        # Fetch extra chunks so chunk->doc deduplication still yields >= max(k_values) unique docs
        chunk_fetch_k = top_k_needed * 3
        for q in beir_dataset.queries:
            resp = pipeline.query(q.text, top_k=chunk_fetch_k, generate=False)
            latencies.append(resp.total_latency_ms)
            ranked_docs = deduplicate_doc_ids(resp.retrieved_chunks)
            qm = evaluate_beir_ranking(ranked_docs, q.qrels, k_values=k_values)
            metric_rows.append(qm)
            per_query.append(
                {
                    "query_id": q.query_id,
                    "query": q.text,
                    "top_retrieved_doc_ids": ranked_docs[: max(k_values)],
                    "metrics": qm,
                    "latency_ms": resp.total_latency_ms,
                }
            )

        agg: dict[str, float] = {}
        if metric_rows:
            for key in metric_rows[0]:
                agg[key] = sum(r[key] for r in metric_rows) / float(len(metric_rows))

        perc = compute_latency_percentiles(latencies)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"beir_{beir_dataset.dataset_name}_{strategy}_{timestamp}_{uuid.uuid4().hex[:6]}"
        result = BeirEvaluationResult(
            run_id=run_id,
            timestamp_utc=timestamp,
            benchmark_source="beir_external",
            dataset_name=beir_dataset.dataset_name,
            split=beir_dataset.split,
            strategy=strategy,
            strategy_label=STRATEGY_LABELS[strategy],
            corpus_doc_count=len(documents),
            query_count=len(beir_dataset.queries),
            metrics=agg,
            operational_metrics={
                "indexing_latency_ms": index_stats.indexing_latency_ms,
                "chunk_count": index_stats.chunk_count,
                "mean_total_latency_ms": perc.mean_ms,
                "p50_total_latency_ms": perc.p50_ms,
                "p95_total_latency_ms": perc.p95_ms,
                "p99_total_latency_ms": perc.p99_ms,
            },
            per_query_results=per_query,
        )
        if output_dir is not None:
            result.save_json(output_dir)
        return result
