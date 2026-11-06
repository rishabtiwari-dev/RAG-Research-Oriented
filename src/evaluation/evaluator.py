"""Benchmark runner and concrete evaluators for the RAG framework.

Provides:
- ``CustomMetricsEvaluator``: runs all metrics from ``metrics.py`` with no
  external dependencies.
- ``evaluate_pipeline()``: the main entry point that loads a dataset, runs
  the full pipeline for every question, computes metrics, and writes the
  three output files (JSON, CSV, Markdown summary).

Output files
------------
- ``evaluation_results.json``  — full per-question predictions + aggregate metrics
- ``evaluation_results.csv``   — per-question tabular view
- ``benchmark_summary.md``     — human-readable Markdown report

Design note: ``evaluate_pipeline`` accepts an already-built ``RAGPipeline``
instance so the caller decides how the pipeline was configured.  The function
never re-indexes the vector store — it assumes documents are already indexed.
This mirrors real research workflows where you index once, then sweep over
query sets.
"""

import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from src.evaluation.base import BaseEvaluator
from src.evaluation.dataset import BenchmarkDataset, BenchmarkRow
from src.evaluation.metrics import compute_all_metrics
from src.evaluation.ragas import RAGAS_AVAILABLE, RAGASEvaluator
from src.generation.base import RAGResponse
from src.pipeline import RAGPipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Concrete evaluator — custom metrics, zero external deps
# ---------------------------------------------------------------------------


class CustomMetricsEvaluator(BaseEvaluator):
    """Evaluator that runs the full custom metrics suite from ``metrics.py``.

    No LLM judge required — all metrics are computed from string overlap,
    cosine similarity (if pre-computed), and response metadata.
    """

    def __init__(self, k: Optional[int] = None) -> None:
        self.k = k

    @property
    def name(self) -> str:
        return "CustomMetricsEvaluator"

    def evaluate(
        self,
        responses: List[RAGResponse],
        dataset: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Computes all custom metrics and returns a flat results dict."""
        rows = [BenchmarkRow(**r) if isinstance(r, dict) else r for r in dataset]

        # Estimate total benchmark time from response latencies
        total_time = sum(r.latency for r in responses)

        return compute_all_metrics(responses, rows, total_time, k=self.k)


# ---------------------------------------------------------------------------
# Prediction storage
# ---------------------------------------------------------------------------


def _build_prediction_record(
    response: RAGResponse,
    row: BenchmarkRow,
    row_idx: int,
) -> Dict[str, Any]:
    """Merges a RAGResponse with its benchmark row into a flat serialisable dict."""
    return {
        "row_index": row_idx,
        "question": response.query,
        "ground_truth": row.ground_truth,
        "generated_answer": response.answer,
        "model": response.model,
        "latency_s": round(response.latency, 4),
        "retrieval_time_s": response.metadata.get("retrieval_time_s"),
        "generation_time_s": response.metadata.get("generation_time_s"),
        "num_sources": len(response.sources),
        "top_source_score": (
            response.sources[0].metadata.get("retrieval_score")
            if response.sources else None
        ),
        "sources": [
            {
                "filename": s.metadata.get("filename"),
                "page_number": s.metadata.get("page_number"),
                "chunk_id": s.metadata.get("chunk_id"),
                "score": s.metadata.get("retrieval_score"),
                "snippet": s.page_content[:200],
            }
            for s in response.sources
        ],
    }


# ---------------------------------------------------------------------------
# Output writers
# ---------------------------------------------------------------------------


def _write_json(data: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False, default=str)
    logger.info("[Evaluator] JSON results written to %s", path)


def _write_csv(predictions: List[Dict[str, Any]], path: Path) -> None:
    if not predictions:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(predictions[0].keys())
    # Flatten sources for CSV (omit nested list)
    flat_preds = [{k: v for k, v in p.items() if k != "sources"} for p in predictions]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=[f for f in fieldnames if f != "sources"])
        writer.writeheader()
        writer.writerows(flat_preds)
    logger.info("[Evaluator] CSV results written to %s", path)


def _write_markdown_summary(
    metrics: Dict[str, Any],
    ragas_metrics: Optional[Dict[str, Any]],
    pipeline_info: Dict[str, Any],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    lines = [
        "# RAG Pipeline Benchmark Summary",
        "",
        f"**Generated at:** {ts}  ",
        f"**Questions evaluated:** {metrics.get('num_questions', 'N/A')}  ",
        f"**Retrieval K:** {metrics.get('retrieval_k', 'N/A')}  ",
        "",
        "---",
        "",
        "## Pipeline Configuration",
        "",
        "| Parameter | Value |",
        "|---|---|",
    ]
    for k, v in pipeline_info.items():
        lines.append(f"| {k} | {v} |")

    lines += [
        "",
        "---",
        "",
        "## Retrieval Quality Metrics",
        "",
        "| Metric | Score |",
        "|---|---|",
        f"| Precision@K | {metrics.get('precision_at_k', 'N/A')} |",
        f"| Recall@K | {metrics.get('recall_at_k', 'N/A')} |",
        f"| MRR | {metrics.get('mrr', 'N/A')} |",
        f"| nDCG@K | {metrics.get('ndcg_at_k', 'N/A')} |",
        f"| Context Precision | {metrics.get('context_precision', 'N/A')} |",
        f"| Context Recall | {metrics.get('context_recall', 'N/A')} |",
        "",
        "---",
        "",
        "## Answer Quality Metrics",
        "",
        "| Metric | Score |",
        "|---|---|",
        f"| Token Overlap F1 | {metrics.get('token_overlap_f1', 'N/A')} |",
        "",
        "---",
        "",
        "## Operational Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Avg Retrieval Time (s) | {metrics.get('avg_retrieval_time_s', 'N/A')} |",
        f"| Avg Generation Time (s) | {metrics.get('avg_generation_time_s', 'N/A')} |",
        f"| Avg Similarity Score | {metrics.get('avg_similarity_score', 'N/A')} |",
        f"| Pipeline Throughput (q/s) | {metrics.get('pipeline_throughput_qps', 'N/A')} |",
    ]

    if ragas_metrics:
        lines += [
            "",
            "---",
            "",
            "## RAGAS Metrics",
            "",
            "| Metric | Score |",
            "|---|---|",
        ]
        for mk, mv in ragas_metrics.items():
            lines.append(f"| {mk} | {mv} |")

    lines += ["", "---", "", "_Generated by RAG Research Framework_"]

    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    logger.info("[Evaluator] Markdown summary written to %s", output_path)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def evaluate_pipeline(
    pipeline: RAGPipeline,
    dataset: Union[BenchmarkDataset, str, Path],
    output_dir: Union[str, Path] = "data/evaluation",
    top_k: Optional[int] = None,
    use_ragas: bool = False,
    offline_mode: bool = False,
) -> Dict[str, Any]:
    """Loads dataset, runs the pipeline for every question, computes and saves metrics.

    Args:
        pipeline:     An already-configured ``RAGPipeline`` with documents indexed.
        dataset:      A ``BenchmarkDataset``, or path to a .csv/.json/.jsonl file.
        output_dir:   Directory where results files will be written.
        top_k:        Override retrieval top-k for this evaluation run.
        use_ragas:    If True, also runs RAGAS metrics (requires RAGAS installed).
        offline_mode: If True, skips live LLM generation and uses answer="[offline]".

    Returns:
        Dict containing ``metrics``, ``predictions``, and ``output_paths``.
    """
    output_dir = Path(output_dir)

    # 1. Load dataset
    if isinstance(dataset, (str, Path)):
        dataset = BenchmarkDataset.load(dataset)
    rows: List[BenchmarkRow] = list(dataset)
    logger.info("[evaluate_pipeline] Starting evaluation on %d question(s).", len(rows))

    # 2. Run pipeline for every question
    predictions: List[Dict[str, Any]] = []
    responses: List[RAGResponse] = []
    run_start = time.perf_counter()

    for i, row in enumerate(rows):
        logger.info("[evaluate_pipeline] Q%d/%d: '%s'", i + 1, len(rows), row.question[:60])
        try:
            if offline_mode:
                # Offline: still retrieve but skip generation
                retrieved = pipeline.retriever.retrieve(row.question, k=top_k)
                response = RAGResponse(
                    answer="[offline mode — generation skipped]",
                    sources=retrieved,
                    query=row.question,
                    latency=0.0,
                    model="offline",
                    metadata={
                        "retrieval_time_s": 0.0,
                        "generation_time_s": 0.0,
                        "offline_mode": True,
                    },
                )
            else:
                response = pipeline.query(row.question, top_k=top_k)
        except Exception as exc:  # noqa: BLE001
            logger.error("[evaluate_pipeline] Q%d failed: %s", i + 1, exc)
            response = RAGResponse(
                answer=f"[ERROR: {exc}]",
                sources=[],
                query=row.question,
                latency=0.0,
                model="error",
                metadata={"error": str(exc)},
            )

        responses.append(response)
        predictions.append(_build_prediction_record(response, row, i))

    total_time = time.perf_counter() - run_start

    # 3. Compute custom metrics
    evaluator = CustomMetricsEvaluator(k=top_k)
    metrics = evaluator.evaluate(responses, [r.__dict__ for r in rows])
    metrics["total_benchmark_time_s"] = round(total_time, 4)

    # 4. Optional RAGAS metrics
    ragas_metrics: Optional[Dict[str, Any]] = None
    if use_ragas:
        if RAGAS_AVAILABLE:
            try:
                ragas_eval = RAGASEvaluator()
                ragas_metrics = ragas_eval.evaluate(responses, [r.__dict__ for r in rows])
                metrics.update(ragas_metrics)
            except Exception as exc:  # noqa: BLE001
                logger.warning("[evaluate_pipeline] RAGAS evaluation failed: %s", exc)
        else:
            logger.warning("[evaluate_pipeline] use_ragas=True but RAGAS not installed. Skipping.")

    # 5. Build pipeline info for report
    cfg = pipeline.config
    pipeline_info = {
        "Embedding model": cfg.embeddings.model_name,
        "Chunking strategy": cfg.chunking.strategy,
        "Chunk size": cfg.chunking.chunk_size,
        "Chunk overlap": cfg.chunking.chunk_overlap,
        "Vector store": cfg.vector_store.provider,
        "Retrieval strategy": cfg.retrieval.strategy,
        "Score threshold": cfg.retrieval.score_threshold,
        "LLM model": cfg.generation.model_name,
        "Offline mode": offline_mode,
    }

    # 6. Write output files
    full_output = {"metrics": metrics, "pipeline": pipeline_info, "predictions": predictions}
    json_path = output_dir / "evaluation_results.json"
    csv_path = output_dir / "evaluation_results.csv"
    md_path = output_dir / "benchmark_summary.md"

    _write_json(full_output, json_path)
    _write_csv(predictions, csv_path)
    _write_markdown_summary(metrics, ragas_metrics, pipeline_info, md_path)

    logger.info(
        "[evaluate_pipeline] Done. %d questions in %.3fs. "
        "Results in %s",
        len(rows), total_time, output_dir,
    )

    return {
        "metrics": metrics,
        "predictions": predictions,
        "output_paths": {
            "json": str(json_path),
            "csv": str(csv_path),
            "markdown": str(md_path),
        },
    }
