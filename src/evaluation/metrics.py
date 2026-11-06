"""Custom evaluation metrics for the RAG pipeline.

All metrics operate on ``RAGResponse`` objects and plain benchmark rows so
they work regardless of whether a live LLM call was made.

Metric catalogue
----------------
Retrieval quality:
  - precision_at_k      : fraction of retrieved chunks that are relevant
  - recall_at_k         : fraction of relevant passages that were retrieved
  - mrr                 : mean reciprocal rank of first relevant chunk
  - ndcg_at_k           : normalised discounted cumulative gain

Answer quality (string-overlap proxies — no LLM judge needed):
  - token_overlap_f1    : F1 over token bags of answer vs. ground truth
  - answer_relevancy    : cosine similarity between answer and question embeddings
                          (requires an embedder; falls back to token overlap)

Context quality:
  - context_precision   : fraction of context chunks that appear in reference
  - context_recall      : fraction of reference passages found in context

Operational / latency:
  - avg_retrieval_time  : mean retrieval latency across all responses
  - avg_generation_time : mean generation latency across all responses
  - avg_similarity_score: mean top-1 similarity score across responses
  - pipeline_throughput : questions answered per second

Design note: every public function takes a *single response + row* pair and
returns a float so the evaluator can aggregate them independently. This keeps
the functions small and unit-testable.
"""

import math
import re
from typing import Any, Dict, List, Optional, Set

from src.evaluation.dataset import BenchmarkRow
from src.generation.base import RAGResponse


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tokenise(text: str) -> Set[str]:
    """Simple whitespace + punctuation tokeniser for string-overlap metrics."""
    return set(re.findall(r"\b\w+\b", text.lower()))


def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    return numerator / denominator if denominator != 0 else default


# ---------------------------------------------------------------------------
# Retrieval quality
# ---------------------------------------------------------------------------

def precision_at_k(response: RAGResponse, row: BenchmarkRow, k: Optional[int] = None) -> float:
    """Fraction of the top-k retrieved chunks whose text overlaps a reference passage.

    A retrieved chunk is counted as 'relevant' if it shares ≥1 token with any
    reference context passage.  This is a simple lexical proxy; a semantic
    version would use embedding similarity.

    Args:
        response:   The pipeline response containing retrieved sources.
        row:        Benchmark row with optional reference_context.
        k:          Number of top chunks to consider. Defaults to all retrieved.

    Returns:
        float in [0, 1].
    """
    if not row.reference_context:
        return 0.0
    ref_tokens: Set[str] = set()
    for ref in row.reference_context:
        ref_tokens |= _tokenise(ref)

    sources = response.sources[:k] if k else response.sources
    if not sources:
        return 0.0
    hits = sum(1 for s in sources if _tokenise(s.page_content) & ref_tokens)
    return _safe_div(hits, len(sources))


def recall_at_k(response: RAGResponse, row: BenchmarkRow, k: Optional[int] = None) -> float:
    """Fraction of reference passages that are covered by the retrieved chunks.

    Args:
        response:   Pipeline response.
        row:        Benchmark row with reference_context.
        k:          Top-k limit.

    Returns:
        float in [0, 1].
    """
    if not row.reference_context:
        return 0.0
    sources = response.sources[:k] if k else response.sources
    retrieved_tokens: Set[str] = set()
    for s in sources:
        retrieved_tokens |= _tokenise(s.page_content)

    hits = sum(
        1 for ref in row.reference_context
        if _tokenise(ref) & retrieved_tokens
    )
    return _safe_div(hits, len(row.reference_context))


def mrr(response: RAGResponse, row: BenchmarkRow) -> float:
    """Mean Reciprocal Rank of the first relevant chunk.

    Returns 1/rank of first chunk that overlaps any reference passage, or 0.

    Args:
        response:   Pipeline response.
        row:        Benchmark row with reference_context.

    Returns:
        float in (0, 1].
    """
    if not row.reference_context:
        return 0.0
    ref_tokens: Set[str] = set()
    for ref in row.reference_context:
        ref_tokens |= _tokenise(ref)

    for rank, src in enumerate(response.sources, start=1):
        if _tokenise(src.page_content) & ref_tokens:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(response: RAGResponse, row: BenchmarkRow, k: Optional[int] = None) -> float:
    """Normalised Discounted Cumulative Gain at k.

    Binary relevance: 1 if chunk overlaps any reference passage, 0 otherwise.

    Args:
        response:   Pipeline response.
        row:        Benchmark row with reference_context.
        k:          Cutoff rank. Defaults to all retrieved.

    Returns:
        float in [0, 1].
    """
    if not row.reference_context:
        return 0.0
    ref_tokens: Set[str] = set()
    for ref in row.reference_context:
        ref_tokens |= _tokenise(ref)

    sources = response.sources[:k] if k else response.sources
    relevances = [1 if _tokenise(s.page_content) & ref_tokens else 0 for s in sources]

    def dcg(rels: List[int]) -> float:
        return sum(r / math.log2(i + 2) for i, r in enumerate(rels))

    ideal = sorted(relevances, reverse=True)
    ideal_dcg = dcg(ideal)
    if ideal_dcg == 0:
        return 0.0
    return _safe_div(dcg(relevances), ideal_dcg)


# ---------------------------------------------------------------------------
# Answer quality
# ---------------------------------------------------------------------------

def token_overlap_f1(response: RAGResponse, row: BenchmarkRow) -> float:
    """F1 score over token bags of generated answer and ground truth.

    Does not require an LLM judge — useful as a fast proxy for answer quality
    in offline evaluations.

    Args:
        response:   Pipeline response (``response.answer`` is evaluated).
        row:        Benchmark row with ``ground_truth``.

    Returns:
        float in [0, 1].
    """
    pred = _tokenise(response.answer)
    gold = _tokenise(row.ground_truth)
    if not pred or not gold:
        return 0.0
    tp = len(pred & gold)
    precision = _safe_div(tp, len(pred))
    recall = _safe_div(tp, len(gold))
    return _safe_div(2 * precision * recall, precision + recall)


def context_precision(response: RAGResponse, row: BenchmarkRow) -> float:
    """Fraction of retrieved chunks that appear in the reference context."""
    return precision_at_k(response, row)


def context_recall(response: RAGResponse, row: BenchmarkRow) -> float:
    """Fraction of reference passages covered by retrieved chunks."""
    return recall_at_k(response, row)


# ---------------------------------------------------------------------------
# Operational metrics (aggregate over a list of responses)
# ---------------------------------------------------------------------------

def avg_retrieval_time(responses: List[RAGResponse]) -> float:
    """Mean retrieval latency in seconds across all responses."""
    times = [r.metadata.get("retrieval_time_s", r.latency) for r in responses]
    return _safe_div(sum(times), len(times))


def avg_generation_time(responses: List[RAGResponse]) -> float:
    """Mean generation latency in seconds across all responses."""
    times = [r.metadata.get("generation_time_s", 0.0) for r in responses]
    return _safe_div(sum(times), len(times))


def avg_similarity_score(responses: List[RAGResponse]) -> float:
    """Mean top-1 cosine similarity score across all responses."""
    scores = []
    for r in responses:
        if r.sources:
            s = r.sources[0].metadata.get("retrieval_score") or r.sources[0].metadata.get("similarity_score")
            if s is not None:
                scores.append(float(s))
    return _safe_div(sum(scores), len(scores)) if scores else 0.0


def pipeline_throughput(responses: List[RAGResponse], total_time_s: float) -> float:
    """Questions answered per second over a benchmark run.

    Args:
        responses:      All pipeline responses in the benchmark run.
        total_time_s:   Wall-clock seconds for the entire run.

    Returns:
        float: questions/second.
    """
    return _safe_div(len(responses), total_time_s)


# ---------------------------------------------------------------------------
# Composite scorer
# ---------------------------------------------------------------------------

def compute_all_metrics(
    responses: List[RAGResponse],
    dataset: List[BenchmarkRow],
    total_benchmark_time_s: float,
    k: Optional[int] = None,
) -> Dict[str, Any]:
    """Computes every metric and returns a flat results dictionary.

    Per-question metrics are averaged across the dataset.

    Args:
        responses:               One RAGResponse per benchmark question.
        dataset:                 Benchmark rows in the same order as responses.
        total_benchmark_time_s:  Total wall-clock time for the run.
        k:                       Retrieval cutoff. Defaults to all chunks.

    Returns:
        Dict[str, float | int]: Metric name → value.
    """
    assert len(responses) == len(dataset), (
        f"Mismatch: {len(responses)} responses vs {len(dataset)} dataset rows."
    )

    per_q: Dict[str, List[float]] = {
        "precision_at_k": [],
        "recall_at_k": [],
        "mrr": [],
        "ndcg_at_k": [],
        "token_overlap_f1": [],
        "context_precision": [],
        "context_recall": [],
    }

    for resp, row in zip(responses, dataset):
        per_q["precision_at_k"].append(precision_at_k(resp, row, k))
        per_q["recall_at_k"].append(recall_at_k(resp, row, k))
        per_q["mrr"].append(mrr(resp, row))
        per_q["ndcg_at_k"].append(ndcg_at_k(resp, row, k))
        per_q["token_overlap_f1"].append(token_overlap_f1(resp, row))
        per_q["context_precision"].append(context_precision(resp, row))
        per_q["context_recall"].append(context_recall(resp, row))

    results: Dict[str, Any] = {
        k_name: round(_safe_div(sum(vals), len(vals)), 4)
        for k_name, vals in per_q.items()
    }

    # Aggregate / operational metrics
    results["avg_retrieval_time_s"] = round(avg_retrieval_time(responses), 4)
    results["avg_generation_time_s"] = round(avg_generation_time(responses), 4)
    results["avg_similarity_score"] = round(avg_similarity_score(responses), 4)
    results["pipeline_throughput_qps"] = round(pipeline_throughput(responses, total_benchmark_time_s), 4)
    results["num_questions"] = len(responses)
    results["retrieval_k"] = k

    return results
