"""Timing and statistics utilities for the RAG pipeline.

Provides:
- ``timed_stage``: context manager that measures wall-clock time for a named
  pipeline stage and optionally reports peak memory delta.
- ``PipelineStats``: accumulator for multi-query benchmark runs so callers
  can compute averages without duplicating bookkeeping logic.

Design note: keeping these helpers in a separate module avoids polluting
pipeline.py and makes them reusable by the evaluation layer.
"""

import time
import tracemalloc
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Dict, Generator, List, Optional

from src.utils.logger import get_logger

logger = get_logger(__name__)


@contextmanager
def timed_stage(
    name: str,
    track_memory: bool = False,
) -> Generator[Dict, None, None]:
    """Context manager that times a named pipeline stage.

    Yields a dict that is populated with ``elapsed_s`` (and optionally
    ``peak_memory_mb``) after the block exits.  The same dict is also logged
    at INFO level so every stage shows up in structured logs.

    Args:
        name:         Human-readable stage name (e.g. ``"chunking"``).
        track_memory: If True, uses ``tracemalloc`` to capture peak RSS delta.

    Yields:
        dict: ``{"elapsed_s": float, "peak_memory_mb": float | None}``

    Example::

        with timed_stage("embedding") as stats:
            chunks = embedder.embed_documents(chunks)
        print(stats["elapsed_s"])
    """
    info: Dict = {"elapsed_s": 0.0, "peak_memory_mb": None}
    if track_memory:
        tracemalloc.start()

    t0 = time.perf_counter()
    try:
        yield info
    finally:
        info["elapsed_s"] = round(time.perf_counter() - t0, 4)
        if track_memory:
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            info["peak_memory_mb"] = round(peak / 1_048_576, 2)
            logger.info(
                "[Stage:%s] %.4fs | peak memory: %.2f MB",
                name,
                info["elapsed_s"],
                info["peak_memory_mb"],
            )
        else:
            logger.info("[Stage:%s] %.4fs", name, info["elapsed_s"])


@dataclass
class PipelineStats:
    """Accumulates per-query telemetry for later aggregation.

    Tracks individual retrieval and generation latencies, chunk counts,
    and embedding throughput so the evaluation layer can compute averages
    without re-processing raw responses.
    """

    total_chunks_indexed: int = 0
    retrieval_latencies: List[float] = field(default_factory=list)
    generation_latencies: List[float] = field(default_factory=list)
    embedding_times: List[float] = field(default_factory=list)
    docs_embedded: List[int] = field(default_factory=list)

    # --- Recording helpers ---

    def record_retrieval(self, latency_s: float) -> None:
        self.retrieval_latencies.append(latency_s)

    def record_generation(self, latency_s: float) -> None:
        self.generation_latencies.append(latency_s)

    def record_embedding(self, latency_s: float, n_docs: int) -> None:
        self.embedding_times.append(latency_s)
        self.docs_embedded.append(n_docs)

    # --- Aggregation helpers ---

    @property
    def avg_retrieval_latency(self) -> Optional[float]:
        if not self.retrieval_latencies:
            return None
        return round(sum(self.retrieval_latencies) / len(self.retrieval_latencies), 4)

    @property
    def avg_generation_latency(self) -> Optional[float]:
        if not self.generation_latencies:
            return None
        return round(sum(self.generation_latencies) / len(self.generation_latencies), 4)

    @property
    def embedding_throughput_docs_per_sec(self) -> Optional[float]:
        """Total documents / total embedding time."""
        total_time = sum(self.embedding_times)
        total_docs = sum(self.docs_embedded)
        if total_time == 0 or total_docs == 0:
            return None
        return round(total_docs / total_time, 2)

    def summary(self) -> Dict:
        return {
            "total_chunks_indexed": self.total_chunks_indexed,
            "queries_run": len(self.retrieval_latencies),
            "avg_retrieval_latency_s": self.avg_retrieval_latency,
            "avg_generation_latency_s": self.avg_generation_latency,
            "embedding_throughput_docs_per_sec": self.embedding_throughput_docs_per_sec,
        }

    def log_summary(self) -> None:
        s = self.summary()
        logger.info(
            "[PipelineStats] indexed=%d | queries=%d | "
            "avg_retrieval=%.4fs | avg_generation=%.4fs | emb_throughput=%.1f docs/s",
            s["total_chunks_indexed"],
            s["queries_run"],
            s["avg_retrieval_latency_s"] or 0.0,
            s["avg_generation_latency_s"] or 0.0,
            s["embedding_throughput_docs_per_sec"] or 0.0,
        )
