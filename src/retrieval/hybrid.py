import time
import logging
from typing import List, Optional, Dict, Any
from src.ingestion.loader import Document
from src.retrieval.base import BaseRetriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.rrf import compute_rrf

logger = logging.getLogger(__name__)

class HybridRetriever(BaseRetriever):
    """Retrieve documents using a combination of dense semantic search and sparse BM25 search.

    Combines the results using Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        dense_retriever: DenseRetriever,
        bm25_retriever: BM25Retriever,
        rrf_k: int = 60,
        top_k: int = 5,
        score_threshold: Optional[float] = None
    ):
        """Initializes the HybridRetriever.

        Args:
            dense_retriever (DenseRetriever): The Dense vector search retriever instance.
            bm25_retriever (BM25Retriever): The BM25 sparse keyword retriever instance.
            rrf_k (int): Reciprocal Rank Fusion smoothing constant parameter. Defaults to 60.
            top_k (int): Number of unified results to return. Defaults to 5.
            score_threshold (Optional[float]): Minimum score threshold applied after fusion. Defaults to None.
        """
        self.dense_retriever = dense_retriever
        self.bm25_retriever = bm25_retriever
        self.rrf_k = rrf_k
        self.top_k = top_k
        self.score_threshold = score_threshold
        
        # Telemetry metrics dict for researchers to inspect after a retrieval run
        self.last_metrics: Dict[str, Any] = {}

    def retrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        """Retrieves and merges document chunks via semantic and lexical search.

        Computes latency metrics for both sub-stages and the RRF step.

        Args:
            query (str): The search query.
            k (int): Optional override for top-k retrieval count.

        Returns:
            List[Document]: Unified list of relevant documents.
        """
        if not query or not query.strip():
            logger.warning(f"[{self.__class__.__name__}] Empty query received. Returning empty list.")
            return []

        k_val = k if k is not None else self.top_k
        logger.info(f"[{self.__class__.__name__}] Initiating hybrid retrieval for query: '{query}' (top_k={k_val})")

        # 1. Fetch dense candidates.
        # Fetch up to 2 * k_val candidates to give RRF a decent pool to merge.
        start_dense = time.perf_counter()
        dense_docs = self.dense_retriever.retrieve(query, k=k_val * 2)
        dense_latency = time.perf_counter() - start_dense
        logger.info(f"[{self.__class__.__name__}] Dense retriever returned {len(dense_docs)} chunk(s) in {dense_latency:.4f}s.")

        # 2. Fetch sparse BM25 candidates.
        start_bm25 = time.perf_counter()
        bm25_docs = self.bm25_retriever.retrieve(query, k=k_val * 2)
        bm25_latency = time.perf_counter() - start_bm25
        logger.info(f"[{self.__class__.__name__}] BM25 retriever returned {len(bm25_docs)} chunk(s) in {bm25_latency:.4f}s.")

        # 3. Fuse rankings via Reciprocal Rank Fusion
        start_fusion = time.perf_counter()
        fused_docs = compute_rrf(
            retrieval_runs=[dense_docs, bm25_docs],
            rrf_k=self.rrf_k,
            top_k=k_val
        )
        fusion_latency = time.perf_counter() - start_fusion
        total_latency = dense_latency + bm25_latency + fusion_latency
        
        # 4. Filter by score threshold (RRF scores are in (0, 2])
        filtered_docs: List[Document] = []
        filtered_count = 0
        for doc in fused_docs:
            score = doc.metadata.get("retrieval_score", 0.0)
            if self.score_threshold is not None and score < self.score_threshold:
                filtered_count += 1
                continue
            filtered_docs.append(doc)

        # 5. Populate last_metrics telemetry
        self.last_metrics = {
            "dense_latency_s": dense_latency,
            "bm25_latency_s": bm25_latency,
            "fusion_latency_s": fusion_latency,
            "total_retrieval_latency_s": total_latency,
            "dense_hit_count": len(dense_docs),
            "bm25_hit_count": len(bm25_docs),
            "fused_count": len(filtered_docs),
        }

        logger.info(
            f"[{self.__class__.__name__}] Hybrid retrieval complete. Fused to {len(filtered_docs)} document(s) "
            f"(filtered {filtered_count} below threshold {self.score_threshold or 'N/A'}) in {total_latency:.4f}s."
        )
        return filtered_docs
