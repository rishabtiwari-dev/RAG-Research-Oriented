import re
import math
import time
import logging
from datetime import datetime, timezone
from typing import List, Dict, Optional, Any
from src.ingestion.loader import Document
from src.vector_store.base import BaseVectorStore
from src.retrieval.base import BaseRetriever

# Set up logging
logger = logging.getLogger(__name__)

class BM25Retriever(BaseRetriever):
    """Concrete retriever performing sparse TF-IDF based search using the BM25 algorithm.

    It adheres to the Single Responsibility Principle (SRP) and Dependency Inversion Principle (DIP).
    All search inputs and candidate corpora are represented strictly using the BaseVectorStore
    and Document interfaces.
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        k1: float = 1.5,
        b: float = 0.75,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        return_scores: bool = True
    ):
        """Initializes the BM25Retriever.

        Args:
            vector_store (BaseVectorStore): Client implementation from which to pull all indexed documents.
            k1 (float): BM25 parameter for term frequency saturation. Defaults to 1.5.
            b (float): BM25 parameter for document length normalization. Defaults to 0.75.
            top_k (int): Default number of results to retrieve. Defaults to 5.
            score_threshold (float): Minimum BM25 score required to return a chunk. Defaults to None.
            return_scores (bool): If True, retains BM25 scores in returned metadata. Defaults to True.
        """
        self.vector_store = vector_store
        self.k1 = k1
        self.b = b
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.return_scores = return_scores

        # BM25 index components loaded/built in memory
        self.corpus: List[Document] = []
        self.doc_lengths: List[int] = []
        self.doc_freqs: List[Dict[str, int]] = []  # List of term -> term_frequency mappings per document
        self.term_df: Dict[str, int] = {}          # Dictionary of term -> document_frequency
        self.avgdl: float = 0.0
        self.num_docs: int = 0

    def rebuild_corpus(self) -> None:
        """Fetches all indexed documents from the vector store and builds/rebuilds the BM25 index.

        This acts as the sparse indexing process.
        """
        logger.info(f"[{self.__class__.__name__}] Rebuilding sparse BM25 corpus index from vector store...")
        start_time = time.perf_counter()
        
        try:
            self.corpus = self.vector_store.get_all_documents()
        except Exception as e:
            logger.error(f"[{self.__class__.__name__}] Failed to retrieve documents from vector store: {e}")
            self.corpus = []

        self.num_docs = len(self.corpus)
        if self.num_docs == 0:
            self.doc_lengths = []
            self.doc_freqs = []
            self.term_df = {}
            self.avgdl = 0.0
            logger.warning(f"[{self.__class__.__name__}] Vector store returned 0 documents. BM25 index is empty.")
            return

        self.doc_lengths = []
        self.doc_freqs = []
        self.term_df = {}
        
        total_len = 0
        for doc in self.corpus:
            tokens = self._tokenize(doc.page_content)
            doc_len = len(tokens)
            self.doc_lengths.append(doc_len)
            total_len += doc_len
            
            # Compute document term frequencies
            freqs: Dict[str, int] = {}
            for token in tokens:
                freqs[token] = freqs.get(token, 0) + 1
            self.doc_freqs.append(freqs)
            
            # Increment document frequencies (DF)
            for token in freqs:
                self.term_df[token] = self.term_df.get(token, 0) + 1

        self.avgdl = total_len / self.num_docs
        duration = time.perf_counter() - start_time
        logger.info(
            f"[{self.__class__.__name__}] BM25 index built in {duration:.4f}s with "
            f"{self.num_docs} documents (avg length: {self.avgdl:.2f} tokens)."
        )

    def retrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        """Retrieves relevant document chunks using sparse BM25 keyword scoring.

        Includes lazy auto-rebuild checking if vector store size changes.

        Args:
            query (str): Search query string.
            k (int): Optional override for top-k retrieval count.

        Returns:
            List[Document]: List of relevant documents.
        """
        if not query or not query.strip():
            return []

        k_val = k if k is not None else self.top_k
        logger.info(f"[{self.__class__.__name__}] Querying sparse index (top_k={k_val})")

        # 1. Automatic synchronization logic
        try:
            current_vs_count = self.vector_store.count()
        except Exception as e:
            logger.error(f"[{self.__class__.__name__}] Failed to check vector store count: {e}")
            current_vs_count = self.num_docs

        if self.num_docs != current_vs_count or not self.corpus:
            self.rebuild_corpus()

        if self.num_docs == 0:
            return []

        start_time = time.perf_counter()
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        # 2. Score calculation using BM25 with Rank-BM25's non-negative IDF variant
        scores: List[tuple[int, float]] = []
        for idx in range(self.num_docs):
            score = 0.0
            doc_len = self.doc_lengths[idx]
            freqs = self.doc_freqs[idx]

            for token in query_tokens:
                if token not in self.term_df:
                    continue
                tf = freqs.get(token, 0)
                df = self.term_df[token]

                # rank_bm25 IDF smoothing to prevent negative IDF scores
                idf = math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)
                
                # TF parameter term frequency saturation and length normalization
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avgdl))
                score += idf * (numerator / denominator)

            scores.append((idx, score))

        # Sort documents based on BM25 score descending, tie-breaking by corpus index for stability
        scores.sort(key=lambda x: (-x[1], x[0]))
        duration = time.perf_counter() - start_time
        logger.info(f"[{self.__class__.__name__}] BM25 scoring completed in {duration:.4f} seconds.")

        retrieved_at = datetime.now(timezone.utc).isoformat()
        processed_docs: List[Document] = []
        filtered_count = 0
        rank = 1

        for idx, score in scores:
            if len(processed_docs) >= k_val:
                break

            if score <= 0.0:
                filtered_count += 1
                continue

            if self.score_threshold is not None and score < self.score_threshold:

                filtered_count += 1
                continue

            doc = self.corpus[idx]
            meta = doc.metadata.copy()

            if not self.return_scores:
                meta.pop("retrieval_score", None)
                retrieval_score = None
            else:
                retrieval_score = score

            meta.update({
                "retrieval_rank": rank,
                "retrieval_score": retrieval_score,
                "retrieved_at": retrieved_at,
                "retriever_name": type(self).__name__,
                "query": query
            })

            processed_docs.append(Document(page_content=doc.page_content, metadata=meta))
            rank += 1

        logger.info(
            f"[{self.__class__.__name__}] Retrieval complete. "
            f"Returned {len(processed_docs)} chunk(s). Filtered out {filtered_count} chunk(s) "
            f"below threshold ({self.score_threshold or 'N/A'})."
        )
        return processed_docs

    def _tokenize(self, text: str) -> List[str]:
        """A simple, fast regular-expression-based tokenization helper."""
        return re.findall(r"\b\w+\b", text.lower())
