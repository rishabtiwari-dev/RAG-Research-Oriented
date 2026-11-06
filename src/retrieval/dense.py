import time
import logging
from datetime import datetime, timezone
from typing import List, Optional
from src.ingestion.loader import Document
from src.embeddings.base import BaseEmbedder
from src.vector_store.base import BaseVectorStore
from src.retrieval.base import BaseRetriever

# Set up logging for reporting retrieval actions
logger = logging.getLogger(__name__)

class DenseRetriever(BaseRetriever):
    """Concrete retriever performing dense vector search against a vector database wrapper.

    Depends strictly on the BaseVectorStore and BaseEmbedder abstractions, satisfying
    the Dependency Inversion Principle (DIP). It remains completely decoupled from specific
    vector database implementations (like ChromaDB or FAISS) and specific embedding models.
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedder: BaseEmbedder,
        top_k: int = 5,
        score_threshold: Optional[float] = None,
        return_scores: bool = True,
        normalize_query: bool = True
    ):
        """Initializes the DenseRetriever.

        Args:
            vector_store (BaseVectorStore): Concrete vector store client implementation.
            embedder (BaseEmbedder): Concrete embedding generator client.
            top_k (int): Default number of results to fetch. Defaults to 5.
            score_threshold (float): Minimum similarity score required to return a chunk. Defaults to None.
            return_scores (bool): If True, retains similarity scores in returned metadata. Defaults to True.
            normalize_query (bool): If True, indicates the query embeddings should be L2 normalized. Defaults to True.
        """
        self.vector_store = vector_store
        self.embedder = embedder
        self.top_k = top_k
        self.score_threshold = score_threshold
        self.return_scores = return_scores
        self.normalize_query = normalize_query

    def retrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        """Retrieves relevant document chunks for the query string.

        Measures embedding generation time, index search latency, and records metadata
        audit logs for retrieval tracking.

        Args:
            query (str): The search query.
            k (int): Optional override for top-k retrieval count.

        Returns:
            List[Document]: List of relevant documents matching thresholds and configuration.
        """
        if not query or not query.strip():
            logger.warning(f"[{self.__class__.__name__}] Empty query received. Returning empty list.")
            return []

        k_val = k if k is not None else self.top_k
        logger.info(f"[{self.__class__.__name__}] Initiating retrieval for query: '{query}' (top_k={k_val})")

        # 1. Measure embedding generation timing
        start_embed_time = time.perf_counter()
        query_vector = self.embedder.embed_query(query)
        embed_duration = time.perf_counter() - start_embed_time
        logger.info(f"[{self.__class__.__name__}] Query embedded in {embed_duration:.4f} seconds.")

        # 2. Measure vector database search timing
        start_search_time = time.perf_counter()
        raw_results = self.vector_store.similarity_search(query_embedding=query_vector, k=k_val)
        search_duration = time.perf_counter() - start_search_time
        logger.info(f"[{self.__class__.__name__}] Vector similarity search completed in {search_duration:.4f} seconds.")

        retrieved_at = datetime.now(timezone.utc).isoformat()
        processed_docs: List[Document] = []
        filtered_count = 0

        # 3. Filter and post-process results
        for idx, doc in enumerate(raw_results):
            score = doc.metadata.get("similarity_score")
            
            # Filter based on similarity score threshold if configured
            if self.score_threshold is not None and score is not None:
                if score < self.score_threshold:
                    filtered_count += 1
                    continue

            # Copy metadata to prevent reference mutations across modules
            meta = doc.metadata.copy()
            
            # Map parameters based on return_scores
            if not self.return_scores:
                meta.pop("similarity_score", None)
                meta.pop("distance", None)
                retrieval_score = None
            else:
                retrieval_score = score
                
            # Append retriever-specific metadata fields
            meta.update({
                "retrieval_rank": idx + 1,
                "retrieval_score": retrieval_score,
                "retrieved_at": retrieved_at,
                "retriever_name": type(self).__name__,
                "query": query
            })
            
            processed_docs.append(
                Document(page_content=doc.page_content, metadata=meta)
            )

        logger.info(
            f"[{self.__class__.__name__}] Retrieval complete. "
            f"Returned {len(processed_docs)} chunk(s). Filtered out {filtered_count} chunk(s) "
            f"below threshold ({self.score_threshold or 'N/A'})."
        )
        return processed_docs
