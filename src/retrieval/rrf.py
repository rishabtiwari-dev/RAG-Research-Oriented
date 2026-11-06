import hashlib
import logging
from typing import List, Dict, Any
from src.ingestion.loader import Document

logger = logging.getLogger(__name__)

def compute_rrf(
    retrieval_runs: List[List[Document]],
    rrf_k: int = 60,
    top_k: int = 5
) -> List[Document]:
    """Combines multiple ranked document lists into a single unified ranked list using RRF.

    RRF (Reciprocal Rank Fusion) uses document rank positioning across different retrieval runs
    instead of raw similarity/distance scores. This is score-scale agnostic, making it perfect
    to combine dense vector search with sparse BM25 search.

    RRF Score calculation:
        RRF_Score(d) = sum_{run in retrieval_runs} (1 / (rrf_k + rank(d, run)))

    Args:
        retrieval_runs (List[List[Document]]): List of lists containing retrieved Documents.
        rrf_k (int): Parameter to smooth rank influence (prevents top ranks from dominating). Defaults to 60.
        top_k (int): Maximum number of top results to return. Defaults to 5.

    Returns:
        List[Document]: Unified ranked list of documents with fusion scores in metadata.
    """
    if not retrieval_runs:
        return []

    # Map to track accumulated RRF scores and Document instances.
    # Unique key is 'chunk_id' in metadata, falling back to a hash of the text content.
    rrf_scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}

    for run_idx, run in enumerate(retrieval_runs):
        for rank, doc in enumerate(run, start=1):
            doc_id = doc.metadata.get("chunk_id")
            if not doc_id:
                # Deterministic hashing fallback for text content to identify duplicate chunks
                doc_id = f"hash_{hashlib.sha256(doc.page_content.encode('utf-8')).hexdigest()[:16]}"
            
            # Increment RRF score for this document
            rank_score = 1.0 / (rrf_k + rank)
            rrf_scores[doc_id] = rrf_scores.get(doc_id, 0.0) + rank_score

            # Store document or merge metadata if it appeared in a previous run
            if doc_id not in doc_map:
                doc_map[doc_id] = doc
            else:
                # Merge metadata fields, retaining the original and adding details from others
                existing_meta = doc_map[doc_id].metadata
                # If a run returned a score, make sure it is recorded in a run-specific key
                retriever_name = doc.metadata.get("retriever_name", f"retriever_{run_idx}")
                score_key = f"{retriever_name.lower()}_score"
                rank_key = f"{retriever_name.lower()}_rank"
                
                if "retrieval_score" in doc.metadata:
                    existing_meta[score_key] = doc.metadata["retrieval_score"]
                if "retrieval_rank" in doc.metadata:
                    existing_meta[rank_key] = doc.metadata["retrieval_rank"]

    # Stable sorting: sort by RRF score descending, tie-breaking alphabetically on doc_id
    sorted_ids = sorted(
        rrf_scores.keys(),
        key=lambda x: (-rrf_scores[x], x)
    )

    fused_docs: List[Document] = []
    for rank, doc_id in enumerate(sorted_ids[:top_k], start=1):
        original_doc = doc_map[doc_id]
        meta = original_doc.metadata.copy()

        # Update metadata to reflect fusion state
        meta.update({
            "retrieval_score": rrf_scores[doc_id],
            "retrieval_rank": rank,
            "retriever_name": "HybridRetriever",
            "rrf_score": rrf_scores[doc_id]
        })

        fused_docs.append(Document(page_content=original_doc.page_content, metadata=meta))

    logger.debug(f"Fused {len(doc_map)} unique candidates into {len(fused_docs)} final results using RRF (k={rrf_k}).")
    return fused_docs
