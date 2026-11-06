"""Sentence-aligned chunking strategy for Sprint 3.

Adheres to Decision A of the research protocol:
- Groups intact canonical sentences toward the configured target chunk length (~500 chars).
- Never splits an atomic sentence merely to meet the target length.
- Preserves document IDs, sentence IDs, character spans, and lineage.
- Guarantees complete containment of atomic evidence sentences (e_i ⊆ c_j).
"""

import logging
import re
from typing import Any, Dict, List, Optional, Tuple, Union

from src.chunking.base import BaseChunker
from src.experiment.randomness import generate_candidate_id
from src.ingestion.loader import Document

logger = logging.getLogger(__name__)


class SentenceAlignedChunker(BaseChunker):
    """Chunker that groups complete sentences into chunks without splitting sentence boundaries.

    Ensures that every atomic evidence sentence is completely contained in at least one chunk,
    preventing artificial boundary split omissions.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 0,
        preserve_oversized_sentences: bool = True,
    ):
        """Initializes the SentenceAlignedChunker.

        Args:
            chunk_size (int): Target character length for each chunk. Defaults to 500.
            chunk_overlap (int): Overlap character target. Defaults to 0 (disjoint sentence groups).
            preserve_oversized_sentences (bool): If True, sentences longer than chunk_size
                                                 are kept intact as standalone chunks.
        """
        # Validate BaseChunker constraints (overlap must be non-negative and < chunk_size)
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.preserve_oversized_sentences = preserve_oversized_sentences

    def _extract_sentences(self, doc: Document) -> List[Dict[str, Any]]:
        """Extracts canonical sentences with identifiers and character offsets from document."""
        # 1. Use pre-parsed canonical sentences if available in metadata (from Sprint 2 substrate)
        if "sentences" in doc.metadata and isinstance(doc.metadata["sentences"], list):
            extracted = []
            for item in doc.metadata["sentences"]:
                if isinstance(item, dict):
                    extracted.append({
                        "sentence_id": item.get("sentence_id", len(extracted)),
                        "text": item.get("text", "").strip(),
                        "char_start": item.get("char_start", -1),
                        "char_end": item.get("char_end", -1),
                    })
                elif hasattr(item, "sentence_id") and hasattr(item, "text"):
                    extracted.append({
                        "sentence_id": item.sentence_id,
                        "text": item.text.strip(),
                        "char_start": getattr(item, "char_start", -1),
                        "char_end": getattr(item, "char_end", -1),
                    })
            if extracted:
                return [s for s in extracted if s["text"]]

        # 2. Fallback to robust regex sentence boundary tokenization
        text = doc.page_content
        if not text or not text.strip():
            return []

        # Split on sentence terminals followed by whitespace and capital/quote/parenthesis
        pattern = re.compile(r'([^.!?]+[.!?]+(?:\s+|$)|[^.!?]+$)')
        raw_matches = pattern.finditer(text)
        
        sentences = []
        sent_id = 0
        for match in raw_matches:
            sent_str = match.group().strip()
            if not sent_str:
                continue
            sentences.append({
                "sentence_id": sent_id,
                "text": sent_str,
                "char_start": match.start(),
                "char_end": match.end(),
            })
            sent_id += 1

        return sentences

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Groups sentences from input documents into sentence-aligned chunks.

        Args:
            documents (List[Document]): List of input documents.

        Returns:
            List[Document]: Chunked documents with preserved sentence boundaries and lineage.
        """
        chunked_docs: List[Document] = []

        for doc in documents:
            if not doc.page_content or not doc.page_content.strip():
                logger.warning(
                    f"[{self.__class__.__name__}] Skipping empty or whitespace-only document. "
                    f"Metadata: {doc.metadata}"
                )
                continue

            doc_id = (
                doc.metadata.get("document_id")
                or doc.metadata.get("source")
                or doc.metadata.get("filename")
                or "doc_unknown"
            )

            sentences = self._extract_sentences(doc)
            if not sentences:
                continue

            # Group sentences into chunks up to chunk_size
            doc_chunks: List[List[Dict[str, Any]]] = []
            current_group: List[Dict[str, Any]] = []
            current_len = 0

            for sent in sentences:
                sent_len = len(sent["text"])
                # Space separator overhead between sentences
                projected_len = current_len + (1 if current_group else 0) + sent_len

                if projected_len <= self.chunk_size or not current_group:
                    # Fits in current chunk or current group is empty (oversized sentence case)
                    current_group.append(sent)
                    current_len = projected_len
                else:
                    # Current chunk full; close it and start a new one
                    doc_chunks.append(current_group)
                    current_group = [sent]
                    current_len = sent_len

            if current_group:
                doc_chunks.append(current_group)

            total_chunks = len(doc_chunks)
            for idx, group in enumerate(doc_chunks):
                # Combine sentence texts
                chunk_text = " ".join(s["text"] for s in group)
                sent_ids = [s["sentence_id"] for s in group]
                sent_spans = [(s["char_start"], s["char_end"]) for s in group]

                # Deterministic candidate chunk ID
                chunk_id = generate_candidate_id(doc_id, idx)

                meta = doc.metadata.copy()
                meta.update({
                    "chunk_id": chunk_id,
                    "document_id": doc_id,
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "sentence_ids": sent_ids,
                    "sentence_spans": sent_spans,
                    "chunk_start": group[0]["char_start"],
                    "chunk_end": group[-1]["char_end"],
                    "chunk_size": len(chunk_text),
                    "chunking_strategy": type(self).__name__,
                })

                chunked_docs.append(Document(page_content=chunk_text, metadata=meta))

        return chunked_docs
