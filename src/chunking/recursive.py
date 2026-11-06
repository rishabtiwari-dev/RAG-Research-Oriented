import logging
import uuid
from typing import List
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.ingestion.loader import Document
from src.chunking.base import BaseChunker

# Set up logging for reporting issues during chunking
logger = logging.getLogger(__name__)

class RecursiveChunker(BaseChunker):
    """Concrete chunker that recursively splits text using a list of common separators.

    Separators checked sequentially are: ["\n\n", "\n", " ", ""].
    Keeps semantic paragraphs, sentences, and words together as much as possible.
    Uses LangChain's RecursiveCharacterTextSplitter with add_start_index enabled.
    """

    def __init__(self, chunk_size: int, chunk_overlap: int):
        """Initializes the RecursiveChunker.

        Args:
            chunk_size (int): Max size of each chunk in characters.
            chunk_overlap (int): Overlap between chunks in characters.
        """
        super().__init__(chunk_size, chunk_overlap)
        # Enable add_start_index to reliably track chunk offsets
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Splits the input documents recursively to maintain paragraph and word coherence.

        Maintains data lineage by preserving parent metadata, generating a unique chunk UUID,
        recording character start/end offsets, and calculating target counts.

        Args:
            documents (List[Document]): The input list of documents to chunk.

        Returns:
            List[Document]: Chunked documents with preserved metadata.
        """
        chunked_docs: List[Document] = []
        
        for doc in documents:
            # Handle empty/whitespace-only documents gracefully with a warning
            if not doc.page_content or not doc.page_content.strip():
                logger.warning(
                    f"[{self.__class__.__name__}] Skipping empty or whitespace-only document. "
                    f"Metadata context: source='{doc.metadata.get('source', 'Unknown')}', "
                    f"document_id='{doc.metadata.get('document_id', 'Unknown')}'."
                )
                continue

            # Split raw text using create_documents to dynamically resolve start_index offsets
            lc_docs = self.splitter.create_documents(
                texts=[doc.page_content],
                metadatas=[doc.metadata]
            )
            
            total_chunks = len(lc_docs)
            for idx, lc_doc in enumerate(lc_docs):
                # Copy parent metadata and track details
                metadata = lc_doc.metadata.copy()
                
                # Fetch start_index to compute character spans
                # Exact positions are guaranteed because LangChain tracks the token/char cursor during splitting.
                start_idx = metadata.get("start_index")
                
                metadata.update({
                    "chunk_id": str(uuid.uuid4()),
                    "chunk_index": idx,
                    "total_chunks": total_chunks,
                    "chunk_size": len(lc_doc.page_content),
                    "chunk_overlap": self.chunk_overlap,
                    "chunking_strategy": type(self).__name__,
                    "source_length": len(doc.page_content)
                })
                
                if start_idx is not None:
                    metadata["chunk_start"] = start_idx
                    metadata["chunk_end"] = start_idx + len(lc_doc.page_content)
                
                # Clean up temporary LangChain metadata key to maintain standardized outputs
                metadata.pop("start_index", None)
                
                chunked_docs.append(
                    Document(page_content=lc_doc.page_content, metadata=metadata)
                )

        return chunked_docs
