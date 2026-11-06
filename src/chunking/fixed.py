import logging
import uuid
from typing import List
from langchain_text_splitters import CharacterTextSplitter
from src.ingestion.loader import Document
from src.chunking.base import BaseChunker

# Set up logging for reporting issues during chunking
logger = logging.getLogger(__name__)

class FixedChunker(BaseChunker):
    """Concrete chunker that splits document text into chunks based on a fixed character count.

    Uses LangChain's CharacterTextSplitter under the hood with add_start_index enabled
    to reliably track character offsets from the source text.
    """

    def __init__(self, chunk_size: int, chunk_overlap: int, separator: str = "\n"):
        """Initializes the FixedChunker.

        Args:
            chunk_size (int): Size of each chunk in characters.
            chunk_overlap (int): Overlap between chunks in characters.
            separator (str): Delimiter on which to split. Defaults to newline.
        """
        super().__init__(chunk_size, chunk_overlap)
        self.separator = separator
        # Enable add_start_index to reliably track chunk offsets
        self.splitter = CharacterTextSplitter(
            separator=self.separator,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            add_start_index=True
        )

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Splits the input documents into fixed-size character chunks.

        Maintains data lineage by preserving parent metadata, generating a unique chunk UUID,
        recording character start/end offsets, and calculating target counts.

        Args:
            documents (List[Document]): The input list of documents to chunk.

        Returns:
            List[Document]: Chunked documents containing parent metadata plus chunk metrics.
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
                # Deep copy metadata to prevent side-effects on shared references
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
