from abc import ABC, abstractmethod
from typing import List
from src.ingestion.loader import Document

class BaseChunker(ABC):
    """Abstract Base Class defining the contract for all document chunking strategies.

    Adheres to the Dependency Inversion Principle (DIP) and Open-Closed Principle (OCP).
    Custom splitters should subclass this and implement `split_documents`.
    """

    def __init__(self, chunk_size: int, chunk_overlap: int):
        """Initializes the base chunker.

        Args:
            chunk_size (int): Target length of each chunk.
            chunk_overlap (int): Overlapping characters between consecutive chunks.
        
        Raises:
            ValueError: If chunk_size is negative or chunk_overlap is greater than chunk_size.
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative.")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be strictly less than chunk_size.")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @abstractmethod
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Splits a list of Documents into smaller chunked Document objects.

        Args:
            documents (List[Document]): List of input documents.

        Returns:
            List[Document]: List of chunked documents with preserved metadata.
        """
        pass
