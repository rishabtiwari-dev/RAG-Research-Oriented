from abc import ABC, abstractmethod
from typing import List, Dict, Any
from src.ingestion.loader import Document

class BaseVectorStore(ABC):
    """Abstract Base Class defining the interface for all Vector Database wrappers.

    Follows the Dependency Inversion Principle (DIP). Core components depend
    only on this abstraction, enabling seamless switches between vector store providers
    (e.g., ChromaDB, FAISS, Pinecone) without changes to downstream components.
    """

    @abstractmethod
    def add_documents(self, documents: List[Document]) -> None:
        """Indexes a list of Document objects with pre-calculated embeddings.

        Args:
            documents (List[Document]): Standardized documents containing embedding vectors.
        
        Raises:
            ValueError: If any document lacks an embedding in its metadata.
        """
        pass

    @abstractmethod
    def similarity_search(self, query_embedding: List[float], k: int = 5) -> List[Document]:
        """Performs nearest-neighbor similarity search based on the query vector.

        Args:
            query_embedding (List[float]): Query vector embedding.
            k (int): Number of top results to return. Defaults to 5.

        Returns:
            List[Document]: List of top-k closest Document objects with scores stored in metadata.
        """
        pass

    @abstractmethod
    def delete_collection(self) -> None:
        """Deletes/drops the active collection or indexing space from the database."""
        pass

    @abstractmethod
    def persist(self) -> None:
        """Persists the database index to local disk storage (if applicable)."""
        pass

    @abstractmethod
    def count(self) -> int:
        """Returns the total number of indexed vectors in the active collection.

        Returns:
            int: The count of stored vector chunks.
        """
        pass

    @abstractmethod
    def get_all_documents(self) -> List[Document]:
        """Retrieves all indexed Document objects from the collection.

        Returns:
            List[Document]: List of all stored Document objects.
        """
        pass

