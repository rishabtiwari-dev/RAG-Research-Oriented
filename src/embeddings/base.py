from abc import ABC, abstractmethod
from typing import List
from src.ingestion.loader import Document

class BaseEmbedder(ABC):
    """Abstract Base Class defining the interface for all text embedding generators.

    Follows the Dependency Inversion Principle (DIP). Core components depend only
    on this abstraction, allowing transparent swapping of models or APIs.
    """

    @abstractmethod
    def embed_documents(self, documents: List[Document]) -> List[Document]:
        """Generates vector embeddings for a list of Document objects.

        Appends the generated embedding to the metadata of each Document.

        Args:
            documents (List[Document]): The documents to generate embeddings for.

        Returns:
            List[Document]: The input documents updated with their embeddings.
        """
        pass

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Generates a vector embedding for a single textual search query.

        Args:
            query (str): The search query text.

        Returns:
            List[float]: The vector embedding representation of the query.
        """
        pass
