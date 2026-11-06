from abc import ABC, abstractmethod
from typing import List, Optional
from src.ingestion.loader import Document

class BaseRetriever(ABC):
    """Abstract Base Class defining the contract for all document retrievers.

    Adheres to the Dependency Inversion Principle (DIP). Downstream orchestration
    components (e.g., pipeline orchestration, LLM generators, evaluation modules)
    depend strictly on this abstraction, ensuring that the retrieval strategy
    (dense, sparse, hybrid, graph-based) can be swapped seamlessly without modifying
    orchestration layers.
    """

    @abstractmethod
    def retrieve(self, query: str, k: Optional[int] = None) -> List[Document]:
        """Retrieves the most relevant Document objects for a given text query.

        Args:
            query (str): The search query string.
            k (Optional[int]): Number of relevant document chunks to return.
                               If omitted, the retriever uses its default configured limit.

        Returns:
            List[Document]: List of relevant Document objects with scores and ranks.
        """
        pass
