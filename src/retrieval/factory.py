from typing import Dict, Type, Any
from src.retrieval.base import BaseRetriever
from src.retrieval.dense import DenseRetriever
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.hybrid import HybridRetriever

class RetrieverFactory:
    """Factory class to resolve and retrieve retriever instances by name.

    Adheres to the Simple Factory Pattern and Open-Closed Principle (OCP).
    Allows registration of custom retrieval strategies at runtime.
    """

    _registry: Dict[str, Type[BaseRetriever]] = {
        "dense": DenseRetriever,
        "bm25": BM25Retriever,
        "hybrid": HybridRetriever
    }

    @classmethod
    def get_retriever(cls, strategy: str, **kwargs) -> BaseRetriever:
        """Resolves and instantiates the requested retrieval strategy, injecting dependencies if needed.

        Args:
            strategy (str): Key of the retrieval strategy (e.g. "dense", "bm25", "hybrid").
            **kwargs: Config arguments passed directly to the class constructor.

        Returns:
            BaseRetriever: An initialized concrete instance of BaseRetriever.

        Raises:
            ValueError: If the requested retrieval strategy key is not registered.
        """
        strategy_key = strategy.lower().strip()

        # Extract common inputs
        vector_store = kwargs.get("vector_store")
        embedder = kwargs.get("embedder")
        top_k = kwargs.get("top_k", 5)
        score_threshold = kwargs.get("score_threshold")
        return_scores = kwargs.get("return_scores", True)

        # Extract BM25 parameters
        k1 = kwargs.get("bm25_k1", 1.5)
        b = kwargs.get("bm25_b", 0.75)

        # Extract Hybrid parameters
        rrf_k = kwargs.get("rrf_k", 60)

        if strategy_key == "dense":
            if not vector_store or not embedder:
                raise ValueError("DenseRetriever requires both 'vector_store' and 'embedder' parameters.")
            return DenseRetriever(
                vector_store=vector_store,
                embedder=embedder,
                top_k=top_k,
                score_threshold=score_threshold,
                return_scores=return_scores,
                normalize_query=kwargs.get("normalize_query", True)
            )

        elif strategy_key == "bm25":
            if not vector_store:
                raise ValueError("BM25Retriever requires a 'vector_store' parameter.")
            return BM25Retriever(
                vector_store=vector_store,
                k1=k1,
                b=b,
                top_k=top_k,
                score_threshold=score_threshold,
                return_scores=return_scores
            )

        elif strategy_key == "hybrid":
            if not vector_store or not embedder:
                raise ValueError("HybridRetriever requires both 'vector_store' and 'embedder' parameters to instantiate sub-retrievers.")
            
            # Construct sub-retrievers without score filtering (filtering done after fusion)
            dense = DenseRetriever(
                vector_store=vector_store,
                embedder=embedder,
                top_k=top_k,
                score_threshold=None,
                return_scores=True,
                normalize_query=kwargs.get("normalize_query", True)
            )
            bm25 = BM25Retriever(
                vector_store=vector_store,
                k1=k1,
                b=b,
                top_k=top_k,
                score_threshold=None,
                return_scores=True
            )
            return HybridRetriever(
                dense_retriever=dense,
                bm25_retriever=bm25,
                rrf_k=rrf_k,
                top_k=top_k,
                score_threshold=score_threshold
            )

        else:
            # Look up registry for custom dynamically-registered retrievers
            retriever_class = cls._registry.get(strategy_key)
            if not retriever_class:
                supported = ", ".join(cls._registry.keys())
                raise ValueError(
                    f"Unsupported retrieval strategy '{strategy}'. "
                    f"Registered strategies: {supported}"
                )
            return retriever_class(**kwargs)

    @classmethod
    def register_retriever(cls, strategy: str, retriever_class: Type[BaseRetriever]) -> None:
        """Registers a new custom retrieval strategy class at runtime.

        Args:
            strategy (str): The identifier key.
            retriever_class (Type[BaseRetriever]): Concrete retriever class reference.
        """
        cls._registry[strategy.lower().strip()] = retriever_class
