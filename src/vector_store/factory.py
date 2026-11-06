from typing import Dict, Type
from src.vector_store.base import BaseVectorStore
from src.vector_store.chroma import ChromaVectorStore

class VectorStoreFactory:
    """Factory to resolve and instantiate vector database providers dynamically at runtime.

    Adheres to the Open-Closed Principle (OCP).
    """

    _registry: Dict[str, Type[BaseVectorStore]] = {
        "chroma": ChromaVectorStore
    }

    @classmethod
    def get_vector_store(cls, provider: str, **kwargs) -> BaseVectorStore:
        """Resolves and instantiates the requested vector store.

        Args:
            provider (str): Key of the provider class (e.g. "chroma").
            **kwargs: Configuration arguments passed to the concrete constructor.

        Returns:
            BaseVectorStore: The initialized vector store instance.

        Raises:
            ValueError: If the provider key is not registered.
        """
        provider_key = provider.lower().strip()
        store_class = cls._registry.get(provider_key)
        if not store_class:
            supported = ", ".join(cls._registry.keys())
            raise ValueError(
                f"Unsupported vector store provider '{provider}'. "
                f"Registered providers: {supported}"
            )
        return store_class(**kwargs)

    @classmethod
    def register_vector_store(cls, provider: str, store_class: Type[BaseVectorStore]) -> None:
        """Dynamically registers a custom vector store class at runtime.

        Args:
            provider (str): Identifier name/key of the provider (e.g. "faiss").
            store_class (Type[BaseVectorStore]): Concrete class reference.
        """
        cls._registry[provider.lower().strip()] = store_class
