from typing import Dict, Type
from src.embeddings.base import BaseEmbedder
from src.embeddings.sentence_transformer import SentenceTransformerEmbedder

class EmbeddingFactory:
    """Factory class to resolve and retrieve embedding generator instances.

    Follows the Simple Factory Pattern and Open-Closed Principle (OCP).
    Allows registration of new models dynamically at runtime.
    """

    _registry: Dict[str, Type[BaseEmbedder]] = {
        "sentence-transformers": SentenceTransformerEmbedder
    }

    @classmethod
    def get_embedder(cls, provider: str, **kwargs) -> BaseEmbedder:
        """Resolves and instantiates the requested embedding provider.

        Args:
            provider (str): The name/provider key of the embedder class.
            **kwargs: Config keyword arguments passed directly to the class constructor.

        Returns:
            BaseEmbedder: An initialized concrete instance of BaseEmbedder.

        Raises:
            ValueError: If the requested provider key is not registered.
        """
        provider_key = provider.lower().strip()
        embedder_class = cls._registry.get(provider_key)
        if not embedder_class:
            supported = ", ".join(cls._registry.keys())
            raise ValueError(
                f"Unsupported embedding provider '{provider}'. "
                f"Registered providers: {supported}"
            )
        return embedder_class(**kwargs)

    @classmethod
    def register_embedder(cls, provider: str, embedder_class: Type[BaseEmbedder]) -> None:
        """Registers a new custom embedding provider class at runtime.

        Args:
            provider (str): The identifier name/provider key.
            embedder_class (Type[BaseEmbedder]): Concrete embedder class reference.
        """
        cls._registry[provider.lower().strip()] = embedder_class
