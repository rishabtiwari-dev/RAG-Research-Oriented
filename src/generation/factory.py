"""Factory for resolving LLM generator implementations at runtime.

Follows the same registry pattern used by every other factory in this
framework so new providers (OpenAI, Anthropic, Ollama, vLLM …) can be
registered without touching any existing code.

Usage
-----
    # Default registration: "gemini" → GeminiGenerator
    gen = GeneratorFactory.get_generator("gemini", model_name="gemini-3.8-flash")

    # Register a custom provider at runtime
    GeneratorFactory.register_generator("openai", OpenAIGenerator)
    gen2 = GeneratorFactory.get_generator("openai", model_name="gpt-4o")
"""

from typing import Dict, Type

from src.generation.base import BaseGenerator
from src.generation.gemini import GeminiGenerator


class GeneratorFactory:
    """Registry-based factory for BaseGenerator implementations."""

    _registry: Dict[str, Type[BaseGenerator]] = {
        "gemini": GeminiGenerator,
    }

    @classmethod
    def get_generator(cls, provider: str, **kwargs) -> BaseGenerator:
        """Instantiates the requested generator with supplied keyword arguments.

        Args:
            provider (str): Registry key (e.g. ``"gemini"``).
            **kwargs:       Arguments forwarded to the generator constructor.

        Returns:
            BaseGenerator: Initialised generator instance.

        Raises:
            ValueError: If *provider* is not registered.
        """
        key = provider.lower().strip()
        klass = cls._registry.get(key)
        if klass is None:
            supported = ", ".join(cls._registry)
            raise ValueError(
                f"Unknown generation provider '{provider}'. "
                f"Registered providers: {supported}"
            )
        return klass(**kwargs)

    @classmethod
    def register_generator(cls, provider: str, klass: Type[BaseGenerator]) -> None:
        """Registers a new generator class under the given provider key.

        Args:
            provider (str):             Unique string identifier.
            klass (Type[BaseGenerator]): Concrete generator class to register.
        """
        cls._registry[provider.lower().strip()] = klass

    @classmethod
    def get_supported_providers(cls) -> list[str]:
        """Returns sorted list of registered provider identifiers."""
        return sorted(cls._registry.keys())

    @classmethod
    def is_registered(cls, provider: str) -> bool:
        """Checks if a provider identifier is registered."""
        return provider.lower().strip() in cls._registry
