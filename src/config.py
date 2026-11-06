"""Config loader for the RAG framework.

Reads config/config.yaml at startup and exposes a typed `RAGConfig` dataclass
so every module gets consistent defaults without hard-coding values.

Design decision: a single YAML file is simpler and more research-friendly
than environment variables alone — researchers can version-control the exact
configuration that produced a given experiment result.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

from src.exceptions import ConfigurationError

# Resolve config path relative to the project root (two levels up from this file)
_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "config.yaml"


@dataclass
class IngestionConfig:
    supported_formats: List[str] = field(default_factory=lambda: [".pdf", ".txt", ".md"])


@dataclass
class ChunkingConfig:
    strategy: str = "RecursiveChunker"
    chunk_size: int = 500
    chunk_overlap: int = 50


@dataclass
class EmbeddingsConfig:
    provider: str = "sentence-transformers"
    model_name: str = "all-MiniLM-L6-v2"
    batch_size: int = 32
    normalize_embeddings: bool = True
    device: str = "cpu"


@dataclass
class VectorStoreConfig:
    provider: str = "chroma"
    collection_name: str = "research_collection"
    persist_directory: str = "data/vector_db"
    batch_size: int = 100


@dataclass
class RetrievalConfig:
    strategy: str = "dense"
    top_k: int = 3
    score_threshold: float = 0.3
    return_scores: bool = True
    normalize_query: bool = True
    rrf_k: int = 60
    bm25_k1: float = 1.5
    bm25_b: float = 0.75



@dataclass
class GenerationConfig:
    provider: str = "gemini"
    model_name: str = "gemini-3.8-flash"
    temperature: float = 0.3
    max_tokens: int = 1024
    system_prompt: str = (
        "You are a professional research assistant. "
        "Answer the user question based on the provided retrieved context. "
        "Cite the sources when making statements."
    )


@dataclass
class RAGConfig:
    """Top-level config container holding all section configs."""
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    chunking: ChunkingConfig = field(default_factory=ChunkingConfig)
    embeddings: EmbeddingsConfig = field(default_factory=EmbeddingsConfig)
    vector_store: VectorStoreConfig = field(default_factory=VectorStoreConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)


def load_config(config_path: Optional[str] = None) -> RAGConfig:
    """Loads config/config.yaml and returns a typed RAGConfig object.

    Falls back to dataclass defaults when the YAML file is absent so that
    unit tests and quick scripts can run without a config file.

    Args:
        config_path: Optional path override. Defaults to config/config.yaml.

    Returns:
        RAGConfig: Fully populated configuration object.

    Raises:
        ConfigurationError: If the config file exists but is malformed YAML.
    """
    path = Path(config_path) if config_path else _CONFIG_PATH

    if not path.exists():
        # Allow missing file — callers get dataclass defaults
        return RAGConfig()

    try:
        with open(path, "r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
    except yaml.YAMLError as exc:
        raise ConfigurationError(f"Malformed YAML in {path}: {exc}") from exc

    def _section(key: str) -> dict:
        return raw.get(key) or {}

    ingestion = IngestionConfig(**_section("ingestion"))
    chunking = ChunkingConfig(**_section("chunking"))
    embeddings = EmbeddingsConfig(**_section("embeddings"))
    vector_store = VectorStoreConfig(**_section("vector_store"))
    retrieval = RetrievalConfig(**_section("retrieval"))
    generation = GenerationConfig(**_section("generation"))

    return RAGConfig(
        ingestion=ingestion,
        chunking=chunking,
        embeddings=embeddings,
        vector_store=vector_store,
        retrieval=retrieval,
        generation=generation,
    )
