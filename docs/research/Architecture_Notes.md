# System Architecture & Design Notes

This document describes the software architecture, design patterns, and package organization of the RAG framework to support writing the System Architecture section of the draft research paper.

---

## 1. SOLID Design Implementation

### Single Responsibility Principle (SRP)
Every package contains modules focused on exactly one task:
* `ingestion` only reads and parses files.
* `chunking` only segments text.
* `embeddings` only converts text chunks to dense vectors.
* `vector_store` only persists and queries vectors.
* `generation` only interfaces with LLMs.

### Open-Closed Principle (OCP)
The system is open for extension but closed for modification. Adding a new LLM provider (e.g. OpenAI) or database (e.g. FAISS) does not require changing the main pipeline orchestrator (`src/pipeline.py`). Instead, developers inherit from the base abstract interface and register the new class in the respective runtime factory.

### Liskov Substitution Principle (LSP)
All concrete implementations are fully substitutable for their parent abstract interfaces. For example, `PDFLoader`, `TextLoader`, and `MarkdownLoader` all return `List[Document]` and accept `Path` parameters matching `BaseLoader`.

### Interface Segregation Principle (ISP)
Interfaces are kept minimal and clean. For example, `BaseEmbedder` separates document list embedding (`embed_documents`) from query embedding (`embed_query`) to avoid forcing clients to wrap single strings in lists.

### Dependency Inversion Principle (DIP)
High-level modules (e.g. `RAGPipeline`) never import concrete modules (e.g. `ChromaVectorStore` or `PDFLoader`) directly. Instead, they depend on abstract interfaces (`BaseVectorStore`, `BaseLoader`). Concrete dependency objects are instantiated at startup by factories and injected into the pipeline via its constructor.

---

## 2. Dynamic Factories
To satisfy the Dependency Inversion Principle, the framework exposes runtime factories for each component:
* `DocumentLoaderFactory` (`src/ingestion/loader.py`)
* `EmbeddingFactory` (`src/embeddings/factory.py`)
* `VectorStoreFactory` (`src/vector_store/factory.py`)
* `RetrieverFactory` (`src/retrieval/factory.py`)
* `GeneratorFactory` (`src/generation/factory.py`)

Each factory uses a class-level dictionary to register concrete classes dynamically (via `register_*`). Swapping implementations is controlled by configuration variables (e.g. `embeddings.provider: sentence-transformers`) read from the global YAML file.

---

## 3. Configuration Management
* **Module:** `src/config.py`
* **Configuration File:** `config/config.yaml`
* The `load_config` method parses YAML. If the file is missing, it falls back to dataclass defaults, ensuring tests can execute offline.

---

## 4. Hybrid Retrieval Component Architecture
The framework incorporates a modular hybrid retrieval system built on clean interface boundaries:
* **BM25Retriever** (`src/retrieval/bm25.py`): Implements `BaseRetriever` to conduct sparse lexical queries. Uses cached document lengths and term-frequencies, lazily rebuilding the index from `vector_store.get_all_documents()` whenever the vector store count changes.
* **HybridRetriever** (`src/retrieval/hybrid.py`): Implements `BaseRetriever` and aggregates `DenseRetriever` and `BM25Retriever` instance references (Dependency Injection). Coordinates query execution in parallel/sequence and routes results to rank fusion.
* **Reciprocal Rank Fusion Helper** (`src/retrieval/rrf.py`): Isolated functional utility executing RRF algorithm logic. Merges candidate document list elements by resolving identical chunks using `chunk_id` and content hash keys.
* **RetrieverFactory Registration**: Extends retriever routing strings to map `"bm25"` and `"hybrid"` keys to their respective class constructors.

