# RAG Framework — Architecture & Design Documentation

Covers all six implemented sprints. Updated for Sprint 6.

---

## 1. Full Pipeline Architecture

```
  User Query
       │
       ▼
┌──────────────┐
│  RAGPipeline │  ◄── src/pipeline.py
└──────┬───────┘
       │
       ├─────────────────────────────────────────────┐
       │                                             │
       ▼                                             ▼
┌─────────────────┐                     ┌────────────────────┐
│  DenseRetriever │                     │  GeminiGenerator   │
│  (BaseRetriever)│                     │  (BaseGenerator)   │
└──────┬──────────┘                     └──────────┬─────────┘
       │                                           │
       ├──────────────┐                   returns RAGResponse
       │              │
       ▼              ▼
┌────────────┐  ┌────────────────────┐
│SentenceTrans│  │ ChromaVectorStore  │
│Embedder     │  │ (BaseVectorStore)  │
│(BaseEmbedder)│  └────────────────────┘
└────────────┘
```

**Data flow:**

```
Raw Files
  → DocumentLoaderFactory (ingestion)
  → BaseChunker (chunking)
  → BaseEmbedder (embeddings)
  → BaseVectorStore.add_documents() (indexing)

User Query
  → BaseEmbedder.embed_query()
  → BaseVectorStore.similarity_search()
  → BaseRetriever.retrieve()       — scored, ranked chunks
  → BaseGenerator.generate()       — grounded LLM answer
  → RAGResponse                    — answer + sources + latency
```

---

## 2. Module Map

| Module | Location | Abstraction | Implementation |
|---|---|---|---|
| Ingestion | `src/ingestion/` | `BaseLoader` | `PDFLoader`, `TextLoader`, `MarkdownLoader` |
| Chunking | `src/chunking/` | `BaseChunker` | `FixedChunker`, `RecursiveChunker` |
| Embeddings | `src/embeddings/` | `BaseEmbedder` | `SentenceTransformerEmbedder` |
| Vector Store | `src/vector_store/` | `BaseVectorStore` | `ChromaVectorStore` |
| Retrieval | `src/retrieval/` | `BaseRetriever` | `DenseRetriever` |
| Generation | `src/generation/` | `BaseGenerator` | `GeminiGenerator` |
| Pipeline | `src/pipeline.py` | — | `RAGPipeline` |
| Config | `src/config.py` | — | `RAGConfig`, `load_config()` |
| Exceptions | `src/exceptions.py` | — | `DocumentLoadError`, `EmbeddingError`, … |
| Logger | `src/utils/logger.py` | — | `get_logger()` |

---

## 3. Design Patterns

### Registry-Based Factory (all layers)
```python
# Register a new provider at runtime — zero impact on existing code
VectorStoreFactory.register_vector_store("faiss", FAISSVectorStore)
GeneratorFactory.register_generator("openai", OpenAIGenerator)
RetrieverFactory.register_retriever("hybrid", HybridRetriever)
```

### Dependency Injection (pipeline)
`RAGPipeline` is constructed with injected instances of `BaseRetriever` and
`BaseGenerator`. Swapping Chroma → FAISS or Gemini → OpenAI requires only
changing the factory call at the construction site — the pipeline body is
untouched.

### Lazy Initialisation (embedder, generator)
`SentenceTransformerEmbedder` and `GeminiGenerator` load their weights / create
their SDK clients on first use, not at import time. This keeps startup cheap for
scripts that only test one layer.

### Idempotent Indexing (vector store)
`ChromaVectorStore.add_documents` uses `collection.upsert` so re-indexing the
same document corpus is safe and produces no duplicates.

---

## 4. Metadata Lineage

Every retrieved chunk carries the full audit trail from source file to final answer:

| Field | Set by |
|---|---|
| `document_id` | Ingestion |
| `filename`, `file_type`, `file_size_bytes`, `loaded_at` | Ingestion |
| `chunk_id`, `chunk_index`, `total_chunks` | Chunking |
| `chunk_size`, `chunk_overlap`, `chunking_strategy` | Chunking |
| `chunk_start`, `chunk_end`, `source_length` | Chunking |
| `embedding_model`, `embedding_dimension`, `embedded_at` | Embedding |
| `similarity_score`, `distance`, `retrieval_rank` | Vector Store |
| `retrieved_at`, `collection_name` | Vector Store |
| `retrieval_score`, `retriever_name`, `query` | Retrieval |

---

## 5. Configuration

All tuneable values live in `config/config.yaml`. The `load_config()` function
parses it into a typed `RAGConfig` dataclass; every factory reads from this
object via `RAGPipeline.from_config()`.

---

## 6. Adding a New Provider — Checklist

### New Vector Store (FAISS / Pinecone / Weaviate / Milvus)
1. Create `src/vector_store/faiss.py` subclassing `BaseVectorStore`.
2. Implement: `add_documents`, `similarity_search`, `delete_collection`, `persist`, `count`.
3. `VectorStoreFactory.register_vector_store("faiss", FAISSVectorStore)`
4. Set `vector_store.provider: faiss` in `config.yaml`.

### New Embedding Model (BGE / OpenAI / Cohere)
1. Create `src/embeddings/openai.py` subclassing `BaseEmbedder`.
2. Implement: `embed_documents`, `embed_query`.
3. `EmbeddingFactory.register_embedder("openai", OpenAIEmbedder)`
4. Set `embeddings.provider: openai` in `config.yaml`.

### New Retriever (BM25 Sparse / Hybrid RRF)
1. Create `src/retrieval/hybrid.py` subclassing `BaseRetriever`.
2. Implement `retrieve` combining dense + sparse scores via Reciprocal Rank Fusion.
3. `RetrieverFactory.register_retriever("hybrid", HybridRetriever)`

### New Generator (OpenAI / Anthropic / Ollama)
1. Create `src/generation/openai.py` subclassing `BaseGenerator`.
2. Implement `generate` returning `RAGResponse`.
3. `GeneratorFactory.register_generator("openai", OpenAIGenerator)`

### Cross-Encoder Re-ranking
Insert a `Reranker` step between `retriever.retrieve()` and `generator.generate()` inside `RAGPipeline.query()`. The reranker takes `(query, List[Document])` and returns a re-scored, re-ranked `List[Document]`.

---

## 7. Sprint Status

| Sprint | Module | Status |
|---|---|---|
| 1 | Document Ingestion | ✅ Complete |
| 2 | Chunking Framework | ✅ Complete |
| 3 | Embedding Framework | ✅ Complete |
| 3.5 | Foundation Refactor | ✅ Complete |
| 4 | Vector Store | ✅ Complete |
| 4.5 | Vector Store Upgrades | ✅ Complete |
| 5 | Retrieval Framework | ✅ Complete |
| 5.5 | Foundation (Config/Logger/Exceptions) | ✅ Complete |
| 6 | Generation + RAGPipeline | ✅ Complete |
| 7 | Evaluation (RAGAS) + UI | 🔜 Planned |
