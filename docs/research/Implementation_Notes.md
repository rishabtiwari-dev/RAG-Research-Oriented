# Technical Implementation Notes

This document describes the concrete Python implementations, third-party libraries, and execution details of the RAG framework to support writing the Implementation section of the draft research paper.

---

## 1. Document Ingestion Pipeline
* **PDF Processing:** Implemented page-by-page extraction using `pypdf>=4.0.0`. Each extracted page is converted into a standard `Document` instance containing the raw page content and metadata.
* **Lineage Metadata:** To ensure strict audit trails, every loaded page receives:
  * `document_id`: A unique UUID4 identifier.
  * `filename` / `source`: Native file name and absolute file path.
  * `file_type`: Target extension (`pdf`, `txt`, `md`).
  * `file_size_bytes`: Raw size on disk.
  * `loaded_at`: ISO UTC timestamp.
  * `page_number` / `total_pages`: Positional metrics.

---

## 2. Text Segmentation & Chunking
* **recursive.py:** Subclasses `BaseChunker` and utilizes `RecursiveCharacterTextSplitter` from `langchain-text-splitters`.
* **fixed.py:** Subclasses `BaseChunker` and implements character-level window splits using `CharacterTextSplitter`.
* **Chunk Lineage:** Chunks inherit the parent `document_id` and gain:
  * `chunk_id`: A dedicated UUID4 identifier.
  * `chunk_index` / `total_chunks`: Positioning indices relative to the parent document.
  * `chunk_size` / `chunk_overlap`: Parameter values used during split.
  * `chunking_strategy`: The class name of the active chunker (derived dynamically via `type(self).__name__`).

---

## 3. Vector Representation & Storage
* **sentence_transformer.py:** Extends `BaseEmbedder` and loads Hugging Face models using `sentence-transformers>=3.0.0`.
* **chroma.py:** Concrete implementation of `BaseVectorStore` using `chromadb>=0.6.0`.
  * **Idempotency:** Implemented using ChromaDB's `upsert` API. If a document with an existing `chunk_id` is re-indexed, it is updated in-place, preventing indexing duplication.
  * **Persistent Directory:** All embeddings and document records are serialized to `data/vector_db` via ChromaDB's local filesystem provider.

---

## 4. Dense Retrieval
* **dense.py:** Concrete implementation of `BaseRetriever`.
  1. Receives natural language queries.
  2. Calls `BaseEmbedder.embed_query` to generate a 384-dimensional query vector.
  3. Executes `BaseVectorStore.similarity_search` to query ChromaDB.
  4. Applies distance filtering and returns matching `Document` items containing similarity scores in their metadata.

---

## 5. Telemetry & Execution Summary
* **timing.py:** Centralized profiling utilities.
  * `timed_stage`: Python context manager that computes exact elapsed execution times using `time.perf_counter`.
  * **Memory Reporting:** Utilizes standard `tracemalloc` to query peak RAM allocation during embedding generation and vector database insertion.
  * `PipelineStats`: Collects and aggregates running metrics (QPS, average latencies, embedding throughput).

---

## 6. Hybrid Retrieval Implementation Details
* **BM25 Lexical Scoring (`src/retrieval/bm25.py`):**
  * Parses and tokenizes raw document texts into lists of lowercased alphanumeric word tokens.
  * Calculates term frequencies (TF) per document chunk and global document frequency (DF) per vocabulary term.
  * Computes BM25 parameters: term frequency saturation $k_1$ (default: 1.5) and document length normalization scaling $b$ (default: 0.75).
  * Automatically tracks the collection vector count via `vector_store.count()`. If the indexed count changes, it dynamically triggers `rebuild_corpus()` to read all chunks and recreate the vocabulary term maps.
  * Filters out candidate documents with scores $\le 0.0$ to ensure relevance.
* **Reciprocal Rank Fusion implementation (`src/retrieval/rrf.py`):**
  * Accepts multiple lists of returned documents.
  * Combines ranks by calculating the reciprocal rank score ($1 / (k + rank)$) for each document.
  * Unifies duplicates by preserving the document chunk metadata of the highest-ranked duplicate and summing their individual reciprocal rank scores.
  * Resolves rank ties using the document chunk ID (`chunk_id`) as a tiebreaker to ensure output determinism.

