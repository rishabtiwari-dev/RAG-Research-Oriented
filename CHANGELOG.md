# Changelog

All notable changes to the Modular RAG Research Framework will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [1.2.0] - 2026-08-01
### Added
* Implemented `BM25Retriever` sparse lexical search with non-negative smoothing IDF and auto-corpus rebuilding.
* Created `compute_rrf` rank fusion logic supporting stable ranking, custom smoothing parameters, and duplicate chunk resolution.
* Implemented `HybridRetriever` orchestration class for sequential dense and BM25 candidate retrieval, RRF merging, and score thresholding.
* Extended `RetrieverFactory` and configuration hierarchy (`src/config.py`, `config/config.yaml`) with new parameters: `rrf_k`, `bm25_k1`, `bm25_b`.
* Integrated hybrid sub-metrics (dense hit count, sparse hit count, sub-latencies) in `RAGPipeline.query` response metadata.
* Updated the Streamlit dashboard (`app/main.py`) to include active retrieval strategy selectbox, custom RRF/BM25 parameter inputs, dynamic configuration rebuilding during query execution, and detailed sub-metrics rendering.
* Created unit and regression test suite `tests/test_hybrid.py` for lexical, rank fusion, and hybrid strategies.
* Written detailed sprint, paper, and publication notes under `docs/`.

### Fixed
* Corrected BM25 zero-scoring term query edge cases by filtering non-positive document scores.

---

## [1.1.0] - 2026-07-20
### Added

* Polished CSS layout overrides inside the Streamlit dashboard (`app/main.py`).
* Implemented upgraded source cards displaying filename, page number, similarity scores, chunk indices, character/word length, and chunk ID.
* Added raw document metadata inspector dropdown under retrieved source cards.
* Created "Pipeline Information" panel displaying active hyperparameters and average retrieval/generation execution latencies.
* Created browser download buttons to export conversation history as Markdown or JSON.
* Created browser download buttons to export accumulated telemetry metrics as JSON or CSV.
* Wrote program to generate valid test PDF (`scripts/create_sample_pdf.py`).
* Added Markdown screenshot placeholder files in `docs/screenshots/`.
* Wrote detailed methodology, implementation, and architecture notes in `docs/research/`.
* Documented engineering reports for Sprints 8 and 8.1.

### Fixed
* Suppressed Hugging Face Hub token warning and standard console encoding exceptions during tests.
* Cleaned up temp file deletion trails during document indexing.

---

## [1.0.0] - 2026-07-03
### Added
* Completed Streamlit Research Dashboard (`app/main.py`) to run live RAG queries and index files dynamically.
* Added detailed usage guide (`docs/dashboard.md`).
* Constructed end-to-end `RAGPipeline` class supporting dynamic registry injection and dependency mapping.
* Connected Google Gemini client via `google-genai` SDK.
* Created 12-step verification suite (`tests/test_pipeline.py`) supporting offline mock modes.
* Constructed central YAML parser (`src/config.py`) using `config/config.yaml`.
* Standardized logger (`src/utils/logger.py`) and exception hierarchy (`src/exceptions.py`).
* Built local vector store adapter using `chromadb` with upsert idempotency.
* Completed SentenceTransformers embedder backend supporting Hugging Face model weight caching.
* Constructed ingestion loaders for PDF, plain text, and Markdown formats.
* Written segmentation chunkers supporting Fixed-Size and Recursive text splits.
* Built Sprint 7 evaluation framework (`src/evaluation/`) supporting custom metrics (Precision@K, Recall@K, MRR, nDCG, Token Overlap F1) and dataset formats (CSV, JSON, JSONL).
* Added automated evaluation validation runner (`tests/test_evaluation.py`).

---

## [0.1.0] - 2026-06-20
### Added
* Initial project setup.
* Basic abstract interfaces for Loader, Chunker, and VectorStore classes.
* Requirements manifest.
