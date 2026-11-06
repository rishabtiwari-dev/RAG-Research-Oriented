# Engineering Sprint Report: Sprint 08

## Sprint Objective
Build a modular, production-quality Streamlit research dashboard that integrates with the existing RAG backend (Ingestion, Chunking, Embeddings, Vector Store, Retrieval, Generation) to visually demonstrate end-to-end RAG workflows without duplicating backend logic.

## Problem Statement
Command-line verification suites are suitable for developers but make it difficult for external stakeholders (recruiters, research professors, conference attendees) to inspect pipeline behavior, test custom PDF documents, override chunk parameters, or inspect retrieval scores step-by-step. A clean visual demonstration layer was needed.

## Implementation Summary
* **Streamlit Entrypoint (`app/main.py`):** Wires uploader, configuration forms, query execution, latency metric cards, retrieved source citations, and session state logs.
* **Document Ingestion Interface:** Streams uploaded files to a temp disk block and calls the existing loader factory (`PDFLoader`) to load and register file properties.
* **Orchestrator Integration:** Leverages the existing `RAGPipeline` class by passing dynamic `RAGConfig` settings (chunk sizes, overlap parameters, embedding choices, LLM selections) to the factory builder.
* **Observability & Telemetry:** Standardizes metric card renders using the values stored in `RAGResponse.metadata`.

## Files Modified / Added
* **Created:** [app/main.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/app/main.py) (Streamlit dashboard app)
* **Modified:** [requirements.txt](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/requirements.txt) (added `streamlit` and `fpdf2`)
* **Created:** [docs/dashboard.md](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/dashboard.md) (usage documentation)
* **Created:** [scripts/create_sample_pdf.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/scripts/create_sample_pdf.py) (utility to build valid test PDFs)

## Architecture Changes
No architectural changes were introduced. The Streamlit dashboard sits strictly as an interactive consumer layer at the top of the backend hierarchy, satisfying the Dependency Inversion Principle.

## Testing Performed
* Checked module imports on startup.
* Verified PDF upload, chunking, and embedding creation.
* Checked ChromaDB persistence and dense similarity search return.
* Ran the complete E2E 12-step script `tests/test_pipeline.py` and evaluation suite `tests/test_evaluation.py`. All assertions passed cleanly.

## Results
* The framework now spins up a local web server at `http://localhost:8501`.
* Researchers can configure and run queries in real-time, observing the impact of chunk sizes on prompt lengths and retrieval scores.

## Known Limitations
* The generation stage requires a live connection and valid `GEMINI_API_KEY` set as an environment variable. If missing, it fails gracefully with a warning.
* Limited to single-document indexing sessions (uploading a second file clears the current vector database collection to prevent cross-contamination).

## Future Improvements
* Support multi-document indexing and directory parsing via the UI.
* Add conversational memory adapters to support multi-turn RAG chat.

## Contribution to Research Paper & GitHub
Provides the core UI demonstration asset mentioned in section 4 (Evaluation & Tooling) of the draft research paper and acts as the interactive frontpage showcase for the open-source repository.

## Lessons Learned
Lazy initialisation of model weights (in the embedder and LLM SDK) is critical to prevent Streamlit from timing out or hitting memory limit thresholds during start-up.
