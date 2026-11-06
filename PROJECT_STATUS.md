# Project Status: Modular RAG Research Framework

Current status tracker for development sprints, architecture integration, and publication readiness.

---

## 1. Sprint Progress & Roadmap

| Sprint | Description | Status | Target |
|---|---|---|---|
| **Sprint 1** | Document Ingestion Framework | ✅ Complete | - |
| **Sprint 2** | Chunking Strategies (Fixed, Recursive) | ✅ Complete | - |
| **Sprint 3** | Embedding Framework (SentenceTransformers) | ✅ Complete | - |
| **Sprint 3.5** | Foundation Refactor (UUIDs, timestamps) | ✅ Complete | - |
| **Sprint 4** | Vector Store (ChromaDB Integration) | ✅ Complete | - |
| **Sprint 4.5** | Idempotency & Persistence Upgrades | ✅ Complete | - |
| **Sprint 5** | Retrieval Framework (DenseRetriever) | ✅ Complete | - |
| **Sprint 5.5** | Centralized Config, Logger, and Exception hierarchy | ✅ Complete | - |
| **Sprint 6** | LLM Generation & Pipeline Orchestration | ✅ Complete | - |
| **Sprint 6.5** | Timing Profilers, Metrics and Retry logic | ✅ Complete | - |
| **Sprint 7** | Evaluation Dataset & Metric Scorer | ✅ Complete | - |
| **Sprint 8** | Streamlit Research Dashboard | ✅ Complete | - |
| **Sprint 8.1** | UI Polish, Source Cards & Telemetry Exports | ✅ Complete | - |
| **Sprint 9** | Hybrid Retrieval (BM25 + Dense RAG) | ✅ Complete | - |
| **Sprint X** | Cross-Encoder Re-ranking & Research Baseline Preparation | 📅 Planned | Q3 2026 |


---

## 2. Current Architecture Snapshot

```
User (Streamlit UI)
  └─► app/main.py
       └─► src/pipeline.py (RAGPipeline)
            ├─► Ingestion (src/ingestion/) ➜ PDFLoader, TextLoader
            ├─► Chunking (src/chunking/) ➜ RecursiveCharacterTextSplitter
            ├─► Embeddings (src/embeddings/) ➜ SentenceTransformerEmbedder
            ├─► Vector Store (src/vector_store/) ➜ ChromaVectorStore (Local DB)
            ├─► Retrieval (src/retrieval/) ➜ DenseRetriever, BM25Retriever, HybridRetriever, Reciprocal Rank Fusion (RRF)
            └─► Generation (src/generation/) ➜ GeminiGenerator
```

---

## 3. Repository Statistics & Code Quality
* **Language:** Python 3.10+
* **Dependencies:** `streamlit`, `chromadb`, `sentence-transformers`, `google-genai`, `pyyaml`, `pypdf`, `fpdf2`, `langchain-text-splitters` (all pinned with version constraints in `requirements.txt`).
* **Design Patterns:** Dynamic Runtime Registries (Simple Factory), Dependency Injection, Adapter Pattern.
* **Typing:** Fully type-hinted code across all modules.

---

## 4. Verification & Testing Status
* **End-to-End pipeline verification:** `tests/test_pipeline.py` (12 steps passed).
* **Evaluation benchmark validation:** `tests/test_evaluation.py` (7 tests passed).
* **Hybrid retrieval unit tests:** `tests/test_hybrid.py` (5 tests passed).
* **Local demonstration readiness:** Streamlit app tested locally on `http://localhost:8501`.


---

## 5. Research & Publication Progress
* **Methodology Notes:** Completed in `docs/research/Methodology_Notes.md`.
* **Implementation Notes:** Completed in `docs/research/Implementation_Notes.md`.
* **Architecture Notes:** Completed in `docs/research/Architecture_Notes.md`.
* **Target Publication:** arXiv Preprint / Conference Paper draft.
