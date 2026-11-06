# Sprint 8 — Streamlit Research Dashboard

## Overview

The Sprint 8 dashboard is an interactive demonstration layer that wraps the
entire RAG backend in a clean Streamlit UI.  It is **read-only** with respect
to the backend — it delegates every heavy-lifting step to existing modules:

| UI action | Backend module called |
|---|---|
| Upload & Index | `src.ingestion.loader.DocumentLoaderFactory` → `src.pipeline.RAGPipeline.index_documents()` |
| Ask a question | `src.pipeline.RAGPipeline.query()` |
| Configuration | `src.config.load_config()` + `RAGConfig` dataclasses |
| Statistics | `src.pipeline.RAGPipeline.get_stats()` |

---

## Running the Dashboard

```bash
# From the project root
streamlit run app/main.py
```

The dashboard opens at **http://localhost:8501** by default.

### Environment variables

| Variable | Required | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | Yes (for answer generation) | Authenticates the Google Gemini API |

Set it before launching:

```powershell
# Windows PowerShell
$env:GEMINI_API_KEY = "your-key-here"
streamlit run app/main.py
```

```bash
# Unix / macOS
export GEMINI_API_KEY="your-key-here"
streamlit run app/main.py
```

If the key is absent, the dashboard still works for **retrieval-only** mode —
document upload, indexing, and chunk display all function normally.

---

## Features

### Document Upload
- Drag-and-drop or browse to upload a PDF file.
- File is saved to a temp location, processed by `PDFLoader`, chunked, embedded,
  and stored in ChromaDB — all via the existing pipeline.
- Upload status is shown with a `st.status` progress widget.
- Re-uploading the same file is safely detected and skipped.

### Question Answering
- Large text-area input with an **Ask** button.
- Routed through `RAGPipeline.query()` → `DenseRetriever` → `GeminiGenerator`.
- Answer is displayed in a styled Markdown-rendered box.

### Retrieved Sources
- Each retrieved chunk is shown as a card with:
  - Rank badge and cosine similarity score.
  - Source filename and page number from document metadata.
  - Chunk ID (first 8 chars) from chunk metadata.
  - 300-character snippet of the chunk text.

### Pipeline Metrics
- Five metric tiles: retrieval time, generation time, total time, chunks retrieved, LLM model.
- All values come directly from `RAGResponse.metadata` — no re-computation.

### Sidebar Configuration
- **Chunking**: strategy (Recursive / Fixed), chunk size, chunk overlap.
- **Embedding model**: selectable from three SentenceTransformer variants.
- **Retrieval**: top-K and score threshold sliders.
- **Generation**: LLM model dropdown, temperature slider.
- All selections are passed into `RAGConfig` dataclasses, then into `RAGPipeline`.

### Session Management
- `st.session_state` retains the current pipeline, indexed filename, configuration
  snapshot, and the last 10 Q&A turns.
- Session history is displayed in a collapsible expander.

### Error Handling
Every error path is caught and displayed as a friendly message:

| Error type | Message shown |
|---|---|
| No document uploaded | `st.error` — prompts upload |
| Empty question | `st.warning` |
| DocumentLoadError | `st.error` with the exception message |
| EmbeddingError / VectorStoreError | `st.error` with the exception message |
| RetrievalError (no results) | `st.error` — suggests lowering threshold |
| GenerationError | `st.error` — typically missing API key |
| Any unexpected exception | `st.error` + logger.exception for log trail |

The application **never crashes** — all paths end in a user-visible message.

---

## Architecture Integration

```
User (Browser)
     │
     ▼
app/main.py (Streamlit)
     │
     ├── _build_rag_config()  →  src.config.RAGConfig
     │
     ├── _index_uploaded_file()
     │       │
     │       ├── DocumentLoaderFactory.get_loader()   [ingestion]
     │       ├── RAGPipeline.index_documents()
     │       │       ├── RecursiveChunker / FixedChunker  [chunking]
     │       │       ├── SentenceTransformerEmbedder       [embedding]
     │       │       └── ChromaVectorStore.add_documents() [vector store]
     │       └── returns n_chunks
     │
     └── RAGPipeline.query()
             ├── DenseRetriever.retrieve()    [retrieval]
             └── GeminiGenerator.generate()   [generation]
                     └── returns RAGResponse
```

---

## File Structure

```
app/
└── main.py          ← Sprint 8 dashboard (this sprint)

src/
├── pipeline.py      ← RAGPipeline (Sprint 6.5)
├── config.py        ← RAGConfig + load_config()
├── exceptions.py    ← Error hierarchy
├── ingestion/       ← DocumentLoaderFactory, PDFLoader …
├── chunking/        ← RecursiveChunker, FixedChunker
├── embeddings/      ← EmbeddingFactory, SentenceTransformerEmbedder
├── vector_store/    ← VectorStoreFactory, ChromaVectorStore
├── retrieval/       ← RetrieverFactory, DenseRetriever
├── generation/      ← GeneratorFactory, GeminiGenerator
├── evaluation/      ← Sprint 7 evaluation framework
└── utils/           ← logger, timing
```

---

## Customisation

### Adding a new embedding model
Add the model name string to the `selectbox` list in `_render_sidebar()`.
No backend changes required — the name is passed directly to
`EmbeddingFactory.get_embedder()`.

### Adding a new LLM provider
Register it in `GeneratorFactory`, then add its `model_name` to the
`llm_model` selectbox.

### Extending the sidebar
All sidebar selections flow through the `sidebar` dict returned by
`_render_sidebar()` and into `_build_rag_config()`.  Add a new widget
in the sidebar, add the key to the returned dict, and map it to the
appropriate `RAGConfig` field.
