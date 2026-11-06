# Research-Oriented Retrieval-Augmented Generation (RAG) Framework

A modular, production-ready, and research-grade Retrieval-Augmented Generation (RAG) framework built with strict adherence to SOLID principles, dependency injection, and factory patterns. This repository acts as a foundation for domain-specific RAG research, conference demonstrations, and pipeline evaluation.

---

## 🔬 Research Motivation & Goals
Standard RAG frameworks are often monolithic, hide execution details, and are difficult to benchmark or inspect step-by-step. This framework is designed from the ground up to support:
1. **Granular Observability:** Timing and memory footprint measurement for every stage.
2. **Flexible Swapping:** Zero-impact swapping of any layer (Embedders, Vector Databases, Retrievers, LLMs) using strict interfaces.
3. **Rigorous Evaluation:** Embedded support for custom precision/recall metrics and soft RAGAS integration for LLM-based verification.
4. **Reproducibility:** A YAML configuration system that version-controls parameters like chunk boundaries, model parameters, and score thresholds.

---

## 🎨 Interactive Research Dashboard
The framework includes a high-performance Streamlit application (`app/main.py`) which exposes the entire pipeline visually for professors, recruiters, and demonstration audiences.

### Main Dashboard Interface
![Dashboard Home](docs/screenshots/dashboard_home.png)

### Features:
* **Interactive Upload & Indexing:** Direct PDF upload with a multi-step indexing pipeline tracker.
* **Granular Telemetry Panel:** Real-time metrics detailing exact retrieval times, generation times, and chunk characteristics.
* **Pipeline Configuration Panel:** Exposes current active settings, active models, and pipeline metadata (`v1.0.0`).
* **Source Citations Card:** Polished presentation of text snippets, rank, cosine similarity score, character/word length, chunk IDs, and raw document metadata.
* **Export Utilities:** Download current conversation history (Markdown/JSON) and query telemetry (JSON/CSV) directly from the browser.

---

## 🏗️ Architecture & Module Design

### 1. Overall RAG Pipeline Lifecycle
This sequence documents how documents are ingested and stored, and how user queries are routed.

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant App as app/main.py (Streamlit)
    participant Pipe as src/pipeline.py (RAGPipeline)
    participant VS as src/vector_store/ (ChromaVectorStore)
    participant Ret as src/retrieval/ (DenseRetriever)
    participant Gen as src/generation/ (GeminiGenerator)

    Note over User, VS: Document Indexing Phase
    User->>App: Upload PDF & click Index
    App->>Pipe: index_documents(file_path)
    Pipe->>Pipe: Ingest, Chunk & Embed
    Pipe->>VS: add_documents(List[Document])
    VS-->>App: Indexing complete (total_chunks)

    Note over User, Gen: Query & Generation Phase
    User->>App: Input question & click Ask
    App->>Pipe: query(question)
    Pipe->>Ret: retrieve(question)
    Ret->>VS: similarity_search(query_embedding)
    VS-->>Ret: list of raw relevant chunks
    Ret-->>Pipe: filter & rank relevant chunks
    Pipe->>Gen: generate(question, context_documents)
    Gen->>Gen: Build prompt & call Gemini API
    Gen-->>Pipe: RAGResponse (answer + metadata)
    Pipe-->>App: Display response + source cards + latency metrics
```

### 2. Module Class Architecture
This diagram illustrates the interface contract boundaries matching SOLID principles.

```mermaid
classDiagram
    class BaseLoader {
        <<interface>>
        +load(file_path: Path) List[Document]
    }
    class BaseChunker {
        <<interface>>
        +split_documents(docs: List[Document]) List[Document]
    }
    class BaseEmbedder {
        <<interface>>
        +embed_documents(docs: List[Document]) List[Document]
        +embed_query(query: str) List[float]
    }
    class BaseVectorStore {
        <<interface>>
        +add_documents(docs: List[Document])
        +similarity_search(emb: List[float], k: int) List[Document]
    }
    class BaseRetriever {
        <<interface>>
        +retrieve(query: str, k: int) List[Document]
    }
    class BaseGenerator {
        <<interface>>
        +generate(query: str, contexts: List[Document]) RAGResponse
    }

    BaseLoader <|-- PDFLoader
    BaseChunker <|-- RecursiveChunker
    BaseEmbedder <|-- SentenceTransformerEmbedder
    BaseVectorStore <|-- ChromaVectorStore
    BaseRetriever <|-- DenseRetriever
    BaseRetriever <|-- BM25Retriever
    BaseRetriever <|-- HybridRetriever
    BaseGenerator <|-- GeminiGenerator


    class RAGPipeline {
        +retriever: BaseRetriever
        +generator: BaseGenerator
        +vector_store: BaseVectorStore
        +index_documents(source)
        +query(question) RAGResponse
    }

    RAGPipeline --> BaseRetriever
    RAGPipeline --> BaseGenerator
    RAGPipeline --> BaseVectorStore
```

---

## 📁 Project Structure

```
.
├── app/
│   └── main.py                     # Streamlit Research Dashboard
├── config/
│   └── config.yaml                 # Global Configuration file
├── data/
│   ├── benchmarks/                 # Ground-truth QA datasets
│   ├── evaluation/                 # Metric export reports
│   └── raw/                        # Source PDF/txt directory
├── docs/
│   ├── screenshots/                # Screenshot placeholders
│   ├── research/                   # Publication methodology notes
│   ├── sprints/                    # Engineering Sprint reports
│   ├── architecture.md             # In-depth module documentation
│   └── dashboard.md                # Dashboard configuration guide
├── src/
│   ├── chunking/                   # Segmenters (Recursive, Fixed)
│   ├── embeddings/                 # Embedder factory & implementations
│   ├── evaluation/                 # Evaluation dataset & metrics modules
│   ├── generation/                 # LLM generation adapters (Gemini)
│   ├── ingestion/                  # PDF/Text/Markdown file loaders
│   ├── retrieval/                  # Retrievers (Dense, Hybrid)
│   ├── utils/                      # Logger and execution timing
│   ├── vector_store/               # Vector Store (ChromaDB)
│   ├── config.py                   # Config parser
│   ├── exceptions.py               # Custom Exception hierarchy
│   └── pipeline.py                 # RAG orchestrator pipeline
├── tests/
│   ├── test_pipeline.py            # End-to-end 12-step verification suite
│   └── test_evaluation.py          # Benchmark runner verification
├── requirements.txt                # Pinned framework dependencies
└── CHANGELOG.md                    # Keep a Changelog archive
```

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/rishabtiwari-dev/Research-Oriented-RAG-System.git
   cd Research-Oriented-RAG-System
   ```

2. **Set up virtual environment & install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables:**
   A `GEMINI_API_KEY` is required for the LLM generation phase.
   ```bash
   # Windows PowerShell
   $env:GEMINI_API_KEY="your-gemini-api-key"
   
   # Unix/macOS
   export GEMINI_API_KEY="your-gemini-api-key"
   ```

---

## 🚀 Running the System

### 1. Launching the Interactive Dashboard
To launch the presentation and demonstration dashboard:
```bash
streamlit run app/main.py
```
Open your browser to `http://localhost:8501`.

### 2. Running E2E Verification Tests
To verify pipeline orchestration and print a 12-step validation report:
```bash
python tests/test_pipeline.py
```

### 3. Running Evaluation Benchmarks
To run the automated benchmark scoring suite and output metrics to JSON/CSV:
```bash
python tests/test_evaluation.py
```

---

## 📊 Example Workflow
1. **Upload & Index:** Upload a research paper (e.g. `data/raw/sample.pdf`) using the dashboard sidebar.
2. **Observe Telemetry:** Expose the "Pipeline Information" panel to check the active model (`all-MiniLM-L6-v2`) and the resulting chunk breakdown.
3. **Query:** Pose questions to the LLM judge.
4. **Export:** Export conversation history as Markdown or JSON and export metrics as a CSV spreadsheet containing exact latency profiles.

---

## 🗺️ Future Research Roadmap
* [x] **Hybrid Retrieval:** Integration of BM25 lexical retriever coupled with Reciprocal Rank Fusion (RRF).
* [ ] **Cross-Encoder Re-ranking:** Adding a neural re-ranking layer to prioritize top candidate chunks.
* [ ] **Multi-vector Indexing:** Indexing parent documents with child sub-chunks to resolve retrieval resolution mismatches.
* [ ] **RAGAS LLM-Judges:** Activating automatic evaluation dataset generation using the Gemini API.


---

## 🤝 Acknowledgements
Special thanks to the Google DeepMind team and the creators of Streamlit, ChromaDB, and Hugging Face for enabling research-grade open-source toolkits.
