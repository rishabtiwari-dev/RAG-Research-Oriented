# Sprint 9 Engineering Report: Hybrid Retrieval Framework

## 🎯 Sprint Goal
The objective of Sprint 9 was to implement a production-ready, highly modular dense-sparse Hybrid Retrieval framework. This framework couples the conceptual/semantic search capabilities of dense vector embeddings with the keyword/lexical recall of BM25 (Okapi formulation) using Reciprocal Rank Fusion (RRF), establishing a publication-ready baseline.

---

## 🏗️ Architecture & Component Design
The Sprint 9 implementation introduces three key retrieval classes and a rank fusion utility following the established Clean Architecture guidelines and SOLID principles:

```
                  ┌───────────────────────┐
                  │     BaseRetriever     │
                  └───────────┬───────────┘
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
┌───────────────────┐ ┌───────────────┐ ┌───────────────────┐
│  DenseRetriever   │ │ BM25Retriever │ │  HybridRetriever  │
└─────────┬─────────┘ └───────┬───────┘ └─────────┬─────────┘
          │                   │                   │
          ▼                   ▼                   │
    ┌───────────┐       ┌───────────┐             │
    │ ChromaDB  │       │ Vocabulary│             │
    │VectorStore│       │   Stats   │             │
    └───────────┘       └───────────┘             │
          ▲                   ▲                   │
          │                   │                   │
          └───────────────────┴─── (RRF Fusion) ◄─┘
```

1. **`BM25Retriever` (`src/retrieval/bm25.py`):**
   * Executes sparse lexical retrieval using term-frequency and document-frequency statistics computed locally.
   * Auto-synchronizes with the vector store database dynamically: queries `vector_store.count()` and triggers `rebuild_corpus()` if new documents were indexed.
2. **`Reciprocal Rank Fusion` (`src/retrieval/rrf.py`):**
   * Merges parallel retrieval candidate lists using reciprocal ranking metrics.
   * Resolves duplicate candidates by keeping the highest-ranked chunk metadata and combining scores.
3. **`HybridRetriever` (`src/retrieval/hybrid.py`):**
   * Coordinates execution of dense and BM25 search passes.
   * Collects telemetry data including sub-stage latency metrics and hit counts.
4. **`RetrieverFactory` (`src/retrieval/factory.py`):**
   * Dynamically registers and exposes `"dense"`, `"bm25"`, and `"hybrid"` configurations at runtime.

---

## 📁 Files Modified & Created

* **[NEW]** [bm25.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/src/retrieval/bm25.py) — Lexical sparse search retriever.
* **[NEW]** [rrf.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/src/retrieval/rrf.py) — Rank fusion utility.
* **[NEW]** [hybrid.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/src/retrieval/hybrid.py) — Dense-sparse fusion coordinator.
* **[NEW]** [test_hybrid.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/tests/test_hybrid.py) — Unit, integration, and edge-case validation suite.
* **[MODIFY]** [factory.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/src/retrieval/factory.py) — Expanded registration mappings.
* **[MODIFY]** [base.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/src/vector_store/base.py) — Added `get_all_documents` abstract contract.
* **[MODIFY]** [chroma.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/src/vector_store/chroma.py) — Implemented `get_all_documents` returning all stored document chunks with metadata from ChromaDB.
* **[MODIFY]** [pipeline.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/src/pipeline.py) — Integrated factory arguments and telemetry metadata enrichment.
* **[MODIFY]** [main.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/app/main.py) — Added interactive dashboard sidebar controls, dynamic retriever configuration rebuilding, and conditional sub-metrics display.
* **[MODIFY]** [config.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/src/config.py) & [config.yaml](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/config/config.yaml) — Wired up parameters `Strategy`, `rrf_k`, `bm25_k1`, and `bm25_b`.
* **[MODIFY]** [PROJECT_STATUS.md](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/PROJECT_STATUS.md) & [CHANGELOG.md](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/CHANGELOG.md) — Progress updates.

---

## 🛠️ Implementation Details

### BM25 Formulation
The lexical search score for document $D$ given query $Q$ with tokens $q_i$ is computed as:
$$\text{Score}(D, Q) = \sum_{q_i \in Q} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
Smoothing is applied to the Inverse Document Frequency (IDF) to avoid negative scoring on terms appearing in more than half of the corpus documents:
$$\text{IDF}(q_i) = \ln\left(\frac{N - n(q_i) + 0.5}{n(q_i) + 0.5} + 1\right)$$

### Reciprocal Rank Fusion (RRF)
Ensures ranking combination with mathematical bounds without direct score scaling heuristics:
$$RRF\_Score(d \in D) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$
where $k = 60$ acts as the smoothing constant.

---

## 🧪 Testing Summary
Automated unit tests were established in [test_hybrid.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/tests/test_hybrid.py), covering:
1. **Tokenization:** Validating case folding and alphanumeric cleaning.
2. **BM25 Scoring:** Verifying correctness of TF-IDF bounds.
3. **RRF Mathematics:** Validating the merge process, rank order, and score updates.
4. **Edge Cases:** Empty query strings, completely unmatched queries (filtering out documents with score $\le 0.0$), and empty index states.
5. **Factory Initialization:** Ensuring clean instantiation of all registered retriever strategies.

*Status: All tests passed successfully.*

---

## 💡 Challenges & Engineering Decisions
* **Mismatched Score Spaces:** Standard similarity scores range from $[0, 1]$ (cosine distance), while BM25 yields unbounded values. RRF solves this by operating solely on document index ranks, completely bypassing direct score comparison.
* **Corpus Out-of-Sync:** BM25 statistics become stale when new files are uploaded. The `BM25Retriever` solves this lazily by querying the database document count during each search and rebuilding vocabulary maps if mismatch occurs.
* **Zero-Score Irrelevance:** Querying terms completely absent from the vocabulary resulted in all documents scoring $0.0$. We introduced a filter discarding scores $\le 0.0$ to ensure irrelevant queries return empty results.

---

## 🚀 Research & Paper Contribution
This implementation bridges the gap between basic vector databases and enterprise search by deploying lexical-semantic pipelines. It serves as an empirical foundation for evaluation benchmarks comparing Dense vs. Sparse vs. Hybrid retrieval schemes under varying chunk sizes and thresholds.

## 🗺️ Next Steps (Sprint X)
The next development milestone is **Sprint X: Cross-Encoder Re-ranking & Research Baseline Preparation**. This will involve introducing neural cross-encoders to re-rank candidate documents retrieved during the hybrid stage, enhancing precision.
