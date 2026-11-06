# Research Methodology Notes

This document summarizes the core research methodologies, design decisions, and experimental parameters implemented in the modular RAG framework. It is intended to support writing the Methodology section of the draft research paper.

---

## 1. Document Segmentation (Chunking Strategy)
The framework supports two distinct document segmentation methodologies:
* **Recursive Character Segmentation:** Splitting is performed iteratively using a list of delimiters (typically `["\n\n", "\n", " ", ""]`). This preserves paragraph structures and sentence coherence, reducing semantic fragmentation.
* **Fixed-Size Chunking:** Splitting is performed strictly based on character counts with a defined sliding overlap window. Used primarily as a baseline comparison.

### Key Hyperparameters:
* **Chunk Size ($C$):** The target character limit per segment. Configured via `chunking.chunk_size` (default: 500 characters).
* **Chunk Overlap ($O$):** The sliding window overlap between adjacent segments to prevent context boundary clipping. Configured via `chunking.chunk_overlap` (default: 50 characters).

---

## 2. Neural Vector Space Representation (Embeddings)
The semantic representation of document chunks maps text to a high-dimensional vector space using pre-trained sentence encoders.
* **Baseline Model:** `all-MiniLM-L6-v2` (384-dimensional dense representation, trained on diverse sentence pairs).
* **Alternative Candidates:** `all-mpnet-base-v2` (768-dimensional, higher retrieval precision), `multi-qa-MiniLM-L6-cos-v1` (specifically optimized for semantic search).
* **Normalization:** Cosine similarity is used as the primary distance metric. Document and query embeddings are L2-normalized upon generation to simplify similarity calculation to a dot product:
  $$\text{Similarity}(A, B) = A \cdot B$$

---

## 3. Retrieval Optimization & Thresholding
Dense retrieval is executed by calculating the cosine similarity between the query embedding and indexed document chunk vectors.
* **Top-K Selection:** Selects the top $K$ chunks (default: 3) with the highest similarity scores.
* **Similarity Thresholding ($T$):** Filter out candidate chunks with similarity scores below $T$ (default: 0.15). This prevents the generator from receiving completely irrelevant noise when queries are out-of-domain.

---

## 4. Grounded Contextual Generation (LLM)
Grounding is enforced by building a structured prompt that feeds the ranked context chunks directly to the model.
* **API Integration:** Google Gemini (`gemini-2.5-flash`) via the `google-genai` SDK.
* **API Safety & Retries:** Implements exponential backoff (base 1.0s, doubling each attempt up to 3 retries) to survive transient rate limits (HTTP 429) or network errors.
* **Context Truncation:** To prevent token budget overflows, the prompt builder automatically trims the input context section if the character count exceeds the model's target context budget, prioritizing higher-ranked chunks.

---

## 5. Hybrid Retrieval Methodology
The framework implements a dense-sparse hybrid retrieval strategy to combine the benefits of dense semantic encoders (capturing synonyms, concepts, and intent) and sparse lexical matchers (capturing exact names, numbers, serial codes, and jargon).
* **Dense Retrieval Pass:** Generates query vector embeddings and conducts cosine similarity search across the index.
* **Sparse Lexical Pass (BM25):** Tokenizes the query and evaluates candidate text chunks using the Okapi BM25 formulation.

---

## 6. Reciprocal Rank Fusion (RRF)
To merge results from disparate score spaces (bounded cosine similarity $[0, 1]$ vs. unbounded BM25 scores $[0, \infty)$) without ad-hoc scaling heuristics, the system implements Reciprocal Rank Fusion (RRF).
For each document $d$ in the union of candidate document sets from dense and sparse retrieval passes, the RRF score is computed as:
$$RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$
where:
* $M$ is the set of retrieval models (Dense and BM25).
* $r_m(d)$ is the rank of document $d$ within the sorted results of model $m$ (1-indexed). If $d$ is not retrieved by model $m$, $r_m(d) = \infty$, mapping the reciprocal rank term to $0$.
* $k$ is a constant smoothing parameter (configured via `retrieval.rrf_k`, default: 60) that prevents high-ranking documents from overly dominating the fused results.
The final fused candidates are sorted by $RRF(d)$ in descending order, with ties resolved lexicographically by document UUID for ranking stability.

