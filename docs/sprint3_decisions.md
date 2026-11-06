# Sprint 3 — Architecture & Experimental Protocol Decisions

**Research Title:** *Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG*  
**Date:** 2026-10-13  
**Status:** FROZEN FOR SPRINT 3 IMPLEMENTATION  

---

## 1. Decision A — Sentence-Aligned Chunking Strategy

### Context & Problem
In the Sprint 2 frozen substrate, the atomic evidence unit is defined as `(document_id, sentence_id)`. The approved evidence-containment rule requires that a candidate chunk $c_j$ contains evidence unit $e_i$ if and only if the complete canonical sentence text of $e_i$ is contained within $c_j$ after approved whitespace normalization ($e_i \subseteq c_j$). Partial matches do not count.

The existing `RecursiveChunker` (`src/chunking/recursive.py`) splits text at arbitrary character limits (500 chars) using `["\n\n", "\n", " ", ""]`. When an atomic evidence sentence spans a character boundary, it is split across chunks, resulting in neither chunk containing the complete sentence. This produces false-negative retrieval failures ($e \notin C_q$) that are artifacts of chunking rather than retriever failure.

### Approved Resolution
1. **Sentence-Group Chunking Policy:** Implement `SentenceAlignedChunker` (`src/chunking/sentence_aligned.py`) subclassing `BaseChunker`.
2. **Atomic Sentence Preservation:** Group intact canonical sentences toward the configured target chunk size (~500 characters). **Never split an atomic sentence merely to meet the target length.** If an individual atomic sentence exceeds the target character limit (e.g. 620 characters), it remains intact as a single standalone chunk.
3. **Metadata & Lineage Preservation:** Every chunk retains its source `document_id`, the list of contained canonical `sentence_id`s, sentence character spans (`char_start`, `char_end`), `chunk_index`, and deterministic chunk ID (`{doc_id}_c{idx:03d}`).
4. **Index Isolation:** To prevent mutation or corruption of existing vector store data (`data/vector_db`), sentence-aligned indexes must use an independent, dedicated persist directory (`data/vector_db_sentence_aligned`), leaving historical artifacts intact.

---

## 2. Decision B — Candidate Pool Depth $K$ and Final Context Budget $N$

### Context & Problem
The default application configuration (`config/config.yaml`) sets `retrieval.top_k = 3`. For research into multi-hop retrieval and reranking, candidate pools must be deep enough ($K$) to observe evidence coverage variations ($\frac{0}{m}, \dots, \frac{m}{m}$), while the context budget presented to the generator ($N$) must be constrained to reflect realistic LLM prompt budgets ($N \le K$).

### Approved Resolution
1. **Independent Parameters with Hard Invariant:** $K$ (candidate pool depth) and $N$ (selected context budget) are decoupled and independently configurable, with the strict validation constraint:
   $$1 \le N \le K$$
2. **Semantic Distinction:**
   - $K$ counts the number of top retrieval candidates retrieved into the pre-reranking pool $C_q$.
   - $N$ counts the number of candidates selected from $C_q$ and formatted into the generator context window $F_q$.
   - Neither parameter is conflated with character or token truncation limits (`max_context_chars`).
3. **Application Default Preservation:** The baseline application configuration (`config/config.yaml`) remains untouched at `top_k: 3` for general usage.
4. **Provisional Research Defaults:** For Sprint 3 experimental controller configurations:
   - Default Candidate Depth: $K = 20$ (retrieval pool size).
   - Default Context Budget: $N = 5$ (generator context size).
   - Both are fully configurable per run via `ControllerConfig`.

---

## 3. Decision C — No-CE Selection Policy

### Context & Problem
The primary research goal is measuring the marginal downstream value of Cross-Encoder reranking:
$$\Delta_{\text{CE}} = Q_{\text{CE}} - Q_{\text{NoCE}}$$
To ensure an unbiased baseline, the No-CE condition must select its final context from the identical pre-reranking candidate pool $C_q$.

### Approved Resolution
1. **Selection Rule:** The No-CE selection policy (`NoCESelectionPolicy`) selects the first $N$ candidates from $C_q$ strictly according to their original first-stage retrieval rank ($r = 1, \dots, N$).
2. **No Post-Retrieval Score Filtering:** No secondary score thresholding or heuristic filtering is applied during selection.
3. **Immutability Invariant:** Context selection produces an independent, immutable `ContextSelection` object and **never mutates** the underlying `CandidatePool`.
4. **CE Branch Decoupling:** Integration of the neural Cross-Encoder model belongs strictly to Sprint 4. The Sprint 3 controller provides the frozen pool snapshot substrate that the Sprint 4 CE branch will consume.

---

## 4. Decision D — Distractor Pool Universe and Experimental Tracks

### Context & Problem
Investigating evidence coverage requires understanding whether candidate pools are observed naturally from retrievers or constructed synthetically via controlled interventions.

### Approved Resolution
1. **Dual Track Methodology:**
   - **Track 1 (Observational — Primary):** Natural first-stage retrieval over the corpus using Dense, BM25, and Hybrid. Achieved coverage $\frac{k}{m}$ and rank distribution are measured as observational properties of the retriever. Short candidate pools ($|C_q| < K$) are flagged as candidate starvation, not silently padded.
   - **Track 2 (Interventional — Controlled Hypothesis Testing):** Candidate pools deliberately synthesized or reordered to instantiate target coverage levels ($0/m, \dots, m/m$) and rank positions.
2. **Sampling Universe for Track 2 Interventions:**
   - Distractors for interventional pools are sampled strictly from the 8 intra-example HotpotQA distractor paragraphs for that question.
   - If intra-example distractors are insufficient to satisfy $K$, distractors may be sampled from the global corpus, provided the sampling source is explicitly logged in pool metadata.
3. **Explicit Pool Origin Tagging:** Every candidate pool is tagged with its provenance origin:
   - `PoolOrigin.OBSERVATIONAL`
   - `PoolOrigin.INTERVENTIONAL`
   Naturally retrieved pools are never labeled as experimentally manipulated pools, and vice versa.
4. **Infeasibility Reporting:** If a requested experimental condition (e.g. coverage $1.0$ for a question whose gold evidence is missing or cannot fill $K$) is impossible, the controller records the condition as `INFEASIBLE` with structured error codes rather than silently padding or altering the target.
