# Evidence Model Specification (S2.3 / S2.8)

**Status:** Scientifically Frozen (Sprint 2)  
**Schema Version:** `s2.12-v1`  
**Primary Unit:** `(document_id, sentence_id)`  

---

## 1. Ontological Hierarchy

The evidence framework distinguishes four distinct conceptual layers:

```
Level 1: Gold Annotation
   └── (document_title, sentence_id) from benchmark ground truth

Level 2: Canonical Evidence Unit (E_q)
   └── Atomic required evidence unit: e_i = (document_id, sentence_id, text)

Level 3: Canonical Corpus Location
   └── Document text with sentence boundaries and character offsets

Level 4: Retrieval Candidate Unit (C_q)
   └── Candidate chunks c_j retrieved by BM25, Dense, or Hybrid search
```

---

## 2. Core Mathematical Formulations

### 2.1 Deterministic Containment Mapping ($M$)
An evidence unit $e_i$ is mapped to candidate $c_j$ if and only if $c_j$ deterministically contains the complete sentence text:
$$M(e_i) = \{c_j \in C_q : e_i \subseteq c_j\}$$

$$\text{Presence}(e_i, C_q) = 
\begin{cases} 
1 & \exists c_j \in C_q : e_i \subseteq c_j \\ 
0 & \text{otherwise} 
\end{cases}$$

*Rule:* Partial string containment ($e_i \cap c_j \neq \emptyset \text{ but } e_i \not\subseteq c_j$) does **not** count toward primary evidence presence.

### 2.2 Cardinality Invariants
- **One-to-Many:** One evidence unit $e_i$ may occur across multiple retrieved chunks ($|M(e_i)| > 1$). Presence remains $1$, not $|M(e_i)|$.
- **Many-to-One:** One retrieved chunk $c_j$ may contain multiple gold evidence units ($|E(c_j)| > 1$). Coverage counts evidence units individually.

### 2.3 Pre-Reranking Evidence Coverage
$$\text{Coverage}(q, C_q) = \frac{\sum_{e_i \in E_q} \text{Presence}(e_i, C_q)}{|E_q|} = \frac{k_q}{m_q}$$

Coverage is discrete, question-adaptive, and evaluated strictly **before** cross-encoder reranking.

### 2.4 Evidence Distribution Vector
$$P_q = \{\text{Rank}_{pre}(e_i)\}_{e_i \in E_q \cap C_q}, \quad \text{where } \text{Rank}_{pre}(e_i) = \min_{c_j \in M(e_i)} \text{Rank}(c_j)$$

$$\text{NormRank}(e_i) = \frac{\text{Rank}_{pre}(e_i) - 1}{K - 1} \in [0, 1] \quad (\text{for } K > 1)$$

### 2.5 Post-Selection Context Completeness
$$\text{Completeness}(q, F_q) = \frac{\sum_{e_i \in E_q} \mathbf{1}[e_i \subseteq F_q]}{|E_q|}$$

Measured **after** final context selection ($F_q$).

### 2.6 Failure Taxonomy
- **Retrieval Failure:** $e_i \notin C_q$ (evidence was never made available to the reranker).
- **Reranking Failure:** $e_i \in C_q \text{ but } e_i \notin F_q$ (evidence was present, but deprioritized by CE or context budgeting).

---

## 3. Machine-Readable Schema

```json
{
  "evidence_id": "5a8b57f25542995d1e6f1371_e00",
  "question_id": "5a8b57f25542995d1e6f1371",
  "document_id": "doc_Scott_Derrickson",
  "document_title": "Scott Derrickson",
  "sentence_id": 0,
  "text": "Scott Derrickson (born July 16, 1966) is an American director, screenwriter and producer.",
  "source_annotation": "supporting_fact"
}
```
