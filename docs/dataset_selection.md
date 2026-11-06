# Dataset Candidate Evaluation & Selection (S2.1 / S2.2)

**Status:** Scientifically Frozen (Sprint 2)  
**Primary Experimental Dataset:** HotpotQA (`dev_distractor` v1.0)  
**Secondary Benchmark Comparator:** 2WikiMultiHopQA (`dev` v1.0)  
**Reserved Benchmarks:** QASC, IIRC  

---

## 1. Evaluation Objective

To establish a reliable, reproducible, and leakage-safe experimental substrate for our core research question:
$$\text{How does the pre-reranking evidence state affect the downstream value of cross-encoder reranking in multi-hop RAG?}$$

The candidate dataset must support controlled manipulation of **evidence coverage** and **evidence distribution** before cross-encoder reranking, rather than generic single-hop retrieval.

---

## 2. Evaluation Criteria & Candidate Matrix

| Criterion | HotpotQA | 2WikiMultiHopQA | QASC | IIRC |
|---|---|---|---|---|
| **Multi-hop reasoning** | Yes (Bridge & Comparison) | Yes (Structured multi-hop) | Yes (2-step facts) | Yes (Reading comprehension) |
| **Explicit gold evidence** | Yes (`supporting_facts`) | Yes (`supporting_facts` + `evidences`) | Yes | Partial |
| **Evidence granularity** | Sentence-level `(title, sent_id)` | Sentence-level `(title, sent_id)` | Sentence-level | Sub-document spans |
| **Corpus structure** | Wikipedia articles | Wikipedia articles | Fact sentences | Wikipedia documents |
| **Task format** | Open-ended QA | Open-ended QA | Multiple Choice | Free-form / extractive |
| **Natural distractors** | Yes (TF-IDF retrieved distractors) | Yes (Context non-supporting) | Yes | Yes |
| **Evidence diversity** | High (2, 3, 4, 5+ facts) | Bimodal (2 or 4 facts) | Fixed (2 facts) | Variable |
| **Fit to RAG pipeline** | Excellent | Excellent | Moderate | Moderate |
| **Shortcut sensitivity** | Known (mitigated via evidence metrics)| Documented in later audits | Task-specific | Task-specific |
| **S2.1 Verdict** | **Selected Primary** | **Selected Comparator** | Reserve | Reserve |

---

## 3. Empirical Dataset Comparison (Computed from Raw Files)

All figures below are calculated directly from raw benchmark files stored in `data/raw/benchmarks/`:

| Metric | HotpotQA (`dev_distractor`) | 2WikiMultiHopQA (`dev`) |
|---|---|---|
| **Total Questions** | 7,405 | 12,576 |
| **Yes/No Questions (%)** | 6.19% | 10.30% |
| **Context Paragraphs / Question** | 9.953 (min: 2, max: 10) | 10.000 |
| **Context Sentences / Question** | 41.389 (min: 2, max: 147) | 31.878 |
| **Mean Gold Supporting Sentences ($|E_q|$)** | **2.431** (std: 0.711, max: 8) | **2.440** (std: 0.830, max: 6) |
| **2 Supporting Facts (%)** | 67.39% (4,990 questions) | 77.97% (9,805 questions) |
| **3 Supporting Facts (%)** | **23.96% (1,774 questions)** | **0.16% (20 questions)** |
| **4 Supporting Facts (%)** | **7.25% (537 questions)** | **21.78% (2,739 questions)** |
| **5+ Supporting Facts (%)** | 1.40% (104 questions) | 0.10% (12 questions) |
| **Gold Evidence Titles / Question** | 2.000 (100% multi-document) | 2.438 (100% multi-document) |
| **Mean Evidence Density ($|E_q| / \text{Sents}$)** | 0.0637 (median: 0.0571) | 0.0765 |
| **Mean Evidence Sentence Length (words)**| 23.69 | ~25.0 |

---

## 4. Scientific Justification for Primary Selection

1. **Evidence-Count Diversity:**  
   While 2WikiMultiHopQA possesses a larger proportion of 4-evidence questions (21.78% vs. 7.25%), its 3-evidence population is virtually non-existent (0.16%). HotpotQA contains substantial representation across both 2-evidence (67.39%), 3-evidence (23.96%), and 4+-evidence (8.65%) questions, allowing our experimental controller to evaluate multiple natural coverage strata ($0/2, 1/2, 2/2$; $0/3, 1/3, 2/3, 3/3$; $0/4, 1/4, 2/4, 3/4, 4/4$) without selection bias.
2. **Corpus & Distractor Environment:**  
   HotpotQA provides an average of 41.389 sentences across 10 paragraphs per question, yielding a realistic local distractor density (~93.6% non-gold content). The distractors were originally mined via bigram TF-IDF, offering realistic lexical competition for both dense and sparse retrievers.
3. **Established Research Baseline:**  
   HotpotQA is the canonical benchmark across the multi-hop RAG literature. Operating on HotpotQA maximizes comparability with prior studies while testing our novel candidate gap: isolating the pre-reranking evidence state.
4. **Shortcut Safeguards:**  
   Known shortcut concerns in HotpotQA (where models exploit superficial lexical matches) are strictly countered by our protocol: answer accuracy is never evaluated in isolation; it is paired with evidence completeness ($\frac{|E_q \cap F_q|}{|E_q|}$), evidence displacement, and ranking movement.
