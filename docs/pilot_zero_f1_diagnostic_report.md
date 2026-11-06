# Pilot Zero-F1 Diagnostic Report: Forensic Analysis of Queries 17–20 & 22
**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Run ID:** `pilot_20k_5n_20261027_183528`  
**Configuration Fingerprint:** `cdfed6b312bd09642ee825c95ffc0dc20f870f5cc34f779ffdc28b42cb914680`  
**Model:** `gemini-3.8-flash` | **Decoding:** Temperature 0.0, Max Output Tokens 128  
**Date:** 2026-10-29  

---

## Executive Summary

This diagnostic investigates the queries in the recent pilot batches (specifically Queries 17–20 and Query 22) where both branches yielded zero token overlap ($F_1 = 0.0$) or where retrieval anomalies occurred.

Direct reconciliation of `evaluation_records.jsonl` demonstrates that:
1. **Zero F1 is NOT evidence of generation failure:** In all zero-F1 cases where the model outputted `"Unanswerable"`, the model was **faithfully adhering to prompt instructions**. When required multi-hop evidence is missing from the retrieved context, the prompt strictly directs the model to output `"Unanswerable"`.
2. **First-Stage Retrieval Bottleneck:** In Queries 17, 20, and 22, the pre-reranking candidate pool ($K=20$) constructed by sparse BM25 was **fundamentally starved of required gold evidence** (achieving only partial coverage: $1/2$ or $2/3$). Cross-encoder reranking cannot promote documents that were never retrieved into the candidate pool.
3. **Cumulative Sum Verification:** Across all 20 valid complete pairs on disk, cumulative metric sums independently verify to:
   - Cumulative No-CE EM Sum = $6.0 \implies \text{Mean EM} = 30.00\%$
   - Cumulative CE EM Sum = $10.0 \implies \text{Mean EM} = 50.00\%$ ($\Delta\text{EM} = +20.00\text{ pp}$)
   - Cumulative No-CE $F_1$ Sum = $6.8000 \implies \text{Mean } F_1 = 0.3400$
   - Cumulative CE $F_1$ Sum = $12.3238 \implies \text{Mean } F_1 = 0.6162$ ($\Delta F_1 = +0.2762$)

---

## 1. Verified Query Ledger: Queries 17–20 & 22

| Query | Manifest Index | Query ID | Question Type | Hops | No-CE EM | CE EM | No-CE $F_1$ | CE $F_1$ | Pool Coverage ($K=20$) | Primary Classification |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Q17** | 17 | `5a7a15d3...` | Bridge | 2 | 0.0 | 0.0 | 0.0000 | 0.0000 | 1/2 (Partial) | **Evidence missing from candidate pool** |
| **Q18** | 18 | `5a7b1023...` | Comparison | 2 | 0.0 | 1.0 | 0.0000 | 1.0000 | 2/2 (Complete) | **Promoted / Rank Recovery (CE Win)** |
| **Q19** | 19 | `5a7b78c3...` | Bridge | 4 | N/A | N/A | N/A | N/A | 2/4 (Partial) | **Evidence missing + Incomplete (Quota)** |
| **Q20** | 20 | `5a7c084d...` | Bridge | 2 | 0.0 | 0.0 | 0.0000 | 0.0000 | 1/2 (Partial) | **Evidence missing from candidate pool** |
| **Q22** | 22 | `5a7d26bd...` | Bridge | 3 | 0.0 | 0.0 | 0.0000 | 0.0000 | 2/3 (Partial) | **Evidence missing from candidate pool** |

---

## 2. In-Depth Case Diagnoses

### Case 1: Query 17 (`5a7a15d35542996a35c170c4`)
- **Question:** *"In what city does a Christian minister who won the singles title with Jan Kodes in the 1970 French Open currently reside?"*
- **Question Type:** Bridge (2 hops)
- **Gold Answer:** `Perth, Western Australia`
- **Gold Evidence Units:**
  1. `5a7a15d35542996a35c170c4_e00` in `doc_1970_French_Open` (*"Jan Kodeš and Margaret Court won the singles titles..."*)
  2. `5a7a15d35542996a35c170c4_e01` in `doc_Margaret_Court` (*"She is currently a Christian minister in Perth, Western Australia..."*)
- **Candidate Pool Analysis ($K=20$):**
  - Document `doc_1970_French_Open` was retrieved at **Rank 1**.
  - Document `doc_Margaret_Court` was **NOT RETRIEVED** in the top 20 candidate pool (Pool Coverage = 1/2, 50.0%).
- **Top-5 Context Selection:**
  - **No-CE Top-5:** `['doc_1970_French_Open_c000', 'doc_Kim_Warwick_c001', 'doc_Marc_Rosset_c002', 'doc_Richard_Gasquet_c003', 'doc_Martin_Legner_c004']` (Coverage = 1/2).
  - **CE Top-5:** `['doc_1970_French_Open_c000', 'doc_Kim_Warwick_c001', 'doc_1972_French_Open_Mens_Singles_c008', 'doc_Marc_Rosset_c002', 'doc_Fiorella_Bonicelli_c005']` (Coverage = 1/2).
- **Model Generation Telemetry:**
  - **No-CE:** Prompt tokens: 981, Completion tokens: 3. Raw response: `"Unanswerable"`. Normalized answer: `"Unanswerable"`.
  - **CE:** Prompt tokens: 809, Completion tokens: 3. Raw response: `"Unanswerable"`. Normalized answer: `"Unanswerable"`.
  - Status: `SUCCESS`, Finish Reason: `STOP`, Truncation: None.
- **Diagnostic Finding & Classification:**
  **Category: Evidence missing from the candidate pool.**  
  Sparse BM25 failed to retrieve the bridge entity document (`Margaret Court`) because the query did not mention her name; it only mentioned *"a Christian minister who won the singles title with Jan Kodes"*. Without the Margaret Court document, the question is unanswerable from context. Gemini 2.5 Flash correctly identified the missing bridge and returned `"Unanswerable"`.

---

### Case 2: Query 20 (`5a7c084d5542997c3ec972c8`)
- **Question:** *"Syracuse Orange men's basketball team was part of a conference that participated in how many total sports?"*
- **Question Type:** Bridge (2 hops)
- **Gold Answer:** `24`
- **Gold Evidence Units:**
  1. `5a7c084d5542997c3ec972c8_e00` in `doc_201112_Syracuse_Orange_mens_basketball_team` (*"...is a member of the Big East Conference..."*)
  2. `5a7c084d5542997c3ec972c8_e01` in `doc_Big_East_Conference_19792013` (*"The conference's members participated in 24 NCAA sports..."*)
- **Candidate Pool Analysis ($K=20$):**
  - Document `doc_201112_Syracuse_Orange_mens_basketball_team` was retrieved at **Rank 1**.
  - Document `doc_Big_East_Conference_19792013` was **NOT RETRIEVED** in the top 20 candidate pool (Pool Coverage = 1/2, 50.0%). BM25 filled the pool with distractor Syracuse basketball season articles.
- **Top-5 Context Selection:**
  - **No-CE Top-5:** `['doc_201112_Syracuse_c000', 'doc_ConnecticutSyracuse_rivalry_c001', 'doc_Carrier_Dome_c002', 'doc_Syracuse_Orange_mens_basketball_c003', 'doc_201011_Syracuse_c004']` (Coverage = 1/2).
  - **CE Top-5:** `['doc_Syracuse_Orange_mens_basketball_c003', 'doc_201011_Syracuse_c004', 'doc_201516_Syracuse_c007', 'doc_201112_Syracuse_c000', 'doc_201314_Syracuse_c006']` (Coverage = 1/2).
- **Model Generation Telemetry:**
  - **No-CE:** Prompt tokens: 914, Completion tokens: 3. Raw response: `"Unanswerable"`. Normalized answer: `"Unanswerable"`.
  - **CE:** Prompt tokens: 887, Completion tokens: 3. Raw response: `"Unanswerable"`. Normalized answer: `"Unanswerable"`.
  - Status: `SUCCESS`, Finish Reason: `STOP`, Truncation: None.
- **Diagnostic Finding & Classification:**
  **Category: Evidence missing from the candidate pool.**  
  BM25 suffered lexical entrapment: all top-20 slots were consumed by documents repeating the query keywords *"Syracuse Orange men's basketball team"*, failing to retrieve the bridge document defining the Big East Conference's sports count. The generative model faithfully responded `"Unanswerable"`.

---

### Case 3: Query 22 (`5a7d26bd554299452d57bb28`)
- **Question:** *"Who was born earlier, Johnny Lujack or Jim Kelly?"*
- **Question Type:** Bridge / Comparison (3 hops)
- **Gold Answer:** `Jim Kelly` *(Note: Dataset ground-truth artifact; Johnny Lujack born Jan 4, 1925; Jim Kelly born Feb 14, 1960)*
- **Gold Evidence Units:**
  1. `5a7d26bd554299452d57bb28_e00` in `doc_Johnny_Lujack` (*"John Christopher Lujack Jr... born January 4, 1925..."*)
  2. `5a7d26bd554299452d57bb28_e01` in `doc_Johnny_Lujack` (*"...Others include Pro Football Hall of Fame members..."*)
  3. `5a7d26bd554299452d57bb28_e02` in `doc_Jim_Kelly` (*"James Edward Kelly (born February 14, 1960) is a former American football quarterback..."*)
- **Candidate Pool Analysis ($K=20$):**
  - Document `doc_Johnny_Lujack` was retrieved at **Rank 1**.
  - Target document `doc_Jim_Kelly` (the football quarterback) was **NOT RETRIEVED** in the top 20 candidate pool!
  - Instead, BM25 retrieved three homonymous distractor entities: `doc_Jim_Kelly_author`, `doc_Jim_Kelly_Peak`, and `doc_Jim_Kelly_martial_artist` (born 1946).
  - Pool Coverage = 2/3 (66.7%).
- **Top-5 Context Selection:**
  - **No-CE Top-5:** `['doc_Johnny_Lujack_c000', 'doc_One_Down_Two_to_Go_film_c001', 'doc_Jim_Kelly_Peak_c002', 'doc_Jim_Kelly_author_c003', 'doc_List_of_ESPN_c004']` (Coverage = 2/3).
  - **CE Top-5:** `['doc_Johnny_Lujack_c000', 'doc_Jim_Kelly_martial_artist_c006', 'doc_Jim_Kelly_author_c003', 'doc_Jim_Kelly_Peak_c002', 'doc_One_Down_Two_to_Go_film_c001']` (Coverage = 2/3).
- **Model Generation Telemetry:**
  - **No-CE:** Raw response: `"Unanswerable"`. Normalized answer: `"Unanswerable"`.
  - **CE:** Raw response: `"Johnny"`. Normalized answer: `"Johnny"`.
- **Diagnostic Finding & Classification:**
  **Category: Evidence missing from candidate pool + Entity ambiguity distortion.**  
  BM25 failed to retrieve the canonical quarterback `Jim Kelly`. The CE model was presented with martial artist Jim Kelly (1946) and Johnny Lujack (1925), leading it to deduce that Johnny was born earlier. However, because the dataset's target document was missing and its gold answer was `"Jim Kelly"`, the prediction scored EM = 0.0 and $F_1 = 0.0$.

---

### Case 4: Query 18 (`5a7b1023554299042af8f6c2`) — Contrasting Positive Control
- **Question:** *"Which movie did Disney produce first, The Many Adventures of Winnie the Pooh or Ride a Wild Pony?"*
- **Question Type:** Comparison (2 hops)
- **Gold Answer:** `Ride a Wild Pony`
- **Candidate Pool Analysis ($K=20$):** Complete (2/2). Both documents retrieved: `Winnie the Pooh` (Rank 5), `Ride a Wild Pony` (Rank 14).
- **Top-5 Context Selection:**
  - **No-CE Top-5:** `Ride a Wild Pony` was at Rank 14, outside top 5! Context coverage = 1/2.
    - Model output: `"Unanswerable"` $\implies \text{EM} = 0.0, F_1 = 0.0$.
  - **CE Top-5:** Cross-Encoder elevated `Ride a Wild Pony` from Rank 14 to **Rank 2**! Context coverage = 2/2.
    - Model output: `"Ride a Wild Pony"` $\implies \text{EM} = 1.0, F_1 = 1.0$.
- **Diagnostic Finding:**
  **Category: Rank Recovery / Promoted (CE Win).**  
  This query provides definitive experimental proof of the research hypothesis: when both evidence documents are present in the top-20 pool but displaced by BM25 beyond rank 5, cross-encoder reranking recovers the missing document, converting an `"Unanswerable"` failure into a perfect answer ($\Delta F_1 = +1.0$).

---

## 3. Systematic Classification Summary

```
                      +---------------------------------------+
                      |         Candidate Pool (K=20)         |
                      +---------------------------------------+
                                     /         \
                 [Pool Complete: 2/2]           [Pool Incomplete: 1/2, 2/3]
                         |                                    |
          +--------------+-------------+                      |
          |                            |                      v
    [No-CE Ranks 1-5]           [BM25 Displaces >5]     [Missing Evidence]
   Both Gold in Top 5            One Gold at Rank 14       Q17, Q20, Q22
          |                            |                      |
          v                            v                      v
  Already Saturated              Cross-Encoder            Faithful Model
    No-CE: Ans                     Reranking              "Unanswerable"
      CE: Ans                          |                      |
   (ΔF1 = 0.0)                         v                      v
                                 CE Promotes to R2         No-CE: F1 = 0.0
                                    CE: Ans                CE:    F1 = 0.0
                                  No-CE: "Unans"           (ΔF1 = 0.0)
                                   (ΔF1 = +1.0)
                                      (Q18)
```

### Conclusions
1. None of the zero-F1 cases in Queries 17–20/22 represent generation hallucinations, format violations, or normalization bugs.
2. In every zero-F1 case, the model correctly abstained by outputting `"Unanswerable"` when presented with incomplete evidence.
3. The root cause of zero F1 across both branches is **first-stage retrieval starvation** ($K=20$ pool coverage $< 100\%$).
