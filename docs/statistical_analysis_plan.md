# Statistical Analysis Plan (SAP)

**Project:** Controlled Pre-Reranking Evidence Coverage and the Downstream Value of Cross-Encoder Reranking in Multi-Hop RAG  
**Document ID:** `SAP-RAG-2026-v1.0`  
**Author:** ML Research Engineer & Statistical Methodology Auditor  
**Date:** 2026-10-14  
**Status:** APPROVED / FROZEN PRIOR TO FULL EXPERIMENT EXECUTION  

---

## 1. Study Overview & Scientific Rationale

### 1.1 Research Context
Multi-hop Retrieval-Augmented Generation (RAG) requires integrating multiple discrete evidence units scattered across documents. First-stage retrieval (e.g., BM25, dense retrieval) often retrieves relevant evidence at lower ranks (ranks 6–20), failing to place all necessary evidence within the constrained generator context budget ($N=5$). Cross-encoder (CE) reranking applies deep bidirectional cross-attention over query-candidate pairs to reorder candidates, potentially promoting distant evidence into the top context window.

### 1.2 Primary Research Question
Does neural Cross-Encoder reranking improve downstream generation accuracy (Exact Match and Token F1) compared to first-stage retrieval alone, when both methods select from identical pre-reranking candidate pools ($K=20$) under a fixed context budget ($N=5$)?

### 1.3 Pre-Registration & Confirmatory Principles
To prevent p-hacking, selective reporting, and post-hoc data dredging, this Statistical Analysis Plan (SAP) formally specifies all primary estimands, hypothesis tests, decision rules, exclusion criteria, and multiple-testing corrections *prior* to executing the full evaluation on the frozen HotpotQA development distractor corpus ($N_{\text{pop}} = 7,404$ eligible queries).

---

## 2. Primary & Secondary Estimands

### 2.1 Primary Outcomes
The evaluation assesses two primary downstream answer accuracy outcomes:

1. **Exact Match (EM):** A binary indicator $Y_i \in \{0, 1\}$ denoting whether the normalized generated answer exactly matches the gold answer string after whitespace, punctuation, and article normalization (`src.evaluation.answer_metrics.compute_exact_match`).
2. **Token F1:** A bounded continuous score $Z_i \in [0.0, 1.0]$ measuring token-level precision and recall harmonic mean between generated and gold answers (`src.evaluation.answer_metrics.compute_f1`).

#### Primary Estimands
The primary estimands are the population mean paired treatment effects:
$$\tau_{\text{EM}} = \mathbb{E}[\Delta \text{EM}_i] = \mathbb{E}[\text{EM}_{i, \text{CE}} - \text{EM}_{i, \text{NoCE}}]$$
$$\tau_{\text{F1}} = \mathbb{E}[\Delta \text{F1}_i] = \mathbb{E}[\text{F1}_{i, \text{CE}} - \text{F1}_{i, \text{NoCE}}]$$

### 2.2 Secondary & Intermediate Outcomes
Secondary outcomes quantify intermediate retrieval, evidence enrichment, and selection mechanics:
1. **Evidence Coverage Enrichment ($\Delta \text{Cov}$):** Difference in the number of required gold sentence units captured in the selected $N=5$ context:
   $$\Delta \text{Cov}_i = \text{MatchedEvidence}_{i, \text{CE}} - \text{MatchedEvidence}_{i, \text{NoCE}}$$
2. **Candidate Promotion Count ($M_i$):** Number of candidates in the CE top-$N$ context that originated from initial retrieval ranks $r > N$ ($r \in [6, 20]$).
3. **Context Selection Divergence (Jaccard Distance):** $1 - J(C_{i, \text{NoCE}}, C_{i, \text{CE}})$, where $J(A, B) = \frac{|A \cap B|}{|A \cup B|}$.
4. **Context Alteration Rate:** Proportion of queries where $C_{i, \text{CE}} \neq C_{i, \text{NoCE}}$.

---

## 3. Unit of Analysis, Pairing Structure, & Exclusion Accounting

### 3.1 Unit of Analysis
The unit of analysis is the unique query $q_i \in \mathcal{Q}$. For each query $q_i$:
- A single candidate pool $\mathcal{P}_i$ of size $K=20$ is retrieved by first-stage BM25 and frozen with SHA-256 fingerprinting.
- Branch 1 (No-CE) selects context $C_{i, \text{NoCE}} = \text{top-}N(\mathcal{P}_i)$ based on initial retrieval score.
- Branch 2 (CE) reranks $\mathcal{P}_i$ with `cross-encoder/ms-marco-MiniLM-L-6-v2` and selects $C_{i, \text{CE}} = \text{top-}N(\mathcal{P}_i)$ based on cross-encoder score.
- Identical prompt templates, generation parameters (temperature 0.0, max tokens 50, top-p 1.0), and gold answer references evaluate both branches.

### 3.2 Pair Validity & Inclusion Criteria
A query $q_i$ enters the primary confirmatory analysis if and only if **both** the No-CE branch and CE branch successfully complete generation without unhandled exceptions or fatal API failures:
$$\text{ValidPair}_i \iff \text{status}_{i, \text{NoCE}} = \text{SUCCESS} \land \text{status}_{i, \text{CE}} = \text{SUCCESS}$$

### 3.3 Exclusion Protocol & Categorization
Queries failing the validity criterion are excluded from primary inferential testing (complete-case paired analysis). Every exclusion is audited and assigned an immutable reason code:
- `NO_CE_GENERATION_FAILED`: No-CE generation failed (e.g., quota exhaustion, network timeout). In this scenario, CE generation is short-circuited to conserve resources.
- `CE_GENERATION_FAILED`: No-CE succeeded, but CE generation failed.
- `PARSE_ERROR`: Generation output could not be parsed into answer text.
- `RETRIEVAL_STARVATION`: Fewer than $K=20$ candidates retrieved (if unfillable).

**Invariant:** Excluded queries are never imputed (e.g., neither branch is assigned 0.0). Missingness rate and category counts must be reported in all publications. If the overall exclusion rate exceeds 2.0%, a sensitivity bounds analysis (worst-case / best-case imputation) must be reported alongside the complete-case results.

---

## 4. Primary Hypothesis 1: Exact Match (McNemar's Test)

### 4.1 Statistical Null and Alternative Hypotheses
For binary paired outcomes $\text{EM}_{i, \text{NoCE}}, \text{EM}_{i, \text{CE}} \in \{0, 1\}$:
$$H_0^{(1)}: P(\text{NoCE} = 0, \text{CE} = 1) = P(\text{NoCE} = 1, \text{CE} = 0)$$
$$H_1^{(1)}: P(\text{NoCE} = 0, \text{CE} = 1) \neq P(\text{NoCE} = 1, \text{CE} = 0)$$

### 4.2 Contingency Table
Pairs are tabulated in a $2 \times 2$ contingency table:

| | CE = 0 | CE = 1 | Total |
|---|---|---|---|
| **No-CE = 0** | $n_{00}$ (concordant 0) | $b = n_{01}$ (CE wins) | $n_{0\cdot}$ |
| **No-CE = 1** | $c = n_{10}$ (No-CE wins) | $n_{11}$ (concordant 1) | $n_{1\cdot}$ |
| **Total** | $n_{\cdot 0}$ | $n_{\cdot 1}$ | $N_{\text{valid}}$ |

Total discordant pairs: $d = b + c$.

### 4.3 Test Statistic & Exact Decision Rule
- **Asymptotic Regime ($d \ge 25$):** Edwards continuity-corrected McNemar test:
  $$\chi^2 = \frac{(|b - c| - 1)^2}{b + c}, \quad \text{df} = 1$$
  $p$-value calculated from $\chi^2(1)$ cumulative distribution.
- **Small-Sample / Exact Regime ($d < 25$):** Two-sided exact binomial test:
  Under $H_0$, $b \sim \text{Binomial}(d, 0.5)$. The exact two-sided $p$-value is:
  $$p = 2 \cdot \min\left(P(B \le \min(b, c)), 1.0\right), \quad B \sim \text{Binomial}(d, 0.5)$$
- **Zero-Discordant Edge Case ($d = 0$):** If $b = 0$ and $c = 0$, both branches performed identically across all queries. The test statistic is defined as $\chi^2 = 0.0$ and $p = 1.0$.

---

## 5. Primary Hypothesis 2: Token F1 (Wilcoxon Signed-Rank Test)

### 5.1 Statistical Null and Alternative Hypotheses
Let $D_i = \text{F1}_{i, \text{CE}} - \text{F1}_{i, \text{NoCE}} \in [-1.0, 1.0]$ denote the paired F1 difference for query $i$.
$$H_0^{(2)}: \text{Median}(D_i) = 0 \quad (\text{symmetric difference distribution about 0})$$
$$H_1^{(2)}: \text{Median}(D_i) \neq 0$$

### 5.2 Test Selection Justification
Token F1 differences violate normality assumptions due to:
1. Hard boundaries at $[-1.0, 1.0]$.
2. Substantial probability mass at zero ($D_i = 0$ whenever both branches select identical contexts or generate identical answers).
Because paired differences are non-normal, paired Student's $t$-tests are statistically invalid. The non-parametric Wilcoxon signed-rank test is the pre-registered confirmatory test.

### 5.3 Zero-Difference Handling (Pratt Method)
Differences $D_i = 0$ are handled via the Pratt method (`scipy.stats.wilcoxon(..., zero_method="pratt")`), which ranks all absolute differences including zeros and then discards the ranks corresponding to zero differences. This preserves the sample size context and provides higher statistical power and less bias than the Wilcoxon discard method.

### 5.4 Degenerate Edge Cases
If all pairs have identical F1 scores ($\forall i, D_i = 0$), the test statistic is defined as $W = 0.0$ and $p = 1.0$, avoiding division-by-zero runtime errors.

---

## 6. Estimation & Confidence Intervals: Paired Bootstrap

### 6.1 Purpose
Hypothesis testing establishes whether an effect exists; estimation determines its magnitude. For all primary and secondary differences ($\Delta \text{EM}, \Delta \text{F1}, \Delta \text{Cov}$), 95% confidence intervals are computed using non-parametric paired bootstrapping.

### 6.2 Resampling Protocol
1. Resampling unit: The paired record $(q_i, \text{NoCE}_i, \text{CE}_i)$. Resampling pairs preserves the within-query correlation structure.
2. Number of replicates: $B = 2,000$.
3. Pseudorandom Number Generator (PRNG): NumPy PCG64 initialized with fixed seed $42$.
4. Replicate calculation: In each bootstrap resample $b \in \{1, \dots, B\}$:
   $$\bar{\Delta}^{(b)} = \frac{1}{N_{\text{valid}}} \sum_{j=1}^{N_{\text{valid}}} \left(X_{j, \text{CE}}^{(b)} - X_{j, \text{NoCE}}^{(b)}\right)$$
5. Interval bounds: Percentile method taking empirical quantiles:
   $$\text{CI}_{95\%} = \left[\hat{Q}_{0.025}\left(\bar{\Delta}^{(\cdot)}\right), \, \hat{Q}_{0.975}\left(\bar{\Delta}^{(\cdot)}\right)\right]$$
6. Degenerate distribution handling: If all bootstrap replicates yield identical values, the interval collapses to $[\bar{\Delta}, \bar{\Delta}]$.

---

## 7. Multiple Hypothesis Testing & Error Control

### 7.1 Confirmatory Primary Family
The primary family consists of the two co-primary endpoints:
1. $\Delta \text{EM}$ evaluated by McNemar's test ($\alpha = 0.05$).
2. $\Delta \text{F1}$ evaluated by Wilcoxon signed-rank test ($\alpha = 0.05$).

To control the Family-Wise Error Rate (FWER) across the two co-primary endpoints, a Bonferroni-Holm step-down procedure is applied:
- Sort raw $p$-values: $p_{(1)} \le p_{(2)}$.
- Test $H_{(1)}$ at $\alpha / 2 = 0.025$. If $p_{(1)} < 0.025$, reject $H_{(1)}$ and test $H_{(2)}$ at $\alpha = 0.05$.
- If $H_{(1)}$ is not rejected, fail to reject both.

### 7.2 Secondary & Subgroup Family (False Discovery Rate)
Secondary endpoints and subgroup stratifications (e.g., Track A tertiles, Track B spans) belong to the exploratory family. Multiple testing is controlled using the Benjamini-Hochberg procedure at False Discovery Rate (FDR) $q = 0.05$:
$$p_{(i)} \le \frac{i}{m} \cdot 0.05$$

---

## 8. Missing Data & Quota-Interruption Protocol

### 8.1 Complete-Case Benchmark
Primary inferential claims are reported on the complete-case set $\mathcal{Q}_{\text{valid}}$. 

### 8.2 Interruption & Crash Recovery
In the event of network disruption, rate limiting, or process termination:
1. Checkpoint integrity is preserved via atomic append and disk flush (`os.fsync()`).
2. Resumption uses `--resume --recovery-policy skip_valid_only`.
3. If an experiment cannot be fully resumed, the achieved subset $N_{\text{achieved}}$ is analyzed only if $N_{\text{achieved}} \ge 500$, with explicit designation as an underpowered interim analysis.

---

## 9. Reproducibility & Computing Environment

### 9.1 Hardware & Environment Pinning
- **Python Version:** `3.13.x`
- **NumPy:** `>=2.0.0` (using PCG64 BitGenerator)
- **SciPy:** `>=1.15.0`
- **PyTorch:** `>=2.6.0` (CPU / CUDA deterministic flags set)
- **Hugging Face Transformers / Sentence-Transformers:** Pinned dependencies.

### 9.2 Seed Specifications
- **Pilot Manifest Stratification Seed:** `42` (`scripts/create_pilot_manifest.py`)
- **Bootstrap Resampling Seed:** `42` (`src/evaluation/statistics.py`)
- **Neural Model Inference:** Deterministic tie-breaking on candidate index `i`.

---

## 10. Reporting Standards & Template Table

All published reports of this research must present findings conforming to the following standard template:

### Paired Answer Accuracy Table
| Condition | Exact Match (Mean ± SD) | Token F1 (Mean ± SD) | Discordant Pairs ($b / c$) | Test Statistic | Exact $p$-value | Adjusted $p$-value | Bootstrap 95% CI |
|---|---|---|---|---|---|---|---|
| **No-CE ($N=5$)** | $\mu_{\text{NoCE}}$ | $\mu_{\text{NoCE}}$ | — | — | — | — | — |
| **CE ($N=5$)** | $\mu_{\text{CE}}$ | $\mu_{\text{CE}}$ | — | — | — | — | — |
| **Paired Effect ($\Delta$)** | $\tau_{\text{EM}}$ | $\tau_{\text{F1}}$ | $b / c$ | $\chi^2 = \dots$ / $W = \dots$ | $p_{\text{exact}}$ | $p_{\text{adj}}$ | $[\text{low}, \text{high}]$ |

---

## 11. Confirmatory vs. Exploratory Demarcation

1. **Confirmatory Findings (Hypothesis-Testing):**
   - Paired $\Delta \text{EM}$ and $\Delta \text{F1}$ on the full valid evaluation population.
   - Any claim that Cross-Encoder reranking significantly improves multi-hop answer generation must meet the Holm-adjusted significance threshold ($\alpha = 0.05$).
2. **Exploratory Findings (Hypothesis-Generating):**
   - Subgroup stratifications by initial evidence rank (Track A Head/Mid/Tail tertiles).
   - Subgroup stratifications by evidence dispersion (Track B span).
   - Correlation between candidate promotion count and answer accuracy gain.
   - All exploratory findings will be explicitly labeled as exploratory in research manuscripts and deliverables.
