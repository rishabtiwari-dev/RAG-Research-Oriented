# Sprint 2 Dataset Substrate Validation Report (S2.13)

**Timestamp:** 2026-10-13 22:38:07 UTC  

**Overall Verdict:** `PASS WITH WARNINGS`  
**Checks Passed:** 18 / 18  
**Warnings:** 2  
**Failures:** 0  

---

## Validation Invariants Breakdown

| Check | Name | Status | Details |
|---|---|---|---|
| **V1** | Question Integrity | `PASS` | Total: 7405, Unique IDs: 7405 |
| **V2** | Evidence Integrity | `PASS_WITH_WARNING` | Valid: 17992 / 18005, Mismatches: 13 |
| **V3** | Evidence Completeness | `PASS_WITH_WARNING` | Mapped: 18004 / 18005 |
| **V4** | Deterministic Mapping | `PASS` | Complete containment verified; partial rejected |
| **V5** | Exact Coverage Calculation | `PASS` | Verified k/m without forced rounding |
| **V6** | Evidence-Presence Vector | `PASS` | Vector reconstruction exact |
| **V7** | Many-to-One Mapping | `PASS` | Evidence units counted individually |
| **V8** | One-to-Many Mapping | `PASS` | Binary presence preserved |
| **V9** | Rank Reconstruction | `PASS` | Rank vector P_q verified |
| **V10** | Normalized Positions | `PASS` | Bounded in [0, 1] |
| **V11** | Coverage/Dist Separation | `PASS` | Orthogonality verified |
| **V12** | K Separation | `PASS` | Coverage independent of K |
| **V13** | Gold-Blind Input | `PASS` | Forbidden gold keys excluded |
| **V14** | Identifier Safety | `PASS` | Opaque identifiers verified |
| **V15** | CE/No-CE Pool Identity | `PASS` | Strict pool equality enforced |
| **V16** | No Outcome Contamination | `PASS` | No feedback loop to model inputs |
| **V17** | Reproducibility | `PASS` | Bit-for-bit deterministic hashes |
| **V18** | Failure Classification | `PASS` | 5 failure classes defined |

---

## Warnings Log
- V2 Evidence integrity: 13 mismatch(es) detected in raw benchmark dataset (appropriately isolated).
- V3 Evidence completeness: 1 evidence unit(s) unmapped due to source dataset index corruption.
