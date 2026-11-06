# Canonical Dataset Preparation Package — Sprint 2

**Dataset:** HotpotQA (dev_distractor)  
**Preparation Version:** s2.12-v1  
**Evidence Unit:** document_sentence  
**Eligibility Rate:** 99.99% (7404 / 7405)

## Package Structure
- `questions.jsonl`: Canonical multi-hop questions with metadata and gold answers (Class D).
- `corpus/corpus_documents.jsonl`: Reconstructed corpus documents with sentence segmentation and char offsets.
- `evidence/required_evidence.jsonl`: Atomic gold evidence units: `(document_id, sentence_id)`.
- `mappings/evidence_to_corpus.jsonl`: Deterministic evidence-to-corpus containment mappings.
- `mappings/evidence_schema.json`: Formal JSON Schema for evidence records.
- `eligibility/population.jsonl`: Pre-experimental eligibility records and feasible exact coverage levels per S2.10.
- `audits/`: Detailed audit files for annotation quality, distractor composition, and leakage.
- `dataset_manifest.json`: Provenance metadata, configuration, and checksums.
