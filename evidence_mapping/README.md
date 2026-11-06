# Evidence Mapping Package — Sprint 2

This directory contains the deterministic mapping between benchmark-annotated
gold supporting facts and canonical corpus documents.

## Schema
Each record in evidence_to_corpus.jsonl provides:
- question_id: Unique question identifier.
- evidence_id: Canonical atomic evidence identifier ({question_id}_e{idx}).
- document_id: Target document ID in canonical corpus.
- sentence_id: 0-based sentence index within the document.
- canonical_text: Exact text of the gold sentence.
- char_start: Character start offset in document text.
- char_end: Character end offset in document text.
- mapping_status: EXACT_MATCH or CORPUS_MISMATCH.

## Statistics
- Total evidence units: 18,005
- Exact matches: 18,004 (99.994%)
- Mismatches: 1 (source dataset index corruption: Jimmy Butler (basketball):902)
