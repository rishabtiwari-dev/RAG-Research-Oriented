# Engineering Sprint Report: Sprint 08.1 (Usability & Polishing)

## Sprint Objective
Improve the dashboard usability, typography, and telemetry displays to prepare it for high-profile conference demonstrations, recruiter interviews, and research paper publication.

## Problem Statement
The initial Sprint 8 dashboard, while functional, suffered from standard Streamlit visual styling. Retrieved source card metadata was difficult to inspect (it was truncated or plain text), active pipeline settings were hidden, and researchers had no way to export benchmark data, metrics, or history logs generated during interactive sessions.

## Implementation Summary
* **UI Polishing & CSS Styling:** Implemented a dark slate theme override using custom HTML/CSS injections. Cleaned typography with Inter and Fira Code fonts. Added hover transitions, distinct margins, and styled status badges (`badge-status success` and `warning`).
* **Source Card Upgrades:** Upgraded source cards to display filename, page number, similarity scores, chunk indices, character/word length, and chunk ID. Built a collapsible expander under each card to dump raw document metadata.
* **Pipeline Information Panel:** Created a grid-based expandable panel displaying embeddings model, segmentation boundaries, vector store configurations, LLM parameters, and running average retrieval/generation latencies.
* **Export Utilities:** Embedded client-side `download_button` options to extract conversation history (Markdown & JSON format) and pipeline metrics (JSON & CSV format).

## Files Modified / Added
* **Modified:** [app/main.py](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/app/main.py) (major design refactoring, cards, export triggers, panel layout)
* **Modified:** [README.md](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/README.md) (comprehensive markdown structure, setup guides, roadmap, Mermaid diagrams)
* **Created:** [docs/screenshots/](file:///c:/Users/Rishab%20Tiwari/Desktop/rag-research/docs/screenshots/) (index list and individual markdown placeholder files)

## Architecture Changes
No architectural changes were introduced. All polishing changes remain isolated within `app/main.py` and the documentation folders, preserving the existing modular backend layout.

## Testing Performed
* Launched Streamlit locally and verified that the styled CSS, headers, buttons, and badges render cleanly.
* Validated source card metadata, checking that character length and word counts match the retrieved text.
* Checked that the Pipeline Information panel dynamically updates after indexing a file.
* Verified that conversation exports (Markdown/JSON) and telemetry metrics (JSON/CSV) trigger browser download popups containing correct structured strings.
* Ran automated regression scripts `tests/test_pipeline.py` and `tests/test_evaluation.py` to confirm all backend operations pass successfully.

## Results
* The interactive demonstration layer has a polished, professional appearance.
* All telemetry data generated during live queries can now be exported directly into research spreadsheets or evaluation logs.

## Known Limitations
* Export buttons operate on browser memory. If the Streamlit tab is refreshed or closed, the session history and accumulated metrics are wiped.
* Approximate word counts are used as a proxy for token counts to avoid loading extra heavy tokeniser packages (e.g. `tiktoken`) in the dashboard thread.

## Future Improvements
* Add disk-backed session persistence to allow resuming past query runs.
* Integrate automatic PDF chunk highlighting using PyMuPDF within the source card panel.

## Next Sprint Goals
* Hybrid lexical-semantic retrieval (BM25 + Dense RAG).
* Neural cross-encoder re-ranking.
