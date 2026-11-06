"""Standard prompt templates for multi-hop RAG generation.

Adheres strictly to research constraints:
- System prompt instructs model to answer concisely using only the provided context.
- Context section presents only sanitized Class A passage texts.
- Zero leakage: no gold answers, required evidence annotations, or experimental conditions.
"""

# Default system prompt for research evaluation
RESEARCH_SYSTEM_PROMPT = (
    "You are a factual multi-hop question answering system. "
    "Answer the question concisely based ONLY on the provided context passages. "
    "If the answer cannot be determined from the passages, respond with 'Unanswerable'. "
    "Provide only the direct factual answer without introductory conversational filler."
)

# Standard prompt template substituting system prompt, numbered passages, and question
RESEARCH_PROMPT_TEMPLATE = (
    "{system_prompt}\n\n"
    "Context Passages:\n"
    "{context_section}\n\n"
    "Question: {query}\n"
    "Answer:"
)
