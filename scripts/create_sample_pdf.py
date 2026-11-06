"""Utility script to generate a valid sample.pdf for tests.

Run once:  python scripts/create_sample_pdf.py
"""
from fpdf import FPDF
from pathlib import Path

def main() -> None:
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=12)
    lines = [
        "Rishab Tiwari | AI Engineer",
        "Email: rishi250111256@gmail.com | Phone: 7820905076",
        "LinkedIn: linkedin.com/in/rishab-nitin-tiwari",
        "",
        "SKILLS",
        "Python, FastAPI, REST APIs, OpenAI APIs, Gemini, Claude, Hugging Face",
        "LangChain, ChromaDB, RAG Frameworks, Vector Databases",
        "Computer Science, Machine Learning, NLP",
        "",
        "EDUCATION",
        "Bachelor of Technology in Computer Science",
        "Focused on Artificial Intelligence and Machine Learning",
        "",
        "PROJECTS",
        "Research-Oriented RAG System - Production-quality modular RAG framework",
        "Built ingestion, chunking, embedding, retrieval, and generation modules",
        "Implemented ChromaDB vector store with semantic search",
        "",
        "OPEN SOURCE",
        "Contributed to AI agents repository using GitHub workflows (PRs, commits)",
        "Problem Solving: Backend REST APIs development and optimization",
    ]
    for line in lines:
        pdf.cell(0, 8, line, new_x="LMARGIN", new_y="NEXT")
    out = Path("data/raw/sample.pdf")
    out.parent.mkdir(parents=True, exist_ok=True)
    pdf.output(str(out))
    print(f"Created {out} ({out.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
