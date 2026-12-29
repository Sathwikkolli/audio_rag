"""
loader.py  -  STEP 1 of the RAG pipeline: LOAD

Job:   PDF files  ->  a list of pages of plain text.

Input : the PDFs in the papers/ folder
Output: a list of "page records", one per PDF page, like
        {"paper": "audioseal", "page": 4, "text": "Our detector is trained ..."}

Why keep "paper" and "page"?
    The text alone is enough to answer a question, but NOT enough to say
    WHERE the answer came from. We carry this metadata through every later
    step, so the final answer can cite its source: [audioseal p.4].

Run this file directly to see what it extracts:
    python -m audio_rag.rag.loader
"""

import re
from pathlib import Path

import fitz  # this is the PyMuPDF library ("fitz" is its historical import name)

from audio_rag import config


def clean_text(text: str) -> str:
    """Tidy up raw PDF text so the later steps see clean sentences.

    PDFs store text for *layout*, not for reading, so the raw text has:
      - words broken across lines with a hyphen:  "water-\\nmarking"
      - line breaks in the middle of sentences
      - runs of spaces and blank lines
    """
    # 1. Re-join words split by a hyphen at the end of a line: "water-\nmark" -> "watermark"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)

    # 2. Collapse ALL whitespace (newlines, tabs, repeated spaces) into one space.
    #    We lose paragraph breaks, but the chunker works on words, so that's fine.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def load_pdf(pdf_path: Path) -> list[dict]:
    """Read ONE PDF and return one record per page that has text."""
    pages = []

    # fitz.open() opens the PDF; "with" closes the file again when we're done.
    with fitz.open(pdf_path) as doc:
        # enumerate(doc, start=1) gives us (1, page1), (2, page2), ...
        # We count from 1 because that's how humans (and citations) number pages.
        for page_number, page in enumerate(doc, start=1):
            text = clean_text(page.get_text())

            # Skip pages with no text (blank pages, or full-page images/figures).
            # Note: a SCANNED paper is all images, so it would give us nothing
            # here - that would need OCR, which is out of scope for this project.
            if not text:
                continue

            pages.append({
                "paper": pdf_path.stem,  # file name without ".pdf", e.g. "audioseal"
                "page": page_number,
                "text": text,
            })

    return pages


def load_all_papers(papers_dir: Path = config.PAPERS_DIR) -> list[dict]:
    """Read EVERY PDF in the papers folder and return all their pages in one list."""
    pdf_files = sorted(papers_dir.glob("*.pdf"))  # sorted -> same order every run

    if not pdf_files:
        raise FileNotFoundError(f"No PDFs found in {papers_dir}. Add some papers first!")

    all_pages = []
    for pdf_path in pdf_files:
        pages = load_pdf(pdf_path)
        print(f"  loaded {pdf_path.name:<30} {len(pages):>3} pages")
        all_pages.extend(pages)  # extend = add each item, not the list as one item

    return all_pages


# ---------------------------------------------------------------------------
# This block only runs when you do "python -m audio_rag.rag.loader".
# When another file does "import loader", it is skipped.
# That makes every file in this project testable on its own.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow symbols like ∗ or ≥

    print(f"Reading PDFs from {config.PAPERS_DIR}\n")
    pages = load_all_papers()

    total_words = sum(len(p["text"].split()) for p in pages)
    print(f"\nTotal: {len(pages)} pages, {total_words:,} words")

    # Show the start of one page so you can SEE what the next step will receive.
    sample = pages[1]
    print(f"\n--- Sample: {sample['paper']}, page {sample['page']} ---")
    print(sample["text"][:600], "...")
