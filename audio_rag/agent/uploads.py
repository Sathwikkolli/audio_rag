"""
uploads.py  -  a PDF the user attached to a chat

Job:   a PDF file  ->  pages the agent can read, or excerpts it can search

An uploaded PDF belongs to ONE chat. It never enters the paper library.

Reading or searching? A short PDF is best read in full: nothing can be missed. Long
ones cost more with every step, so above config.UPLOAD_READ_WORDS the agent searches
instead. That is the same recipe as the library (hybrid_search.py): chunks, BGE vectors
+ BM25, merged with RRF. It is built at the first search, which takes a while for a long PDF.
(Where the limit should really be is what the RAG threshold experiment, plan step 2, measures.)
"""

import re
from pathlib import Path

from audio_rag import config
from audio_rag.rag.loader import load_pdf


class UploadError(Exception):
    """This file can't be used; the message says why."""


class Upload:
    """One attached PDF: its pages, its length in words, and (after the first search) its index."""

    def __init__(self, path: Path, name: str):
        """Read the text of every page. Raises UploadError if there is nothing to read."""
        self.path, self.name = Path(path), name
        try:
            pages = load_pdf(self.path)
        except (RuntimeError, ValueError) as error:   # PyMuPDF: damaged, encrypted, not a PDF
            raise UploadError(f"{self.path.name} can't be opened ({error}).") from error
        if not pages:
            raise UploadError(f"{self.path.name} contains no text (it may be a scan).")
        self.pages = [{**page, "paper": name} for page in pages]
        self.words = sum(len(page["text"].split()) for page in pages)
        self.index = None

    def search(self, query: str) -> list[dict]:
        """The best matching excerpts, best first."""
        # Imported late: these load the embedding model, and reading a short PDF needs none of it.
        from audio_rag.rag.embedder import embed_chunks, embed_question
        from audio_rag.rag.hybrid_search import BM25, rrf

        if self.index is None:
            import chunkers   # the benchmark's chunker; hybrid_search made its folder importable
            blocks = [{**page, "page_end": page["page"], "section": "", "kind": "text"} for page in self.pages]
            chunks = chunkers.section(blocks)
            bm25 = BM25([c["text"] for c in chunks], k1=config.BM25_K1, b=config.BM25_B)
            self.index = chunks, embed_chunks(chunks), bm25

        chunks, vectors, bm25 = self.index
        by_meaning = vectors @ embed_question(query)   # vectors have length 1, so this is the cosine
        by_words = bm25.scores(query)
        rankings = [sorted(range(len(chunks)), key=lambda i: -scores[i]) for scores in (by_meaning, by_words)]
        return [chunks[i] for i in rrf(rankings, k=config.RRF_K)[:config.TOP_K]]


def name_for(path: Path, taken) -> str:
    """'My Paper (v2).pdf' -> 'my_paper_v2'. Simple names are easy to cite: [my_paper_v2 p.3]."""
    base = re.sub(r"[^a-z0-9]+", "_", Path(path).stem.lower()).strip("_")[:40] or "upload"
    name, number = base, 2
    while name in taken:
        name, number = f"{base}_{number}", number + 1
    return name
