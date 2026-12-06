"""
build_index.py  -  PHASE 1 of RAG: INDEXING  (run this ONCE)

This file contains no new ideas. It just calls steps 1-4 in order:

    papers/*.pdf
        │  step 1  loader.load_all_papers()
        ▼
    pages   (list of dicts, in RAM)
        │  step 2  chunker.chunk_pages()
        ▼
    chunks  (list of dicts, in RAM)
        │  step 3  embedder.embed_chunks()      <- the slow step (runs the model on every chunk)
        ▼
    vectors (numpy array, in RAM)
        │  step 4  store.save_index()
        ▼
    index/vectors.npy + index/chunks.json   (on DISK - survives after the script ends)

When to run it again:
    - you added or removed papers in papers/
    - you changed CHUNK_SIZE_WORDS / CHUNK_OVERLAP_WORDS / EMBED_MODEL in config.py
Otherwise, ask.py just reuses the saved index.

Run:
    python build_index.py
"""

import sys
import time

from chunker import chunk_pages
from embedder import embed_chunks
from loader import load_all_papers
from store import save_index


def main() -> None:
    start_time = time.time()

    print("STEP 1  LOAD   - reading PDFs")
    pages = load_all_papers()
    print(f"        -> {len(pages)} pages\n")

    print("STEP 2  CHUNK  - splitting pages into overlapping chunks")
    chunks = chunk_pages(pages)
    print(f"        -> {len(chunks)} chunks\n")

    print("STEP 3  EMBED  - running the BGE model on every chunk (local CPU)")
    vectors = embed_chunks(chunks)
    print(f"        -> vectors of shape {vectors.shape}\n")

    print("STEP 4  STORE  - saving to disk")
    save_index(chunks, vectors)

    print(f"\nDone in {time.time() - start_time:.1f}s. Now run:  python ask.py")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
