"""
build_index.py  -  PHASE 1 of RAG: INDEXING  (run this ONCE)

This file contains no new ideas. It just calls steps 1-4 in order:

    papers/*.pdf
        │  step 1  preprocess.py (experiments/retrieval/)  -> work/blocks.json
        ▼          clean, labelled blocks: no running headers, axis labels or
    blocks         reference lists; every block knows its section and page
        │  step 2  chunkers.section() + chunkers.add_header()
        ▼          section-aware chunks (~250 words, end at sentence ends) with a
    chunks         "Paper: <title> | Section: <section>" header for the retriever
        │  step 3  embedder.embed_chunks()      <- the slow step (runs BGE on every chunk)
        ▼
    vectors
        │  step 4  store.save_index()
        ▼
    chroma_db/   (on DISK - survives after the script ends)

Steps 1-2 are the winners of the retrieval benchmark (experiments/retrieval/README.md)
and call that experiment's own code, so the live index is exactly what was measured.
The first version of this RAG (loader.py pages + chunker.py 250/50 windows) is
kept: it is the benchmark's baseline, "0 current system".

When to run it again:
    - you added or removed papers (re-run preprocess.py first)
    - you changed EMBED_MODEL in config.py
Otherwise, ask.py just reuses the saved index.

Run:
    python experiments/retrieval/preprocess.py   # step 1, ~10 min on a laptop CPU
    python -m audio_rag.rag.build_index                        # steps 2-4
"""

import json
import sys
import time

from audio_rag import config

sys.path.append(str(config.RETRIEVAL_EXPERIMENT_DIR))   # the benchmark's chunkers.py
import chunkers  # noqa: E402
from audio_rag.rag.embedder import embed_chunks  # noqa: E402
from audio_rag.rag.store import save_index  # noqa: E402


def main() -> None:
    """Steps 1-4 in order: load the clean blocks, chunk them, embed the chunks, save them to ChromaDB."""
    start_time = time.time()

    print("STEP 1  LOAD   - clean blocks from preprocess.py")
    if not config.BLOCKS_FILE.exists():
        print(f"        {config.BLOCKS_FILE} not found. Run first:\n"
              f"        python experiments/retrieval/preprocess.py")
        return
    blocks = json.loads(config.BLOCKS_FILE.read_text(encoding="utf-8"))
    print(f"        -> {len(blocks)} blocks from {len({b['paper'] for b in blocks})} papers\n")

    print("STEP 2  CHUNK  - section-aware chunks + context header")
    chunks = chunkers.add_header(chunkers.section(blocks))
    for chunk in chunks:
        # embed_text = header + "\n" + text; keep the header on its own for the store.
        chunk["header"] = chunk["embed_text"][: -len(chunk["text"])].rstrip("\n")
    words = [len(c["text"].split()) for c in chunks]
    print(f"        -> {len(chunks)} chunks, {sum(words) / len(words):.0f} words on average")
    print(f"        e.g. {chunks[0]['header']!r}\n")

    print("STEP 3  EMBED  - running the BGE model on every chunk (header + text)")
    vectors = embed_chunks(chunks)
    print(f"        -> vectors of shape {vectors.shape}\n")

    print("STEP 4  STORE  - saving to disk")
    save_index(chunks, vectors)

    print(f"\nDone in {time.time() - start_time:.1f}s. Now run:  python -m audio_rag.ui.ask")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
