"""
compare_stores.py  -  same questions, two vector stores: do they agree?

    store_numpy.py : brute force  - compares the question with EVERY chunk (exact)
    store.py       : Chroma HNSW  - walks a graph, compares only some chunks (approximate)

Both use the same BGE vectors and the same cosine similarity, so with only
~175 chunks they should return the same top-5 with the same scores.

This was a one-off check of the FIRST version of the RAG (page windows, dense
search only), whose index/ was built by the earlier build_index.py. The live
RAG now searches with hybrid_search.py; this file is kept as the record of the
numpy-vs-Chroma comparison.

Run:
    python -m audio_rag.baseline.compare_stores
(needs both index/ from the old numpy build and chroma_db/ from build_index.py)
"""

import sys

from audio_rag.rag import store
from audio_rag.baseline import store_numpy
from audio_rag.rag.embedder import embed_question

QUESTIONS = [
    "How does AudioSeal localize the watermark in time?",
    "What is VoiceMark and what problem does it solve?",
    "What video codecs does Video Seal test against?",
    "How many parameters are there in the AudioSeal embedder?",
]

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    np_chunks, np_vectors = store_numpy.load_index()
    collection = store.load_index()

    for question in QUESTIONS:
        q_vec = embed_question(question)
        numpy_top = store_numpy.search(q_vec, np_chunks, np_vectors)
        chroma_top = store.search(q_vec, collection)

        same = [a["id"] for a in numpy_top] == [b["id"] for b in chroma_top]
        print(f"\nQ: {question}")
        print(f"   {'numpy (brute force)':<34} {'chroma (HNSW)':<34}")
        for a, b in zip(numpy_top, chroma_top):
            print(f"   {a['score']:.3f} {a['id']:<28} {b['score']:.3f} {b['id']:<28}")
        print(f"   -> {'SAME top-5, same order' if same else 'DIFFERENT results'}")
