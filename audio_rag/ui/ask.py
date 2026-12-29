"""
ask.py  -  PHASE 2 of RAG: QUERYING  (a chat in your terminal)

Run:
    python -m audio_rag.ui.ask

What it does:

    START (once)
      ├─ store.load_index()   -> opens the Chroma collection in chroma_db/
      └─ HybridSearcher()     -> builds the BM25 keyword index from the stored chunks
                                 (and loads the reranker, if USE_RERANKER = True)

    LOOP (every question you type)
      ├─ steps 5+6 searcher.search()  dense (BGE) + BM25, fused -> top chunks  (local)
      ├─ steps 7+8 generate()         prompt -> Groq -> answer                 (API call)
      └─ print the answer + which chunks it was based on

The slow things (loading the model, reading the index) happen ONCE at startup.
Each question after that costs one local search and one Groq call.

Limitation: each question is handled on its own - there is no memory of the
previous question. So ask "How robust is AudioSeal?", not "How robust is it?".
"""

import sys

from audio_rag import config


def print_sources(top_chunks: list[dict]) -> None:
    """Show which chunks the answer was built from, best match first.

    This is the best way to UNDERSTAND your RAG: if an answer is bad, look
    here first. Usually the problem is that the right chunk was not retrieved.
    """
    print("\nSources:")
    for chunk in top_chunks:
        print(f"  {chunk['score']:.3f}  {chunk['paper']} p.{chunk['page']}  {chunk['section'][:45]}")


def main() -> None:
    """Load the index once, then answer questions until the user types exit.
    Every question is independent: this simple RAG has no chat memory."""
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow symbols like ≈ or ∗

    print("Loading model and index...")
    # Imported HERE (not at the top) so the "Loading..." line is printed
    # first - importing embedder is the part that takes a few seconds.
    from audio_rag.rag.generator import generate
    from audio_rag.rag.hybrid_search import HybridSearcher
    from audio_rag.rag.store import load_index

    try:
        collection = load_index()
    except FileNotFoundError as error:
        print(error)  # "No index found. Run  python -m audio_rag.rag.build_index  first."
        return
    searcher = HybridSearcher(collection)

    # collection.get(include=["metadatas"]) fetches every record's metadata
    # (no vectors, no text) - just to list which papers are in the database.
    all_metadata = collection.get(include=["metadatas"])["metadatas"]
    papers = sorted({m["paper"] for m in all_metadata})
    print(f"Ready: {collection.count()} chunks from {len(papers)} papers: {', '.join(papers)}")
    print("Ask a question about the papers. Type 'exit' to quit.\n")

    while True:  # loop until the user types exit (or presses Ctrl+C)
        try:
            question = input("You: ").strip()  # .strip() removes spaces / newline around it
        except (KeyboardInterrupt, EOFError):
            # Ctrl+C, or the input ended (e.g. questions piped in from a file).
            print()
            break

        if not question:  # just pressed Enter -> ask again
            continue
        if question.lower() in ("exit", "quit", "q"):
            break

        # --- the RAG pipeline for ONE question ---------------------------
        top_chunks = searcher.search(question)                       # steps 5 + 6

        try:
            answer = generate(question, top_chunks)                  # steps 7 + 8
        except Exception as error:
            # Network problem, rate limit, bad API key ... -> keep the chat alive.
            print(f"\n[LLM error: {error}]\n")
            continue
        # ------------------------------------------------------------------

        print(f"\nAnswer:\n{answer}")
        print_sources(top_chunks)
        print()  # blank line before the next "You:"

    print("Bye!")


if __name__ == "__main__":
    main()
