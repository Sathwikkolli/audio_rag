"""
ask.py  -  PHASE 2 of RAG: QUERYING  (a chat in your terminal)

Run:
    python ask.py

What it does:

    START (once)
      ├─ import embedder      -> the BGE model loads into RAM (a few seconds)
      └─ store.load_index()   -> opens the Chroma collection in chroma_db/

    LOOP (every question you type)
      ├─ step 5  embed_question()   question -> vector              (local, fast)
      ├─ step 6  search()           cosine similarity -> top chunks  (local, fast)
      ├─ step 7+8 generate()        prompt -> Groq -> answer         (API call)
      └─ print the answer + which chunks it was based on

The slow things (loading the model, reading the index) happen ONCE at startup.
Each question after that costs one fast local embedding and one Groq call.

Limitation: each question is handled on its own - there is no memory of the
previous question. So ask "How robust is AudioSeal?", not "How robust is it?".
"""

import sys

import config


def print_sources(top_chunks: list[dict]) -> None:
    """Show which chunks the answer was built from, best match first.

    This is the best way to UNDERSTAND your RAG: if an answer is bad, look
    here first. Usually the problem is that the right chunk was not retrieved.
    """
    print("\nSources:")
    for chunk in top_chunks:
        print(f"  {chunk['score']:.3f}  {chunk['paper']} p.{chunk['page']}   ({chunk['id']})")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # Windows console: allow symbols like ≈ or ∗

    print("Loading model and index...")
    # Imported HERE (not at the top) so the "Loading..." line is printed
    # first - importing embedder is the part that takes a few seconds.
    from embedder import embed_question
    from generator import generate
    from store import load_index, search

    try:
        collection = load_index()
    except FileNotFoundError as error:
        print(error)  # "No index found. Run  python build_index.py  first."
        return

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
        question_vector = embed_question(question)                   # step 5
        top_chunks = search(question_vector, collection)             # step 6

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
