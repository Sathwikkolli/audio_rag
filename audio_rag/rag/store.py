"""
store.py  -  STEP 4 (save the index) and STEP 6 (search it), using CHROMA

Job:   keep the chunk vectors in a vector database, and find the chunks
       closest to a question.

Same three functions as the old numpy version (now in store_numpy.py):
    save_index(chunks, vectors)       -> puts every chunk into a Chroma collection
    load_index()                      -> opens that collection
    search(question_vector, collection, paper=None) -> the TOP_K most similar chunks

The 4 Chroma ideas used here:
    CLIENT      PersistentClient(path)   the database, saved in the chroma_db/ folder
    COLLECTION  like a table             we use one, named "audio_papers"
    RECORD      one per chunk            id + embedding + document (text) + metadata
    QUERY       the search               question vector in -> closest records out

What changed vs the numpy version:
    - chunks and vectors are linked by ID ("audioseal_p2_c1"), not by position
    - search uses an HNSW graph index (approximate nearest neighbour) instead
      of comparing the question with every vector
    - metadata (paper, page) is stored per chunk and can be FILTERED on

What did NOT change: the vectors themselves come from BGE (embedder.py).
Chroma never embeds anything here - it only stores and searches.

Run this file directly for a demo (needs the index: python -m audio_rag.rag.build_index):
    python -m audio_rag.rag.store
"""

import chromadb

from audio_rag import config


def get_client() -> chromadb.PersistentClient:
    """Open the database folder (Chroma creates it the first time)."""
    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


# ---------------------------------------------------------------------------
# STEP 4: save / load
# ---------------------------------------------------------------------------
def save_index(chunks: list[dict], vectors) -> None:
    """Put every chunk (with its BGE vector) into a fresh Chroma collection."""
    assert len(chunks) == len(vectors), "chunks and vectors must have the same length"

    client = get_client()

    # Start from an empty collection each time we rebuild, so chunks from an
    # old run (e.g. a different chunk size) never mix with the new ones.
    if config.COLLECTION_NAME in [c.name for c in client.list_collections()]:
        client.delete_collection(config.COLLECTION_NAME)

    collection = client.create_collection(
        name=config.COLLECTION_NAME,
        # embedding_function=None: Chroma must NEVER embed text itself.
        # Otherwise it would quietly use its own default model (not BGE), and
        # question vectors would not match chunk vectors - with no error.
        embedding_function=None,
        # Measure closeness with COSINE distance (Chroma's default is L2).
        configuration={"hnsw": {"space": "cosine"}},
        # Remember which model made the vectors (checked in load_index).
        metadata={"embed_model": config.EMBED_MODEL},
    )

    # One record per chunk. The four lists are parallel: item i of each list
    # belongs to the same chunk.
    collection.add(
        ids=[c["id"] for c in chunks],                                  # unique key
        embeddings=vectors,                                             # from BGE
        documents=[c["text"] for c in chunks],                          # the chunk text
        # paper + page -> filtering and citations; section + header -> shown to the
        # retriever (hybrid_search.py rebuilds "header + text" for BM25 from them).
        # page_end: the last page, for chunks that run over a page break.
        metadatas=[{"paper": c["paper"], "page": c["page"], "page_end": c.get("page_end", c["page"]),
                    "section": c.get("section", ""), "header": c.get("header", "")} for c in chunks],
    )

    print(f"saved {collection.count()} chunks to Chroma collection "
          f"'{config.COLLECTION_NAME}' in {config.CHROMA_DIR}")


def load_index() -> chromadb.Collection:
    """Open the existing collection. Returns the Chroma collection object."""
    client = get_client()

    if config.COLLECTION_NAME not in [c.name for c in client.list_collections()]:
        raise FileNotFoundError("No index found. Run  python -m audio_rag.rag.build_index  first.")

    # embedding_function=None again: we always pass our own BGE vectors.
    collection = client.get_collection(config.COLLECTION_NAME, embedding_function=None)

    # The golden rule of embeddings: questions must be embedded with the SAME
    # model as the chunks. If EMBED_MODEL in config.py changed, refuse.
    built_with = collection.metadata.get("embed_model")
    if built_with != config.EMBED_MODEL:
        raise ValueError(
            f"Index was built with {built_with!r} but config says "
            f"{config.EMBED_MODEL!r}. Re-run  python -m audio_rag.rag.build_index"
        )

    return collection


# ---------------------------------------------------------------------------
# STEP 6: search
# ---------------------------------------------------------------------------
def search(
    question_vector,
    collection: chromadb.Collection,
    top_k: int = config.TOP_K,
    paper: str | None = None,
) -> list[dict]:
    """Return the top_k chunks closest to the question, best first.

    paper: optional - search ONLY inside this paper, e.g. paper="audioseal".
    """
    result = collection.query(
        query_embeddings=[question_vector],  # a LIST of questions (here: just one)
        n_results=top_k,
        # A metadata filter: Chroma skips every record whose metadata doesn't match.
        where={"paper": paper} if paper else None,
    )

    # Chroma can answer several questions in one call, so every field is a
    # list of lists: one inner list per question. We sent one question -> [0].
    ids = result["ids"][0]
    texts = result["documents"][0]
    metadatas = result["metadatas"][0]
    distances = result["distances"][0]

    # Rebuild the same chunk dicts the rest of the code already uses.
    # Chroma gives cosine DISTANCE (0 = identical, lower is better).
    # Similarity = 1 - distance, so scores look exactly like the numpy version.
    return [
        {
            "id": chunk_id,
            "paper": meta["paper"],
            "page": meta["page"],
            "section": meta.get("section", ""),
            "text": text,
            "score": 1 - distance,
        }
        for chunk_id, text, meta, distance in zip(ids, texts, metadatas, distances)
    ]


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    from audio_rag.rag.embedder import embed_question

    collection = load_index()
    print(f"collection '{collection.name}': {collection.count()} chunks, "
          f"space = {collection.configuration['hnsw']['space']}\n")

    question = "How is the watermark detected?"
    q_vec = embed_question(question)

    print(f"Q: {question}  (all papers)")
    for r in search(q_vec, collection, top_k=3):
        print(f"  {r['score']:.3f}  {r['id']}")

    print(f"\nQ: {question}  (only paper='videoseal')  <- metadata filter")
    for r in search(q_vec, collection, top_k=3, paper="videoseal"):
        print(f"  {r['score']:.3f}  {r['id']}")
