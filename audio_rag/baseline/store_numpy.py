"""
store_numpy.py  -  the ORIGINAL hand-made vector store (numpy, brute-force search)

Kept for learning and comparison: store.py now uses Chroma instead.
Compare both with:  python -m audio_rag.baseline.compare_stores
It reads index/ (vectors.npy + chunks.json), built by the earlier version.

Job:   keep the chunk vectors on disk, and find the chunks closest to a question.

This file IS our "vector database". It has three functions:
    save_index(chunks, vectors)  ->  writes index/vectors.npy + index/chunks.json
    load_index()                 ->  reads them back into RAM
    search(question_vector, ...) ->  returns the TOP_K most similar chunks

How the two files are linked: BY POSITION.

    vectors.npy  (rows)            chunks.json  (list items)
    row 0  [0.01, -0.05, ...]  <->  item 0  {"id": "2505.21568v2_p1_c0", ...}
    row 1  [0.03,  0.02, ...]  <->  item 1  {"id": "2505.21568v2_p1_c1", ...}
    ...

    So "the best match is row 42" means "the best match is chunks[42]".

Run this file directly for a demo that needs NO API calls:
    python -m audio_rag.rag.store
"""

import json

import numpy as np

from audio_rag import config


# ---------------------------------------------------------------------------
# STEP 4: save / load
# ---------------------------------------------------------------------------
def save_index(chunks: list[dict], vectors: np.ndarray) -> None:
    """Write the vectors and the chunks to the index/ folder."""
    # Safety check: one vector per chunk, or the position link is broken.
    assert len(chunks) == len(vectors), "chunks and vectors must have the same length"

    config.INDEX_DIR.mkdir(exist_ok=True)  # create index/ if it doesn't exist

    # np.save writes the array in numpy's binary .npy format (fast, compact).
    np.save(config.VECTORS_FILE, vectors)

    # JSON is plain text, so you can open chunks.json and read it.
    # We also record WHICH embedding model made the vectors (see load_index).
    data = {"embed_model": config.EMBED_MODEL, "chunks": chunks}
    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)

    print(f"saved {len(chunks)} chunks + vectors {vectors.shape} to {config.INDEX_DIR}")


def load_index() -> tuple[list[dict], np.ndarray]:
    """Read the vectors and chunks back from disk. Returns (chunks, vectors)."""
    if not config.VECTORS_FILE.exists():
        raise FileNotFoundError("No index found. Run  python -m audio_rag.rag.build_index  first.")

    vectors = np.load(config.VECTORS_FILE)
    with open(config.CHUNKS_FILE, encoding="utf-8") as f:
        data = json.load(f)

    # The golden rule of embeddings: questions must be embedded with the SAME
    # model as the chunks. If you change EMBED_MODEL in config.py, the old
    # index is useless - this check catches that instead of returning garbage.
    if data["embed_model"] != config.EMBED_MODEL:
        raise ValueError(
            f"Index was built with {data['embed_model']!r} but config says "
            f"{config.EMBED_MODEL!r}. Re-run  python -m audio_rag.rag.build_index"
        )

    return data["chunks"], vectors


# ---------------------------------------------------------------------------
# STEP 6: search
# ---------------------------------------------------------------------------
def search(
    question_vector: np.ndarray,
    chunks: list[dict],
    vectors: np.ndarray,
    top_k: int = config.TOP_K,
) -> list[dict]:
    """Return the top_k chunks whose vectors are most similar to the question.

    Similarity measure: COSINE SIMILARITY = how much two vectors point in the
    same direction (1 = same direction/meaning, 0 = unrelated).
    For vectors of length 1 (Voyage's are), cosine similarity is simply the
    DOT PRODUCT:  a . b = a[0]*b[0] + a[1]*b[1] + ... + a[1023]*b[1023]
    """
    # ONE line does the whole search: matrix (N, 1024) @ vector (1024,) -> (N,)
    # i.e. the dot product of the question with EVERY chunk vector at once.
    scores = vectors @ question_vector

    # argsort gives the positions that would sort scores from LOW to HIGH.
    # [::-1] reverses it (HIGH to LOW), [:top_k] keeps the best top_k.
    best_positions = np.argsort(scores)[::-1][:top_k]

    results = []
    for pos in best_positions:
        # {**chunk, ...} = a COPY of the chunk dict with an extra "score" key,
        # so we don't modify the original chunks list.
        results.append({**chunks[pos], "score": float(scores[pos])})
    return results


if __name__ == "__main__":
    # A TOY example with 3-number vectors instead of 1024, so you can do the
    # math in your head. Pretend each number measures one "topic":
    #                       [audio, watermark, video]
    toy_chunks = [
        {"id": "toy_audio_wm", "text": "audio watermarking"},
        {"id": "toy_video_wm", "text": "video watermarking"},
        {"id": "toy_audio_asr", "text": "speech recognition"},
    ]
    toy_vectors = np.array([
        [0.7, 0.7, 0.0],   # audio + watermark
        [0.0, 0.7, 0.7],   # watermark + video
        [1.0, 0.0, 0.0],   # audio only
    ], dtype=np.float32)
    # Make every row length 1, like Voyage's vectors.
    toy_vectors /= np.linalg.norm(toy_vectors, axis=1, keepdims=True)

    question = np.array([0.6, 0.8, 0.0], dtype=np.float32)  # "audio watermark?" (length 1)

    print("question vector [audio, watermark, video] =", question)
    print("scores (dot products):", np.round(toy_vectors @ question, 3))
    print("\ntop 2 results:")
    for r in search(question, toy_chunks, toy_vectors, top_k=2):
        print(f"  {r['score']:.3f}  {r['id']}")

    # And the save/load round trip, if a real index already exists:
    if config.VECTORS_FILE.exists():
        chunks, vectors = load_index()
        print(f"\nreal index on disk: {len(chunks)} chunks, vectors {vectors.shape}")
    else:
        print("\n(no real index yet - build_index.py will create it)")
