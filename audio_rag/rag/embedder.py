"""
embedder.py  -  STEP 3 (embed chunks) and STEP 5 (embed the question)

Job:   text  ->  vector (a list of 768 numbers)

What is an embedding?
    An embedding model reads a piece of text and outputs a fixed-length list
    of numbers that represents its MEANING. Texts with similar meaning get
    vectors that point in a similar direction:

        "AudioSeal detects watermarks per sample"   -> [ 0.02, -0.11, 0.07, ...]
        "the detector localizes the watermark"      -> [ 0.03, -0.09, 0.06, ...]   close!
        "video frames are compressed with H.264"    -> [-0.08,  0.04, 0.01, ...]   far

    That's what makes "search by meaning" possible: a question and the chunk
    that answers it end up close together, even if they use different words.

Which model?
    BAAI/bge-base-en-v1.5, an open-source model that runs on YOUR computer
    through the sentence-transformers library. The first run downloads it
    (~440 MB, into D:\\hf_cache - see config.py); after that it works offline,
    with no API key, no cost and no rate limits.

Why is ONE file used for both step 3 and step 5?
    Chunks and questions MUST go through the same model, or their vectors
    can't be compared. Putting both in one file makes that hard to get wrong.

Run this file directly for a small demo:
    python -m audio_rag.rag.embedder
"""

from audio_rag import config  # import FIRST: it sets HF_HOME before sentence_transformers loads

import numpy as np
from sentence_transformers import SentenceTransformer

# Load the model ONCE, when this file is imported, and reuse it for every call.
# Loading reads ~440 MB of weights into RAM, which takes a few seconds -
# you would not want to do that for every single question.
model = SentenceTransformer(config.EMBED_MODEL)


def embed_texts(texts: list[str]) -> np.ndarray:
    """Turn a list of texts into vectors. Returns shape (len(texts), 768)."""
    return model.encode(
        texts,
        batch_size=config.EMBED_BATCH_SIZE,  # texts processed together on the CPU
        normalize_embeddings=True,           # make every vector length 1, so that
                                             # cosine similarity = dot product (store.py)
        convert_to_numpy=True,
        show_progress_bar=len(texts) > 1,    # progress bar for big jobs only
    ).astype(np.float32)


def embed_chunks(chunks: list[dict]) -> np.ndarray:
    """STEP 3: embed every chunk. Row i of the result belongs to chunks[i].

    Chunks get no query prefix. If a chunk has a context header
    ("Paper: <title> | Section: <section>", see chunkers.add_header), the
    model reads the header line + the text, so the vector also knows WHICH
    paper and section the text is from. That alone raised Recall@5 from
    0.59 to 0.72 in the retrieval benchmark.
    """
    texts = [chunk.get("embed_text", chunk["text"]) for chunk in chunks]
    return embed_texts(texts)


def embed_question(question: str) -> np.ndarray:
    """STEP 5: embed a single question. Returns ONE vector of shape (768,).

    The question gets BGE's instruction prefix, which tells the model
    "this is a search query", so it lands closer to the chunks that ANSWER it.
    """
    return embed_texts([config.BGE_QUERY_PREFIX + question])[0]  # [0] = the only row


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    from audio_rag.baseline.chunker import chunk_pages
    from audio_rag.rag.loader import load_all_papers

    chunks = chunk_pages(load_all_papers())

    # How many chunks are too long for the model? (It would ignore their end.)
    limit = model.max_seq_length
    token_counts = [len(model.tokenizer(c["text"])["input_ids"]) for c in chunks]
    too_long = sum(n > limit for n in token_counts)
    print(f"\nmodel reads at most {limit} tokens; chunk tokens: "
          f"average {np.mean(token_counts):.0f}, max {max(token_counts)}; "
          f"{too_long}/{len(chunks)} chunks are over the limit")

    # Pick 3 chunks from 3 DIFFERENT papers.
    sample = []
    for paper in sorted({c["paper"] for c in chunks}):
        sample.append(next(c for c in chunks if c["paper"] == paper and c["page"] == 1))

    vectors = embed_chunks(sample)
    print(f"\nembedded {len(sample)} chunks -> array of shape {vectors.shape}")
    print(f"first 5 numbers of {sample[0]['id']}: {np.round(vectors[0][:5], 4)}")
    print(f"length of each vector: {np.round(np.linalg.norm(vectors, axis=1), 4)}")

    # A preview of RETRIEVAL: which chunk is closest in meaning to a question?
    question = "How can a watermark survive zero-shot voice cloning?"
    q_vec = embed_question(question)
    print(f"\nquestion: {question!r}")
    for chunk, vec in zip(sample, vectors):
        similarity = float(np.dot(q_vec, vec))  # 1 = same meaning, ~0 = unrelated
        print(f"  similarity {similarity:.3f}  <-  {chunk['id']}")
