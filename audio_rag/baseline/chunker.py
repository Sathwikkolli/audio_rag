"""
chunker.py  -  STEP 2 of the RAG pipeline: CHUNK

Job:   pages of text  ->  smaller, overlapping chunks of text.

Input : the page records from loader.py
        {"paper": "audioseal", "page": 4, "text": "...600 words..."}
Output: chunk records
        {"id": "audioseal_p4_c0", "paper": "audioseal", "page": 4, "text": "...300 words..."}

Why chunk at all? Why not embed whole pages, or whole papers?
    1. PRECISION: one vector has to summarize ALL the text it was made from.
       A whole paper squeezed into one vector is a blurry "this is about
       watermarking". A 300-word chunk is a sharp "this is about AudioSeal's
       detector loss". Sharp vectors are what make search find the right spot.
    2. PROMPT SIZE: we paste the retrieved chunks into the LLM prompt.
       5 chunks x 300 words fits easily; 5 whole papers would not.

How we chunk: a SLIDING WINDOW over words.

    words:   w0 w1 w2 ... w299 w300 ... w549 w550 ... w799
    chunk 0: [w0 ............ w299]
    chunk 1:            [w250 ............ w549]       <- starts 250 words later,
    chunk 2:                        [w500 ............ w799]  so 50 words repeat

    step = CHUNK_SIZE - OVERLAP = 300 - 50 = 250

Run this file directly to see the chunks:
    python -m audio_rag.baseline.chunker
"""

from audio_rag import config


def split_words(words: list[str], size: int, overlap: int) -> list[list[str]]:
    """Slide a window of `size` words over `words`, moving `size - overlap` each time.

    This is the whole chunking algorithm. Everything else in this file is
    just bookkeeping (attaching paper/page info).
    """
    if overlap >= size:
        # If overlap == size, the window would never move -> infinite loop.
        raise ValueError("overlap must be smaller than size")

    step = size - overlap
    windows = []

    # range(0, len(words), step) gives start positions 0, 250, 500, 750, ...
    for start in range(0, len(words), step):
        windows.append(words[start : start + size])  # slicing past the end is safe in Python

        # Stop once a window has reached the last word. Without this, we'd
        # create one more tiny chunk made ONLY of words we already have.
        if start + size >= len(words):
            break

    return windows


def chunk_pages(
    pages: list[dict],
    size: int = config.CHUNK_SIZE_WORDS,
    overlap: int = config.CHUNK_OVERLAP_WORDS,
) -> list[dict]:
    """Turn every page into one or more chunks, keeping paper + page info."""
    chunks = []

    for page in pages:
        # .split() with no argument splits on any whitespace -> list of words.
        # We count in WORDS because it's simple and readable. (Embedding APIs
        # actually count TOKENS; 1 English word is roughly 1.3 tokens.)
        words = page["text"].split()

        for i, window in enumerate(split_words(words, size, overlap)):
            chunks.append({
                # A unique, human-readable id: paper, page, chunk number on that page.
                "id": f"{page['paper']}_p{page['page']}_c{i}",
                "paper": page["paper"],
                "page": page["page"],
                "text": " ".join(window),  # list of words -> one string again
            })

    return chunks


# NOTE on a design choice:
#   We chunk each PAGE separately, so a chunk never spans two pages.
#   + Every chunk has exactly ONE page number -> clean citations.
#   - A sentence that runs from the bottom of page 4 to the top of page 5
#     gets cut. With ~600-word pages this happens rarely, so we accept it.


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")

    from audio_rag.rag.loader import load_all_papers

    pages = load_all_papers()
    chunks = chunk_pages(pages)

    lengths = [len(c["text"].split()) for c in chunks]
    print(f"\n{len(pages)} pages  ->  {len(chunks)} chunks")
    print(f"chunk size (words): min {min(lengths)}, max {max(lengths)}, "
          f"average {sum(lengths) / len(lengths):.0f}")

    # Chunks per paper
    print("\nchunks per paper:")
    for paper in sorted({c["paper"] for c in chunks}):
        print(f"  {paper:<20} {sum(c['paper'] == paper for c in chunks)}")

    # SEE the overlap: the end of one chunk is the start of the next.
    # Find two consecutive chunks from the same page.
    for a, b in zip(chunks, chunks[1:]):
        if a["paper"] == b["paper"] and a["page"] == b["page"]:
            print(f"\n--- overlap between {a['id']} and {b['id']} ---")
            print(f"end of {a['id']}:   ...{' '.join(a['text'].split()[-config.CHUNK_OVERLAP_WORDS:])}")
            print(f"start of {b['id']}:    {' '.join(b['text'].split()[:config.CHUNK_OVERLAP_WORDS])}...")
            break
