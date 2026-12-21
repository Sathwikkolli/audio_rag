"""
bm25.py  -  keyword search with the BM25 formula, written from scratch (~40 lines).

Why keyword search next to embeddings?
    An embedding squeezes a chunk into 768 numbers that capture its MEANING.
    That is great for paraphrases ("how is the mark found?" ~ "detector"),
    but rare exact terms get blurred: "PESQ", "ASVspoof2019", "XAttnMark",
    "SVD", a number like "16 bits". BM25 matches those words EXACTLY.

The BM25 score of a chunk for a query is a sum over the query words:

                          tf * (k1 + 1)
    score = sum  idf(w) * -----------------------------------------
           w in q         tf + k1 * (1 - b + b * len / avg_len)

    tf       how often word w appears in this chunk
    idf(w)   how RARE w is across all chunks: rare words count more
             ("watermark" is in every chunk here; "MUSHRA" is in a few)
    k1       saturation: the 10th "watermark" adds much less than the 1st
    b        length normalization: a long chunk has more words by chance

Run it for a tiny demo:
    python bm25.py
"""

import math
import re
from collections import Counter

import settings

# Very common English words carry no meaning for search. A short list is enough.
STOPWORDS = set("""a an and are as at be by does do for from has have how in is it its of on or
that the this to was were what when where which who why with their they than then
there these those can into about over under between more most also not no but""".split())


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers; "AudioSeal's" -> ["audioseal", "s"], stopwords removed."""
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS]


class BM25:
    def __init__(self, texts: list[str], k1: float = settings.BM25_K1, b: float = settings.BM25_B):
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]          # word counts per chunk
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg_len = sum(self.lengths) / len(self.lengths)

        # Document frequency: in how many chunks does each word appear?
        df = Counter()
        for d in self.docs:
            df.update(d.keys())
        n = len(self.docs)
        # The "+1 inside the log" form (as in Lucene) keeps idf positive even
        # for a word that appears in more than half of the chunks.
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}

    def scores(self, query: str) -> list[float]:
        """One BM25 score per chunk, in the same order as the texts given to __init__."""
        words = [w for w in tokenize(query) if w in self.idf]
        out = []
        for doc, length in zip(self.docs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len)
            s = 0.0
            for w in words:
                tf = doc.get(w, 0)
                if tf:
                    s += self.idf[w] * tf * (self.k1 + 1) / (tf + norm)
            out.append(s)
        return out


if __name__ == "__main__":
    chunks = [
        "AudioSeal detects the watermark at the sample level with a localization loss.",
        "The watermark is robust to MP3 compression and resampling.",
        "We report PESQ and STOI to measure perceptual quality.",
    ]
    index = BM25(chunks)
    for q in ["which metrics measure perceptual quality? PESQ", "sample-level localization"]:
        print(q, "->", [round(s, 2) for s in index.scores(q)])
