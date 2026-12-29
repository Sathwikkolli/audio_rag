"""
hybrid_search.py  -  STEP 6 (RETRIEVE), the version the retrieval benchmark picked

Job:   question  ->  the TOP_K chunks most likely to contain the answer

The first version of this RAG used dense search only (store.search: BGE
vectors + cosine). The benchmark in experiments/retrieval/ showed that two
cheap additions find the right passage much more often (Recall@5 on 107
gold questions, 21 papers):

    dense only, raw page text                  0.561   <- the old live system
    + clean blocks, section chunks, header     0.720
    + BM25 keyword search, fused with RRF      0.841   <- this file, default
    + cross-encoder reranker (optional)        0.944   <- USE_RERANKER = True

How one question flows through here:

    question ──► dense search (Chroma, BGE)  ──► top 100 by meaning  ─┐
             └─► BM25 keyword search         ──► top 100 by words    ─┴─► RRF merge
                                                                            │
                         (optional) cross-encoder re-scores the top 30 ◄────┘
                                                                            │
                                                               top TOP_K chunks

Why both searches? They fail on DIFFERENT questions. Dense search matches
paraphrases ("how is the mark found?" ~ "detector") but blurs rare exact terms
("PESQ", "ASVspoof2019", "32 bps"); BM25 matches exact terms but not paraphrases.
RRF only looks at the RANK of each chunk in each list, so the two scores never
have to be put on the same scale.

The BM25 and RRF code is imported from the benchmark itself, so the live system
runs exactly what was measured.

Run this file directly for a demo (needs the index: python -m audio_rag.rag.build_index):
    python -m audio_rag.rag.hybrid_search
"""

import sys

from audio_rag import config

sys.path.append(str(config.RETRIEVAL_EXPERIMENT_DIR))   # the benchmark's bm25.py and retrievers.py
from bm25 import BM25  # noqa: E402
from retrievers import rrf  # noqa: E402

from audio_rag.rag import store  # noqa: E402


class HybridSearcher:
    """Build once (at startup), then call .search(question) for every question."""

    def __init__(self, collection):
        """Load all chunks into memory and prepare BM25 (and the reranker, if switched on)."""
        self.collection = collection

        # BM25 needs every chunk's words in memory. Chroma already has them:
        # fetch all records once (a few hundred chunks, < 1 second).
        records = collection.get(include=["documents", "metadatas"])
        self.chunks = [
            {"id": chunk_id, "paper": meta["paper"], "page": meta["page"],
             "page_end": meta.get("page_end", meta["page"]),   # missing in an index built before page ranges
             "section": meta.get("section", ""), "header": meta.get("header", ""), "text": text}
            for chunk_id, text, meta in zip(records["ids"], records["documents"], records["metadatas"])
        ]
        self.position = {c["id"]: i for i, c in enumerate(self.chunks)}

        # BM25 sees the same text the embedder saw: header + chunk.
        self.search_texts = [retrieval_text(c) for c in self.chunks]
        self.bm25 = BM25(self.search_texts, k1=config.BM25_K1, b=config.BM25_B)

        self.reranker = None
        if config.USE_RERANKER:
            from sentence_transformers import CrossEncoder
            self.reranker = CrossEncoder(config.RERANK_MODEL, max_length=config.RERANK_MAX_TOKENS)

    def search(self, question: str, top_k: int = config.TOP_K, paper: str | None = None) -> list[dict]:
        """The top_k chunks for a question, best first. paper: search only that paper."""
        from audio_rag.rag.embedder import embed_question   # imported late: loading BGE takes a few seconds

        # 1. Dense: Chroma's nearest neighbours by meaning.
        dense = store.search(embed_question(question), self.collection,
                             top_k=config.HYBRID_DEPTH, paper=paper)
        dense_ranking = [self.position[c["id"]] for c in dense]

        # 2. BM25: score every chunk, keep the best HYBRID_DEPTH (same paper filter).
        scores = self.bm25.scores(question)
        allowed = [i for i in range(len(self.chunks)) if paper is None or self.chunks[i]["paper"] == paper]
        bm25_ranking = sorted(allowed, key=lambda i: -scores[i])[:config.HYBRID_DEPTH]

        # 3. Fuse the two rankings by rank only.
        order = rrf([dense_ranking, bm25_ranking], k=config.RRF_K)

        # 4. Optional: the cross-encoder reads question + chunk together and re-orders the head.
        rerank_scores = {}
        if self.reranker is not None:
            head = order[:config.RERANK_CANDIDATES]
            pair_scores = self.reranker.predict([(question, self.search_texts[i]) for i in head],
                                                batch_size=len(head), show_progress_bar=False)
            rerank_scores = dict(zip(head, pair_scores))
            order = sorted(head, key=lambda i: -rerank_scores[i]) + order[len(head):]

        # The "score" shown in ask.py: the reranker's relevance if it ran, else the RRF rank score.
        results = []
        for rank, i in enumerate(order[:top_k], start=1):
            score = float(rerank_scores[i]) if rerank_scores else 1.0 / (config.RRF_K + rank)
            results.append({**self.chunks[i], "score": score})
        return results


def retrieval_text(chunk: dict) -> str:
    """What the retrievers see: the context header line, then the chunk text.

    The header ("Paper: AudioSeal: Proactive ... | Section: 3.1 Detector") tells a
    chunk which paper and section it belongs to. "Our method improves robustness"
    on its own does not say WHICH method. The LLM still gets the plain text.
    """
    return f"{chunk['header']}\n{chunk['text']}" if chunk.get("header") else chunk["text"]


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")

    searcher = HybridSearcher(store.load_index())
    for question in ["How is the watermark detected?",
                     "What bitrate does WavMark embed at?"]:
        print(f"\nQ: {question}")
        for r in searcher.search(question):
            print(f"  {r['score']:.4f}  {r['paper']} p.{r['page']}  [{r['section'][:40]}]  ({r['id']})")
