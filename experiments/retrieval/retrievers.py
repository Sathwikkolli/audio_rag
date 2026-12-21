"""
retrievers.py  -  STEP 3 of the retrieval benchmark: question -> ranked chunks.

Every retriever answers the same call:
    ranking(question) -> list of chunk positions, best first

    dense       BGE-base embeddings, exact cosine search (numpy, no HNSW, so no
                approximate-search noise in the comparison). The live RAG's retriever.
    m3          the same, with BGE-M3 (568M params) instead of BGE-base (110M).
    bm25        keyword search (bm25.py).
    hybrid      dense + BM25, merged with Reciprocal Rank Fusion (RRF).
    hybrid_m3   M3 dense + BM25, merged with RRF.
    ...+rerank  take the top RERANK_CANDIDATES of the retriever above and
                re-order them with a CROSS-ENCODER.

Bi-encoder vs cross-encoder (the key idea behind the reranker):
    A bi-encoder (BGE) embeds the question and each chunk SEPARATELY, so chunk
    vectors can be computed once and searched fast, but the model never sees
    question and chunk together. A cross-encoder reads "question [SEP] chunk"
    as ONE input and outputs a relevance score: much more accurate, but it
    must run once per (question, chunk) pair, so it can only re-score a short
    list. Hence: retrieve 30 cheaply, rerank 30 carefully, keep the top 5.
"""

import hashlib

import numpy as np

import settings
from bm25 import BM25

_models = {}   # load each model once per run


def get_embedder(name: str):
    if name not in _models:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer(name)
        model.max_seq_length = min(model.max_seq_length, 1024)   # M3 allows 8k; chunks are < 600 tokens
        _models[name] = model
    return _models[name]


def get_reranker():
    if "rerank" not in _models:
        from sentence_transformers import CrossEncoder
        _models["rerank"] = CrossEncoder(settings.RERANK_MODEL, max_length=settings.RERANK_MAX_TOKENS)
    return _models["rerank"]


def embed(model_name: str, texts: list[str]) -> np.ndarray:
    """Embed texts (normalized vectors), cached on disk by model + exact texts.

    The cache means each chunking strategy is embedded once, even though
    several configs reuse it, and re-runs after a code change are fast.
    """
    key = hashlib.sha1((model_name + "\x00" + "\x00".join(texts)).encode()).hexdigest()[:16]
    path = settings.CACHE_DIR / f"{model_name.replace('/', '_')}_{key}.npy"
    if path.exists():
        return np.load(path)
    vectors = get_embedder(model_name).encode(
        texts, batch_size=settings.EMBED_BATCH_SIZE, normalize_embeddings=True,
        convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
    settings.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors


def rrf(rankings: list[list[int]], k: int = settings.RRF_K) -> list[int]:
    """Reciprocal Rank Fusion: merge rankings using only the RANK of each item.

    score(chunk) = sum over rankings of 1 / (k + rank)

    Why ranks and not scores? A cosine similarity (0.3-0.9) and a BM25 score
    (0-40) are on different scales; adding them would need tuning. Ranks are
    comparable for free. k = 60 dampens the difference between rank 1 and 2.
    """
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


class Retriever:
    """Build once per (chunks, retriever name); then call .ranking(question)."""

    def __init__(self, name: str, chunks: list[dict], questions: list[str]):
        self.base, _, rerank = name.partition("+")
        self.rerank = rerank == "rerank"
        self.texts = [c["embed_text"] for c in chunks]

        if self.base in ("dense", "hybrid"):
            self.dense_model, self.prefix = settings.EMBED_MODEL, settings.BGE_QUERY_PREFIX
        elif self.base in ("m3", "hybrid_m3"):
            self.dense_model, self.prefix = settings.M3_MODEL, ""   # M3 needs no query prefix
        else:
            self.dense_model = None
        if self.dense_model:
            self.vectors = embed(self.dense_model, self.texts)
            # All questions in one batch (one cache file), looked up by text later.
            q_vectors = embed(self.dense_model, [self.prefix + q for q in questions])
            self.q_vectors = dict(zip(questions, q_vectors))
        if self.base in ("bm25", "hybrid", "hybrid_m3"):
            self.bm25 = BM25(self.texts)

    def dense_ranking(self, question: str) -> list[int]:
        q = self.q_vectors[question]
        return list(np.argsort(-(self.vectors @ q)))   # cosine = dot product (normalized)

    def bm25_ranking(self, question: str) -> list[int]:
        return list(np.argsort(-np.array(self.bm25.scores(question)), kind="stable"))

    def ranking(self, question: str) -> list[int]:
        if self.base in ("dense", "m3"):
            order = self.dense_ranking(question)
        elif self.base == "bm25":
            order = self.bm25_ranking(question)
        else:   # hybrid: fuse the top of both lists (deeper ranks add ~nothing to RRF)
            depth = 100
            order = rrf([self.dense_ranking(question)[:depth], self.bm25_ranking(question)[:depth]])
        order = [int(i) for i in order]

        if self.rerank:
            head = order[:settings.RERANK_CANDIDATES]
            scores = get_reranker().predict([(question, self.texts[i]) for i in head],
                                            batch_size=settings.RERANK_CANDIDATES, show_progress_bar=False)
            head = [head[i] for i in np.argsort(-np.asarray(scores), kind="stable")]
            order = head + order[settings.RERANK_CANDIDATES:]
        return order
