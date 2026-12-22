"""
rerank_cost.py  -  how much reranker can the live RAG afford on a CPU?

The benchmark (run_benchmark.py, on a V100) showed the reranker is the most
expensive ladder step: ~1.3 s per question on the GPU for bge-reranker-v2-m3
over 30 candidates. The live chat (ask.py) runs on a CPU, so before choosing a
default we measure, on CPU, the same 21-paper setup with:

    reranker model      bge-reranker-v2-m3 (568M params)  vs  bge-reranker-base (278M)
    candidates          30 (the benchmark)                vs  10

Everything else is config "5 + reranker": section chunks + context header,
BM25 + dense fused with RRF, then the reranker re-orders the top N.
"hybrid, no reranker" (config 4) is the reference row.

Recall does not depend on the device, but time does. A first attempt ran all
107 questions on 4 CPU cores and v2-m3 alone had not finished after 30 minutes,
so the work is split:
    recall    all 107 questions, on the GPU (fast; same numbers as on a CPU)
    CPU time  every 10th question (11), on CPU_THREADS cores of the same node

Run (one GPU job):
    sbatch experiments/retrieval/rerank_cost.sbatch

Writes results/rerank_cost.md (committed).
"""

import json
import sys
import time

import torch

import settings
import chunkers
import metrics
import retrievers

CPU_THREADS = 4          # a typical laptop; the live chat runs on a CPU
CPU_SAMPLE_EVERY = 10    # time every 10th question on the CPU

# (label, reranker model or None, candidates)
VARIANTS = [
    ("hybrid, no reranker",        None,                       0),
    ("v2-m3, top 30 (benchmark)",  "BAAI/bge-reranker-v2-m3",  30),
    ("v2-m3, top 10",              "BAAI/bge-reranker-v2-m3",  10),
    ("base, top 30",               "BAAI/bge-reranker-base",   30),
    ("base, top 10",               "BAAI/bge-reranker-base",   10),
]


def rerank(model, question: str, order: list[int], n: int, chunks: list[dict]) -> list[int]:
    """Re-order the top n of a ranking with a cross-encoder (as retrievers.py does)."""
    head = order[:n]
    scores = model.predict([(question, chunks[i]["embed_text"]) for i in head],
                           batch_size=n, show_progress_bar=False)
    head = [head[i] for i in sorted(range(len(head)), key=lambda i: -scores[i])]
    return head + order[n:]


def main() -> None:
    from sentence_transformers import CrossEncoder

    sys.stdout.reconfigure(encoding="utf-8")
    torch.set_num_threads(CPU_THREADS)
    gpu = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"recall on {gpu}; CPU time with {CPU_THREADS} threads", flush=True)

    blocks = json.loads(settings.BLOCKS_FILE.read_text(encoding="utf-8"))
    questions = json.loads(settings.QUESTIONS_FILE.read_text(encoding="utf-8"))
    chunks = chunkers.build("section_header", blocks)
    texts = [q["question"] for q in questions]
    # Embeddings come from the benchmark's cache (same model, same chunk texts),
    # so only the reranker itself is timed below.
    first_stage = retrievers.Retriever("hybrid", chunks, texts)
    orders = {q["question"]: first_stage.ranking(q["question"]) for q in questions}

    sample = questions[::CPU_SAMPLE_EVERY]
    rows = []
    for label, model_name, n in VARIANTS:
        ranks, seconds = [], [0.0]
        if model_name:
            on_gpu = CrossEncoder(model_name, max_length=settings.RERANK_MAX_TOKENS, device=gpu)
            on_cpu = CrossEncoder(model_name, max_length=settings.RERANK_MAX_TOKENS, device="cpu")
            seconds = []
            for q in sample:
                start = time.time()
                rerank(on_cpu, q["question"], orders[q["question"]], n, chunks)
                seconds.append(time.time() - start)
        for q in questions:
            order = orders[q["question"]]
            if model_name:
                order = rerank(on_gpu, q["question"], order, n, chunks)
            rank, _ = metrics.evaluate([chunks[i] for i in order[:metrics.MAX_RANK]], q["paper"], q["evidence"])
            ranks.append(rank)
        hits = [0 < r <= settings.MAIN_K for r in ranks]
        rows.append((label, ranks, hits, sorted(seconds)))
        print(f"{label:<28} R@5 {metrics.recall_at(ranks, 5):.3f}  "
              f"CPU median {sorted(seconds)[len(seconds) // 2]:.1f} s/query", flush=True)

    reference = rows[1][2]   # paired tests against the benchmark's reranker
    lines = [
        "# Reranker cost on CPU (21 papers, 107 questions)",
        "",
        "First stage: section chunks + header, BM25 + dense with RRF. Recall: all 107 questions.",
        f"Time: reranking only (first stage excluded), on {CPU_THREADS} CPU threads, "
        f"{len(sample)} questions (every {CPU_SAMPLE_EVERY}th).",
        "",
        "| variant | R@1 | R@5 | R@5 95% CI | MRR@10 | CPU median s/query | CPU max s/query | vs v2-m3 top 30 (gained/lost, p) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, ranks, hits, secs in rows:
        lo, hi = metrics.bootstrap_ci(hits)
        gained, lost, p = metrics.mcnemar_p(reference, hits)
        lines.append(
            f"| {label} | {metrics.recall_at(ranks, 1):.3f} | {metrics.recall_at(ranks, 5):.3f} | "
            f"{lo:.2f}-{hi:.2f} | {metrics.mrr(ranks):.3f} | {secs[len(secs) // 2]:.2f} | "
            f"{secs[-1]:.2f} | {gained}/{lost}, p={p:.3f} |")
    md = "\n".join(lines) + "\n"
    out = settings.RESULTS_DIR / "rerank_cost.md"
    out.write_text(md, encoding="utf-8")
    print("\n" + md + f"wrote {out}")


if __name__ == "__main__":
    main()
