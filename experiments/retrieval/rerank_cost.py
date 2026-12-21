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

Run (a CPU job: loading the models and ~3,000 cross-encoder passes is too heavy
for the login node):
    sbatch experiments/retrieval/rerank_cost.sbatch

Writes results/rerank_cost.md (committed).
"""

import json
import os
import sys
import time

import torch

import settings
import chunkers
import metrics
import retrievers

# (label, reranker model or None, candidates)
VARIANTS = [
    ("hybrid, no reranker",        None,                       0),
    ("v2-m3, top 30 (benchmark)",  "BAAI/bge-reranker-v2-m3",  30),
    ("v2-m3, top 10",              "BAAI/bge-reranker-v2-m3",  10),
    ("base, top 30",               "BAAI/bge-reranker-base",   30),
    ("base, top 10",               "BAAI/bge-reranker-base",   10),
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))
    torch.set_num_threads(threads)
    print(f"device: CPU, {threads} threads", flush=True)

    blocks = json.loads(settings.BLOCKS_FILE.read_text(encoding="utf-8"))
    questions = json.loads(settings.QUESTIONS_FILE.read_text(encoding="utf-8"))
    chunks = chunkers.build("section_header", blocks)
    texts = [q["question"] for q in questions]
    # Embeddings come from the benchmark's cache (same model, same chunk texts),
    # so only the reranker itself is timed below.
    first_stage = retrievers.Retriever("hybrid", chunks, texts)
    orders = {q["question"]: first_stage.ranking(q["question"]) for q in questions}

    rows = []
    for label, model, n in VARIANTS:
        if model:
            # retrievers.get_reranker() reads these settings when it loads the model.
            settings.RERANK_MODEL = model
            retrievers._models.pop("rerank", None)
            reranker = retrievers.get_reranker()
        ranks, seconds = [], []
        for q in questions:
            order = orders[q["question"]]
            start = time.time()
            if model:
                head = order[:n]
                scores = reranker.predict([(q["question"], chunks[i]["embed_text"]) for i in head],
                                          batch_size=n, show_progress_bar=False)
                head = [head[i] for i in sorted(range(len(head)), key=lambda i: -scores[i])]
                order = head + order[n:]
            seconds.append(time.time() - start)
            rank, _ = metrics.evaluate([chunks[i] for i in order[:metrics.MAX_RANK]], q["paper"], q["evidence"])
            ranks.append(rank)
        hits = [0 < r <= settings.MAIN_K for r in ranks]
        rows.append((label, ranks, hits, sorted(seconds)))
        print(f"{label:<28} R@5 {metrics.recall_at(ranks, 5):.3f}  "
              f"median {1000 * seconds[len(seconds) // 2]:.0f} ms/query", flush=True)

    reference = rows[1][2]   # paired tests against the benchmark's reranker
    lines = [
        "# Reranker cost on CPU (21 papers, 107 questions)",
        "",
        f"CPU only, {threads} threads. First stage: section chunks + header, BM25 + dense with RRF.",
        "Time = reranking only (first stage excluded), per question.",
        "",
        "| variant | R@1 | R@5 | R@5 95% CI | MRR@10 | median s/query | p90 s/query | vs v2-m3 top 30 (gained/lost, p) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, ranks, hits, secs in rows:
        lo, hi = metrics.bootstrap_ci(hits)
        gained, lost, p = metrics.mcnemar_p(reference, hits)
        lines.append(
            f"| {label} | {metrics.recall_at(ranks, 1):.3f} | {metrics.recall_at(ranks, 5):.3f} | "
            f"{lo:.2f}-{hi:.2f} | {metrics.mrr(ranks):.3f} | {secs[len(secs) // 2]:.2f} | "
            f"{secs[int(0.9 * len(secs))]:.2f} | {gained}/{lost}, p={p:.3f} |")
    md = "\n".join(lines) + "\n"
    out = settings.RESULTS_DIR / "rerank_cost.md"
    out.write_text(md, encoding="utf-8")
    print("\n" + md + f"wrote {out}")


if __name__ == "__main__":
    main()
