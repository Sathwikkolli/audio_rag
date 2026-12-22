# Reranker cost on CPU (21 papers, 107 questions)

First stage: section chunks + header, BM25 + dense with RRF. Recall: all 107 questions.
Time: reranking only (first stage excluded), on 4 CPU threads, 11 questions (every 10th).

| variant | R@1 | R@5 | R@5 95% CI | MRR@10 | CPU median s/query | CPU max s/query | vs v2-m3 top 30 (gained/lost, p) |
|---|---|---|---|---|---|---|---|
| hybrid, no reranker | 0.505 | 0.841 | 0.77-0.91 | 0.654 | 0.00 | 0.00 | 0/11, p=0.001 |
| v2-m3, top 30 (benchmark) | 0.729 | 0.944 | 0.90-0.98 | 0.818 | 30.42 | 35.01 | 0/0, p=1.000 |
| v2-m3, top 10 | 0.701 | 0.888 | 0.82-0.94 | 0.780 | 9.27 | 9.35 | 0/6, p=0.031 |
| base, top 30 | 0.617 | 0.916 | 0.86-0.96 | 0.753 | 9.37 | 9.46 | 0/3, p=0.250 |
| base, top 10 | 0.617 | 0.879 | 0.81-0.93 | 0.732 | 2.78 | 2.83 | 0/7, p=0.016 |
