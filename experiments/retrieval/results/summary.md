Questions: 107 (75 paraphrase, 32 keyword). Word budget: 1250 words. 95% CIs: bootstrap over questions.

### All questions

| config | R@1 | R@5 | R@5 95% CI | R@10 | R@20 | MRR@10 | R@budget | ms/query |
|---|---|---|---|---|---|---|---|---|
| 0 current system | 0.280 | **0.561** | 0.47-0.65 | 0.673 | 0.748 | 0.408 | 0.607 | 2 |
| 1 + clean parsing | 0.215 | **0.551** | 0.46-0.64 | 0.664 | 0.822 | 0.354 | 0.551 | 0 |
| 2 + section-aware | 0.280 | **0.589** | 0.50-0.68 | 0.692 | 0.813 | 0.401 | 0.645 | 0 |
| 3 + context header | 0.346 | **0.720** | 0.64-0.80 | 0.813 | 0.888 | 0.505 | 0.776 | 0 |
| 4 + BM25 hybrid (RRF) | 0.505 | **0.841** | 0.77-0.91 | 0.888 | 0.944 | 0.654 | 0.850 | 2 |
| 5 + reranker | 0.729 | **0.944** | 0.90-0.98 | 0.953 | 0.972 | 0.818 | 0.944 | 1321 |
| *BM25 only* | 0.533 | **0.832** | 0.76-0.90 | 0.916 | 0.935 | 0.662 | 0.869 | 1 |
| *dense + reranker* | 0.720 | **0.907** | 0.85-0.95 | 0.907 | 0.935 | 0.795 | 0.907 | 843 |
| *BGE-M3 dense* | 0.430 | **0.794** | 0.72-0.87 | 0.869 | 0.935 | 0.573 | 0.832 | 0 |
| *BGE-M3 hybrid + rerank* | 0.738 | **0.953** | 0.91-0.99 | 0.953 | 0.981 | 0.826 | 0.953 | 842 |
| *small-to-big, dense* | 0.439 | **0.766** | 0.68-0.84 | 0.907 | 0.925 | 0.585 | 0.841 | 1 |
| *small-to-big, hybrid + rerank* | 0.766 | **0.953** | 0.91-0.99 | 0.953 | 0.963 | 0.839 | 0.953 | 564 |
| *raw text, hybrid + rerank* | 0.589 | **0.822** | 0.75-0.89 | 0.841 | 0.869 | 0.691 | 0.822 | 848 |

*Italic* = side experiment (not a ladder step).

### Recall@5 by question style

| config | paraphrase | keyword |
|---|---|---|
| 0 current system | 0.547 | 0.594 |
| 1 + clean parsing | 0.533 | 0.594 |
| 2 + section-aware | 0.573 | 0.625 |
| 3 + context header | 0.653 | 0.875 |
| 4 + BM25 hybrid (RRF) | 0.787 | 0.969 |
| 5 + reranker | 0.920 | 1.000 |
| BM25 only | 0.760 | 1.000 |
| dense + reranker | 0.880 | 0.969 |
| BGE-M3 dense | 0.773 | 0.844 |
| BGE-M3 hybrid + rerank | 0.933 | 1.000 |
| small-to-big, dense | 0.720 | 0.875 |
| small-to-big, hybrid + rerank | 0.933 | 1.000 |
| raw text, hybrid + rerank | 0.773 | 0.938 |

### Recall@5 by question type

| config | definition (n=17) | method (n=26) | number (n=44) | table (n=3) | context (n=15) | multi (n=2) |
|---|---|---|---|---|---|---|
| 0 current system | 0.59 | 0.69 | 0.57 | 0.33 | 0.33 | 0.50 |
| 1 + clean parsing | 0.35 | 0.50 | 0.66 | 0.67 | 0.53 | 0.50 |
| 2 + section-aware | 0.65 | 0.62 | 0.59 | 0.33 | 0.60 | 0.00 |
| 3 + context header | 0.88 | 0.73 | 0.73 | 0.33 | 0.67 | 0.00 |
| 4 + BM25 hybrid (RRF) | 0.94 | 0.88 | 0.82 | 0.33 | 0.87 | 0.50 |
| 5 + reranker | 1.00 | 0.96 | 0.95 | 0.67 | 0.87 | 1.00 |
| BM25 only | 1.00 | 0.92 | 0.73 | 0.33 | 0.87 | 1.00 |
| dense + reranker | 0.94 | 0.92 | 0.93 | 0.67 | 0.87 | 0.50 |
| BGE-M3 dense | 0.88 | 0.77 | 0.82 | 0.33 | 0.73 | 1.00 |
| BGE-M3 hybrid + rerank | 1.00 | 0.96 | 0.95 | 0.67 | 0.93 | 1.00 |
| small-to-big, dense | 0.82 | 0.73 | 0.82 | 0.33 | 0.80 | 0.00 |
| small-to-big, hybrid + rerank | 1.00 | 0.96 | 0.98 | 0.67 | 0.87 | 1.00 |
| raw text, hybrid + rerank | 0.88 | 0.88 | 0.84 | 0.33 | 0.67 | 1.00 |

### Ladder steps: paired test on Recall@5

| step | R@5 before -> after | questions gained | lost | McNemar p |
|---|---|---|---|---|
| 1 + clean parsing | 0.561 -> 0.551 | 15 | 16 | 1.000 |
| 2 + section-aware | 0.551 -> 0.589 | 21 | 17 | 0.627 |
| 3 + context header | 0.589 -> 0.720 | 19 | 5 | 0.007 |
| 4 + BM25 hybrid (RRF) | 0.720 -> 0.841 | 15 | 2 | 0.002 |
| 5 + reranker | 0.841 -> 0.944 | 11 | 0 | 0.001 |
| **whole ladder** (0 current system -> 5 + reranker) | 0.561 -> 0.944 | 42 | 1 | 0.0000 |
