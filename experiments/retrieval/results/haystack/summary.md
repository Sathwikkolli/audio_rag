Questions: 107 (75 paraphrase, 32 keyword). Word budget: 1250 words. 95% CIs: bootstrap over questions.

### All questions

| config | R@1 | R@5 | R@5 95% CI | R@10 | R@20 | MRR@10 | R@budget | ms/query |
|---|---|---|---|---|---|---|---|---|
| 0 current system | 0.243 | **0.514** | 0.42-0.61 | 0.617 | 0.682 | 0.361 | 0.551 | 1 |
| 1 + clean parsing | 0.150 | **0.458** | 0.36-0.55 | 0.561 | 0.682 | 0.274 | 0.458 | 1 |
| 2 + section-aware | 0.252 | **0.514** | 0.42-0.61 | 0.617 | 0.692 | 0.356 | 0.570 | 1 |
| 3 + context header | 0.299 | **0.673** | 0.59-0.76 | 0.757 | 0.813 | 0.454 | 0.729 | 1 |
| 4 + BM25 hybrid (RRF) | 0.514 | **0.832** | 0.76-0.90 | 0.869 | 0.925 | 0.641 | 0.832 | 5 |
| 5 + reranker | 0.692 | **0.897** | 0.83-0.95 | 0.925 | 0.935 | 0.780 | 0.907 | 1259 |
| *BM25 only* | 0.495 | **0.776** | 0.69-0.85 | 0.860 | 0.916 | 0.619 | 0.813 | 4 |
| *dense + reranker* | 0.645 | **0.832** | 0.76-0.90 | 0.841 | 0.850 | 0.721 | 0.832 | 844 |
| *BGE-M3 dense* | 0.393 | **0.748** | 0.66-0.83 | 0.832 | 0.907 | 0.535 | 0.785 | 1 |
| *BGE-M3 hybrid + rerank* | 0.692 | **0.907** | 0.85-0.96 | 0.944 | 0.963 | 0.787 | 0.916 | 851 |
| *small-to-big, dense* | 0.374 | **0.710** | 0.63-0.79 | 0.822 | 0.897 | 0.513 | 0.785 | 1 |
| *small-to-big, hybrid + rerank* | 0.738 | **0.916** | 0.86-0.96 | 0.935 | 0.935 | 0.810 | 0.925 | 546 |
| *raw text, hybrid + rerank* | 0.523 | **0.757** | 0.67-0.84 | 0.813 | 0.850 | 0.634 | 0.757 | 849 |

*Italic* = side experiment (not a ladder step).

### Recall@5 by question style

| config | paraphrase | keyword |
|---|---|---|
| 0 current system | 0.520 | 0.500 |
| 1 + clean parsing | 0.453 | 0.469 |
| 2 + section-aware | 0.507 | 0.531 |
| 3 + context header | 0.627 | 0.781 |
| 4 + BM25 hybrid (RRF) | 0.787 | 0.938 |
| 5 + reranker | 0.853 | 1.000 |
| BM25 only | 0.680 | 1.000 |
| dense + reranker | 0.787 | 0.938 |
| BGE-M3 dense | 0.720 | 0.812 |
| BGE-M3 hybrid + rerank | 0.867 | 1.000 |
| small-to-big, dense | 0.680 | 0.781 |
| small-to-big, hybrid + rerank | 0.880 | 1.000 |
| raw text, hybrid + rerank | 0.693 | 0.906 |

### Recall@5 by question type

| config | definition (n=17) | method (n=26) | number (n=44) | table (n=3) | context (n=15) | multi (n=2) |
|---|---|---|---|---|---|---|
| 0 current system | 0.53 | 0.69 | 0.50 | 0.33 | 0.27 | 0.50 |
| 1 + clean parsing | 0.24 | 0.42 | 0.59 | 0.33 | 0.47 | 0.00 |
| 2 + section-aware | 0.53 | 0.54 | 0.52 | 0.33 | 0.53 | 0.00 |
| 3 + context header | 0.71 | 0.73 | 0.70 | 0.33 | 0.60 | 0.00 |
| 4 + BM25 hybrid (RRF) | 0.88 | 0.85 | 0.86 | 0.33 | 0.80 | 0.50 |
| 5 + reranker | 0.94 | 0.96 | 0.91 | 0.33 | 0.80 | 1.00 |
| BM25 only | 0.82 | 0.85 | 0.73 | 0.33 | 0.80 | 1.00 |
| dense + reranker | 0.88 | 0.85 | 0.89 | 0.33 | 0.73 | 0.50 |
| BGE-M3 dense | 0.65 | 0.77 | 0.82 | 0.33 | 0.73 | 0.50 |
| BGE-M3 hybrid + rerank | 0.94 | 0.96 | 0.91 | 0.67 | 0.80 | 1.00 |
| small-to-big, dense | 0.71 | 0.73 | 0.77 | 0.33 | 0.67 | 0.00 |
| small-to-big, hybrid + rerank | 1.00 | 0.96 | 0.93 | 0.33 | 0.80 | 1.00 |
| raw text, hybrid + rerank | 0.71 | 0.85 | 0.77 | 0.33 | 0.67 | 1.00 |

### Ladder steps: paired test on Recall@5

| step | R@5 before -> after | questions gained | lost | McNemar p |
|---|---|---|---|---|
| 1 + clean parsing | 0.514 -> 0.458 | 14 | 20 | 0.392 |
| 2 + section-aware | 0.458 -> 0.514 | 21 | 15 | 0.405 |
| 3 + context header | 0.514 -> 0.673 | 22 | 5 | 0.002 |
| 4 + BM25 hybrid (RRF) | 0.673 -> 0.832 | 17 | 0 | 0.000 |
| 5 + reranker | 0.832 -> 0.897 | 9 | 2 | 0.065 |
| **whole ladder** (0 current system -> 5 + reranker) | 0.514 -> 0.897 | 42 | 1 | 0.0000 |
