# Figure retrieval results

- Gallery: **103 figures** from 19 papers
- Questions: **38** (20 semantic, 18 visual)
- Device: cuda  |  Date: 2026-12-21

## all questions

| method | R@1 | R@3 | R@5 | R@10 | MRR | embed time (s) |
|---|---|---|---|---|---|---|
| caption_bge | 0.58 | 0.66 | 0.68 | 0.79 | 0.64 | 247.7 |
| clip | 0.26 | 0.45 | 0.50 | 0.66 | 0.39 | 98.1 |
| siglip | 0.68 | 0.76 | 0.76 | 0.79 | 0.73 | 164.9 |
| vlm_bge | 0.55 | 0.68 | 0.76 | 0.87 | 0.65 | 1.5 |
| vlm_caption_bge | 0.76 | 0.92 | 0.92 | 0.95 | 0.85 | 1.4 |

## semantic questions

| method | R@1 | R@3 | R@5 | R@10 | MRR | embed time (s) |
|---|---|---|---|---|---|---|
| caption_bge | 0.65 | 0.75 | 0.80 | 0.85 | 0.72 | 247.7 |
| clip | 0.10 | 0.20 | 0.30 | 0.45 | 0.21 | 98.1 |
| siglip | 0.50 | 0.60 | 0.60 | 0.60 | 0.56 | 164.9 |
| vlm_bge | 0.35 | 0.50 | 0.55 | 0.75 | 0.45 | 1.5 |
| vlm_caption_bge | 0.60 | 0.85 | 0.85 | 0.90 | 0.73 | 1.4 |

## visual questions

| method | R@1 | R@3 | R@5 | R@10 | MRR | embed time (s) |
|---|---|---|---|---|---|---|
| caption_bge | 0.50 | 0.56 | 0.56 | 0.72 | 0.55 | 247.7 |
| clip | 0.44 | 0.72 | 0.72 | 0.89 | 0.59 | 98.1 |
| siglip | 0.89 | 0.94 | 0.94 | 1.00 | 0.93 | 164.9 |
| vlm_bge | 0.78 | 0.89 | 1.00 | 1.00 | 0.86 | 1.5 |
| vlm_caption_bge | 0.94 | 1.00 | 1.00 | 1.00 | 0.97 | 1.4 |
