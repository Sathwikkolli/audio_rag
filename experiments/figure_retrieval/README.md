# Experiment: how should a multimodal RAG retrieve *scientific* figures?

Many multimodal-RAG tutorials embed images with **CLIP** and search them with text.
CLIP was trained on internet photos and their alt-text. Research-paper figures are a
different kind of image: **block diagrams, line plots, spectrograms and histograms**,
full of small text, axis labels and legend entries.

**Question:** for figures from audio-watermarking and deepfake-detection papers,
which way of making figures searchable actually finds the right figure for a question?

## Methods compared

| Method | Family | What gets embedded for each figure | Embedder |
|---|---|---|---|
| `caption_bge` | text baseline | the figure's caption only | BGE-base (text) |
| `clip` | unified image-text space | the figure **pixels** | CLIP ViT-L/14 |
| `siglip` | unified image-text space | the figure **pixels** | SigLIP so400m |
| `vlm_bge` | ground image to text | a **vision-LLM description** of the figure | BGE-base (text) |
| `vlm_caption_bge` | ground image to text | caption + vision-LLM description | BGE-base (text) |

The vision LLM is `qwen/qwen3.8-27b` (served by Groq). The question is always embedded
with the **same model family** as the figures: BGE for text methods, the text tower of
CLIP/SigLIP for image methods.

## Setup

```
21 papers ──► caption-anchored figure extraction ──► 103 figure images (gallery)
                                                          │
                     ┌────────────────┬───────────────────┼───────────────────┐
                     ▼                ▼                   ▼                   ▼
                  caption       CLIP / SigLIP        vision LLM          (question set:
                     │           image tower        description           38 questions,
                     ▼                │                   │               known target figure)
                    BGE               │                  BGE
                     └──────── rank all 103 figures by cosine similarity ────────┘
                                          │
                               Recall@1/3/5/10, MRR
```

- **Corpus:** 21 papers on audio watermarking and speech deepfake detection ([papers.csv](papers.csv)).
- **Gallery:** every figure found in the corpus (**103**). Each question is ranked against all of them,
  so the other 102 figures act as distractors, many of them very similar (dozens of block diagrams and BER curves).
- **Questions:** [questions.json](questions.json), **38** questions in two groups:
  - **semantic (20):** what a figure is *about* ("How does the perceptual budget trade off quality against robustness?")
  - **visual (18):** something you can only *see* in the figure, such as legend entries, block names or plot shapes
    ("Which plot shows BER falling with the modification factor for amplitude scaling, MP3 at 64 kbps, ...?")
- **Metrics:** Recall@k (is the right figure in the top k?) and MRR (mean of 1/rank).

### Figure extraction (harder than it sounds)

`page.get_images()` misses most figures, because plots and diagrams in PDFs are usually
**vector drawings**, not embedded pictures. [extract_figures.py](extract_figures.py) anchors on captions instead:

1. find text blocks that **start** with `Figure N` / `Fig. N` (in-text references don't count)
2. collect graphics on the page: embedded images **and clusters of vector drawings** (`page.cluster_drawings()`)
3. the figure = the graphics above its caption, below the previous caption, overlapping it horizontally (two-column layouts)
4. render that rectangle to PNG

The caption sits *below* the crop, so the image methods never see the caption text in the pixels,
which keeps the comparison fair.

### Question design and validity

- Targets are written as `paper:Figure N`, not page numbers, so they survive re-extraction and paper versions.
- A question may accept **several** targets when two figures genuinely answer it (e.g. the same plot for two model variants).
- Semantic questions partly reuse caption words, as real users would. Visual questions deliberately ask about content
  that is in the figure but mostly **not** in the caption. Reporting them separately shows *where* each method wins.

## Results

Run on Great Lakes (one V100, job 1778171, 2026-12-21). Full tables: [results/results.md](results/results.md).

![Recall@k per method](results/recall_at_k.png)

| method | R@1 | R@5 | MRR | R@5 semantic (20) | R@5 visual (18) |
|---|---|---|---|---|---|
| `caption_bge` (caption only) | 0.58 | 0.68 | 0.64 | **0.80** | 0.56 |
| `clip` (pixels) | 0.26 | 0.50 | 0.39 | 0.30 | 0.72 |
| `siglip` (pixels) | 0.68 | 0.76 | 0.73 | 0.60 | 0.94 |
| `vlm_bge` (description) | 0.55 | 0.76 | 0.65 | 0.55 | **1.00** |
| `vlm_caption_bge` (caption + description) | **0.76** | **0.92** | **0.85** | **0.85** | **1.00** |

Paired tests on Recall@5 (exact McNemar, questions gained / lost):
caption → caption + description **11/2, p=0.02** (all 8 gains on visual questions: p=0.008);
CLIP → SigLIP **11/1, p=0.006**; SigLIP → caption + description 7/1, p=0.07.

**Takeaways**

1. **"Just use CLIP" fails on research figures.** CLIP is the weakest method (R@5 0.50) and finds only 6 of 20
   semantic questions in its top 5. It sees a block diagram or a plot but cannot read what the figure is *about*.
2. **SigLIP is a much better image encoder** (0.76, significantly above CLIP). On visual questions it reaches 0.94, since
   it can match legend entries and block names. On semantic questions it is still below the caption-only baseline (0.60 vs 0.80).
3. **Text wins: caption + a vision-LLM description is the best method** (R@5 0.92, R@1 0.76). The caption carries
   what the figure is about, and the description carries what is *in* it, so each fixes the other's misses.
   It is also the cheapest at query time (one BGE text vector per figure, no image model).
4. **The cost is moved to indexing:** one vision-LLM call per figure (~2.3k tokens; 103 figures took two days of
   Groq's free quota). The description alone (`vlm_bge`) is perfect on visual questions but weak on semantic ones (0.55),
   so the caption must stay in.

The 3 remaining misses of the best method are architecture and pipeline diagrams (s04, s11, s17) whose questions
describe a *process*, while the description lists the boxes. With 38 questions, the gaps between SigLIP, the description
alone and caption + description are suggestive, not significant; the CLIP gap and the caption → caption + description gain are.

## Reproduce

```bash
pip install -r requirements.txt
python download_papers.py      # arXiv papers; copy the others into ../../papers/ manually
python extract_figures.py      # -> work/figures/*.png, work/figures.json
python describe_figures.py     # -> work/descriptions.json (needs GROQ_API_KEY in ../../.env; cached)
python run_experiment.py       # -> results/
```

On the U-M **Great Lakes** cluster: `sbatch experiments/figure_retrieval/run_greatlakes.sbatch` from the repo root
(edit the account and env lines first; run `python prefetch_models.py` on a login node if compute nodes are offline).

## Limitations

- **Small evaluation set** (38 questions, one annotator). Differences of a few points are within noise.
- **Extraction is heuristic.** A few crops include stray text or miss part of a figure, and 19 captions had no detectable graphic.
- **One vision LLM.** Description quality depends on the model and prompt ([settings.py](settings.py)).
- **CLIP reads at most 77 text tokens** (SigLIP: 64), so long questions are truncated for the image methods.
  That is part of what is being measured, not a bug in the setup.

## Files

| File | Purpose |
|---|---|
| [settings.py](settings.py) | models, paths, prompt, metrics: every knob in one place |
| [extract_figures.py](extract_figures.py) | step 1: caption-anchored figure cropping |
| [describe_figures.py](describe_figures.py) | step 2: vision-LLM descriptions with a crash-safe cache |
| [embedders.py](embedders.py) | the 5 methods behind one interface (`embed_figures`, `embed_queries`) |
| [run_experiment.py](run_experiment.py) | step 3: ranking, metrics, reports, chart |
| [questions.json](questions.json) | the evaluation set |
| [run_greatlakes.sbatch](run_greatlakes.sbatch) | SLURM job for the GPU cluster |
