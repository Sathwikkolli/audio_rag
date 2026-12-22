# Retrieval benchmark: which RAG changes actually find the right passage?

Popular RAG advice comes as a list: clean the PDFs, chunk by section, add context to chunks, use hybrid search,
add a reranker, use a bigger embedder. This experiment measures **each of those changes, one at a time**, on the
21 audio-watermarking / speech-deepfake papers behind this repo's RAG, and reports which ones matter and which don't.

![Recall@5 per configuration](results/recall_at_5.png)

## Headline

| | Recall@1 | **Recall@5** | MRR@10 |
|---|---|---|---|
| current system (raw pages, 250/50 windows, BGE-base) | 0.280 | **0.561** | 0.408 |
| full ladder (clean parsing, section chunks, context header, BM25 hybrid, reranker) | 0.729 | **0.944** | 0.818 |

On 107 questions the full ladder finds the evidence for **42 more questions and loses 1** (exact McNemar p < 0.0001).
Two cheap changes do most of the work: a **context header** on each chunk (+13 points) and **BM25 hybrid search** (+12).
Neither needs a GPU or an LLM call.

## Setup

**Question:** holding the papers and the gold labels fixed, how does each change affect whether the passage that answers
a question is retrieved in the top 5 (the number of chunks the live RAG puts into the prompt)?

**Gold labels** ([questions.json](questions.json), checked by [check_questions.py](check_questions.py)): 107 questions,
each with one **evidence span copied verbatim** from its paper. A retrieved chunk is a hit if it contains the span
(compared as lowercase letters and digits only), so the labels do not depend on how the text was chunked.
- **75 paraphrase questions** deliberately avoid the paper's wording, so retrieval has to match meaning.
- **32 keyword queries** use the exact terms a user would type ("RNPM BER cropping MP3 64 kbps resampling").
  They were added so that the eval set is not biased against keyword search.
- 106 of 107 spans exist in both the raw and the cleaned text. q26 crosses a page break, so the raw-page baseline
  can never retrieve it whole; that is part of what it measures.

**Fixed for every config:** 250-word chunks with 50 words of overlap (the live RAG's setting), exact
(brute-force) cosine search so approximate search adds no noise, BM25 with textbook k1 = 1.5, b = 0.75, and RRF k = 60.
**Nothing was tuned on the test questions.**

**The ladder:** each row adds one change to the row above.

| step | change | file |
|---|---|---|
| 0 | the live RAG: `loader.py` pages (headers, references, axis labels included), 250/50 window per page, BGE-base | [chunkers.py](chunkers.py) `raw_fixed` |
| 1 | cleaned text from [preprocess.py](preprocess.py): no running headers, reference list, or figure-internal text | `clean_fixed` |
| 2 | section-aware chunks: never cross a section, cut at sentence ends | `section` |
| 3 | context header seen by the retriever: `Paper: <title> \| Section: <section>` | `add_header` |
| 4 | hybrid search: BGE + BM25 (written from scratch, [bm25.py](bm25.py)), merged with Reciprocal Rank Fusion | [retrievers.py](retrievers.py) |
| 5 | cross-encoder reranker (`BAAI/bge-reranker-v2-m3`) re-orders the top 30 | [retrievers.py](retrievers.py) |

**Metrics** ([metrics.py](metrics.py)): Recall@k, MRR@10 and **recall at a 1,250-word budget**. Section chunks are
smaller (192 words on average vs 247), and small-to-big returns bigger units, so plain Recall@k is not a fair
comparison between strategies; the word budget is. Uncertainty: 95% bootstrap intervals over questions, and an exact
McNemar test for each ladder step (paired: same questions, before vs after).

## Results (21 papers, 107 questions)

| config | R@1 | R@5 | R@5 95% CI | R@10 | MRR@10 | R@budget | ms/query* |
|---|---|---|---|---|---|---|---|
| 0 current system | 0.280 | **0.561** | 0.47-0.65 | 0.673 | 0.408 | 0.607 | 2 |
| 1 + clean parsing | 0.215 | **0.551** | 0.46-0.64 | 0.664 | 0.354 | 0.551 | 0 |
| 2 + section-aware | 0.280 | **0.589** | 0.50-0.68 | 0.692 | 0.401 | 0.645 | 0 |
| 3 + context header | 0.346 | **0.720** | 0.64-0.80 | 0.813 | 0.505 | 0.776 | 0 |
| 4 + BM25 hybrid (RRF) | 0.505 | **0.841** | 0.77-0.91 | 0.888 | 0.654 | 0.850 | 2 |
| 5 + reranker | 0.729 | **0.944** | 0.90-0.98 | 0.953 | 0.818 | 0.944 | 1321 |
| *BM25 only* | 0.533 | **0.832** | 0.76-0.90 | 0.916 | 0.662 | 0.869 | 1 |
| *dense + reranker* | 0.720 | **0.907** | 0.85-0.95 | 0.907 | 0.795 | 0.907 | 843 |
| *BGE-M3 dense* | 0.430 | **0.794** | 0.72-0.87 | 0.869 | 0.573 | 0.832 | 0 |
| *BGE-M3 hybrid + rerank* | 0.738 | **0.953** | 0.91-0.99 | 0.953 | 0.826 | 0.953 | 842 |
| *small-to-big, dense* | 0.439 | **0.766** | 0.68-0.84 | 0.907 | 0.585 | 0.841 | 1 |
| *small-to-big, hybrid + rerank* | 0.766 | **0.953** | 0.91-0.99 | 0.953 | 0.839 | 0.953 | 564 |
| *raw text, hybrid + rerank* | 0.589 | **0.822** | 0.75-0.89 | 0.841 | 0.691 | 0.822 | 848 |

*Italic* = side experiment. *Search time per query on one V100, excluding the question embedding (done in one batch).
The first reranker row also includes the reranker's warm-up.

**Paired test per ladder step (Recall@5):**

| step | before -> after | gained | lost | McNemar p |
|---|---|---|---|---|
| + clean parsing | 0.561 -> 0.551 | 15 | 16 | 1.000 |
| + section-aware | 0.551 -> 0.589 | 21 | 17 | 0.627 |
| + context header | 0.589 -> 0.720 | 19 | 5 | **0.007** |
| + BM25 hybrid | 0.720 -> 0.841 | 15 | 2 | **0.002** |
| + reranker | 0.841 -> 0.944 | 11 | 0 | **0.001** |

Full tables (by question style and type): [results/summary.md](results/summary.md).
Rank of the first hit for every question and config: [results/per_question.csv](results/per_question.csv).

## What we learned

1. **Cleaning the PDF text did nothing by itself.** Removing 27% of the words (references, running headers, axis labels)
   changed *which* questions hit (15 gained, 16 lost) but not how many. The noise was not what hurt retrieval.
   Parsing pays off only once you **use** the structure it recovers: the same strong retriever (hybrid + rerank)
   scores 0.822 on raw pages and 0.944 on section chunks with headers.
2. **The context header is the best value for money** (+13 points, p = 0.007): one line of text per chunk, no LLM.
   It is not only name-matching: it helps about as much for questions that name the paper (0.57 -> 0.71, n = 56)
   as for those that don't (0.61 -> 0.73, n = 51). Section titles carry topic information too.
3. **BM25 alone beats every dense-only retriever**, including BGE-M3, a model 5x bigger than BGE-base
   (0.832 vs 0.794). This holds even on the paraphrase questions (0.760 vs 0.653 for BGE-base with headers).
   Technical papers are full of exact, rare terms (model names, metrics, datasets) that keyword search matches perfectly.
   Fusing the two with RRF beats both.
4. **The reranker is the biggest single jump at the top of the list** (Recall@1: 0.505 -> 0.729) and never made a
   ranking worse (11 gained, 0 lost). It is also the only expensive step: ~0.6-1.3 s per query on a V100 for
   30 pairs, against ~2 ms for everything else.
5. **Behind a good first stage + reranker, a bigger embedder adds little.** BGE-M3 beats BGE-base by 7 points alone
   (0.794 vs 0.720), but behind hybrid search + reranker the gap is 1 question (0.953 vs 0.944). Small-to-big shows the
   same pattern: it helps a dense-only system (word-budget recall 0.776 -> 0.841) and adds ~1 question once the
   reranker is in. The haystack run below adds the condition: the first stage must be **hybrid**.

## Haystack: does it hold in a bigger, more confusing corpus?

21 papers is a small library. To test whether the findings survive scale, the same 107 questions were run again with
**60 extra same-topic papers** mixed in (audio watermarking, speech deepfakes, anti-spoofing; chosen by arXiv
relevance search, listed in [distractors.csv](distractors.csv)). They have no gold questions; they only compete for the
top 5. The corpus grows from 869 to 2,889 section chunks (3.3x).

![Recall@5 with distractors](results/haystack/recall_at_5.png)

| config (Recall@5) | 21 papers | + 60 distractors | change |
|---|---|---|---|
| 0 current system | 0.561 | 0.514 | -0.047 |
| 3 + context header (dense) | 0.720 | 0.673 | -0.047 |
| 4 + BM25 hybrid (RRF) | 0.841 | **0.832** | **-0.009** |
| 5 + reranker (full ladder) | 0.944 | 0.897 | -0.047 |
| *BM25 only* | 0.832 | 0.776 | -0.056 |
| *dense + reranker* | 0.907 | 0.832 | **-0.075** |
| *BGE-M3 hybrid + rerank* | 0.953 | 0.907 | -0.047 |
| *small-to-big, hybrid + rerank* | 0.953 | 0.916 | -0.037 |
| *raw text, hybrid + rerank* | 0.822 | 0.757 | -0.065 |

Full tables: [results/haystack/summary.md](results/haystack/summary.md).

1. **The ladder's gain is unchanged**: +38 points in both corpora (0.514 -> 0.897; 42 questions gained, 1 lost).
   The context header (22 gained / 5 lost, p = 0.002) and BM25 hybrid (17 / 0, p < 0.001) stay significant.
2. **Hybrid search is the most robust step**: dense + BM25 loses 1 question in the 3.3x corpus, while each of them
   alone loses about 5 points. The two make different mistakes, and fusion keeps a candidate when one of them is fooled.
3. **A reranker cannot fix a weak first stage.** Dense + reranker drops the most (-7.5 points): the cross-encoder can
   only re-order the 30 candidates it is given, and in a crowded corpus the dense top 30 misses more often.
   The reranker step itself is no longer significant here (9 gained, **2 lost**, p = 0.065).
4. **Structure matters more as the corpus grows**: the same hybrid + rerank retriever scores 0.757 on raw pages and
   0.897 on section chunks with headers (a 14-point gap, up from 12).

## What does the reranker cost on a CPU?

The live chat runs on a laptop CPU, where a cross-encoder is much slower than on the V100.
[rerank_cost.py](rerank_cost.py) measures recall on all 107 questions (GPU) and reranking time on every 10th
question with 4 CPU threads (same node, job 1778832). First stage: config 4 (section chunks + header, hybrid).
Full table: [results/rerank_cost.md](results/rerank_cost.md).

| reranker | R@5 | R@1 | CPU s/question | vs v2-m3 top 30 (gained/lost, p) |
|---|---|---|---|---|
| none (hybrid only) | 0.841 | 0.505 | ~0 | 0/11, p=0.001 |
| bge-reranker-base, top 10 | 0.879 | 0.617 | 2.8 | 0/7, p=0.016 |
| bge-reranker-base, top 30 | 0.916 | 0.617 | 9.4 | 0/3, p=0.25 |
| bge-reranker-v2-m3, top 10 | 0.888 | 0.701 | 9.3 | 0/6, p=0.031 |
| **bge-reranker-v2-m3, top 30** | **0.944** | **0.729** | **30.4** | (reference) |

The benchmark's reranker costs **30 s per question on a CPU** (vs ~1.3 s on the V100): too slow for a chat.
The cheap variants keep part of the gain (base, top 10: +4 points for ~3 s). Cutting candidates from 30 to 10 hurts
more than the smaller model does at equal cost (base/30 and v2-m3/10 both take ~9 s; 0.916 vs 0.888), since
10 candidates often do not contain the evidence at all. **Live default ([config.py](../../config.py)): reranker off**
(hybrid, 0.841); `USE_RERANKER = True` switches on base/top 10, and on a GPU v2-m3/top 30 is the setting to use.
A first attempt timed all 107 questions on the CPU and was stopped after 30 minutes inside the first model;
hence the GPU/CPU split.

## Limitations

- **One evidence span per question gives a lower bound.** Some questions are answered in several places: "How many bits
  per second can WavMark carry?" is labelled with one sentence, but 7 WavMark chunks state "32 bps", and the best config
  ranks the labelled one 17th. A hit on another valid passage counts as a miss here.
- **Tables remain unsolved** (3 questions; best 2/3). A row such as `w/ BRH | 0.008 | 0.179 | ...` carries no words a
  question can match.
- **Small sample.** With 107 questions one question is ~1 point; differences under ~8 points between neighbouring
  configs are within the noise (see the CIs). The ladder steps marked significant above are the robust findings.
- **Keyword queries saturate.** Most configs with BM25 reach 1.00 on them, so they show where dense search *fails*
  on exact terms but cannot rank hybrid variants against each other.
- **The questions were written by looking at the papers**, which can make them easier than real users' questions.
  The paraphrase rule (avoid the paper's key wording) reduces but does not remove this.
- The distractors make the task harder but are not adversarial: a same-topic paper rarely contains the exact
  evidence sentence, so a distractor can only push the right chunk down, never "answer" the question by itself.
- Recall measures retrieval only. Whether the LLM then *answers* from the right passage and cites it is measured
  separately in [experiments/end_to_end/](../end_to_end/).

## Reproduce

From the repo root on Great Lakes (settings in [settings.py](settings.py); models cached in the scratch `HF_HOME`):

```bash
sbatch experiments/retrieval/preprocess.sbatch          # step 0: PDFs -> work/blocks.json, then check_questions.py (~8 min CPU)
sbatch experiments/retrieval/run_greatlakes.sbatch      # steps 2-4: all configs -> results/ (~11 min on one V100)

# haystack: + 60 distractor papers
python experiments/retrieval/download_distractors.py                  # ~4 min, network only
sbatch experiments/retrieval/preprocess.sbatch --distractors          # ~20 min CPU
sbatch experiments/retrieval/run_greatlakes.sbatch --haystack         # -> results/haystack/ (~16 min on one V100)

# reranker cost: recall on GPU, time on 4 CPU threads
sbatch experiments/retrieval/rerank_cost.sbatch                       # -> results/rerank_cost.md (~19 min)
```

Locally, the same steps are `python preprocess.py`, `python check_questions.py`, `python run_benchmark.py`
inside `experiments/retrieval/`.
