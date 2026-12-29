# Results and findings log

A running lab notebook: every experiment, run and notable observation, **newest first**.
Each entry records what was run, the raw numbers, what they mean, and what changes next.
Failures and bugs are logged too. They are part of the result.

Polished write-ups live in each experiment's README; this file is the full record.

---

## 2026-12-28 · Research agent: web search, and getting a rule to stick

**What we ran:** the agent with two new tools, `search_web` and `read_web_page` (Tavily), and new answer rules: at least two
paragraphs, and no talk about what is or isn't in the library. Same model (`claude-haiku-5-5`, effort medium), all 21 papers.
Each version of the rule was tried on 5 to 12 real questions, and the answers were searched for phrases like "my library".

**What we saw:**

| how the rule was given | answers that still mentioned the library |
|---|---|
| in the system prompt | 2 of 5 |
| in the system prompt, with the reason and an example | 0 of 7 |
| same, but the word "library" removed from prompt and tools | 2 of 7 |
| same, plus "my library" named as forbidden | 2 of 12 |
| same, plus a one-line reminder after every round of tool results | **0 of 12** |

In six more answers, all 17 cited web links came from tool results; none was invented. AudioSeal vs Timbre costs about $0.002
when answered from excerpts and about $0.012 when both papers are read. A similar note under each web search ("open the
original first") came before the runs where the agent opened the original Timbre paper instead of using only its excerpt.

**What it means:** a rule given once, thousands of words before the answer, is followed most of the time; repeating it right
before the answer worked best. The samples are small and the questions differ between rows: 0 of 7 was partly luck, and
0 of 12 is no proof of zero. The word search only finds phrases we thought of.

**Next:** the 30-question evaluation (plan step 5) should also score "talks about its own search".

---

## 2026-12-28 · Research agent, step 1: the loop works; citations fixed for page breaks

**What we ran:** `python chat.py` (new: `agent.py`, `tools.py`, `prompts.py`) with `claude-haiku-5-5`, effort medium, on the
laptop with a temporary 6-paper index (371 chunks). Eight real questions in five conversations, plus
`python -m unittest discover tests` (12 tests, fake API). A smoke test, not an evaluation: that is plan step 5.

**What we saw:**

| question | tools the agent chose | cost |
|---|---|---|
| What bitrate does WavMark embed at? | 1 search | $0.0006 |
| (follow-up) And how does AudioSeal compare on that? | 3 searches | $0.0017 |
| Summarize AudioSeal, difference to Timbre | read audioseal + 2 searches | $0.0062 |
| Compare AudioSeal and WavMark in depth | read both papers | $0.0094 |
| (follow-up) How robust is the first one to MP3 at 32 kbps? | none, already read | $0.0018 |
| How resilient is Timbre in the SoK paper? | 2 searches | $0.0016 |
| Pancake recipe / GPU of the 1998 scheme (its paper was not in the index) | none / 2 searches | $0.0002 / $0.0011 |

It declined the recipe, did not invent a GPU, and said the original Timbre paper is not in the library.
In two of the conversations, 52 of 54 decimal numbers were found on the page they cite. The other two (WavMark time stretch
"1.1x and 0.9x") are correct but stand on p.6, not the cited p.9: a real citation slip by the model.

**Bug found:** a correct, verbatim quote was cited to SoK p.10 but stands on p.11. A chunk that runs over a page break was
labelled with its first page only. 266 of 865 chunks (31%) span more than one page. Measured on all 21 papers: the end of the
excerpt was on the cited page for 551/769 chunks (71.7%). Fix: chunks also store `page_end`, and the agent cites `[paper p.10-11]`:
767/769 (99.7%). Chunk texts are unchanged, so the retrieval benchmark's numbers still hold.

**What it means:** one loop with two tools is enough for follow-ups, comparisons and honest "not in the library" answers, at about
a cent for a two-paper comparison. The page bug also affects the older `ask.py` answers, whose labels are left as they are so the
end-to-end eval stays comparable. These are hand-picked questions, so nothing here says how often the agent is right.

**Next:** rebuild the index on Great Lakes (`python build_index.py`) so it has `page_end`; then the RAG threshold experiment.

---

## 2026-12-21 · End-to-end eval of the live RAG (101/117 answered)

**What we ran:** `sbatch experiments/end_to_end/run_greatlakes.sbatch` (jobs 1778834 cancelled while still importing,
see the entry below; 1781307: index build skipped, 95 answers; 1783592: 1 answer). Live setup: hybrid (BGE + BM25, RRF),
no reranker, top 5, `openai/gpt-oss-120b`, temperature 0, reasoning low, 869-chunk index. 107 gold questions + 10 new
unanswerable ones (`unanswerable.json`, absent terms checked against the corpus at start). Stopped at Groq's
**100 requests/day** limit (a rolling window, ~1 request per 14.4 min), not the token limit. The last 16 keyword
questions are scheduled for 2026-12-22 15:30 (job 1785545).

**What we saw:**

| questions | n | cited evidence | retrieval miss | false refusal | uncited | evidence in top 5 |
|---|---|---|---|---|---|---|
| paraphrase | 75 | 53 (71%) | 16 (21%) | 0 | 6 (8%) | 59 (79%) |
| keyword | 16 | 13 (81%) | 1 (6%) | 0 | 2 (12%) | 15 (94%) |
| all answerable | 91 | 66 (73%) | 17 (19%) | 0 | 8 (9%) | 74 (81%) |

Unanswerable: refused 10/10, no citations attached. Evidence retrieved -> cited in 66/74 (89%).
Citations parsed 92, to a never-retrieved label 1 (a typo `[aur a p.2]` next to the correct `【aura p.2】`).
Tokens per question: 1,698 prompt + 122 completion. Retrieval 0.10 s per question (median).
Live hit@5 matches the benchmark's config 4 on every question (0 disagreements): HNSW changed nothing.

Read by hand: the 8 "uncited" answers (q01, q08, q20, q28, q33, q43, k02, k05) are all correct and cite another
retrieved page that states the same fact (often the body text rather than the abstract). Of the 17 retrieval misses,
9 were refused; of the 8 answered, q69 ("32 bits per second") and q50 are correct from other passages, k11 is
partial (4 of 9 reproduced schemes).

**What it means:** the generator is reliable: it never refused when the evidence was there, refused every
unanswerable question, and almost never cites a page it was not given. Retrieval is the remaining bottleneck: every
real failure starts with a retrieval miss, and even then the model usually refuses rather than inventing an answer.
The strict "cited evidence" number is a lower bound for the same reason as the benchmark's (one labelled span per question).

**Next:** finish the 16 keyword questions (job 1785545) and update the tables; optional: rerun with the reranker on a
GPU to see how many retrieval misses turn into cited answers; show page ranges in citations for chunks that cross pages.

---

## 2026-12-21 · Live RAG upgraded to the benchmark's winner; reranker cost on CPU

**What we ran:** `sbatch experiments/retrieval/rerank_cost.sbatch` (job 1778832, V100 node, 18 min 49 s): recall on all
107 questions on the GPU, reranking time on every 10th question (11) with 4 CPU threads. Then the live RAG was switched
to the benchmark's pipeline: `build_index.py` now indexes `preprocess.py` blocks as `chunkers.section` + `add_header`
chunks; new `hybrid_search.py` (Chroma dense top 100 + BM25 top 100, RRF k=60, optional cross-encoder) used by `ask.py`;
it imports the benchmark's own `bm25.py`, `rrf` and `chunkers.py`, so no code is copied. Index built in the eval job:
869 chunks (192 words avg, same as the benchmark), 235 s on 4 CPU threads.

**What we saw:**

| reranker (first stage: config 4) | R@1 | R@5 | R@5 95% CI | MRR@10 | CPU median s/q | CPU max s/q | vs v2-m3/30 (gained/lost, p) |
|---|---|---|---|---|---|---|---|
| none (hybrid only) | 0.505 | 0.841 | 0.77-0.91 | 0.654 | 0.00 | 0.00 | 0/11, p=0.001 |
| v2-m3, top 30 (benchmark) | 0.729 | 0.944 | 0.90-0.98 | 0.818 | 30.42 | 35.01 | - |
| v2-m3, top 10 | 0.701 | 0.888 | 0.82-0.94 | 0.780 | 9.27 | 9.35 | 0/6, p=0.031 |
| base, top 30 | 0.617 | 0.916 | 0.86-0.96 | 0.753 | 9.37 | 9.46 | 0/3, p=0.250 |
| base, top 10 | 0.617 | 0.879 | 0.81-0.93 | 0.732 | 2.78 | 2.83 | 0/7, p=0.016 |

Rows 1-2 reproduce the benchmark (0.841, 0.944). A first version timed all 107 questions on 4 CPU threads (job 1777859);
it was cancelled after 28 min still inside v2-m3/30, which is what led to the GPU-recall / CPU-sample split.

**Two problems found on the way:**
- *gpt-oss cites with CJK brackets.* A test call answered `...for speech【audioseal p.1】`, not `[audioseal p.1]` as the
  prompt shows. A parser for square brackets only would have counted zero citations; the eval accepts both.
- *Importing sentence-transformers takes ~3 minutes in this env* (47 s for transformers, 185 s in total; 174 s again
  on a second run, so not a cold cache). transformers 5.x builds an index of its 572 `models/` folders on every import,
  and the env lives on `/scratch` (GPFS). The first eval job (1778834) looked hung after the index build and was
  cancelled; it was only importing. Every job and `ask.py` start pays this once.

**What it means:** on a CPU the benchmark's reranker costs 30 s per question, so the live default is hybrid search
without it (0.841, a +28-point Recall@5 gain over the old live system at ~zero cost). `USE_RERANKER = True` gives
bge-reranker-base over 10 candidates (+4 points, ~3 s). Fewer candidates hurt more than a smaller model at the same
cost (base/30 0.916 vs v2-m3/10 0.888, both ~9 s): with only 10 candidates the evidence is often not there to re-order.

**Next:** the end-to-end eval of this live setup.

---

## 2026-12-21 · Figure retrieval: CLIP vs SigLIP vs vision-LLM descriptions

**What we ran:** `python describe_figures.py` (resumed 56 -> 103/103, same prompt and model), then
`sbatch experiments/figure_retrieval/run_greatlakes.sbatch` (job 1778171, one V100). 103 figures, 38 questions,
each question ranked against all 103 figures.

**What we saw:**

| method | R@1 | R@3 | R@5 | R@10 | MRR | R@5 semantic | R@5 visual |
|---|---|---|---|---|---|---|---|
| caption_bge | 0.58 | 0.66 | 0.68 | 0.79 | 0.64 | 0.80 | 0.56 |
| clip | 0.26 | 0.45 | 0.50 | 0.66 | 0.39 | 0.30 | 0.72 |
| siglip | 0.68 | 0.76 | 0.76 | 0.79 | 0.73 | 0.60 | 0.94 |
| vlm_bge | 0.55 | 0.68 | 0.76 | 0.87 | 0.65 | 0.55 | 1.00 |
| vlm_caption_bge | 0.76 | 0.92 | 0.92 | 0.95 | 0.85 | 0.85 | 1.00 |

Paired R@5 (gained/lost, exact McNemar): caption -> caption+description 11/2, p=0.022 (visual 8/0, p=0.008;
semantic 3/2, p=1.0); CLIP -> SigLIP 11/1, p=0.006; SigLIP -> caption+description 7/1, p=0.07;
description -> caption+description 7/1, p=0.07 (all gains semantic); caption -> SigLIP 10/7, p=0.63
(SigLIP wins visual 8/1, loses semantic 2/6). Misses of the best method at R@5: s04 (rank 6), s11 (11), s17 (36),
all pipeline/architecture diagrams.

**What it means:** CLIP, the usual multimodal-RAG default, is the worst method on research figures, and its failure
is on *semantic* questions (0.30): it sees a plot but not what it is about. SigLIP is significantly better and strong on
visual questions, but still loses to the caption on semantic ones. Turning the figure into text (caption + a vision-LLM
description) is best on both question types and needs no image model at query time; the price is one vision-LLM call per
figure at indexing time. Caption and description fix each other's misses: neither alone is above 0.80.

**Next:** use caption + description chunks for figures in the live index (roadmap: multimodal index).

---

## 2026-12-21 · Retrieval benchmark: haystack run (21 papers + 60 distractors)

**What we ran:** `python download_distractors.py` (60/60 PDFs, 106 MB, list frozen in `distractors.csv`: top arXiv
relevance hits for 5 topic searches, excluding corpus papers), `sbatch preprocess.sbatch --distractors` (job 1754533,
19 min 31 s; 60 papers, 418,624 raw -> 336,888 kept words, 5,534 blocks, 0 failures), then
`sbatch run_greatlakes.sbatch --haystack` (job 1754534, V100, 15 min 38 s). Same 107 questions and settings.
Chunks: raw_fixed 3,235, clean_fixed 2,445, section 2,889 (188 words avg), small_to_big 6,967.

**What we saw:**

| config | R@1 | R@5 | R@5 95% CI | R@10 | R@20 | MRR@10 | R@budget | ms/query |
|---|---|---|---|---|---|---|---|---|
| 0 current system | 0.243 | 0.514 | 0.42-0.61 | 0.617 | 0.682 | 0.361 | 0.551 | 1 |
| 1 + clean parsing | 0.150 | 0.458 | 0.36-0.55 | 0.561 | 0.682 | 0.274 | 0.458 | 1 |
| 2 + section-aware | 0.252 | 0.514 | 0.42-0.61 | 0.617 | 0.692 | 0.356 | 0.570 | 1 |
| 3 + context header | 0.299 | 0.673 | 0.59-0.76 | 0.757 | 0.813 | 0.454 | 0.729 | 1 |
| 4 + BM25 hybrid (RRF) | 0.514 | 0.832 | 0.76-0.90 | 0.869 | 0.925 | 0.641 | 0.832 | 5 |
| 5 + reranker | 0.692 | 0.897 | 0.83-0.95 | 0.925 | 0.935 | 0.780 | 0.907 | 1259 |
| BM25 only | 0.495 | 0.776 | 0.69-0.85 | 0.860 | 0.916 | 0.619 | 0.813 | 4 |
| dense + reranker | 0.645 | 0.832 | 0.76-0.90 | 0.841 | 0.850 | 0.721 | 0.832 | 844 |
| BGE-M3 dense | 0.393 | 0.748 | 0.66-0.83 | 0.832 | 0.907 | 0.535 | 0.785 | 1 |
| BGE-M3 hybrid + rerank | 0.692 | 0.907 | 0.85-0.96 | 0.944 | 0.963 | 0.787 | 0.916 | 851 |
| small-to-big, dense | 0.374 | 0.710 | 0.63-0.79 | 0.822 | 0.897 | 0.513 | 0.785 | 1 |
| small-to-big, hybrid + rerank | 0.738 | 0.916 | 0.86-0.96 | 0.935 | 0.935 | 0.810 | 0.925 | 546 |
| raw text, hybrid + rerank | 0.523 | 0.757 | 0.67-0.84 | 0.813 | 0.850 | 0.634 | 0.757 | 849 |

Ladder steps (paired, R@5): clean parsing 14/20 (p=0.392); section-aware 21/15 (p=0.405); context header 22/5 (p=0.002);
BM25 hybrid 17/0 (p<0.001); reranker 9/2 (p=0.065); whole ladder 42/1 (p<0.0001).
Change vs the 21-paper run (R@5): current system -0.047, header -0.047, **hybrid -0.009**, full ladder -0.047,
BM25 only -0.056, **dense + reranker -0.075**, raw text + hybrid + rerank -0.065.

**What it means:** the findings survive a 3.3x same-topic corpus: every config loses ~5 points but the ladder's gain is
the same (+38). Hybrid search is the most robust piece (dense and BM25 fail on different questions, so fusion keeps
the right candidate). The surprise is the reranker: with a dense-only first stage it loses the most, and even in the
full ladder its step is no longer significant and it now *loses* 2 questions. A reranker cannot recover what the first
stage missed, so the earlier "first stage matters less behind a reranker" holds only for a hybrid first stage.
Small-to-big and BGE-M3 behind hybrid + rerank (0.916 / 0.907 vs 0.897) are within noise.

**Next:** port clean blocks + section chunks + header + BM25/RRF into the live RAG; reranker as an option.

---

## 2026-12-21 · Retrieval benchmark: the ablation ladder (21 papers)

**What we ran:** `sbatch experiments/retrieval/run_greatlakes.sbatch` (job 1754091, one Tesla V100-PCIE-16GB, ~11 min).
13 configs from `settings.py` on 107 questions; 250/50 chunks, exact cosine search, BM25 k1=1.5 b=0.75, RRF k=60,
reranker `BAAI/bge-reranker-v2-m3` on the top 30, word budget 1,250. Nothing tuned on the questions.
Chunk counts: raw_fixed 996 (219 words avg), clean_fixed 744 (247), section 869 (192), small_to_big 2,094 (80).

**What we saw:**

| config | R@1 | R@5 | R@5 95% CI | R@10 | R@20 | MRR@10 | R@budget | ms/query |
|---|---|---|---|---|---|---|---|---|
| 0 current system | 0.280 | 0.561 | 0.47-0.65 | 0.673 | 0.748 | 0.408 | 0.607 | 2 |
| 1 + clean parsing | 0.215 | 0.551 | 0.46-0.64 | 0.664 | 0.822 | 0.354 | 0.551 | 0 |
| 2 + section-aware | 0.280 | 0.589 | 0.50-0.68 | 0.692 | 0.813 | 0.401 | 0.645 | 0 |
| 3 + context header | 0.346 | 0.720 | 0.64-0.80 | 0.813 | 0.888 | 0.505 | 0.776 | 0 |
| 4 + BM25 hybrid (RRF) | 0.505 | 0.841 | 0.77-0.91 | 0.888 | 0.944 | 0.654 | 0.850 | 2 |
| 5 + reranker | 0.729 | 0.944 | 0.90-0.98 | 0.953 | 0.972 | 0.818 | 0.944 | 1321 |
| BM25 only | 0.533 | 0.832 | 0.76-0.90 | 0.916 | 0.935 | 0.662 | 0.869 | 1 |
| dense + reranker | 0.720 | 0.907 | 0.85-0.95 | 0.907 | 0.935 | 0.795 | 0.907 | 843 |
| BGE-M3 dense | 0.430 | 0.794 | 0.72-0.87 | 0.869 | 0.935 | 0.573 | 0.832 | 0 |
| BGE-M3 hybrid + rerank | 0.738 | 0.953 | 0.91-0.99 | 0.953 | 0.981 | 0.826 | 0.953 | 842 |
| small-to-big, dense | 0.439 | 0.766 | 0.68-0.84 | 0.907 | 0.925 | 0.585 | 0.841 | 1 |
| small-to-big, hybrid + rerank | 0.766 | 0.953 | 0.91-0.99 | 0.953 | 0.963 | 0.839 | 0.953 | 564 |
| raw text, hybrid + rerank | 0.589 | 0.822 | 0.75-0.89 | 0.841 | 0.869 | 0.691 | 0.822 | 848 |

Ladder steps (paired, Recall@5): clean parsing 15 gained / 16 lost (p=1.000); section-aware 21/17 (p=0.627);
context header 19/5 (p=0.007); BM25 hybrid 15/2 (p=0.002); reranker 11/0 (p=0.001); whole ladder 42/1 (p<0.0001).
By style, R@5 paraphrase / keyword: current system 0.547 / 0.594, full ladder 0.920 / 1.000, BM25 only 0.760 / 1.000,
BGE-base + header 0.653 / 0.875.

Follow-up checks on the per-question file:
- Header gain split by whether the question names the paper: named (n=56) 0.571 -> 0.714, not named (n=51) 0.608 -> 0.725.
- The 6 misses of the full ladder: q11 (rank 18), q19 (rank 6), q25 (table row, never found), q38 (not in top 20,
  but small-to-big ranks it 1st), q50 (paraphrase gap "played out loud and recorded" vs "physical re-recording";
  BGE-M3 ranks it 2nd), q69 (rank 17; 7 WavMark chunks state "32 bps", the label accepts one sentence).
- Only q38 was hit by the current system and lost by the full ladder.

**What it means:** the full ladder takes Recall@5 from 0.56 to 0.94; the header and BM25 are the cheap wins and the
reranker the expensive one. Surprises: cleaning alone changed nothing (the noise was not the problem; the structure it
recovers is what pays off, 0.822 -> 0.944 for the same retriever on raw vs structured text), and BM25 alone beat every
dense-only model, even on paraphrased questions. Behind a reranker, BGE-M3 and small-to-big stop mattering
(within 1 question). q69 shows that single-span labels make every recall here a lower bound.

**Next:** the haystack run (same questions + 60 distractor papers) to see whether these gains hold when the corpus is
4x bigger; then port the winning pipeline into the live RAG (`ask.py`).

---

## 2026-12-21 · Bug: the conda env could not load any embedding model

**What we saw:** `import sentence_transformers` crashed (`NameError: name 'nn' is not defined`). transformers 5.26
requires torch >= 2.6 and silently disables PyTorch below that (`Disabling PyTorch because PyTorch >= 2.6 is required
but found 2.5.1`); BGE-M3's `.bin` weights are also refused below torch 2.6.

**Fix:** `pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124` in the project env;
`pip check` clean. **What it means:** the figure-retrieval GPU job would have failed the same way; it should work now.

---

## 2026-12-21 · Preprocessing fixes, folder rename, keyword questions

**What we ran:** `sbatch experiments/retrieval/preprocess.sbatch` (job 1753502: 8 min 19 s wall, 57 CPU-min), which runs
`preprocess.py` then `check_questions.py`. The experiment folder was renamed `experiments/chunking/` ->
`experiments/retrieval/` (it now covers search and reranking, not only chunking).

Three fixes in `preprocess.py`:
1. **Appendix after the references:** a bold or larger, top-level lettered heading ("A. Extended related work")
   now ends the reference cut. Before, only the word "Appendix" did, so ICML-style appendices were dropped.
2. **Run-in headings:** older layouts store "2. WATERMARKING USING ..." in the same text box as its paragraph;
   an ALL-CAPS numbered prefix is now split off as a heading (needs a 3+ letter capital word, so "1. A model" is not split).
3. **False headings** without any 3-letter word ("A V", "1 K", bold math) are rejected.

**What we saw:** 2,292 -> 2,454 blocks. audioseal kept 5,866 -> 8,861 words (31 sections); xattnmark 7,159 -> 16,371
(31 sections, no more "A V" / "1 K"); spread_spectrum_wm 1 -> 7 sections, references now cut (240 words).
`check_questions.py`: **OK 74, LOST 0** (was 4), BLOCKS_ONLY 1 (q26, page break, expected).

**Keyword questions:** 32 new queries (`k01`-`k32`, field `"style": "keyword"`) covering all 21 papers, written as a
user would type into a search box, with verbatim evidence spans; 2 target appendix text (audioseal C.4, xattnmark A.2)
and 2 are near-duplicates across papers (MPEG Layer II vs III at 128 kbit/s). All 75 old questions got `"style": "paraphrase"`.
Check: 107 questions, OK 106, BLOCKS_ONLY 1.

**What it means:** the gold set is now complete for both raw and cleaned text, and it no longer favours dense search
over keyword search by construction. A BM25-only dry run already showed the keyword queries are easy (0.97-1.00):
useful to expose dense search missing exact terms, not to rank BM25 variants.

---

## 2026-12-06 · Chunking benchmark, step 1: gold labels

**What we built:** `experiments/retrieval/questions.json`, **75 questions over all 21 papers** (2-8 per paper).
Each question is paraphrased (it avoids the paper's key wording, so retrieval must match meaning rather than words) and has
one **evidence span copied verbatim** from the paper. A retrieved chunk is a hit if it contains that span, which makes the
labels independent of how the text is chunked. Questions were drafted from the preprocessed text and the PDFs, then manually reviewed.

Types: number 25 · method 19 · context 15 (the answer depends on surrounding text) · definition 11 · table 3 · multi-sentence 2.
4 questions are deliberately placed in the appendix text that preprocessing currently drops, so that bug shows up in the scores.

**Check:** `python check_questions.py` normalizes both sides to lowercase letters and digits only (ignoring hyphenation,
ligatures and spacing) and looks for every evidence span in the raw text (`loader.py`) and in the cleaned blocks:

| status | count | meaning |
|---|---|---|
| OK | 70 | found in both: fair for every strategy |
| LOST | 4 | q18, q19 (audioseal), q74, q75 (xattnmark): appendix text dropped by preprocessing |
| BLOCKS_ONLY | 1 | q26 (aware): the sentence crosses a page break; in the raw text a page number ("2") sits inside it |
| MISSING | 0 | no evidence typos |

**What it means:** the gold set is usable. Two strategy groups have a built-in ceiling, and it will be reported, not hidden:
the cleaned-block strategies can reach at most 71/75 (the LOST appendix questions) and the raw-page baseline at most 74/75.
q26 is a concrete example of why page-bounded chunks of raw text hurt: a sentence split by a page break plus a footer
can never be retrieved whole.

**Next:** chunkers, starting with strategies 0 (raw 250/50) and 1 (cleaned 250/50), and the benchmark runner.

---

## 2026-12-06 · Chunking benchmark, step 0: preprocessing (first run)

**What we ran:** `python experiments/retrieval/preprocess.py` on all 21 papers, default `settings.py`.
It turns each PDF into labelled blocks (paragraph / table / caption), each with its section and page,
after removing running headers/footers, figure-internal text (axis labels) and the reference list.

**What we saw:** 2,292 blocks. Word counts per paper (`raw` = what the old `loader.py` sees):

| paper | raw | kept | kept% | sections | tables | captions | hdr/ftr dropped | fig text dropped | refs dropped |
|---|---|---|---|---|---|---|---|---|---|
| adaptive_framewise_wm | 9948 | 8202 | 82% | 18 | 9 | 5 | 180 | 11 | 1935 |
| antispoofing_survey | 25729 | 16632 | 65% | 10 | 8 | 2 | 0 | 43 | 9659 |
| audio_wm_algorithm_mdpi | 10318 | 8136 | 79% | 19 | 4 | 13 | 160 | 151 | 1843 |
| audioseal | 12007 | 5866 | 49% | 19 | 4 | 11 | 145 | 328 | 5398 |
| aura | 3652 | 2798 | 77% | 8 | 1 | 3 | 114 | 102 | 580 |
| aware | 5158 | 3972 | 77% | 12 | 3 | 4 | 99 | 208 | 838 |
| deepfake_feature_fusion | 4584 | 3832 | 84% | 13 | 4 | 3 | 0 | 0 | 723 |
| hubert_ecapa_deepfake | 4076 | 2796 | 69% | 14 | 2 | 4 | 126 | 0 | 1028 |
| invisible_wm_diffusion | 7578 | 6550 | 86% | 12 | 3 | 7 | 10 | 0 | 987 |
| melshield | 7394 | 6975 | 94% | 16 | 3 | 8 | 0 | 0 | 612 |
| perceptual_masking_wm_1998 | 7489 | 6622 | 88% | 22 | 1 | 13 | 198 | 0 | 550 |
| qamo | 3161 | 2313 | 73% | 13 | 2 | 6 | 0 | 141 | 629 |
| rnpm | 7992 | 5764 | 72% | 18 | 0 | 11 | 389 | 0 | 1660 |
| sok_audio_wm_robustness | 14591 | 11902 | 82% | 27 | 5 | 7 | 0 | 805 | 2115 |
| spread_spectrum_wm | 3471 | 2937 | 85% | 1 | 0 | 3 | 88 | 278 | 0 |
| superb_deepfake_benchmark | 3678 | 2755 | 75% | 12 | 3 | 1 | 0 | 0 | 1021 |
| telephony_source_tracing | 6430 | 4968 | 77% | 16 | 5 | 1 | 6 | 0 | 1279 |
| videoseal | 16945 | 16314 | 96% | 32 | 8 | 14 | 30 | 508 | 1970 |
| voicemark | 3853 | 2842 | 74% | 18 | 3 | 5 | 0 | 99 | 749 |
| wavmark | 8443 | 6664 | 79% | 27 | 7 | 8 | 15 | 380 | 1457 |
| xattnmark | 19216 | 7159 | 37% | 16 | 4 | 6 | 225 | 894 | 11367 |

Totals: 185,713 raw words → 135,999 kept, so **27% dropped**. That means the old page-dump loader indexes a large share
of non-content: reference lists, running headers, axis labels. The "refs" column is by far the biggest (46,400 words),
but it overstates real references because it includes the lost appendices (see below).

**What it means:**
- For most papers (65-96% kept) the structure comes out well: sections, tables with their captions, ordered columns.
- **Bug: appendices are dropped** in `xattnmark` and `audioseal` (both stop at page 9-10). Their appendix headings are
  written "A. ..." without the word "Appendix", so the reference cut never switches back on. Real content is lost.
- **Bug: `spread_spectrum_wm`** (older layout) gets one section and no reference cut: none of its headings match the rules.
- A few false headings from bold fragments (e.g. "A V", "1 K" in `xattnmark`); `rnpm` shows 0 tables
  (tables drawn without vertical lines are probably missed).
- Cost: ~9 min wall / ~54 CPU-min, mostly PyMuPDF table and drawing detection. Full runs belong in a SLURM CPU job.

**Next:** keep the current version for now (owner's call) and move on to gold labels. Fix the appendix and heading bugs
if any gold-label evidence sentence falls in the lost text.

---

## Figure retrieval: setup

103 figures extracted from 21 papers (19 have at least one); 38 questions (20 semantic, 18 visual).
Descriptions by `qwen/qwen3.8-27b` on Groq's free tier (~86 figures/day), done over two days with an
unchanged prompt and model. Results: see the 2026-12-21 entry above.
