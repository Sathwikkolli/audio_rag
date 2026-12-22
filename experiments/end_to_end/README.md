# End-to-end eval: does the live RAG cite the evidence, and refuse when it should?

The [retrieval benchmark](../retrieval/) measures whether the right passage is in the top 5 chunks. A user cares
about the next step: does the **answer** come from that passage, does it **cite** it, and does the system **refuse**
when the papers don't contain the answer? This eval runs the live system exactly as [config.py](../../config.py)
sets it: hybrid search (BGE + BM25, RRF, no reranker), top 5, `openai/gpt-oss-120b` at temperature 0.

## Setup

- **Answerable questions:** the benchmark's 107 gold questions (75 paraphrase + 32 keyword), each with a verbatim
  evidence span.
- **Unanswerable questions:** [unanswerable.json](unanswerable.json), 10 on-topic questions whose answer is not in
  the corpus (AudioSeal on a Raspberry Pi, WavMark's license price, Video Seal on 3D point clouds, ...). Most name a
  real paper, so retrieval returns related but non-answering chunks: the hard case for a refusal rule. Each lists
  terms that must not occur in the corpus, and `run_eval.py` checks them at start-up. The check caught one bad term:
  "iphone" appears in AURA's re-recording setup, so it was dropped from the MelShield question.
- **Scoring is mechanical, with no LLM judge.** Citations `[paper p.N]` (and `【paper p.N】`, which gpt-oss often
  writes) are parsed from the answer. An answer **cites the evidence** if one of the cited labels belongs to a
  retrieved chunk that contains the evidence span (the benchmark's normalized substring test). Otherwise it is
  a *retrieval miss* (evidence not in the 5 chunks), a *false refusal* (evidence retrieved, model refused), or
  *uncited* (evidence retrieved, model answered without citing that chunk).

## Results

101 of 117 questions answered so far: all 75 paraphrase, all 10 unanswerable, 16 of 32 keyword. Groq's free tier
allows 100 requests a day; the remaining 16 keyword questions resume automatically.
Full table: [results/summary.md](results/summary.md), per question: [results/per_question.csv](results/per_question.csv).

| questions | n | cited evidence | retrieval miss | false refusal | uncited | evidence retrieved (R@5) |
|---|---|---|---|---|---|---|
| paraphrase | 75 | 53 (71%) | 16 (21%) | 0 | 6 (8%) | 59 (79%) |
| keyword (so far) | 16 | 13 (81%) | 1 (6%) | 0 | 2 (12%) | 15 (94%) |
| **all answerable** | **91** | **66 (73%)** | **17 (19%)** | **0** | **8 (9%)** | **74 (81%)** |
| **unanswerable** | **10** | refused **10/10** | | | | |

- **Generation is not the bottleneck; retrieval is.** When the evidence was retrieved, the answer cited it in 66 of 74
  cases (89%), and the model never refused when the evidence was there. Every remaining failure starts with a
  retrieval miss.
- **The 8 "uncited" answers are correct** when read: each cites another retrieved page stating the same fact, often
  the detailed body text instead of the abstract chunk that holds the labelled sentence (q01, q08, q20, q28, q33, q43,
  k02, k05). The strict score is therefore a lower bound, like the benchmark's single-span recall.
- **On a retrieval miss, the model refused in 9 of 17 cases** instead of guessing. The other 8 answered from different
  passages: some correctly (q69 "32 bits per second", q50 "most watermarks do not survive re-recording"), and one only
  partly (k11 lists 4 of the 9 reproduced schemes).
- **All 10 unanswerable questions were refused,** with no citations attached.
- **Citations are honest:** of 92 parsed citations, 1 points to a label that was never retrieved, and it is a typo
  (`[aur a p.2]`) written next to the correct `【aura p.2】`.
- **Cost:** ~1,700 prompt + 120 completion tokens per question; retrieval 0.1 s per question on a CPU.
- The live retrieval reproduces the benchmark exactly: for every question, evidence-in-top-5 matches the benchmark's
  config 4. Chroma's approximate HNSW search changed nothing.

## Limitations

- "Cites the evidence" shows the answer is grounded in the right text. It does not verify every sentence of the
  answer. The uncited and retrieval-miss answers were checked by reading them; the 66 successes were not all re-read.
- Citation labels use a chunk's *first* page. When a chunk crosses a page break, a correct citation can point one page
  early. Showing a page range (`p.2-3`) would make citations exact.
- 10 unanswerable questions is a small set; 10/10 shows the refusal rule works, not its exact rate.
- The reranker is off (the live CPU default). With it, retrieval reaches 0.944 R@5 on these questions
  ([rerank cost](../retrieval/README.md#what-does-the-reranker-cost-on-a-cpu)), which should mainly turn retrieval misses
  into successes.

## Reproduce

From the repo root on Great Lakes (needs the live index; the job builds it if `chroma_db/` is missing):

```bash
sbatch experiments/end_to_end/run_greatlakes.sbatch     # asks every question not yet cached (~1 request/question)
python experiments/end_to_end/run_eval.py --report      # tables from the cache only, no models or API
```

Answers are cached in `work/answers.json` (not committed: they quote the papers) together with the setup. A run with
a different setup (model, top-k, reranker, index) refuses to mix its answers into the old cache.
