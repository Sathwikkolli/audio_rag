# CLAUDE.md: project brief for Claude Code

Read this first, every session. It holds the rules for working on this repo and where the work currently stands.

## What this project is

A RAG system over 21 audio-watermarking / speech-deepfake research papers, written from scratch in plain Python,
plus small, honest **experiments** that measure one design choice at a time (figure retrieval, a retrieval ablation ladder).

It is a **learning project and a resume / portfolio piece**. Both goals shape every change:

- **Learning:** keep code simple, heavily commented, one idea per file; no LangChain/LlamaIndex.
  Explain what you change and why, briefly, in plain language. Prefer small verified steps over big rewrites.
- **Portfolio:** a recruiter or interviewer should be able to open the repo and, within two minutes, see *what was built,
  what was measured, and what was learned*. So:
  - every experiment has a clear question, a fixed setup, **numbers**, and an honest conclusion (including what didn't work);
  - results are reproducible: one command per step, all knobs in a `settings.py`/`config.py`, no hand-edited outputs;
  - the README stays the polished front page; rough notes go in [RESULTS.md](RESULTS.md), not in the README;
  - no dead code, stray debug files, or half-finished scripts in commits; clean, descriptive commit messages.

## Layout

- Root: the RAG pipeline: `config.py` → `loader.py` → `chunker.py` → `embedder.py` (BGE-base, local) → `store.py` (ChromaDB) → `generator.py` (Groq `openai/gpt-oss-120b`) → `ask.py` (chat). `build_index.py` runs indexing.
- [RESULTS.md](RESULTS.md): **the findings log.** Every experiment, run and notable observation gets a dated entry here.
- `experiments/figure_retrieval/`: CLIP vs SigLIP vs vision-LLM descriptions for retrieving 103 scientific figures.
  Steps: `extract_figures.py` → `describe_figures.py` (Groq vision `qwen/qwen3.8-27b`, cached) → `run_experiment.py`.
  Knobs in `settings.py`; the 38-question eval set is `questions.json` (targets written as `paper:Figure N`).
- `experiments/retrieval/` (renamed from `chunking/` on 2026-12-21): ablation ladder of RAG retrieval changes.
  `preprocess.py` (PDF → labelled blocks, `work/blocks.json`) → `questions.json` (107 gold labels: 75 paraphrase + 32 keyword,
  verbatim evidence spans) + `check_questions.py` → `chunkers.py` / `bm25.py` (from scratch) / `retrievers.py` (dense, BM25,
  RRF, cross-encoder) / `metrics.py` (recall, MRR, word budget, bootstrap CI, McNemar) → `run_benchmark.py` → `results/`.
  Knobs and the config list in `settings.py`. Jobs: `preprocess.sbatch` (CPU), `run_greatlakes.sbatch` (GPU).
  Haystack variant: 60 distractor papers listed in `distractors.csv` (`download_distractors.py`, PDFs in gitignored `distractors/`).

## Working rules

### 1. Record every result in RESULTS.md

After every experiment run, preprocessing run, or anything we *look at and learn from*, add a dated entry to
[RESULTS.md](RESULTS.md) (newest at the top). Each entry has:
**What we ran** (command + key settings) · **What we saw** (the numbers/tables, copied, not paraphrased) ·
**What it means** (2-4 honest sentences, including surprises and failures) · **Next** (what it changes).
Negative results and bugs found count: they are the "engineering notes" that make the project credible.
When an experiment is finished, its polished version also goes into that experiment's README (and a line in the main README).

### 2. Give git commands, never push

The owner commits and pushes themselves. After each experiment, each considerable piece of new code, or each finished
topic, end the reply with a ready-to-paste block of git commands:

```bash
cd /home/ksathwik/audio_rag
git status                      # look before you commit
git add <only the files that belong to this step>
git commit -m "<imperative summary>" -m "<what and why, 1-3 lines>"
git push
```

- Add files by name (no `git add .` / `-A`); split unrelated work into separate commits.
- Before suggesting the commands, check `git status` / `git diff` so the list is correct, and make sure none of the
  never-commit files below are included.
- Don't run `git commit` or `git push` yourself unless the owner explicitly asks.

### 3. Great Lakes (U-M HPC, SLURM)

**Everything for this project lives in the repo folder, `/home/ksathwik/audio_rag`.** Code, papers, configs, generated
data (`work/`), results, logs, batch scripts, notes: all inside it, in the folder of the step that produces them.
Don't create project files in `~`, `/tmp`, scratch or anywhere else.

The only exceptions are two **big, rebuildable** things that don't fit the home quota (80 GiB, ~5 GiB free)
and were already in scratch: the conda env and the Hugging Face model cache (~11 GB). Nothing else goes to scratch.
Scratch is not backed up and can be purged, so it must never hold the only copy of anything.

| Thing | Value |
|---|---|
| Repo | `/home/ksathwik/audio_rag` |
| Conda env | `source "$(conda info --base)/etc/profile.d/conda.sh" && conda activate /scratch/hafiz_root/hafiz1/ksathwik/envs/audio_rag` (Python 3.11) |
| Model cache | `export HF_HOME=/scratch/hafiz_root/hafiz1/ksathwik/hf_cache` |
| SLURM account | `hafiz1` |
| Figure job | `sbatch experiments/figure_retrieval/run_greatlakes.sbatch` (submit from the repo root) |
| Job logs | `experiments/<experiment>/logs/<jobid>.out` (inside the repo) |
| API key | `GROQ_API_KEY` in `.env` at the repo root (never print it, never commit it) |

**Cluster rules:**
- **Login nodes are shared: only light work there.** Editing, git, `pip`, reading small files, API calls,
  scripts that finish in about a minute on one core.
- **Anything heavier goes through SLURM:** model loading, GPU work, or any CPU run of several minutes.
  Use `sbatch` with a script kept in the experiment folder, or `salloc` for an interactive test.
  Example: `preprocess.py` over all 21 papers took ~9 min wall / ~54 CPU-min (PyMuPDF table detection
  spawns many threads), so full runs need a small CPU job; on the login node only run it with `OMP_NUM_THREADS=1` on one paper.
- **Ask before** submitting jobs or running anything long; say what it will cost (time, GPU, API tokens).
- Don't install packages into other conda envs (e.g. `aura`); they belong to other projects.
- In a batch script, `conda activate` needs `source "$(conda info --base)/etc/profile.d/conda.sh"` on the line before it.
- The red `onnxruntime ... pthread_setaffinity_np failed` lines on the login node are harmless noise.

### 4. Never commit

`papers/*.pdf` (copyrighted), `.env`, `work/` folders, `chroma_db/`, `index/`, `__pycache__/`, job logs
(all in `.gitignore`). Generated data containing the papers' text stays out of git; only scripts, settings,
eval sets, result tables and plots go in.

## Current state (2026-12-21)

**Figure retrieval experiment**
- [x] 103 figures extracted from 21 papers (matches the laptop run).
- [~] `describe_figures.py`: **56/103** described. Stops on Groq's free **tokens-per-day** limit
      (200k TPD; ~2.3k tokens per figure, so ~86 figures/day). Re-run it daily; the cache resumes.
      **Do not change** the prompt, model or image settings midway, or the comparison is unfair.
- [x] `run_greatlakes.sbatch` configured (account `hafiz1`, conda, scratch `HF_HOME`); models cached.
- [x] 2026-12-21: env fixed (torch 2.5.1 → 2.6.0; transformers 5.26 refused older torch, so this job would have crashed).
- [ ] At 103/103: ask the owner, submit the job, check the log. (`run_experiment.py` exits if any figure lacks a description.)
- [ ] When `results/` exists: log it in RESULTS.md, write the Results section of the experiment README
      (tables, `results/recall_at_k.png`, honest takeaways on *semantic* vs *visual* questions), give git commands.

**Retrieval benchmark** (`experiments/retrieval/`, write-up in its README)
- [x] Preprocessing bugs fixed (appendix cut, run-in headings, false headings): 2,454 blocks, LOST 0. Tables without
      vertical lines are still missed (rnpm shows 0 tables).
- [x] 107 gold questions, all spans checked (106 OK, q26 BLOCKS_ONLY by design).
- [x] 21-paper run (job 1754091): Recall@5 0.561 (live system) → 0.944 (clean + section + header + BM25 hybrid + reranker).
      Header and BM25 are the significant cheap wins; reranker ~1 s/query on a V100; cleaning alone does nothing.
- [x] Haystack run (+ 60 distractors, 3.3x chunks; jobs 1754533 → 1754534): full ladder 0.514 → 0.897, same +38 gain;
      hybrid is the most robust step (-0.9 pt), dense + reranker the least (-7.5); the reranker step is no longer significant.
- [ ] Port the winner into the live RAG (`ask.py`): preprocess blocks + section chunks + header + BM25/RRF, reranker
      optional (it is slow on CPU; measure `bge-reranker-base` and fewer candidates first).
- [ ] End-to-end eval (Groq tokens: ~75 × 3k ≈ one day of free quota): does the cited page contain the evidence?
      Plus ~10 unanswerable questions for the refusal rule.
- Ideas not done (on purpose): semantic chunking and late chunking (small-to-big already showed chunk-level tricks stop
  mattering behind a reranker), LLM-written contextual headers (token cost), question decomposition (only 2 multi questions).

## Known issues

- `fitz` FutureWarning from PyMuPDF: harmless.
- Figure experiment: 19 captions had no detectable figure, and a few crops include stray text (documented under Limitations).
- `questions.json` targets were written from captions and small previews: if a result looks odd, check that question's target figure.
