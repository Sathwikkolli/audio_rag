# CLAUDE.md: project brief for Claude Code

Read this first, every session. It holds the rules for working on this repo and where the work currently stands.

## What this project is

A RAG system over 21 audio-watermarking / speech-deepfake research papers, written from scratch in plain Python,
plus small, honest **experiments** that measure one design choice at a time (figure retrieval, a retrieval ablation ladder).

Since 2026-12-28 it is growing into a **research agent** ("Claude Desktop for audio research"): goals, decisions and build
order are in [PLAN.md](PLAN.md).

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

Code lives in the package `audio_rag/` (since 2026-12-29); run things as modules from the repo root, e.g. `python -m audio_rag.ui.app`.
`docs/CODE_GUIDE.md` has the folder tree, the flow and a feature → file table: update it when a file or feature moves.
Imports go one way: `ui` → `agent` → `rag`. Every function has a docstring.

- `audio_rag/rag/` + `ui/ask.py`: the live RAG. Indexing: `experiments/retrieval/preprocess.py` (→ `work/blocks.json`) then `build_index.py`
  (`chunkers.section` + `add_header` → `embedder.py` BGE-base → `store.py` ChromaDB, 869 chunks). Query: `ask.py` →
  `hybrid_search.py` (Chroma dense top 100 + BM25 top 100, RRF; optional reranker, off by default) → `generator.py`
  (Groq `openai/gpt-oss-120b`). The live code imports the retrieval experiment's `chunkers.py`, `bm25.py` and `rrf`
  (no copies), so keep those modules' interfaces stable. `audio_rag/baseline/`: `chunker.py` is the old
  version, kept as the benchmark's baseline; `store_numpy.py` + `compare_stores.py` are the old NumPy-vs-Chroma check.
- `audio_rag/agent/` + `ui/app.py`, `ui/chat.py`: the research agent (Claude API, hand-written loop). `app.py` (Gradio page, localhost:7860) or `chat.py` (terminal) → `agent.py` (the loop; yields events; history
  is append-only) → `tools.py` (`search_papers`, `read_paper`, and `search_web`, `read_web_page` from `web.py`, Tavily) + `prompts.py`.
  Page colours and layout: `style.css` (owner wants simple, subtle greys, not Claude's colours). Answers: at least two full
  paragraphs, and never a word about the library or the search. Knobs: `AGENT_*` in `config.py`.
  Tests without API calls: `python -m unittest discover tests`. `check_access.py` tests the key and internet access.
  `ask.py` + `generator.py` (Groq) stay: the end-to-end eval measures them.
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
  `rerank_cost.py` (+ `.sbatch`, GPU node): reranker recall on GPU, CPU time on a sample → `results/rerank_cost.md`.
- `experiments/end_to_end/`: eval of the live RAG. `run_eval.py` asks the 107 gold questions + 10 `unanswerable.json`
  questions (absent terms checked against the corpus at start), caches answers in `work/answers.json` (resumes after
  Groq's daily limit; refuses to mix setups), scores citations mechanically → `results/`. Knobs in `eval_settings.py`
  (not `settings.py`: that name would shadow the retrieval experiment's `settings` module). Job: `run_greatlakes.sbatch`.

## Working rules

### 1. Record every result in RESULTS.md

After every experiment run, preprocessing run, or anything we *look at and learn from*, add a dated entry to
[RESULTS.md](RESULTS.md) (newest at the top). Each entry has:
**What we ran** (command + key settings) · **What we saw** (the numbers/tables, copied, not paraphrased) ·
**What it means** (2-4 honest sentences, including surprises and failures) · **Next** (what it changes).
Negative results and bugs found count: they are the "engineering notes" that make the project credible.
When an experiment is finished, its polished version also goes into that experiment's README (and a line in the main README).

### 2. Give git commands, never push

Code is written on the Windows laptop (`C:\Users\Sathwik\Desktop\audio-rag`) or on Great Lakes, and travels through GitHub.
`git pull` before starting on either side. Use the path of the machine you are on in the commands.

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

## Current state (2026-12-28)

**Research agent: steps 1 and 3 of [PLAN.md](PLAN.md) done** (2026-12-28), tested on the laptop with all 21 papers. To do on Great Lakes:
`pip install "anthropic>=2" tavily-python "gradio>=6"`, `ANTHROPIC_API_KEY` and `TAVILY_API_KEY` in `.env`, `python -m audio_rag.ui.check_access` in a job, `python -m audio_rag.rag.build_index`
(adds `page_end` for page-range citations), `python -m audio_rag.ui.chat`. A first web page (`app.py`) was
brought forward from step 4. PDF upload (`uploads.py`) and saved chats (`chats.py`, one folder per chat in gitignored `chats/`)
are written but **not tested yet** (owner's choice); "Add to library" and a password are still open.
On the laptop, run it with the project environment: `.venv\Scripts\python -m audio_rag.ui.app`. Next: step 2, the RAG threshold experiment.

**Figure retrieval experiment: done.** 103/103 described; job 1778171. R@5: CLIP 0.50, SigLIP 0.76, caption 0.68,
description 0.76, caption + description **0.92**. Written up in its README and RESULTS.md.

**Retrieval benchmark: done** (`experiments/retrieval/`, write-up in its README)
- 21 papers: Recall@5 0.561 (old live system) → 0.944 (full ladder). Haystack (+60 distractors): 0.514 → 0.897.
- Reranker cost (job 1778832): v2-m3/top 30 = 30 s/question on 4 CPU threads; base/top 10 = 0.879 at 2.8 s.

**Live RAG: upgraded** to clean blocks + section chunks + header + BM25/RRF hybrid (R@5 0.841), reranker off by default.
`chroma_db/` built (869 chunks). `ask.py` verified with one question.

**End-to-end eval: 101/117 answered** (all paraphrase + unanswerable; 16 keyword left). Groq allows 100 requests/day
(rolling). Job 1785545 is scheduled for 2026-12-22 15:30 to finish it. Then run `python run_eval.py --report`, update the
tables in `experiments/end_to_end/README.md` and the RESULTS.md entry (66/74 cited when retrieved, 10/10 refused so far),
and give git commands. If the job hits the limit again, it stops cleanly: resubmit later.

Ideas not done (on purpose): semantic chunking and late chunking (small-to-big already showed chunk-level tricks stop
mattering behind a reranker), LLM-written contextual headers (token cost), question decomposition (only 2 multi questions).
Open roadmap items: figure chunks (caption + description) in the live index; audio sources.

## Known issues

- `fitz` FutureWarning from PyMuPDF: harmless.
- **`import sentence_transformers` takes ~3 min in the scratch env** (transformers 5.x indexes its 572 model folders on
  every import; GPFS is slow). Every job and every `ask.py` start pays it once. A job that seems stuck right after
  start-up is probably still importing: don't cancel it before ~5 min.
- gpt-oss writes citations as `【paper p.N】` as well as `[paper p.N]`; parse both.
- This Claude session may run inside an `ondemand` SLURM job: then `srun` creates a step in *that* job (small
  memory), not a new allocation. Use `sbatch` for real work.
- Figure experiment: 19 captions had no detectable figure, and a few crops include stray text (documented under Limitations).
- `questions.json` targets were written from captions and small previews: if a result looks odd, check that question's target figure.
