# CLAUDE.md: project brief for Claude Code

Read this first. It is the hand-off from the session where this project was built (on the owner's Windows laptop).

## What this project is

A RAG system over 21 audio-watermarking / speech-deepfake research papers, written from scratch in plain Python
as a **learning project and portfolio piece**. The owner is learning how RAG works, so:
- keep code **simple, heavily commented, one idea per file**; no LangChain/LlamaIndex
- **explain** what you change and why, briefly, in plain language
- prefer small verified steps over big rewrites

See [README.md](README.md) for the architecture and [experiments/figure_retrieval/README.md](experiments/figure_retrieval/README.md) for the experiment.

## Layout

- Root: the RAG pipeline: `config.py` → `loader.py` → `chunker.py` → `embedder.py` (BGE-base, local) → `store.py` (ChromaDB) → `generator.py` (Groq `openai/gpt-oss-120b`) → `ask.py` (chat). `build_index.py` runs indexing.
- `experiments/figure_retrieval/`: CLIP vs SigLIP vs vision-LLM descriptions for retrieving 103 scientific figures.
  Steps: `extract_figures.py` → `describe_figures.py` (Groq vision `qwen/qwen3.8-27b`, cached) → `run_experiment.py`.
  All knobs are in `settings.py`. The 38-question eval set is `questions.json` (targets written as `paper:Figure N`).

## Great Lakes environment (U-M HPC, SLURM)

| Thing | Value |
|---|---|
| Repo | `/scratch/hafiz_root/hafiz1/ksathwik/audio_rag` |
| Conda env | `conda activate /scratch/hafiz_root/hafiz1/ksathwik/envs/audio_rag` (Python 3.11) |
| Model cache | `export HF_HOME=/scratch/hafiz_root/hafiz1/ksathwik/hf_cache` |
| SLURM account | probably `hafiz1`: confirm with `my_accounts` |
| GPU job | `sbatch experiments/figure_retrieval/run_greatlakes.sbatch` (submit from the repo root) |
| Job logs | `experiments/figure_retrieval/logs/<jobid>.out` |
| API key | `GROQ_API_KEY` in `.env` at the repo root (never print it, never commit it) |

**Rules on this cluster:**
- **Login nodes are shared.** Only light work there: editing, git, `pip`, short scripts, API calls.
  Anything that loads models onto a GPU or runs for minutes goes through `sbatch` (or `salloc` for interactive tests).
- Do **not** install packages into other conda envs (e.g. `aura`); they belong to other projects.
- Do **not** commit `papers/*.pdf` (copyrighted), `.env`, `work/`, `chroma_db/`, `index/` (already in `.gitignore`).
- In a batch script, `conda activate` needs `source "$(conda info --base)/etc/profile.d/conda.sh"` on the line before it.

## Current state (at hand-off)

- [x] Repo cloned, env created, requirements installed, 21 PDFs copied into `papers/`
- [x] `extract_figures.py` run on Great Lakes: **103 figures from 21 papers** (matches the laptop exactly)
- [~] `describe_figures.py`: **53/103** described, then stopped on a Groq rate limit (likely a daily token limit).
      The script now prints Groq's limit message and honors `retry-after`; the cache resumes where it stopped.
- [ ] Check that the 3 `EDIT` lines in `run_greatlakes.sbatch` are set (account, conda activation, `HF_HOME`). They may already be done with `sed`.
- [ ] `python prefetch_models.py` (login node) if models aren't cached yet
- [ ] Submit the job, then check the log

## Next steps

1. Finish descriptions: `cd experiments/figure_retrieval && python describe_figures.py` until it prints `done: 103/103`.
   If it stops with a long wait, report the Groq limit message and when to retry. **Do not change** the prompt, model or
   image settings midway (all figures must be described the same way, or the comparison is unfair).
2. Submit the GPU job; watch `squeue -u ksathwik` and the log; fix errors if any.
3. When `results/` exists: show the tables, then help write the **Results** section of the experiment README
   (paste the tables, embed `results/recall_at_k.png`, 3-4 sentences of honest takeaways, including where CLIP/SigLIP win or lose
   on *semantic* vs *visual* questions). Commit `experiments/figure_retrieval/results/`.

## Known issues

- `fitz` FutureWarning from PyMuPDF: harmless.
- 19 captions had no detectable figure, and a few crops include stray text: documented under Limitations.
- `questions.json` targets were written from captions and small previews: if a result looks odd, check that question's target figure.

## Planned next (after the figure experiment)

A **chunking strategies benchmark** (same style as the figure experiment, no LLM calls needed):
fixed 250/50 (baseline) vs section-aware + recursive split vs + contextual header (paper + section) vs semantic chunking
(percentile threshold + size cap) vs small-to-big vs late chunking (long-context embedder on GPU).
Gold labels must be **chunking-independent** (an evidence sentence per question; a hit = a retrieved chunk contains it).
Pre-processing (drop references and running headers, separate tables and figures) comes with it.
