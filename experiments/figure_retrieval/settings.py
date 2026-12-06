"""
settings.py  -  every setting for the figure-retrieval experiment in one place.

The experiment asks one question:
    For SCIENTIFIC FIGURES (block diagrams, plots, spectrograms), which way of
    making figures searchable retrieves the right figure for a question?

    caption_bge  - embed only the figure's caption text with BGE            (text baseline)
    clip         - embed the figure IMAGE with CLIP, the question with CLIP (unified space)
    siglip       - same idea with SigLIP, a newer CLIP-style model          (unified space)
    vlm_bge      - a vision LLM describes the figure, BGE embeds that text  (ground to text)
    vlm_caption_bge - VLM description + caption together, embedded by BGE   (ground to text)
"""

import os
from pathlib import Path

from dotenv import load_dotenv

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_DIR = EXPERIMENT_DIR.parent.parent

# API key for the vision model (Groq). Read from the repo's .env file.
load_dotenv(REPO_DIR / ".env")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PAPERS_DIR = REPO_DIR / "papers"                 # input PDFs (not committed to git)
WORK_DIR = EXPERIMENT_DIR / "work"               # generated data (not committed)
FIGURES_DIR = WORK_DIR / "figures"               # cropped figure images (.png)
MANIFEST_FILE = WORK_DIR / "figures.json"        # one record per extracted figure
DESCRIPTIONS_FILE = WORK_DIR / "descriptions.json"  # cached VLM descriptions
QUESTIONS_FILE = EXPERIMENT_DIR / "questions.json"  # the evaluation set (committed)
RESULTS_DIR = EXPERIMENT_DIR / "results"         # metrics, tables, charts (committed)

# ---------------------------------------------------------------------------
# Step 1: figure extraction
# ---------------------------------------------------------------------------
RENDER_DPI = 150          # resolution of the cropped figure images
MIN_FIGURE_SIDE_PT = 60   # ignore graphics smaller than this (logos, icons); 72 pt = 1 inch
PADDING_PT = 4            # extra margin around each crop

# ---------------------------------------------------------------------------
# Step 2: VLM descriptions (Groq)
# ---------------------------------------------------------------------------
VLM_MODEL = "qwen/qwen3.8-27b"   # a vision-capable model on Groq
VLM_MAX_TOKENS = 600
VLM_PAUSE_SECONDS = 2.0          # pause between calls to respect free-tier rate limits
VLM_MAX_WAIT_SECONDS = 600       # if the API asks us to wait longer than this, stop (resume later)

VLM_PROMPT = """You are describing a figure from an audio/speech research paper so that it can be found by search.
Describe what the figure shows in 120-200 words:
- the figure type (block diagram, line plot, bar chart, spectrogram, table, example, ...)
- every component, module, axis label, legend entry, dataset, method or attack name that is visible
- the main trend or takeaway (for plots: what goes up or down, which method is best)
Use the exact names written in the figure. Do not guess numbers you cannot read."""

# ---------------------------------------------------------------------------
# Step 3: embedding models
# ---------------------------------------------------------------------------
TEXT_MODEL = "BAAI/bge-base-en-v1.5"   # same text embedder as the main RAG
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

CLIP_MODEL = "openai/clip-vit-large-patch14"
SIGLIP_MODEL = "google/siglip-so400m-patch14-384"

# Which methods run_experiment.py evaluates (remove one to skip it).
METHODS = ["caption_bge", "clip", "siglip", "vlm_bge", "vlm_caption_bge"]

# Recall@k values to report.
K_VALUES = [1, 3, 5, 10]
