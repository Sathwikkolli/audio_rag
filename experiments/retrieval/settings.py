"""
settings.py  -  every setting for the retrieval benchmark in one place.

The benchmark asks one question:
    Which changes to a RAG system actually make it find the right passage?

It is an ABLATION LADDER: start from the current system, add ONE change at a
time (cleaner parsing, section-aware chunks, a contextual header, BM25 hybrid
search, a cross-encoder reranker), and measure each step on the same gold
questions. A few side configs answer "what if" questions (BM25 alone, a
bigger embedder, small-to-big retrieval, a strong retriever on raw text).

Step 0 is pre-processing: preprocess.py turns each PDF into a clean, ordered
list of labelled "blocks" (paragraph / table / caption), which the
chunkers (chunkers.py) start from.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_DIR = EXPERIMENT_DIR.parent.parent

PAPERS_DIR = REPO_DIR / "papers"            # input PDFs (not committed to git)
WORK_DIR = EXPERIMENT_DIR / "work"          # generated data (not committed)
BLOCKS_FILE = WORK_DIR / "blocks.json"      # output of preprocess.py
QUESTIONS_FILE = EXPERIMENT_DIR / "questions.json"   # gold labels (committed)
CACHE_DIR = WORK_DIR / "cache"              # embeddings, keyed by model + chunk texts
RESULTS_DIR = EXPERIMENT_DIR / "results"    # tables + plot (committed)
# Distractors: extra same-topic papers with no gold questions (download_distractors.py).
DISTRACTOR_DIR = EXPERIMENT_DIR / "distractors"       # PDFs, not committed
DISTRACTORS_CSV = EXPERIMENT_DIR / "distractors.csv"  # the frozen list (committed)
DISTRACTOR_BLOCKS_FILE = WORK_DIR / "distractor_blocks.json"
# Paper titles, used for the contextual header ("AudioSeal: Proactive ... | 3.2 Detector").
PAPERS_CSV = REPO_DIR / "experiments" / "figure_retrieval" / "papers.csv"

# The question types in questions.json, so results can be split by type.
QUESTION_TYPES = ["definition", "method", "number", "table", "context", "multi"]
# Two query STYLES. "paraphrase" questions avoid the paper's wording on purpose
# (retrieval must match meaning). "keyword" queries use the exact terms a user
# would type (method names, metrics, datasets), which is where BM25 should shine.
# Having both stops the eval set from being biased for or against keyword search.
QUESTION_STYLES = ["paraphrase", "keyword"]

# ---------------------------------------------------------------------------
# Step 0: pre-processing knobs
# ---------------------------------------------------------------------------
# Headers and footers live in the top / bottom strip of the page.
# 0.08 = the top 8% and the bottom 8% of the page height.
MARGIN_FRACTION = 0.08

# A line in that strip is a running header/footer if it repeats on at least
# this fraction of the paper's pages (and on at least MIN_REPEAT_PAGES pages).
REPEAT_FRACTION = 0.4
MIN_REPEAT_PAGES = 3

# On a two-column page, a box wider than this fraction of the page width
# spans both columns (a title, a wide figure, a wide table).
FULL_WIDTH_FRACTION = 0.6

# A page counts as two-column if at least this share of its words sits in
# boxes that are entirely in the left half, AND the same share entirely in
# the right half.
TWO_COLUMN_MIN_SHARE = 0.2

# A heading is short. Longer bold text is a run-in label inside a paragraph.
HEADING_MAX_WORDS = 12

# Text inside a figure area is dropped (axis labels, legends) when it is
# smaller than the body text OR at most this many words. Longer, normal-size
# text there is kept, in case a "figure" area was really a boxed paragraph.
FIGURE_TEXT_MAX_WORDS = 12

# A caption "Table N ..." within this distance (in PDF points, 72 = 1 inch)
# above or below a detected table is attached to that table.
TABLE_CAPTION_DISTANCE_PT = 60


# ---------------------------------------------------------------------------
# Step 2: chunking (chunkers.py)
# ---------------------------------------------------------------------------
# Same size for every strategy, so only the WAY of cutting differs.
# 250 words ~ 400-500 BGE tokens, inside BGE-base's 512-token limit.
CHUNK_WORDS = 250
OVERLAP_WORDS = 50

# Small-to-big: search over small "child" chunks (sharp vectors), but return
# the 250-word "parent" chunk they came from (enough context for the LLM).
CHILD_WORDS = 100

# ---------------------------------------------------------------------------
# Step 3: retrieval (retrievers.py, bm25.py)
# ---------------------------------------------------------------------------
EMBED_MODEL = "BAAI/bge-base-en-v1.5"       # the embedder the live RAG uses
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
M3_MODEL = "BAAI/bge-m3"                    # bigger (568M), multilingual, 8k context, no prefix
RERANK_MODEL = "BAAI/bge-reranker-v2-m3"    # cross-encoder: reads question + chunk TOGETHER
RERANK_CANDIDATES = 30                      # rerank the top 30 of the first-stage retriever
RERANK_MAX_TOKENS = 512                     # question + chunk, truncated to this
EMBED_BATCH_SIZE = 32

# BM25: the classic keyword-search formula. k1 = how fast repeated words stop
# adding score, b = how much long chunks are penalized. These are the textbook
# defaults; we do NOT tune them on the test questions.
BM25_K1 = 1.5
BM25_B = 0.75

# Reciprocal Rank Fusion: score = sum over rankings of 1 / (RRF_K + rank).
# 60 is the value from the original paper (Cormack et al., 2009); not tuned.
RRF_K = 60

# ---------------------------------------------------------------------------
# Step 4: scoring (metrics.py, run_benchmark.py)
# ---------------------------------------------------------------------------
KS = [1, 3, 5, 10, 20]   # Recall@k is reported for each k
MAIN_K = 5               # the live RAG puts 5 chunks in the prompt
# Recall at a fixed WORD BUDGET: how often is the evidence inside the first
# N retrieved words? Bigger chunks (or small-to-big parents) contain more text,
# so plain Recall@k favours them; the budget makes the comparison fair.
WORD_BUDGET = CHUNK_WORDS * MAIN_K
BOOTSTRAP_SAMPLES = 10_000   # for 95% confidence intervals
SEED = 0

# ---------------------------------------------------------------------------
# The configurations. "ladder" rows add ONE change each, in order; the
# others are side experiments. Each config = how to chunk + how to retrieve.
#   chunker:   raw_fixed | clean_fixed | section | section_header | small_to_big
#   retriever: dense | m3 | bm25 | hybrid | hybrid_m3, optionally + "+rerank"
# ---------------------------------------------------------------------------
CONFIGS = [
    # name                     chunker           retriever          ladder
    ("0 current system",       "raw_fixed",      "dense",           True),
    ("1 + clean parsing",      "clean_fixed",    "dense",           True),
    ("2 + section-aware",      "section",        "dense",           True),
    ("3 + context header",     "section_header", "dense",           True),
    ("4 + BM25 hybrid (RRF)",  "section_header", "hybrid",          True),
    ("5 + reranker",           "section_header", "hybrid+rerank",   True),
    # side experiments
    ("BM25 only",              "section_header", "bm25",            False),
    ("dense + reranker",       "section_header", "dense+rerank",    False),
    ("BGE-M3 dense",           "section_header", "m3",              False),
    ("BGE-M3 hybrid + rerank", "section_header", "hybrid_m3+rerank", False),
    ("small-to-big, dense",    "small_to_big",   "dense",           False),
    ("small-to-big, hybrid + rerank", "small_to_big", "hybrid+rerank", False),
    ("raw text, hybrid + rerank", "raw_fixed",   "hybrid+rerank",   False),
]
