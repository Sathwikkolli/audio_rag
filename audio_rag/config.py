"""
config.py  -  every setting for the RAG in ONE place.

Why a config file?
    Every other file imports its settings from here. When you want to experiment
    (bigger chunks? more retrieved chunks? a different LLM?), you change ONE
    number here instead of hunting through the code.

Nothing in this file *does* anything. It only defines values.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# API keys
# ---------------------------------------------------------------------------
# load_dotenv() reads the .env file in the repo folder and puts its lines
# (GROQ_API_KEY=...) into os.environ.
# If a key is already set in your system environment, that value is kept.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# (No embedding key any more: the BGE embedding model runs on your own PC.)

# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------
# This file is audio-rag/audio_rag/config.py, so two folders up is the repo folder (audio-rag/).
# Building paths from it means the scripts work no matter where you run them from.
PROJECT_DIR = Path(__file__).resolve().parent.parent
PAPERS_DIR = PROJECT_DIR / "papers"   # input:  your PDF research papers
INDEX_DIR = PROJECT_DIR / "index"     # output: what build_index.py saves

VECTORS_FILE = INDEX_DIR / "vectors.npy"  # one row of numbers per chunk
CHUNKS_FILE = INDEX_DIR / "chunks.json"   # the chunk text + paper name + page
# ^ index/ is only used by the old numpy store (store_numpy.py), kept for comparison.

# Chroma vector database (store.py): everything lives in this one folder.
CHROMA_DIR = PROJECT_DIR / "chroma_db"
COLLECTION_NAME = "audio_papers"   # like a table name inside the database

# Where Hugging Face stores downloaded models. The default is on C:, which is
# nearly full on this PC, so we point it at D:. This MUST be set before
# sentence_transformers is imported - embedder.py imports config first.
if os.name == "nt" and Path("D:/").exists():  # only on the Windows dev laptop
    os.environ.setdefault("HF_HOME", r"D:\hf_cache")

# ---------------------------------------------------------------------------
# Step 2: CHUNK
# ---------------------------------------------------------------------------
# A chunk is the unit we search over and hand to the LLM.
#   Too big   -> each chunk mixes several topics, so the search gets fuzzy,
#                and fewer chunks fit in the prompt.
#   Too small -> a chunk loses its context ("it improves robustness" - what is "it"?).
#
# The EMBEDDING MODEL also sets a hard limit: BGE reads at most 512 tokens and
# silently IGNORES the rest. Paper text is ~1.5-2 tokens per word, so
# 250 words (~400-500 tokens) keeps nearly every chunk inside the limit.
CHUNK_SIZE_WORDS = 250

# The overlap repeats the last N words of one chunk at the start of the next,
# so an idea that sits on a chunk boundary still appears whole in one chunk.
CHUNK_OVERLAP_WORDS = 50

# ---------------------------------------------------------------------------
# Steps 3 & 5: EMBED  (BGE, running locally)
# ---------------------------------------------------------------------------
# BAAI/bge-base-en-v1.5: an open-source embedding model (768 numbers per vector).
# It is downloaded once (~440 MB) from Hugging Face, then runs on your CPU.
# IMPORTANT: chunks and questions MUST be embedded with the same model,
# otherwise their vectors live in different "spaces" and can't be compared.
EMBED_MODEL = "BAAI/bge-base-en-v1.5"

# BGE was trained to put this instruction in front of a search QUESTION
# (not in front of the chunks). It plays the same role as Voyage's
# input_type="query": it tells the model "this is a question looking for answers".
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# How many chunks the model processes at once on the CPU. Only affects speed
# and memory, never the result.
EMBED_BATCH_SIZE = 32

# ---------------------------------------------------------------------------
# Steps 1-2 (v2): clean blocks + section-aware chunks with a context header
# ---------------------------------------------------------------------------
# The retrieval benchmark (experiments/retrieval/) measured which changes help.
# The live RAG reuses that experiment's code, so what runs here is exactly
# what was measured:
#   preprocess.py  PDF -> clean, labelled blocks (no running headers, axis
#                  labels or reference lists; sections and tables kept)
#   chunkers.py    section-aware chunks that end at sentence ends, each with a
#                  "Paper: <title> | Section: <section>" header for the retriever
RETRIEVAL_EXPERIMENT_DIR = PROJECT_DIR / "experiments" / "retrieval"
BLOCKS_FILE = RETRIEVAL_EXPERIMENT_DIR / "work" / "blocks.json"   # made by preprocess.py

# ---------------------------------------------------------------------------
# Step 6: RETRIEVE  (hybrid search, hybrid_search.py)
# ---------------------------------------------------------------------------
# How many chunks to put into the prompt.
# More = more context for the LLM, but also more noise and a longer prompt.
TOP_K = 5

# Hybrid search = dense (BGE, meaning) + BM25 (exact words), merged with
# Reciprocal Rank Fusion. Each search contributes its top HYBRID_DEPTH chunks;
# deeper ranks add almost nothing to the fused score (1 / (60 + rank)).
HYBRID_DEPTH = 100
RRF_K = 60            # from the RRF paper; not tuned
BM25_K1 = 1.5         # textbook BM25 defaults; not tuned
BM25_B = 0.75

# Optional last step: a cross-encoder reads (question, chunk) together and
# re-orders the top RERANK_CANDIDATES. It runs one model pass per candidate,
# so on a CPU it is slow. Measured (experiments/retrieval/results/rerank_cost.md,
# 107 questions, 4 CPU threads):
#
#     reranker                      Recall@5   seconds per question (CPU)
#     none (hybrid only)             0.841      ~0
#     bge-reranker-base, top 10      0.879      2.8     <- the setting below
#     bge-reranker-base, top 30      0.916      9.4
#     bge-reranker-v2-m3, top 30     0.944     30.4     <- best; ~1 s on a GPU
#
# Off by default: a chat that waits 30 s per question is not worth +10 points
# on a laptop. On a GPU, switch on and use v2-m3 with 30 candidates.
USE_RERANKER = False
RERANK_MODEL = "BAAI/bge-reranker-base"
RERANK_CANDIDATES = 10
RERANK_MAX_TOKENS = 512

# ---------------------------------------------------------------------------
# Step 8: GENERATE  (Groq)
# ---------------------------------------------------------------------------
# An open-weight model served by Groq. Other options on your account:
#   "openai/gpt-oss-20b" (faster, smaller), "qwen/qwen3.8-27b"
LLM_MODEL = "openai/gpt-oss-120b"

# 0 = deterministic, sticks closely to the given text (what we want for RAG).
# Higher values make answers more "creative", which here means less faithful.
LLM_TEMPERATURE = 0.0

# gpt-oss is a "reasoning" model: it thinks before answering. "low" is enough
# for reading 5 chunks and answering; "medium"/"high" are slower.
LLM_REASONING_EFFORT = "low"

# ---------------------------------------------------------------------------
# The research agent  (agent.py, tools.py, prompts.py, chat.py)
# ---------------------------------------------------------------------------
# The agent uses Claude, not the Groq model above (ask.py and the end-to-end
# eval still use Groq). The key is ANTHROPIC_API_KEY in .env; the anthropic
# library reads it by itself.
AGENT_MODEL = "claude-haiku-5-5"

# How much the model thinks before it answers: low | medium | high | xhigh | max.
# (Claude Haiku 5.5 does not accept a temperature; effort is the knob instead.)
AGENT_EFFORT = "medium"

# Upper limit for ONE reply, thinking included.
AGENT_MAX_TOKENS = 16_000

# How many times per question the agent may ask for tools. On the last round it
# must answer with what it has, so a confused agent cannot spend money forever.
AGENT_MAX_STEPS = 10

# Web search and reading (web.py): results per search, and how much of a page is
# read. 15,000 words covers a long paper; more would make every next step cost more.
WEB_RESULTS = 6
WEB_PAGE_WORDS = 15_000

# US dollars per 1 million tokens, used only to show what each answer cost.
# Checked 2026-12-28: https://platform.claude.com/docs/en/about-claude/pricing
#   cache_write / cache_read: the conversation so far is cached between calls,
#   so repeated text (e.g. a paper already read) is about 10x cheaper to resend.
#   Haiku has a second, 5x higher price list for prompts over 100k tokens.
AGENT_PRICES = {
    "claude-haiku-5-5":  {"input": 0.10, "output": 0.50, "cache_write": 0.125, "cache_read": 0.01},
    "claude-sonnet-5-6": {"input": 2.00, "output": 10.0, "cache_write": 2.50, "cache_read": 0.10},
}
LONG_PROMPT_TOKENS = 100_000
LONG_PROMPT_PRICES = {
    "claude-haiku-5-5":  {"input": 0.50, "output": 2.50, "cache_write": 0.625, "cache_read": 0.05},
}

# Attached PDFs (uploads.py): up to this many words in total, about two papers, they are
# read in full; above it they are searched. A first guess until plan step 2 measures it.
UPLOAD_READ_WORDS = 30_000

# Saved chats (chats.py): one folder per chat.
CHATS_DIR = PROJECT_DIR / "chats"

# The web page (app.py): http://localhost:7860
APP_PORT = 7860
