"""
eval_settings.py  -  every setting for the end-to-end eval in one place.

(Not called settings.py: the retrieval experiment's modules, which the live RAG
imports, already use a module named "settings", and two would collide.)

The eval asks: when the WHOLE live RAG answers (hybrid_search.py -> generator.py),
  1. does the answer cite an excerpt that really contains the evidence?
  2. does it refuse when the papers do not contain the answer?
The retrieval and LLM settings are NOT here: the eval runs the live system
exactly as config.py sets it, and records that setup next to the answers.
"""

from pathlib import Path

EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_DIR = EXPERIMENT_DIR.parent.parent

# The 107 gold questions of the retrieval benchmark (evidence spans) ...
GOLD_QUESTIONS_FILE = REPO_DIR / "experiments" / "retrieval" / "questions.json"
# ... plus questions whose answer is NOT in the papers (each lists terms the
# corpus never contains, checked at start-up).
UNANSWERABLE_FILE = EXPERIMENT_DIR / "unanswerable.json"
BLOCKS_FILE = REPO_DIR / "experiments" / "retrieval" / "work" / "blocks.json"

WORK_DIR = EXPERIMENT_DIR / "work"            # answers contain paper text: not committed
ANSWERS_FILE = WORK_DIR / "answers.json"      # cache: re-running resumes, never re-asks
RESULTS_DIR = EXPERIMENT_DIR / "results"      # scores only: committed

# Order of asking. Groq's free tier allows 100 requests per day for gpt-oss-120b
# (a rolling window: one request frees up every ~14.4 min), so 117 questions take
# two days and the most important groups go first. Tokens (~1.8k per question)
# are not the binding limit.
STYLE_ORDER = ["paraphrase", "unanswerable", "keyword"]

# The refusal sentence the system prompt (generator.py) asks for, lowercased,
# with a straight apostrophe.
REFUSAL = "couldn't find that in the provided papers"

# Rate limits: wait if Groq asks for a short pause, stop (and resume later) if long.
MAX_WAIT_SECONDS = 120
PAUSE_SECONDS = 1.0
