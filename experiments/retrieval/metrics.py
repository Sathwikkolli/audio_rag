"""
metrics.py  -  STEP 4 of the retrieval benchmark: how good is a ranking?

A retrieved chunk is a HIT for a question when it contains the question's
evidence span (compared after normalize(): lowercase letters and digits only).
This makes the gold labels independent of how the text was chunked.

Per question we keep two numbers:
    rank       position of the first hit in the ranking (1 = top), 0 = not in the top MAX_RANK
    in_budget  True if a hit lies fully inside the first WORD_BUDGET retrieved words

From those, over all questions:
    Recall@k       share of questions with a hit in the top k
    MRR@10         mean of 1/rank (0 if no hit in the top 10): rewards hits at rank 1
    Recall@budget  share of questions with the evidence inside the word budget

And two statistics, because 107 questions is not many (one question = ~1 point):
    bootstrap_ci   95% interval for a recall: resample the questions 10,000 times
    mcnemar_p      are two configs really different? Exact test on the questions
                   where exactly ONE of them hits (the others carry no information).
"""

import math
import random

import settings
from check_questions import normalize  # the same normalization the gold-label check used

MAX_RANK = max(settings.KS)


def evaluate(units: list[dict], paper: str, evidence: str) -> tuple[int, bool]:
    """(rank of first hit or 0, hit inside the word budget) for one ranked list of chunks."""
    ev = normalize(evidence)
    rank = 0
    for i, unit in enumerate(units[:MAX_RANK], start=1):
        if unit["paper"] == paper and ev in normalize(unit["text"]):
            rank = i
            break

    # Word budget: read chunks in order; the last one is cut at the budget.
    in_budget, left = False, settings.WORD_BUDGET
    for unit in units:
        if left <= 0:
            break
        words = unit["text"].split()[:left]
        left -= len(words)
        if unit["paper"] == paper and ev in normalize(" ".join(words)):
            in_budget = True
            break
    return rank, in_budget


def recall_at(ranks: list[int], k: int) -> float:
    return sum(1 for r in ranks if 0 < r <= k) / len(ranks)


def mrr(ranks: list[int], k: int = 10) -> float:
    return sum(1 / r for r in ranks if 0 < r <= k) / len(ranks)


def bootstrap_ci(hits: list[bool], samples: int = settings.BOOTSTRAP_SAMPLES,
                 seed: int = settings.SEED) -> tuple[float, float]:
    """95% confidence interval of the hit rate by resampling questions with replacement."""
    rng = random.Random(seed)
    n = len(hits)
    means = sorted(sum(rng.choices(hits, k=n)) / n for _ in range(samples))
    return means[int(0.025 * samples)], means[int(0.975 * samples) - 1]


def mcnemar_p(a: list[bool], b: list[bool]) -> tuple[int, int, float]:
    """Exact two-sided McNemar test for two configs scored on the SAME questions.

    gained = questions only b hits, lost = questions only a hits.
    If a and b were equally good, each of those n = gained + lost questions
    would be a coin flip, so p = chance of a split at least this lopsided.
    """
    gained = sum(1 for x, y in zip(a, b) if y and not x)
    lost = sum(1 for x, y in zip(a, b) if x and not y)
    n = gained + lost
    if n == 0:
        return gained, lost, 1.0
    tail = sum(math.comb(n, i) for i in range(min(gained, lost) + 1)) / 2 ** n
    return gained, lost, min(1.0, 2 * tail)
