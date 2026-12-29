"""
run_eval.py  -  end-to-end eval of the LIVE RAG: retrieval + generation + citations.

The retrieval benchmark asked "is the evidence in the top 5 chunks?". This eval
asks what a user cares about, with the full system (hybrid_search.py + generator.py):

  answerable questions (the benchmark's 107, each with a verbatim evidence span)
    cited evidence   the answer cites [paper p.N], and an excerpt with that label
                     contains the evidence span                  <- success
    retrieval miss   the evidence was not in the 5 excerpts at all
    false refusal    the evidence WAS retrieved, but the model said
                     "I couldn't find that in the provided papers."
    uncited          the evidence was retrieved and the model answered, but it
                     did not cite the excerpt that holds the evidence

  unanswerable questions (unanswerable.json: on-topic, answer not in the corpus)
    refused          the model gave the refusal sentence            <- success
    answered         it produced an answer anyway

Plus, for every answer: citations to a label that was never retrieved
(invented citations), and tokens used.

No LLM judge: "cites an excerpt containing the evidence" is checked mechanically,
the same normalized substring test as the benchmark. It shows the answer is
grounded in the right text; it does not prove every sentence of it is correct.

Run (loads BGE, calls Groq; ~2k tokens per question):
    sbatch experiments/end_to_end/run_greatlakes.sbatch     # or: python run_eval.py
    python run_eval.py --report                             # tables from the cache only

Answers are cached in work/answers.json after every question, so a run stopped by
Groq's daily token limit resumes where it stopped.
"""

import csv
import json
import re
import sys
import time

import eval_settings as S

sys.path.insert(0, str(S.REPO_DIR))
from audio_rag import config  # noqa: E402

sys.path.append(str(config.RETRIEVAL_EXPERIMENT_DIR))
from check_questions import normalize  # noqa: E402  (the benchmark's evidence matching)

CITATION_RE = re.compile(r"([a-z][a-z0-9_]*)\s+p\.?\s*(\d+)")


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------
def load_questions() -> list[dict]:
    gold = json.loads(S.GOLD_QUESTIONS_FILE.read_text(encoding="utf-8"))
    unanswerable = json.loads(S.UNANSWERABLE_FILE.read_text(encoding="utf-8"))
    for q in unanswerable:
        q["style"] = "unanswerable"
    questions = gold + unanswerable
    return sorted(questions, key=lambda q: S.STYLE_ORDER.index(q["style"]))   # stable sort


def check_unanswerable(questions: list[dict]) -> None:
    """Every unanswerable question lists terms that must NOT occur in the corpus."""
    corpus = " ".join(b["text"] for b in json.loads(S.BLOCKS_FILE.read_text(encoding="utf-8"))).lower()
    for q in questions:
        for term in q.get("absent_terms", []):
            if term in corpus:
                sys.exit(f"{q['id']}: '{term}' occurs in the corpus, so it may be answerable. Fix unanswerable.json.")


def current_setup(collection) -> dict:
    """The live settings this eval measures; stored with the answers."""
    return {"llm": config.LLM_MODEL, "reasoning_effort": config.LLM_REASONING_EFFORT,
            "temperature": config.LLM_TEMPERATURE, "top_k": config.TOP_K,
            "retrieval": "hybrid (BGE + BM25, RRF)" + (
                f" + {config.RERANK_MODEL} top {config.RERANK_CANDIDATES}" if config.USE_RERANKER else ""),
            "index_chunks": collection.count()}


# ---------------------------------------------------------------------------
# Asking (models + API)
# ---------------------------------------------------------------------------
def ask_all(questions: list[dict]) -> None:
    from groq import RateLimitError

    from audio_rag.rag import generator
    from audio_rag.rag import store
    from audio_rag.rag.hybrid_search import HybridSearcher

    if not config.GROQ_API_KEY:
        sys.exit("GROQ_API_KEY is not set (put it in the repo's .env file).")
    collection = store.load_index()
    searcher = HybridSearcher(collection)
    setup = current_setup(collection)

    cache = load_cache()
    if cache["answers"] and cache["setup"] != setup:
        sys.exit(f"{S.ANSWERS_FILE} was made with a different setup:\n  {cache['setup']}\nnow:\n  {setup}\n"
                 "Delete it (or move it away) to start a new run; mixing setups would make the numbers meaningless.")
    cache["setup"] = setup

    todo = [q for q in questions if q["id"] not in cache["answers"]]
    print(f"{len(questions)} questions, {len(cache['answers'])} cached, asking {len(todo)}", flush=True)
    for n, q in enumerate(todo, start=1):
        start = time.time()
        chunks = searcher.search(q["question"])
        search_s = time.time() - start

        for attempt in range(5):
            try:
                response = generator.complete(q["question"], chunks)
                break
            except RateLimitError as error:
                retry_after = error.response.headers.get("retry-after")
                wait = float(retry_after) if retry_after else 15 * (attempt + 1)
                if wait > S.MAX_WAIT_SECONDS:
                    save_cache(cache)
                    sys.exit(f"\nRate limit needs a {wait / 60:.0f}-minute wait, so stopping here "
                             f"({len(cache['answers'])}/{len(questions)} done).\nGroq says: {error.message}\n"
                             "Answers are cached: run this again later to resume.")
                print(f"    rate limited, waiting {wait:.0f}s", flush=True)
                time.sleep(wait + 1)
        else:
            save_cache(cache)
            sys.exit("Still rate limited after several retries; run again later.")

        evidence = normalize(q["evidence"]) if q.get("evidence") else None
        cache["answers"][q["id"]] = {
            "answer": response.choices[0].message.content or "",
            "retrieved": [{"id": c["id"], "paper": c["paper"], "page": c["page"],
                           "has_evidence": bool(evidence) and c["paper"] == q["paper"]
                           and evidence in normalize(c["text"])} for c in chunks],
            "search_seconds": round(search_s, 3),
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
        }
        save_cache(cache)   # after EVERY question, so nothing is lost
        print(f"  [{n}/{len(todo)}] {q['id']}: {outcome(q, cache['answers'][q['id']])['outcome']}", flush=True)
        time.sleep(S.PAUSE_SECONDS)


def load_cache() -> dict:
    if S.ANSWERS_FILE.exists():
        return json.loads(S.ANSWERS_FILE.read_text(encoding="utf-8"))
    return {"setup": None, "answers": {}}


def save_cache(cache: dict) -> None:
    S.WORK_DIR.mkdir(parents=True, exist_ok=True)
    S.ANSWERS_FILE.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Scoring (no models, no API)
# ---------------------------------------------------------------------------
def citations(answer: str) -> set[tuple[str, int]]:
    """All (paper, page) pairs cited in brackets: [audioseal p.4], [a p.1; b p.2].

    gpt-oss often writes citations in CJK lenticular brackets, 【audioseal p.4】,
    even though the prompt shows square ones, so both are accepted.
    """
    cited = set()
    for inside in re.findall(r"[\[\u3010]([^\]\u3011]+)[\]\u3011]", answer):
        for paper, page in CITATION_RE.findall(inside.lower()):
            cited.add((paper, int(page)))
    return cited


def outcome(q: dict, a: dict) -> dict:
    text = a["answer"].lower().replace("\u2019", "'")
    cited = citations(a["answer"])
    labels = {(r["paper"], r["page"]) for r in a["retrieved"]}
    refused = S.REFUSAL in text and not cited   # refusal + citations = a partial answer
    result = {"refused": refused, "n_cites": len(cited), "invented_cites": len(cited - labels)}

    if q["style"] == "unanswerable":
        result["outcome"] = "refused" if S.REFUSAL in text else "answered"
        return result
    ranks = [i for i, r in enumerate(a["retrieved"], start=1) if r["has_evidence"]]
    result["retrieved_rank"] = ranks[0] if ranks else 0
    cites_evidence = any(r["has_evidence"] and (r["paper"], r["page"]) in cited for r in a["retrieved"])
    if cites_evidence:
        result["outcome"] = "cited evidence"
    elif not ranks:
        result["outcome"] = "retrieval miss"
    elif refused:
        result["outcome"] = "false refusal"
    else:
        result["outcome"] = "uncited"
    return result


def report(questions: list[dict]) -> None:
    cache = load_cache()
    done = [q for q in questions if q["id"] in cache["answers"]]
    if not done:
        sys.exit("No answers cached yet: run without --report first.")
    rows = []
    for q in done:
        a = cache["answers"][q["id"]]
        rows.append({"id": q["id"], "style": q["style"], "type": q.get("type", ""),
                     **outcome(q, a), "search_seconds": a["search_seconds"],
                     "prompt_tokens": a["prompt_tokens"], "completion_tokens": a["completion_tokens"]})

    def pct(n, d):
        return f"{n}/{d} ({100 * n / d:.0f}%)" if d else "-"

    lines = ["# End-to-end eval of the live RAG", "",
             f"Setup: `{json.dumps(cache['setup'])}`", "",
             f"Answered so far: {len(done)}/{len(questions)} questions.", "",
             "## Answerable questions", "",
             "| style | n | cited evidence | retrieval miss | false refusal | uncited | evidence retrieved (R@5) |",
             "|---|---|---|---|---|---|---|"]
    answerable = [r for r in rows if r["style"] != "unanswerable"]
    for style, group in [("paraphrase", [r for r in answerable if r["style"] == "paraphrase"]),
                         ("keyword", [r for r in answerable if r["style"] == "keyword"]),
                         ("all", answerable)]:
        n = len(group)
        count = {o: sum(r["outcome"] == o for r in group)
                 for o in ["cited evidence", "retrieval miss", "false refusal", "uncited"]}
        retrieved = sum(r["retrieved_rank"] > 0 for r in group)
        lines.append(f"| {style} | {n} | {pct(count['cited evidence'], n)} | {pct(count['retrieval miss'], n)} | "
                     f"{pct(count['false refusal'], n)} | {pct(count['uncited'], n)} | {pct(retrieved, n)} |")
    retrieved_rows = [r for r in answerable if r["retrieved_rank"] > 0]
    lines += ["", f"When the evidence was retrieved, the answer cited it in "
              f"{pct(sum(r['outcome'] == 'cited evidence' for r in retrieved_rows), len(retrieved_rows))} of cases.",
              "", "## Unanswerable questions", ""]
    un = [r for r in rows if r["style"] == "unanswerable"]
    lines.append(f"Refused correctly: {pct(sum(r['outcome'] == 'refused' for r in un), len(un))}. "
                 f"Answered anyway: {', '.join(r['id'] for r in un if r['outcome'] == 'answered') or 'none'}.")
    total_cites = sum(r["n_cites"] for r in rows)
    lines += ["", "## Citations and cost", "",
              f"- Citations parsed: {total_cites}; to a label that was never retrieved: "
              f"{sum(r['invented_cites'] for r in rows)}.",
              f"- Answers with no citation and no refusal: "
              f"{sum(1 for r in rows if r['n_cites'] == 0 and not r['refused'] and r['outcome'] != 'refused')}.",
              f"- Tokens per question: {sum(r['prompt_tokens'] for r in rows) / len(rows):.0f} prompt + "
              f"{sum(r['completion_tokens'] for r in rows) / len(rows):.0f} completion.",
              f"- Retrieval time per question (median): "
              f"{sorted(r['search_seconds'] for r in rows)[len(rows) // 2]:.2f} s.",
              "", "Failures by id: " + "; ".join(
                  f"{o}: {', '.join(r['id'] for r in answerable if r['outcome'] == o) or '-'}"
                  for o in ["retrieval miss", "false refusal", "uncited"])]
    md = "\n".join(lines) + "\n"

    S.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (S.RESULTS_DIR / "summary.md").write_text(md, encoding="utf-8")
    with open(S.RESULTS_DIR / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "style", "type", "outcome", "retrieved_rank", "refused",
                                               "n_cites", "invented_cites", "search_seconds",
                                               "prompt_tokens", "completion_tokens"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(md + f"wrote {S.RESULTS_DIR}/summary.md and per_question.csv")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    questions = load_questions()
    check_unanswerable(questions)
    if "--report" not in sys.argv:
        ask_all(questions)
    report(questions)


if __name__ == "__main__":
    main()
