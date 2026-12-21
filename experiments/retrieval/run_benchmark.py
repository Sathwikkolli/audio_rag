"""
run_benchmark.py  -  run every config in settings.CONFIGS on every gold question.

    chunks (chunkers.py) -> ranking (retrievers.py) -> hit? (metrics.py) -> tables + plot

Run:
    python run_benchmark.py              # the 21-paper corpus      -> results/
    python run_benchmark.py --haystack   # + 60 distractor papers   -> results/haystack/

Needs work/blocks.json (preprocess.py) and the papers; --haystack also needs
work/distractor_blocks.json (preprocess.py --distractors). Embedding the chunks with
two models and reranking 107 x 30 pairs per rerank config takes minutes on a GPU,
much longer on a CPU. On Great Lakes:
    sbatch experiments/retrieval/run_greatlakes.sbatch [--haystack]

Writes (all committed: they contain scores, not paper text):
    results/summary.md        the tables, also printed to the log
    results/per_question.csv  rank of the first hit for every question x config
    results/recall_at_5.png   the ladder chart for the README
"""

import csv
import json
import sys
import time

import settings
import chunkers
import metrics
from retrievers import Retriever


def load_questions() -> list[dict]:
    return json.loads(settings.QUESTIONS_FILE.read_text(encoding="utf-8"))


def to_units(order: list[int], chunks: list[dict], parents: dict | None) -> list[dict]:
    """Ranked chunk positions -> ranked chunks the LLM would read.

    For small-to-big, a child is replaced by its parent and each parent is
    kept once (the first time one of its children appears).
    """
    if parents is None:
        return [chunks[i] for i in order[:metrics.MAX_RANK * 2]]
    units, seen = [], set()
    for i in order:
        pid = chunks[i]["parent_id"]
        if pid not in seen:
            seen.add(pid)
            units.append(parents[pid])
            if len(units) == metrics.MAX_RANK:
                break
    return units


def run(haystack: bool = False) -> tuple[list[dict], dict]:
    blocks = json.loads(settings.BLOCKS_FILE.read_text(encoding="utf-8"))
    if haystack:   # same questions, 4x more same-topic text to search through
        blocks += json.loads(settings.DISTRACTOR_BLOCKS_FILE.read_text(encoding="utf-8"))
    questions = load_questions()
    texts = [q["question"] for q in questions]

    chunk_sets = {}
    for _, chunker, _, _ in settings.CONFIGS:
        if chunker not in chunk_sets:
            chunk_sets[chunker] = chunkers.build(chunker, blocks, haystack)
            words = [len(c["text"].split()) for c in chunk_sets[chunker]]
            print(f"chunker {chunker:<15} {len(words):>5} chunks, "
                  f"{sum(words) / len(words):.0f} words on average", flush=True)
    parents = {c["id"]: c for c in chunk_sets.get("section_header") or chunkers.build("section_header", blocks, haystack)}

    results = {}   # config name -> {"rank": [...], "budget": [...], "ms": float}
    for name, chunker, retriever_name, _ in settings.CONFIGS:
        start = time.time()
        chunks = chunk_sets[chunker]
        retriever = Retriever(retriever_name, chunks, texts)
        build_s = time.time() - start

        ranks, budget, query_s = [], [], 0.0
        for q in questions:
            t = time.time()
            order = retriever.ranking(q["question"])
            query_s += time.time() - t
            units = to_units(order, chunks, parents if chunker == "small_to_big" else None)
            rank, in_budget = metrics.evaluate(units, q["paper"], q["evidence"])
            ranks.append(rank)
            budget.append(in_budget)
        results[name] = {"rank": ranks, "budget": budget, "ms": 1000 * query_s / len(questions)}
        print(f"{name:<32} R@5 {metrics.recall_at(ranks, 5):.3f}  "
              f"(index {build_s:.0f}s, {results[name]['ms']:.0f} ms/query)", flush=True)
    return questions, results


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------
def subset(results: dict, questions: list[dict], keep) -> dict:
    idx = [i for i, q in enumerate(questions) if keep(q)]
    return {n: {"rank": [r["rank"][i] for i in idx], "budget": [r["budget"][i] for i in idx]}
            for n, r in results.items()}


def summary_md(questions: list[dict], results: dict) -> str:
    out = [f"Questions: {len(questions)} "
           f"({sum(q['style'] == 'paraphrase' for q in questions)} paraphrase, "
           f"{sum(q['style'] == 'keyword' for q in questions)} keyword). "
           f"Word budget: {settings.WORD_BUDGET} words. 95% CIs: bootstrap over questions.\n"]

    # Table 1: everything, all questions
    out.append("### All questions\n")
    out.append("| config | R@1 | R@5 | R@5 95% CI | R@10 | R@20 | MRR@10 | R@budget | ms/query |")
    out.append("|---|---|---|---|---|---|---|---|---|")
    for name, chunker, retr, ladder in settings.CONFIGS:
        r = results[name]["rank"]
        lo, hi = metrics.bootstrap_ci([0 < x <= 5 for x in r])
        b = results[name]["budget"]
        label = name if ladder else f"*{name}*"
        out.append(f"| {label} | {metrics.recall_at(r, 1):.3f} | **{metrics.recall_at(r, 5):.3f}** | "
                   f"{lo:.2f}-{hi:.2f} | {metrics.recall_at(r, 10):.3f} | {metrics.recall_at(r, 20):.3f} | "
                   f"{metrics.mrr(r):.3f} | {sum(b) / len(b):.3f} | {results[name]['ms']:.0f} |")
    out.append("\n*Italic* = side experiment (not a ladder step).\n")

    # Table 2: by style
    out.append("### Recall@5 by question style\n")
    out.append("| config | paraphrase | keyword |")
    out.append("|---|---|---|")
    by_style = {s: subset(results, questions, lambda q, s=s: q["style"] == s) for s in settings.QUESTION_STYLES}
    for name, *_ in settings.CONFIGS:
        cells = [f"{metrics.recall_at(by_style[s][name]['rank'], 5):.3f}" for s in settings.QUESTION_STYLES]
        out.append(f"| {name} | " + " | ".join(cells) + " |")

    # Table 3: by type
    types = [t for t in settings.QUESTION_TYPES if any(q["type"] == t for q in questions)]
    out.append("\n### Recall@5 by question type\n")
    out.append("| config | " + " | ".join(f"{t} (n={sum(q['type'] == t for q in questions)})" for t in types) + " |")
    out.append("|---|" + "---|" * len(types))
    by_type = {t: subset(results, questions, lambda q, t=t: q["type"] == t) for t in types}
    for name, *_ in settings.CONFIGS:
        out.append(f"| {name} | " + " | ".join(
            f"{metrics.recall_at(by_type[t][name]['rank'], 5):.2f}" for t in types) + " |")

    # Table 4: is each ladder step a real improvement? (paired, same questions)
    out.append("\n### Ladder steps: paired test on Recall@5\n")
    out.append("| step | R@5 before -> after | questions gained | lost | McNemar p |")
    out.append("|---|---|---|---|---|")
    ladder = [n for n, *_, is_ladder in settings.CONFIGS if is_ladder]
    for before, after in zip(ladder, ladder[1:]):
        a = [0 < x <= 5 for x in results[before]["rank"]]
        b = [0 < x <= 5 for x in results[after]["rank"]]
        gained, lost, p = metrics.mcnemar_p(a, b)
        out.append(f"| {after} | {sum(a) / len(a):.3f} -> {sum(b) / len(b):.3f} | {gained} | {lost} | {p:.3f} |")
    first, last = ladder[0], ladder[-1]
    a = [0 < x <= 5 for x in results[first]["rank"]]
    b = [0 < x <= 5 for x in results[last]["rank"]]
    gained, lost, p = metrics.mcnemar_p(a, b)
    out.append(f"| **whole ladder** ({first} -> {last}) | {sum(a) / len(a):.3f} -> {sum(b) / len(b):.3f} "
               f"| {gained} | {lost} | {p:.4f} |")
    return "\n".join(out) + "\n"


def write_per_question(questions: list[dict], results: dict) -> None:
    with open(settings.RESULTS_DIR / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "paper", "style", "type"] + [n for n, *_ in settings.CONFIGS])
        for i, q in enumerate(questions):
            w.writerow([q["id"], q["paper"], q["style"], q["type"]] + [results[n]["rank"][i] for n, *_ in settings.CONFIGS])


def plot(questions: list[dict], results: dict, corpus: str) -> None:
    """Recall@5 with 95% CIs, one panel per question style, ladder vs side configs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    LADDER, SIDE = "#257de0", "#f47230"          # categorical slots 1 and 2 (validated pair)
    TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    names = [n for n, *_ in settings.CONFIGS][::-1]   # first config at the top
    is_ladder = {n: lad for n, *_, lad in settings.CONFIGS}

    fig, axes = plt.subplots(1, 2, figsize=(11, 0.42 * len(names) + 1.6), sharey=True)
    for ax, style in zip(axes, settings.QUESTION_STYLES):
        sub = subset(results, questions, lambda q: q["style"] == style)
        n_q = sum(q["style"] == style for q in questions)
        for y, name in enumerate(names):
            hits = [0 < x <= 5 for x in sub[name]["rank"]]
            value = sum(hits) / len(hits)
            lo, hi = metrics.bootstrap_ci(hits)
            ax.barh(y, value, height=0.62, color=LADDER if is_ladder[name] else SIDE, edgecolor="white", linewidth=2)
            ax.errorbar(value, y, xerr=[[value - lo], [hi - value]], fmt="none", ecolor=MUTED, elinewidth=1, capsize=2)
            ax.text(hi + 0.015, y, f"{value:.2f}", va="center", fontsize=8.5, color=TEXT)
        ax.set_title(f"{style} questions (n={n_q})", fontsize=10.5, color=TEXT, loc="left")
        ax.set_xlim(0, 1.08)
        ax.set_xlabel("Recall@5 (95% bootstrap CI)", fontsize=9, color=MUTED)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=0)
    axes[0].set_yticks(range(len(names)), names, color=TEXT)
    fig.legend(handles=[Patch(color=LADDER, label="ladder step (adds one change)"),
                        Patch(color=SIDE, label="side experiment")],
               loc="upper right", frameon=False, fontsize=9, ncol=2)
    fig.suptitle(f"Which RAG changes find the right passage? ({corpus})", x=0.01, ha="left", fontsize=12, color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(settings.RESULTS_DIR / "recall_at_5.png", dpi=160)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    haystack = "--haystack" in sys.argv
    if haystack:
        settings.RESULTS_DIR = settings.RESULTS_DIR / "haystack"
    questions, results = run(haystack)
    settings.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    md = summary_md(questions, results)
    (settings.RESULTS_DIR / "summary.md").write_text(md, encoding="utf-8")
    write_per_question(questions, results)
    plot(questions, results, "21 papers + 60 distractors" if haystack else "21 papers")
    print("\n" + md)
    print(f"wrote {settings.RESULTS_DIR}/summary.md, per_question.csv, recall_at_5.png")


if __name__ == "__main__":
    main()
