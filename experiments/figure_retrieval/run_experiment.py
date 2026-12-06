"""
run_experiment.py  -  STEP 3: compare the retrieval methods on the question set.

For every method and every question:
    1. embed all figures (the "gallery") and the question
    2. rank ALL figures by cosine similarity to the question
    3. find the rank of the correct figure (1 = best)

Metrics:
    Recall@k  share of questions whose correct figure is in the top k
    MRR       mean of 1/rank  (rank 1 -> 1.0, rank 2 -> 0.5, rank 10 -> 0.1)
Both are reported overall and per question type:
    semantic  asks what a figure is ABOUT (often overlaps the caption's wording)
    visual    asks about something you can SEE in the figure (legend entries,
              block names, plot shapes) that the caption mostly doesn't say

Outputs (committed to git, so results are visible on GitHub):
    results/results.md         summary tables
    results/results.json       all numbers
    results/per_question.csv   rank of the correct figure for every question x method
    results/recall_at_k.png    chart

Run:
    python run_experiment.py
    python run_experiment.py --methods caption_bge clip     # a subset
"""

import argparse
import csv
import json
import sys
import time

import numpy as np

import settings
from embedders import DEVICE, build_method


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_data():
    figures = json.loads(settings.MANIFEST_FILE.read_text(encoding="utf-8"))
    questions = json.loads(settings.QUESTIONS_FILE.read_text(encoding="utf-8"))
    descriptions = (json.loads(settings.DESCRIPTIONS_FILE.read_text(encoding="utf-8"))
                    if settings.DESCRIPTIONS_FILE.exists() else {})

    # Targets are written as "paper:Figure N" so they don't depend on page numbers.
    index_of = {f"{f['paper']}:{f['label']}": i for i, f in enumerate(figures)}
    usable = []
    for q in questions:
        target_idx = [index_of[t] for t in q["targets"] if t in index_of]
        if not target_idx:
            print(f"  ! skipping {q['id']}: target figure not extracted ({q['targets']})")
            continue
        usable.append({**q, "target_idx": target_idx})
    return figures, usable, descriptions


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def rank_of_target(scores: np.ndarray, target_idx: list[int]) -> int:
    """1-based rank of the BEST-ranked correct figure."""
    order = np.argsort(-scores)  # figure indices, best first
    positions = [int(np.where(order == t)[0][0]) + 1 for t in target_idx]
    return min(positions)


def summarize(ranks: list[int]) -> dict:
    ranks = np.array(ranks)
    out = {f"R@{k}": float(np.mean(ranks <= k)) for k in settings.K_VALUES}
    out["MRR"] = float(np.mean(1.0 / ranks))
    out["n"] = int(len(ranks))
    return out


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------
def write_reports(results: dict, per_question: list[dict], meta: dict) -> None:
    settings.RESULTS_DIR.mkdir(exist_ok=True)
    (settings.RESULTS_DIR / "results.json").write_text(
        json.dumps({"meta": meta, "results": results}, indent=1), encoding="utf-8")

    with open(settings.RESULTS_DIR / "per_question.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(per_question[0].keys()))
        writer.writeheader()
        writer.writerows(per_question)

    cols = [f"R@{k}" for k in settings.K_VALUES] + ["MRR"]
    lines = [
        "# Figure retrieval results",
        "",
        f"- Gallery: **{meta['num_figures']} figures** from {meta['num_papers']} papers",
        f"- Questions: **{meta['num_questions']}** ({meta['types']})",
        f"- Device: {meta['device']}  |  Date: {meta['date']}",
        "",
    ]
    for group in ["all", "semantic", "visual"]:
        lines += [f"## {group} questions", "",
                  "| method | " + " | ".join(cols) + " | embed time (s) |",
                  "|---" * (len(cols) + 2) + "|"]
        for method, r in results.items():
            if group in r["metrics"]:
                m = r["metrics"][group]
                lines.append(f"| {method} | " + " | ".join(f"{m[c]:.2f}" for c in cols)
                             + f" | {r['seconds']:.1f} |")
        lines.append("")
    (settings.RESULTS_DIR / "results.md").write_text("\n".join(lines), encoding="utf-8")

    try:  # the chart is optional
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        methods = list(results)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        for ax, group in zip(axes, ["semantic", "visual"]):
            width = 0.8 / len(methods)
            for i, method in enumerate(methods):
                m = results[method]["metrics"].get(group)
                if not m:
                    continue
                values = [m[f"R@{k}"] for k in settings.K_VALUES]
                ax.bar(np.arange(len(settings.K_VALUES)) + i * width, values, width, label=method)
            ax.set_xticks(np.arange(len(settings.K_VALUES)) + 0.4 - width / 2)
            ax.set_xticklabels([f"R@{k}" for k in settings.K_VALUES])
            ax.set_title(f"{group} questions")
            ax.set_ylim(0, 1)
            ax.grid(axis="y", alpha=0.3)
        axes[0].set_ylabel("share of questions with the correct figure in top k")
        axes[1].legend(loc="lower right", fontsize=8)
        fig.suptitle(f"Retrieving scientific figures from {meta['num_papers']} audio papers "
                     f"({meta['num_figures']} figures)")
        fig.tight_layout()
        fig.savefig(settings.RESULTS_DIR / "recall_at_k.png", dpi=150)
    except Exception as error:
        print(f"  (chart skipped: {error})")


# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--methods", nargs="+", default=settings.METHODS)
    args = parser.parse_args()

    figures, questions, descriptions = load_data()
    needs_vlm = any(m.startswith("vlm") for m in args.methods)
    missing = [f["id"] for f in figures if f["id"] not in descriptions]
    if needs_vlm and missing:
        sys.exit(f"{len(missing)} figures have no VLM description yet. Run describe_figures.py first.")

    print(f"{len(figures)} figures, {len(questions)} questions, device={DEVICE}\n")
    results, per_question = {}, [{"id": q["id"], "type": q["type"], "question": q["question"]} for q in questions]

    for name in args.methods:
        start = time.time()
        method = build_method(name, descriptions)
        figure_vecs = method.embed_figures(figures)
        query_vecs = method.embed_queries([q["question"] for q in questions])
        seconds = time.time() - start

        scores = query_vecs @ figure_vecs.T  # (questions, figures) cosine similarities
        ranks = [rank_of_target(scores[i], q["target_idx"]) for i, q in enumerate(questions)]
        for row, rank in zip(per_question, ranks):
            row[f"rank_{name}"] = rank

        metrics = {"all": summarize(ranks)}
        for qtype in sorted({q["type"] for q in questions}):
            metrics[qtype] = summarize([r for r, q in zip(ranks, questions) if q["type"] == qtype])
        results[name] = {"metrics": metrics, "seconds": seconds, "dim": int(figure_vecs.shape[1])}

        m = metrics["all"]
        print(f"{name:<16} R@1 {m['R@1']:.2f}  R@5 {m['R@5']:.2f}  MRR {m['MRR']:.2f}  ({seconds:.0f}s)")
        del method  # free GPU/CPU memory before loading the next model

    types = {t: sum(q["type"] == t for q in questions) for t in {q["type"] for q in questions}}
    meta = {
        "num_figures": len(figures),
        "num_papers": len({f["paper"] for f in figures}),
        "num_questions": len(questions),
        "types": ", ".join(f"{n} {t}" for t, n in sorted(types.items())),
        "device": DEVICE,
        "date": time.strftime("%Y-%m-%d"),
        "models": {"text": settings.TEXT_MODEL, "clip": settings.CLIP_MODEL,
                   "siglip": settings.SIGLIP_MODEL, "vlm": settings.VLM_MODEL},
    }
    write_reports(results, per_question, meta)
    print(f"\nreports written to {settings.RESULTS_DIR}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
