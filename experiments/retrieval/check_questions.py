"""
check_questions.py  -  STEP 1 check: is every gold label usable?

Each question in questions.json has an EVIDENCE span copied from its paper.
The benchmark later counts a retrieval as a hit when a retrieved chunk
contains that span. That only works if the span really exists in the text the
chunkers start from. This script checks it, for both starting points:

    raw     the text loader.py gives the current RAG (whole pages, no cleaning)
    blocks  the cleaned blocks from preprocess.py (work/blocks.json)

Every question gets one status:
    OK           found in both               -> fair for every strategy
    LOST         in raw, not in blocks       -> preprocessing dropped this text
    BLOCKS_ONLY  in blocks, not in raw       -> raw extraction scrambles it (often tables)
    MISSING      in neither                  -> a typo in the evidence: fix questions.json

Run it (light: reads the PDFs as plain text, a few seconds):
    python check_questions.py
"""

import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict

import settings

sys.path.insert(0, str(settings.REPO_DIR))   # to import loader.py from the repo root
from audio_rag.rag import loader  # noqa: E402


def normalize(text: str) -> str:
    """Reduce text to lowercase letters and digits only.

    The same sentence comes out of the PDF slightly differently depending on
    who extracted it: "water-\\nmarking" vs "watermarking", a ligature "ﬁ" vs
    "fi", "Wav- Mark", curly vs straight quotes, extra spaces. Comparing only
    letters and digits makes all those versions equal, while still being
    strict about the words and numbers themselves.
    """
    text = unicodedata.normalize("NFKC", text).lower()
    return re.sub(r"[\W_]+", "", text)   # \W = anything that is not a letter/digit


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    questions = json.loads(settings.QUESTIONS_FILE.read_text(encoding="utf-8"))
    blocks = json.loads(settings.BLOCKS_FILE.read_text(encoding="utf-8"))

    # --- sanity checks on the file itself -----------------------------------
    ids = [q["id"] for q in questions]
    duplicates = [i for i, n in Counter(ids).items() if n > 1]
    if duplicates:
        sys.exit(f"duplicate ids: {duplicates}")
    bad_types = [q["id"] for q in questions if q["type"] not in settings.QUESTION_TYPES]
    if bad_types:
        sys.exit(f"unknown type in: {bad_types}")
    bad_styles = [q["id"] for q in questions if q["style"] not in settings.QUESTION_STYLES]
    if bad_styles:
        sys.exit(f"unknown style in: {bad_styles}")

    # --- one long normalized string per paper, for raw and for blocks -------
    raw_text = defaultdict(str)
    for page in loader.load_all_papers(settings.PAPERS_DIR):
        raw_text[page["paper"]] += normalize(page["text"])
    block_text = defaultdict(str)
    for b in blocks:
        block_text[b["paper"]] += normalize(b["text"])

    # --- check every question -------------------------------------------------
    statuses = Counter()
    print(f"\n{'id':<5}{'paper':<28}{'type':<11}{'raw':>5}{'blocks':>8}  status")
    for q in questions:
        if q["paper"] not in raw_text:
            sys.exit(f"{q['id']}: unknown paper '{q['paper']}'")
        ev = normalize(q["evidence"])
        in_raw = ev in raw_text[q["paper"]]
        in_blocks = ev in block_text[q["paper"]]
        if in_raw and in_blocks:
            status = "OK"
        elif in_raw:
            status = "LOST"
        elif in_blocks:
            status = "BLOCKS_ONLY"
        else:
            status = "MISSING"
        statuses[status] += 1
        print(f"{q['id']:<5}{q['paper']:<28}{q['type']:<11}{'yes' if in_raw else '-':>5}"
              f"{'yes' if in_blocks else '-':>8}  {status}")

    print(f"\n{len(questions)} questions: " + ", ".join(f"{s} {n}" for s, n in statuses.most_common()))
    print("by style: " + ", ".join(f"{s} {n}" for s, n in Counter(q['style'] for q in questions).items()))
    print("by type: " + ", ".join(f"{t} {n}" for t, n in Counter(q['type'] for q in questions).items()))
    print("by paper: " + ", ".join(f"{p} {n}" for p, n in sorted(Counter(q['paper'] for q in questions).items())))
    if statuses["MISSING"]:
        sys.exit("\nSome evidence spans were not found anywhere: fix them in questions.json.")


if __name__ == "__main__":
    main()
