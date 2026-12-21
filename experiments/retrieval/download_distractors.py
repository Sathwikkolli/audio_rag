"""
download_distractors.py  -  fetch the 60 distractor papers listed in distractors.csv.

What are distractors?
    Extra papers on the SAME topics (audio watermarking, speech deepfakes,
    anti-spoofing) that have NO gold questions. They only compete with the
    right chunk for the top-5 slots, like a real literature collection would.
    The "haystack" run of the benchmark asks: does a retrieval change still
    help (or help MORE) when the corpus is 4x bigger and full of look-alikes?

How the list was made (2026-12-21): five arXiv API searches on the abstracts
("audio watermarking", "speech watermarking", "audio deepfake detection",
"speech deepfake", "spoofing countermeasure"), sorted by relevance; from each,
the top 20 / 8 / 12 / 10 / 10 papers that were not already in the corpus.
arXiv's ranking changes over time, so the chosen list is frozen in the CSV.

PDFs go to distractors/ (not committed: the authors' copyrighted work).

Run (network only, ~4 min because of the polite pause between requests):
    python download_distractors.py
"""

import csv
import sys
import time
import urllib.request

import settings


def main() -> None:
    settings.DISTRACTOR_DIR.mkdir(exist_ok=True)
    with open(settings.DISTRACTORS_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        target = settings.DISTRACTOR_DIR / row["file"]
        if target.exists() and target.stat().st_size > 0:
            continue
        url = f"https://arxiv.org/pdf/{row['arxiv_id']}"
        request = urllib.request.Request(url, headers={"User-Agent": "retrieval-benchmark-script"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                target.write_bytes(response.read())
            print(f"  download  {row['file']}  <- {url}", flush=True)
        except Exception as error:   # one missing paper should not stop the rest
            print(f"  FAILED    {row['file']}  ({error})", flush=True)
        time.sleep(3)   # be polite to arXiv
    have = len(list(settings.DISTRACTOR_DIR.glob("*.pdf")))
    print(f"\n{have}/{len(rows)} distractor PDFs in {settings.DISTRACTOR_DIR}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
