"""
download_papers.py  -  fetch the arXiv papers listed in papers.csv into ../../papers/

PDFs are not committed to git (they are the authors' copyrighted work), so this
script rebuilds the open-access part of the corpus on a new machine. Papers
without an arXiv id must be copied in by hand (e.g. with scp).

Run:
    python download_papers.py
"""

import csv
import sys
import time
import urllib.request

import settings


def main() -> None:
    settings.PAPERS_DIR.mkdir(exist_ok=True)
    with open(settings.EXPERIMENT_DIR / "papers.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    manual = []
    for row in rows:
        target = settings.PAPERS_DIR / row["file"]
        if target.exists():
            print(f"  have      {row['file']}")
        elif row["arxiv_id"]:
            url = f"https://arxiv.org/pdf/{row['arxiv_id']}"
            request = urllib.request.Request(url, headers={"User-Agent": "figure-retrieval-experiment"})
            with urllib.request.urlopen(request, timeout=60) as response:
                target.write_bytes(response.read())
            print(f"  download  {row['file']}  <- {url}")
            time.sleep(3)  # be polite to arXiv
        else:
            manual.append(row)

    if manual:
        print(f"\n{len(manual)} papers are not on arXiv; copy them into {settings.PAPERS_DIR} manually:")
        for row in manual:
            print(f"  {row['file']:<32} {row['title']}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
