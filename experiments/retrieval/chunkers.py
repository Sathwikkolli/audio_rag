"""
chunkers.py  -  STEP 2 of the retrieval benchmark: text -> chunks, four ways.

Every strategy returns the same kind of record:
    {"id": "audioseal_s3_c1", "paper": "audioseal", "page": 4,
     "section": "3.1. Training pipeline",
     "text":       "...the chunk text...",        <- what the LLM would read; hits are checked here
     "embed_text": "...text the retriever sees..."}  <- usually the same; plus a header in strategy 3

The strategies, from simplest to smartest:

    raw_fixed       the CURRENT system: loader.py pages (headers, references and
                    axis labels included), a 250/50 sliding window per page.
    clean_fixed     the same 250/50 window, but over the cleaned blocks of
                    preprocess.py, read as one stream per paper (no page cuts).
    section         section-aware: never mix two sections in one chunk, and cut
                    at sentence ends instead of in the middle of a sentence.
    section_header  the same chunks, but the retriever also sees a short header:
                    "Paper: <title> | Section: <section>". A chunk saying "our
                    method improves robustness" now carries WHICH method it is.
    small_to_big    100-word children inside each 250-word section chunk; search
                    over children, return the parent (handled in run_benchmark.py).

All sizes come from settings.py, so the strategies differ ONLY in how they cut.
"""

import csv
import re
import sys

import settings

sys.path.insert(0, str(settings.REPO_DIR))   # reuse the live RAG's loader and window
from audio_rag.baseline import chunker as live_chunker  # noqa: E402
from audio_rag.rag import loader  # noqa: E402

# A sentence ends at . ! or ? followed by a space and a capital letter, digit or
# bracket. Simple, and wrong for "e.g. The", but good enough to avoid cutting
# mid-sentence most of the time.
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def word_count(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------------------
# 0. raw_fixed: exactly what the live RAG does today
# ---------------------------------------------------------------------------
def raw_fixed(haystack: bool = False) -> list[dict]:
    pages = loader.load_all_papers(settings.PAPERS_DIR)
    if haystack:
        pages += loader.load_all_papers(settings.DISTRACTOR_DIR)
    chunks = live_chunker.chunk_pages(pages, settings.CHUNK_WORDS, settings.OVERLAP_WORDS)
    for c in chunks:
        c["section"] = ""
        c["embed_text"] = c["text"]
    return chunks


# ---------------------------------------------------------------------------
# 1. clean_fixed: same window, cleaned text
# ---------------------------------------------------------------------------
def clean_fixed(blocks: list[dict]) -> list[dict]:
    """One word stream per paper (all its blocks in reading order), 250/50 windows.

    Each word remembers its page and section, so a chunk can be labelled with
    the page/section of its FIRST word (for citations).
    """
    chunks = []
    for paper, paper_blocks in group_by_paper(blocks).items():
        words, pages, sections = [], [], []
        for b in paper_blocks:
            for w in b["text"].split():
                words.append(w)
                pages.append(b["page"])
                sections.append(b["section"])
        step = settings.CHUNK_WORDS - settings.OVERLAP_WORDS
        for i, window in enumerate(live_chunker.split_words(words, settings.CHUNK_WORDS, settings.OVERLAP_WORDS)):
            start = i * step
            text = " ".join(window)
            chunks.append({"id": f"{paper}_w{i}", "paper": paper, "page": pages[start],
                           "section": sections[start], "text": text, "embed_text": text})
    return chunks


# ---------------------------------------------------------------------------
# 2. section: section-aware, sentence-aligned packing
# ---------------------------------------------------------------------------
def split_units(block: dict, max_words: int) -> list[str]:
    """Cut one block into units that are never split later.

    Paragraphs -> sentences. Tables -> rows (a row is meaningless without its
    neighbours, but a 600-word table must still be cut somewhere).
    Any unit still longer than max_words is cut into plain word windows.
    """
    if block["kind"] == "table":
        units = block["text"].split("\n")
    else:
        units = SENTENCE_END_RE.split(block["text"])
    out = []
    for unit in units:
        words = unit.split()
        for start in range(0, len(words), max_words):
            out.append(" ".join(words[start:start + max_words]))
    return [u for u in out if u]


def pack(units: list[str], max_words: int, overlap_words: int) -> list[str]:
    """Greedily put whole units into chunks of at most max_words.

    Overlap: the next chunk starts with the last units of the previous one,
    as many as fit in overlap_words. Same idea as the 50-word window overlap,
    but in whole sentences.
    """
    chunks, current = [], []
    for unit in units:
        if current and word_count(" ".join(current + [unit])) > max_words:
            chunks.append(" ".join(current))
            carry = []
            for prev in reversed(current):          # take sentences from the end
                if word_count(" ".join([prev] + carry)) > overlap_words:
                    break
                carry.insert(0, prev)
            current = carry
        current.append(unit)
    if current:
        chunks.append(" ".join(current))
    return chunks


def section(blocks: list[dict], max_words: int = settings.CHUNK_WORDS,
            overlap_words: int = settings.OVERLAP_WORDS) -> list[dict]:
    """Chunks that never cross a section boundary and end at sentence ends."""
    chunks = []
    for paper, paper_blocks in group_by_paper(blocks).items():
        # Consecutive blocks with the same section form one section run.
        runs = []
        for b in paper_blocks:
            if runs and runs[-1][0]["section"] == b["section"]:
                runs[-1].append(b)
            else:
                runs.append([b])
        for s, run in enumerate(runs):
            units, unit_pages, unit_end_pages = [], [], []
            for b in run:
                for u in split_units(b, max_words):
                    units.append(u)
                    unit_pages.append(b["page"])
                    unit_end_pages.append(b["page_end"])
            for i, text in enumerate(pack(units, max_words, overlap_words)):
                page = page_of(text, units, unit_pages)
                chunks.append({"id": f"{paper}_s{s}_c{i}", "paper": paper,
                               "page": page,
                               "page_end": end_page_of(text, units, unit_end_pages, page),
                               "section": run[0]["section"], "text": text, "embed_text": text})
    return chunks


def page_of(text: str, units: list[str], unit_pages: list[int]) -> int:
    """Page of the first unit of a chunk (for the citation)."""
    for unit, page in zip(units, unit_pages):
        if text.startswith(unit):
            return page
    return unit_pages[0]


def end_page_of(text: str, units: list[str], unit_end_pages: list[int], first_page: int) -> int:
    """Page of the last unit of a chunk: a chunk that runs over a page break is
    cited as "p.10-11", because the quoted sentence may be on either page."""
    for unit, page in zip(units, unit_end_pages):
        if page >= first_page and text.endswith(unit):
            return page
    return first_page


# ---------------------------------------------------------------------------
# 3. section_header: the same chunks + a contextual header for the retriever
# ---------------------------------------------------------------------------
def load_titles() -> dict[str, str]:
    """paper id -> full title, from papers.csv (corpus) and distractors.csv."""
    titles = {}
    for path in (settings.PAPERS_CSV, settings.DISTRACTORS_CSV):
        with open(path, encoding="utf-8") as f:
            titles.update({row["file"].removesuffix(".pdf"): row["title"] for row in csv.DictReader(f)})
    return titles


def add_header(chunks: list[dict]) -> list[dict]:
    """Prefix each chunk's embed_text with "Paper: <title> | Section: <section>".

    Only the RETRIEVER sees the header (embed_text). The hit check and the LLM
    use the plain text, so the header can't create a hit by itself.
    No LLM is involved: the title and section are already known, so this costs
    nothing (the LLM-written "contextual retrieval" variant costs ~1 call per chunk).
    """
    titles = load_titles()
    out = []
    for c in chunks:
        header = f"Paper: {titles.get(c['paper'], c['paper'])} | Section: {c['section']}"
        out.append({**c, "embed_text": header + "\n" + c["text"]})
    return out


# ---------------------------------------------------------------------------
# 4. small_to_big: small children that point to their parent chunk
# ---------------------------------------------------------------------------
def small_to_big(parents: list[dict]) -> list[dict]:
    """Split every parent (a section_header chunk) into ~100-word children.

    Each child keeps "parent_id". Children have no overlap of their own: the
    parents already overlap. Children also get the parent's header.
    """
    children = []
    for p in parents:
        units = SENTENCE_END_RE.split(p["text"])
        header = p["embed_text"][: len(p["embed_text"]) - len(p["text"])]   # "Paper: ... \n"
        for i, text in enumerate(pack(units, settings.CHILD_WORDS, 0)):
            children.append({**p, "id": f"{p['id']}_k{i}", "parent_id": p["id"],
                             "text": text, "embed_text": header + text})
    return children


# ---------------------------------------------------------------------------
def group_by_paper(blocks: list[dict]) -> dict[str, list[dict]]:
    papers = {}
    for b in blocks:
        papers.setdefault(b["paper"], []).append(b)
    return papers


def build(name: str, blocks: list[dict], haystack: bool = False) -> list[dict]:
    """Chunks for one strategy name from settings.CONFIGS.

    haystack: also chunk the distractor papers (blocks must then include theirs).
    """
    if name == "raw_fixed":
        return raw_fixed(haystack)
    if name == "clean_fixed":
        return clean_fixed(blocks)
    if name == "section":
        return section(blocks)
    if name == "section_header":
        return add_header(section(blocks))
    if name == "small_to_big":
        return small_to_big(add_header(section(blocks)))
    raise ValueError(f"unknown chunker {name!r}")
