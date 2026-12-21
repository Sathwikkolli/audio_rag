"""
preprocess.py  -  STEP 0 of the retrieval benchmark: PDFs -> clean, labelled blocks.

Why not just use loader.py?
    loader.py glues ALL text on a page into one long string. That keeps junk
    (running headers, page numbers, axis labels from plots, the reference list)
    and throws away the structure smarter chunkers need (sections, paragraphs,
    tables). Here we rebuild that structure from clues the PDF still has:
    WHERE each piece of text sits, and its FONT SIZE / BOLDNESS.

The steps (each is one function below):
    1. read the page as text boxes (position + font size + bold)
    2. put the boxes in reading order (handles two-column pages)
    3. drop running headers, footers and page numbers
    4. detect section headings
    5. cut off the reference list (but keep an appendix after it, even when
       its headings are just "A. ...", "B. ..." without the word Appendix)
    6. pull tables out as their own blocks
    7. drop text inside figures (axis labels); keep captions as own blocks
    8. fix the text (ligatures, hyphens, spaces)
    9. re-join paragraphs split across columns / pages

Output: work/blocks.json, a list of records like
    {"id": "audioseal_b12", "paper": "audioseal", "section": "3.1. Training pipeline",
     "page": 4, "kind": "paragraph", "text": "Figure 2 illustrates ..."}

Run it:
    python preprocess.py                 # all papers: summary table
    python preprocess.py audioseal       # + print every block of one paper
    python preprocess.py --distractors   # the distractor papers -> work/distractor_blocks.json
"""

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import fitz  # PyMuPDF

import settings

# Text that starts like "Fig. 3", "Figure 3" or "Table 2" is a caption.
CAPTION_RE = re.compile(r"^(fig\.?|figure|table)\s*[\dIVX]+", re.IGNORECASE)
# "3 Method", "3.1. Training", "IV. RESULTS", "A. Proof": numbered headings.
NUMBERED_HEADING_RE = re.compile(r"^(\d+(\.\d+)*\.?|[IVX]+\.|[A-H]\.)\s+[A-Z]")
REFERENCES_RE = re.compile(r"^((\d+|[IVX]+)\.?\s*)?(references|bibliography)$", re.IGNORECASE)
APPENDIX_RE = re.compile(r"appendix|supplementary", re.IGNORECASE)
# A top-level appendix heading after the reference list: "A. Extended related work",
# "C. More Results". Many papers (ICML style: audioseal, xattnmark) never write the
# word "Appendix", so without this the whole appendix was dropped as "references".
# Only a top-level letter counts here ("C.1. ..." is a sub-heading inside it).
APPENDIX_LETTER_RE = re.compile(r"^[A-H]\.?\s+[A-Z]")
# A run-in heading glued to the start of its paragraph, as older layouts print it:
# "2. WATERMARKING USING PERCEPTUAL AUDITORY MODEL The basic idea ..." or
# "8. REFERENCES [1] I. J. Cox ...". The PDF stores heading + paragraph as ONE
# box, so the heading test never sees the heading alone. Group 1 = the heading:
# a number, then ALL-CAPS words, up to the first normal word ("The") or "[1]".
RUN_IN_HEADING_RE = re.compile(r"^(\d+\.\s+(?:[A-Z0-9\-:,&/]+\s+)+?)(?=[A-Z][a-z]|\[)")
KNOWN_HEADINGS = {
    "abstract", "introduction", "related work", "background", "method", "methods",
    "methodology", "experiments", "experimental setup", "results", "discussion",
    "conclusion", "conclusions", "limitations", "acknowledgments", "acknowledgements",
}


# ---------------------------------------------------------------------------
# Step 8 (used by step 1): fix the text
# ---------------------------------------------------------------------------
def clean_text(text: str) -> str:
    """Repair the usual PDF text damage inside one piece of text."""
    # Ligatures: PDFs often store "ff", "fi", "fl" as ONE special symbol ("ﬀ").
    # It looks right on screen, but to the embedder "diﬀerence" is a different
    # word from "difference". NFKC turns those symbols back into plain letters.
    text = unicodedata.normalize("NFKC", text)
    # "Aug- mentation": a line-end hyphen that got joined with a space.
    text = re.sub(r"([a-z])- ([a-z])", r"\1\2", text)
    # Runs of spaces ("In   this   study") -> one space.
    return re.sub(r"\s+", " ", text).strip()


def join_lines(lines: list[str]) -> str:
    """Join the lines of one box into one string, re-joining hyphenated words."""
    text = ""
    for line in lines:
        line = line.strip()
        if not text:
            text = line
        elif text.endswith("-") and line[:1].islower():
            text = text[:-1] + line          # "water-" + "marking" -> "watermarking"
        else:
            text = text + " " + line
    # Known small error: "state-of-the-" + "art" also becomes "state-of-theart".
    return clean_text(text)


def word_count(text: str) -> int:
    return len(text.split())


# ---------------------------------------------------------------------------
# Step 1: read the page as text boxes
# ---------------------------------------------------------------------------
def read_boxes(page: fitz.Page, stats: Counter) -> list[dict]:
    """Return the page's text boxes with position, main font size and boldness.

    page.get_text("dict") gives blocks -> lines -> spans; a span is a run of
    text in ONE font. That is where font size and bold come from.
    """
    boxes = []
    for block in page.get_text("dict")["blocks"]:
        if block["type"] != 0:   # type 1 = an image, not text
            continue

        lines, size_chars, all_bold = [], Counter(), True
        for line in block["lines"]:
            text = "".join(span["text"] for span in line["spans"])
            if not text.strip():
                continue
            # Rotated text, e.g. the vertical "arXiv:2401.17264v2 [cs.SD]" stamp
            # in the left margin. Normal text runs left-to-right: dir = (1, 0).
            if abs(line["dir"][1]) > 0.1:
                stats["rotated"] += word_count(text)
                continue
            lines.append(text)
            for span in line["spans"]:
                if span["text"].strip():
                    size_chars[round(span["size"] * 2) / 2] += len(span["text"])  # round to 0.5pt
                    is_bold = bool(span["flags"] & 16) or "bold" in span["font"].lower()
                    all_bold = all_bold and is_bold

        if not lines:
            continue
        text = join_lines(lines)
        box = {
            "rect": fitz.Rect(block["bbox"]),
            "text": text,
            "size": size_chars.most_common(1)[0][0],  # the size most of its letters use
            "bold": all_bold,                         # True only if EVERY span is bold
            "kind": "caption" if CAPTION_RE.match(text) else "paragraph",
        }
        # Split a run-in heading off the front: two boxes at the same position
        # (sorting is stable, so the heading stays in front of its paragraph).
        run_in = RUN_IN_HEADING_RE.match(text)
        # (needs a real ALL-CAPS word, so a list item "1. A model ..." is not split)
        if (run_in and box["kind"] == "paragraph" and re.search(r"[A-Z]{3,}", run_in.group(1))
                and word_count(run_in.group(1)) <= settings.HEADING_MAX_WORDS):
            boxes.append({**box, "text": run_in.group(1).strip(), "run_in_heading": True})
            box["text"] = text[run_in.end():]
        boxes.append(box)
    return boxes


# ---------------------------------------------------------------------------
# Step 2: reading order
# ---------------------------------------------------------------------------
def is_two_column(items: list[dict], page_width: float) -> bool:
    """Two-column if a fair share of words sits entirely left AND entirely right of the middle."""
    mid = page_width / 2
    total = sum(word_count(i["text"]) for i in items) or 1
    left = sum(word_count(i["text"]) for i in items if i["rect"].x1 <= mid + 5)
    right = sum(word_count(i["text"]) for i in items if i["rect"].x0 >= mid - 5)
    share = settings.TWO_COLUMN_MIN_SHARE
    return left / total >= share and right / total >= share


def reading_order(items: list[dict], page_width: float) -> list[dict]:
    """Sort boxes the way a person reads the page.

    One column: simply top to bottom.
    Two columns: a full-width box (title, wide figure) splits the page into
    horizontal BANDS. Within a band we read the whole left column, then the
    whole right column; then the full-width box; then the next band.
    """
    if not is_two_column(items, page_width):
        return sorted(items, key=lambda i: (i["rect"].y0, i["rect"].x0))

    def is_full(item):
        return item["rect"].width > settings.FULL_WIDTH_FRACTION * page_width

    full_tops = sorted(i["rect"].y0 for i in items if is_full(i))

    def key(item):
        y = item["rect"].y0
        band = sum(1 for top in full_tops if top < y)  # full-width boxes above this one
        if is_full(item):
            column = 3                                  # after both columns of its band
        else:
            centre = (item["rect"].x0 + item["rect"].x1) / 2
            column = 1 if centre < page_width / 2 else 2
        return (band, column, y)

    return sorted(items, key=key)


# ---------------------------------------------------------------------------
# Step 3: running headers / footers / page numbers
# ---------------------------------------------------------------------------
def in_margin(rect: fitz.Rect, page_height: float) -> bool:
    strip = settings.MARGIN_FRACTION * page_height
    return rect.y1 <= strip or rect.y0 >= page_height - strip


def margin_key(text: str) -> str:
    """Digits -> '#', so 'Page 3' and 'Page 4' count as the same line."""
    return re.sub(r"\d+", "#", text.lower()).strip()


def find_repeated_margin_lines(pages: list[dict]) -> set[str]:
    """Margin texts that repeat on many pages of this paper = running headers/footers."""
    pages_with = Counter()
    for page in pages:
        keys = {margin_key(b["text"]) for b in page["boxes"] if in_margin(b["rect"], page["height"])}
        pages_with.update(keys)
    needed = max(settings.MIN_REPEAT_PAGES, settings.REPEAT_FRACTION * len(pages))
    return {key for key, n in pages_with.items() if n >= needed}


def is_header_or_footer(box: dict, page_height: float, repeated: set[str]) -> bool:
    if not in_margin(box["rect"], page_height):
        return False
    key = margin_key(box["text"])
    # A lone page number ("3", "iv", "Page 3 of 10") counts even without repeating.
    lone_page_number = re.fullmatch(r"(page\s*)?(#|[ivx]+)(\s*of\s*#)?", key) is not None
    return key in repeated or lone_page_number


# ---------------------------------------------------------------------------
# Step 4: section headings
# ---------------------------------------------------------------------------
def is_heading(box: dict, body_size: float) -> bool:
    text = box["text"]
    words = word_count(text)
    if box["kind"] != "paragraph" or words == 0 or words > settings.HEADING_MAX_WORDS:
        return False
    if not re.search(r"[A-Za-z]{3,}", text):
        return False   # bold math symbols like "A V" or "1 K" are not headings
    if REFERENCES_RE.match(text) or box.get("run_in_heading"):
        return True
    name = re.sub(r"^[\dIVX.\s]+", "", text).strip().lower()   # "3. Method" -> "method"
    styled = box["bold"] or box["size"] >= body_size + 1        # bold, or bigger than body
    numbered = NUMBERED_HEADING_RE.match(text) is not None and words <= 8 and not text.endswith(".")
    return (styled and text[:1].isupper()) or name in KNOWN_HEADINGS or numbered


# ---------------------------------------------------------------------------
# Step 6: tables
# ---------------------------------------------------------------------------
def find_tables(page: fitz.Page) -> list[dict]:
    """Detect tables with PyMuPDF and turn each into one text block.

    Each row becomes one line, cells separated by " | ". Only tables drawn
    with lines are found (PyMuPDF's default strategy); tables without any
    ruling lines stay inside the normal text. That is a known limitation.
    """
    tables = []
    try:
        found = page.find_tables().tables
    except Exception:   # a rare malformed page should not stop the whole run
        return tables
    for table in found:
        rows = [[clean_text(cell or "") for cell in row] for row in table.extract()]
        rows = [row for row in rows if any(row)]
        if len(rows) < 2 or max(len(r) for r in rows) < 2:
            continue   # one row or one column = probably not a real table
        tables.append({
            "rect": fitz.Rect(table.bbox),
            "text": "\n".join(" | ".join(row) for row in rows),
            "kind": "table",
            "size": 0, "bold": False,
        })
    return tables


def attach_table_captions(tables: list[dict], boxes: list[dict]) -> None:
    """Put a nearby 'Table N: ...' caption at the top of its table's text.

    The caption says what the numbers MEAN, so it belongs with them.
    The caption box is then marked 'used' so it isn't kept twice.
    """
    for table in tables:
        for box in boxes:
            if box["kind"] != "caption" or not box["text"].lower().startswith("table"):
                continue
            gap = min(abs(box["rect"].y1 - table["rect"].y0), abs(box["rect"].y0 - table["rect"].y1))
            if gap <= settings.TABLE_CAPTION_DISTANCE_PT and not box.get("used"):
                table["text"] = box["text"] + "\n" + table["text"]
                box["used"] = True
                break


# ---------------------------------------------------------------------------
# Step 7: figures
# ---------------------------------------------------------------------------
def find_graphics(page: fitz.Page, tables: list[dict]) -> list[fitz.Rect]:
    """Areas covered by pictures or drawings (plots, diagrams), minus tables."""
    rects = [fitz.Rect(info["bbox"]) for info in page.get_image_info()]
    try:
        rects += list(page.cluster_drawings())   # groups nearby lines/shapes into boxes
    except Exception:
        pass
    page_area = page.rect.width * page.rect.height
    keep = []
    for r in rects:
        if r.width < 20 or r.height < 20:            # tiny: a rule or a bullet
            continue
        if r.width * r.height > 0.9 * page_area:     # whole page: a background or frame
            continue
        if any(r.intersects(t["rect"]) for t in tables):
            continue                                  # table borders, already handled
        keep.append(r)
    return keep


def centre_inside(rect: fitz.Rect, areas: list[fitz.Rect]) -> bool:
    centre = fitz.Point((rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2)
    return any(centre in area for area in areas)


def is_figure_text(box: dict, graphics: list[fitz.Rect], body_size: float) -> bool:
    """Axis labels and legends: inside a figure area, AND small or short."""
    if box["kind"] != "paragraph" or not centre_inside(box["rect"], graphics):
        return False
    return box["size"] < body_size - 0.5 or word_count(box["text"]) <= settings.FIGURE_TEXT_MAX_WORDS


# ---------------------------------------------------------------------------
# Step 9: re-join split paragraphs
# ---------------------------------------------------------------------------
def merge_split_paragraphs(blocks: list[dict]) -> list[dict]:
    """A paragraph that doesn't end a sentence, followed by one that starts in
    lowercase, in the same section, is one paragraph cut by a column or page break."""
    merged = []
    for block in blocks:
        prev = merged[-1] if merged else None
        if (prev and prev["kind"] == block["kind"] == "paragraph"
                and prev["section"] == block["section"]
                and not re.search(r"[.!?:]$", prev["text"])
                and block["text"][:1].islower()):
            prev["text"] += " " + block["text"]
            prev["page_end"] = block["page"]
        else:
            merged.append(dict(block))
    return merged


# ---------------------------------------------------------------------------
# One paper: all steps together
# ---------------------------------------------------------------------------
def preprocess_paper(pdf_path: Path) -> tuple[list[dict], Counter]:
    paper = pdf_path.stem
    stats = Counter()   # word counts: what was kept, what was dropped and why

    # Pass 1: read every page (steps 1 and 6), so we can learn paper-wide
    # facts first: the body font size and the repeating header/footer lines.
    pages = []
    with fitz.open(pdf_path) as doc:
        for number, page in enumerate(doc, start=1):
            stats["raw"] += word_count(page.get_text())   # what loader.py would see
            tables = find_tables(page)
            boxes = read_boxes(page, stats)
            pages.append({
                "number": number,
                "width": page.rect.width,
                "height": page.rect.height,
                "boxes": boxes,
                "tables": tables,
                "graphics": find_graphics(page, tables),
            })

    # The body text size = the size most letters in this paper use.
    size_chars = Counter()
    for page in pages:
        for box in page["boxes"]:
            size_chars[box["size"]] += len(box["text"])
    body_size = size_chars.most_common(1)[0][0]
    repeated = find_repeated_margin_lines(pages)

    # Pass 2: filter, order and label every box (steps 2-7).
    blocks = []
    section = "Front matter"      # title, authors, abstract before the first heading
    in_references = False
    for page in pages:
        items = []
        for box in page["boxes"]:
            if is_header_or_footer(box, page["height"], repeated):              # step 3
                stats["header_footer"] += word_count(box["text"])
            elif centre_inside(box["rect"], [t["rect"] for t in page["tables"]]):  # step 6
                stats["moved_to_table"] += word_count(box["text"])
            elif is_figure_text(box, page["graphics"], body_size):              # step 7
                stats["figure_text"] += word_count(box["text"])
            elif not re.search(r"[A-Za-z]", box["text"]):
                stats["no_letters"] += word_count(box["text"])   # lone symbols, "(3)"
            else:
                items.append(box)
        attach_table_captions(page["tables"], items)
        items = [i for i in items if not i.get("used")] + page["tables"]

        for item in reading_order(items, page["width"]):                        # step 2
            if is_heading(item, body_size):                                     # step 4
                if REFERENCES_RE.match(item["text"]):                           # step 5
                    in_references = True
                elif in_references and (APPENDIX_RE.search(item["text"]) or (
                        APPENDIX_LETTER_RE.match(item["text"])
                        and (item["bold"] or item["size"] >= body_size + 1))):
                    in_references = False   # an appendix starts: keep its text again
                if not in_references:
                    section = item["text"]
                stats["headings"] += 1
                continue
            if in_references:
                stats["references"] += word_count(item["text"])
                continue
            stats[item["kind"] + "s"] += 1
            blocks.append({
                "paper": paper,
                "section": section,
                "page": page["number"],
                "page_end": page["number"],
                "kind": item["kind"],
                "text": item["text"],
            })

    blocks = merge_split_paragraphs(blocks)                                    # step 9
    for i, block in enumerate(blocks):
        block["id"] = f"{paper}_b{i}"
    stats["kept"] = sum(word_count(b["text"]) for b in blocks)
    stats["sections"] = len({b["section"] for b in blocks})
    return blocks, stats


# ---------------------------------------------------------------------------
# All papers
# ---------------------------------------------------------------------------
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    args = sys.argv[1:]
    distractors = "--distractors" in args
    args = [a for a in args if a != "--distractors"]
    show_paper = args[0] if args else None
    pdf_dir = settings.DISTRACTOR_DIR if distractors else settings.PAPERS_DIR
    out_file = settings.DISTRACTOR_BLOCKS_FILE if distractors else settings.BLOCKS_FILE

    pdf_files = sorted(pdf_dir.glob("*.pdf"))
    if not pdf_files:
        sys.exit(f"No PDFs found in {pdf_dir}")

    all_blocks = []
    print(f"{'paper':<28}{'raw':>7}{'kept':>7}{'kept%':>7}{'sects':>6}{'tabls':>6}{'capts':>6}"
          f"{'hdr/ftr':>8}{'fig':>6}{'refs':>6}")
    for pdf_path in pdf_files:
        try:
            blocks, s = preprocess_paper(pdf_path)
        except Exception as error:   # a broken PDF should not stop the whole run
            print(f"{pdf_path.stem:<28} FAILED: {error}")
            continue
        all_blocks.extend(blocks)
        print(f"{pdf_path.stem:<28}{s['raw']:>7}{s['kept']:>7}{100 * s['kept'] / max(s['raw'], 1):>6.0f}%"
              f"{s['sections']:>6}{s['tables']:>6}{s['captions']:>6}"
              f"{s['header_footer']:>8}{s['figure_text']:>6}{s['references']:>6}")

    settings.WORK_DIR.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(all_blocks, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(all_blocks)} blocks from {len(pdf_files)} papers -> {out_file}")
    print("columns are WORD counts; hdr/ftr, fig and refs are words dropped for that reason")

    # Look at one paper in detail: does it read like the paper?
    if show_paper:
        print(f"\n===== {show_paper}: every block =====")
        for b in all_blocks:
            if b["paper"] == show_paper:
                text = b["text"].replace("\n", " / ")
                print(f"[p{b['page']} {b['kind']:<9}| {b['section'][:30]:<30}] {text[:110]}")


if __name__ == "__main__":
    main()
