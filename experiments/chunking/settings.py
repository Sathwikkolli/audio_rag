"""
settings.py  -  every setting for the chunking benchmark in one place.

The benchmark asks one question:
    Holding the embedder (BGE) and the search fixed, how much does the WAY we
    cut the papers into chunks change whether the right passage is retrieved?

Step 0 (this part) is pre-processing: preprocess.py turns each PDF into a
clean, ordered list of labelled "blocks" (paragraph / table / caption), which
every chunking strategy then starts from.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
EXPERIMENT_DIR = Path(__file__).resolve().parent
REPO_DIR = EXPERIMENT_DIR.parent.parent

PAPERS_DIR = REPO_DIR / "papers"            # input PDFs (not committed to git)
WORK_DIR = EXPERIMENT_DIR / "work"          # generated data (not committed)
BLOCKS_FILE = WORK_DIR / "blocks.json"      # output of preprocess.py

# ---------------------------------------------------------------------------
# Step 0: pre-processing knobs
# ---------------------------------------------------------------------------
# Headers and footers live in the top / bottom strip of the page.
# 0.08 = the top 8% and the bottom 8% of the page height.
MARGIN_FRACTION = 0.08

# A line in that strip is a running header/footer if it repeats on at least
# this fraction of the paper's pages (and on at least MIN_REPEAT_PAGES pages).
REPEAT_FRACTION = 0.4
MIN_REPEAT_PAGES = 3

# On a two-column page, a box wider than this fraction of the page width
# spans both columns (a title, a wide figure, a wide table).
FULL_WIDTH_FRACTION = 0.6

# A page counts as two-column if at least this share of its words sits in
# boxes that are entirely in the left half, AND the same share entirely in
# the right half.
TWO_COLUMN_MIN_SHARE = 0.2

# A heading is short. Longer bold text is a run-in label inside a paragraph.
HEADING_MAX_WORDS = 12

# Text inside a figure area is dropped (axis labels, legends) when it is
# smaller than the body text OR at most this many words. Longer, normal-size
# text there is kept, in case a "figure" area was really a boxed paragraph.
FIGURE_TEXT_MAX_WORDS = 12

# A caption "Table N ..." within this distance (in PDF points, 72 = 1 inch)
# above or below a detected table is attached to that table.
TABLE_CAPTION_DISTANCE_PT = 60
