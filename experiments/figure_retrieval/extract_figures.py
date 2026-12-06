"""
extract_figures.py  -  STEP 1: find every figure in the PDFs and save it as an image.

Why this is not just "extract the images":
    Many figures in papers are VECTOR DRAWINGS (plots and block diagrams made of
    lines and text), not embedded pictures. page.get_images() misses them all.
    So we use the CAPTION as the anchor instead:

      1. find caption blocks: text blocks that START with "Figure 3" / "Fig. 3"
         ("as shown in Figure 3" in the middle of a paragraph is not a caption)
      2. collect the graphics on the page: embedded images + clusters of vector
         drawings, each with its bounding box
      3. the figure = all graphics ABOVE its caption, below the previous caption,
         and horizontally overlapping it (handles two-column layouts)
      4. render that rectangle of the page to a PNG (labels and all)

Output:
    work/figures/<paper>_p<page>_fig<N>.png
    work/figures.json   [{"id", "paper", "page", "label", "caption", "image"}, ...]

Run:
    python extract_figures.py
"""

import json
import re
import sys

import fitz  # PyMuPDF

import settings

# "Figure 3." / "Fig. 3:" / "FIG. 3" / "Figure 3 " at the START of a block.
CAPTION_RE = re.compile(r"^\s*(fig\.?|figure)\s*(\d+)\s*[.:|]?", re.IGNORECASE)


def find_captions(page: fitz.Page) -> list[dict]:
    """Text blocks on the page that begin with 'Figure N' / 'Fig. N'."""
    captions = []
    for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
        match = CAPTION_RE.match(text)
        if match:
            captions.append({
                "number": int(match.group(2)),
                "rect": fitz.Rect(x0, y0, x1, y1),
                "text": " ".join(text.split()),  # one clean line
            })
    return sorted(captions, key=lambda c: c["rect"].y0)  # top to bottom


def find_graphics(page: fitz.Page) -> list[fitz.Rect]:
    """Bounding boxes of embedded images and of clusters of vector drawings."""
    rects = [fitz.Rect(info["bbox"]) for info in page.get_image_info()]
    try:
        rects += list(page.cluster_drawings())  # groups nearby lines/shapes into boxes
    except Exception:
        pass  # very unusual drawings can make clustering fail; images still work
    return [r for r in rects if r.width >= 20 and r.height >= 20]


def horizontally_overlap(a: fitz.Rect, b: fitz.Rect) -> bool:
    return min(a.x1, b.x1) - max(a.x0, b.x0) > 0.3 * min(a.width, b.width)


def figure_region(caption: dict, previous_bottom: float, graphics: list[fitz.Rect]) -> fitz.Rect | None:
    """Union of the graphics that sit between the previous caption and this caption."""
    region = fitz.Rect()  # empty
    for g in graphics:
        above_caption = g.y1 <= caption["rect"].y0 + 5
        below_previous = g.y0 >= previous_bottom - 5
        if above_caption and below_previous and horizontally_overlap(g, caption["rect"]):
            region |= g  # |= grows the rectangle to include g
    if region.is_empty or region.width < settings.MIN_FIGURE_SIDE_PT or region.height < settings.MIN_FIGURE_SIDE_PT:
        return None
    return region


def extract_from_pdf(pdf_path, out_dir) -> tuple[list[dict], int]:
    """Return (figure records, number of captions where no figure was found)."""
    records, misses = [], 0
    seen_labels = set()

    with fitz.open(pdf_path) as doc:
        for page_number, page in enumerate(doc, start=1):
            graphics = find_graphics(page)
            previous_bottom = 0.0

            for caption in find_captions(page):
                label = f"Figure {caption['number']}"
                region = figure_region(caption, previous_bottom, graphics)
                previous_bottom = caption["rect"].y1

                if region is None:
                    misses += 1
                    continue
                if label in seen_labels:  # e.g. a figure continued on the next page
                    continue
                seen_labels.add(label)

                region = (region + (-settings.PADDING_PT, -settings.PADDING_PT,
                                    settings.PADDING_PT, settings.PADDING_PT)) & page.rect
                fig_id = f"{pdf_path.stem}_p{page_number}_fig{caption['number']}"
                image_path = out_dir / f"{fig_id}.png"
                page.get_pixmap(clip=region, dpi=settings.RENDER_DPI).save(image_path)

                records.append({
                    "id": fig_id,
                    "paper": pdf_path.stem,
                    "page": page_number,
                    "label": label,
                    "caption": caption["text"],
                    "image": image_path.relative_to(settings.EXPERIMENT_DIR).as_posix(),
                })
    return records, misses


def main() -> None:
    settings.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(settings.PAPERS_DIR.glob("*.pdf"))
    if not pdfs:
        sys.exit(f"No PDFs in {settings.PAPERS_DIR}. See papers.csv for the list to download.")

    all_records, total_misses = [], 0
    for pdf in pdfs:
        records, misses = extract_from_pdf(pdf, settings.FIGURES_DIR)
        all_records += records
        total_misses += misses
        print(f"  {pdf.name:<36} {len(records):3} figures   ({misses} captions without a found figure)")

    settings.MANIFEST_FILE.write_text(json.dumps(all_records, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\n{len(all_records)} figures from {len(pdfs)} papers -> {settings.MANIFEST_FILE}")
    print(f"{total_misses} captions had no detectable graphic (often text-only 'figures' or odd layouts)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
