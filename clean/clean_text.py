"""
WCAB Decision Cleaner — text extraction + cleaning pipeline stage

Extracts raw text from each scraped WCAB decision PDF and strips the
pleading-paper line-number margin (lines "1", "2", "3" ... down the
left margin of each page, one bare number per line) that native PDF
text extraction pulls in as noise before the real body text.

Confirmed via a full-corpus scan (2026-09-11) that every one of the
193 scraped PDFs has real extractable text on every page — no scanned
images found, so this is a text-cleaning problem, not an OCR problem.

Each page's cleaned text is preceded by a standalone page-marker line
(e.g. "----- PAGE 3 -----") so the chunk/embed stage can tag every
chunk with the PDF page it came from — this is what lets the UI link
directly to the right page of the source PDF instead of just the PDF
as a whole.

Input:  ../scraper/wcab_corpus/pdfs/*.pdf + metadata.json
Output: ../scraper/wcab_corpus/text/*.txt (one cleaned .txt per PDF,
        with page markers)
        ../scraper/wcab_corpus/text_metadata.json (per-doc stats,
        original metadata carried through plus text_path/char_count)

Usage:
    pip install pypdf
    python clean_text.py
"""

import json
import re
from pathlib import Path

from pypdf import PdfReader

CORPUS_DIR = Path(__file__).parent.parent / "scraper" / "wcab_corpus"
METADATA_PATH = CORPUS_DIR / "metadata.json"
TEXT_DIR = CORPUS_DIR / "text"
TEXT_METADATA_PATH = CORPUS_DIR / "text_metadata.json"

# A leading margin line is either blank/whitespace-only or a bare
# 1-3 digit line number with nothing else on it. Real body text is
# never JUST digits on their own line, so it's safe to strip these
# while scanning from the top of each page, stopping at the first
# line that has real content — this avoids touching numbers that
# appear inside the actual prose (citations, numbered lists, etc.).
BLANK_OR_NUMBER_LINE = re.compile(r"^\s*\d{0,3}\s*$")

# Standalone page-marker line format, also parsed back out by
# embed/build_index.py's PAGE_MARKER_RE — keep the two in sync.
PAGE_MARKER_FORMAT = "----- PAGE {n} -----"


def strip_margin_noise(page_text: str) -> str:
    lines = page_text.split("\n")
    i = 0
    while i < len(lines) and BLANK_OR_NUMBER_LINE.match(lines[i]):
        i += 1
    return "\n".join(lines[i:])


def clean_page(page_text: str) -> str:
    text = strip_margin_noise(page_text)
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse blank-line runs left behind
    return text.strip()


def extract_clean_text(pdf_path: Path) -> tuple[str, dict]:
    reader = PdfReader(pdf_path)
    pages = [clean_page(page.extract_text() or "") for page in reader.pages]

    parts = []
    for page_num, page_text in enumerate(pages, start=1):
        if page_text:
            parts.append(PAGE_MARKER_FORMAT.format(n=page_num))
            parts.append(page_text)
    full_text = "\n\n".join(parts)

    stats = {
        "n_pages": len(reader.pages),
        "n_pages_with_text": sum(1 for p in pages if p),
        "char_count": sum(len(p) for p in pages),  # excludes marker overhead
    }
    return full_text, stats


def main():
    if not METADATA_PATH.exists():
        raise SystemExit(f"Missing {METADATA_PATH} — run scraper/wcab_scraper.py first.")

    records = json.loads(METADATA_PATH.read_text())
    TEXT_DIR.mkdir(parents=True, exist_ok=True)

    results = []
    low_text_flagged = []

    for i, rec in enumerate(records):
        raw_path = rec.get("local_path")
        if not raw_path:
            print(f"[{i+1}/{len(records)}] SKIP (no local_path): {rec.get('pdf_url')}")
            continue

        # metadata.json's local_path is relative to wherever the scraper
        # was originally run from (scraper/), not to this script's cwd —
        # resolve it against CORPUS_DIR's parent rather than trusting it as-is.
        pdf_path = Path(raw_path)
        if not pdf_path.is_absolute():
            pdf_path = CORPUS_DIR.parent / pdf_path
        if not pdf_path.exists():
            print(f"[{i+1}/{len(records)}] SKIP (file not found): {pdf_path}")
            continue
        try:
            text, stats = extract_clean_text(pdf_path)
        except Exception as e:
            print(f"[{i+1}/{len(records)}] FAILED {pdf_path.name}: {e}")
            results.append({**rec, "error": str(e)})
            continue

        out_path = TEXT_DIR / (pdf_path.stem + ".txt")
        out_path.write_text(text, encoding="utf-8")

        avg_chars_per_page = stats["char_count"] / max(stats["n_pages"], 1)
        if avg_chars_per_page < 100:
            low_text_flagged.append(pdf_path.name)

        results.append({**rec, "text_path": str(out_path), **stats})
        print(f"[{i+1}/{len(records)}] {pdf_path.name} -> {stats['char_count']} chars, {stats['n_pages']} pages")

    TEXT_METADATA_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print(f"\nDone. {len(results)} documents processed, cleaned text written to {TEXT_DIR}")
    if low_text_flagged:
        print(f"WARNING: {len(low_text_flagged)} documents have suspiciously low text density (possible scan, needs OCR):")
        for name in low_text_flagged:
            print(f"  - {name}")
    else:
        print("No low-text-density documents flagged.")


if __name__ == "__main__":
    main()
