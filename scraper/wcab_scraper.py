"""
WCAB Decision Scraper — pilot corpus builder

Pulls California Workers' Compensation Appeals Board En Banc and
Significant Panel decisions from dir.ca.gov, downloads the source PDFs,
and writes a metadata index (JSON) alongside them.

This is a starting point, not a finished pipeline:
  - Network access from Claude's sandbox doesn't reach dir.ca.gov, so this
    is untested against the live site — run it in your own environment.
  - The listing pages are HTML with inline text + PDF links per decision;
    the parsing below is written against the structure observed on
    wcab_enbanc.htm and wcab_sigpaneldecisions.htm as of Sept 2026.
    Government sites redesign occasionally — if selectors come back empty,
    view-source the page and adjust the CSS selectors below.
  - PDF filenames aren't always self-describing (case names, dates), so
    the metadata JSON is what carries case name / date / citation into
    your ingestion pipeline — don't rely on filenames alone.

Usage:
    pip install requests beautifulsoup4
    python wcab_scraper.py

Output:
    ./wcab_corpus/pdfs/*.pdf
    ./wcab_corpus/metadata.json
"""

import json
import re
import time
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup

BASE = "https://www.dir.ca.gov"
SOURCES = {
    "en_banc": "/WCAB/wcab_enbanc.htm",
    "significant_panel": "/wcab/wcab_panel.htm",
}

OUT_DIR = Path("wcab_corpus")
PDF_DIR = OUT_DIR / "pdfs"
HEADERS = {"User-Agent": "Mozilla/5.0 (research/legal-tech corpus build)"}
REQUEST_DELAY_SECONDS = 1.0  # be a polite scraper against a public agency site


def fetch(url: str) -> BeautifulSoup:
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    return BeautifulSoup(resp.text, "html.parser")


def slugify(text: str, max_len: int = 80) -> str:
    text = re.sub(r"[^\w\s-]", "", text).strip().lower()
    text = re.sub(r"[\s_-]+", "-", text)
    return text[:max_len] or "untitled"


def extract_decisions(soup: BeautifulSoup, page_url: str, category: str):
    """
    Each decision on these listing pages is a PDF link followed by
    nearby text containing the case name, date, case number, and
    citation. We anchor on the PDF <a> tags and pull surrounding
    text as a best-effort metadata blob — refine per-field extraction
    once you see real output.
    """
    records = []
    for link in soup.find_all("a", href=True):
        href = link["href"]
        if not href.lower().endswith(".pdf"):
            continue

        pdf_url = urljoin(page_url, href)

        # Grab nearby text (the parent block) as a raw metadata blob.
        parent = link.find_parent(["p", "div", "li", "td"]) or link.parent
        context_text = parent.get_text(" ", strip=True) if parent else link.get_text(strip=True)

        records.append(
            {
                "category": category,
                "pdf_url": pdf_url,
                "source_page": page_url,
                "link_text": link.get_text(strip=True),
                "context_text": context_text,
            }
        )
    return records


def download_pdf(record: dict, index: int) -> str:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    name_hint = record["link_text"] or record["context_text"][:60]
    filename = f"{record['category']}_{index:04d}_{slugify(name_hint)}.pdf"
    dest = PDF_DIR / filename

    if dest.exists():
        return str(dest)

    resp = requests.get(record["pdf_url"], headers=HEADERS, timeout=60)
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return str(dest)


def main():
    all_records = []

    for category, path in SOURCES.items():
        page_url = urljoin(BASE, path)
        print(f"Fetching listing: {page_url}")
        soup = fetch(page_url)
        records = extract_decisions(soup, page_url, category)
        print(f"  found {len(records)} PDF links")
        all_records.extend(records)
        time.sleep(REQUEST_DELAY_SECONDS)

    print(f"\nDownloading {len(all_records)} PDFs...")
    for i, record in enumerate(all_records):
        try:
            local_path = download_pdf(record, i)
            record["local_path"] = local_path
            print(f"  [{i+1}/{len(all_records)}] {local_path}")
        except Exception as e:
            record["error"] = str(e)
            print(f"  [{i+1}/{len(all_records)}] FAILED: {record['pdf_url']} ({e})")
        time.sleep(REQUEST_DELAY_SECONDS)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "metadata.json", "w") as f:
        json.dump(all_records, f, indent=2)

    print(f"\nDone. {len(all_records)} records written to {OUT_DIR / 'metadata.json'}")


if __name__ == "__main__":
    main()
