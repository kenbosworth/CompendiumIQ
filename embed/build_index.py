"""
WCAB Chunk + Embed pipeline stage

Reads the cleaned per-document text produced by clean/clean_text.py,
splits each document into overlapping paragraph-based chunks, embeds
each chunk with a local sentence-transformers model (no API key / no
per-token cost — see CLAUDE.md for why a local model was chosen for
this pilot stage), and loads documents + chunks into Postgres/pgvector
(running locally in Docker — see embed/README.md or CLAUDE.md for the
container setup).

Input:  ../scraper/wcab_corpus/text_metadata.json
        ../scraper/wcab_corpus/text/*.txt
Output: rows in the `documents` and `chunks` tables (schema.sql)

Usage:
    pip install psycopg2-binary sentence-transformers
    # Postgres/pgvector must already be running with schema.sql applied:
    #   docker exec -i compendiumiq-pg psql -U postgres -d compendiumiq < schema.sql
    python build_index.py
"""

import json
import re
from pathlib import Path

import psycopg2
import psycopg2.extras
from sentence_transformers import SentenceTransformer

CORPUS_DIR = Path(__file__).parent.parent / "scraper" / "wcab_corpus"
TEXT_METADATA_PATH = CORPUS_DIR / "text_metadata.json"

EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"  # 384-dim, must match schema.sql
CHUNK_TARGET_CHARS = 1200     # ~300 tokens, a reasonable retrieval-unit size
CHUNK_OVERLAP_PARAGRAPHS = 1  # carry the last paragraph into the next chunk for context continuity

DB_CONFIG = dict(
    host="localhost",
    port=5432,
    dbname="compendiumiq",
    user="postgres",
    password="compendiumiq_dev",
)


# Must match clean/clean_text.py's PAGE_MARKER_FORMAT ("----- PAGE {n} -----").
PAGE_MARKER_RE = re.compile(r"^-{5}\s*PAGE\s+(\d+)\s*-{5}$")


def chunk_text(text: str, target_chars: int = CHUNK_TARGET_CHARS) -> list[tuple[int | None, str]]:
    """Greedily pack paragraphs into chunks up to ~target_chars, carrying
    the last paragraph of each chunk into the next as overlap so a
    retrieved chunk isn't missing the sentence right before its start.

    Returns (page_number, chunk_text) pairs — page_number is the PDF
    page the chunk's first real content paragraph appeared on (None if
    the source text has no page markers, e.g. pre-migration text)."""
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not raw_paragraphs:
        return []

    # Strip out page-marker paragraphs, tagging each real paragraph with
    # the page it falls on.
    tagged: list[tuple[int | None, str]] = []
    current_page = None
    for para in raw_paragraphs:
        m = PAGE_MARKER_RE.match(para)
        if m:
            current_page = int(m.group(1))
            continue
        tagged.append((current_page, para))

    if not tagged:
        return []

    chunks: list[tuple[int | None, str]] = []
    current: list[tuple[int | None, str]] = []
    current_len = 0

    for page, para in tagged:
        if current and current_len + len(para) > target_chars:
            chunk_page = current[0][0]
            chunks.append((chunk_page, "\n\n".join(t for _, t in current)))
            current = current[-CHUNK_OVERLAP_PARAGRAPHS:] if CHUNK_OVERLAP_PARAGRAPHS else []
            current_len = sum(len(t) for _, t in current)
        current.append((page, para))
        current_len += len(para)

    if current:
        chunk_page = current[0][0]
        chunks.append((chunk_page, "\n\n".join(t for _, t in current)))

    return chunks


def main():
    if not TEXT_METADATA_PATH.exists():
        raise SystemExit(f"Missing {TEXT_METADATA_PATH} — run clean/clean_text.py first.")

    records = json.loads(TEXT_METADATA_PATH.read_text())

    print(f"Loading embedding model {EMBEDDING_MODEL_NAME}...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    conn = psycopg2.connect(**DB_CONFIG)
    conn.autocommit = False
    cur = conn.cursor()

    total_chunks = 0
    skipped = 0

    for i, rec in enumerate(records):
        text_path = rec.get("text_path")
        if not text_path or not Path(text_path).exists():
            print(f"[{i+1}/{len(records)}] SKIP (no cleaned text): {rec.get('pdf_url')}")
            skipped += 1
            continue

        text = Path(text_path).read_text(encoding="utf-8")
        page_and_pieces = chunk_text(text)
        pieces = [content for _, content in page_and_pieces]
        if not pieces:
            print(f"[{i+1}/{len(records)}] SKIP (no chunks produced, empty text): {rec.get('pdf_url')}")
            skipped += 1
            continue

        cur.execute(
            """
            INSERT INTO documents (category, case_name, pdf_url, source_page, local_pdf_path, text_path, n_pages, char_count)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (pdf_url) DO UPDATE SET
                case_name = EXCLUDED.case_name,
                text_path = EXCLUDED.text_path,
                n_pages = EXCLUDED.n_pages,
                char_count = EXCLUDED.char_count
            RETURNING id
            """,
            (
                rec["category"],
                rec.get("link_text") or rec.get("case_name") or "Untitled",
                rec["pdf_url"],
                rec["source_page"],
                rec.get("local_path"),
                text_path,
                rec.get("n_pages"),
                rec.get("char_count"),
            ),
        )
        document_id = cur.fetchone()[0]

        # Re-embedding a document: clear its old chunks first so we don't
        # accumulate stale rows if chunk boundaries change between runs.
        cur.execute("DELETE FROM chunks WHERE document_id = %s", (document_id,))

        embeddings = model.encode(pieces, normalize_embeddings=True, show_progress_bar=False)

        rows = [
            (document_id, idx, page_num, piece, embedding.tolist())
            for idx, ((page_num, piece), embedding) in enumerate(zip(page_and_pieces, embeddings))
        ]
        psycopg2.extras.execute_values(
            cur,
            "INSERT INTO chunks (document_id, chunk_index, page_number, content, embedding) VALUES %s",
            rows,
            template="(%s, %s, %s, %s, %s)",
        )

        total_chunks += len(pieces)
        print(f"[{i+1}/{len(records)}] doc_id={document_id} '{rec.get('link_text')}' -> {len(pieces)} chunks")

        conn.commit()

    cur.close()
    conn.close()

    print(f"\nDone. {len(records) - skipped}/{len(records)} documents embedded, {total_chunks} total chunks, {skipped} skipped.")


if __name__ == "__main__":
    main()
