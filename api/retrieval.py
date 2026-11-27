"""
Shared retrieval logic: embed a query with the same local model used
at index time, then do a cosine-similarity nearest-neighbor search
against Postgres/pgvector.
"""

import psycopg2

from sentence_transformers import SentenceTransformer

# Must match embed/build_index.py's EMBEDDING_MODEL_NAME and
# embed/schema.sql's chunks.embedding vector(384) — a mismatch here
# would silently return garbage similarity scores, not an error.
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"

DB_CONFIG = dict(
    host="localhost",
    port=5432,
    dbname="compendiumiq",
    user="postgres",
    password="compendiumiq_dev",
)

_model: SentenceTransformer | None = None


def get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def search_chunks(query: str, top_k: int = 8) -> list[dict]:
    model = get_model()
    query_vec = model.encode(query, normalize_embeddings=True).tolist()

    conn = psycopg2.connect(**DB_CONFIG)
    try:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT d.case_name, d.category, d.pdf_url, c.chunk_index, c.page_number, c.content,
                   1 - (c.embedding <=> %s::vector) AS similarity
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s
            """,
            (query_vec, query_vec, top_k),
        )
        rows = cur.fetchall()
    finally:
        conn.close()

    return [
        {
            "case_name": row[0],
            "category": row[1],
            "pdf_url": row[2],
            "chunk_index": row[3],
            "page_number": row[4],
            "content": row[5],
            "similarity": float(row[6]),
        }
        for row in rows
    ]
