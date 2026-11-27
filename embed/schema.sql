-- CompendiumIQ pilot schema — single-tenant, WCAB vertical only.
-- Run once against the compendiumiq database (pgvector extension
-- must already be created: CREATE EXTENSION IF NOT EXISTS vector;).

CREATE TABLE IF NOT EXISTS documents (
    id             SERIAL PRIMARY KEY,
    category       TEXT NOT NULL,          -- 'en_banc' | 'significant_panel'
    case_name      TEXT NOT NULL,
    pdf_url        TEXT NOT NULL UNIQUE,
    source_page    TEXT NOT NULL,
    local_pdf_path TEXT,
    text_path      TEXT,
    n_pages        INTEGER,
    char_count     INTEGER,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Embedding dimension (384) matches BAAI/bge-small-en-v1.5, the local
-- sentence-transformers model used by embed/build_index.py. If the
-- embedding model changes, this column's dimension must change too —
-- there is no migration for that here, just drop/recreate chunks.
CREATE TABLE IF NOT EXISTS chunks (
    id            SERIAL PRIMARY KEY,
    document_id   INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index   INTEGER NOT NULL,
    page_number   INTEGER,        -- 1-indexed PDF page this chunk starts on; NULL for pre-migration rows
    content       TEXT NOT NULL,
    embedding     vector(384) NOT NULL,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);
