# CompendiumIQ

AI precedent search for California workers' compensation. Ask a question in plain English and get an answer grounded in real WCAB decisions, with citations that link to the exact page of the source PDF.

Built for workers' comp attorneys and claims professionals who today search decisions by hand with Ctrl+F and folders of PDFs.

## What it does

- **Semantic search** over 190 California WCAB En Banc and Significant Panel decisions (3,475 indexed passages).
- **Grounded answers.** Claude answers only from the retrieved excerpts, cites case names, and says so when the excerpts don't answer the question. Hallucinated case law is treated as the worst possible failure.
- **Page-level citations.** Every source links to `pdf_url#page=N`, so a reader can verify a claim in seconds instead of skimming a 40-page opinion.
- **Multi-turn chat.** Follow-up questions are rewritten into standalone retrieval queries before search, so context-dependent questions still retrieve the right cases.

## Architecture

```
dir.ca.gov PDFs
   -> scraper/      download + metadata (193 PDFs, deduped to 190 docs)
   -> clean/        text extraction, strip pleading-paper line numbers, keep page markers
   -> embed/        paragraph chunking (~1,200 chars, 1-paragraph overlap)
                    BAAI/bge-small-en-v1.5 embeddings -> PostgreSQL + pgvector (HNSW, cosine)
   -> api/          FastAPI: /chat and /search
                    query rewrite (Claude Haiku) -> vector search -> grounded synthesis (Claude Sonnet)
   -> ui/           single-file chat UI served by FastAPI
```

**Stack:** Python, FastAPI, PostgreSQL + pgvector, sentence-transformers, Anthropic Claude API, vanilla HTML/CSS/JS.

## Run it locally

Requirements: Python 3.11+, Docker, an Anthropic API key.

```bash
# 1. Database (Postgres 16 + pgvector)
docker run -d --name compendiumiq-pg -p 5432:5432 \
  -e POSTGRES_PASSWORD=compendiumiq_dev -e POSTGRES_DB=compendiumiq \
  pgvector/pgvector:pg16

# 2. Dependencies and API key
pip install -r requirements.txt
cp .env.example .env   # then add your ANTHROPIC_API_KEY

# 3. Build the corpus and index
python scraper/wcab_scraper.py
python clean/clean_text.py
psql -h localhost -U postgres -d compendiumiq -f embed/schema.sql
python embed/build_index.py

# 4. Start the app
cd api && python main.py
# open http://localhost:8000
```

The database password above is a local development default only.

## API

| Method | Path | Body | Returns |
| --- | --- | --- | --- |
| POST | `/chat` | `{messages: [...]}` | `{answer, sources[]}` |
| POST | `/search` | `{query, top_k, synthesize}` | `{answer, sources[]}` |
| GET | `/health` | none | status |

Each source includes case name, decision type, similarity score, excerpt, page number and a link to the original PDF.

## Data

All source documents are public records published by the California Division of Workers' Compensation at [dir.ca.gov/wcab](https://www.dir.ca.gov/wcab/). The PDFs and extracted text are not committed to this repo; the scraper downloads them.

## Status

Working pilot, verified end to end. Next: hosted demo and validation with practicing workers' comp attorneys.

## Author

Ken Bosworth · [LinkedIn](https://www.linkedin.com/in/kenneth-bosworth-62497213/)
