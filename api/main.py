"""
CompendiumIQ pilot search API — WCAB precedent semantic search + synthesis.

Usage:
    pip install fastapi uvicorn psycopg2-binary sentence-transformers anthropic
    export ANTHROPIC_API_KEY=sk-ant-...
    python main.py
    # then: curl -s localhost:8000/search -X POST -H 'content-type: application/json' \
    #         -d '{"query": "apportionment to a prior injury"}' | jq
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from retrieval import search_chunks
from synthesis import rewrite_query, synthesize, synthesize_chat

UI_DIR = Path(__file__).parent.parent / "ui"

app = FastAPI(title="CompendiumIQ WCAB Search (pilot)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # pilot only — tighten before any real deployment
    allow_methods=["*"],
    allow_headers=["*"],
)


class SearchRequest(BaseModel):
    query: str
    top_k: int = 8
    synthesize: bool = True


class Source(BaseModel):
    case_name: str
    category: str
    pdf_url: str
    chunk_index: int
    page_number: int | None
    content: str
    similarity: float


class SearchResponse(BaseModel):
    query: str
    answer: str | None
    sources: list[Source]


class ChatMessage(BaseModel):
    role: str  # "user" | "assistant"
    content: str


class ChatRequest(BaseModel):
    messages: list[ChatMessage]  # full history, latest user message last
    top_k: int = 6


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    rewritten_query: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    if not req.query.strip():
        raise HTTPException(400, "query must not be empty")

    chunks = search_chunks(req.query, top_k=req.top_k)

    answer = None
    if req.synthesize and chunks:
        try:
            answer = synthesize(req.query, chunks)
        except RuntimeError as e:
            raise HTTPException(503, str(e))

    return SearchResponse(query=req.query, answer=answer, sources=chunks)


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    if not req.messages or req.messages[-1].role != "user":
        raise HTTPException(400, "the last message must be from the user")

    latest_question = req.messages[-1].content
    if not latest_question.strip():
        raise HTTPException(400, "message must not be empty")

    history = [m.model_dump() for m in req.messages[:-1]]

    try:
        standalone_query = rewrite_query(history, latest_question)
        chunks = search_chunks(standalone_query, top_k=req.top_k)
        answer = synthesize_chat(history, latest_question, chunks)
    except RuntimeError as e:
        raise HTTPException(503, str(e))

    return ChatResponse(answer=answer, sources=chunks, rewritten_query=standalone_query)


# Mounted last so it only catches paths not already matched above (e.g. "/").
app.mount("/", StaticFiles(directory=str(UI_DIR), html=True), name="ui")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
