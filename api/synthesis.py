"""
LLM synthesis over retrieved WCAB decision chunks, via Claude.

Grounded-answer prompt: the model is instructed to answer only from
the provided excerpts and to cite the case name for any claim, rather
than drawing on outside legal knowledge — this is a precedent-lookup
tool, not a general legal-advice chatbot, and hallucinated citations
are the single worst failure mode for this product.

Supports multi-turn conversation (see /chat in api/main.py): a cheap
query-rewrite pass turns a context-dependent follow-up ("what about
for significant panel decisions?") into a standalone retrieval query
before hitting pgvector, since raw follow-ups on their own often
retrieve poorly.
"""

import os
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent / ".env")

MODEL = "claude-sonnet-5"
REWRITE_MODEL = "claude-haiku-4-5-20251001"  # cheap/fast, this is a small mechanical task

SYSTEM_PROMPT = """You are a legal research assistant for California Workers' \
Compensation Appeals Board (WCAB) precedent. You are given excerpts from real \
En Banc and Significant Panel decisions retrieved for the user's latest question.

Rules:
- Answer using ONLY the provided excerpts. Do not draw on outside legal \
knowledge, and never invent a holding, statute citation, or fact that isn't \
in the excerpts.
- Cite the case name for any claim drawn from it, e.g. "(Dianne Benson)".
- If the excerpts don't actually answer the question, say so plainly instead \
of guessing or generalizing.
- Respond in plain text only — no markdown (no **bold**, no # headers, no \
bullet-point asterisks). Use paragraph breaks and dashes for lists if needed. \
The UI renders this as plain text, so markdown syntax would show up literally.
- You may refer back to earlier turns in the conversation for continuity, but \
any new legal claim must still be grounded in the excerpts provided for this turn."""

REWRITE_SYSTEM_PROMPT = """You rewrite a user's latest follow-up question into a \
standalone search query for a California WCAB case-law search engine, using the \
conversation so far for context. Output ONLY the rewritten query text — no \
preamble, no quotes, no explanation. If the latest question is already \
standalone, output it unchanged (lightly cleaned up if needed)."""


def _client() -> anthropic.Anthropic:
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set — synthesis requires it.")
    return anthropic.Anthropic(api_key=api_key)


def _extract_text(message: anthropic.types.Message) -> str:
    """message.content[0] isn't reliably the text block — a ThinkingBlock
    (or other non-text block) can come first, e.g. with extended thinking
    enabled. Find the actual text block instead of assuming index 0."""
    for block in message.content:
        if block.type == "text":
            return block.text
    raise RuntimeError("Claude response contained no text block")


def _build_context(chunks: list[dict]) -> str:
    return "\n\n---\n\n".join(
        f"[{c['case_name']} — {c['category']}, page {c.get('page_number') or '?'}]\n{c['content']}"
        for c in chunks
    )


def synthesize(query: str, chunks: list[dict]) -> str:
    """Single-shot synthesis — no conversation history. Used by /search."""
    client = _client()
    context = _build_context(chunks)

    message = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Question: {query}\n\nRetrieved excerpts:\n\n{context}",
            }
        ],
    )
    return _extract_text(message)


def rewrite_query(history: list[dict], latest_question: str) -> str:
    """Turn a context-dependent follow-up into a standalone retrieval query.
    `history` is prior turns only (role/content dicts), not including the
    latest question. Falls back to the raw question on any history-less case."""
    if not history:
        return latest_question

    client = _client()

    transcript = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history)
    message = client.messages.create(
        model=REWRITE_MODEL,
        max_tokens=200,
        system=REWRITE_SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Conversation so far:\n{transcript}\n\nLatest question: {latest_question}",
            }
        ],
    )
    rewritten = _extract_text(message).strip()
    return rewritten or latest_question


def synthesize_chat(history: list[dict], latest_question: str, chunks: list[dict]) -> str:
    """Multi-turn synthesis. `history` is prior turns (role/content dicts,
    already excluding the latest user question) — prior assistant answers
    are trusted as-is; only the current turn gets fresh retrieved excerpts
    attached, since that's the evidence actually being asked about now."""
    client = _client()
    context = _build_context(chunks)

    messages = list(history) + [
        {
            "role": "user",
            "content": f"Question: {latest_question}\n\nRetrieved excerpts:\n\n{context}",
        }
    ]

    message = client.messages.create(
        model=MODEL,
        max_tokens=1024,
        system=SYSTEM_PROMPT,
        messages=messages,
    )
    return _extract_text(message)
