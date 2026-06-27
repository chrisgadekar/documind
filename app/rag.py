"""RAG core: retrieve relevant chunks, build a grounded prompt, stream answer.

Supports multi-document scoping and short conversational memory so follow-up
questions ("what about sick leave?") resolve against earlier turns.
"""
import time
from collections.abc import Iterator

from . import vectorstore
from .llm import stream_chat

SYSTEM_PROMPT = (
    "You are DocuMind, a precise document assistant. Answer the user's question "
    "using ONLY the provided context passages. If the answer is not in the "
    "context, say you couldn't find it in the document. Do NOT invent page or "
    "section numbers — the exact source pages are shown to the user separately. "
    "Do not refer to the passages by number (e.g. avoid 'Passage 1'); just state "
    "the answer directly. Answer in clear prose or short bullet points. Be concise."
)

# How many recent turns of history to feed the model / use for retrieval.
HISTORY_TURNS = 4


def _retrieval_query(question: str, history: list[dict]) -> str:
    """Make follow-ups self-contained by prepending the last user turn, so a
    bare 'what about sick leave?' still retrieves the right context."""
    prev_user = [m["content"] for m in history if m.get("role") == "user"]
    if prev_user:
        return f"{prev_user[-1]} {question}"
    return question


def build_prompt(question: str, chunks: list[dict], history: list[dict]) -> str:
    context = "\n\n".join(
        f"[Passage {i + 1}]\n{c['text']}" for i, c in enumerate(chunks)
    )
    convo = ""
    recent = history[-HISTORY_TURNS * 2:]
    if recent:
        lines = [f"{m['role'].capitalize()}: {m['content']}" for m in recent]
        convo = "Conversation so far:\n" + "\n".join(lines) + "\n\n"
    return (
        f"{convo}Context passages:\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above:"
    )


def answer(
    question: str,
    doc_id: str | None = None,
    history: list[dict] | None = None,
) -> tuple[Iterator[str], list[dict], dict]:
    """Return (token_stream, sources, meta).

    `meta` holds retrieval timing + chunk count immediately, and is mutated with
    token counts/model once the stream is consumed (see `meta['stats']`)."""
    history = history or []
    t0 = time.perf_counter()
    chunks = vectorstore.query(_retrieval_query(question, history), doc_id=doc_id)
    retrieval_ms = int((time.perf_counter() - t0) * 1000)

    if not chunks:
        def empty() -> Iterator[str]:
            yield "No documents have been indexed yet. Upload a PDF first."
        return empty(), [], {"retrieval_ms": retrieval_ms, "chunks": 0, "stats": {}}

    prompt = build_prompt(question, chunks, history)
    sources = [
        {"filename": c["filename"], "page": c["page"], "score": c["score"], "text": c["text"]}
        for c in chunks
    ]
    stats: dict = {}
    meta = {"retrieval_ms": retrieval_ms, "chunks": len(chunks), "stats": stats}
    return stream_chat(SYSTEM_PROMPT, prompt, stats), sources, meta
