"""FastAPI app: upload PDFs, ask questions, stream grounded answers."""
import json
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import rag, vectorstore
from .config import BASE_DIR, settings
from .ingest import chunk_pdf

app = FastAPI(title="DocuMind", description="RAG Document Q&A Assistant")

STATIC_DIR = BASE_DIR / "static"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok", "provider": settings.llm_provider}


@app.get("/api/documents")
def documents() -> list[dict]:
    return vectorstore.list_documents()


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)) -> dict:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(400, "Please upload a PDF file.")

    doc_id = uuid.uuid4().hex[:12]
    dest = Path(settings.upload_dir) / f"{doc_id}.pdf"
    dest.write_bytes(await file.read())

    chunks = chunk_pdf(str(dest))
    if not chunks:
        raise HTTPException(422, "No extractable text found in this PDF.")

    n = vectorstore.add_document(doc_id, file.filename, chunks)
    return {"doc_id": doc_id, "filename": file.filename, "chunks": n}


class Turn(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    question: str
    doc_id: str | None = None
    history: list[Turn] = []


@app.post("/api/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    if not req.question.strip():
        raise HTTPException(400, "Question is empty.")

    history = [t.model_dump() for t in req.history]
    token_stream, sources, meta = rag.answer(
        req.question, doc_id=req.doc_id, history=history
    )

    def sse() -> object:
        yield f"event: sources\ndata: {json.dumps(sources)}\n\n"
        t0 = time.perf_counter()
        for token in token_stream:
            yield f"event: token\ndata: {json.dumps(token)}\n\n"
        gen_ms = int((time.perf_counter() - t0) * 1000)
        stats = meta.get("stats", {})
        payload = {
            "retrieval_ms": meta.get("retrieval_ms"),
            "generation_ms": gen_ms,
            "chunks": meta.get("chunks"),
            "prompt_tokens": stats.get("prompt_tokens"),
            "completion_tokens": stats.get("completion_tokens"),
            "model": stats.get("model"),
        }
        yield f"event: meta\ndata: {json.dumps(payload)}\n\n"
        yield "event: done\ndata: {}\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


@app.delete("/api/documents")
def clear_documents() -> dict:
    n = vectorstore.clear()
    return {"cleared": n}


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
