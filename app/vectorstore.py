"""ChromaDB-backed vector store using Chroma's built-in local embeddings.

The default embedding function is all-MiniLM-L6-v2 (ONNX) — runs locally,
free, no API key and no PyTorch required.
"""
import chromadb

from .config import settings
from .ingest import Chunk

_client = chromadb.PersistentClient(path=settings.chroma_dir)
_collection = _client.get_or_create_collection(
    name=settings.collection_name,
    metadata={"hnsw:space": "cosine"},
)


def add_document(doc_id: str, filename: str, chunks: list[Chunk]) -> int:
    """Embed and store all chunks of a document. Returns chunk count."""
    if not chunks:
        return 0
    _collection.add(
        ids=[f"{doc_id}:{c.index}" for c in chunks],
        documents=[c.text for c in chunks],
        metadatas=[
            {"doc_id": doc_id, "filename": filename, "page": c.page}
            for c in chunks
        ],
    )
    return len(chunks)


def query(question: str, doc_id: str | None = None, top_k: int | None = None) -> list[dict]:
    """Return the top-k most relevant chunks, optionally scoped to one doc."""
    where = {"doc_id": doc_id} if doc_id else None
    res = _collection.query(
        query_texts=[question],
        n_results=top_k or settings.top_k,
        where=where,
    )
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    out = []
    for text, meta, dist in zip(docs, metas, dists):
        out.append({
            "text": text,
            "filename": meta.get("filename", "?"),
            "page": meta.get("page", "?"),
            "score": round(1 - dist, 3),  # cosine distance -> similarity
        })
    return out


def clear() -> int:
    """Remove all indexed documents. Returns how many chunks were removed."""
    global _collection
    existing = _collection.count()
    _client.delete_collection(settings.collection_name)
    _collection = _client.get_or_create_collection(
        name=settings.collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    return existing


def list_documents() -> list[dict]:
    """Summarise stored documents (filename + chunk count)."""
    data = _collection.get(include=["metadatas"])
    counts: dict[str, dict] = {}
    for meta in data.get("metadatas", []):
        did = meta.get("doc_id")
        if did not in counts:
            counts[did] = {"doc_id": did, "filename": meta.get("filename"), "chunks": 0}
        counts[did]["chunks"] += 1
    return list(counts.values())
