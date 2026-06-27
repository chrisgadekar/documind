"""Vector store: embed, store, similarity search, scope, clear."""
from app import vectorstore
from app.ingest import chunk_pdf
from tests.conftest import SAMPLE


def _index():
    return vectorstore.add_document("doc1", "handbook.pdf", chunk_pdf(str(SAMPLE)))


def test_add_and_query_returns_relevant_chunk():
    _index()
    hits = vectorstore.query("How much annual leave do employees get?")
    assert hits
    assert "annual leave" in " ".join(h["text"].lower() for h in hits)
    assert 0.0 <= hits[0]["score"] <= 1.0


def test_query_scoped_to_document():
    _index()
    hits = vectorstore.query("expense approval", doc_id="doc1")
    assert all(h["filename"] == "handbook.pdf" for h in hits)
    assert not vectorstore.query("anything", doc_id="missing-doc")


def test_list_and_clear():
    _index()
    docs = vectorstore.list_documents()
    assert docs and docs[0]["doc_id"] == "doc1"
    removed = vectorstore.clear()
    assert removed > 0
    assert vectorstore.list_documents() == []
