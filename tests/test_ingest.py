"""Ingestion: PDF -> page-aware overlapping chunks."""
from app.ingest import chunk_pdf
from tests.conftest import SAMPLE


def test_chunks_have_text_and_pages():
    chunks = chunk_pdf(str(SAMPLE))
    assert chunks, "expected at least one chunk"
    assert all(c.text.strip() for c in chunks), "no empty chunks"
    pages = {c.page for c in chunks}
    assert pages == {1, 2, 3}, f"expected pages 1-3, got {sorted(pages)}"


def test_chunk_indexes_are_sequential():
    chunks = chunk_pdf(str(SAMPLE))
    assert [c.index for c in chunks] == list(range(len(chunks)))
