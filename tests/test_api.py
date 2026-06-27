"""API: upload, chat (LLM mocked), documents, validation."""
import pytest
from fastapi.testclient import TestClient

from app import rag
from app.main import app
from tests.conftest import SAMPLE

client = TestClient(app)


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace the LLM so chat works without a running model."""
    def _stream(system, user, stats=None):
        if stats is not None:
            stats.update(prompt_tokens=42, completion_tokens=7, model="mock")
        yield "Mock "
        yield "answer."
    monkeypatch.setattr(rag, "stream_chat", _stream)


def _upload():
    with open(SAMPLE, "rb") as f:
        return client.post("/api/upload", files={"file": ("handbook.pdf", f, "application/pdf")})


def test_upload_indexes_pdf():
    r = _upload()
    assert r.status_code == 200
    body = r.json()
    assert body["chunks"] > 0 and body["filename"] == "handbook.pdf"


def test_upload_rejects_non_pdf():
    r = client.post("/api/upload", files={"file": ("x.txt", b"hello", "text/plain")})
    assert r.status_code == 400


def test_chat_streams_answer_sources_and_meta(fake_llm):
    _upload()
    r = client.post("/api/chat", json={"question": "How much annual leave?"})
    assert r.status_code == 200
    text = r.text
    assert "event: sources" in text
    assert "event: token" in text and "Mock" in text
    assert "event: meta" in text and "completion_tokens" in text


def test_chat_rejects_empty_question(fake_llm):
    r = client.post("/api/chat", json={"question": "   "})
    assert r.status_code == 400


def test_documents_listed_then_cleared():
    _upload()
    assert client.get("/api/documents").json()
    assert client.request("DELETE", "/api/documents").json()["cleared"] > 0
    assert client.get("/api/documents").json() == []
