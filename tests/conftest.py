"""Test config: point storage at a throwaway dir BEFORE app modules import."""
import os
import tempfile

_TMP = tempfile.mkdtemp(prefix="documind-test-")
os.environ["CHROMA_DIR"] = os.path.join(_TMP, "chroma")
os.environ["UPLOAD_DIR"] = os.path.join(_TMP, "uploads")
os.environ["COLLECTION_NAME"] = "documind_test"
os.environ["OCR_ENABLED"] = "false"  # keep tests fast; OCR has its own path

import pytest  # noqa: E402

from pathlib import Path  # noqa: E402

SAMPLE = Path(__file__).resolve().parent.parent / "samples" / "acme_employee_handbook.pdf"


@pytest.fixture(autouse=True)
def clean_store():
    """Start every test with an empty vector store."""
    from app import vectorstore
    vectorstore.clear()
    yield
    vectorstore.clear()
