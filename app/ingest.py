"""PDF ingestion: extract text per page and split into overlapping chunks."""
from dataclasses import dataclass

import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import settings


@dataclass
class Chunk:
    text: str
    page: int
    index: int


_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def extract_pages(pdf_path: str) -> list[tuple[int, str]]:
    """Return [(page_number, text), ...] for every page that has text.

    Pages with no extractable text layer (scanned images) fall back to OCR
    when settings.ocr_enabled is True.
    """
    pages: list[tuple[int, str]] = []
    needs_ocr: list[int] = []  # 0-based page indexes with no text layer

    with pdfplumber.open(pdf_path) as pdf:
        for idx, page in enumerate(pdf.pages):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append((idx + 1, text))
            else:
                needs_ocr.append(idx)

    if needs_ocr and settings.ocr_enabled:
        from .ocr import ocr_pdf_page  # lazy import; heavy deps
        for idx in needs_ocr[: settings.ocr_max_pages]:
            text = ocr_pdf_page(pdf_path, idx).strip()
            if text:
                pages.append((idx + 1, text))

    pages.sort(key=lambda p: p[0])
    return pages


def chunk_pdf(pdf_path: str) -> list[Chunk]:
    """Extract a PDF and split it into page-aware, overlapping chunks."""
    chunks: list[Chunk] = []
    counter = 0
    for page_no, text in extract_pages(pdf_path):
        for piece in _splitter.split_text(text):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(Chunk(text=piece, page=page_no, index=counter))
            counter += 1
    return chunks
