"""OCR fallback for scanned / image-only PDFs.

Pages with no extractable text layer are rendered to images with pypdfium2
and read with RapidOCR (ONNX, CPU). Pure-pip, no system binaries required.
The engine is loaded lazily and reused across pages.
"""
from functools import lru_cache

import numpy as np
import pypdfium2 as pdfium

from .config import settings


@lru_cache(maxsize=1)
def _engine():
    from rapidocr_onnxruntime import RapidOCR
    return RapidOCR()


def ocr_pdf_page(pdf_path: str, page_index: int) -> str:
    """Render one PDF page to an image and OCR it. Returns extracted text."""
    pdf = pdfium.PdfDocument(pdf_path)
    try:
        page = pdf[page_index]
        bitmap = page.render(scale=settings.ocr_dpi / 72.0)
        image = np.asarray(bitmap.to_pil().convert("RGB"))
    finally:
        pdf.close()

    result, _ = _engine()(image)
    if not result:
        return ""
    # result rows are [box, text, confidence]
    return "\n".join(row[1] for row in result).strip()
