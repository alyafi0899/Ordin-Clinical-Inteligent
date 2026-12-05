from io import BytesIO
from pathlib import Path


MAX_DOCUMENT_CHARS = 16000
SUPPORTED_DOCUMENT_EXTENSIONS = {".docx", ".md", ".pdf", ".txt"}


class DocumentReadError(ValueError):
    pass


def _limit_text(text: str) -> str:
    text = text.strip()
    if len(text) > MAX_DOCUMENT_CHARS:
        return text[:MAX_DOCUMENT_CHARS] + "\n[Document text truncated.]"
    return text


def _extract_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as error:
        raise DocumentReadError(
            "PDF attachments require pypdf. Install project dependencies with "
            r".\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt."
        ) from error

    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise DocumentReadError("Password-protected PDFs are not supported.")

    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _extract_docx(data: bytes) -> str:
    try:
        from docx import Document
    except ImportError as error:
        raise DocumentReadError(
            "DOCX attachments require python-docx. Install project dependencies "
            r"with .\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt."
        ) from error

    document = Document(BytesIO(data))
    parts = [paragraph.text for paragraph in document.paragraphs if paragraph.text.strip()]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def extract_document_text(filename: str, data: bytes) -> str:
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_DOCUMENT_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_DOCUMENT_EXTENSIONS))
        raise DocumentReadError(f"Unsupported document type. Use: {supported}.")

    if extension in {".txt", ".md"}:
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise DocumentReadError(
                "Text documents must use UTF-8 encoding."
            ) from error
    elif extension == ".pdf":
        text = _extract_pdf(data)
    else:
        text = _extract_docx(data)

    text = _limit_text(text)
    if not text:
        if extension == ".pdf":
            raise DocumentReadError(
                "No selectable text was found in the PDF. Scanned PDFs need OCR."
            )
        raise DocumentReadError("No readable text was found in the document.")
    return text
