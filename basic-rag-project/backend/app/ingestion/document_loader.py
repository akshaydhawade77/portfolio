
from pathlib import Path
from io import BytesIO

from pypdf import PdfReader
from docx import Document


SUPPORTED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".docx"
}


def load_document(filename: str, content: bytes) -> str:

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported document format: {extension}"
        )

    if extension == ".pdf":
        return extract_pdf_text(content)

    if extension == ".txt":
        return extract_txt_text(content)

    if extension == ".docx":
        return extract_docx_text(content)

    raise ValueError("Unable to process document")


def extract_pdf_text(content: bytes) -> str:

    text_parts = []

    reader = PdfReader(BytesIO(content))

    for page in reader.pages:
        page_text = page.extract_text() or ""
        text_parts.append(page_text)

    return "\n".join(text_parts)


def extract_txt_text(content: bytes) -> str:

    return content.decode("utf-8-sig")


def extract_docx_text(content: bytes) -> str:

    document = Document(BytesIO(content))

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    return "\n".join(paragraphs)
