
from app.ingestion.document_loader import load_document
from app.ingestion.text_cleaner import clean_text
from app.ingestion.text_chunker import split_text


def process_document(
    filename: str,
    content: bytes,
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> dict:
    """
    Execute the complete document ingestion pipeline.

    1. Load document
    2. Extract text
    3. Clean text
    4. Split text into chunks
    """

    # Step 1: Extract document text
    raw_text = load_document(filename, content)

    # Step 2: Clean extracted text
    cleaned_text = clean_text(raw_text)

    if not cleaned_text:
        raise ValueError(
            "Document does not contain extractable text"
        )

    # Step 3: Generate chunks
    chunks = split_text(
        cleaned_text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    return {
        "filename": filename,
        "total_characters": len(cleaned_text),
        "total_chunks": len(chunks),
        "chunks": chunks
    }
