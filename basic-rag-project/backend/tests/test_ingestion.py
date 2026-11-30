
import pytest

from fastapi.testclient import TestClient

from app.ingestion.text_cleaner import clean_text
from app.ingestion.text_chunker import split_text
from app.ingestion.pipeline import process_document

from app.main import app
from app.api import ingestion as ingestion_api

def test_text_cleaner():

    input_text = "Hello    World\n\n\nRAG Project"

    result = clean_text(input_text)

    assert result == "Hello World\n\nRAG Project"


def test_empty_text_chunker():

    result = split_text("")

    assert result == []


def test_chunker():

    text = "A" * 1200

    chunks = split_text(
        text,
        chunk_size=500,
        chunk_overlap=100
    )

    assert len(chunks) == 3
    assert len(chunks[0]) == 500
    assert len(chunks[1]) == 500
    assert len(chunks[2]) == 400


def test_chunker_invalid_parameters():

    with pytest.raises(ValueError):
        split_text(
            "Hello World",
            chunk_size=100,
            chunk_overlap=100
        )


def test_txt_document_pipeline():

    content = (
        b"This is a basic RAG learning project. "
        b"We are implementing document ingestion."
    )

    result = process_document(
        filename="sample.txt",
        content=content,
        chunk_size=30,
        chunk_overlap=5
    )

    assert result["filename"] == "sample.txt"
    assert result["total_characters"] > 0
    assert result["total_chunks"] > 0
    assert len(result["chunks"]) == result["total_chunks"]

def test_document_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ingestion_api,
        "DOCUMENT_STORAGE_DIR",
        tmp_path
    )

    client = TestClient(app)
    content = b"This is a sample document for RAG."

    response = client.post(
        "/api/documents/upload",
        files={
            "file": (
                "sample.txt",
                content,
                "text/plain"
            )
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["filename"] == "sample.txt"
    assert data["status"] == "processed"
    assert data["total_chunks"] > 0

    saved_files = list(tmp_path.iterdir())

    assert len(saved_files) == 1
    assert saved_files[0].read_bytes() == content