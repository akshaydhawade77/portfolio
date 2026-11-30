
from app.ingestion.text_chunker import split_text


def test_empty_text():
    assert split_text("") == []
    assert split_text("   ") == []


def test_sentence_aware_chunking():
    text = (
        "Python is a programming language. "
        "FastAPI is a Python web framework. "
        "ChromaDB is a vector database. "
    ) * 5

    chunks = split_text(
        text,
        chunk_size=100,
        chunk_overlap=20
    )

    assert len(chunks) > 1

    for chunk in chunks[:-1]:
        assert chunk.endswith((".", "!", "?"))


def test_word_boundary_fallback():
    text = "Python programming language " * 20

    chunks = split_text(
        text,
        chunk_size=100,
        chunk_overlap=20
    )

    assert len(chunks) > 1

    for chunk in chunks:
        assert not chunk.startswith(" ")
        assert not chunk.endswith(" ")


def test_character_fallback_without_spaces():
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


def test_invalid_chunk_parameters():
    import pytest

    with pytest.raises(ValueError):
        split_text("Hello", chunk_size=0)

    with pytest.raises(ValueError):
        split_text("Hello", chunk_overlap=-1)

    with pytest.raises(ValueError):
        split_text(
            "Hello",
            chunk_size=100,
            chunk_overlap=100
        )


def test_chunks_preserve_all_text():
    text = (
        "Python is useful. "
        "FastAPI builds APIs. "
        "ChromaDB stores vectors."
    )

    chunks = split_text(
        text,
        chunk_size=40,
        chunk_overlap=10
    )

    assert chunks

    # Every original non-whitespace character must
    # appear in at least one generated chunk.
    combined = "".join(chunks)

    for character in text:
        if not character.isspace():
            assert character in combined
