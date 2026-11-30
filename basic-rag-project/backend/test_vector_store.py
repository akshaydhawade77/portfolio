
from app.database.vector_store import VectorStore


def test_vector_store():

    store = VectorStore()

    test_chunks = [
        "Python is a programming language.",
        "FastAPI is a Python web framework."
    ]

    # Temporary test vectors
    test_embeddings = [
        [0.1] * 384,
        [0.2] * 384
    ]

    stored_count = store.add_chunks(
        filename="test_document.txt",
        chunks=test_chunks,
        embeddings=test_embeddings
    )

    print("Stored chunks:", stored_count)
    print("Total collection count:",
          store.get_collection_count())


if __name__ == "__main__":
    test_vector_store()
