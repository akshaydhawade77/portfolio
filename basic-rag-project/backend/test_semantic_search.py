
from app.embeddings.embedding_service import EmbeddingService
from app.database.vector_store import VectorStore


def test_semantic_search():

    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    filename = "test_semantic_search.txt"

    # Sample document chunks
    chunks = [
        "Python is a popular programming language used for software development.",
        "FastAPI is a modern Python framework for building REST APIs.",
        "The solar system contains eight planets orbiting the Sun."
    ]

    try:
        # Step 1: Generate document embeddings
        document_embeddings = (
            embedding_service.encode_documents(chunks)
        )

        # Step 2: Store chunks and embeddings
        stored_count = vector_store.add_chunks(
            filename=filename,
            chunks=chunks,
            embeddings=document_embeddings
        )

        print("Stored chunks:", stored_count)

        # Step 3: Generate query embedding
        query = "Which Python framework is used to build REST APIs?"

        query_embedding = (
            embedding_service.encode_queries([query])[0]
        )

        # Step 4: Search for relevant chunks
        results = vector_store.search(
            query_embedding=query_embedding,
            top_k=2
        )

        print("\nSearch query:", query)
        print("\nSearch results:")

        for result in results:
            print("\nDocument:", result["document"])
            print("Metadata:", result["metadata"])
            print("Cosine distance:", result["distance"])

        assert len(results) == 2
        assert "FastAPI" in results[0]["document"]

        print("\nSemantic search test passed!")

    finally:
        # Remove temporary test records
        vector_store.delete_by_filename(filename)


if __name__ == "__main__":
    test_semantic_search()
