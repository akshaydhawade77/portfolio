
from fastembed import TextEmbedding


class EmbeddingService:
    """
    Generate document and query embeddings using FastEmbed.
    """

    MODEL_NAME = "BAAI/bge-small-en-v1.5"

    def __init__(self):
        """Load the embedding model."""
        self.model = TextEmbedding(
            model_name=self.MODEL_NAME
        )

    def encode_documents(
        self,
        texts: list[str]
    ) -> list[list[float]]:
        """
        Generate embeddings for document chunks.
        """

        if not texts:
            return []

        if any(not text.strip() for text in texts):
            raise ValueError("Document texts cannot be empty")

        embeddings = self.model.embed(texts)

        return [
            embedding.tolist()
            for embedding in embeddings
        ]

    def encode_queries(
        self,
        queries: list[str]
    ) -> list[list[float]]:
        """
        Generate embeddings for search queries.
        """

        if not queries:
            return []

        if any(not query.strip() for query in queries):
            raise ValueError("Search queries cannot be empty")

        embeddings = self.model.query_embed(queries)

        return [
            embedding.tolist()
            for embedding in embeddings
        ]
