
from pathlib import Path
from collections import defaultdict

import chromadb


class VectorStore:
    """
    Manage persistent vector storage using ChromaDB.
    """

    COLLECTION_NAME = "basic_rag_documents"

    def __init__(self):
        """Initialize persistent ChromaDB storage."""

        project_root = Path(__file__).resolve().parents[2]

        self.storage_path = (
            project_root / "data" / "chroma_db"
        )

        self.storage_path.mkdir(
            parents=True,
            exist_ok=True
        )

        self.client = chromadb.PersistentClient(
            path=str(self.storage_path)
        )

        self.collection = (
            self.client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"}
            )
        )

    def add_chunks(
            self,
            filename: str,
            chunks: list[str],
            embeddings: list[list[float]],
            document_id: str | None = None
        ) -> int:
        """
        Store document chunks and their embeddings.
        """

        if not chunks:
            return 0

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks and embeddings must match"
            )

        if any(not chunk.strip() for chunk in chunks):
            raise ValueError("Chunks cannot be empty")

        if any(
            len(embedding) != 384
            for embedding in embeddings
        ):
            raise ValueError(
                "Expected 384-dimensional embeddings"
            )

        import uuid

        ids = [
            str(uuid.uuid4())
            for _ in chunks
        ]

        metadatas = [
            {
                "filename": filename,
                "chunk_index": index,
                **(
                    {"document_id": document_id}
                    if document_id else {}
                )
            }
            for index in range(len(chunks))
        ]

        self.collection.add(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

        return len(ids)

    def get_collection_count(self) -> int:
        """Return the total number of stored chunks."""

        return self.collection.count()


    def delete_by_filename(self, filename: str) -> int:
        """
        Delete all chunks associated with a specific filename.
        """

        if not filename.strip():
            raise ValueError("Filename cannot be empty")

        existing_records = self.collection.get(
            where={"filename": filename},
            include=[]
        )

        record_ids = existing_records["ids"]

        if not record_ids:
            return 0

        self.collection.delete(ids=record_ids)

        return len(record_ids)


    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        max_distance: float = 0.35
    ) -> list[dict]:
        """
        Search for relevant document chunks and
        exclude results exceeding the maximum distance.
        """

        if len(query_embedding) != 384:
            raise ValueError(
                "Expected 384-dimensional query embedding"
            )

        if top_k <= 0:
            raise ValueError(
                "top_k must be greater than zero"
            )

        if not 0 <= max_distance <= 2:
            raise ValueError(
                "max_distance must be between 0 and 2"
            )

        collection_count = self.collection.count()

        if collection_count == 0:
            return []

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=min(top_k, collection_count),
            include=[
                "documents",
                "metadatas",
                "distances"
            ]
        )

        matches = []

        for index in range(len(results["ids"][0])):

            distance = results["distances"][0][index]

            # Keep only results within the distance threshold.
            if distance <= max_distance:
                matches.append({
                    "id": results["ids"][0][index],
                    "document": results["documents"][0][index],
                    "metadata": results["metadatas"][0][index],
                    "distance": distance
                })

        return matches


    def delete_by_document_id(self, document_id: str) -> int:
        """
        Delete all chunks belonging to a specific document.
        """

        if not document_id.strip():
            raise ValueError("Document ID cannot be empty")

        existing_records = self.collection.get(
            where={"document_id": document_id},
            include=[]
        )

        record_ids = existing_records["ids"]

        if not record_ids:
            return 0

        self.collection.delete(ids=record_ids)

        return len(record_ids)


    def get_document_summary(self) -> list[dict]:
        """
        Return a summary of stored documents
        and their chunk counts.
        """

        records = self.collection.get(
            include=["metadatas"]
        )

        document_summary = defaultdict(int)

        for metadata in records["metadatas"]:

            filename = metadata.get(
                "filename",
                "unknown"
            )

            document_id = metadata.get(
                "document_id",
                "unknown"
            )

            key = (filename, document_id)

            document_summary[key] += 1

        return [
            {
                "filename": filename,
                "document_id": document_id,
                "total_chunks": count
            }
            for (filename, document_id), count
            in sorted(document_summary.items())
        ]
