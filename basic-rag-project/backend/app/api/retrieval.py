
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.embeddings.embedding_service import EmbeddingService
from app.database.vector_store import VectorStore


router = APIRouter(
    prefix="/api",
    tags=["Document Retrieval"]
)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    max_distance: float = Field(default=0.35, ge=0, le=2)

# Initialize services once when the API module loads
embedding_service = EmbeddingService()
vector_store = VectorStore()


@router.post("/search")
async def search_documents(request: SearchRequest):

    query = request.query.strip()

    if not query:
        raise HTTPException(
            status_code=400,
            detail="Search query cannot be empty"
        )

    try:
        # Step 1: Generate query embedding
        query_embedding = embedding_service.encode_queries(
            [query]
        )[0]

        # Step 2: Retrieve relevant document chunks
        results = vector_store.search(
            query_embedding=query_embedding,
            top_k=request.top_k,
            max_distance=request.max_distance
        )

        # Step 3: Return search results
        return {
            "query": query,
            "total_results": len(results),
            "results": [
                {
                    "document": result["document"],
                    "metadata": result["metadata"],
                    "distance": result["distance"]
                }
                for result in results
            ]
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Document retrieval failed"
        ) from error
