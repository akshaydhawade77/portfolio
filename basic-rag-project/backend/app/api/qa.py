
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.embeddings.embedding_service import EmbeddingService
from app.database.vector_store import VectorStore
from app.llm.ollama_service import OllamaService


router = APIRouter(
    prefix="/api",
    tags=["Question Answering"]
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    max_distance: float = Field(default=0.35, ge=0, le=2)


# Initialize services once when the API module loads
embedding_service = EmbeddingService()
vector_store = VectorStore()
ollama_service = OllamaService()


@router.post("/ask")
async def ask_question(request: AskRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(
            status_code=400,
            detail="Question cannot be empty"
        )

    try:
        # Step 1: Generate question embedding
        query_embedding = embedding_service.encode_queries(
            [question]
        )[0]

        # Step 2: Retrieve relevant document chunks
        results = vector_store.search(
            query_embedding=query_embedding,
            top_k=request.top_k,
            max_distance=request.max_distance
        )

        # Step 3: Abstain if no relevant documents are found
        if not results:
            return {
                "question": question,
                "answer": "I could not find the answer in the provided documents.",
                "total_sources": 0,
                "sources": []
            }

        # Step 4: Prepare context from retrieved chunks
        context_parts = []

        for index, result in enumerate(results, start=1):
            metadata = result.get("metadata", {})

            context_parts.append(
                f"Source {index}:\n"
                f"Filename: {metadata.get('filename', 'Unknown')}\n"
                f"Chunk:\n{result['document']}"
            )

        context = "\n\n".join(context_parts)

        # Step 5: Generate answer using Ollama
        answer = ollama_service.generate_answer(
            question=question,
            context=context
        )

        # Step 6: Prepare source information
        sources = [
            {
                "filename": result.get("metadata", {}).get(
                    "filename", "Unknown"
                ),
                "chunk_index": result.get("metadata", {}).get(
                    "chunk_index"
                ),
                "distance": result["distance"]
            }
            for result in results
        ]

        return {
            "question": question,
            "answer": answer,
            "total_sources": len(sources),
            "sources": sources
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail="Question answering failed"
        ) from error
