
from fastapi import FastAPI

from app.api.ingestion import router as ingestion_router
from app.api.retrieval import router as retrieval_router


app = FastAPI(
    title="Basic RAG Application",
    description="A learning project implementing Retrieval Augmented Generation",
    version="1.0.0"
)


app.include_router(ingestion_router)
app.include_router(retrieval_router)


@app.get("/")
async def root():
    return {
        "message": "Welcome to Basic RAG Application"
    }


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "service": "basic-rag-backend"
    }
