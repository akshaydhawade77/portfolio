from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.ingestion.pipeline import process_document
from app.embeddings.embedding_service import EmbeddingService
from app.database.vector_store import VectorStore


router = APIRouter(
    prefix="/api/documents",
    tags=["Document Ingestion"]
)

DOCUMENT_STORAGE_DIR = (
    Path(__file__).resolve().parents[3]
    / "storage"
    / "documents"
)

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    if not file.filename:
        raise HTTPException(
            status_code=400,
            detail="Filename is required"
        )

    filename = Path(file.filename).name

    allowed_extensions = {".pdf", ".txt", ".docx"}

    extension = Path(filename).suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only PDF, TXT and DOCX files are supported"
        )

    content = await file.read(MAX_FILE_SIZE + 1)

    if not content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded document is empty"
        )

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="Maximum file size is 10 MB"
        )

    document_id = None
    storage_path = None
    vector_store = None

    try:
        # Step 1: Extract, clean and split document text
        result = process_document(
            filename=filename,
            content=content
        )

        chunks = result["chunks"]

        # Step 2: Generate document embeddings
        embedding_service = EmbeddingService()

        embeddings = embedding_service.encode_documents(
            chunks
        )

        # Step 3: Generate unique document ID
        document_id = str(uuid4())

        # Step 4: Save original uploaded document
        DOCUMENT_STORAGE_DIR.mkdir(
            parents=True,
            exist_ok=True
        )

        storage_path = (
            DOCUMENT_STORAGE_DIR
            / f"{document_id}{extension}"
        )

        storage_path.write_bytes(content)

        # Step 5: Store chunks and embeddings in ChromaDB
        vector_store = VectorStore()

        vector_store.add_chunks(
            filename=filename,
            chunks=chunks,
            embeddings=embeddings,
            document_id=document_id
        )

        # Step 6: Return upload response
        return {
            "document_id": document_id,
            "filename": filename,
            "status": "processed",
            "total_characters": result["total_characters"],
            "total_chunks": len(chunks),
            "chunks": [
                {
                    "chunk_id": index,
                    "content": chunk
                }
                for index, chunk in enumerate(chunks)
            ]
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        ) from error

    except Exception as error:

        # Clean up partially created records if ingestion fails
        if document_id and vector_store:
            try:
                vector_store.delete_by_document_id(document_id)
            except Exception:
                pass

        if storage_path and storage_path.exists():
            try:
                storage_path.unlink()
            except OSError:
                pass

        raise HTTPException(
            status_code=500,
            detail="Document processing failed"
        ) from error
