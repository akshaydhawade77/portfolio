
# Basic RAG Application

A document-based Retrieval Augmented Generation (RAG)
application built using React, TypeScript, Python and FastAPI.

## Technology Stack

- React + TypeScript
- Python 3.11
- FastAPI
- ChromaDB
- Sentence Transformers
- Ollama

## Project Structure

- frontend: React application
- backend: Python API and RAG engine
- storage: Document and vector storage

## Run Backend

cd backend

python -m venv venv

.\venv\Scripts\Activate.ps1

pip install -r requirements-dev.txt

uvicorn app.main:app --reload --port 8000

## Run Frontend

cd frontend

npm install

npm run dev

## Run Backend Tests

cd backend

python -m pytest -v

## Application URLs

Frontend: http://localhost:5173

Backend: http://localhost:8000

Swagger: http://localhost:8000/docs
