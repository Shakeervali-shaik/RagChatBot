"""
api.py
------
Optional FastAPI backend exposing the same RAG pipeline used by app.py,
so this project can also serve a mobile app or web front end instead of
(or alongside) the Streamlit UI.

Run with:
    uvicorn api:app --reload --port 8000

Endpoints:
    POST /upload    -> upload + process a PDF
    POST /ask       -> ask a question, get a grounded answer + sources
    GET  /documents -> list currently indexed documents
    POST /reset     -> clear the vector store
"""

from __future__ import annotations

import os
import shutil
import tempfile

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

from rag_pipeline import RAGPipeline
from vector_store import VectorStore
from llm_client import LLMClient, LLMError, get_api_key

load_dotenv()

VECTOR_STORE_DIR = "vector_store/saved_index"

app = FastAPI(title="Domain-Specific RAG Chatbot API")

vector_store = VectorStore()
vector_store.load(VECTOR_STORE_DIR)
pipeline = RAGPipeline(vector_store)


class AskRequest(BaseModel):
    question: str
    provider: str = "Groq"
    api_key: str | None = None
    model: str | None = None
    top_k: int = 4


class SourceOut(BaseModel):
    document: str
    page: int
    snippet: str
    score: float


class AskResponse(BaseModel):
    answer: str
    grounded: bool
    sources: list[SourceOut]


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...), chunk_size: int = Form(900), chunk_overlap: int = Form(150)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        n_chunks = pipeline.ingest_pdf(
            tmp_path,
            source_name=file.filename,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    finally:
        os.remove(tmp_path)

    vector_store.save(VECTOR_STORE_DIR)
    return {"filename": file.filename, "chunks_added": n_chunks}


@app.post("/ask", response_model=AskResponse)
async def ask_question(req: AskRequest):
    resolved_key = get_api_key(req.provider, req.api_key)
    if not resolved_key:
        raise HTTPException(status_code=400, detail=f"No API key available for {req.provider}.")

    try:
        client = LLMClient(provider=req.provider, api_key=resolved_key, model=req.model)
    except LLMError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    result = pipeline.answer(question=req.question, llm_client=client, top_k=req.top_k)

    return AskResponse(
        answer=result.answer,
        grounded=result.grounded,
        sources=[
            SourceOut(document=s.document, page=s.page, snippet=s.snippet, score=s.score)
            for s in result.sources
        ],
    )


@app.get("/documents")
async def list_documents():
    return {"documents": vector_store.document_names(), "total_chunks": len(vector_store.chunks)}


@app.post("/reset")
async def reset_index():
    global vector_store, pipeline
    vector_store = VectorStore()
    pipeline = RAGPipeline(vector_store)
    if os.path.exists(VECTOR_STORE_DIR):
        shutil.rmtree(VECTOR_STORE_DIR)
    return {"status": "cleared"}
