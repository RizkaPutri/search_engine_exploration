import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from src.pipeline.query_pipeline import run_query
from src.pipeline.ingest_pipeline import ingest_pdf
from src.retrieval.vector_store import get_client, ensure_collection, COLLECTION_NAME

app = FastAPI(title="PDF Multimodal RAG", version="1.0.0")
qdrant = get_client()
ensure_collection(qdrant)


class QueryRequest(BaseModel):
    query: str
    top_k_retrieve: int = 30
    top_k_rerank: int = 5


class IngestRequest(BaseModel):
    pdf_path: str


@app.post("/query")
def query_endpoint(req: QueryRequest):
    try:
        return run_query(req.query, req.top_k_retrieve, req.top_k_rerank)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
def ingest_endpoint(req: IngestRequest):
    if not Path(req.pdf_path).exists():
        raise HTTPException(status_code=400, detail=f"File not found: {req.pdf_path}")
    try:
        return ingest_pdf(req.pdf_path, qdrant, COLLECTION_NAME)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok"}
