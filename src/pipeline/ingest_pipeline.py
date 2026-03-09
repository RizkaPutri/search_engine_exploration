import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from src.ingestion.pdf_parser import parse_pdf
from src.ingestion.chunker import chunk_pages
from src.ingestion.embedder import embed_texts
from src.retrieval.vector_store import upsert_chunks, COLLECTION_NAME
from src.retrieval.bm25_index import BM25Index

BM25_PATH = os.getenv("BM25_INDEX_PATH", "data/bm25_index.json")


def ingest_pdf(pdf_path: str, qdrant_client, collection: str = COLLECTION_NAME, bm25_path: str = BM25_PATH) -> dict:
    """Parse, chunk, embed, and store a single PDF. Updates BM25 index."""
    doc_name = Path(pdf_path).name
    raw_pages = parse_pdf(pdf_path, doc_name=doc_name)
    chunks = chunk_pages(raw_pages)
    if not chunks:
        return {"doc": doc_name, "chunks_ingested": 0}

    embeddings = embed_texts([c["text"] for c in chunks])
    upsert_chunks(qdrant_client, collection, chunks, embeddings)

    existing = BM25Index.load(bm25_path).chunks if Path(bm25_path).exists() else []
    idx = BM25Index(existing + chunks)
    Path(bm25_path).parent.mkdir(parents=True, exist_ok=True)
    idx.save(bm25_path)

    return {"doc": doc_name, "chunks_ingested": len(chunks)}


def ingest_folder(folder_path: str, qdrant_client, collection: str = COLLECTION_NAME, bm25_path: str = BM25_PATH) -> list:
    """Ingest all PDFs in a folder."""
    results = []
    for pdf in Path(folder_path).glob("*.pdf"):
        print(f"Ingesting {pdf.name}...")
        result = ingest_pdf(str(pdf), qdrant_client, collection, bm25_path)
        print(f"  -> {result['chunks_ingested']} chunks")
        results.append(result)
    return results
