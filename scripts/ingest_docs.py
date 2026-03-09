#!/usr/bin/env python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv
load_dotenv()

from src.pipeline.ingest_pipeline import ingest_folder
from src.retrieval.vector_store import get_client, ensure_collection, COLLECTION_NAME

if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "data/pdfs"
    print(f"Ingesting PDFs from: {folder}")
    client = get_client()
    ensure_collection(client)
    results = ingest_folder(folder, client, COLLECTION_NAME)
    total = sum(r["chunks_ingested"] for r in results)
    print(f"\nDone. {len(results)} documents, {total} total chunks ingested.")
