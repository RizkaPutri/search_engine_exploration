import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from src.ingestion.embedder import embed_query
from src.retrieval.vector_store import get_client, COLLECTION_NAME
from src.retrieval.bm25_index import BM25Index
from src.retrieval.hybrid_search import hybrid_search
from src.retrieval.reranker import rerank
from src.generation.claude_generator import generate

BM25_PATH = os.getenv("BM25_INDEX_PATH", "data/bm25_index.json")
_bm25_index = None


def _get_bm25() -> BM25Index:
    global _bm25_index
    if _bm25_index is None:
        if not Path(BM25_PATH).exists():
            raise FileNotFoundError(f"BM25 index not found at {BM25_PATH}. Run ingest first.")
        _bm25_index = BM25Index.load(BM25_PATH)
    return _bm25_index


def run_query(query: str, top_k_retrieve: int = 30, top_k_rerank: int = 5) -> dict:
    """Full query pipeline: embed → hybrid search → rerank → generate."""
    query_vector = embed_query(query)
    qdrant_client = get_client()
    bm25 = _get_bm25()
    candidates = hybrid_search(qdrant_client, bm25, COLLECTION_NAME, query, query_vector, top_k=top_k_retrieve)
    top_chunks = rerank(query, candidates, top_k=top_k_rerank)
    return generate(query, top_chunks)
