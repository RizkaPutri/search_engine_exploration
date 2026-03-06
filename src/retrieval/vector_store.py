import os
import uuid
from typing import List
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "documents")
VECTOR_SIZE = 1024  # BAAI/bge-m3


def get_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, timeout=10)


def ensure_collection(client: QdrantClient, collection: str = COLLECTION_NAME):
    """Create collection if it doesn't exist."""
    existing = [c.name for c in client.get_collections().collections]
    if collection not in existing:
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def upsert_chunks(client: QdrantClient, collection: str, chunks: List[dict], embeddings: List[List[float]]):
    """Upsert chunks with embeddings into Qdrant."""
    points = [
        PointStruct(id=str(uuid.uuid4()), vector=vector, payload=chunk)
        for chunk, vector in zip(chunks, embeddings)
    ]
    client.upsert(collection_name=collection, points=points)


def search(client: QdrantClient, collection: str, query_vector: List[float], top_k: int = 30) -> List[dict]:
    """Search Qdrant. Returns list of payload dicts with score field."""
    hits = client.search(collection_name=collection, query_vector=query_vector, limit=top_k)
    results = []
    for hit in hits:
        item = dict(hit.payload)
        item["score"] = hit.score
        results.append(item)
    return results
