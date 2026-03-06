from typing import List
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-m3"
VECTOR_SIZE = 1024

_model = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"[Embedder] Loading {MODEL_NAME} (first run downloads ~2GB)...")
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: List[str], batch_size: int = 16) -> List[List[float]]:
    """Embed a list of texts. Returns list of 1024-dim vectors."""
    model = _get_model()
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        vecs = model.encode(batch, normalize_embeddings=True)
        all_embeddings.extend(vecs[:len(batch)].tolist())
    return all_embeddings


def embed_query(query: str) -> List[float]:
    """Embed a single query string. Returns 1024-dim vector."""
    return embed_texts([query])[0]
