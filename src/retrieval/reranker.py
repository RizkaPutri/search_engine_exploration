from typing import List
from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_model_instance = None


def _get_model() -> CrossEncoder:
    global _model_instance
    if _model_instance is None:
        print(f"[Reranker] Loading {MODEL_NAME}...")
        _model_instance = CrossEncoder(MODEL_NAME)
    return _model_instance


def rerank(query: str, candidates: List[dict], top_k: int = 5) -> List[dict]:
    """Rerank candidates using cross-encoder. Returns top_k sorted by score."""
    if not candidates:
        return []
    model = _get_model()
    pairs = [(query, c["text"]) for c in candidates]
    scores = model.predict(pairs)
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    results = []
    for score, item in ranked[:top_k]:
        result = dict(item)
        result["rerank_score"] = float(score)
        results.append(result)
    return results
