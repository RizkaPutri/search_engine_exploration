from typing import List


def rrf_fusion(dense_results: List[dict], sparse_results: List[dict], top_k: int = 30, k: int = 60) -> List[dict]:
    """Reciprocal Rank Fusion. Deduplicates by (doc_name, page_num, chunk_type)."""
    scores = {}
    registry = {}

    for rank, item in enumerate(dense_results):
        key = (item["doc_name"], item["page_num"], item["chunk_type"])
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
        registry[key] = item

    for rank, item in enumerate(sparse_results):
        key = (item["doc_name"], item["page_num"], item["chunk_type"])
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
        registry[key] = item

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    results = []
    for key, rrf_score in ranked[:top_k]:
        item = dict(registry[key])
        item["rrf_score"] = rrf_score
        results.append(item)
    return results


def hybrid_search(qdrant_client, bm25_index, collection: str, query: str,
                  query_vector: List[float], top_k: int = 30) -> List[dict]:
    """Run dense + sparse search and fuse with RRF."""
    from src.retrieval.vector_store import search as dense_search
    dense = dense_search(qdrant_client, collection, query_vector, top_k=top_k)
    sparse = bm25_index.search(query, top_k=top_k)
    return rrf_fusion(dense, sparse, top_k=top_k)
