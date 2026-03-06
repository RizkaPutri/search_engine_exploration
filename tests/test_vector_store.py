import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unittest.mock import MagicMock


def test_upsert_chunks_calls_qdrant_upsert():
    from src.retrieval.vector_store import upsert_chunks
    mock_client = MagicMock()
    chunks = [{"text": "Teks", "page_num": 1, "doc_name": "a.pdf", "chunk_type": "text", "section": None}]
    embeddings = [[0.1] * 1024]
    upsert_chunks(mock_client, "test_col", chunks, embeddings)
    assert mock_client.upsert.called


def test_search_returns_list_of_dicts():
    from src.retrieval.vector_store import search
    mock_hit = MagicMock()
    mock_hit.payload = {"text": "hasil", "doc_name": "a.pdf", "page_num": 1, "chunk_type": "text", "section": None}
    mock_hit.score = 0.9
    mock_client = MagicMock()
    mock_client.search.return_value = [mock_hit]

    results = search(mock_client, "test_col", [0.1] * 1024, top_k=5)

    assert len(results) == 1
    assert results[0]["text"] == "hasil"
    assert results[0]["score"] == 0.9
