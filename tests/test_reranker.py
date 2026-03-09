import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unittest.mock import MagicMock, patch
import numpy as np


def _chunk(text, page=1):
    return {"text": text, "doc_name": "a.pdf", "page_num": page, "chunk_type": "text", "section": None, "rrf_score": 0.5}


def test_rerank_returns_top_k_sorted_by_score():
    from src.retrieval.reranker import rerank
    candidates = [_chunk("A"), _chunk("B", page=2), _chunk("C", page=3)]
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0.2, 0.9, 0.5])

    with patch("src.retrieval.reranker._get_model", return_value=mock_model):
        result = rerank("query", candidates, top_k=2)

    assert len(result) == 2
    assert result[0]["text"] == "B"
    assert result[1]["text"] == "C"


def test_rerank_handles_fewer_candidates_than_top_k():
    from src.retrieval.reranker import rerank
    candidates = [_chunk("Satu")]
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0.8])

    with patch("src.retrieval.reranker._get_model", return_value=mock_model):
        result = rerank("query", candidates, top_k=5)

    assert len(result) == 1


def test_rerank_adds_rerank_score_field():
    from src.retrieval.reranker import rerank
    candidates = [_chunk("X")]
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0.75])

    with patch("src.retrieval.reranker._get_model", return_value=mock_model):
        result = rerank("query", candidates, top_k=1)

    assert "rerank_score" in result[0]
    assert abs(result[0]["rerank_score"] - 0.75) < 0.01
