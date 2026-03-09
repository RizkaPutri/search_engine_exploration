import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unittest.mock import MagicMock, patch


def test_run_query_returns_answer_and_sources():
    from src.pipeline.query_pipeline import run_query
    mock_chunk = {"text": "Info penting.", "doc_name": "a.pdf", "page_num": 1, "chunk_type": "text", "section": None}
    expected = {"answer": "Info penting.", "sources": [{"doc": "a.pdf", "page": 1, "chunk": "Info"}]}

    with patch("src.pipeline.query_pipeline.embed_query", return_value=[0.1] * 1024), \
         patch("src.pipeline.query_pipeline.get_client", return_value=MagicMock()), \
         patch("src.pipeline.query_pipeline._get_bm25", return_value=MagicMock()), \
         patch("src.pipeline.query_pipeline.hybrid_search", return_value=[mock_chunk]), \
         patch("src.pipeline.query_pipeline.rerank", return_value=[mock_chunk]), \
         patch("src.pipeline.query_pipeline.generate", return_value=expected):
        result = run_query("Apa info penting?")

    assert result["answer"] == "Info penting."
    assert "sources" in result


def test_run_query_raises_if_bm25_missing(tmp_path):
    import src.pipeline.query_pipeline as qp
    qp._bm25_index = None
    original_path = qp.BM25_PATH
    qp.BM25_PATH = str(tmp_path / "nonexistent.json")

    with patch("src.pipeline.query_pipeline.embed_query", return_value=[0.1] * 1024), \
         patch("src.pipeline.query_pipeline.get_client", return_value=MagicMock()):
        try:
            qp.run_query("query")
            assert False, "Expected FileNotFoundError"
        except FileNotFoundError:
            pass
        finally:
            qp.BM25_PATH = original_path
            qp._bm25_index = None
