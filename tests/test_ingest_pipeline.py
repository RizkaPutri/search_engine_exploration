import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unittest.mock import MagicMock, patch


def test_ingest_pdf_calls_all_stages():
    from src.pipeline.ingest_pipeline import ingest_pdf
    mock_chunks = [{"text": "Teks.", "page_num": 1, "doc_name": "test.pdf", "chunk_type": "text", "section": None}]

    with patch("src.pipeline.ingest_pipeline.parse_pdf", return_value=mock_chunks), \
         patch("src.pipeline.ingest_pipeline.chunk_pages", return_value=mock_chunks), \
         patch("src.pipeline.ingest_pipeline.embed_texts", return_value=[[0.1] * 1024]), \
         patch("src.pipeline.ingest_pipeline.upsert_chunks") as mock_upsert, \
         patch("src.pipeline.ingest_pipeline.BM25Index") as mock_bm25_cls:
        mock_bm25 = MagicMock()
        mock_bm25_cls.return_value = mock_bm25
        mock_bm25_cls.load.return_value = MagicMock(chunks=[])
        result = ingest_pdf("test.pdf", MagicMock(), "test_col", "/tmp/bm25.json")

    assert mock_upsert.called
    assert result["chunks_ingested"] == 1
    assert result["doc"] == "test.pdf"


def test_ingest_pdf_returns_zero_for_empty_pdf():
    from src.pipeline.ingest_pipeline import ingest_pdf
    with patch("src.pipeline.ingest_pipeline.parse_pdf", return_value=[]), \
         patch("src.pipeline.ingest_pipeline.chunk_pages", return_value=[]):
        result = ingest_pdf("empty.pdf", MagicMock(), "col", "/tmp/bm25.json")
    assert result["chunks_ingested"] == 0
