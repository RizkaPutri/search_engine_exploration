import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unittest.mock import MagicMock, patch


def test_extract_text_returns_list_of_page_dicts():
    from src.ingestion.pdf_parser import extract_text_pages
    mock_page = MagicMock()
    mock_page.get_text.return_value = "Ini adalah teks halaman pertama."
    mock_doc = MagicMock()
    mock_doc.__iter__ = MagicMock(return_value=iter([mock_page]))
    mock_doc.__len__ = MagicMock(return_value=1)

    with patch("src.ingestion.pdf_parser.fitz.open", return_value=mock_doc):
        result = extract_text_pages("dummy.pdf", doc_name="test.pdf")

    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0]["text"] == "Ini adalah teks halaman pertama."
    assert result[0]["chunk_type"] == "text"
    assert result[0]["doc_name"] == "test.pdf"
    assert result[0]["page_num"] == 1


def test_extract_text_skips_empty_pages():
    from src.ingestion.pdf_parser import extract_text_pages
    mock_page = MagicMock()
    mock_page.get_text.return_value = "   "
    mock_doc = MagicMock()
    mock_doc.__iter__ = MagicMock(return_value=iter([mock_page]))
    mock_doc.__len__ = MagicMock(return_value=1)

    with patch("src.ingestion.pdf_parser.fitz.open", return_value=mock_doc):
        with patch("src.ingestion.pdf_parser._ocr_page", return_value=""):
            result = extract_text_pages("dummy.pdf", doc_name="test.pdf")

    assert result == []


def test_table_to_markdown_produces_pipe_table():
    from src.ingestion.pdf_parser import _table_to_markdown
    table = [["Nama", "Nilai"], ["Ali", "90"], ["Budi", "85"]]
    md = _table_to_markdown(table)
    assert "| Nama | Nilai |" in md
    assert "|---|---|" in md or "| --- | --- |" in md
    assert "| Ali | 90 |" in md
