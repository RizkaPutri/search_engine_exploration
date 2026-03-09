import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unittest.mock import MagicMock, patch


def test_format_context_includes_doc_and_page():
    from src.generation.claude_generator import format_context
    chunks = [{"text": "Isi dokumen A.", "doc_name": "pedoman.pdf", "page_num": 5, "chunk_type": "text", "section": None}]
    context = format_context(chunks)
    assert "pedoman.pdf" in context
    assert "5" in context
    assert "Isi dokumen A." in context


def test_generate_returns_answer_and_sources():
    from src.generation import claude_generator
    chunks = [{"text": "Trade finance terdiri dari dua unit.", "doc_name": "juklak.pdf", "page_num": 3, "chunk_type": "text", "section": None}]
    mock_message = MagicMock()
    mock_message.content = [MagicMock(text="Trade finance memiliki dua unit kerja.")]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_message
    claude_generator.anthropic_client = mock_client

    result = claude_generator.generate("Apa itu trade finance?", chunks)

    assert "answer" in result
    assert "sources" in result
    assert result["sources"][0]["doc"] == "juklak.pdf"
    assert result["sources"][0]["page"] == 3


def test_generate_sources_truncate_chunk_text():
    from src.generation import claude_generator
    long_text = "x" * 200
    chunks = [{"text": long_text, "doc_name": "a.pdf", "page_num": 1, "chunk_type": "text", "section": None}]
    mock_message = MagicMock()
    mock_message.content = [MagicMock(text="Jawaban.")]
    mock_client = MagicMock()
    mock_client.messages.create.return_value = mock_message
    claude_generator.anthropic_client = mock_client

    result = claude_generator.generate("query", chunks)

    assert len(result["sources"][0]["chunk"]) <= 100
