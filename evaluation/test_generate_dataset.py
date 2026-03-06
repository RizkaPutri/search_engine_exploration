import json
import re
import sys
import os

# Add evaluation dir to path
sys.path.insert(0, os.path.dirname(__file__))


def test_format_prompt_contains_chunk_text():
    from generate_dataset import format_prompt
    chunk = {
        "text": "Sentralisasi layanan trade finance dibagi menjadi dua unit.",
        "doc_name": "juklak.pdf",
        "page_num": 3
    }
    prompt = format_prompt(chunk)
    assert "Sentralisasi layanan" in prompt
    assert "factoid" in prompt.lower()
    assert "multi-hop" in prompt.lower()
    assert "inferential" in prompt.lower()


def test_parse_claude_response_returns_list():
    from generate_dataset import parse_claude_response
    raw = '''[
      {"type": "factoid", "question": "Apa itu sentralisasi?", "ground_truth": "Sentralisasi adalah..."},
      {"type": "inferential", "question": "Mengapa sentralisasi?", "ground_truth": "Karena..."}
    ]'''
    result = parse_claude_response(raw)
    assert isinstance(result, list)
    assert len(result) == 2
    assert result[0]["type"] == "factoid"


def test_parse_claude_response_handles_wrapped_json():
    from generate_dataset import parse_claude_response
    raw = 'Berikut adalah Q&A:\n[\n  {"type": "factoid", "question": "Q1?", "ground_truth": "A1."},\n  {"type": "inferential", "question": "Q2?", "ground_truth": "A2."}\n]\nSemoga membantu.'
    result = parse_claude_response(raw)
    assert len(result) == 2


def test_parse_claude_response_returns_empty_on_invalid():
    from generate_dataset import parse_claude_response
    result = parse_claude_response("Tidak ada JSON di sini.")
    assert result == []


def test_generate_qa_for_chunk_adds_metadata():
    import anthropic
    from unittest.mock import MagicMock, patch
    from generate_dataset import generate_qa_for_chunk

    chunk = {"text": "Trade finance terdiri dari dua unit.", "doc_name": "juklak.pdf", "page_num": 5}

    mock_message = MagicMock()
    mock_message.content = [MagicMock(text='[{"type": "factoid", "question": "Apa itu?", "ground_truth": "Trade finance."}]')]

    mock_client = MagicMock(spec=anthropic.Anthropic)
    mock_client.messages.create.return_value = mock_message

    pairs = generate_qa_for_chunk(chunk, mock_client)

    assert len(pairs) == 1
    assert pairs[0]["source_doc"] == "juklak.pdf"
    assert pairs[0]["page_num"] == 5
    assert pairs[0]["status"] == "needs_review"
    assert "id" in pairs[0]
