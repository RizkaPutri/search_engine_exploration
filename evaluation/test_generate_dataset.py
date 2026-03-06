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
    raw = 'Berikut adalah Q&A:\n[\n  {"type": "factoid", "question": "Q?", "ground_truth": "A."}\n]\nSemoga membantu.'
    result = parse_claude_response(raw)
    assert len(result) == 1


def test_parse_claude_response_returns_empty_on_invalid():
    from generate_dataset import parse_claude_response
    result = parse_claude_response("Tidak ada JSON di sini.")
    assert result == []
