import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_chunk_text_produces_multiple_chunks_for_long_text():
    from src.ingestion.chunker import chunk_text_page
    long_text = "kata " * 600
    page = {"text": long_text, "page_num": 1, "doc_name": "a.pdf", "chunk_type": "text", "section": None}
    chunks = chunk_text_page(page, max_tokens=512, overlap=64)
    assert len(chunks) >= 2
    for c in chunks:
        assert c["chunk_type"] == "text"
        assert c["doc_name"] == "a.pdf"


def test_chunk_text_short_text_produces_one_chunk():
    from src.ingestion.chunker import chunk_text_page
    page = {"text": "Teks pendek.", "page_num": 2, "doc_name": "b.pdf", "chunk_type": "text", "section": None}
    chunks = chunk_text_page(page, max_tokens=512, overlap=64)
    assert len(chunks) == 1
    assert chunks[0]["text"] == "Teks pendek."


def test_chunk_table_is_atomic():
    from src.ingestion.chunker import chunk_table_page
    page = {"text": "| A | B |\n|---|---|\n| 1 | 2 |", "page_num": 3, "doc_name": "c.pdf", "chunk_type": "table", "section": None}
    chunks = chunk_table_page(page)
    assert len(chunks) == 1
    assert chunks[0]["chunk_type"] == "table"


def test_chunk_pages_dispatches_by_type():
    from src.ingestion.chunker import chunk_pages
    pages = [
        {"text": "Teks.", "page_num": 1, "doc_name": "d.pdf", "chunk_type": "text", "section": None},
        {"text": "| X |\n|---|\n| 1 |", "page_num": 2, "doc_name": "d.pdf", "chunk_type": "table", "section": None},
    ]
    chunks = chunk_pages(pages)
    types = {c["chunk_type"] for c in chunks}
    assert "text" in types
    assert "table" in types
