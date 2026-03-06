from typing import List


def chunk_text_page(page: dict, max_tokens: int = 512, overlap: int = 64) -> List[dict]:
    """Sliding-window chunking. 1 word ≈ 1 token (approximation)."""
    words = page["text"].split()
    if len(words) <= max_tokens:
        return [_make_chunk(page, page["text"])]
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + max_tokens, len(words))
        chunks.append(_make_chunk(page, " ".join(words[start:end])))
        if end == len(words):
            break
        start += max_tokens - overlap
    return chunks


def chunk_table_page(page: dict) -> List[dict]:
    """Table chunks are atomic — never split."""
    return [_make_chunk(page, page["text"])]


def _make_chunk(page: dict, text: str) -> dict:
    return {
        "text": text,
        "page_num": page["page_num"],
        "doc_name": page["doc_name"],
        "chunk_type": page["chunk_type"],
        "section": page.get("section"),
    }


def chunk_pages(pages: List[dict], max_tokens: int = 512, overlap: int = 64) -> List[dict]:
    """Dispatch pages to appropriate chunker based on chunk_type."""
    all_chunks = []
    for page in pages:
        if page["chunk_type"] == "table":
            all_chunks.extend(chunk_table_page(page))
        else:
            all_chunks.extend(chunk_text_page(page, max_tokens, overlap))
    return all_chunks
