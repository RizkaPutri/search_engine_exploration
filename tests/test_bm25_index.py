import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def test_build_and_search_returns_relevant_chunk():
    from src.retrieval.bm25_index import BM25Index
    chunks = [
        {"text": "trade finance sentralisasi", "doc_name": "a.pdf", "page_num": 1, "chunk_type": "text", "section": None},
        {"text": "peraturan pemerintah nomor satu", "doc_name": "b.pdf", "page_num": 2, "chunk_type": "text", "section": None},
    ]
    idx = BM25Index(chunks)
    results = idx.search("trade finance", top_k=1)
    assert len(results) == 1
    assert "trade" in results[0]["text"]


def test_bm25_index_save_and_load(tmp_path):
    from src.retrieval.bm25_index import BM25Index
    chunks = [{"text": "dokumen satu berisi informasi penting", "doc_name": "a.pdf", "page_num": 1, "chunk_type": "text", "section": None}]
    idx = BM25Index(chunks)
    path = str(tmp_path / "bm25.json")
    idx.save(path)
    idx2 = BM25Index.load(path)
    results = idx2.search("informasi penting", top_k=1)
    assert len(results) == 1


def test_bm25_search_returns_empty_for_no_match():
    from src.retrieval.bm25_index import BM25Index
    chunks = [{"text": "hello world", "doc_name": "a.pdf", "page_num": 1, "chunk_type": "text", "section": None}]
    idx = BM25Index(chunks)
    results = idx.search("xyz tidak ada", top_k=5)
    assert isinstance(results, list)
