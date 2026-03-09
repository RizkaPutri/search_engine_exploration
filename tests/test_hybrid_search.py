import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


def _chunk(text, doc="a.pdf", page=1):
    return {"text": text, "doc_name": doc, "page_num": page, "chunk_type": "text", "section": None, "score": 0.5}


def test_rrf_fusion_ranks_overlap_highest():
    from src.retrieval.hybrid_search import rrf_fusion
    dense = [_chunk("A", page=1), _chunk("B", page=2)]
    sparse = [_chunk("B", page=2), _chunk("C", page=3)]
    result = rrf_fusion(dense, sparse, top_k=3)
    assert result[0]["text"] == "B"
    assert len(result) == 3


def test_rrf_fusion_deduplicates():
    from src.retrieval.hybrid_search import rrf_fusion
    dense = [_chunk("X", page=1)]
    sparse = [_chunk("X", page=1)]
    result = rrf_fusion(dense, sparse, top_k=5)
    assert len(result) == 1


def test_rrf_fusion_respects_top_k():
    from src.retrieval.hybrid_search import rrf_fusion
    dense = [_chunk("A", page=i) for i in range(10)]
    sparse = [_chunk("B", page=i+10) for i in range(10)]
    result = rrf_fusion(dense, sparse, top_k=5)
    assert len(result) == 5
