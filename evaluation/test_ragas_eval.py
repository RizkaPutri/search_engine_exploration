import sys
import os

sys.path.insert(0, os.path.dirname(__file__))


def test_build_ragas_row_correct_keys():
    from ragas_eval import build_ragas_row
    qa = {"question": "Apa itu X?", "ground_truth": "X adalah Y.", "type": "factoid", "source_doc": "doc.pdf"}
    pipeline_result = {"answer": "X adalah Y.", "sources": [{"chunk": "X adalah Y."}]}
    row = build_ragas_row(qa, pipeline_result)
    assert "question" in row
    assert "answer" in row
    assert "contexts" in row
    assert "ground_truth" in row
    assert isinstance(row["contexts"], list)


def test_load_approved_filters_correctly():
    import json, tempfile, os
    from ragas_eval import load_approved
    data = [
        {"id": "1", "status": "approved", "question": "Q1", "ground_truth": "A1", "type": "factoid", "source_doc": "a.pdf"},
        {"id": "2", "status": "needs_review", "question": "Q2", "ground_truth": "A2", "type": "multi-hop", "source_doc": "b.pdf"},
        {"id": "3", "status": "rejected", "question": "Q3", "ground_truth": "A3", "type": "inferential", "source_doc": "c.pdf"},
    ]
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as f:
        json.dump(data, f)
        path = f.name
    result = load_approved(path)
    os.unlink(path)
    assert len(result) == 1
    assert result[0]["id"] == "1"
