# Evaluation Framework Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a RAGAS-based evaluation framework with stratified Q&A dataset generation for the PDF Multimodal RAG thesis system.

**Architecture:** `generate_dataset.py` extracts chunks from Qdrant, sends to Claude to generate stratified Q&A (factoid/multi-hop/inferential) with auto-labeling, saves to `dataset.json` for manual review. `ragas_eval.py` runs each approved question through the existing `query_pipeline.py`, collects answers+contexts, computes RAGAS metrics, and saves results broken down by category and document. `report.py` prints a summary table.

**Tech Stack:** Python, RAGAS, HuggingFace datasets, Anthropic SDK, Qdrant client, existing query_pipeline.py

---

## Prerequisites

- Qdrant running (`docker compose up -d`)
- `.env` configured with `ANTHROPIC_API_KEY` and `AZURE_OPENAI_*` keys
- At least 2-3 PDFs ingested (`python scripts/ingest_docs.py`)
- Install new deps: `pip install ragas datasets`

---

### Task 1: Add Dependencies

**Files:**
- Modify: `requirements.txt`

**Step 1: Add to requirements.txt**

```
ragas>=0.1.0
datasets
```

**Step 2: Install**

```bash
pip install ragas datasets
```

Expected: installs without error

**Step 3: Commit**

```bash
git add requirements.txt
git commit -m "feat: add ragas and datasets dependencies for evaluation"
```

---

### Task 2: Create `evaluation/generate_dataset.py`

**Files:**
- Create: `evaluation/generate_dataset.py`
- Read first: `src/retrieval/vector_store.py` (to understand how to fetch chunks from Qdrant)

**Context:** This script fetches all stored chunks from Qdrant, sends each chunk's text to Claude, and asks Claude to generate 2-3 Q&A pairs with category labels. Output is saved to `evaluation/dataset.json`.

**Step 1: Write test**

Create `evaluation/test_generate_dataset.py`:

```python
import json
from unittest.mock import patch, MagicMock

def test_format_prompt_contains_chunk_text():
    from generate_dataset import format_prompt
    chunk = {"text": "Sentralisasi layanan trade finance dibagi menjadi dua unit.", "doc_name": "juklak.pdf", "page_num": 3}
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
```

**Step 2: Run test to verify it fails**

```bash
cd "D:\rizka\tesis exploration"
python -m pytest evaluation/test_generate_dataset.py -v
```

Expected: FAIL with ImportError

**Step 3: Write `evaluation/generate_dataset.py`**

```python
import json
import os
import re
import uuid
from pathlib import Path
from dotenv import load_dotenv
import anthropic
from qdrant_client import QdrantClient

load_dotenv()

DATASET_PATH = Path(__file__).parent / "dataset.json"
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "documents")


def format_prompt(chunk: dict) -> str:
    return f"""Kamu adalah asisten peneliti. Baca teks berikut dari dokumen "{chunk.get('doc_name', 'unknown')}" halaman {chunk.get('page_num', '?')}:

---
{chunk['text']}
---

Buat 2-3 pertanyaan beserta jawaban berdasarkan teks di atas. Gunakan kategori:
- "factoid": pertanyaan faktual, jawaban ada di satu lokasi teks
- "multi-hop": jawaban butuh menggabungkan informasi dari beberapa bagian
- "inferential": butuh reasoning atau interpretasi

Kembalikan HANYA JSON array dengan format:
[
  {{"type": "factoid|multi-hop|inferential", "question": "...", "ground_truth": "..."}}
]

Jangan tambahkan teks lain di luar JSON."""


def parse_claude_response(raw: str) -> list:
    match = re.search(r'\[.*\]', raw, re.DOTALL)
    if not match:
        return []
    try:
        return json.loads(match.group())
    except json.JSONDecodeError:
        return []


def fetch_chunks_from_qdrant() -> list:
    client = QdrantClient(url=QDRANT_URL)
    results = []
    offset = None
    while True:
        records, offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=100,
            offset=offset,
            with_payload=True
        )
        for r in records:
            payload = r.payload or {}
            if payload.get("chunk_type") == "text" and payload.get("text"):
                results.append(payload)
        if offset is None:
            break
    return results


def generate_qa_for_chunk(chunk: dict, client: anthropic.Anthropic) -> list:
    prompt = format_prompt(chunk)
    message = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}]
    )
    raw = message.content[0].text
    pairs = parse_claude_response(raw)
    for pair in pairs:
        pair["id"] = str(uuid.uuid4())[:8]
        pair["source_doc"] = chunk.get("doc_name", "unknown")
        pair["page_num"] = chunk.get("page_num", None)
        pair["status"] = "needs_review"
    return pairs


def main():
    anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
    print("Fetching chunks from Qdrant...")
    chunks = fetch_chunks_from_qdrant()
    print(f"Found {len(chunks)} text chunks")

    all_qa = []
    for i, chunk in enumerate(chunks):
        print(f"Processing chunk {i+1}/{len(chunks)} — {chunk.get('doc_name', '?')} p.{chunk.get('page_num', '?')}")
        pairs = generate_qa_for_chunk(chunk, anthropic_client)
        all_qa.extend(pairs)

    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DATASET_PATH, "w", encoding="utf-8") as f:
        json.dump(all_qa, f, ensure_ascii=False, indent=2)

    print(f"\nDone. {len(all_qa)} Q&A pairs saved to {DATASET_PATH}")
    print("Next: review dataset.json and change status 'needs_review' -> 'approved' or 'rejected'")


if __name__ == "__main__":
    main()
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest evaluation/test_generate_dataset.py -v
```

Expected: PASS

**Step 5: Commit**

```bash
git add evaluation/generate_dataset.py evaluation/test_generate_dataset.py
git commit -m "feat: add dataset generator with Claude Q&A auto-labeling"
```

---

### Task 3: Create `evaluation/ragas_eval.py`

**Files:**
- Create: `evaluation/ragas_eval.py`
- Read first: `src/pipeline/query_pipeline.py` (understand return format: `{answer, sources}`)

**Context:** Loads approved Q&A from `dataset.json`, runs each question through `query_pipeline.py`, collects `{question, answer, contexts, ground_truth}`, computes RAGAS metrics, saves results broken down by category and document.

**Step 1: Write test**

Add to `evaluation/test_ragas_eval.py`:

```python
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
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest evaluation/test_ragas_eval.py -v
```

Expected: FAIL with ImportError

**Step 3: Write `evaluation/ragas_eval.py`**

```python
import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Add project root to path so we can import query_pipeline
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

DATASET_PATH = Path(__file__).parent / "dataset.json"
RESULTS_DIR = Path(__file__).parent / "results"


def load_approved(dataset_path: str = None) -> list:
    path = dataset_path or DATASET_PATH
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [item for item in data if item.get("status") == "approved"]


def build_ragas_row(qa: dict, pipeline_result: dict) -> dict:
    contexts = [s.get("chunk", "") for s in pipeline_result.get("sources", [])]
    return {
        "question": qa["question"],
        "answer": pipeline_result.get("answer", ""),
        "contexts": contexts,
        "ground_truth": qa["ground_truth"],
        "_type": qa.get("type", "unknown"),
        "_source_doc": qa.get("source_doc", "unknown"),
    }


def run_evaluation():
    from ragas import evaluate
    from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
    from datasets import Dataset
    from pipeline.query_pipeline import run_query  # adjust import to your actual function

    approved = load_approved()
    if not approved:
        print("No approved Q&A found. Run generate_dataset.py and review dataset.json first.")
        return

    print(f"Running evaluation on {len(approved)} approved Q&A pairs...")
    rows = []
    for i, qa in enumerate(approved):
        print(f"  [{i+1}/{len(approved)}] {qa['question'][:60]}...")
        result = run_query(qa["question"])
        row = build_ragas_row(qa, result)
        rows.append(row)

    # Overall evaluation
    dataset = Dataset.from_list([{k: v for k, v in r.items() if not k.startswith("_")} for r in rows])
    scores = evaluate(dataset, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    overall = scores.to_pandas().mean().to_dict()
    with open(RESULTS_DIR / "ragas_overall.json", "w") as f:
        json.dump(overall, f, indent=2)

    # By category
    by_cat = {}
    for cat in ["factoid", "multi-hop", "inferential"]:
        cat_rows = [r for r in rows if r["_type"] == cat]
        if not cat_rows:
            continue
        ds = Dataset.from_list([{k: v for k, v in r.items() if not k.startswith("_")} for r in cat_rows])
        cat_scores = evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])
        by_cat[cat] = cat_scores.to_pandas().mean().to_dict()
    with open(RESULTS_DIR / "ragas_by_category.json", "w") as f:
        json.dump(by_cat, f, indent=2)

    # By document
    by_doc = {}
    all_docs = set(r["_source_doc"] for r in rows)
    for doc in all_docs:
        doc_rows = [r for r in rows if r["_source_doc"] == doc]
        ds = Dataset.from_list([{k: v for k, v in r.items() if not k.startswith("_")} for r in doc_rows])
        doc_scores = evaluate(ds, metrics=[faithfulness, answer_relevancy, context_precision, context_recall])
        by_doc[doc] = doc_scores.to_pandas().mean().to_dict()
    with open(RESULTS_DIR / "ragas_by_doc.json", "w") as f:
        json.dump(by_doc, f, indent=2)

    print(f"\nResults saved to {RESULTS_DIR}/")
    print(f"Overall: {overall}")


if __name__ == "__main__":
    run_evaluation()
```

**Step 4: Run test**

```bash
python -m pytest evaluation/test_ragas_eval.py -v
```

Expected: PASS

**Step 5: Commit**

```bash
git add evaluation/ragas_eval.py evaluation/test_ragas_eval.py
git commit -m "feat: add RAGAS evaluation runner with category and doc breakdown"
```

---

### Task 4: Create `evaluation/report.py`

**Files:**
- Create: `evaluation/report.py`

**Step 1: Write `evaluation/report.py`**

```python
import json
from pathlib import Path

RESULTS_DIR = Path(__file__).parent / "results"
TARGETS = {
    "faithfulness": 0.80,
    "answer_relevancy": 0.75,
    "context_precision": 0.70,
    "context_recall": 0.70,
}
METRICS = list(TARGETS.keys())


def status(value, target):
    if value >= target:
        return "PASS"
    elif value >= target - 0.05:
        return "MARGINAL"
    return "FAIL"


def print_table(title: str, data: dict):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(f"{'Metric':<25} {'Score':>8} {'Target':>8} {'Status':>10}")
    print(f"{'-'*60}")
    for metric in METRICS:
        val = data.get(metric, 0.0)
        target = TARGETS[metric]
        print(f"{metric:<25} {val:>8.3f} {target:>8.2f} {status(val, target):>10}")


def main():
    overall_path = RESULTS_DIR / "ragas_overall.json"
    by_cat_path = RESULTS_DIR / "ragas_by_category.json"
    by_doc_path = RESULTS_DIR / "ragas_by_doc.json"

    if not overall_path.exists():
        print("No results found. Run ragas_eval.py first.")
        return

    with open(overall_path) as f:
        overall = json.load(f)
    print_table("OVERALL", overall)

    if by_cat_path.exists():
        with open(by_cat_path) as f:
            by_cat = json.load(f)
        for cat, scores in by_cat.items():
            print_table(f"Category: {cat.upper()}", scores)

    if by_doc_path.exists():
        with open(by_doc_path) as f:
            by_doc = json.load(f)
        for doc, scores in by_doc.items():
            print_table(f"Document: {doc}", scores)


if __name__ == "__main__":
    main()
```

**Step 2: Run manually to verify output**

```bash
# (After ragas_eval.py has been run at least once)
python evaluation/report.py
```

Expected: prints formatted tables with PASS/MARGINAL/FAIL per metric

**Step 3: Commit**

```bash
git add evaluation/report.py
git commit -m "feat: add evaluation report printer with PASS/FAIL status"
```

---

### Task 5: Integration Test (End-to-End)

**Verify the full pipeline works together.**

**Step 1: Generate a small sample dataset**

```bash
python evaluation/generate_dataset.py
```

Expected: `evaluation/dataset.json` created with Q&A pairs (status: needs_review)

**Step 2: Manually approve a few Q&A**

Open `evaluation/dataset.json`, change 3-5 items from `"needs_review"` to `"approved"`.

**Step 3: Run evaluation on approved items**

```bash
python evaluation/ragas_eval.py
```

Expected: `evaluation/results/ragas_overall.json`, `ragas_by_category.json`, `ragas_by_doc.json` created

**Step 4: Print report**

```bash
python evaluation/report.py
```

Expected: tables printed with real scores

**Step 5: Commit**

```bash
git add evaluation/
git commit -m "feat: complete evaluation framework — generate, eval, report"
```

---

## Execution Order Summary

```
1. pip install ragas datasets
2. python evaluation/generate_dataset.py       <- generate Q&A
3. [manual] review dataset.json               <- approve/reject
4. python evaluation/ragas_eval.py            <- compute RAGAS
5. python evaluation/report.py               <- view results
```

## Notes for Thesis

- Tabel dari `ragas_by_category.json` -> bab Hasil Penelitian
- Analisis gap antar kategori (factoid vs inferential) -> bab Pembahasan
- Jika inferential jauh di bawah target -> temuan riset valid, bukan kegagalan
- `ragas_by_doc.json` berguna untuk menjelaskan variasi kualitas antar jenis dokumen
