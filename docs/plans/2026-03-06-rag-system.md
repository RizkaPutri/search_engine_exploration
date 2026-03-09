# PDF Multimodal RAG System Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a complete PDF Multimodal RAG system that accepts Indonesian queries, searches across PDF documents (text, tables, images, scans), and returns accurate answers with document+page citations.

**Architecture:** PDFs are parsed into typed chunks (text/table/image), embedded locally with BAAI/bge-m3 (sentence-transformers, free), stored in Qdrant + BM25 index. At query time, hybrid search (dense + BM25 via RRF) retrieves top-30 candidates, a local cross-encoder reranker narrows to top-5, and Claude generates the final answer with citations.

**Tech Stack:** Python, pymupdf, pdfplumber, pytesseract, anthropic, sentence-transformers (BAAI/bge-m3 + cross-encoder), qdrant-client, rank-bm25, fastapi, uvicorn, python-dotenv, Pillow

---

## Notes for Implementer

- All paths relative to `D:\rizka\tesis exploration`
- Run all commands from `D:\rizka\tesis exploration` unless noted
- `.env` must exist with keys (see Task 1)
- Qdrant must be running via Docker for integration steps
- Use `python -m pytest` (not bare `pytest`)
- Mock all external APIs (Anthropic, Qdrant) in unit tests
- bge-m3 vector size = **1024** (not 1536)
- bge-m3 first run downloads model (~2GB) — this is expected

---

### Task 1: Project Foundation

**Files:**
- Create: `docker-compose.yml`
- Create: `.env.example`
- Create: `src/__init__.py`, `src/ingestion/__init__.py`, `src/retrieval/__init__.py`, `src/generation/__init__.py`, `src/pipeline/__init__.py`
- Create: `data/pdfs/.gitkeep`, `data/cache/.gitkeep`
- Modify: `requirements.txt`

**Step 1: Create directory structure**

```bash
mkdir -p "D:\rizka\tesis exploration\src\ingestion" "D:\rizka\tesis exploration\src\retrieval" "D:\rizka\tesis exploration\src\generation" "D:\rizka\tesis exploration\src\pipeline" "D:\rizka\tesis exploration\api" "D:\rizka\tesis exploration\scripts" "D:\rizka\tesis exploration\data\pdfs" "D:\rizka\tesis exploration\data\cache" "D:\rizka\tesis exploration\tests"
```

**Step 2: Create empty `__init__.py` files**

```bash
touch src/__init__.py src/ingestion/__init__.py src/retrieval/__init__.py src/generation/__init__.py src/pipeline/__init__.py api/__init__.py
```

**Step 3: Create `docker-compose.yml`**

```yaml
version: "3.8"
services:
  qdrant:
    image: qdrant/qdrant:latest
    ports:
      - "6333:6333"
    volumes:
      - qdrant_data:/qdrant/storage

volumes:
  qdrant_data:
```

**Step 4: Create `.env.example`**

```
# Anthropic
ANTHROPIC_API_KEY=your_anthropic_key

# Qdrant
QDRANT_URL=http://localhost:6333
QDRANT_COLLECTION=documents

# Paths
DATA_DIR=data
CACHE_DIR=data/cache
BM25_INDEX_PATH=data/bm25_index.json
```

**Step 5: Update `requirements.txt`** (replace full content):

```
pymupdf>=1.23.0
pdfplumber>=0.10.0
pytesseract>=0.3.10
Pillow>=10.0.0
anthropic>=0.20.0
sentence-transformers>=2.2.0
qdrant-client>=1.7.0
rank-bm25>=0.2.2
fastapi>=0.110.0
uvicorn>=0.27.0
python-dotenv>=1.0.0
pytest>=7.4.0
ragas>=0.1.0
datasets
```

**Step 6: Install new dependencies**

```bash
pip install pymupdf pdfplumber pytesseract Pillow fastapi uvicorn
```

**Step 7: Create placeholder files**

```bash
touch data/pdfs/.gitkeep data/cache/.gitkeep
```

**Step 8: Commit**

```bash
git add . && git commit -m "feat: project foundation — structure, deps, docker-compose"
```

---

### Task 2: PDF Parser — Text & Table Extraction

**Files:**
- Create: `src/ingestion/pdf_parser.py`
- Create: `tests/test_pdf_parser.py`

**Context:** Extracts text per page using pymupdf (with pytesseract OCR fallback for scanned pages) and tables using pdfplumber (output as Markdown). `parse_pdf()` returns a combined list of chunk dicts.

**Step 1: Write failing test**

Create `tests/test_pdf_parser.py`:

```python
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
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_pdf_parser.py -v 2>&1
```

Expected: ImportError

**Step 3: Create `src/ingestion/pdf_parser.py`**

```python
import fitz  # pymupdf
import pdfplumber
import pytesseract
from pathlib import Path
from PIL import Image
import os
from dotenv import load_dotenv

load_dotenv()

CACHE_DIR = Path(os.getenv("CACHE_DIR", "data/cache"))


def extract_text_pages(pdf_path: str, doc_name: str = None) -> list:
    """Extract text from each page. Falls back to OCR for scanned pages."""
    doc_name = doc_name or Path(pdf_path).name
    pages = []
    doc = fitz.open(pdf_path)
    for i, page in enumerate(doc):
        text = page.get_text().strip()
        if not text:
            text = _ocr_page(page, doc_name, i + 1)
        if text:
            pages.append({
                "page_num": i + 1,
                "text": text,
                "chunk_type": "text",
                "doc_name": doc_name,
                "section": None,
            })
    doc.close()
    return pages


def _ocr_page(page, doc_name: str, page_num: int) -> str:
    """Render page to image and run pytesseract OCR."""
    try:
        mat = fitz.Matrix(2.0, 2.0)
        pix = page.get_pixmap(matrix=mat)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        text = pytesseract.image_to_string(img, lang="ind+eng")
        return text.strip()
    except Exception as e:
        print(f"[WARNING] OCR failed for {doc_name} p.{page_num}: {e}")
        return ""


def _table_to_markdown(table: list) -> str:
    """Convert pdfplumber table (list of lists) to Markdown."""
    if not table:
        return ""
    rows = []
    for i, row in enumerate(table):
        cells = [str(cell or "").replace("\n", " ").strip() for cell in row]
        rows.append("| " + " | ".join(cells) + " |")
        if i == 0:
            rows.append("| " + " | ".join(["---"] * len(cells)) + " |")
    return "\n".join(rows)


def extract_tables(pdf_path: str, doc_name: str = None) -> list:
    """Extract tables using pdfplumber, return as Markdown chunks."""
    doc_name = doc_name or Path(pdf_path).name
    tables = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            for table in page.extract_tables():
                if not table:
                    continue
                md = _table_to_markdown(table)
                if md:
                    tables.append({
                        "page_num": i + 1,
                        "text": md,
                        "chunk_type": "table",
                        "doc_name": doc_name,
                        "section": None,
                    })
    return tables


def parse_pdf(pdf_path: str, doc_name: str = None) -> list:
    """Full PDF parse: text pages + tables. Returns combined chunk list."""
    doc_name = doc_name or Path(pdf_path).name
    chunks = []
    chunks.extend(extract_text_pages(pdf_path, doc_name))
    chunks.extend(extract_tables(pdf_path, doc_name))
    return chunks
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_pdf_parser.py -v 2>&1
```

Expected: 3 tests PASS

**Step 5: Commit**

```bash
git add src/ingestion/pdf_parser.py tests/test_pdf_parser.py && git commit -m "feat: add PDF parser with text extraction, OCR fallback, table-to-markdown"
```

---

### Task 3: Chunker

**Files:**
- Create: `src/ingestion/chunker.py`
- Create: `tests/test_chunker.py`

**Context:** Text chunks use sliding window (512 words as token approximation, 64 overlap). Table chunks are atomic. Each chunk preserves full metadata.

**Step 1: Write failing test**

Create `tests/test_chunker.py`:

```python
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
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_chunker.py -v 2>&1
```

Expected: ImportError

**Step 3: Create `src/ingestion/chunker.py`**

```python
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
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_chunker.py -v 2>&1
```

Expected: 4 tests PASS

**Step 5: Commit**

```bash
git add src/ingestion/chunker.py tests/test_chunker.py && git commit -m "feat: add chunker with sliding-window text and atomic table support"
```

---

### Task 4: Embedder (BAAI/bge-m3, local, free)

**Files:**
- Create: `src/ingestion/embedder.py`
- Create: `tests/test_embedder.py`

**Context:** Uses `BAAI/bge-m3` via sentence-transformers. Vector size = **1024**. First run downloads ~2GB model — cached after that. Model is mocked in tests (no download needed during test).

**Step 1: Write failing test**

Create `tests/test_embedder.py`:

```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unittest.mock import MagicMock, patch
import numpy as np


def test_embed_texts_returns_list_of_vectors():
    from src.ingestion import embedder
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[0.1] * 1024])
    embedder._model = mock_model

    result = embedder.embed_texts(["Teks pertama"])

    assert isinstance(result, list)
    assert len(result) == 1
    assert len(result[0]) == 1024


def test_embed_texts_batches_large_input():
    from src.ingestion import embedder
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[0.1] * 1024] * 16)
    embedder._model = mock_model

    result = embedder.embed_texts(["text"] * 20, batch_size=16)

    assert mock_model.encode.call_count == 2
    assert len(result) == 20


def test_embed_query_returns_single_vector():
    from src.ingestion import embedder
    mock_model = MagicMock()
    mock_model.encode.return_value = np.array([[0.5] * 1024])
    embedder._model = mock_model

    result = embedder.embed_query("query test")

    assert isinstance(result, list)
    assert len(result) == 1024
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_embedder.py -v 2>&1
```

Expected: ImportError

**Step 3: Create `src/ingestion/embedder.py`**

```python
from typing import List
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-m3"
VECTOR_SIZE = 1024

_model = None


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        print(f"[Embedder] Loading {MODEL_NAME} (first run downloads ~2GB)...")
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: List[str], batch_size: int = 16) -> List[List[float]]:
    """Embed a list of texts. Returns list of 1024-dim vectors."""
    model = _get_model()
    all_embeddings = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        vecs = model.encode(batch, normalize_embeddings=True)
        all_embeddings.extend(vecs.tolist())
    return all_embeddings


def embed_query(query: str) -> List[float]:
    """Embed a single query string. Returns 1024-dim vector."""
    return embed_texts([query])[0]
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_embedder.py -v 2>&1
```

Expected: 3 tests PASS

**Step 5: Commit**

```bash
git add src/ingestion/embedder.py tests/test_embedder.py && git commit -m "feat: add local BAAI/bge-m3 embedder (1024-dim, free, no API key)"
```

---

### Task 5: Vector Store (Qdrant)

**Files:**
- Create: `src/retrieval/vector_store.py`
- Create: `tests/test_vector_store.py`

**Context:** Qdrant wrapper. Vector size = **1024** (bge-m3). All Qdrant calls mocked in unit tests.

**Step 1: Write failing test**

Create `tests/test_vector_store.py`:

```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unittest.mock import MagicMock


def test_upsert_chunks_calls_qdrant_upsert():
    from src.retrieval.vector_store import upsert_chunks
    mock_client = MagicMock()
    chunks = [{"text": "Teks", "page_num": 1, "doc_name": "a.pdf", "chunk_type": "text", "section": None}]
    embeddings = [[0.1] * 1024]
    upsert_chunks(mock_client, "test_col", chunks, embeddings)
    assert mock_client.upsert.called


def test_search_returns_list_of_dicts():
    from src.retrieval.vector_store import search
    mock_hit = MagicMock()
    mock_hit.payload = {"text": "hasil", "doc_name": "a.pdf", "page_num": 1, "chunk_type": "text", "section": None}
    mock_hit.score = 0.9
    mock_client = MagicMock()
    mock_client.search.return_value = [mock_hit]

    results = search(mock_client, "test_col", [0.1] * 1024, top_k=5)

    assert len(results) == 1
    assert results[0]["text"] == "hasil"
    assert results[0]["score"] == 0.9
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_vector_store.py -v 2>&1
```

Expected: ImportError

**Step 3: Create `src/retrieval/vector_store.py`**

```python
import os
import uuid
from typing import List
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("QDRANT_COLLECTION", "documents")
VECTOR_SIZE = 1024  # BAAI/bge-m3


def get_client() -> QdrantClient:
    return QdrantClient(url=QDRANT_URL, timeout=10)


def ensure_collection(client: QdrantClient, collection: str = COLLECTION_NAME):
    """Create collection if it doesn't exist."""
    existing = [c.name for c in client.get_collections().collections]
    if collection not in existing:
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
        )


def upsert_chunks(client: QdrantClient, collection: str, chunks: List[dict], embeddings: List[List[float]]):
    """Upsert chunks with embeddings into Qdrant."""
    points = [
        PointStruct(id=str(uuid.uuid4()), vector=vector, payload=chunk)
        for chunk, vector in zip(chunks, embeddings)
    ]
    client.upsert(collection_name=collection, points=points)


def search(client: QdrantClient, collection: str, query_vector: List[float], top_k: int = 30) -> List[dict]:
    """Search Qdrant. Returns list of payload dicts with score field."""
    hits = client.search(collection_name=collection, query_vector=query_vector, limit=top_k)
    results = []
    for hit in hits:
        item = dict(hit.payload)
        item["score"] = hit.score
        results.append(item)
    return results
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_vector_store.py -v 2>&1
```

Expected: 2 tests PASS

**Step 5: Commit**

```bash
git add src/retrieval/vector_store.py tests/test_vector_store.py && git commit -m "feat: add Qdrant vector store (1024-dim for bge-m3)"
```

---

### Task 6: BM25 Index

**Files:**
- Create: `src/retrieval/bm25_index.py`
- Create: `tests/test_bm25_index.py`

**Step 1: Write failing test**

Create `tests/test_bm25_index.py`:

```python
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
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_bm25_index.py -v 2>&1
```

Expected: ImportError

**Step 3: Create `src/retrieval/bm25_index.py`**

```python
import json
from typing import List
from rank_bm25 import BM25Okapi


class BM25Index:
    def __init__(self, chunks: List[dict]):
        self.chunks = chunks
        tokenized = [c["text"].lower().split() for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

    def search(self, query: str, top_k: int = 30) -> List[dict]:
        tokens = query.lower().split()
        scores = self.bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        results = []
        for idx, score in ranked[:top_k]:
            if score > 0:
                item = dict(self.chunks[idx])
                item["score"] = float(score)
                results.append(item)
        return results

    def save(self, path: str):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "BM25Index":
        with open(path, encoding="utf-8") as f:
            chunks = json.load(f)
        return cls(chunks)
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_bm25_index.py -v 2>&1
```

Expected: 3 tests PASS

**Step 5: Commit**

```bash
git add src/retrieval/bm25_index.py tests/test_bm25_index.py && git commit -m "feat: add BM25 index with persist/load"
```

---

### Task 7: Hybrid Search (RRF Fusion)

**Files:**
- Create: `src/retrieval/hybrid_search.py`
- Create: `tests/test_hybrid_search.py`

**Context:** RRF fuses dense (Qdrant) + sparse (BM25) results. Deduplicates by `(doc_name, page_num, chunk_type)`. Returns top-30.

**Step 1: Write failing test**

Create `tests/test_hybrid_search.py`:

```python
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
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_hybrid_search.py -v 2>&1
```

Expected: ImportError

**Step 3: Create `src/retrieval/hybrid_search.py`**

```python
from typing import List


def rrf_fusion(dense_results: List[dict], sparse_results: List[dict], top_k: int = 30, k: int = 60) -> List[dict]:
    """Reciprocal Rank Fusion. Deduplicates by (doc_name, page_num, chunk_type)."""
    scores = {}
    registry = {}

    for rank, item in enumerate(dense_results):
        key = (item["doc_name"], item["page_num"], item["chunk_type"])
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
        registry[key] = item

    for rank, item in enumerate(sparse_results):
        key = (item["doc_name"], item["page_num"], item["chunk_type"])
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
        registry[key] = item

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    results = []
    for key, rrf_score in ranked[:top_k]:
        item = dict(registry[key])
        item["rrf_score"] = rrf_score
        results.append(item)
    return results


def hybrid_search(qdrant_client, bm25_index, collection: str, query: str,
                  query_vector: List[float], top_k: int = 30) -> List[dict]:
    """Run dense + sparse search and fuse with RRF."""
    from src.retrieval.vector_store import search as dense_search
    dense = dense_search(qdrant_client, collection, query_vector, top_k=top_k)
    sparse = bm25_index.search(query, top_k=top_k)
    return rrf_fusion(dense, sparse, top_k=top_k)
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_hybrid_search.py -v 2>&1
```

Expected: 3 tests PASS

**Step 5: Commit**

```bash
git add src/retrieval/hybrid_search.py tests/test_hybrid_search.py && git commit -m "feat: add hybrid search with RRF fusion"
```

---

### Task 8: Reranker

**Files:**
- Create: `src/retrieval/reranker.py`
- Create: `tests/test_reranker.py`

**Context:** Uses `cross-encoder/ms-marco-MiniLM-L-6-v2`. Model is lazy-loaded and mocked in tests.

**Step 1: Write failing test**

Create `tests/test_reranker.py`:

```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unittest.mock import MagicMock, patch
import numpy as np


def _chunk(text, page=1):
    return {"text": text, "doc_name": "a.pdf", "page_num": page, "chunk_type": "text", "section": None, "rrf_score": 0.5}


def test_rerank_returns_top_k_sorted_by_score():
    from src.retrieval.reranker import rerank
    candidates = [_chunk("A"), _chunk("B", page=2), _chunk("C", page=3)]
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0.2, 0.9, 0.5])

    with patch("src.retrieval.reranker._get_model", return_value=mock_model):
        result = rerank("query", candidates, top_k=2)

    assert len(result) == 2
    assert result[0]["text"] == "B"
    assert result[1]["text"] == "C"


def test_rerank_handles_fewer_candidates_than_top_k():
    from src.retrieval.reranker import rerank
    candidates = [_chunk("Satu")]
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0.8])

    with patch("src.retrieval.reranker._get_model", return_value=mock_model):
        result = rerank("query", candidates, top_k=5)

    assert len(result) == 1


def test_rerank_adds_rerank_score_field():
    from src.retrieval.reranker import rerank
    candidates = [_chunk("X")]
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0.75])

    with patch("src.retrieval.reranker._get_model", return_value=mock_model):
        result = rerank("query", candidates, top_k=1)

    assert "rerank_score" in result[0]
    assert abs(result[0]["rerank_score"] - 0.75) < 0.01
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_reranker.py -v 2>&1
```

Expected: ImportError

**Step 3: Create `src/retrieval/reranker.py`**

```python
from typing import List
from sentence_transformers import CrossEncoder

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_model_instance = None


def _get_model() -> CrossEncoder:
    global _model_instance
    if _model_instance is None:
        print(f"[Reranker] Loading {MODEL_NAME}...")
        _model_instance = CrossEncoder(MODEL_NAME)
    return _model_instance


def rerank(query: str, candidates: List[dict], top_k: int = 5) -> List[dict]:
    """Rerank candidates using cross-encoder. Returns top_k sorted by score."""
    if not candidates:
        return []
    model = _get_model()
    pairs = [(query, c["text"]) for c in candidates]
    scores = model.predict(pairs)
    ranked = sorted(zip(scores, candidates), key=lambda x: x[0], reverse=True)
    results = []
    for score, item in ranked[:top_k]:
        result = dict(item)
        result["rerank_score"] = float(score)
        results.append(result)
    return results
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_reranker.py -v 2>&1
```

Expected: 3 tests PASS

**Step 5: Commit**

```bash
git add src/retrieval/reranker.py tests/test_reranker.py && git commit -m "feat: add cross-encoder reranker"
```

---

### Task 9: Claude Generator

**Files:**
- Create: `src/generation/claude_generator.py`
- Create: `tests/test_claude_generator.py`

**Step 1: Write failing test**

Create `tests/test_claude_generator.py`:

```python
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
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_claude_generator.py -v 2>&1
```

Expected: ImportError

**Step 3: Create `src/generation/claude_generator.py`**

```python
import os
import anthropic
from typing import List
from dotenv import load_dotenv

load_dotenv()

anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))
MODEL = "claude-sonnet-4-6"


def format_context(chunks: List[dict]) -> str:
    parts = []
    for i, chunk in enumerate(chunks, 1):
        parts.append(f"[Sumber {i}: {chunk['doc_name']}, Halaman {chunk['page_num']}]\n{chunk['text']}")
    return "\n\n---\n\n".join(parts)


def generate(query: str, chunks: List[dict]) -> dict:
    """Generate answer from query + retrieved chunks. Returns {answer, sources}."""
    context = format_context(chunks)
    prompt = f"""Kamu adalah asisten yang menjawab pertanyaan berdasarkan dokumen yang diberikan.
Jawab HANYA berdasarkan konteks di bawah. Jika tidak ada, katakan "Informasi tidak ditemukan dalam dokumen."

Pertanyaan: {query}

Konteks:
{context}

Jawab secara akurat dan ringkas dalam Bahasa Indonesia."""

    message = anthropic_client.messages.create(
        model=MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = message.content[0].text
    sources = [
        {"doc": c["doc_name"], "page": c["page_num"], "chunk": c["text"][:100]}
        for c in chunks
    ]
    return {"answer": answer, "sources": sources}
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_claude_generator.py -v 2>&1
```

Expected: 3 tests PASS

**Step 5: Commit**

```bash
git add src/generation/claude_generator.py tests/test_claude_generator.py && git commit -m "feat: add Claude generator with bilingual prompt and citation"
```

---

### Task 10: Query Pipeline

**Files:**
- Create: `src/pipeline/query_pipeline.py`
- Create: `tests/test_query_pipeline.py`

**Context:** Orchestrates embed → hybrid search → rerank → generate. This is the function imported by `ragas_eval.py`.

**Step 1: Write failing test**

Create `tests/test_query_pipeline.py`:

```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unittest.mock import MagicMock, patch


def test_run_query_returns_answer_and_sources():
    from src.pipeline.query_pipeline import run_query
    mock_chunk = {"text": "Info penting.", "doc_name": "a.pdf", "page_num": 1, "chunk_type": "text", "section": None}
    expected = {"answer": "Info penting.", "sources": [{"doc": "a.pdf", "page": 1, "chunk": "Info"}]}

    with patch("src.pipeline.query_pipeline.embed_query", return_value=[0.1] * 1024), \
         patch("src.pipeline.query_pipeline.hybrid_search", return_value=[mock_chunk]), \
         patch("src.pipeline.query_pipeline.rerank", return_value=[mock_chunk]), \
         patch("src.pipeline.query_pipeline.generate", return_value=expected):
        result = run_query("Apa info penting?")

    assert result["answer"] == "Info penting."
    assert "sources" in result


def test_run_query_raises_if_bm25_missing(tmp_path):
    import src.pipeline.query_pipeline as qp
    qp._bm25_index = None
    original_path = qp.BM25_PATH
    qp.BM25_PATH = str(tmp_path / "nonexistent.json")

    with patch("src.pipeline.query_pipeline.embed_query", return_value=[0.1] * 1024), \
         patch("src.pipeline.query_pipeline.get_client", return_value=MagicMock()):
        try:
            run_query("query")
            assert False, "Expected FileNotFoundError"
        except FileNotFoundError:
            pass
        finally:
            qp.BM25_PATH = original_path
            qp._bm25_index = None
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_query_pipeline.py -v 2>&1
```

Expected: ImportError

**Step 3: Create `src/pipeline/query_pipeline.py`**

```python
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from src.ingestion.embedder import embed_query
from src.retrieval.vector_store import get_client, COLLECTION_NAME
from src.retrieval.bm25_index import BM25Index
from src.retrieval.hybrid_search import hybrid_search
from src.retrieval.reranker import rerank
from src.generation.claude_generator import generate

BM25_PATH = os.getenv("BM25_INDEX_PATH", "data/bm25_index.json")
_bm25_index = None


def _get_bm25() -> BM25Index:
    global _bm25_index
    if _bm25_index is None:
        if not Path(BM25_PATH).exists():
            raise FileNotFoundError(f"BM25 index not found at {BM25_PATH}. Run ingest first.")
        _bm25_index = BM25Index.load(BM25_PATH)
    return _bm25_index


def run_query(query: str, top_k_retrieve: int = 30, top_k_rerank: int = 5) -> dict:
    """Full query pipeline: embed → hybrid search → rerank → generate."""
    query_vector = embed_query(query)
    qdrant_client = get_client()
    bm25 = _get_bm25()
    candidates = hybrid_search(qdrant_client, bm25, COLLECTION_NAME, query, query_vector, top_k=top_k_retrieve)
    top_chunks = rerank(query, candidates, top_k=top_k_rerank)
    return generate(query, top_chunks)
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_query_pipeline.py -v 2>&1
```

Expected: 2 tests PASS

**Step 5: Commit**

```bash
git add src/pipeline/query_pipeline.py tests/test_query_pipeline.py && git commit -m "feat: add query pipeline orchestrating full RAG flow"
```

---

### Task 11: Ingest Pipeline

**Files:**
- Create: `src/pipeline/ingest_pipeline.py`
- Create: `tests/test_ingest_pipeline.py`

**Step 1: Write failing test**

Create `tests/test_ingest_pipeline.py`:

```python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from unittest.mock import MagicMock, patch


def test_ingest_pdf_calls_all_stages():
    from src.pipeline.ingest_pipeline import ingest_pdf
    mock_chunks = [{"text": "Teks.", "page_num": 1, "doc_name": "test.pdf", "chunk_type": "text", "section": None}]

    with patch("src.pipeline.ingest_pipeline.parse_pdf", return_value=mock_chunks), \
         patch("src.pipeline.ingest_pipeline.chunk_pages", return_value=mock_chunks), \
         patch("src.pipeline.ingest_pipeline.embed_texts", return_value=[[0.1] * 1024]), \
         patch("src.pipeline.ingest_pipeline.upsert_chunks") as mock_upsert, \
         patch("src.pipeline.ingest_pipeline.BM25Index") as mock_bm25_cls:
        mock_bm25 = MagicMock()
        mock_bm25_cls.return_value = mock_bm25
        mock_bm25_cls.load.return_value = MagicMock(chunks=[])
        result = ingest_pdf("test.pdf", MagicMock(), "test_col", "/tmp/bm25.json")

    assert mock_upsert.called
    assert result["chunks_ingested"] == 1
    assert result["doc"] == "test.pdf"


def test_ingest_pdf_returns_zero_for_empty_pdf():
    from src.pipeline.ingest_pipeline import ingest_pdf
    with patch("src.pipeline.ingest_pipeline.parse_pdf", return_value=[]), \
         patch("src.pipeline.ingest_pipeline.chunk_pages", return_value=[]):
        result = ingest_pdf("empty.pdf", MagicMock(), "col", "/tmp/bm25.json")
    assert result["chunks_ingested"] == 0
```

**Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_ingest_pipeline.py -v 2>&1
```

Expected: ImportError

**Step 3: Create `src/pipeline/ingest_pipeline.py`**

```python
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from src.ingestion.pdf_parser import parse_pdf
from src.ingestion.chunker import chunk_pages
from src.ingestion.embedder import embed_texts
from src.retrieval.vector_store import upsert_chunks, COLLECTION_NAME
from src.retrieval.bm25_index import BM25Index

BM25_PATH = os.getenv("BM25_INDEX_PATH", "data/bm25_index.json")


def ingest_pdf(pdf_path: str, qdrant_client, collection: str = COLLECTION_NAME, bm25_path: str = BM25_PATH) -> dict:
    """Parse, chunk, embed, and store a single PDF. Updates BM25 index."""
    doc_name = Path(pdf_path).name
    raw_pages = parse_pdf(pdf_path, doc_name=doc_name)
    chunks = chunk_pages(raw_pages)
    if not chunks:
        return {"doc": doc_name, "chunks_ingested": 0}

    embeddings = embed_texts([c["text"] for c in chunks])
    upsert_chunks(qdrant_client, collection, chunks, embeddings)

    existing = BM25Index.load(bm25_path).chunks if Path(bm25_path).exists() else []
    idx = BM25Index(existing + chunks)
    Path(bm25_path).parent.mkdir(parents=True, exist_ok=True)
    idx.save(bm25_path)

    return {"doc": doc_name, "chunks_ingested": len(chunks)}


def ingest_folder(folder_path: str, qdrant_client, collection: str = COLLECTION_NAME, bm25_path: str = BM25_PATH) -> list:
    """Ingest all PDFs in a folder."""
    results = []
    for pdf in Path(folder_path).glob("*.pdf"):
        print(f"Ingesting {pdf.name}...")
        result = ingest_pdf(str(pdf), qdrant_client, collection, bm25_path)
        print(f"  -> {result['chunks_ingested']} chunks")
        results.append(result)
    return results
```

**Step 4: Run test to verify it passes**

```bash
python -m pytest tests/test_ingest_pipeline.py -v 2>&1
```

Expected: 2 tests PASS

**Step 5: Commit**

```bash
git add src/pipeline/ingest_pipeline.py tests/test_ingest_pipeline.py && git commit -m "feat: add ingest pipeline orchestrating parse-chunk-embed-store"
```

---

### Task 12: FastAPI + CLI Scripts

**Files:**
- Create: `api/main.py`
- Create: `scripts/ingest_docs.py`
- Create: `scripts/query_test.py`

**Step 1: Create `api/main.py`**

```python
import os
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()

from src.pipeline.query_pipeline import run_query
from src.pipeline.ingest_pipeline import ingest_pdf
from src.retrieval.vector_store import get_client, ensure_collection, COLLECTION_NAME

app = FastAPI(title="PDF Multimodal RAG", version="1.0.0")
qdrant = get_client()
ensure_collection(qdrant)


class QueryRequest(BaseModel):
    query: str
    top_k_retrieve: int = 30
    top_k_rerank: int = 5


class IngestRequest(BaseModel):
    pdf_path: str


@app.post("/query")
def query_endpoint(req: QueryRequest):
    try:
        return run_query(req.query, req.top_k_retrieve, req.top_k_rerank)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest")
def ingest_endpoint(req: IngestRequest):
    if not Path(req.pdf_path).exists():
        raise HTTPException(status_code=400, detail=f"File not found: {req.pdf_path}")
    try:
        return ingest_pdf(req.pdf_path, qdrant, COLLECTION_NAME)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok"}
```

**Step 2: Create `scripts/ingest_docs.py`**

```python
#!/usr/bin/env python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv
load_dotenv()

from src.pipeline.ingest_pipeline import ingest_folder
from src.retrieval.vector_store import get_client, ensure_collection, COLLECTION_NAME

if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "data/pdfs"
    print(f"Ingesting PDFs from: {folder}")
    client = get_client()
    ensure_collection(client)
    results = ingest_folder(folder, client, COLLECTION_NAME)
    total = sum(r["chunks_ingested"] for r in results)
    print(f"\nDone. {len(results)} documents, {total} total chunks ingested.")
```

**Step 3: Create `scripts/query_test.py`**

```python
#!/usr/bin/env python
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dotenv import load_dotenv
load_dotenv()

from src.pipeline.query_pipeline import run_query

if __name__ == "__main__":
    print("PDF RAG Query Tester — ketik query, Enter untuk jawab, Ctrl+C untuk keluar\n")
    while True:
        try:
            query = input("Query: ").strip()
            if not query:
                continue
            print("\nMemproses...")
            result = run_query(query)
            print(f"\nJawaban:\n{result['answer']}\n")
            print("Sumber:")
            for s in result["sources"]:
                print(f"  - {s['doc']}, halaman {s['page']}")
            print()
        except KeyboardInterrupt:
            print("\nKeluar.")
            break
        except Exception as e:
            print(f"[ERROR] {e}\n")
```

**Step 4: Run all tests**

```bash
python -m pytest tests/ -v 2>&1
```

Expected: All tests PASS

**Step 5: Commit**

```bash
git add api/main.py scripts/ingest_docs.py scripts/query_test.py && git commit -m "feat: add FastAPI endpoints and CLI scripts"
```

---

## Final Verification (End-to-End)

```bash
# 1. Start Qdrant
docker compose up -d

# 2. Create .env from .env.example and fill ANTHROPIC_API_KEY

# 3. Place PDFs in data/pdfs/

# 4. Ingest
python scripts/ingest_docs.py

# 5. Test query
python scripts/query_test.py

# 6. Start API
uvicorn api.main:app --reload
# Open http://localhost:8000/docs
```

## Run All Tests (No API Keys Needed)

```bash
python -m pytest tests/ -v
```
