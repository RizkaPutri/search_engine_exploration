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
    try:
        message = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}]
        )
        raw = message.content[0].text
    except Exception as e:
        print(f"  [WARNING] API error for chunk {chunk.get('doc_name', '?')} p.{chunk.get('page_num', '?')}: {e}")
        return []
    pairs = parse_claude_response(raw)
    for pair in pairs:
        pair["id"] = str(uuid.uuid4())
        pair["source_doc"] = chunk.get("doc_name", "unknown")
        pair["page_num"] = chunk.get("page_num", None)
        pair["status"] = "needs_review"
    return pairs


def main():
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise EnvironmentError("ANTHROPIC_API_KEY environment variable is not set. Check your .env file.")
    anthropic_client = anthropic.Anthropic(api_key=api_key)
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
