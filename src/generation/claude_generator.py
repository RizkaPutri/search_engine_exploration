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
