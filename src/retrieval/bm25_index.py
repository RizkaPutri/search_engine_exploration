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
