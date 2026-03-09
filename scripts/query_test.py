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
