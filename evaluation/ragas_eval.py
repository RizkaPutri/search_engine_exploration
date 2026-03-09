import json
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Add project root to path so we can import query_pipeline
sys.path.insert(0, str(Path(__file__).parent.parent))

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
    from src.pipeline.query_pipeline import run_query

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
