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
