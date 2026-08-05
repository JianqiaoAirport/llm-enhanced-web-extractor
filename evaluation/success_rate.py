"""
Success Rate computation: reads evaluation_details.csv and prints
Strict (>0.99) and Acceptable (>0.90) ROUGE-F1 thresholds per model/dataset.

Usage:
    cd evaluation && python success_rate.py
    # or from project root: python evaluation/success_rate.py
"""

import csv
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CSV = PROJECT_ROOT / "evaluation" / "evaluation_details.csv"


def calculate_success_rates(csv_file_path):
    stats = defaultdict(lambda: defaultdict(lambda: {"total": 0, "strict": 0, "acceptable": 0}))

    try:
        with open(csv_file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                model = row["model"]
                dataset = row["dataset"]

                try:
                    rouge_f1 = float(row["rouge_f1"])
                except ValueError:
                    rouge_f1 = 0.0

                stats[model][dataset]["total"] += 1

                if rouge_f1 > 0.99:
                    stats[model][dataset]["strict"] += 1
                    stats[model][dataset]["acceptable"] += 1
                elif rouge_f1 > 0.90:
                    stats[model][dataset]["acceptable"] += 1

    except FileNotFoundError:
        print(f"[Error] File not found: {csv_file_path}")
        return

    print(f"{'Model':<20} | {'Dataset':<25} | {'Strict Acc (>0.99)':<25} | {'Acceptable Acc (>0.90)':<25}")
    print("-" * 105)

    for model, datasets in stats.items():
        for dataset, counts in datasets.items():
            total = counts["total"]
            if total == 0:
                continue

            strict_pct = (counts["strict"] / total) * 100
            acceptable_pct = (counts["acceptable"] / total) * 100

            strict_display = f"{strict_pct:>6.2f}% ({counts['strict']}/{total})"
            acceptable_display = f"{acceptable_pct:>6.2f}% ({counts['acceptable']}/{total})"

            print(f"{model:<20} | {dataset:<25} | {strict_display:<25} | {acceptable_display:<25}")


if __name__ == "__main__":
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_CSV
    print("=== Computing Success Rate Metrics ===")
    calculate_success_rates(csv_path)
    print("\n=== Done ===")
