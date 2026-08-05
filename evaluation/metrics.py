"""
Evaluation script: computes ROUGE-Lsum and BLEU scores for all models on all datasets.

Usage:
    cd evaluation && python metrics.py
    # or from project root: python evaluation/metrics.py
"""

import os
import re
import csv
from pathlib import Path
from rouge_score import rouge_scorer
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.tokenize import word_tokenize
from collections import defaultdict
import nltk

# Uncomment if punkt tokenizer not yet downloaded
# nltk.download('punkt')
# nltk.download('punkt_tab')

# Initialize scorers
scorer = rouge_scorer.RougeScorer(['rougeLsum'], use_stemmer=True)
smooth = SmoothingFunction().method1

# Dataset / Output layout
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_ROOT = PROJECT_ROOT / "dataset"
OUTPUT_ROOT = PROJECT_ROOT / "output"

NORMAL_DATASETS = ["fundus"]
GOOGLE_NEWS_DATASETS = [
    "google_news_ai", "google_news_bio", "google_news_ce", "google_news_cs", "google_news_qc"
]
FLAT_DATASETS = [
    "l3s-gn1", "scrapinghub"
]


def normalize_news_format(text: str) -> str:
    text = text.strip()
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    lines = [line.strip() for line in text.split('\n')]
    non_empty_lines = [line for line in lines if line]

    if not non_empty_lines:
        return ""

    title = non_empty_lines[0]
    body_lines = non_empty_lines[1:]
    body = '\n'.join(body_lines)
    body = re.sub(r'\n\s*\n+', '\n', body)

    return f"{title}\n\n{body.strip()}"


def load_existing_scores(csv_path):
    cache = {}
    if os.path.exists(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                key = (row["model"], row["dataset"], row["file_name"])
                cache[key] = {
                    "model": row["model"],
                    "dataset": row["dataset"],
                    "file_name": row["file_name"],
                    "rouge_precision": float(row["rouge_precision"]),
                    "rouge_recall": float(row["rouge_recall"]),
                    "rouge_f1": float(row["rouge_f1"]),
                    "bleu": float(row["bleu"])
                }
        print(f"[Info] Loaded {len(cache)} cached records, will skip re-computation.")
    return cache


def evaluate_pair(ref_path, hyp_path):
    with open(ref_path, "r", encoding="utf-8") as f:
        reference = normalize_news_format(f.read())

    if not reference:
        return None

    if hyp_path.exists():
        with open(hyp_path, "r", encoding="utf-8") as f:
            hypothesis = normalize_news_format(f.read())
        if not hypothesis:
            pass
    else:
        hypothesis = ""

    rouge = scorer.score(reference, hypothesis)["rougeLsum"]
    ref_tokens = word_tokenize(reference)
    hyp_tokens = word_tokenize(hypothesis)

    if not hyp_tokens:
        bleu = 0.0
    else:
        bleu = sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smooth)

    return {
        "rouge_precision": rouge.precision,
        "rouge_recall": rouge.recall,
        "rouge_f1": rouge.fmeasure,
        "bleu": bleu
    }


def evaluate_dataset(model_path, dataset_name, existing_cache):
    model_name = model_path.name
    scores = []
    label_dir = DATASET_ROOT / dataset_name / "label"
    model_dir = model_path / dataset_name / "html"

    if not model_dir.exists():
        print(f"[Missing Dir] {model_dir}")

    for ref_file in label_dir.glob("*.txt"):
        hyp_file = model_dir / ref_file.name

        cache_key = (model_name, dataset_name, ref_file.name)
        if cache_key in existing_cache:
            scores.append(existing_cache[cache_key])
            continue

        score = evaluate_pair(ref_file, hyp_file)
        if score:
            score["model"] = model_name
            score["dataset"] = dataset_name
            score["file_name"] = ref_file.name
            scores.append(score)

    return scores


def evaluate_google_news(model_path, existing_cache):
    overall_scores = []
    subset_scores = {}
    model_name = model_path.name

    for sub in GOOGLE_NEWS_DATASETS:
        scores = []
        dataset_path_str = f"google_news_ours/{sub}"
        label_dir = DATASET_ROOT / "google_news_ours" / sub / "label"
        model_dir = model_path / "google_news_ours" / sub / "html"

        if not model_dir.exists():
            print(f"[Missing Dir] {model_dir}")

        for ref_file in label_dir.glob("*.txt"):
            hyp_file = model_dir / ref_file.name

            cache_key = (model_name, dataset_path_str, ref_file.name)
            if cache_key in existing_cache:
                scores.append(existing_cache[cache_key])
                continue

            score = evaluate_pair(ref_file, hyp_file)
            if score:
                score["model"] = model_name
                score["dataset"] = dataset_path_str
                score["file_name"] = ref_file.name
                scores.append(score)

        subset_scores[sub] = scores
        overall_scores.extend(scores)

    return subset_scores, overall_scores


def evaluate_flat_datasets(model_path, existing_cache):
    overall_scores = []
    subset_scores = {}
    model_name = model_path.name

    for sub in FLAT_DATASETS:
        scores = []
        label_dir = DATASET_ROOT / sub / "label"
        model_dir = model_path / sub / "html"

        if not model_dir.exists():
            pass

        for ref_file in label_dir.glob("*.txt"):
            hyp_file = model_dir / ref_file.name

            cache_key = (model_name, sub, ref_file.name)
            if cache_key in existing_cache:
                scores.append(existing_cache[cache_key])
                continue

            score = evaluate_pair(ref_file, hyp_file)
            if score:
                score["model"] = model_name
                score["dataset"] = sub
                score["file_name"] = ref_file.name
                scores.append(score)

        subset_scores[sub] = scores
        overall_scores.extend(scores)

    return subset_scores, overall_scores


def average_scores(score_list):
    if not score_list:
        return {
            "rouge_precision": "N/A",
            "rouge_recall": "N/A",
            "rouge_f1": "N/A",
            "bleu": "N/A"
        }
    keys = ["rouge_precision", "rouge_recall", "rouge_f1", "bleu"]
    avg = {k: 100 * sum(s[k] for s in score_list) / len(score_list) for k in keys}
    return {k: f"{v:.2f}" for k, v in avg.items()}


def print_metric_summary(name, metrics):
    print(f"{name}: ROUGE-Lsum (P/R/F1) = {metrics['rouge_precision']} / {metrics['rouge_recall']} / {metrics['rouge_f1']} | BLEU = {metrics['bleu']}")


def main():
    results = defaultdict(dict)
    all_records = []

    csv_file_path = PROJECT_ROOT / "evaluation" / "evaluation_details.csv"
    existing_cache = load_existing_scores(csv_file_path)

    for model_dir in sorted(OUTPUT_ROOT.iterdir()):
        if not model_dir.is_dir():
            continue
        print(f"\n=== Evaluating model: {model_dir.name} ===")

        # 1. Normal datasets
        for dataset in NORMAL_DATASETS:
            scores = evaluate_dataset(model_dir, dataset, existing_cache)
            all_records.extend(scores)
            avg = average_scores(scores)
            results[model_dir.name][dataset] = avg
            print_metric_summary(dataset, avg)

        # 2. Google News datasets
        subset_scores, overall_scores = evaluate_google_news(model_dir, existing_cache)
        all_records.extend(overall_scores)
        print("google_news_ours:")
        for subset, scores in subset_scores.items():
            avg = average_scores(scores)
            results[model_dir.name][subset] = avg
            print_metric_summary(f"  {subset}", avg)

        overall_avg = average_scores(overall_scores)
        results[model_dir.name]["google_news_ours_total"] = overall_avg
        print_metric_summary("  TOTAL", overall_avg)

        # 3. Flat datasets (l3s-gn1, scrapinghub)
        flat_subset_scores, flat_overall_scores = evaluate_flat_datasets(model_dir, existing_cache)
        all_records.extend(flat_overall_scores)
        print("Flat Datasets:")
        for subset, scores in flat_subset_scores.items():
            avg = average_scores(scores)
            results[model_dir.name][subset] = avg
            print_metric_summary(f"  {subset}", avg)

        flat_overall_avg = average_scores(flat_overall_scores)
        results[model_dir.name]["flat_total"] = flat_overall_avg
        print_metric_summary("  TOTAL", flat_overall_avg)

    # Export all results to CSV
    if all_records:
        fieldnames = ["model", "dataset", "file_name", "rouge_precision", "rouge_recall", "rouge_f1", "bleu"]

        with open(csv_file_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            for record in all_records:
                writer.writerow({
                    "model": record.get("model"),
                    "dataset": record.get("dataset"),
                    "file_name": record.get("file_name"),
                    "rouge_precision": f"{record.get('rouge_precision', 0):.4f}",
                    "rouge_recall": f"{record.get('rouge_recall', 0):.4f}",
                    "rouge_f1": f"{record.get('rouge_f1', 0):.4f}",
                    "bleu": f"{record.get('bleu', 0):.4f}"
                })
        print(f"\n[Success] All scores saved to: {csv_file_path}")
    else:
        print("\n[Warning] No scoring data collected, CSV not generated.")

    return results


if __name__ == "__main__":
    main()
