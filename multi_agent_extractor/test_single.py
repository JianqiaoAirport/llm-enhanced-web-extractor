"""
Quick single-file test runner.

Usage:
    python test_single.py <path_to_html>
    python test_single.py ../dataset_cleaned/CleanPortalEval/html/washingtonpost.com_blog1_9.html
"""
import os
import sys
import json

from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "my_env.env"))

api_key = os.getenv("API_KEY_LLM_DS")
base_url = os.getenv("BASE_URL_DS")
model = os.getenv("MODEL_DS")

from log import init_logging
init_logging(model.split("/")[-1] if model else "unknown")

from extraction_pipeline import extract_text_pipeline


def main():
    if len(sys.argv) < 2:
        print("Usage: python test_single.py <html_file>")
        sys.exit(1)

    html_file = sys.argv[1]
    if not os.path.isfile(html_file):
        print(f"File not found: {html_file}")
        sys.exit(1)

    print(f"Model:  {model}")
    print(f"Input:  {html_file}")
    print("-" * 60)

    extracted_text, metadata = extract_text_pipeline(
        html_file,
        similarity_threshold=0.9,
        token_threshold=5000,
        api_key=api_key,
        base_url=base_url,
        model=model,
    )

    # --- Result ---
    print("=" * 60)
    print("EXTRACTED TEXT:")
    print("=" * 60)
    print(extracted_text)

    # --- Token usage ---
    usage = metadata["token_usage"]
    total_in = usage["total_input"]
    total_out = usage["total_output"]
    print("\n" + "-" * 60)
    print(f"Tokens  | input: {total_in:,}  output: {total_out:,}  total: {total_in + total_out:,}")

    # --- Trace ---
    print("\nTrace:")
    for step in metadata["trace"]:
        print(f"  - {step}")

    # --- Per-step token detail ---
    if usage["details"]:
        print("\nPer-step tokens:")
        for d in usage["details"]:
            print(f"  {d['step']}: input={d['input']:,}, output={d['output']:,}")


if __name__ == "__main__":
    main()
