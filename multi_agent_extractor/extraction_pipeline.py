import os
import time
import logging
import json
from typing import List, Tuple, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from pathlib import Path
from agent_utils import *
from llm_html_parser import extract_text_llm
from difflib import SequenceMatcher

# Import the structural refiner and threshold
from refine_agent import refine_with_llm_structural, SHORT_TEXT_THRESHOLD

# Import the control agents (Ensure select_best_candidate_with_llm is in ctrl_agent.py)
from ctrl_agent import complete_check_with_llm_json, select_best_candidate_with_llm

# Centralized logging: fallback console handler is always active;
# call init_logging(model_name) to add file handler before processing.
from log import init_logging, aggregate_and_log_tokens

# --- Utility Functions ---

def compute_similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a, b).ratio()

# --- Core Decision Logic ---

def extract_text_pipeline(
    filename: str,
    similarity_threshold: float = 0.8,
    token_threshold: int = 5000,
    api_key: str = None,
    base_url: str = None,
    model: str = "glm-4-air-250414",
    force_fallback: bool = False
) -> Tuple[str, Dict]:
    """
    Returns: (final_text, execution_metadata)
    """
    
    # Initialize Tracking Data
    meta = {
        "filename": filename,
        "trace": [],
        "token_usage": {
            "total_input": 0,
            "total_output": 0,
            "details": []
        }
    }
    
    def log_trace(msg):
        logging.info(f"[{filename}] {msg}")
        meta["trace"].append(msg)

    def add_tokens(step_name, inp, outp):
        meta["token_usage"]["total_input"] += inp
        meta["token_usage"]["total_output"] += outp
        meta["token_usage"]["details"].append({
            "step": step_name,
            "input": inp,
            "output": outp
        })

    log_trace("Pipeline Started")

    # 1. Read Raw HTML
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            raw_html_content = f.read()
    except Exception as e:
        log_trace(f"Error reading HTML: {e}")
        raw_html_content = ""

    # 2. Traditional Extraction
    methods = ["trafilatura", "justext", "newspaper3k", "goose3"]
    results = []
    log_trace("Running Traditional Extractors")

    for method in methods:
        try:
            title, content = extract_from_html_file_traditional(filename, method=method)
            full_text = f"{title.strip()}\n\n\n{content.strip()}"
            results.append((method, full_text.strip()))
        except Exception as e:
            results.append((method, "")) 

    if force_fallback:
        log_trace("Force Fallback triggered. Skipping LLM.")
        return results[0][1], meta

    # 3. Compute pairwise similarity
    similarities = {}
    valid_results = [(i, r) for i, r in enumerate(results) if len(r[1]) > 50]
    
    if len(valid_results) >= 2:
        for idx_i, (original_i, res_i) in enumerate(valid_results):
            for idx_j in range(idx_i + 1, len(valid_results)):
                original_j, res_j = valid_results[idx_j]
                sim = compute_similarity(res_i[1], res_j[1])
                similarities[(original_i, original_j)] = sim

        agree_groups = []
        for (i, j), sim in similarities.items():
            if sim > similarity_threshold:
                agree_groups.append(i)
                agree_groups.append(j)
        agree_indices = sorted(set(agree_groups))
    else:
        agree_indices = []

    log_trace(f"Agreement Analysis: {len(agree_indices)} matching extractors found.")

    # ==========================================
    # 4. Decision Logic & Branching
    # ==========================================

    # --- Path A: High Agreement ---
    if len(agree_indices) >= 3:
        log_trace("Decision: High Agreement Detected.")
        agreed_results = [results[i] for i in agree_indices]
        
        # Select best base (Priority: Trafilatura > JusText > ...)
        selected_method, selected_content = agreed_results[0]
        for priority_method in ["trafilatura", "justext", "newspaper3k", "goose3"]:
            found = False
            for method, content in agreed_results:
                if method == priority_method:
                    selected_method, selected_content = method, content
                    found = True
                    break
            if found: break
        
        log_trace(f"Base Text Source: {selected_method}")
        logging.info(f"Base Text Source: {selected_method}")
        final_agreed_results = [(selected_method, selected_content)]
        for m, c in agreed_results:
            if m != selected_method:
                final_agreed_results.append((m, c))

        token_count = count_tokens_with_deepseek(selected_content)
        
        if token_count >= token_threshold:
            log_trace(f"Status: Long Text ({token_count}). Proceeding to Refine.")
            refined_text, r_in, r_out, r_trace = refine_with_llm_structural(final_agreed_results, raw_html_content, api_key, base_url, model)
            add_tokens("refine_structural", r_in, r_out)
            meta["trace"].extend(r_trace)
            return refined_text, meta
        else:
            # Completeness Check
            log_trace(f"Status: Short Text ({token_count}). Checking Completeness.")
            
            check_resp, c_in, c_out = complete_check_with_llm_json(selected_content, api_key, base_url, model)
            add_tokens("completeness_check", c_in, c_out)
            
            if "Yes" in check_resp or "yes" in check_resp:
                log_trace("Completeness: Verified. Refining.")
                refined_text, r_in, r_out, r_trace = refine_with_llm_structural(final_agreed_results, raw_html_content, api_key, base_url, model)
                add_tokens("refine_structural", r_in, r_out)
                meta["trace"].extend(r_trace)
                return refined_text, meta
            else:
                log_trace("Completeness: Failed. Switching to Low Agreement Logic.")
                agree_indices = [] # Force fall through

    # --- Path B: Low Agreement / Fallback ---
    if len(agree_indices) < 3:
        log_trace("Decision: Low Agreement / Incomplete. Starting Fallback.")

        # 1. Generate LLM Extraction as a Reference
        try:
            log_trace("Action: Invoking LLM HTML Parser.")
            llm_text, l_in, l_out = extract_text_llm(filename, api_key, base_url, model)
            add_tokens("llm_extraction", l_in, l_out)
            results.append(("LLM_Parser", llm_text))
        except Exception as e:
            log_trace(f"LLM Extraction Error: {e}")

        # 2. Select the BEST Base using LLM Agent
        log_trace("Action: Selecting Best Candidate.")
        (best_method, best_text), s_in, s_out = select_best_candidate_with_llm(results, api_key, base_url, model)
        add_tokens("candidate_selection", s_in, s_out)
        
        log_trace(f"Selection Winner: {best_method}")

        # 3. Check Length of the WINNER
        token_count = count_tokens_with_deepseek(best_text)

        if token_count < SHORT_TEXT_THRESHOLD:
            log_trace(f"Status: Winner is Short ({token_count}). Refining.")
            
            final_candidates = [(best_method, best_text)]
            for m, c in results:
                if m != best_method and len(c) > 50:
                    final_candidates.append((m, c))
            
            refined_text, r_in, r_out, r_trace = refine_with_llm_structural(
                final_candidates, 
                raw_html_content,
                api_key, 
                base_url, 
                model
            )
            add_tokens("refine_structural_fallback", r_in, r_out)
            meta["trace"].extend(r_trace)
            return refined_text, meta
        else:
            log_trace(f"Status: Winner is Long ({token_count}). Returning Directly.")
            return best_text, meta

    return "", meta


# --- Processing Wrappers ---

def process_single_html_file(input_file, output_file=None, verbose=False, api_key=None, base_url=None, model=None, force_fallback=False):
    try:
        extracted_text, metadata = extract_text_pipeline(
            input_file,
            similarity_threshold=0.9,
            token_threshold=5000,
            api_key=api_key,
            base_url=base_url,
            model=model,
            force_fallback=force_fallback
        )
    except Exception as e:
        msg = f"Error processing {input_file}: {e}"
        logging.error(msg)
        import traceback
        logging.error(traceback.format_exc())
        return None
    
    if output_file is not None and extracted_text is not None:
        # Save Text
        try:
            with open(output_file, 'w', encoding='utf-8') as out_file:
                out_file.write(extracted_text)
        except Exception as e:
            logging.error(f"Failed to write text file {output_file}: {e}")

        # Save Metadata (Trace & Stats)
        json_output_file = output_file + ".json"
        try:
            # Calculate aggregations
            total_in = metadata["token_usage"]["total_input"]
            total_out = metadata["token_usage"]["total_output"]
            
            with open(json_output_file, 'w', encoding='utf-8') as json_f:
                json.dump(metadata, json_f, indent=2, ensure_ascii=False)
        except Exception as e:
             logging.error(f"Failed to write json stats {json_output_file}: {e}")

    return extracted_text

def _run_batch(tasks, verbose, api_key, base_url, model, max_workers, force_fallback, desc):
    """Run a batch of (infile, outfile) tasks concurrently. Returns list of failed tasks."""
    failed_tasks = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {
            executor.submit(
                process_single_html_file, infile, outfile, verbose,
                api_key=api_key, base_url=base_url, model=model,
                force_fallback=force_fallback
            ): (infile, outfile)
            for infile, outfile in tasks
        }
        for future in tqdm(as_completed(future_to_task), total=len(tasks), desc=desc, unit="file"):
            infile, outfile = future_to_task[future]
            try:
                result = future.result()
                if result is None:
                    failed_tasks.append((infile, outfile))
            except Exception as e:
                logging.info(f"[Error] {infile}: {e}")
                failed_tasks.append((infile, outfile))
    return failed_tasks

def process_html_folder(input_folder, output_folder, verbose=False, api_key=None, base_url=None, model=None, max_workers=1):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    tasks = []
    for root, _, files in os.walk(input_folder):
        relative_path = os.path.relpath(root, input_folder)
        target_root = os.path.join(output_folder, relative_path)
        os.makedirs(target_root, exist_ok=True)
        
        for filename in files:
            if filename.lower().endswith(".html"):
                infile = os.path.join(root, filename)
                outfile = os.path.join(target_root, os.path.splitext(filename)[0] + ".txt")
                tasks.append((infile, outfile))
    
    logging.info(f"Using model: {model}")
    logging.info(f"========== Starting Batch Processing: {len(tasks)} files, max_workers={max_workers} ==========")
    print(f"[Info] Found {len(tasks)} HTML files, processing with max_workers={max_workers}")

    pending_tasks = tasks
    max_retries = 3
    
    for attempt in range(max_retries + 1):
        if not pending_tasks:
            break
            
        msg = f"\n========== Processing Batch: Attempt {attempt + 1} / {max_retries + 1} =========="
        print(msg)
        logging.info(msg)

        pending_tasks = _run_batch(
            pending_tasks, verbose, api_key, base_url, model,
            max_workers, force_fallback=False,
            desc=f"Attempt {attempt + 1}/{max_retries + 1}"
        )

        if pending_tasks and attempt < max_retries:
            time.sleep(2)

    if pending_tasks:
        print(f"\n========== Final Fallback: {len(pending_tasks)} files ==========")
        _run_batch(
            pending_tasks, verbose, api_key, base_url, model,
            max_workers, force_fallback=True,
            desc="Fallback"
        )

    aggregate_and_log_tokens(output_folder)

    print("\nAll processing complete.")





if __name__ == "__main__":

    from dotenv import load_dotenv
    load_dotenv("my_env.env")

    base_dir = os.path.dirname(os.path.abspath(__file__))
    env_path = os.path.join(base_dir, "my_env.env")

    api_key = os.getenv("API_KEY_LLM_SIL_GLM")
    base_url = os.getenv("BASE_URL_SIL_GLM")
    model = os.getenv("MODEL_SIL_GLM")

    init_logging(model.split("/")[-1] if model else "unknown")

    import argparse
    parser = argparse.ArgumentParser(description="Extract text from HTML files using refine_agent and Trafilatura.")
    parser.add_argument("input_path", help="Path to an HTML file or a folder containing HTML files")
    parser.add_argument("output_path", help="Path to save the extracted text (file or folder)")
    parser.add_argument("-v", action="store_true", help="Verbose output")
    parser.add_argument("-w", "--workers", type=int, default=10, help="Number of concurrent workers (default: 1)")

    args = parser.parse_args()
    
    logging.info(f"Script started with input: {args.input_path}, output: {args.output_path}, workers: {args.workers}")

    if os.path.isdir(args.input_path):
        process_html_folder(args.input_path, args.output_path, args.v, api_key=api_key, base_url=base_url, model=model, max_workers=args.workers)
    else:
        process_single_html_file(args.input_path, args.output_path, args.v, api_key=api_key, base_url=base_url, model=model)
