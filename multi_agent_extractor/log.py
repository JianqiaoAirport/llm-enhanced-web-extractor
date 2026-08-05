import os
import time
import json
import logging

# ---------------------------------------------------------------------------
# Fallback console handler (WARNING+).
# Ensures logging.error / logging.warning are NEVER silently lost, even when
# init_logging() has not been called (e.g. module imported by another script).
# ---------------------------------------------------------------------------
_console_handler = logging.StreamHandler()
_console_handler.setLevel(logging.WARNING)
_console_handler.setFormatter(
    logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
)
logging.root.addHandler(_console_handler)
logging.root.setLevel(logging.INFO)

_initialized = False


def init_logging(model_name: str = "unknown"):
    """Add a file handler and log the prompts used in this run.

    Safe to call multiple times — only the first call takes effect.
    """
    global _initialized
    if _initialized:
        return

    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(log_dir, exist_ok=True)
    log_name = os.path.join(
        log_dir, f"date_{time.strftime('%Y%m%d_%H%M%S')}_{model_name}.log"
    )

    file_handler = logging.FileHandler(log_name, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(
        logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    )
    logging.root.addHandler(file_handler)

    _initialized = True

    # Log prompts at the beginning of the log file
    from prompt import (
        DIRECT_REFINE_PROMPT, TITLE_CHECK_PROMPT,
        PLANNER_PROMPT, EXECUTOR_PROMPT,
        LLM_EXTRACTION_PROMPT,
        COMPLETENESS_CHECK_PROMPT, CANDIDATE_SELECTION_PROMPT,
    )
    logging.info("========== PROMPTS USED ==========")
    logging.info(f"DIRECT_REFINE_PROMPT:\n{DIRECT_REFINE_PROMPT}")
    logging.info(f"TITLE_CHECK_PROMPT:\n{TITLE_CHECK_PROMPT}")
    logging.info(f"PLANNER_PROMPT:\n{PLANNER_PROMPT}")
    logging.info(f"EXECUTOR_PROMPT:\n{EXECUTOR_PROMPT}")
    logging.info(f"LLM_EXTRACTION_PROMPT:\n{LLM_EXTRACTION_PROMPT}")
    logging.info(f"COMPLETENESS_CHECK_PROMPT:\n{COMPLETENESS_CHECK_PROMPT}")
    logging.info(f"CANDIDATE_SELECTION_PROMPT:\n{CANDIDATE_SELECTION_PROMPT}")
    logging.info("========== END PROMPTS ==========")


def _fmt_tokens(n: int) -> str:
    """Format token count with K/M units, e.g. 50K, 1M30K, 800."""
    if n >= 1_000_000:
        m = n // 1_000_000
        k = (n % 1_000_000) // 1_000
        return f"{m}M{k}K" if k else f"{m}M"
    if n >= 1_000:
        return f"{n // 1_000}K"
    return str(n)


def aggregate_and_log_tokens(output_folder):
    """Scan output folder for per-file metadata JSONs, aggregate token usage, and log summary."""
    total_input = 0
    total_output = 0
    file_count = 0
    step_totals = {}

    for root, _, files in os.walk(output_folder):
        for fname in files:
            if fname.endswith(".txt.json"):
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath, 'r', encoding='utf-8') as f:
                        meta = json.load(f)
                    usage = meta.get("token_usage", {})
                    total_input += usage.get("total_input", 0)
                    total_output += usage.get("total_output", 0)
                    file_count += 1
                    for detail in usage.get("details", []):
                        step = detail.get("step", "unknown")
                        if step not in step_totals:
                            step_totals[step] = {"input": 0, "output": 0}
                        step_totals[step]["input"] += detail.get("input", 0)
                        step_totals[step]["output"] += detail.get("output", 0)
                except Exception:
                    continue

    total = total_input + total_output

    logging.info("========== TOKEN USAGE SUMMARY ==========")
    logging.info(f"Files processed: {file_count}")
    logging.info(f"Total input tokens:  {_fmt_tokens(total_input)}")
    logging.info(f"Total output tokens: {_fmt_tokens(total_output)}")
    logging.info(f"Total tokens:        {_fmt_tokens(total)}")
    if step_totals:
        logging.info("--- Per-step breakdown ---")
        for step, counts in sorted(step_totals.items()):
            step_total = counts["input"] + counts["output"]
            logging.info(f"  {step}: input={_fmt_tokens(counts['input'])}, output={_fmt_tokens(counts['output'])}, total={_fmt_tokens(step_total)}")
    logging.info("========== END TOKEN USAGE ==========")

    print(f"\n[Token Summary] {file_count} files | Input: {_fmt_tokens(total_input)} | Output: {_fmt_tokens(total_output)} | Total: {_fmt_tokens(total)}")
