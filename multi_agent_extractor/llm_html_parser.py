import os
from api_utils import *
from agent_utils import *
from prompt import LLM_EXTRACTION_PROMPT
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from dotenv import load_dotenv
load_dotenv(dotenv_path="my_env.env") 

def read_file_with_fallback(filename):
    encodings = ['utf-8', 'latin-1', 'windows-1252']
    for enc in encodings:
        try:
            with open(filename, 'r', encoding=enc) as file:
                return file.read()
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(f"Failed to decode {filename} with available encodings.")


def extract_text_llm(filename, api_key, base_url, model="glm-4-air-250414"):
    """
    Returns: (extracted_text, input_tokens, output_tokens)
    """
    html_content = read_file_with_fallback(filename)
    extracted_text = get_all_text_from_html(html_content)

    prompt = LLM_EXTRACTION_PROMPT.format(extracted_text=extracted_text)

    messages = []
    
    # Count Input Tokens
    input_tokens = count_tokens_with_deepseek(prompt)
    try:
        response, _ = chat(
            prompt=prompt,
            messages=messages,
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=0.3,
            top_p=0.3,
            max_tokens=8192
        )
        # Count Output Tokens
        output_tokens = count_tokens_with_deepseek(response)
        
    except Exception as e:
        print(f"LLM API Error processing {filename}: {e}")
        response = ""
        output_tokens = 0
        
    return response, input_tokens, output_tokens

def process_single_html_file(input_file, output_file=None, verbose=False, api_key=None, base_url=None, model="glm-4-air-250414"):
    try:
        extracted_text = extract_text_llm(input_file, api_key, base_url, model)
    except Exception as e:
        print(f"Error processing {input_file}: {e}")
        extracted_text = ""

    if output_file is not None:
        with open(output_file, 'w', encoding='utf-8') as out_file:
            out_file.write(extracted_text[0])

    if verbose:
        print(f"Processed {input_file} -> {output_file}")

    return extracted_text

def process_html_folder(input_folder, output_folder, verbose=False, api_key=None, base_url=None, model="glm-4-air-250414", max_workers=1):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    # Collect all (infile, outfile) tasks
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

    if not tasks:
        print("[Info] No HTML files found.")
        return

    print(f"[Info] Found {len(tasks)} HTML files, processing with max_workers={max_workers}")

    results = []
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_file = {
            executor.submit(process_single_html_file, infile, outfile, verbose, api_key, base_url, model): infile
            for infile, outfile in tasks
        }
        for future in tqdm(as_completed(future_to_file), total=len(tasks), desc="Processing", unit="file"):
            infile = future_to_file[future]
            try:
                result = future.result()
                results.append((infile, result))
            except Exception as e:
                print(f"[Error] {infile}: {e}")

    return results


if __name__ == "__main__":


    api_key = os.getenv("API_KEY_LLM_DS")
    base_url = os.getenv("BASE_URL_DS")
    model = os.getenv("MODEL_NAME_DS")

    parser = argparse.ArgumentParser(description="Extract text from HTML files using LLM API.")
    parser.add_argument("input_path", help="Path to an HTML file or a folder containing HTML files")
    parser.add_argument("output_path", help="Path to save the extracted text (file or folder)")
    parser.add_argument("-v", action="store_true", help="Verbose output")
    parser.add_argument("-w", "--workers", type=int, default=3, help="Number of concurrent workers (default: 1)")

    args = parser.parse_args()

    if os.path.isdir(args.input_path):
        process_html_folder(args.input_path, args.output_path, args.v, api_key=api_key, base_url=base_url, model=model, max_workers=args.workers)
    else:
        process_single_html_file(args.input_path, args.output_path, args.v, api_key=api_key, base_url=base_url, model=model)
