import os
import re
from vllm import SamplingParams, LLM

import traceback  # Import traceback module for detailed error logging
import sys

max_model_len = 256000
trunc_len = 20000

top_k = 1
temperature = 0
repetition_penalty = 1.13
presence_penalty = 0.25
frequency_penalty = 0.25
max_tokens = 8192



sampling_params = SamplingParams(temperature=temperature, top_k=top_k, presence_penalty=presence_penalty, repetition_penalty=repetition_penalty, max_tokens=max_tokens, frequency_penalty=frequency_penalty)

print('sampling_params', sampling_params)


llm = LLM(
    model='./ReaderLM-v2/ReaderLM-v2',  
    max_model_len=max_model_len,     
    dtype='float16'
)


def create_prompt(text: str, tokenizer=None, instruction: str = None, schema: str = None) -> str:
    if not tokenizer:
        tokenizer = llm.get_tokenizer()

    if not instruction:
        instruction = "Extract the main content from the given HTML and convert it to Markdown format."

    if schema:
        instruction = "Extract the specified information from a list of news threads and present it in a structured JSON format."
        prompt = f"{instruction}\n```html\n{text}\n```\nThe JSON schema is as follows:```json{schema}```"
    else:
        prompt = f"{instruction}\n```html\n{text}\n```"

    # Truncate input if it's too long
    tokenized_prompt = tokenizer.encode(prompt)
    if len(tokenized_prompt) > (max_model_len-trunc_len):
        print(f"WARNING: Truncating input from {len(tokenized_prompt)} tokens to {max_model_len-trunc_len}.")
        tokenized_prompt = tokenized_prompt[:max_model_len-trunc_len]  # Cut to allowed limit
        prompt = tokenizer.decode(tokenized_prompt)

    return tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
    )



SCRIPT_PATTERN = r'<[ ]*script.*?\/[ ]*script[ ]*>'  # match <script>...</script>
STYLE_PATTERN = r'<[ ]*style.*?\/[ ]*style[ ]*>'   # match <style>...</style>
META_PATTERN = r'<[ ]*meta.*?>'                     # match <meta ...>
COMMENT_PATTERN = r'<[ ]*!--.*?--[ ]*>'             # match HTML comments
LINK_PATTERN = r'<[ ]*link.*?>'                     # match <link ...>
BASE64_IMG_PATTERN = r'<img[^>]+src="data:image/[^;]+;base64,[^"]+"[^>]*>'
SVG_PATTERN = r'(<svg[^>]*>)(.*?)(<\/svg>)'


def replace_svg(html: str, new_content: str = "this is a placeholder") -> str:
    return re.sub(
        SVG_PATTERN,
        lambda match: f"{match.group(1)}{new_content}{match.group(3)}",
        html,
        flags=re.DOTALL,
    )


def replace_base64_images(html: str, new_image_src: str = "#") -> str:
    return re.sub(BASE64_IMG_PATTERN, f'<img src="{new_image_src}"/>', html)


def has_base64_images(text: str) -> bool:
    base64_content_pattern = r'data:image/[^;]+;base64,[^"]+'
    return bool(re.search(base64_content_pattern, text, flags=re.DOTALL))


def has_svg_components(text: str) -> bool:
    return bool(re.search(SVG_PATTERN, text, flags=re.DOTALL))


def clean_html(html: str, clean_svg: bool = False, clean_base64: bool = False):
    html = re.sub(SCRIPT_PATTERN, '', html, flags=(re.IGNORECASE | re.MULTILINE | re.DOTALL))
    html = re.sub(STYLE_PATTERN, '', html, flags=(re.IGNORECASE | re.MULTILINE | re.DOTALL))
    html = re.sub(META_PATTERN, '', html, flags=(re.IGNORECASE | re.MULTILINE | re.DOTALL))
    html = re.sub(COMMENT_PATTERN, '', html, flags=(re.IGNORECASE | re.MULTILINE | re.DOTALL))
    html = re.sub(LINK_PATTERN, '', html, flags=(re.IGNORECASE | re.MULTILINE | re.DOTALL))

    if clean_svg:
        html = replace_svg(html)

    if clean_base64:
        html = replace_base64_images(html)

    return html


def read_file_with_fallback(filename):
    """Attempts to read a file using different encodings to handle decoding errors."""
    encodings = ['utf-8', 'latin-1', 'windows-1252']
    for enc in encodings:
        try:
            with open(filename, 'r', encoding=enc) as file:
                return file.read()
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(f"Failed to decode {filename} with available encodings.")



def process_single_html_file(input_file, output_file=None, verbose=False):
    """Processes a single HTML file with ReaderLM-v2 and logs detailed errors."""
    try:
        html_content = read_file_with_fallback(input_file)
        cleaned_html = clean_html(html_content)
        prompt = create_prompt(cleaned_html)

        # Get tokenizer and count tokens
        tokenizer = llm.get_tokenizer()
        num_tokens = len(tokenizer.encode(prompt))
        print(f"DEBUG: {input_file} contains {num_tokens} tokens.")
        
        response = llm.generate(prompt, sampling_params=sampling_params)
        result = response[0].outputs[0].text.strip()
        
    except Exception as e:
        print(f"Error processing {input_file}: {e}")
        print("Full traceback below:")
        traceback.print_exc()  # Prints detailed traceback information
        
        result = ""  # Avoid crashing, but log errors
        sys.exit(1)
    
    if output_file is not None:
        with open(output_file, 'w', encoding='utf-8') as out_file:
            out_file.write(result)
    
    if verbose:
        print(f"Processed {input_file} -> {output_file}")

    return result


def process_html_folder(input_folder, output_folder, verbose=False):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    for root, _, files in os.walk(input_folder):
        relative_path = os.path.relpath(root, input_folder)
        target_root = os.path.join(output_folder, relative_path)
        os.makedirs(target_root, exist_ok=True)
        
        for filename in files:
            if filename.lower().endswith(".html"):
                infile = os.path.join(root, filename)
                outfile = os.path.join(target_root, os.path.splitext(filename)[0] + ".txt")
                
                # Check if output file exists and has non-zero size
                if os.path.exists(outfile) and os.path.getsize(outfile) > 0:
                    if verbose:
                        print(f"Skipping {infile}, output already exists and is non-empty.")
                    continue
                
                if verbose:
                    print(f"Processing {infile}")
                process_single_html_file(infile, outfile, verbose)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract text from HTML files using ReaderLM-v2.")
    parser.add_argument("input_path", help="Path to an HTML file or a folder containing HTML files")
    parser.add_argument("output_path", help="Path to save the extracted text (file or folder)")
    parser.add_argument("-v", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    if os.path.isdir(args.input_path):
        process_html_folder(args.input_path, args.output_path, args.v)
    else:
        if os.path.exists(args.output_path) and os.path.getsize(args.output_path) > 0:
            if args.v:
                print(f"Skipping {args.input_path}, output already exists and is non-empty.")
        else:
            process_single_html_file(args.input_path, args.output_path, args.v)

