import os
import argparse
from mineru_html import MinerUHTML, MinerUHTMLConfig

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

def extract_text_mineru(html_content, extractor):
    """Extracts text using MinerUHTML."""
    try:
        # process() returns a list of results for each input
        result = extractor.process(html_content)
        if result and len(result) > 0:
            return result[0].output_data.main_content
    except Exception as e:
        print(f"Error (MinerUHTML) extraction: {e}")
    return ""

def process_single_html_file(input_file, output_file, extractor, verbose=False):
    """Processes a single HTML file and saves the extracted text."""
    try:
        html_content = read_file_with_fallback(input_file)
        extracted_text = extract_text_mineru(html_content, extractor)
    except Exception as e:
        if verbose:
            print(f"Error processing {input_file}: {e}")
        extracted_text = ""
    
    if output_file is not None and extracted_text:
        with open(output_file, 'w', encoding='utf-8') as out_file:
            out_file.write(extracted_text)
    
    if verbose:
        print(f"Processed {input_file} -> {output_file}")
    
    return extracted_text

def process_html_folder(input_folder, output_folder, extractor, verbose=False):
    """Processes a folder of HTML files."""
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
                
                if verbose:
                    print(f"Processing {infile}...")
                
                process_single_html_file(infile, outfile, extractor, verbose)

def convert_html_to_text(html_content, extractor):
    """Processes a single HTML string and returns the extracted text."""
    return extract_text_mineru(html_content, extractor)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text from HTML files using MinerUHTML.")
    parser.add_argument("input_path", help="Path to an HTML file or a folder containing HTML files")
    parser.add_argument("output_path", help="Path to save the extracted text (file or folder)")
    parser.add_argument("-v", "--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--model", default="MinerU-HTML-v1.1-hunyuan0.5B-compact", help="Path/name of the model")
    
    args = parser.parse_args()
    
    # Initialize model globally to avoid repeated loading in the loop
    print("Loading MinerUHTML model, please wait...")
    config = MinerUHTMLConfig(
        output_format='txt',     
        early_load=True                  
    )
    extractor = MinerUHTML(
        model_path=args.model,
        config=config
    )
    print("Model loaded, starting file processing!\n")

    # Run extraction logic; ensure GPU / CPU memory cleanup on exit
    try:
        if os.path.isdir(args.input_path):
            process_html_folder(args.input_path, args.output_path, extractor, args.verbose)
        else:
            process_single_html_file(args.input_path, args.output_path, extractor, args.verbose)
            
    finally:
        # Cleanup runs regardless of success or error
        print("\nCleaning up MinerUHTML model resources...")
        if hasattr(extractor, 'llm') and hasattr(extractor.llm, 'cleanup'):
            extractor.llm.cleanup()
        print("Cleanup complete.")