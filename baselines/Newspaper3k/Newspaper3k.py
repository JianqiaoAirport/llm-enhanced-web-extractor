import os
from newspaper import Article


def extract_text_newspaper3k(filename):
    """Extracts text using Newspaper3K."""
    # Create an Article object and set the HTML
    article = Article(url="")  # URL can be empty since we are using HTML
    html_content = read_file_with_fallback(filename)
    article.set_html(html_content)
    
    # Parse the article to extract information
    article.parse()
    
    return f"{article.title}\n\n\n{article.text}"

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
    """Processes a single HTML file and saves the extracted text."""
    try:
        extracted_text = extract_text_newspaper3k(input_file)
    except Exception as e:
        print(f"Error processing {input_file}: {e}")
        extracted_text = ""
        
    if output_file is not None:
        with open(output_file, 'w', encoding='utf-8') as out_file:
            out_file.write(extracted_text)
    
    if verbose:
        print(f"Processed {input_file} -> {output_file}")

    return extracted_text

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
                
                if verbose:
                    print(f"Processing {infile}")
                
                process_single_html_file(infile, outfile, verbose)

def convert_html_to_text(html_content):
    """Processes a single HTML file and saves the extracted text."""
    try:
        article = Article(url="")  # URL can be empty since we are using HTML
        article.set_html(html_content)
        
        # Parse the article to extract information
        article.parse()        
        extracted_text = f"{article.title}\n\n\n{article.text}"

    except Exception as e:
        
        print(f"Error (Newspaper3K) processing: {e}")
        extracted_text = ""

    return extracted_text


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Extract text from HTML files using Newspaper3K.")
    parser.add_argument("input_path", help="Path to an HTML file or a folder containing HTML files")
    parser.add_argument("output_path", help="Path to save the extracted text (file or folder)")
    parser.add_argument("-v", action="store_true", help="Verbose output")
    
    args = parser.parse_args()
    
    if os.path.isdir(args.input_path):
        process_html_folder(args.input_path, args.output_path, args.v)
    else:
        process_single_html_file(args.input_path, args.output_path, args.v)
