from bs4 import BeautifulSoup
import re

import json
from typing import Tuple

from goose3 import Goose
from newspaper import Article
import trafilatura
import justext

from transformers import AutoTokenizer
import os

# Get the directory of the currently running script
script_dir = os.path.dirname(os.path.abspath(__file__))
chat_tokenizer_dir = os.path.join(script_dir, "deepseek_v3_tokenizer")

# Load tokenizer once and reuse
try:
    tokenizer = AutoTokenizer.from_pretrained(chat_tokenizer_dir, trust_remote_code=True)
except Exception as e:
    print(f"[Tokenizer Load Error] {e}")
    tokenizer = None

def count_tokens_with_deepseek(text: str) -> int:
    if tokenizer is None:
        raise RuntimeError("Tokenizer not initialized.")
    return len(tokenizer.encode(text))

def get_all_text_from_html(html_content):
    # Parse HTML with lenient parser to handle malformed markup
    soup = BeautifulSoup(html_content, 'lxml')
    REMOVE_TAGS = ['svg']
    # Remove non-content elements that typically don't contain natural language
    for element in soup(REMOVE_TAGS):
        element.decompose()
    
    # Get all text content with newline preservation
    text = soup.get_text(separator='\n', strip=True)
    
    # Clean excessive whitespace while preserving paragraph breaks
    text = re.sub(r'\n{3,}', '\n\n', text)  # Limit consecutive newlines
    text = re.sub(r'[ \t]{2,}', ' ', text)  # Collapse multiple spaces/tabs
    return text.strip()

def remove_junk_from_html(html):
    """Removes obvious junk while preserving potential main content"""
    soup = BeautifulSoup(html, 'lxml')

    # 1. Remove definitely non-content elements
    for tag in soup(['script', 'style', 'iframe', 'svg', 'meta', 
                    'link', 'noscript', 'button', 'form']):
        tag.decompose()

    # 2. Remove empty containers (but keep those with text)
    for tag in soup.find_all():
        if len(tag.get_text(strip=True)) == 0 and not tag.find_all(recursive=False):
            tag.decompose()

    # 3. Preserve semantic structure
    preserved_tags = ['article', 'section', 'main', 'div', 'p', 
                     'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
                     'ul', 'ol', 'li', 'table', 'img', 'figure']

    # 4. Conservative attribute-based removal
    for tag in soup.find_all():
        if tag.name not in preserved_tags:
            continue
            
        # Remove high-probability junk containers
        classes = tag.get('class', [])
        attrs = str(tag.attrs).lower()
        
        junk_keywords = ['ad', 'banner', 'cookie', 'popup', 'modal', 
                        'newsletter', 'footer', 'header', 'menu', 'nav']
        
        if any(re.search(rf'\b{kw}\b', attrs) for kw in junk_keywords):
            tag.decompose()

    return str(soup)



def read_file_with_fallback(filename: str) -> str:
    """Attempts to read a file using different encodings to handle decoding errors."""
    encodings = ['utf-8', 'latin-1', 'windows-1252']
    for enc in encodings:
        try:
            with open(filename, 'r', encoding=enc) as f:
                return f.read()
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError(f"Failed to decode {filename} with available encodings.")


def extract_from_html_file_traditional(filename: str, method: str = "goose3") -> Tuple[str, str]:
    """Extracts (title, content) from a file using the specified method."""
    html_content = read_file_with_fallback(filename)
    return extract_from_html_content_traditional(html_content, method)


def extract_from_html_content_traditional(html_content: str, method: str = "goose3") -> Tuple[str, str]:
    """Extracts (title, content) from raw HTML content using the specified method.
    
    Args:
        html_content: Raw HTML as string.
        method: One of 'goose3', 'newspaper3k', 'trafilatura', or 'justext'.

    Returns:
        (title, content): Tuple of extracted title and main text content.
    """
    method = method.lower()
    if method == "goose3":
        return _extract_goose3(html_content)
    elif method == "newspaper3k":
        return _extract_newspaper3k(html_content)
    elif method == "trafilatura":
        return _extract_trafilatura(html_content)
    elif method == "justext":
        return _extract_justext(html_content)
    else:
        raise ValueError(f"Unsupported extraction method: {method}")


# --- Internal Extraction Methods ---

def _extract_goose3(html_content: str) -> Tuple[str, str]:
    try:
        g = Goose()
        article = g.extract(raw_html=html_content)
        return article.title or "", article.cleaned_text or ""
    except Exception as e:
        print(f"[Goose3] Extraction error: {e}")
        return "", ""

def _extract_newspaper3k(html_content: str) -> Tuple[str, str]:
    try:
        article = Article(url="")
        article.set_html(html_content)
        article.parse()
        return article.title or "", article.text or ""
    except Exception as e:
        print(f"[Newspaper3k] Extraction error: {e}")
        return "", ""

def _extract_trafilatura(html_content: str) -> Tuple[str, str]:
    try:
        result = trafilatura.extract(html_content, with_metadata=True, output_format='json')
        if result:
            data = json.loads(result)
            return data.get("title", ""), data.get("text", "")
    except Exception as e:
        print(f"[Trafilatura] Extraction error: {e}")
    return "", ""

def _extract_justext(html_content: str) -> Tuple[str, str]:
    """
    Extracts text using jusText. 
    Returns ("", content) because jusText is a content-focused extractor.
    """
    try:
        paragraphs = justext.justext(html_content.encode('utf-8'), justext.get_stoplist("English"))
        content = "\n\n".join(p.text for p in paragraphs if not p.is_boilerplate)
        return "", content
    except Exception as e:
        print(f"[jusText] Extraction error: {e}")
        return "", ""

# --- Internal Extraction Methods (end) ---



def fix_json_control_chars(s):
    """
    Escapes control characters (U+0000 to U+001F) within JSON string literals
    while ignoring escaped characters and control characters outside strings
    """
    control_chars = {chr(i) for i in range(32)}  # All control characters < 0x20
    in_string = False
    escape_next = False
    result = []
    
    for c in s:
        if escape_next:
            # Next character after backslash is always kept as-is
            result.append(c)
            escape_next = False
        elif c == '\\':
            # Start of escape sequence
            result.append(c)
            escape_next = True
        elif c == '"':
            # Toggle string state
            result.append(c)
            in_string = not in_string
        else:
            if in_string and c in control_chars:
                # Escape control characters in strings
                if c == '\n':
                    result.append('\\n')
                elif c == '\r':
                    result.append('\\r')
                elif c == '\t':
                    result.append('\\t')
                elif c == '\b':
                    result.append('\\b')
                elif c == '\f':
                    result.append('\\f')
                else:
                    # Use Unicode escape for other control characters
                    result.append(f'\\u{ord(c):04x}')
            else:
                # Keep non-control characters unchanged
                result.append(c)
                
    return ''.join(result)
