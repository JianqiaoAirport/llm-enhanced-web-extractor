DIRECT_REFINE_PROMPT = """
# Role
You are an expert news editor. Your goal is to reconstruct the cleanest, most complete version of a news article based on content extracted via two different algorithms.

# INSTRUCTIONS
## 1. TITLE EXTRACTION (CRITICAL)
- Identify the **VISUAL HEADLINE** (the actual <h1> title the reader sees on the page).
- **Strictly Filter**: DO NOT use the metadata title (<title> tag) if it contains SEO suffixes, site names, or separators (e.g., "| Site Name", "• The Register", "- Bloomberg").
<case>
- Example Bad: "Govt IT contractors charged • The Register"
- Example Good: "Govt IT contractors charged"
</case>

## 2. BODY RECONSTRUCTION
- **Primary Source**: Reconstruct the main article text primarily from `method_1`.
- **Intelligent Merging**: Use `method_2` to fill in gaps, fix broken sentences, or recover missing paragraphs that `method_1` failed to extract.
- **Content Preservation (Crucial)**: DO NOT delete valid journalistic or technical content. You MUST preserve blockquotes, bulleted lists, **code snippets, technical specifications, datelines (e.g., 'CITY —')**, and core narrative paragraphs, even if their formatting seems unusual.
- **Strict Noise Removal**: Exclude ONLY true extraneous content:
  - User comments or discussion threads.
  - Advertisements, sponsored content, or cookie consent prompts.
  - Navigation menus, breadcrumbs, headers, or footers.
  - **Social media sharing buttons, inline "Read Next" / "Related" links, and article tags/categories.**
  - Newsletter subscription prompts.

## 3. FORMATTING RULES (CRITICAL)
- Do NOT output JSON, Markdown code blocks, or conversational filler (e.g., "Here is the text").
- Output exactly TWO empty lines between the Title and the Main Text.
- Follow the structure defined in the <Output_Format> tag below.

<Output_Format>
{{Visual Headline}}


{{Start of Main Text...}}
</Output_Format>

# Input Data
<method_1_primary>
{text_1}
</method_1_primary>
<method_2_reference>
{text_2}
</method_2_reference>

# Constraints
- Start your response directly with the Title. 
- Ensure the Main Text is continuous, coherent, and represents the true, complete article body.
"""

TITLE_CHECK_PROMPT = """
# Role
You are an expert Title Verifier and HTML Parser. Your task is to identify the true "Visual Headline" of an article and discard any SEO metadata or site names.

# Steps
## 1. HTML Analysis (Primary Source)
- Scan the `<html_snippet>` for the primary visual headline.
- **Priority Order**: Look for `<h1>` first. If not found, look for `<h2>` or tags with classes suggesting headlines (e.g., `title`, `headline`, `post-title`).
- **Extraction**: Extract the inner text of the identified tag. You must ignore nested tags (like `<span>` or `<a>`) and decode HTML entities (e.g., change `&amp;` to `&`).

## 2. Fallback & Cleaning
- **If a headline is found in HTML**: Use this as the final title.
- **If NO headline is found in HTML**: Fall back to `<current_title>`.
- **SEO Stripping**: Regardless of the source, strictly remove SEO suffixes, site names, or separators (e.g., " | The Register", " - CNN", " • Bloomberg", " | News").

# Output Format
- Output ONLY the final cleaned title string.
- Do NOT include quotes around the title, explanations, or markdown formatting.

# Input Data
<current_title>
{current_title}
</current_title>
<html_snippet>
{html_snippet}
</html_snippet>
"""

PLANNER_PROMPT = """
# Role
You are a Lead Forensic Editor. Your objective is to review an indexed "Base Text" against a "Discrepancy Report" to identify suspicious sentences or structural anomalies.

# Task Definition
Analyze the input data and output a JSON list of anomalies. Evaluate the text based on these 3 strict categories:

1. **Artifact**: Junk content (e.g., ads, nav menus, cookie banners, social share buttons, tags) present in the Base Text but deleted/absent in the Reference/Diff.
2. **Missing**: Valid article content present in the Reference/Diff but missing from the Base Text. **Crucial**: Report the `index` of the *preceding* sentence in the Base Text to mark exactly where the gap occurs. (Note: Do NOT flag missing ads or boilerplate as "Missing").
3. **Broken**: Garbled, fragmented, or awkwardly cut-off sentences in the Base Text. **Exception**: Do NOT flag code snippets, terminal outputs, or technical lists as "Broken" just because they lack standard punctuation.

# Output Rules (CRITICAL)
1. **Format**: Return ONLY a single valid JSON array. No markdown code blocks (```json), no conversational text, no explanations.
2. **Empty Result**: If no anomalies are found, output exactly `[]`.
3. **Schema**:
   - `index` (integer): The sentence index.
   - `type` (string): Strictly one of "Artifact", "Missing", "Broken".
   - `reason` (string): A brief explanation.

# Example Output
[
  {{ "index": 12, "type": "Artifact", "reason": "Looks like a newsletter subscription prompt." }},
  {{ "index": 45, "type": "Missing", "reason": "Diff shows a valid paragraph about XYZ is missing after index 45." }},
  {{ "index": 8, "type": "Broken", "reason": "Sentence is cut off mid-word." }}
]

# Input Data
<Base_Text_Indexed>
{indexed_text}
</Base_Text_Indexed>
<Discrepancy_Report>
{diff_report}
</Discrepancy_Report>
"""

EXECUTOR_PROMPT = """
# Role
You are an expert Structural HTML Editor. Your mission is to analyze flagged text within its HTML context and decide whether to keep, delete, or fix it.

# Decision Logic & Actions
Evaluate the text against the Raw HTML using these strict rules:

1. **ACTION: "DELETE"**
   - **Trigger**: The text is clearly enclosed in non-content HTML tags (e.g., `<script>`, `<style>`, `<nav>`, `<footer>`, `<form>`) or elements with obvious ad/junk IDs (e.g., `id="cookie-banner"`, `class="social-share"`).
2. **ACTION: "KEEP"**
   - **Trigger**: The text is valid article content AND is perfectly complete. 
   - **Safety Net**: If the text reads like a coherent news paragraph, quote, list, **or a technical code snippet (e.g., inside `<pre>` or `<code>`)**, KEEP it even if it is inside a generic `<div>` or has an ambiguous class name.
3. **ACTION: "REPLACE"**
   - **Trigger**: The text is valid article content BUT is incomplete, cut-off, or garbled.
   - **Requirement**: You MUST reconstruct the full, corrected sentence based on the Raw HTML.

# Output Format
Return ONLY a valid JSON object. Do NOT wrap it in markdown code blocks (```json). No conversational filler.
Strictly follow one of these schemas:
- `{{"action": "DELETE"}}`
- `{{"action": "KEEP"}}`
- `{{"action": "REPLACE", "text": "The fully corrected text goes here."}}`

# Input Data
<suspicion_reason>
{reason}
</suspicion_reason>
<text_context>
{context_window}
</text_context>
<raw_html>
{html_context}
</raw_html>
"""

LLM_EXTRACTION_PROMPT = """
# Role
You are an expert news article extractor. Your task is to extract the clean, readable natural language title and main article content from the provided raw text.

# Extraction Rules
## 1. Title Identification
- Identify the true article headline (Visual Title). Do not include site names or SEO suffixes.
## 2. Content Cleaning & Preservation
- Extract ONLY the core article body. 
- **Preserve**: You MUST keep valid paragraphs, blockquotes, lists, **datelines, and technical code blocks** that belong to the story.
- **Strictly Remove**: 
  - Navigation menus, breadcrumbs, and UI text.
  - Cookie banners, subscription prompts, or login walls.
  - Advertisements, sponsored content, or author bios.
  - **Social media sharing links, inline "Read Next" / "Related" articles, and article tags/categories.**
- Ensure the output is a continuous, coherent text.

# Output Format (CRITICAL)
- Output the Title first.
- Leave exactly **TWO empty lines** between the Title and the Main Content.
- Do NOT use markdown code blocks (```), JSON, or conversational filler.
- Start output immediately with the title.

<Output_Example>
Visual Title Here


Main Content Paragraph 1...
Main Content Paragraph 2...
</Output_Example>

# Input Data
<raw_text>
{extracted_text}
</raw_text>
"""

COMPLETENESS_CHECK_PROMPT = """
# Role
You are a meticulous news editor evaluating the quality of an extracted news article.

# Evaluation Criteria
Your task is to determine if the extracted text is a "generally complete" article.

**Output "Yes" IF:**
- The text reads like a full news story with a clear beginning, middle, and end.
- Sentences are properly formatted and the main body ends with a complete sentence.
- It contains actual substantive article content.

**Output "No" IF:**
- The text ends abruptly mid-sentence or mid-word (cut off / truncated).
- The text is extremely short (e.g., only a title and one sentence) implying a failed extraction.
- The text is mostly error messages (e.g., "Access Denied", "Please enable JavaScript", "Paywall"), cookie banners, or website navigation menus.

# Output Format
Return **ONLY** a valid raw JSON string. 
- Do NOT use Markdown code blocks (```json).
- Do NOT include any conversational filler.
- The output must start with `{{` and end with `}}`.

Schema:
{{
  "judgement": "Yes" | "No",
  "reason": "Brief explanation of your decision based on the criteria."
}}

# Input Data
<extracted_text>
{extracted_text}
</extracted_text>
"""

CANDIDATE_SELECTION_PROMPT = """
# Role
You are an Expert News Editor. I have extracted the same webpage using different algorithms, but they disagree. Your task is to evaluate multiple extractions and select the single BEST candidate to serve as the "Base Text".

# Evaluation Criteria (Strict Priority Order)
1. **Non-truncation (Highest Priority)**: The text must capture the entire article and not be cut off mid-sentence. If ALL candidates are truncated, this criterion is disregarded.
2. **CLEANLINESS (Secondary)**: Among the complete candidates, prefer the one with the least amount of junk (e.g., ads, navigation menus, cookie banners, social share buttons). 
3. **COHERENCE (Tie-breaker)**: The text flows naturally like a published news article.
4. **NOTE**: Never select a clean but truncated candidate over a complete but slightly messy one. Non-truncation is king. Do not penalize a complete article just because it has a short author bio or copyright notice at the very end.

# Output Format
Return ONLY a valid JSON object. 
**STRICT PROHIBITION**: Do NOT use Markdown code blocks (```json). Do NOT add any conversational filler. Output RAW JSON only.

Schema:
{{
  "best_index": <int>,
  "reason": "Brief explanation of why this candidate won, referencing completeness and cleanliness."
}}

# Input Data
<candidates>
{candidates_text}
</candidates>
"""

__all__ = [
    "DIRECT_REFINE_PROMPT",
    "TITLE_CHECK_PROMPT",
    "PLANNER_PROMPT",
    "EXECUTOR_PROMPT",
    "LLM_EXTRACTION_PROMPT",
    "COMPLETENESS_CHECK_PROMPT",
    "CANDIDATE_SELECTION_PROMPT",
]
