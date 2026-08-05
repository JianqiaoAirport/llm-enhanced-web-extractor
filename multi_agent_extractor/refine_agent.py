import json
import re
import logging
import difflib
import nltk
import html
from typing import List, Tuple, Dict, Optional
from api_utils import chat
from agent_utils import count_tokens_with_deepseek
from prompt import DIRECT_REFINE_PROMPT, TITLE_CHECK_PROMPT, PLANNER_PROMPT, EXECUTOR_PROMPT
# Ensure NLTK data is available (supports both old and new nltk versions)
try:
    nltk.data.find('tokenizers/punkt_tab')
except LookupError:
    nltk.download('punkt_tab')
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

SHORT_TEXT_THRESHOLD = 2000

# ==========================================
# 0. DIRECT REFINEMENT (For Short Text)
# ==========================================

def _refine_direct(
    agreed_results: List[Tuple[str, str]], 
    api_key: str, 
    base_url: str, 
    model: str
) -> Tuple[str, int, int, List[str]]:
    """
    Returns: (refined_text, total_in, total_out, trace_log)
    """
    base_method, base_text = agreed_results[0]
    ref_text = agreed_results[1][1] if len(agreed_results) > 1 else ""
    
    trace_log = [f"Refine Strategy: Direct Rewrite (Short Text)"]
    logging.info(f"[{base_method}] Text is short. Using Direct Refinement.")

    prompt = DIRECT_REFINE_PROMPT.format(
        text_1=base_text,
        text_2=ref_text if ref_text else "No reference available."
    )

    # Token Count
    in_tok = count_tokens_with_deepseek(prompt)
    
    try:
        response, _ = chat(prompt, messages=[], api_key=api_key, base_url=base_url, model=model)
        out_tok = count_tokens_with_deepseek(response)
        
        # Enforce format
        clean_response = response.strip()
        parts = clean_response.split('\n', 1)
        if len(parts) == 2:
            title = parts[0].strip()
            body = parts[1].strip()
            final_text = f"{title}\n\n\n{body}"
        else:
            final_text = clean_response
            
        return final_text, in_tok, out_tok, trace_log

    except Exception as e:
        logging.error(f"Direct refinement failed: {e}")
        trace_log.append(f"Error: {str(e)}")
        return base_text, in_tok, 0, trace_log

# ==========================================
# 1. ENVIRONMENT (Sentence & HTML Logic)
# ==========================================

class StructuralEnvironment:
    def __init__(self, base_text: str, raw_html: str):
        self.raw_html = raw_html
        self.clean_html = html.unescape(raw_html)
        original_paragraphs = re.split(r'\n{2,}', base_text.strip())
        self.structure = []         
        self.flat_sentences = []    
        self.map_flat_to_struct = [] 
        
        current_flat_idx = 0
        for p_idx, p_text in enumerate(original_paragraphs):
            if p_idx == 0:
                sents = [p_text.strip()]
            else:
                sents = nltk.sent_tokenize(p_text)
            self.structure.append(sents)
            for s_idx, sent in enumerate(sents):
                self.flat_sentences.append(sent)
                self.map_flat_to_struct.append((p_idx, s_idx))
                current_flat_idx += 1

    @property
    def sentences(self):
        return self.flat_sentences

    @property
    def title(self):
        if self.structure and self.structure[0]:
            return self.structure[0][0]
        return ""

    def get_context_window(self, index: int, window_size=2) -> str:
        start = max(0, index - window_size)
        end = min(len(self.sentences), index + window_size + 1)
        formatted = []
        for i in range(start, end):
            prefix = ">>> " if i == index else "    "
            formatted.append(f"{prefix}[{i}] {self.sentences[i]}")
        return "\n".join(formatted)

    def get_html_context(self, target_sentence: str, buffer=600) -> str:
        if not target_sentence or len(target_sentence) < 5:
            return "Text too short to locate reliably."
        pos = self.raw_html.find(target_sentence)
        if pos == -1: pos = self.clean_html.find(target_sentence)
        if pos == -1: pos = self._locate_flexible(target_sentence)
        if pos == -1: pos = self._locate_via_anchors(target_sentence)

        if pos == -1:
            return "Could not locate sentence in Raw HTML."

        start = max(0, pos - buffer)
        end = min(len(self.raw_html), pos + len(target_sentence) + buffer)
        return f"...{self.raw_html[start:end]}..."

    def _locate_flexible(self, text: str) -> int:
        clean_text = re.escape(text)
        short_text = " ".join(text.split()[:10]) 
        clean_short = re.escape(short_text)
        pattern_str = clean_short.replace(r"\ ", r"\s*(?:<[^>]{1,50}>)?\s*")
        try:
            match = re.search(pattern_str, self.raw_html, re.IGNORECASE)
            if match: return match.start()
        except: pass
        return -1

    def _locate_via_anchors(self, text: str) -> int:
        words = text.split()
        if len(words) < 4: return -1
        head = " ".join(words[:max(3, int(len(words)*0.3))])
        if (pos := self.raw_html.find(head)) != -1: return pos
        tail = " ".join(words[-max(3, int(len(words)*0.3)):])
        if (pos := self.raw_html.find(tail)) != -1: 
            return max(0, pos - len(text) + len(tail))
        return -1

    def update_sentence(self, index: int, new_text: str):
        if index < 0 or index >= len(self.flat_sentences): return
        self.flat_sentences[index] = new_text
        p_idx, s_idx = self.map_flat_to_struct[index]
        self.structure[p_idx][s_idx] = new_text

    def rebuild_text(self) -> str:
        final_paragraphs = []
        for sent_list in self.structure:
            valid_sents = [s.strip() for s in sent_list if s.strip()]
            if valid_sents:
                final_paragraphs.append(" ".join(valid_sents))
        if not final_paragraphs: return ""
        title = final_paragraphs[0]
        body_paras = final_paragraphs[1:]
        body_text = "\n\n".join(body_paras)
        return f"{title}\n\n\n{body_text}"


# ==========================================
# 2. TITLE FORENSIC LOGIC
# ==========================================

def verify_and_fix_title(env: StructuralEnvironment, api_key, base_url, model) -> Tuple[int, int, str]:
    """Returns (in_tokens, out_tokens, log_msg)"""
    current_title = env.title
    html_snippet = env.raw_html[:5000] 
    
    prompt = TITLE_CHECK_PROMPT.format(
        current_title=current_title,
        html_snippet=html_snippet
    )
    
    in_tok = count_tokens_with_deepseek(prompt)
    
    try:
        new_title, _ = chat(prompt, messages=[], api_key=api_key, base_url=base_url, model=model)
        out_tok = count_tokens_with_deepseek(new_title)
        
        new_title = new_title.strip().strip('"') 
        
        if new_title and new_title != current_title:
            env.update_sentence(0, new_title)
            return in_tok, out_tok, f"Title Corrected: '{current_title}' -> '{new_title}'"
        else:
            return in_tok, out_tok, "Title Verified (No Change)"
            
    except Exception as e:
        logging.error(f"Title verification failed: {e}")
        return in_tok, 0, f"Title Check Failed: {e}"


# ==========================================
# 3. SENTENCE-BASED DIFF LOGIC
# ==========================================

def generate_sentence_diff_report(base_sentences: List[str], ref_text: str) -> str:
    ref_sentences = nltk.sent_tokenize(ref_text)
    matcher = difflib.SequenceMatcher(None, base_sentences, ref_sentences)
    report = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal': continue
        base_part = base_sentences[i1:i2]
        ref_part = ref_sentences[j1:j2]
        if tag == 'replace':
            report.append(f"Indices [{i1}-{i2-1}] REPLACE:\n   Base: {base_part}\n   Ref:  {ref_part}")
        elif tag == 'delete':
            report.append(f"Indices [{i1}-{i2-1}] DELETE:\n   Base: {base_part}")
        elif tag == 'insert':
            prev = base_sentences[i1-1] if i1 > 0 else "START"
            report.append(f"Indices [{i1}] INSERT after '{prev[:30]}...':\n   Ref adds: {ref_part}")
    return "\n".join(report) if report else "No structural differences."


# ==========================================
# 4. PROMPTS (Long Text)
# ==========================================


# ==========================================
# 5. MAIN AGENT LOGIC
# ==========================================

def refine_with_llm_structural(
    agreed_results: List[Tuple[str, str]], 
    raw_html: str, 
    api_key: str, 
    base_url: str, 
    model: str,
) -> Tuple[str, int, int, List[str]]:
    """
    Returns: (refined_text, total_in_tokens, total_out_tokens, trace_log)
    """
    if not agreed_results: return "", 0, 0, []

    base_method, base_text = agreed_results[0]
    total_in = 0
    total_out = 0
    trace_log = []
    
    try:
        token_count = count_tokens_with_deepseek(base_text)
    except:
        token_count = len(base_text.split()) * 1.5

    # --- Short Text Refinement ---
    if token_count < SHORT_TEXT_THRESHOLD:
        return _refine_direct(agreed_results, api_key, base_url, model)

    # --- Long Text Refinement ---
    trace_log.append(f"Refine Strategy: Structural Forensic (Long Text: {token_count} toks)")
    logging.info(f"[{base_method}] Long Text ({token_count} tokens). Starting Structural Refinement.")
    
    env = StructuralEnvironment(base_text, raw_html)
    
    # STEP A: Title Verification
    t_in, t_out, t_msg = verify_and_fix_title(env, api_key, base_url, model)
    total_in += t_in
    total_out += t_out
    trace_log.append(t_msg)

    # STEP B: Generate Diffs (deduplicated by index)
    combined_report = []
    for i in range(1, len(agreed_results)):
        ref_method, ref_text = agreed_results[i]
        diff = generate_sentence_diff_report(env.sentences, ref_text)
        combined_report.append(f"--- vs {ref_method} ---\n{diff}")
    
    full_diff_str = "\n".join(combined_report)

    if "No structural differences" in full_diff_str and len(full_diff_str) < 100:
        trace_log.append("Diff Analysis: No meaningful differences found.")
        return env.rebuild_text(), total_in, total_out, trace_log

    # STEP C: Planner
    indexed_text_str = "\n".join([f"[{i}] {s}" for i, s in enumerate(env.sentences)])
    if len(indexed_text_str) > 100000: indexed_text_str = indexed_text_str[:100000] + "\n...(truncated)..."

    prompt_planner = PLANNER_PROMPT.format(indexed_text=indexed_text_str, diff_report=full_diff_str)
    total_in += count_tokens_with_deepseek(prompt_planner)

    try:
        plan_resp, _ = chat(prompt_planner, messages=[], api_key=api_key, base_url=base_url, model=model)
        total_out += count_tokens_with_deepseek(plan_resp)
        
        json_str = re.search(r"\[.*\]", plan_resp.replace("\n", " "), re.DOTALL)
        tasks = json.loads(json_str.group()) if json_str else []
        trace_log.append(f"Planner: Found {len(tasks)} suspicious points.")
    except Exception as e:
        logging.error(f"Planner failed: {e}")
        trace_log.append(f"Planner Error: {e}")
        return env.rebuild_text(), total_in, total_out, trace_log

    # STEP D: Executor
    tasks.sort(key=lambda x: x['index'], reverse=True)
    executed_count = 0
    
    for task in tasks:
        idx = task.get('index')
        if idx is None or idx == 0 or idx >= len(env.sentences): continue
        
        target_sent = env.sentences[idx]
        html_evidence = env.get_html_context(target_sent)
        
        exec_prompt = EXECUTOR_PROMPT.format(
            context_window=env.get_context_window(idx),
            reason=task.get('reason'),
            html_context=html_evidence
        )
        
        total_in += count_tokens_with_deepseek(exec_prompt)
        
        try:
            exec_resp, _ = chat(exec_prompt, messages=[], api_key=api_key, base_url=base_url, model=model)
            total_out += count_tokens_with_deepseek(exec_resp)
            
            if "DELETE" in exec_resp and "action" in exec_resp:
                env.update_sentence(idx, "")
                executed_count += 1
            elif "REPLACE" in exec_resp and "text" in exec_resp:
                match = re.search(r'"text":\s*"(.*?)"', exec_resp, re.DOTALL)
                if match: 
                    env.update_sentence(idx, match.group(1))
                    executed_count += 1
        except: pass

    trace_log.append(f"Executor: Modified {executed_count} sentences.")
    return env.rebuild_text(), total_in, total_out, trace_log