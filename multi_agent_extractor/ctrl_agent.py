from api_utils import *
from agent_utils import count_tokens_with_deepseek
from prompt import COMPLETENESS_CHECK_PROMPT, CANDIDATE_SELECTION_PROMPT


def complete_check_with_llm_json(extracted_text, api_key, base_url, model):
    """
    Returns: (response_text, input_tokens, output_tokens)
    """
    prompt = COMPLETENESS_CHECK_PROMPT.format(extracted_text=extracted_text)

    # Count Input Tokens
    input_tokens = count_tokens_with_deepseek(prompt)

    response, _ = chat(prompt, messages=[], api_key=api_key, base_url=base_url, model=model)

    # Count Output Tokens
    output_tokens = count_tokens_with_deepseek(response)

    return response, input_tokens, output_tokens

def select_best_candidate_with_llm(candidates, api_key, base_url, model):
    """
    candidates: List of tuples [(method_name, text), ...]
    Returns: ((best_method_name, best_text_content), input_tokens, output_tokens)
    """
    # Filter out empty candidates
    valid_candidates = [c for c in candidates if c[1] and len(c[1].strip()) > 50]

    if not valid_candidates:
        return ("None", ""), 0, 0

    if len(valid_candidates) == 1:
        return valid_candidates[0], 0, 0

    # Construct the comparison prompt
    candidates_text = ""
    for idx, (method, text) in enumerate(valid_candidates):
        # Truncate for prompt efficiency if necessary, but we need enough context
        if len(text) > 2000:
            cut = text[:2000].rfind(' ')
            if cut == -1:
                cut = 2000
            preview = text[:cut] + "\n\n...(truncated)"
        else:
            preview = text
        candidates_text += f"==== CANDIDATE {idx} (Method: {method}) ====\n{preview}\n\n"

    prompt = CANDIDATE_SELECTION_PROMPT.format(
        candidates_text=candidates_text
    )

    # Count Input Tokens
    input_tokens = count_tokens_with_deepseek(prompt)

    try:
        response, _ = chat(prompt, messages=[], api_key=api_key, base_url=base_url, model=model)

        # Count Output Tokens
        output_tokens = count_tokens_with_deepseek(response)

        # Clean potential markdown block
        response = response.replace("```json", "").replace("```", "").strip()
        data = json.loads(response)
        best_idx = int(data.get("best_index", 0))

        # Safety check on index
        if 0 <= best_idx < len(valid_candidates):
            return valid_candidates[best_idx], input_tokens, output_tokens
        else:
            return valid_candidates[0], input_tokens, output_tokens # Fallback

    except Exception as e:
        print(f"[Selector Error] {e}")
        return valid_candidates[0], input_tokens, 0 # Fallback
