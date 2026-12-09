
import os
import random
import torch
import numpy as np
import re
import string
from collections import Counter

def seed_everything(seed: int = 1337):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def normalize_answer(s):
    """Official SQuAD-style normalization: lowercase, strip articles/punc/whitespace."""
    if not s: return ""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def compute_f1(prediction, ground_truth):
    """Standard SQuAD Bag-of-Tokens F1."""
    pred_tokens = normalize_answer(prediction).split()
    truth_tokens = normalize_answer(ground_truth).split()
    if len(pred_tokens) == 0 or len(truth_tokens) == 0:
        return 1.0 if pred_tokens == truth_tokens else 0.0
    common = Counter(pred_tokens) & Counter(truth_tokens)
    num_same = sum(common.values())
    if num_same == 0: return 0.0
    p = 1.0 * num_same / len(pred_tokens)
    r = 1.0 * num_same / len(truth_tokens)
    return (2 * p * r) / (p + r)

def compute_em(a_gold, a_pred):
    """Compute Exact Match score between two answers."""
    return 1.0 if normalize_answer(a_gold) == normalize_answer(a_pred) else 0.0

def decode_generative(tokens, tokenizer):
    """
    Robustly decode generative model output.
    1. Skips leading EOT tokens (common in SQuAD 2.0 generative tasks).
    2. Truncates at the first EOT token found after the content starts.
    """
    eot = tokenizer.enc.eot_token
    
    # 1. Skip leading EOTs
    content_start = 0
    for i, t in enumerate(tokens):
        if t != eot:
            content_start = i
            break
        else:
            content_start = i + 1
            
    content_tokens = tokens[content_start:]
    
    # 2. Truncate at next EOT if any
    if eot in content_tokens:
        content_tokens = content_tokens[:content_tokens.index(eot)]
        
    return tokenizer.decode(content_tokens).strip()

def find_qa_answer_start(tokens: list, tokenizer) -> int:
    """Return the number of tokens to mask (context + question portion) for a QA sequence.

    Uses the same binary-search strategy as QuestionAnswerDataset so that evaluate.py
    and training always apply identical loss masking.  Returns 0 if the Answer marker
    is not found (nothing masked).
    """
    full_decoded = tokenizer.decode(tokens)
    m_idx = full_decoded.find("\nAnswer: ")
    if m_idx != -1:
        target_char_idx = m_idx + len("\nAnswer: ")
        offset = 2          # binary search lands 2 tokens past the target
    else:
        m_idx = full_decoded.find("\nAnswer:")
        if m_idx != -1:
            target_char_idx = m_idx + len("\nAnswer:")
            offset = 1
        else:
            return 0

    low, high = 0, len(tokens)
    while low < high:
        mid = (low + high) // 2
        if len(tokenizer.decode(tokens[:mid])) < target_char_idx:
            low = mid + 1
        else:
            high = mid
    return max(0, low - offset)


def format_squad_sample(ctx, q, a, tokenizer, n_context, include_eot=True):
    """
    Standardized SQuAD 2.0 prompt formatting and truncation.
    Matches the stream-training format perfectly.
    """
    # 1. Base components
    # We use leading newlines to match the join("\n\n") stream format
    ctx_label = "\n\nContext: "
    # NOTE: The trailing space belongs with the answer, not the prompt.
    # The model was trained to generate " answer" (space + answer) after "Answer:".
    # If we include the space in q_part, eval prompts would end at the space token,
    # shifting the generation boundary and breaking predictions.
    q_part = f"\nQuestion: {q}\nAnswer:"
    a_part = f" {a}" if a else ""
    
    # 2. Encode suffix (Question + Answer marker)
    # The prompt ends exactly at the space in "Answer: "
    suffix_tokens = tokenizer.encode(q_part + a_part)
    ctx_label_tokens = tokenizer.encode(ctx_label)
    
    # 3. Truncate context if necessary (keep the SUFFIX of the context)
    avail = n_context - len(suffix_tokens) - len(ctx_label_tokens)
    if include_eot:
        avail -= 1 # Leave room for leading EOT
        
    ctx_body_tokens = tokenizer.encode(ctx.strip())
    if len(ctx_body_tokens) > avail:
        ctx_body_tokens = ctx_body_tokens[-avail:] if avail > 0 else []
        
    # 4. Assemble
    tokens = ctx_label_tokens + ctx_body_tokens + suffix_tokens
    
    # Always append EOT after the answer (if we are in training/formatting mode)
    # This teaches the model to STOP generating after the answer.
    # Note: we check 'is not None' because an empty string "" (unanswerable)
    # should still be followed by an EOT to teach the model to stay silent.
    if a is not None:
        tokens.append(tokenizer.enc.eot_token)

    if include_eot:
        tokens = [tokenizer.enc.eot_token] + tokens
        
    return tokens
