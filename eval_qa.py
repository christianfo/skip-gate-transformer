"""Shared QA evaluation — one scoring path for both evaluate.py and train.py.

`generate_and_score` is the single source of truth for EM/F1: greedy generation from
a rebuilt prompt, scored max-over-answers. `load_qa_eval_rows` does per-dataset raw-row
loading + field extraction + seed-42 shuffle so both callers evaluate the *same rows
the same way*.

Keeping these in one module is what prevents the in-training TensorBoard metric and the
canonical evaluate.py number from silently drifting apart — the divergence this module
was created to eliminate.
"""
import random

import torch

from utils import compute_f1, compute_em, decode_generative, format_squad_sample


def generate_and_score(model, tok, ctx, q, answers, n_context, device,
                       autocast_ctx, max_new_tokens=32):
    """Greedy-generate an answer for (ctx, q) and score EM/F1 against `answers`
    (max over all acceptable answer strings).

    Returns a dict {em, f1, pred}. This is the canonical QA scoring path; both
    evaluate.py and the in-training TB metric call it so they cannot diverge.
    """
    prompt_tokens = format_squad_sample(
        ctx=ctx, q=q, a=None, tokenizer=tok,
        n_context=n_context, include_eot=False,
    )
    x = torch.tensor(prompt_tokens, dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        with autocast_ctx:
            out = model.generate(x, max_new_tokens=max_new_tokens, temperature=1.0, top_k=1)

    out_tokens = out[0, x.size(1):].tolist()
    pred_str = decode_generative(out_tokens, tok)

    if not answers:
        answers = [""]
    em = max(compute_em(a, pred_str) for a in answers)
    f1 = max(compute_f1(a, pred_str) for a in answers)
    return {"em": em, "f1": f1, "pred": pred_str}


def load_qa_eval_rows(dataset, tok, n_context, data_dir, limit=None, seed=42, shuffle=True):
    """Load and normalize QA validation rows for `dataset`.

    Rows are shuffled with `seed` and capped to `limit` *before* per-row extraction,
    so a limited subset is representative rather than biased by dataset ordering.
    Pass `shuffle=False` to take the first `limit` rows in raw dataset order — a
    diagnostic for reproducing pre-shuffle-fix numbers, not for normal evaluation.
    Per-dataset context truncation matches data.py's training-data preparation, so the
    prompts are identical to what the model saw during fine-tuning.

    Returns (rows, n_skipped) where each row is a dict:
        {ctx, q, answers (list[str]), canonical (str), is_answerable (bool)}
    `n_skipped` counts rows dropped for missing context/answer (TriviaQA, HotpotQA).

    Both evaluate.py and train.py call this, guaranteeing identical populations.
    """
    from datasets import load_dataset

    rows = []
    n_skipped = 0

    if dataset in ("squad", "squad1"):
        is_v2 = (dataset == "squad")
        if is_v2:
            # data.py's cache holds answerable questions only; match its ordering by
            # filtering to answerable, shuffling those with the seed, then appending
            # unanswerable rows unshuffled at the tail.
            ds = load_dataset("rajpurkar/squad_v2", split="validation", cache_dir=data_dir)
            all_rows = list(ds)
            answerable = [r for r in all_rows if r["answers"]["text"]]
            unanswerable = [r for r in all_rows if not r["answers"]["text"]]
            if shuffle:
                random.Random(seed).shuffle(answerable)
            raw = answerable + unanswerable
        else:
            ds = load_dataset("rajpurkar/squad", split="validation", cache_dir=data_dir)
            raw = [r for r in ds if r["answers"]["text"]]
            if shuffle:
                random.Random(seed).shuffle(raw)

        if limit is not None:
            raw = raw[:limit]

        for r in raw:
            answers = [a.strip() for a in r["answers"]["text"]]
            rows.append({
                "id": r["id"],
                "ctx": r["context"].strip(),
                "q": r["question"].strip(),
                "answers": answers if answers else [""],
                "canonical": answers[0] if answers else "",
                "is_answerable": bool(answers),
            })
        return rows, n_skipped

    if dataset == "triviaqa":
        from data import _head_truncate_tokens, QA_SUFFIX_TOKEN_RESERVE
        ds = load_dataset("mandarjoshi/trivia_qa", "rc", split="validation", cache_dir=data_dir)
        raw = list(ds)
        if shuffle:
            random.Random(seed).shuffle(raw)
        if limit is not None:
            raw = raw[:limit]

        cap_tokens = n_context - QA_SUFFIX_TOKEN_RESERVE
        for r in raw:
            wiki = r["entity_pages"]["wiki_context"]
            context = next((c for c in wiki if c and c.strip()), "")
            aliases = r["answer"]["normalized_aliases"]
            if not context or not aliases:
                n_skipped += 1
                continue
            ctx, _ = _head_truncate_tokens(context, tok, cap_tokens)
            ctx_lower = ctx.lower()
            rows.append({
                "ctx": ctx,
                "q": r["question"].strip(),
                "answers": aliases,
                "canonical": r["answer"]["normalized_value"],
                "is_answerable": True,
                "answer_in_context": any(a.lower() in ctx_lower for a in aliases),
            })
        return rows, n_skipped

    if dataset == "hotpotqa":
        from data import _head_truncate_tokens, QA_SUFFIX_TOKEN_RESERVE
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation",
                          cache_dir=data_dir)
        raw = list(ds)
        if shuffle:
            random.Random(seed).shuffle(raw)
        if limit is not None:
            raw = raw[:limit]

        cap_tokens = n_context - QA_SUFFIX_TOKEN_RESERVE
        for r in raw:
            titles = r["context"]["title"]
            sentences = r["context"]["sentences"]
            # Gold-first reordering — see data.py:hotpotqa rationale.
            gold_seen = set()
            gold_ordered = []
            for t in r["supporting_facts"]["title"]:
                if t not in gold_seen:
                    gold_seen.add(t)
                    gold_ordered.append(t)
            title_to_para = {title: f"{title}. {' '.join(sents)}"
                             for title, sents in zip(titles, sentences)}
            gold = [title_to_para[t] for t in gold_ordered if t in title_to_para]
            distractor = [title_to_para[t] for t in titles if t not in gold_seen]
            ans = r["answer"].strip()
            full_ctx = " ".join(gold + distractor)
            ctx, _ = _head_truncate_tokens(full_ctx, tok, cap_tokens)
            if not ans or not ctx:
                n_skipped += 1
                continue
            rows.append({
                "ctx": ctx,
                "q": r["question"].strip(),
                "answers": [ans],
                "canonical": ans,
                "is_answerable": True,
                "answer_in_context": ans.lower() in ctx.lower(),
            })
        return rows, n_skipped

    raise ValueError(f"load_qa_eval_rows: unsupported dataset {dataset!r}")
