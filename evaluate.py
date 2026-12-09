#!/usr/bin/env python
"""
Generalized Evaluation Tool for Transformer Graph experiments.
Supports both extractive QA (SQuAD) and language modeling (wikitext-103) evaluation.

Usage:
    # Auto-detect dataset from checkpoint config:
    python evaluate.py --checkpoint <path>
    
    # Explicit dataset:
    python evaluate.py --checkpoint <path> --dataset wikitext-103
    python evaluate.py --checkpoint <path> --dataset squad
    
    # Quick probe (limited samples):
    python evaluate.py --checkpoint <path> --dataset wikitext-103 --limit 100
"""
import argparse
import os
import sys
import re
import string
import json
from pathlib import Path
from collections import Counter
from contextlib import nullcontext

import torch
import torch.nn.functional as F
from tqdm import tqdm

from checkpoint_compat import check_config, load_weights

# Add the project root to sys.path (this file now lives at the root)
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from model import GPT, TransformerConfig
from data import TiktokenTokenizer
from utils import format_squad_sample, find_qa_answer_start
from eval_qa import generate_and_score, load_qa_eval_rows


# ══════════════════════════════════════════════════════════════════════
# SHARED: Model Loading
# ══════════════════════════════════════════════════════════════════════

def load_model(checkpoint_path, device, n_context_override=None, quiet=False, verbose=False):
    """Load a model from a checkpoint file. Returns (model, tokenizer, config_dict, autocast_ctx)."""
    if not quiet:
        print(f"Loading checkpoint from: {checkpoint_path} ...")
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    
    tokenizer_name = ckpt.get("tokenizer", {}).get("name", "gpt2")
    tok = TiktokenTokenizer(tokenizer_name)

    cfg_dict = ckpt.get("config", {})
    # Migrate legacy field name: pre-rename checkpoints used `block_size` instead of `n_context`.
    if "block_size" in cfg_dict and "n_context" not in cfg_dict:
        cfg_dict["n_context"] = cfg_dict.pop("block_size")
    if verbose:
        print("\nCheckpoint config:")
        print(json.dumps(cfg_dict, indent=2))

    unknown_cfg_keys = check_config(cfg_dict, source=str(checkpoint_path))

    n_context = n_context_override if n_context_override else cfg_dict.get("n_context", 1024)
    
    cfg = TransformerConfig(
        vocab_size=tok.vocab_size,
        n_context=n_context,
        n_layer=cfg_dict.get("n_layer", 12),
        n_head=cfg_dict.get("n_head", 12),
        n_embd=cfg_dict.get("n_embd", 768),
        dropout=cfg_dict.get("dropout", 0.0),
        max_router_skip=cfg_dict.get("max_router_skip", 0),
        gate_type=cfg_dict.get("gate_type", "mlp"),
        learnable_residual=cfg_dict.get("learnable_residual", False),
        no_residual=cfg_dict.get("no_residual", False),
        reach_limited_embedding=cfg_dict.get("reach_limited_embedding", False),
        no_embedding_source=cfg_dict.get("no_embedding_source", False),
        shock_init=cfg_dict.get("shock_init", 0.0),
        init_residual_scale=cfg_dict.get("init_residual_scale", 1.0),
        skip_pattern=cfg_dict.get("skip_pattern", "contiguous"),
        cross_attn_dim=cfg_dict.get("cross_attn_dim", 32),
    )

    model = GPT(cfg).to(device)
    sd = ckpt.get("model", {})
    
    # Remove _orig_mod. prefix if saved by torch.compile
    new_sd = {}
    for k, v in sd.items():
        if k.startswith("_orig_mod."):
            new_sd[k[10:]] = v
        else:
            new_sd[k] = v
    sd = new_sd

    # Context Expansion Logic
    checkpoint_n_context = cfg_dict.get("n_context", 0)
    if checkpoint_n_context > 0 and cfg.n_context > checkpoint_n_context:
        if not quiet:
            print(f"Expanding the context window {checkpoint_n_context} -> {cfg.n_context} by interpolating the position embeddings")
        wpe_weight = sd["pos_emb.weight"]
        wpe_weight = wpe_weight.unsqueeze(0).transpose(1, 2)
        wpe_weight = F.interpolate(wpe_weight, size=(cfg.n_context,), mode="linear", align_corners=False)
        sd["pos_emb.weight"] = wpe_weight.transpose(1, 2).squeeze(0)

    load_weights(model, sd, unknown_cfg_keys, source=str(checkpoint_path))
    model.eval()
    if verbose:
        print("Model loaded")

    # Autocast context
    def get_autocast_ctx(dev):
        if hasattr(torch, "autocast"):
            dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
            return torch.autocast(device_type=("cuda" if dev == "cuda" else "cpu"), dtype=dtype, enabled=(dev == "cuda"))
        return torch.cuda.amp.autocast(enabled=(dev == "cuda")) if dev == "cuda" else nullcontext()

    autocast_ctx = get_autocast_ctx(device)
    
    return model, tok, cfg_dict, autocast_ctx


# ══════════════════════════════════════════════════════════════════════
# LANGUAGE MODEL EVALUATION (wikitext-103, tinyshakespeare, etc.)
# ══════════════════════════════════════════════════════════════════════

def _load_val_text(dataset_name, args):
    """Load the validation text for an LM dataset (shared by evaluate_lm and time_forward)."""
    if dataset_name in ("wikitext-103", "wikitext-2"):
        hf_name = "wikitext-103-raw-v1" if dataset_name == "wikitext-103" else "wikitext-2-raw-v1"
        from datasets import load_dataset
        ds = load_dataset("wikitext", hf_name, split="validation", cache_dir=args.data_dir)
        return "\n\n".join([row["text"] for row in ds if row["text"].strip()])
    elif dataset_name == "tinyshakespeare":
        from data import download_tinyshakespeare
        full_text = open(download_tinyshakespeare(args.data_dir), encoding="utf-8").read()
        return full_text[int(len(full_text) * 0.9):]
    elif dataset_name == "openwebtext":
        from data import load_dataset_text
        result = load_dataset_text("openwebtext", data_path=None, data_dir=args.data_dir)
        if not (isinstance(result, tuple) and len(result) == 2):
            print("Error: expected (train, val) tuple from openwebtext loader.")
            sys.exit(1)
        return result[1]
    print(f"Error: Unsupported LM dataset '{dataset_name}'. Use wikitext-103, wikitext-2, tinyshakespeare, or openwebtext.")
    sys.exit(1)


def evaluate_lm(model, tok, cfg_dict, autocast_ctx, args):
    """Evaluate a language model on next-token prediction accuracy."""
    import math

    quiet = args.quiet
    dataset_name = args.dataset
    n_context = model.config.n_context
    device = args.device

    # Load validation text
    if not quiet:
        print(f"\nLoading {dataset_name} validation data...")
    text = _load_val_text(dataset_name, args)

    # Tokenize
    tokens = tok.encode(text)
    if not quiet:
        print(f"Validation tokens: {len(tokens):,}")

    # Create chunks
    num_chunks = (len(tokens) - 1) // n_context
    if args.limit:
        num_chunks = min(num_chunks, args.limit)

    if not quiet:
        print(f"Evaluating {num_chunks} chunks of {n_context} tokens...")
    
    total_loss = 0.0
    total_correct_top1 = 0
    total_correct_top5 = 0
    total_tokens = 0
    
    with torch.no_grad():
        for i in tqdm(range(num_chunks), desc=f"Evaluating {dataset_name}", disable=quiet):
            start = i * n_context
            chunk = tokens[start : start + n_context + 1]
            
            x = torch.tensor(chunk[:n_context], dtype=torch.long, device=device).unsqueeze(0)
            y = torch.tensor(chunk[1:n_context + 1], dtype=torch.long, device=device).unsqueeze(0)
            
            with autocast_ctx:
                # Call without targets so we always get materialized logits, regardless of whether
                # the model is compiled with a fused linear+CE path. Compute loss manually.
                logits, _ = model(x)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)),
                    y.view(-1),
                    ignore_index=-1,
                )

            total_loss += loss.item()
            
            # Top-1 accuracy
            preds = logits.argmax(dim=-1)  # (B, T)
            total_correct_top1 += (preds == y).sum().item()
            
            # Top-5 accuracy
            top5 = logits.topk(5, dim=-1).indices  # (B, T, 5)
            total_correct_top5 += (top5 == y.unsqueeze(-1)).any(dim=-1).sum().item()
            
            total_tokens += y.numel()
    
    avg_loss = total_loss / num_chunks
    perplexity = math.exp(avg_loss)
    top1_acc = total_correct_top1 / total_tokens * 100
    top5_acc = total_correct_top5 / total_tokens * 100
    
    print("\n" + "=" * 60)
    print(f"Language Model Evaluation: {dataset_name}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Architecture: L{cfg_dict.get('n_layer')}_H{cfg_dict.get('n_head')}_emb{cfg_dict.get('n_embd')}")
    print("-" * 60)
    print(f"  Val Loss:       {avg_loss:.4f}")
    print(f"  Perplexity:     {perplexity:.2f}")
    print(f"  Top-1 Accuracy: {top1_acc:.2f}%")
    print(f"  Top-5 Accuracy: {top5_acc:.2f}%")
    print(f"  Tokens Evaluated: {total_tokens:,}")
    print(f"[DONE] {args.checkpoint}")

    return {"loss": avg_loss, "perplexity": perplexity, "top1_acc": top1_acc, "top5_acc": top5_acc}


# ══════════════════════════════════════════════════════════════════════
# SHARED: Teacher-forced QA loss
# ══════════════════════════════════════════════════════════════════════

def _compute_qa_losses(model, tok, autocast_ctx, device, n_context, ctx, q, canonical_ans,
                       label_smoothing: float = 0.0):
    """Teacher-forced loss for one QA example.
    Returns (all_tokens_loss, answer_only_loss), or (None, None) if the answer
    is truncated away and no answer tokens fit within n_context.

    Uses find_qa_answer_start (shared with QuestionAnswerDataset) so the masking
    boundary is identical to training's val loss.

    label_smoothing: pass 0.1 to match TB val/loss; default 0.0 for the canonical
    research metric. The TB-comparable number is meaningfully higher due to LS's
    `(α/V) * Σ(-log p_i)` term on peaked output distributions."""
    full_tokens = format_squad_sample(ctx=ctx, q=q, a=canonical_ans, tokenizer=tok,
                                      n_context=n_context, include_eot=False)
    if len(full_tokens) < 2:
        return None, None

    mask_len = find_qa_answer_start(full_tokens, tok)
    if mask_len >= len(full_tokens) - 1:
        return None, None  # no answer tokens after the mask

    x = torch.tensor(full_tokens[:-1], dtype=torch.long, device=device).unsqueeze(0)
    y = torch.tensor(full_tokens[1:], dtype=torch.long, device=device).unsqueeze(0)

    with torch.no_grad():
        with autocast_ctx:
            logits, _ = model(x)
            loss_all = F.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1),
                ignore_index=-1, label_smoothing=label_smoothing,
            ).item()
            y_ans = y.clone()
            if mask_len > 0:
                y_ans[0, :mask_len] = -1
            loss_ans = F.cross_entropy(
                logits.view(-1, logits.size(-1)), y_ans.view(-1),
                ignore_index=-1, label_smoothing=label_smoothing,
            ).item()

    return loss_all, loss_ans


# ══════════════════════════════════════════════════════════════════════
# SQUAD EVALUATION (extractive QA)
# ══════════════════════════════════════════════════════════════════════

def evaluate_squad(model, tok, cfg_dict, autocast_ctx, args):
    """Evaluate a model on SQuAD v1.1 or v2.0 extractive QA."""
    quiet = args.quiet
    is_v2 = (args.dataset == "squad")
    device = args.device
    n_context = model.config.n_context

    if not quiet:
        print(f"Loading official SQuAD {'v2.0' if is_v2 else 'v1.1'} validation dataset split...")
    rows, _ = load_qa_eval_rows(args.dataset, tok, n_context, args.data_dir,
                                limit=args.limit, shuffle=args.shuffle)

    n_ans = sum(1 for r in rows if r["is_answerable"])
    n_unans = len(rows) - n_ans
    version_label = "v2.0" if is_v2 else "v1.1"
    if not quiet:
        print(f"SQuAD {version_label}: evaluating {len(rows)} samples ({n_ans} answerable, {n_unans} unanswerable)...")

    total_em = 0.0
    total_f1 = 0.0
    has_ans_stats = {"em": 0.0, "f1": 0.0, "count": 0}
    no_ans_stats = {"em": 0.0, "f1": 0.0, "count": 0}
    all_predictions = {}
    total_loss_all = 0.0
    total_loss_ans = 0.0
    n_loss = 0

    for row in tqdm(rows, desc="Evaluating SQuAD", disable=quiet):
        res = generate_and_score(model, tok, row["ctx"], row["q"], row["answers"],
                                 n_context, device, autocast_ctx)
        total_em += res["em"]
        total_f1 += res["f1"]

        if not row["is_answerable"]:
            no_ans_stats["em"] += res["em"]
            no_ans_stats["f1"] += res["f1"]
            no_ans_stats["count"] += 1
        else:
            has_ans_stats["em"] += res["em"]
            has_ans_stats["f1"] += res["f1"]
            has_ans_stats["count"] += 1
            # Teacher-forced loss on answerable rows only (use first answer as canonical)
            l_all, l_ans = _compute_qa_losses(model, tok, autocast_ctx, device, n_context,
                                               row["ctx"], row["q"], row["canonical"],
                                               label_smoothing=args.label_smoothing)
            if l_all is not None:
                total_loss_all += l_all
                total_loss_ans += l_ans
                n_loss += 1

        if args.verbose and has_ans_stats["count"] + no_ans_stats["count"] <= 5:
            tqdm.write(f"\n--- Sample {has_ans_stats['count'] + no_ans_stats['count']} ---")
            tqdm.write(f"Q: {row['q']}")
            tqdm.write(f"Truth: {row['answers'][0]}")
            tqdm.write(f"Pred:  '{res['pred']}'")
            tqdm.write("-" * 20)

        all_predictions[row["id"]] = res["pred"]

    final_em = (total_em / len(rows)) * 100
    final_f1 = (total_f1 / len(rows)) * 100

    print("\n" + "=" * 60)
    print(f"SQuAD {'v2.0' if is_v2 else 'v1.1'} Evaluation")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Architecture: L{cfg_dict.get('n_layer')}_H{cfg_dict.get('n_head')}_emb{cfg_dict.get('n_embd')}")
    print("-" * 60)
    print(f"  Overall EM: {final_em:.2f}% | Overall F1: {final_f1:.2f}%")

    if has_ans_stats["count"] > 0:
        h_em = (has_ans_stats["em"] / has_ans_stats["count"]) * 100
        h_f1 = (has_ans_stats["f1"] / has_ans_stats["count"]) * 100
        print(f"  HasAns ({has_ans_stats['count']}): EM: {h_em:.2f}% | F1: {h_f1:.2f}%")

    if no_ans_stats["count"] > 0:
        n_em = (no_ans_stats["em"] / no_ans_stats["count"]) * 100
        n_f1 = (no_ans_stats["f1"] / no_ans_stats["count"]) * 100
        print(f"  NoAns  ({no_ans_stats['count']}): EM: {n_em:.2f}% | F1: {n_f1:.2f}%")

    if n_loss > 0:
        ls_tag = f" [LS={args.label_smoothing}]" if args.label_smoothing > 0 else ""
        print(f"  Val Loss (all tokens){ls_tag}: {total_loss_all / n_loss:.4f} | "
              f"Val Loss (ans only){ls_tag}: {total_loss_ans / n_loss:.4f}  (n={n_loss})")
    print(f"[DONE] {args.checkpoint}")

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(all_predictions, f, indent=2)
        print(f"\nPredictions saved to {args.output_json}")


def evaluate_triviaqa(model, tok, cfg_dict, autocast_ctx, args):
    """Evaluate on TriviaQA rc validation split. Uses max F1/EM over all answer aliases."""
    quiet = args.quiet
    device = args.device
    n_context = model.config.n_context

    if not quiet:
        print("Loading TriviaQA rc validation split...")
    rows, skipped = load_qa_eval_rows("triviaqa", tok, n_context, args.data_dir,
                                      limit=args.limit, shuffle=args.shuffle)

    if getattr(args, "answerable_only", False):
        before = len(rows)
        rows = [r for r in rows if r.get("answer_in_context", True)]
        if not quiet:
            print(f"TriviaQA: kept {len(rows)}/{before} extractable rows (answer in truncated context)")

    if not quiet:
        print(f"TriviaQA rc: evaluating {len(rows)} samples...")

    total_em = 0.0
    total_f1 = 0.0
    total_loss_all = 0.0
    total_loss_ans = 0.0
    n_loss = 0

    for row in tqdm(rows, desc="Evaluating TriviaQA", disable=quiet):
        res = generate_and_score(model, tok, row["ctx"], row["q"], row["answers"],
                                 n_context, device, autocast_ctx)
        total_em += res["em"]
        total_f1 += res["f1"]

        # Teacher-forced loss using normalized_value as the canonical answer
        canonical_ans = row["canonical"]
        if canonical_ans:
            l_all, l_ans = _compute_qa_losses(model, tok, autocast_ctx, device, n_context,
                                               row["ctx"], row["q"], canonical_ans,
                                               label_smoothing=args.label_smoothing)
            if l_all is not None:
                total_loss_all += l_all
                total_loss_ans += l_ans
                n_loss += 1

        if args.verbose and (total_em + total_f1 == 0):
            tqdm.write(f"Q: {row['q']}")
            tqdm.write(f"Truth: {row['answers'][0]}")
            tqdm.write(f"Pred:  '{res['pred']}'")
            tqdm.write("-" * 20)

    scored = len(rows)
    final_em = (total_em / max(1, scored)) * 100
    final_f1 = (total_f1 / max(1, scored)) * 100

    print("\n" + "=" * 60)
    print(f"TriviaQA rc Evaluation (max F1/EM over all aliases)")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Architecture: L{cfg_dict.get('n_layer')}_H{cfg_dict.get('n_head')}_emb{cfg_dict.get('n_embd')}")
    print("-" * 60)
    print(f"  Scored: {scored} | Skipped (no context): {skipped}")
    if not getattr(args, "answerable_only", False):
        n_in_ctx = sum(1 for r in rows if r.get("answer_in_context", True))
        print(f"  Answer in truncated context: {n_in_ctx}/{scored} ({100*n_in_ctx/max(1,scored):.1f}%)")
    print(f"  Overall EM: {final_em:.2f}% | Overall F1: {final_f1:.2f}%")
    if n_loss > 0:
        ls_tag = f" [LS={args.label_smoothing}]" if args.label_smoothing > 0 else ""
        print(f"  Val Loss (all tokens){ls_tag}: {total_loss_all / n_loss:.4f} | "
              f"Val Loss (ans only){ls_tag}: {total_loss_ans / n_loss:.4f}  (n={n_loss})")
    print(f"[DONE] {args.checkpoint}")

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump({"em": final_em, "f1": final_f1, "scored": scored, "skipped": skipped}, f, indent=2)
        print(f"\nResults saved to {args.output_json}")


def evaluate_hotpotqa(model, tok, cfg_dict, autocast_ctx, args):
    """Evaluate on HotpotQA distractor validation split. Single canonical answer per
    question (no aliases — unlike TriviaQA). Context = 10 paragraphs (2 gold + 8
    distractors), gold-first reordered via supporting_facts, head-capped at
    (n_context - QA_SUFFIX_TOKEN_RESERVE) tokens to match training-data preparation
    (see data.py:hotpotqa v3)."""
    quiet = args.quiet
    device = args.device
    n_context = model.config.n_context

    if not quiet:
        print("Loading HotpotQA distractor validation split...")
    rows, skipped = load_qa_eval_rows("hotpotqa", tok, n_context, args.data_dir,
                                      limit=args.limit, shuffle=args.shuffle)

    if getattr(args, "answerable_only", False):
        before = len(rows)
        rows = [r for r in rows if r.get("answer_in_context", True)]
        if not quiet:
            print(f"HotpotQA: kept {len(rows)}/{before} extractable rows (answer in truncated context)")

    if not quiet:
        print(f"HotpotQA distractor: evaluating {len(rows)} samples...")

    total_em = 0.0
    total_f1 = 0.0
    total_loss_all = 0.0
    total_loss_ans = 0.0
    n_loss = 0

    for row in tqdm(rows, desc="Evaluating HotpotQA", disable=quiet):
        res = generate_and_score(model, tok, row["ctx"], row["q"], row["answers"],
                                 n_context, device, autocast_ctx)
        total_em += res["em"]
        total_f1 += res["f1"]

        # Teacher-forced loss using the single canonical answer
        l_all, l_ans = _compute_qa_losses(model, tok, autocast_ctx, device, n_context,
                                           row["ctx"], row["q"], row["canonical"],
                                           label_smoothing=args.label_smoothing)
        if l_all is not None:
            total_loss_all += l_all
            total_loss_ans += l_ans
            n_loss += 1

        if args.verbose and (total_em + total_f1 == 0):
            tqdm.write(f"Q: {row['q']}")
            tqdm.write(f"Truth: {row['canonical']}")
            tqdm.write(f"Pred:  '{res['pred']}'")
            tqdm.write("-" * 20)

    scored = len(rows)
    final_em = (total_em / max(1, scored)) * 100
    final_f1 = (total_f1 / max(1, scored)) * 100

    print("\n" + "=" * 60)
    print("HotpotQA distractor Evaluation")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Architecture: L{cfg_dict.get('n_layer')}_H{cfg_dict.get('n_head')}_emb{cfg_dict.get('n_embd')}")
    print("-" * 60)
    print(f"  Scored: {scored} | Skipped (empty answer/context): {skipped}")
    if not getattr(args, "answerable_only", False):
        n_in_ctx = sum(1 for r in rows if r.get("answer_in_context", True))
        print(f"  Answer in truncated context: {n_in_ctx}/{scored} ({100*n_in_ctx/max(1,scored):.1f}%)")
    print(f"  Overall EM: {final_em:.2f}% | Overall F1: {final_f1:.2f}%")
    if n_loss > 0:
        ls_tag = f" [LS={args.label_smoothing}]" if args.label_smoothing > 0 else ""
        print(f"  Val Loss (all tokens){ls_tag}: {total_loss_all / n_loss:.4f} | "
              f"Val Loss (ans only){ls_tag}: {total_loss_ans / n_loss:.4f}  (n={n_loss})")
    print(f"[DONE] {args.checkpoint}")

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump({"em": final_em, "f1": final_f1, "scored": scored, "skipped": skipped}, f, indent=2)
        print(f"\nResults saved to {args.output_json}")


# ══════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════

def time_forward(model, tok, cfg_dict, autocast_ctx, args):
    """Forward-only inference timing at fixed batch/seq for the paper's inference cost table.
    Times model(idx) with targets=None (logits up to lm_head, no loss) — the real inference
    forward, which retains no activations (unlike the training-Fwd numbers). Uses real evaluation
    tokens; forward latency is data-independent, so this is the same time as any input of the same
    shape, measured on the actual eval set via the robust load_model already applied in main()."""
    import time as _t
    device = args.device
    n_context = model.config.n_context
    B = args.time_batch

    # One real (B, n_context) batch from the eval set (QA datasets fall back to wikitext-103 text).
    lm_datasets = {"wikitext-103", "wikitext-2", "tinyshakespeare", "openwebtext"}
    ds_name = args.dataset if args.dataset in lm_datasets else "wikitext-103"
    tokens = tok.encode(_load_val_text(ds_name, args))
    need = B * n_context
    if len(tokens) < need:                       # tile if the val set is short
        tokens = tokens * (need // len(tokens) + 1)
    idx = torch.tensor(tokens[:need], dtype=torch.long, device=device).view(B, n_context)

    if args.compile and hasattr(torch, "compile"):
        torch.set_float32_matmul_precision("high")
        model = torch.compile(model)

    on_cuda = device == "cuda"
    with torch.no_grad():
        for _ in range(args.time_warmup):        # warmup (triggers JIT compile on first call)
            with autocast_ctx:
                model(idx)
        if on_cuda:
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(args.time_iters):
                with autocast_ctx:
                    model(idx)
            e1.record()
            torch.cuda.synchronize()
            ms = e0.elapsed_time(e1) / args.time_iters
        else:
            t0 = _t.perf_counter()
            for _ in range(args.time_iters):
                with autocast_ctx:
                    model(idx)
            ms = (_t.perf_counter() - t0) / args.time_iters * 1e3

    skip = cfg_dict.get("max_router_skip", 0) or 0
    tag = f"gated (skip={skip})" if skip > 0 else "vanilla"
    print("=" * 64)
    print(f"[FORWARD TIMING] {tag} | L{model.config.n_layer} D{model.config.n_embd} | "
          f"B={B} T={n_context} | compile={args.compile}")
    print(f"  Forward: {ms:.1f} ms/pass | {1000.0 / ms:.2f} it/s | "
          f"{B * n_context / (ms / 1000.0) / 1e3:.1f}k tok/s")
    print("=" * 64)
    return ms


def main():
    parser = argparse.ArgumentParser(description="Generalized Evaluation Tool for Transformer Graph")
    parser.add_argument("checkpoint", type=str, help="Path to checkpoint file or directory")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Dataset to evaluate on (auto-detected from checkpoint if not specified). "
                             "Options: wikitext-103, wikitext-2, tinyshakespeare, openwebtext, squad, squad1, triviaqa, hotpotqa")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--data-dir", type=str, default=os.environ.get("DATA_DIR", "data"))
    parser.add_argument("--out-dir", type=str, default=os.environ.get("OUTPUT_DIR", os.environ.get("OUT_DIR", "checkpoints")))
    parser.add_argument("--limit", type=int, default=None, help="Limit number of evaluation samples/chunks")
    parser.add_argument("--no-shuffle", dest="shuffle", action="store_false", default=True,
                        help="Diagnostic: take the first --limit rows in raw dataset order "
                             "(no seed-42 shuffle), to reproduce pre-shuffle-fix numbers")
    parser.add_argument("--answerable-only", dest="answerable_only", action="store_true", default=False,
                        help="Score only rows where an answer alias appears as a substring of the "
                             "truncated context (removes parametric-recall noise floor). "
                             "Reported as 'extractable subset'. Use --limit on the full pool before "
                             "filtering, e.g. --limit 3000 --answerable-only.")
    parser.add_argument("--label-smoothing", dest="label_smoothing", type=float, default=0.0,
                        help="Label smoothing for QA loss (pass 0.1 to match TB val/loss). Default 0.0.")
    parser.add_argument("--n-context", dest="n_context", type=int, default=None, help="Override context length (default: use checkpoint's)")
    parser.add_argument("--output-json", type=str, default=None, help="Path to save SQuAD predictions JSON")
    parser.add_argument("--quiet", "-q", action="store_true", help="Suppress all output except the final metrics block")
    parser.add_argument("--verbose", action="store_true",
                        help="Also print the checkpoint config and sample predictions")
    # Forward-timing mode (paper inference cost table): time a forward-only pass instead of evaluating.
    parser.add_argument("--time-forward", action="store_true",
                        help="Time a forward-only inference pass (eval + no_grad, up to lm_head, no "
                             "loss) at fixed batch/seq and print ms/pass + throughput, then exit. "
                             "Reads config from the checkpoint; uses real eval tokens.")
    parser.add_argument("--time-batch", type=int, default=64, help="--time-forward batch size")
    parser.add_argument("--time-iters", type=int, default=30, help="--time-forward timed passes")
    parser.add_argument("--time-warmup", type=int, default=10, help="--time-forward warmup passes")
    parser.add_argument("--compile", action="store_true", help="torch.compile the model for --time-forward (matches the §5.6 training-table methodology)")
    args = parser.parse_args()

    if args.quiet:
        import datasets as _ds
        _ds.logging.set_verbosity_error()
        _ds.disable_progress_bar()
    if not args.verbose:
        # the hub's unauthenticated-request warning, on every run without HF_TOKEN
        import huggingface_hub as _hf
        _hf.logging.set_verbosity_error()

    # Resolve checkpoint path
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        fallback_path = Path(args.out_dir) / args.checkpoint
        if fallback_path.exists():
            checkpoint_path = fallback_path
        else:
            print(f"[SKIP] Checkpoint not found: {args.checkpoint}")
            sys.exit(0)

    if checkpoint_path.is_dir():
        found = False
        for candidate in ["best.pt", "best_loss.pt", "latest.pt", "ckpt.pt", "model.pt"]:
            if (checkpoint_path / candidate).exists():
                checkpoint_path = checkpoint_path / candidate
                found = True
                break
        if not found:
            print(f"[SKIP] No checkpoint file found in folder: {checkpoint_path}")
            sys.exit(0)

    # Load model
    model, tok, cfg_dict, autocast_ctx = load_model(checkpoint_path, args.device, args.n_context,
                                                     quiet=args.quiet, verbose=args.verbose)

    # Auto-detect dataset from checkpoint name first (reliable — train.py encodes
    # the dataset in the run name), then fall back to stored config field.
    if args.dataset is None:
        ckpt_name = Path(args.checkpoint).name
        if ckpt_name.startswith("squad1"):
            args.dataset = "squad1"
        elif ckpt_name.startswith("squad"):
            args.dataset = "squad"
        elif ckpt_name.startswith("wikitext-103"):
            args.dataset = "wikitext-103"
        elif ckpt_name.startswith("wikitext-2"):
            args.dataset = "wikitext-2"
        elif ckpt_name.startswith("tinyshakespeare"):
            args.dataset = "tinyshakespeare"
        elif ckpt_name.startswith("openwebtext"):
            args.dataset = "openwebtext"
        elif ckpt_name.startswith("triviaqa"):
            args.dataset = "triviaqa"
        elif ckpt_name.startswith("hotpotqa"):
            args.dataset = "hotpotqa"
        else:
            args.dataset = cfg_dict.get("dataset", "wikitext-103")
        if not args.quiet:
            print(f"\nDataset from the checkpoint: {args.dataset}")

    # Forward-timing mode: time and exit before any dataset evaluation.
    if args.time_forward:
        time_forward(model, tok, cfg_dict, autocast_ctx, args)
        return

    # Route to the appropriate evaluation function
    lm_datasets = {"wikitext-103", "wikitext-2", "tinyshakespeare", "openwebtext"}

    if args.dataset in lm_datasets:
        evaluate_lm(model, tok, cfg_dict, autocast_ctx, args)
    elif args.dataset in ("squad", "squad1"):
        evaluate_squad(model, tok, cfg_dict, autocast_ctx, args)
    elif args.dataset == "triviaqa":
        evaluate_triviaqa(model, tok, cfg_dict, autocast_ctx, args)
    elif args.dataset == "hotpotqa":
        evaluate_hotpotqa(model, tok, cfg_dict, autocast_ctx, args)
    else:
        print(f"Error: Unknown dataset '{args.dataset}'. Supported: {lm_datasets | {'squad', 'squad1', 'triviaqa', 'hotpotqa'}}")
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import sys
        print(f"[ERROR] {' '.join(sys.argv[1:])}: {e}")
        sys.exit(0)
