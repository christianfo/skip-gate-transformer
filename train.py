import argparse
import json
import os
from pathlib import Path

# Suppress noisy TensorFlow registration messages and factory conflicts
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import math
import re
import string
import time
import torch
import torch._dynamo
import torch._inductor.config
torch._dynamo.config.recompile_limit = 4
torch._dynamo.config.cache_size_limit = 4
# Prevent Triton shared memory OOM on deep residual fusions
torch._inductor.config.max_fusion_size = 32
torch._inductor.config.fallback_random = True

from torch.optim import AdamW

from checkpoint_compat import check_config, load_weights
from torch.optim.lr_scheduler import LambdaLR
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm
from contextlib import nullcontext

# Canonical context length. Runs at this length omit the _ctx{N} run-name segment
# (keeps names aligned with the large body of pre-_ctx checkpoints, all at 512);
# non-default contexts still get an explicit _ctx{N} segment to avoid collisions.
# The argparse default and the omit threshold MUST stay equal — hence one constant.
from cli import get_args
from run_names import (
    DEFAULT_N_CONTEXT,
    run_name_from_args,
)

try:
    from tensorboardX import SummaryWriter
except ImportError:
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        # Final fallback: No-op writer to prevent training crash
        class SummaryWriter:
            def __init__(self, *args, **kwargs): pass
            def add_scalar(self, *args, **kwargs): pass
            def flush(self): pass
            def close(self): pass

from tokenizer import TiktokenTokenizer, TokenizerConfig
from data import create_dataloaders, load_dataset_text
from model import TransformerConfig, GPT
from eval_qa import generate_and_score, load_qa_eval_rows


# --verbose turns the bookkeeping lines back on. Everything a reader needs to follow a run
# (the recipe echo, checkpoint events, eval lines, warnings) prints regardless.
VERBOSE = False


def vprint(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)


def seed_everything(seed):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def estimate_loss(model: GPT, loader, device, tokenizer=None, metrics_rows=None,
                  autocast_ctx=None, pbar=None, label_smoothing=0.0):
    model.eval()
    # Use the uncompiled model for eval to avoid CUDAGraph memory-checkpoint conflicts
    # (the graph is recorded in train mode; replaying in eval mode with different memory
    # layout triggers "Expected curr_block->next == nullptr" in cudagraph_trees).
    eval_model = model._orig_mod if hasattr(model, "_orig_mod") else model

    # --- Validation loss over the full tokenized val set ---
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            _, loss = eval_model(x, y, label_smoothing=label_smoothing)
            total += loss.item()
            n += 1
    metrics = {"loss": total / max(1, n)}

    # --- EM/F1 over a fixed QA eval subset, via the shared scorer ---
    # generate_and_score() is the exact path evaluate.py uses, on the same rows
    # (load_qa_eval_rows, seed 42), so the in-training TB metric and the canonical eval
    # number cannot drift apart — the bug this unification was built to kill.
    if metrics_rows:
        n_context = eval_model.config.n_context
        ac = autocast_ctx if autocast_ctx is not None else nullcontext()
        agg = {"em": 0.0, "f1": 0.0, "ans_em": 0.0, "ans_f1": 0.0, "n_ans": 0,
               "unans_em": 0.0, "unans_f1": 0.0, "n_unans": 0}
        samples = []
        for row in metrics_rows:
            res = generate_and_score(eval_model, tokenizer, row["ctx"], row["q"],
                                     row["answers"], n_context, device, ac)
            agg["em"] += res["em"]
            agg["f1"] += res["f1"]
            if row["is_answerable"]:
                agg["ans_em"] += res["em"]; agg["ans_f1"] += res["f1"]; agg["n_ans"] += 1
            else:
                agg["unans_em"] += res["em"]; agg["unans_f1"] += res["f1"]; agg["n_unans"] += 1
            if len(samples) < 6:
                samples.append({"q": row["q"][-400:], "target": row["canonical"].lower(),
                                "pred": res["pred"].lower()})

        k = max(1, len(metrics_rows))
        metrics["em"] = agg["em"] / k
        metrics["f1"] = agg["f1"] / k
        metrics["samples"] = samples
        if agg["n_ans"] > 0:
            metrics["ans_em"] = agg["ans_em"] / agg["n_ans"]
            metrics["ans_f1"] = agg["ans_f1"] / agg["n_ans"]
        if agg["n_unans"] > 0:
            metrics["unans_em"] = agg["unans_em"] / agg["n_unans"]
            metrics["unans_f1"] = agg["unans_f1"] / agg["n_unans"]

    model.train()
    return metrics


def load_config_from_checkpoint(args):
    """Peeks into the checkpoint and synchronizes args with saved config.
    Strictly resolves the path: either a direct path or a folder/file in out_dir.
    Raises FileNotFoundError if the checkpoint cannot be resolved.
    """
    ckpt_source = getattr(args, "finetune_from", None) or args.checkpoint
    if not ckpt_source:
        return None

    # 1. Resolve Path: Check direct path, then check relative to out_dir
    p = Path(ckpt_source)
    load_path = None

    if p.exists():
        load_path = p / "latest.pt" if p.is_dir() else p
    else:
        alt_p = Path(args.out_dir) / ckpt_source
        if alt_p.exists():
            load_path = alt_p / "latest.pt" if alt_p.is_dir() else alt_p

    if not load_path or not load_path.exists():
        raise FileNotFoundError(f"CRITICAL ERROR: Checkpoint '{ckpt_source}' not found. "
                                f"Please provide a full path or a valid folder name within '{args.out_dir}'.")
    
    vprint(f"Reading the config of {load_path}")
    # Load metadata only (CPU)
    ckpt = torch.load(load_path, map_location="cpu")
    if "config" in ckpt:
        saved_config = ckpt["config"]

        # Migrate legacy field name: pre-rename checkpoints used `block_size` instead of `n_context`.
        check_config(saved_config, source=str(load_path))

        if "block_size" in saved_config and "n_context" not in saved_config:
            saved_config["n_context"] = saved_config.pop("block_size")

        # Parameters to inherit
        # Structural (Locked): Overrides CLI
        structural = ["n_layer", "n_head", "n_embd", "n_context", "max_router_skip", "gate_type", "skip_pattern", "no_residual",
                      "reach_limited_embedding", "no_embedding_source"]  # set which targets own an embedding gate, so gate-vector shapes
        # Recipe (Default inheritance): Overwrites CLI defaults, but respects explicit CLI values.
        # NOTE: any field listed here MUST also be persisted by train.py at every checkpoint
        # save site (search this file for `model.config_dict()`). Fields living on TransformerConfig
        # ride along via asdict() for free; pure-CLI fields must be added explicitly to each
        # save-config dict, or inheritance will silently no-op.
        #
        # router_lr_multiplier is intentionally NOT in this list. Empirical finding 2026-05-30:
        # at every tested fine-tune LR (1e-5, 5e-5, 1e-4) the gate boost has no measurable F1
        # effect on either SQuAD or TriviaQA — gates' value is realised at pretrain time and
        # transfers cleanly via the saved weights. The default fine-tune behaviour is therefore
        # frozen routing (mult=1). The value IS still persisted by train.py for forensics, but
        # not auto-inherited — pretrain runs must pass --gates-lr-multiplier explicitly (already
        # standard practice). Re-add to this list if a future regime is found where the boost
        # demonstrably helps fine-tune F1.
        recipe = ["shock_init", "learnable_residual", "init_residual_scale"]

        # We define defaults to detect if the user explicitly provided a flag
        defaults = {
            "n_layer": 12, "n_head": 12, "n_embd": 768, "n_context": 256,
            "max_router_skip": 0, "gate_type": "scalar", "skip_pattern": "contiguous",
            "shock_init": 0.0, "learnable_residual": False,
            "init_residual_scale": 1.0,
        }

        for k in structural + recipe:
            if k in saved_config:
                curr_val = getattr(args, k)
                new_val = saved_config[k]

                if k in structural:
                    if k == "n_context" and curr_val > new_val:
                        # Allow expanding n_context (context expansion)
                        print(f"INFO: Expanding n_context from checkpoint {new_val} to CLI {curr_val}.")
                        continue
                    if curr_val != new_val and curr_val != defaults.get(k):
                        print(f"WARNING: Structural mismatch for {k}. Checkpoint has {new_val}, but command-line had {curr_val}. OVERRIDING to match checkpoint.")
                    setattr(args, k, new_val)
                else:
                    # Recipe: If user left it at default, take the checkpoint value
                    if curr_val == defaults.get(k):
                        setattr(args, k, new_val)

    else:
        print("WARNING: Checkpoint has no 'config' metadata. Structural auto-loading disabled.")
        
    return load_path


def main():
    args = get_args()
    global VERBOSE
    VERBOSE = args.verbose
    # 1. Early Checkpoint Resolution & Config Auto-Loading
    load_path = load_config_from_checkpoint(args)

    # Run identification banner — printed before any other output
    _gated = f"gated (skip={args.max_router_skip})" if args.max_router_skip > 0 else "vanilla"
    _task  = "fine-tuning" if getattr(args, "finetune_from", None) else "pre-training"
    print(f"\n{'='*72}")
    print(f"  {_task} | {args.dataset} | L{args.n_layer} H{args.n_head} D{args.n_embd} | Steps {args.max_steps} | {_gated}")
    _recipe = (f"  lr {args.lr:g} | batch {args.batch_size}x{args.grad_accum_steps} | ctx {args.n_context} "
               f"| seed {args.seed} | label smoothing {args.label_smoothing:g}")
    if args.max_router_skip > 0:
        _recipe += (f" | shock-init {args.shock_init:g} | gates lr x{args.router_lr_multiplier:g}"
                    + (f" | residual init {args.init_residual_scale:g}" if args.learnable_residual else " | fixed residual"))
    print(_recipe)
    print(f"{'='*72}\n")
    
    if load_path:
        ckpt = torch.load(load_path, map_location="cpu")
        if "config" in ckpt:
            saved_config = ckpt["config"]
            recipe = ["shock_init", "learnable_residual", "init_residual_scale"]
            defaults = {
                "shock_init": 0.0, "learnable_residual": False,
                "init_residual_scale": 1.0,
            }
            for k in recipe:
                if k in saved_config:
                    curr_val = getattr(args, k)
                    new_val = saved_config[k]
                    if curr_val != new_val and curr_val != defaults.get(k):
                        print(f"INFO: Explicit CLI override for {k}: using {curr_val} instead of checkpoint's {new_val}.")

            # Track previous run context for lineage naming
            args.saved_dataset = saved_config.get("dataset", "unknown")
            args.saved_run_name = saved_config.get("run_name", "base_model")
        else:
            print("WARNING: Checkpoint has no 'config' metadata. Auto-loading disabled.")
            args.saved_dataset = None
            args.saved_run_name = None
    else:
        args.saved_dataset = None
        args.saved_run_name = None

    seed_everything(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    vprint(f"Using device: {device}")

    # Tokenizer (tiktoken GPT-2 BPE). No BOS/EOS by default for simplicity.
    tok = TiktokenTokenizer(name="gpt2")

    # Data
    text = load_dataset_text(args.dataset, args.data_path, args.data_dir, max_chars=args.max_chars,
                              tokenizer=tok, n_context=args.n_context)
    train_loader, val_loader = create_dataloaders(
        text=text,
        tokenizer=tok,
        n_context=args.n_context,
        batch_size=args.batch_size,
        val_fraction=0.01,
        num_workers=2,
        mask_unanswerable=args.mask_unanswerable,
    )
    print(f"Data loading complete. Train batches: {len(train_loader)} | Val batches: {len(val_loader)}")

    # Resume / Output Directory Logic — auto-generate name from config.
    # Derivation lives in run_names.py so evaluate.py, tools/, and the Colab
    # runbook can predict this directory without re-implementing the rules.
    run_name = run_name_from_args(args)
    
    # Note: dataset name is used for fine-tuning detection
    current_dataset = args.dataset

    # Fixed QA eval subset for in-training EM/F1, scored through the same shared path as
    # evaluate.py (load_qa_eval_rows + generate_and_score) on the same seed-42 rows,
    # so the TB metric and the canonical eval number agree. Loaded once, reused every eval.
    # None for non-QA datasets (e.g. WikiText pretraining), where only val loss is reported.
    metrics_rows = None
    if current_dataset in ("triviaqa", "squad", "squad1", "hotpotqa"):
        metrics_rows, _ = load_qa_eval_rows(current_dataset, tok, args.n_context,
                                            args.data_dir, limit=args.eval_samples)
        if args.eval_answerable_only:
            metrics_rows = [r for r in metrics_rows if r.get("answer_in_context", True)]
        vprint(f"Loaded {len(metrics_rows)} fixed QA eval samples for in-training EM/F1"
              + (" (answerable-only)" if args.eval_answerable_only else "") + ".")

    # Resume / Fine-tune detection logic
    # -------------------------------------------------------------------------
    start_step = 0
    is_finetune = False
    
    # Track whether the checkpoint was found via smart resume (same run_name directory)
    is_smart_resume = False
    
    # Smart Resume: Prioritize existing run checkpoint over CLI --checkpoint
    ckpt_path = Path(args.out_dir) / run_name / "latest.pt"
    if ckpt_path.exists():
        if load_path and load_path != str(ckpt_path):
            print(f"Resuming from the run's own checkpoint {ckpt_path} rather than {load_path}")
        load_path = ckpt_path
        is_smart_resume = True
    elif load_path:
        # If user provided a specific path and no resume exists, use it
        pass
        
    if load_path:
        print(f"Loading checkpoint {load_path}")
        # Load weights into CPU first to handle config/is_finetune checks
        ckpt = torch.load(load_path, map_location="cpu")
        
        saved_config = ckpt.get("config", {})
        saved_dataset = saved_config.get("dataset")
        
        # If dataset is missing but config exists, it's likely an old pre-training run (unknown)
        if saved_dataset is None:
            saved_dataset = "unknown"
            
        # Smart resume from the same run_name directory is NEVER a fine-tune,
        # even if old checkpoints lack the 'dataset' field in their config.
        if is_smart_resume:
            is_finetune = False
        elif getattr(args, "finetune_from", None):
            is_finetune = True  # --from explicitly requests fine-tuning
        else:
            is_finetune = (saved_dataset != current_dataset)
        
        if is_finetune:
            print(f"Fine-tuning {saved_dataset} -> {current_dataset}: step and optimizer reset")
            start_step = 0
            
            # Auto-adjust hyper-parameters for fine-tuning stability
            # Now that the masking is fixed, we can use a higher LR for better extraction
            original_lr = args.lr
            args.lr = min(args.lr, 1e-4) 
            args.warmup_steps = max(args.warmup_steps, 1000)
            print(f"Fine-tuning detected: overriding LR {original_lr} -> {args.lr}, warmup_steps -> {args.warmup_steps}")
            
            # Derive run_name for the new fine-tuned model
            checkpoint_dir_name = Path(load_path).parent.name
            original_name = checkpoint_dir_name if (checkpoint_dir_name and checkpoint_dir_name != ".") else saved_config.get("run_name", "unknown_origin")
            
            # Same derivation as the pretrain path, in run_names.py: the
            # architecture segment is inherited from the origin, while n_context,
            # the gate LR multiplier, the embedding-gate flag, and the step count
            # are re-applied from this run's own arguments.
            run_name = run_name_from_args(args, origin_run_name=original_name)
            
            # --- SMART RESUME: Check if we should RESUME instead of FINETUNE ---
            # If a latest.pt exists in the newly calculated run_name folder, that is our true resume point.
            final_ckpt_path = Path(args.out_dir) / run_name / "latest.pt"
            
            if final_ckpt_path.exists():
                if str(final_ckpt_path.resolve()) != str(Path(load_path).resolve()):
                    print(f"Fine-tune already under way at {final_ckpt_path}, resuming it")
                    load_path = final_ckpt_path
                    ckpt = torch.load(load_path, map_location="cpu") # Reload the actual resume checkpoint
                    saved_dataset = current_dataset # Force it to match so it doesn't trigger is_finetune
                    is_finetune = False
                    start_step = ckpt.get("step", 0)
        else:
            start_step = ckpt.get("step", 0)
            ckpt_parent = Path(load_path).parent
            if ckpt_parent.name and ckpt_parent.name != ".":
                run_name = ckpt_parent.name
                # If the checkpoint lives outside out_dir, write output back there
                try:
                    ckpt_parent.resolve().relative_to(Path(args.out_dir).resolve())
                except ValueError:
                    args.out_dir = str(ckpt_parent.parent)

    # Model Initialization
    # -------------------------------------------------------------------------
    cfg = TransformerConfig(
        vocab_size=tok.vocab_size,
        n_context=args.n_context,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
        max_router_skip=args.max_router_skip,
        gate_type=args.gate_type,
        learnable_residual=args.learnable_residual,
        no_residual=args.no_residual,
        reach_limited_embedding=args.reach_limited_embedding,
        no_embedding_source=args.no_embedding_source,
        shock_init=args.shock_init,
        init_residual_scale=args.init_residual_scale,
        skip_pattern=args.skip_pattern,
        cross_attn_dim=args.cross_attn_dim,
        fused_layer_kernel=args.fused_layer_kernel,
    )
    model = GPT(cfg, use_fused_ce=args.fused_ce).to(device)

    if args.profile_decomp:
        # Backward-decomposition diagnostic: freeze the skip-gate weights so gates.requires_grad
        # is False in the fused-skip backward → skip_dgate fires → the profiler's Bwd measures
        # dP-only skip cost. Must run BEFORE the optimizer param-group split and compile so the
        # frozen state is seen consistently. NOT a real training run (gates never update).
        n_frozen = 0
        for name, param in model.named_parameters():
            if "layer_gate_weights" in name:
                param.requires_grad_(False)
                n_frozen += 1
        print(f"[--profile-decomp] Froze {n_frozen} skip-gate weight tensors -> backward skips "
              f"d_gate (dP-only). Diagnostic run; gates will not train.")

    # Load weights if checkpoint exists
    if load_path:
        if "model" in ckpt:
            sd = ckpt["model"]
            # Remove _orig_mod. prefix if checkpoint was saved from a torch.compile'd model
            sd = {(k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v for k, v in sd.items()}
            # Context Expansion Logic: If current config n_context > checkpoint n_context, interpolate WPE.
            # Handle legacy `block_size` field name (pre-rename checkpoints, before commit
            # acd6663 renamed config.block_size → config.n_context). load_config_from_checkpoint
            # migrates it on its own local config copy, but `ckpt` here was reloaded fresh from
            # disk so we have to check both names.
            saved_cfg_for_wpe = ckpt.get("config", {}) or {}
            checkpoint_n_context = saved_cfg_for_wpe.get("n_context") or saved_cfg_for_wpe.get("block_size") or 0
            if checkpoint_n_context > 0 and cfg.n_context > checkpoint_n_context:
                print(f"Expanding the context window {checkpoint_n_context} -> {cfg.n_context} by interpolating the position embeddings")
                wpe_weight = sd["pos_emb.weight"] # [T_old, C]
                # F.interpolate expects (N, C, L)
                wpe_weight = wpe_weight.unsqueeze(0).transpose(1, 2) # [1, C, T_old]
                wpe_weight = torch.nn.functional.interpolate(
                    wpe_weight, size=(cfg.n_context,), mode='linear', align_corners=False
                )
                sd["pos_emb.weight"] = wpe_weight.transpose(1, 2).squeeze(0) # [T_new, C]

            load_weights(model, sd, check_config(ckpt.get("config", {}), warn=False),
                         source=str(load_path))
            print(f"Loaded {len(sd)} weight tensors")

    # Optimizer + Scheduler (Now uses overridden args.lr)
    # -------------------------------------------------------------------------
    # Skip gates are scalar parameters (init 0.0) that need a higher learning rate
    # than the trunk (attention, MLP, embeddings). At the trunk's lr=3e-4, a scalar
    # gate barely moves during training. The multiplier (e.g. 20x -> lr=6e-3) gives
    # gates enough sensitivity to grow from 0.0 to meaningful values within the
    # training window, while the trunk stays stable at the base learning rate.
    if args.router_lr_multiplier != 1.0:
        gate_params = []   # skip gate scalars — need higher lr
        base_params = []   # everything else (attention, MLP, embeddings, LayerNorm)
        for name, param in model.named_parameters():
            # Triton Operator: Identify all routing/skip parameters for boosted LR (20x-50x)
            # This group receives no weight decay and higher sensitivity to avoid "dying" skip paths at init.
            routing_terms = [
                "layer_gate_weights",
                "residual_scale", "skip_query", "skip_key", "skip_value", "skip_out",
                "skip_ln", "skip_emb_ln"
            ]
            if any(term in name for term in routing_terms):
                gate_params.append(param)
            else:
                base_params.append(param)
        if gate_params:
            # Two parameter groups: trunk at base lr, gates at boosted lr with no weight decay
            param_groups = [
                {"params": base_params},
                {"params": gate_params, "lr": args.lr * args.router_lr_multiplier, "weight_decay": 0.0}
            ]
            vprint(f"Applied router_lr_multiplier={args.router_lr_multiplier} and weight_decay=0.0 to {len(gate_params)} gate parameters.")
        else:
            param_groups = model.parameters()
    else:
        param_groups = model.parameters()

    optimizer = AdamW(param_groups, lr=args.lr, betas=tuple(args.betas), weight_decay=args.weight_decay)
    
    # Scheduler: Linear Warmup -> Cosine Decay
    # We use LambdaLR to control the factor applied to the base LR (and base LR * multiplier)
    def get_lr_factor(step):
        # 1) Linear warmup
        if step < args.warmup_steps:
            return float(step) / float(max(1, args.warmup_steps))
        # 2) Cosine decay
        progress = float(step - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda=get_lr_factor)

    # Prefer torch.GradScaler when available (supports device_type),
    # fallback to CUDA-only GradScaler in older torch; disable on CPU.
    if hasattr(torch, "GradScaler"):
        scaler = torch.GradScaler("cuda" if device == "cuda" else "cpu", enabled=(device == "cuda"))
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda")) if device == "cuda" else nullcontext()

    if load_path and not is_finetune and not args.reset_optimizer:
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and ckpt["scaler"] is not None and hasattr(scaler, 'load_state_dict'):
            scaler.load_state_dict(ckpt["scaler"])

    # FINALLY, initialize directories and logs after all branching logic is done
    out_dir = Path(args.out_dir) / run_name
    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = out_dir / "latest.pt"
    best_ckpt_path = out_dir / "best.pt"

    # Track best val loss across the run. Initialize from existing best.pt so resumed
    # runs don't overwrite a known-better checkpoint with a worse one.
    best_val_loss = float("inf")
    if best_ckpt_path.exists():
        try:
            _best_meta = torch.load(best_ckpt_path, map_location="cpu", weights_only=False)
            best_val_loss = float(_best_meta.get("val_loss", float("inf")))
            vprint(f"[best.pt] Found existing best.pt: val_loss={best_val_loss:.4f} @ step {_best_meta.get('step', '?')}")
            del _best_meta
        except Exception as e:
            print(f"[best.pt] Could not read existing best.pt ({e}). Will be overwritten on first improvement.")
    
    # TensorBoard: Put events directly in the run directory next to latest.pt
    log_dir = out_dir
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=str(log_dir))
    
    print(f"Run directory (checkpoints and TensorBoard events): {out_dir}")
    
    def flush_tb_to_disk():
        """Flush TensorBoard events and fsync to ensure Google Drive FUSE persists them."""
        writer.flush()
        import glob
        for f in glob.glob(str(log_dir / "events.out.tfevents.*")):
            try:
                # O_RDWR (not O_RDONLY) is required to trigger a FUSE filesystem flush:
                # fsync on a read-only fd is a no-op on Drive FUSE and doesn't commit
                # buffered writes. O_RDWR ensures the FUSE driver sees a writable owner
                # and flushes its write-back cache to Google Drive.
                fd = os.open(f, os.O_RDWR)
                os.fsync(fd)
                os.close(fd)
            except OSError:
                pass  # Best effort — file may be locked or read-only on some systems

    def fsync_checkpoint(path):
        """fsync the checkpoint file and its parent directory.
        The directory fsync ensures the os.replace rename is durable on FUSE mounts."""
        try:
            fd = os.open(str(path), os.O_RDONLY)
            os.fsync(fd)
            os.close(fd)
            fd = os.open(str(path.parent), os.O_RDONLY)
            os.fsync(fd)
            os.close(fd)
        except OSError:
            pass  # Best effort — file may be locked on Windows

    # Compile the model AFTER loading its state_dict to avoid _orig_mod. key mismatches
    if args.compile and hasattr(torch, "compile"):
        torch.set_float32_matmul_precision('high')
        model = torch.compile(model, mode=args.compile_mode)
        print(f"torch.compile(mode='{args.compile_mode}'): the first step compiles the graph, a few minutes.")

    if start_step > 0:
        print(f"  (resuming {'fine-tuning' if is_finetune else 'pre-training'} from step {start_step})\n")
    vprint("Model Config:")
    vprint(json.dumps(model.config_dict(), indent=2))

    # Train loop
    model.train()
    pbar = tqdm(range(start_step, args.max_steps), desc="train", initial=start_step, total=args.max_steps)
    step_iter = iter(train_loader)
    
    # Fast-forward dataloader if resuming
    if start_step > 0:
        vprint(f"Fast-forwarding the dataloader to step {start_step}")
        # We need to skip (start_step * grad_accum_steps) micro-batches
        total_micro_batches_to_skip = start_step * args.grad_accum_steps
        for _ in range(total_micro_batches_to_skip):
            try:
                next(step_iter)
            except StopIteration:
                step_iter = iter(train_loader)
                next(step_iter)
        vprint("Dataloader fast-forward done")
    
    first_step_done = False

    # Autocast context wrapper for compatibility across torch versions
    def get_autocast_ctx(dev: str):
        # On Blackwell/modern CUDA, bfloat16 is much more stable for deep models (L96)
        # than standard float16 because it has the same dynamic range as float32.
        if hasattr(torch, "autocast"):
            dtype = torch.bfloat16 if (dev == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
            return torch.autocast(device_type=("cuda" if dev == "cuda" else "cpu"), dtype=dtype, enabled=(dev == "cuda"))
        # Fallback for older torch versions
        return torch.cuda.amp.autocast(enabled=(dev == "cuda")) if dev == "cuda" else nullcontext()

    for step in pbar:
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        
        # Profiling setup
        ms_fetch_total = 0.0
        ms_trans_total = 0.0
        if args.profile:
            t_fwd_start = torch.cuda.Event(enable_timing=True)
            t_bwd_start = torch.cuda.Event(enable_timing=True)
            t_opt_start = torch.cuda.Event(enable_timing=True)
            t_opt_end = torch.cuda.Event(enable_timing=True)


        for _ in range(args.grad_accum_steps):
            if args.profile: t0 = time.perf_counter()
            try:
                x, y = next(step_iter)
            except StopIteration:
                step_iter = iter(train_loader)
                x, y = next(step_iter)
            if args.profile: 
                t1 = time.perf_counter()
                ms_fetch_total += (t1 - t0) * 1000

            if args.profile: t2 = time.perf_counter()
            x = x.to(device)
            y = y.to(device)
            if args.profile: 
                t3 = time.perf_counter()
                ms_trans_total += (t3 - t2) * 1000
                t_fwd_start.record()

            if args.compile:
                # Required for CUDAGraphs with skip-gate models: multiple gradient
                # paths through the same tensor (gradient addition nodes) cause
                # CUDAGraphs to overwrite inputs before all backward paths finish.
                # Must be called outside the autocast context, before each forward pass.
                torch.compiler.cudagraph_mark_step_begin()

            with get_autocast_ctx(device):
                if not first_step_done and args.compile:
                    vprint("Compiling the graph on the first step")
                    t_compile_start = time.time()
                    _, loss = model(x, y, label_smoothing=args.label_smoothing)
                else:
                    _, loss = model(x, y, label_smoothing=args.label_smoothing)
                
                loss = loss / args.grad_accum_steps
                
            if args.profile: t_bwd_start.record()
            
            # BFloat16 does not need scaling; only use scaler for FP16
            if scaler is not None and not torch.cuda.is_bf16_supported():
                scaler.scale(loss).backward()
            else:
                loss.backward()
            
            if not first_step_done and args.compile:
                torch.cuda.synchronize()
                t_compile_end = time.time()
                print(f"compiled in {t_compile_end - t_compile_start:.0f} s")
                first_step_done = True
            
            if args.profile: t_opt_start.record()
            
            accum_loss += loss.item()

        # Unscale gradients for clipping and optimization
        if scaler is not None and not torch.cuda.is_bf16_supported():
            scaler.unscale_(optimizer)
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        if scaler is not None and not torch.cuda.is_bf16_supported():
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        
        if args.profile: 
            t_opt_end.record()
            torch.cuda.synchronize()
            ms_fwd = t_fwd_start.elapsed_time(t_bwd_start)
            ms_bwd = t_bwd_start.elapsed_time(t_opt_start)
            ms_opt = t_opt_start.elapsed_time(t_opt_end)
            if step > 0 and step % 100 == 0:
                pbar.write(f"[Step {step+1} Profile] Loss: {accum_loss:.4f} | Fetch: {ms_fetch_total:.1f}ms | Trans: {ms_trans_total:.1f}ms | Fwd: {ms_fwd:.1f}ms | Bwd: {ms_bwd:.1f}ms | Opt: {ms_opt:.1f}ms")
                writer.add_scalar("Profile/Data_ms", ms_fetch_total + ms_trans_total, step)
                writer.add_scalar("Profile/Forward_ms", ms_fwd, step)
                writer.add_scalar("Profile/Backward_ms", ms_bwd, step)
                writer.add_scalar("Profile/Optimizer_ms", ms_opt, step)

        # Residual curriculum: linearly ramp residual scale from init value to 1.0
        if args.residual_curriculum_steps > 0 and args.learnable_residual and hasattr(model, 'residual_scale'):
            if step < args.residual_curriculum_steps:
                # Linear interpolation: init_residual_scale -> 1.0
                progress = step / args.residual_curriculum_steps
                target_scale = args.init_residual_scale + progress * (1.0 - args.init_residual_scale)
                # Convert to raw parameter value via inverse softplus
                raw_val = math.log(math.exp(target_scale) - 1.0)
                with torch.no_grad():
                    for scale_param in model.residual_scale:
                        scale_param.fill_(raw_val)

        pbar.set_postfix({"loss": f"{accum_loss:.4f}"})
        writer.add_scalar("Loss/train", accum_loss, step)
        lrs = scheduler.get_last_lr()
        writer.add_scalar("Params/LearningRate_Trunk", lrs[0], step)
        if len(lrs) > 1:
            writer.add_scalar("Params/LearningRate_Gates", lrs[1], step)
        

        if (step + 1) % 10 == 0:
            # get_skip_gate_stats() returns 1-based TB labels (L0=embedding, L1..Ln=layers).
            # Route to SkipGates/ or ResidualScale/ based on whether the name is a gate
            # (contains '_to_') or a residual scale (plain 'L{n}').
            raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model
            for gate_name, gate_val in raw_model.get_skip_gate_stats().items():
                prefix = "SkipGates" if "_to_" in gate_name else "ResidualScale"
                writer.add_scalar(f"{prefix}/{gate_name}", gate_val, step)

        if (step + 1) % args.eval_interval == 0 or (step + 1) == args.max_steps:
            t_eval_start = time.perf_counter()
            results = estimate_loss(model, val_loader, device, tokenizer=tok,
                                    metrics_rows=metrics_rows, autocast_ctx=get_autocast_ctx(device),
                                    pbar=pbar, label_smoothing=args.label_smoothing)
            t_eval_ms = (time.perf_counter() - t_eval_start) * 1000

            val_loss = results["loss"]
            pbar.write(f"step {step+1} val_loss {val_loss:.4f}")
            writer.add_scalar("Loss/val", val_loss, step + 1)

            if "em" in results:
                has_unans = current_dataset not in ("squad1", "triviaqa", "hotpotqa")
                if has_unans:
                    pbar.write(f"  [Metrics] Total EM: {results['em']*100:.1f}% | Ans EM: {results.get('ans_em', 0)*100:.1f}% | Unans EM: {results.get('unans_em', 0)*100:.1f}%")
                    pbar.write(f"            Total F1: {results['f1']*100:.1f}% | Ans F1: {results.get('ans_f1', 0)*100:.1f}% | Unans F1: {results.get('unans_f1', 0)*100:.1f}%")
                else:
                    pbar.write(f"  [Metrics] EM: {results['em']*100:.1f}% | F1: {results['f1']*100:.1f}%")

                writer.add_scalar("Metrics/EM", results["em"], step + 1)
                writer.add_scalar("Metrics/F1", results["f1"], step + 1)
                if has_unans:
                    writer.add_scalar("Metrics/EM_Answerable", results.get("ans_em", 0), step + 1)
                    writer.add_scalar("Metrics/EM_Unanswerable", results.get("unans_em", 0), step + 1)
                    writer.add_scalar("Metrics/F1_Answerable", results.get("ans_f1", 0), step + 1)
                    writer.add_scalar("Metrics/F1_Unanswerable", results.get("unans_f1", 0), step + 1)

                # Print sample predictions for qualitative review
                if VERBOSE and "samples" in results and results["samples"]:
                    pbar.write("\nEval samples")
                    ans_samples = [s for s in results["samples"] if s["target"].strip()]
                    unans_samples = [s for s in results["samples"] if not s["target"].strip()]
                    display_samples = ans_samples[:3] + (unans_samples[:3] if has_unans else [])
                    for i, s in enumerate(display_samples):
                        label = "ANSWERABLE" if s["target"].strip() else "UNANSWERABLE"
                        pbar.write(f"[{label}]")
                        pbar.write(f"Q: {s['q']}")
                        pbar.write(f"T: {s['target']}")
                        pbar.write(f"M: {s['pred']}")
                        pbar.write("-" * 20)

            # Save latest.pt atomically (full resume state: model + optimizer + scheduler)
            os.makedirs(ckpt_path.parent, exist_ok=True)
            tmp_path = ckpt_path.with_suffix(".pt.tmp")

            raw_model = model._orig_mod if hasattr(model, '_orig_mod') else model

            t_latest_start = time.perf_counter()
            torch.save(
                {
                    "model": raw_model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict() if hasattr(scaler, 'state_dict') else None,
                    "step": step + 1,
                    "config": {**model.config_dict(), "dataset": current_dataset, "run_name": run_name,
                               "batch_size": args.batch_size, "n_context": args.n_context,
                               "router_lr_multiplier": args.router_lr_multiplier},
                },
                tmp_path,
            )
            # Atomic move: if save was interrupted, latest.pt remains valid
            os.replace(tmp_path, ckpt_path)
            fsync_checkpoint(ckpt_path)
            t_latest_ms = (time.perf_counter() - t_latest_start) * 1000

            # Save best.pt only on val-loss improvement (model state_dict + metadata only,
            # no optimizer state — best.pt is the inference/publication artifact, not a
            # resume target).
            t_best_ms = 0.0
            improved = val_loss < best_val_loss + args.best_delta
            if improved:
                best_val_loss = min(val_loss, best_val_loss)
                best_tmp_path = best_ckpt_path.with_suffix(".pt.tmp")
                t_best_start = time.perf_counter()
                torch.save(
                    {
                        "model": raw_model.state_dict(),
                        "step": step + 1,
                        "val_loss": float(val_loss),
                        "config": {**model.config_dict(), "dataset": current_dataset, "run_name": run_name,
                                   "batch_size": args.batch_size, "n_context": args.n_context,
                                   "router_lr_multiplier": args.router_lr_multiplier},
                    },
                    best_tmp_path,
                )
                os.replace(best_tmp_path, best_ckpt_path)
                fsync_checkpoint(best_ckpt_path)
                t_best_ms = (time.perf_counter() - t_best_start) * 1000

            # Timing breakdown of the eval pause — helps decompose how much time goes
            # to estimate_loss (incl. EM/F1 generation) vs disk writes.
            best_str = (f"best.pt {t_best_ms:.0f}ms (NEW BEST val={val_loss:.4f})"
                        if improved else f"best.pt skipped (val={val_loss:.4f} >= best={best_val_loss:.4f})")
            if VERBOSE:
                pbar.write(f"  [Eval pause] estimate_loss {t_eval_ms:.0f}ms | latest.pt {t_latest_ms:.0f}ms | {best_str}")
            elif improved:
                pbar.write(f"  best.pt updated (val {val_loss:.4f})")

            # Flush TensorBoard to disk so Google Drive gets the latest data
            flush_tb_to_disk()

        # Explicitly flush more often for better monitoring - Blackwell/Drive optimization
        if (step + 1) % 20 == 0:
            flush_tb_to_disk()

    # If the training was already finished, we might still want to re-save 
    # the checkpoint to update metadata.
    if start_step >= args.max_steps:
        print(f"Training already finished at step {start_step}")
        # Re-save checkpoint atomically
        os.makedirs(ckpt_path.parent, exist_ok=True)
        tmp_path = ckpt_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict() if hasattr(scaler, 'state_dict') else None,
                "step": start_step,
                "config": {**model.config_dict(), "batch_size": args.batch_size, "n_context": args.n_context,
                           "router_lr_multiplier": args.router_lr_multiplier},
            },
            tmp_path,
        )
        os.replace(tmp_path, ckpt_path)
        fsync_checkpoint(ckpt_path)
        print(f"Re-saved checkpoint to {ckpt_path}")

    print("Training complete.")
    flush_tb_to_disk()  # final explicit flush before close
    writer.close()

if __name__ == "__main__":
    main()
