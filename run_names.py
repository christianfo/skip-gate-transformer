"""Single source of truth for run / checkpoint directory names.

`train.py` derives every run's output directory from its config. Anything that
needs to *locate* a run afterwards — `evaluate.py`, the scripts in `tools/`, and
`Notebooks/colab_paper_runbook.ipynb` — has to predict the same name. Keeping
the derivation in one module means a naming change lands everywhere at once
instead of silently breaking the callers that re-implemented it.

Stdlib-only by design, so a notebook can import it without pulling in torch.

Two entry points:

    pretrain_run_name(...)   name for a from-scratch run
    finetune_run_name(...)   name for a fine-tune, derived from its origin's name

plus `run_name_from_args(args)`, the adapter `train.py` uses to call them with an
argparse namespace.
"""

import re

# Context window that is *omitted* from run names, so names match the
# pre-`_ctx` checkpoints that predate the segment.
DEFAULT_N_CONTEXT = 512
DEFAULT_SEED = 1337  # cli.py's --seed default; a run at any other seed carries _seed{N}


def default_skip_window(n_layer):
    """Canonical skip window S_w = floor(2L/3) (paper §3.3).

    Feeds the `_skip{N}` name segment, so it lives here alongside the naming
    rules: L32 -> 21, L64 -> 42, L96 -> 64.
    """
    return (2 * n_layer) // 3


def pretrain_run_name(
    *,
    dataset,
    n_layer,
    n_head,
    n_embd,
    max_steps,
    n_context=DEFAULT_N_CONTEXT,
    max_router_skip=0,
    gate_type="scalar",
    cross_attn_dim=32,
    shock_init=0.0,
    router_lr_multiplier=1.0,
    skip_pattern="contiguous",
    learnable_residual=False,
    init_residual_scale=1.0,
    residual_curriculum_steps=0,
    no_residual=False,
    reach_limited_embedding=False,
    no_embedding_source=False,
    fused_layer_kernel=True,
    seed=DEFAULT_SEED,
):
    """Directory name for a from-scratch training run.

    n_context is structural (it sets the position-embedding shape, the attention
    budget, and the effective QA context coverage), so it belongs in the name:
    runs at different context windows must land in different directories rather
    than silently colliding via smart-resume. DEFAULT_N_CONTEXT is left out so
    names stay compatible with checkpoints written before the segment existed.
    """
    ctx_seg = "" if n_context == DEFAULT_N_CONTEXT else f"_ctx{n_context}"
    name = f"{dataset}_gpt_L{n_layer}_H{n_head}_emb{n_embd}{ctx_seg}_steps{max_steps}"

    if max_router_skip > 0:
        name += f"_skip{max_router_skip}"
        if gate_type == "cross_attn":
            name += f"-xattn{cross_attn_dim}"
        elif gate_type == "vector":
            # A per-dimension gate is a different model from a scalar one, and
            # nothing else in the name distinguishes them. Scalar — every
            # canonical run — stays unmarked, so existing names do not move.
            name += "-vec"
        if shock_init > 0.0:
            name += f"-shock{shock_init}"
        if router_lr_multiplier != 1.0:
            name += f"-rlr{router_lr_multiplier}"
        if skip_pattern != "contiguous":
            name += f"_{skip_pattern}"
        if reach_limited_embedding:
            # The embedding limited to the pattern's reach is a different model
            # from one where it reaches every layer. Unlimited — every run to
            # date — stays unmarked, so existing names do not move. rlemb =
            # reach-limited embedding, abbreviated the way lres and nores are.
            name += "_rlemb"
        if no_embedding_source:
            # No embedding source at all: the ablation control. Distinct from
            # the retired "noeg" runs, which are held historical checkpoints.
            name += "_noemb"
    if learnable_residual:
        name += f"_lres{init_residual_scale}" if init_residual_scale != 1.0 else "_lres"
        # The multiplier boosts the residual scalars too — they sit in the same
        # optimizer group as the gates (train.py's routing_terms) — so a run with a
        # learnable residual but no skip gates still needs it recorded; the skip
        # branch above did not run to carry it.
        if max_router_skip == 0 and router_lr_multiplier != 1.0:
            name += f"-rlr{router_lr_multiplier}"
        if residual_curriculum_steps > 0:
            name += f"_cur{residual_curriculum_steps}"
    if no_residual:
        name += "_nores"
    if not fused_layer_kernel:
        name += "_noflk"
    if seed != DEFAULT_SEED:
        # A different seed is a different run of the same configuration; without
        # the token it would land in the canonical directory and smart-resume
        # would silently continue that run instead. The default stays unmarked.
        name += f"_seed{seed}"
    return name


def finetune_run_name(
    origin_run_name,
    *,
    dataset,
    max_steps,
    n_context=DEFAULT_N_CONTEXT,
    router_lr_multiplier=1.0,
):
    """Directory name for a fine-tune of `origin_run_name`.

    The architecture segment is inherited verbatim from the origin (structural
    config is loaded from the checkpoint and overrides the CLI), while the
    training-time knobs below are re-applied from the fine-tune's own arguments.
    Chained fine-tunes keep the *original* pretrain corpus as the origin rather
    than nesting `_from_` segments. A `_seed{N}` token is inherited verbatim: it
    identifies the trunk, and the fine-tune is expected to use the same seed.
    """
    if "_from_" in origin_run_name:
        params_full, origin = origin_run_name.split("_from_")[:2]
        split = params_full.find("_gpt_")
        params = params_full[split:] if split != -1 else params_full
        name = f"{dataset}{params}_from_{origin}"
    else:
        split = origin_run_name.find("_gpt_")
        if split != -1:
            name = f"{dataset}{origin_run_name[split:]}_from_{origin_run_name[:split]}"
        else:
            # Origin does not follow the convention — keep it whole so the name
            # still points back at something identifiable. It then goes through
            # the same normalization below (most steps are no-ops on it, but the
            # rlr and step-count rules still apply).
            name = f"{dataset}_from_{origin_run_name}"

    # Structural normalization: n_context. An inherited name may predate the
    # `_ctx{N}` segment, or the fine-tune may be expanding context via WPE
    # interpolation. Strip whatever was inherited and re-insert from the current
    # value, right after `_emb{D}`; DEFAULT_N_CONTEXT stays omitted.
    name = re.sub(r"_ctx\d+(?=_steps)", "", name)
    if n_context != DEFAULT_N_CONTEXT:
        name = re.sub(r"(_emb\d+)", rf"\1_ctx{n_context}", name, count=1)

    # Recipe-knob normalization: router_lr_multiplier is purely a training-time
    # knob and is deliberately not inherited from the checkpoint (see
    # load_config_from_checkpoint in train.py). The inherited name carries the
    # pretrain's `-rlr{...}`, which would misreport the fine-tune's multiplier —
    # strip it and re-append from the current value, following the pretrain
    # ordering: after `-shock{...}` if present, else after `_skip{N}`.
    name = re.sub(r"-rlr[\d.]+", "", name)
    if router_lr_multiplier != 1.0:
        seg = f"-rlr{router_lr_multiplier}"
        if "-shock" in name:
            name = re.sub(r"(-shock[\d.]+)", rf"\1{seg}", name, count=1)
        elif "_skip" in name:
            name = re.sub(
                r"(_skip\d+(?:-rank\d+-\w+|-xattn\d+)?)", rf"\1{seg}", name, count=1
            )
        elif "_lres" in name:
            name = re.sub(r"(_lres[\d.]*)", rf"\1{seg}", name, count=1)
        # Otherwise the model has neither skip gates nor a learnable residual, so
        # the multiplier has nothing to act on — train.py falls back to a single
        # param group — and it is not recorded. Appending it here would place it
        # after the origin, outside the params segment, and would split two runs
        # that are in fact identical into separate directories.

    # The step count reflects this run, not the origin's.
    if "_steps" in name:
        name = re.sub(r"_steps\d+", f"_steps{max_steps}", name)
    return name


def run_name_from_args(args, origin_run_name=None):
    """Adapter for `train.py`'s argparse namespace.

    With `origin_run_name`, produces the fine-tune name derived from it;
    without, the from-scratch name for `args`.
    """
    if origin_run_name is not None:
        return finetune_run_name(
            origin_run_name,
            dataset=args.dataset,
            max_steps=args.max_steps,
            n_context=args.n_context,
            router_lr_multiplier=args.router_lr_multiplier,
        )
    return pretrain_run_name(
        dataset=args.dataset,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        max_steps=args.max_steps,
        n_context=args.n_context,
        max_router_skip=args.max_router_skip,
        gate_type=args.gate_type,
        cross_attn_dim=args.cross_attn_dim,
        shock_init=args.shock_init,
        router_lr_multiplier=args.router_lr_multiplier,
        skip_pattern=args.skip_pattern,
        learnable_residual=args.learnable_residual,
        init_residual_scale=args.init_residual_scale,
        residual_curriculum_steps=args.residual_curriculum_steps,
        no_residual=args.no_residual,
        reach_limited_embedding=getattr(args, "reach_limited_embedding", False),
        no_embedding_source=getattr(args, "no_embedding_source", False),
        fused_layer_kernel=args.fused_layer_kernel,
        seed=getattr(args, "seed", DEFAULT_SEED),
    )
