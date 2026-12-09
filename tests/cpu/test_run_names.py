"""Run-name derivation (`run_names.py`) — the single source of truth for run and
checkpoint directory names.

These names are load-bearing: `--from <name>` locates a pretrain checkpoint,
`evaluate.py <name>` locates a fine-tune, and every number in
`docs/eval_results.md` is filed under one. A silent change here orphans existing
checkpoints, so the canonical names below are pinned against that document.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from run_names import (  # noqa: E402
    DEFAULT_N_CONTEXT,
    finetune_run_name,
    pretrain_run_name,
    run_name_from_args,
)

# Canonical gate recipe (paper §3.2–§3.4).
GATED = dict(gate_type="scalar", shock_init=0.5, router_lr_multiplier=50.0,
             learnable_residual=True, init_residual_scale=0.5)
SKIP = {32: 21, 64: 42, 96: 64}          # S_w = floor(2L/3), §3.3


def wikitext(L, D, gated, **kw):
    cfg = dict(dataset="wikitext-103", n_layer=L, n_head=8, n_embd=D,
               max_steps=15000)
    if gated:
        cfg.update(max_router_skip=SKIP[L], **GATED)
    cfg.update(kw)
    return pretrain_run_name(**cfg)


# --------------------------------------------------------------------------
# Pretrain names, pinned to docs/eval_results.md
# --------------------------------------------------------------------------

@pytest.mark.parametrize("L,D,gated,expected", [
    (32, 512, False, "wikitext-103_gpt_L32_H8_emb512_steps15000"),
    (64, 512, False, "wikitext-103_gpt_L64_H8_emb512_steps15000"),
    (96, 768, False, "wikitext-103_gpt_L96_H8_emb768_steps15000"),
    (32, 512, True,
     "wikitext-103_gpt_L32_H8_emb512_steps15000_skip21-shock0.5-rlr50.0_lres0.5"),
    (64, 512, True,
     "wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5"),
    (96, 256, True,
     "wikitext-103_gpt_L96_H8_emb256_steps15000_skip64-shock0.5-rlr50.0_lres0.5"),
])
def test_canonical_pretrain_names(L, D, gated, expected):
    assert wikitext(L, D, gated) == expected


def test_openwebtext_pretrain_name():
    assert pretrain_run_name(dataset="openwebtext", n_layer=64, n_head=8,
                             n_embd=512, max_steps=15000,
                             max_router_skip=42, **GATED) == (
        "openwebtext_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5")


def test_vector_gates_get_their_own_name():
    """Regression: gate_type was invisible in the name, so a vector-gate run
    resolved to the scalar run's directory and would have resumed §5.2's L32 gated
    trunk instead of training."""
    scalar = wikitext(32, 512, True)
    vector = wikitext(32, 512, True, gate_type="vector")
    assert vector != scalar
    assert "_skip21-vec-shock0.5-rlr50.0_lres0.5" in vector


def test_scalar_gates_stay_unmarked():
    """Every canonical run is scalar; marking it would orphan the checkpoints."""
    assert "-vec" not in wikitext(64, 512, True)


def test_skip_pattern_segment():
    assert wikitext(96, 256, True, skip_pattern="hybrid") == (
        "wikitext-103_gpt_L96_H8_emb256_steps15000_skip64-shock0.5-rlr50.0_hybrid_lres0.5")


def test_vanilla_ignores_gate_knobs():
    """Gate segments must not appear when max_router_skip is 0, even if the gate
    knobs are set — otherwise a vanilla run would land in a gated directory."""
    assert pretrain_run_name(dataset="wikitext-103", n_layer=64, n_head=8,
                             n_embd=512, max_steps=15000,
                             max_router_skip=0, shock_init=0.5,
                             router_lr_multiplier=50.0) == (
        "wikitext-103_gpt_L64_H8_emb512_steps15000")


def test_nores_and_curriculum_segments():
    assert wikitext(96, 256, True, no_residual=True).endswith("_lres0.5_nores")
    assert "_cur500" in wikitext(96, 256, True, residual_curriculum_steps=500)


def test_reach_limited_embedding_segment():
    # The embedding limited to the pattern's reach is a different model. Unlimited
    # (every run to date) stays unmarked; the token sits with the other skip
    # knobs, before _lres, so fine-tune derivation inherits it verbatim.
    assert wikitext(64, 512, True, reach_limited_embedding=True) == (
        "wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_rlemb_lres0.5")
    assert "_rlemb" not in wikitext(64, 512, True)
    ft = finetune_run_name(
        wikitext(64, 512, True, reach_limited_embedding=True), dataset="squad1",
        max_steps=15000, n_context=DEFAULT_N_CONTEXT, router_lr_multiplier=50.0)
    assert ft == ("squad1_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0"
                  "_rlemb_lres0.5_from_wikitext-103")


def test_no_embedding_source_segment():
    # The ablation control without an embedding source is a different model;
    # the token sits with the other skip knobs so fine-tune names inherit it.
    assert wikitext(64, 512, True, no_embedding_source=True) == (
        "wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_noemb_lres0.5")
    assert "_noemb" not in wikitext(64, 512, True)
    ft = finetune_run_name(
        wikitext(64, 512, True, no_embedding_source=True), dataset="triviaqa",
        max_steps=15000, n_context=DEFAULT_N_CONTEXT, router_lr_multiplier=50.0)
    assert ft == ("triviaqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0"
                  "_noemb_lres0.5_from_wikitext-103")


def test_seed_segment():
    # A non-default seed is a different run; the default (1337) stays unmarked so
    # no canonical name moves. The token closes the params segment and a fine-tune
    # inherits it, so a seeded trunk's fine-tune cannot land in the canonical dir.
    assert wikitext(64, 512, True, seed=2) == (
        "wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_seed2")
    assert wikitext(64, 512, False, seed=2) == "wikitext-103_gpt_L64_H8_emb512_steps15000_seed2"
    assert "_seed" not in wikitext(64, 512, True, seed=1337)
    ft = finetune_run_name(
        wikitext(64, 512, True, seed=2), dataset="squad1",
        max_steps=15000, n_context=DEFAULT_N_CONTEXT, router_lr_multiplier=50.0)
    assert ft == ("squad1_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0"
                  "_lres0.5_seed2_from_wikitext-103")


def test_lres_bare_when_scale_is_one():
    """init_residual_scale == 1.0 is the identity, and is written bare."""
    assert wikitext(64, 512, True, init_residual_scale=1.0).endswith("_lres")


# --------------------------------------------------------------------------
# n_context segment
# --------------------------------------------------------------------------

def test_default_context_is_omitted():
    """DEFAULT_N_CONTEXT stays out of the name so it matches pre-_ctx checkpoints."""
    assert f"_ctx{DEFAULT_N_CONTEXT}" not in wikitext(64, 512, True)


def test_non_default_context_lands_after_emb():
    assert wikitext(64, 512, True, n_context=1024).startswith(
        "wikitext-103_gpt_L64_H8_emb512_ctx1024_steps15000")


# --------------------------------------------------------------------------
# Fine-tune names, pinned to docs/eval_results.md
# --------------------------------------------------------------------------

@pytest.mark.parametrize("L,gated,task,expected", [
    (64, False, "squad1", "squad1_gpt_L64_H8_emb512_steps15000_from_wikitext-103"),
    (64, True, "squad1",
     "squad1_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_from_wikitext-103"),
    (96, True, "triviaqa",
     "triviaqa_gpt_L96_H8_emb512_steps15000_skip64-shock0.5-rlr50.0_lres0.5_from_wikitext-103"),
    (64, True, "hotpotqa",
     "hotpotqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_from_wikitext-103"),
])
def test_canonical_finetune_names(L, gated, task, expected):
    got = finetune_run_name(wikitext(L, 512, gated), dataset=task, max_steps=15000,
                            router_lr_multiplier=50.0 if gated else 1.0)
    assert got == expected


def test_gate_lr_multiplier_is_not_inherited():
    """router_lr_multiplier is a training-time knob, deliberately not inherited
    (train.py load_config_from_checkpoint). A fine-tune at the default multiplier
    must drop the trunk's -rlr segment rather than misreport it."""
    trunk = wikitext(64, 512, True)             # carries -rlr50.0
    assert "-rlr50.0" in trunk
    got = finetune_run_name(trunk, dataset="triviaqa", max_steps=15000,
                            router_lr_multiplier=1.0)
    assert got == (
        "triviaqa_gpt_L64_H8_emb512_steps15000_skip42-shock0.5_lres0.5_from_wikitext-103")
    assert "-rlr" not in got


def test_finetune_rlr_reapplied_after_shock():
    """When re-applied, -rlr follows -shock, matching the pretrain ordering."""
    got = finetune_run_name(wikitext(64, 512, True), dataset="squad1",
                            max_steps=15000, router_lr_multiplier=10.0)
    assert "-shock0.5-rlr10.0_lres0.5" in got


def test_finetune_step_count_is_its_own():
    trunk = wikitext(64, 512, True)             # steps15000
    got = finetune_run_name(trunk, dataset="squad1", max_steps=3000)
    assert "_steps3000_" in got and "_steps15000" not in got


def test_finetune_context_override():
    """Expanding context at fine-tune time re-inserts _ctx after _emb."""
    got = finetune_run_name(wikitext(64, 512, True), dataset="triviaqa",
                            max_steps=15000, n_context=1024,
                            router_lr_multiplier=50.0)
    assert got == (
        "triviaqa_gpt_L64_H8_emb512_ctx1024_steps15000"
        "_skip42-shock0.5-rlr50.0_lres0.5_from_wikitext-103")


def test_finetune_strips_inherited_context():
    """A trunk trained at ctx=1024, fine-tuned back at the default, must not keep
    the inherited _ctx1024 segment."""
    trunk = wikitext(64, 512, True, n_context=1024)
    got = finetune_run_name(trunk, dataset="squad1", max_steps=15000,
                            n_context=DEFAULT_N_CONTEXT, router_lr_multiplier=50.0)
    assert "_ctx" not in got


def test_chained_finetune_keeps_original_origin():
    """Fine-tuning a fine-tune must not nest _from_ segments — the origin stays
    the pretrain corpus, so lineage reads from the name."""
    trunk = wikitext(64, 512, True)
    squad = finetune_run_name(trunk, dataset="squad1", max_steps=15000,
                              router_lr_multiplier=50.0)
    chained = finetune_run_name(squad, dataset="triviaqa", max_steps=15000,
                                router_lr_multiplier=50.0)
    assert chained.count("_from_") == 1
    assert chained.endswith("_from_wikitext-103")
    assert chained.startswith("triviaqa_gpt_")


def test_nonconforming_origin_still_normalized():
    """Regression: an origin without a _gpt_ segment used to skip normalization
    entirely, dropping the architecture suffixes that distinguish runs.

    The multiplier is absent here by the rule above -- such a name carries
    neither `_skip` nor `_lres`, so there is nothing for it to act on."""
    got = finetune_run_name("some_legacy_checkpoint", dataset="squad1",
                            max_steps=15000, router_lr_multiplier=50.0)
    assert got == "squad1_from_some_legacy_checkpoint"


# --------------------------------------------------------------------------
# train.py's adapter
# --------------------------------------------------------------------------

def _args(**kw):
    base = dict(dataset="wikitext-103", n_layer=64, n_head=8, n_embd=512,
                max_steps=15000, n_context=512, max_router_skip=42,
                gate_type="scalar", cross_attn_dim=32, shock_init=0.5,
                router_lr_multiplier=50.0, skip_pattern="contiguous",
                learnable_residual=True, init_residual_scale=0.5,
                residual_curriculum_steps=0, no_residual=False,
                fused_layer_kernel=True)
    base.update(kw)
    return SimpleNamespace(**base)


def test_args_adapter_matches_direct_call():
    assert run_name_from_args(_args()) == wikitext(64, 512, True)


def test_args_adapter_finetune_path():
    trunk = wikitext(64, 512, True)
    assert run_name_from_args(_args(dataset="squad1"), origin_run_name=trunk) == (
        finetune_run_name(trunk, dataset="squad1", max_steps=15000,
                          router_lr_multiplier=50.0))


def test_train_py_uses_the_shared_derivation():
    """train.py must not re-implement naming — that duplication is what this
    module exists to prevent."""
    train_src = (Path(__file__).resolve().parents[2] / "train.py").read_text(
        encoding="utf-8")
    assert "run_name_from_args" in train_src
    assert "_gpt_L{" not in train_src, "train.py builds a run name inline again"


# --------------------------------------------------------------------------
# Skip window — the recipe constant that feeds the _skip{N} segment
# --------------------------------------------------------------------------

def test_default_skip_window_matches_paper():
    """§3.3: S_w = floor(2L/3). Regression: tools/compare_depths.py used
    round(), giving 43 at L=64 and a fallback name no directory could match."""
    from run_names import default_skip_window
    assert {L: default_skip_window(L) for L in (32, 64, 96)} == SKIP


# --------------------------------------------------------------------------
# The gate LR multiplier is recorded only where it has parameters to act on,
# and always inside the params segment -- never after the origin.
#
# train.py boosts a single param group matched by `routing_terms`, which covers
# the skip gates *and* the learnable residual scalars. A run with neither gets a
# plain `model.parameters()` optimizer, so the multiplier is a genuine no-op and
# recording it would split two identical runs across two directories.
# --------------------------------------------------------------------------

def test_multiplier_dropped_when_it_has_no_effect():
    """A vanilla trunk has no gates and no residual scalars, so a multiplier
    passed at fine-tune time changes nothing and must not reach the name.

    It previously landed after the origin, outside the params segment, for want
    of a `-shock` or `_skip` to anchor to. No run on Drive carried that shape."""
    got = finetune_run_name("wikitext-103_gpt_L64_H8_emb512_steps15000",
                            dataset="squad1", max_steps=15000,
                            router_lr_multiplier=50.0)
    assert got == "squad1_gpt_L64_H8_emb512_steps15000_from_wikitext-103"


def test_multiplier_recorded_for_learnable_residual_without_gates():
    """`residual_scale` is in train.py's routing_terms, so the multiplier is real
    even with no skip gates -- it must be recorded, next to the `_lres` segment
    it applies to, or two genuinely different runs would collide."""
    trunk = pretrain_run_name(dataset="wikitext-103", n_layer=64, n_head=8,
                              n_embd=512, max_steps=15000,
                              learnable_residual=True, init_residual_scale=0.5,
                              router_lr_multiplier=50.0)
    assert trunk == "wikitext-103_gpt_L64_H8_emb512_steps15000_lres0.5-rlr50.0"
    assert finetune_run_name(trunk, dataset="squad1", max_steps=15000,
                             router_lr_multiplier=50.0) == (
        "squad1_gpt_L64_H8_emb512_steps15000_lres0.5-rlr50.0_from_wikitext-103")


def test_multiplier_placement_is_unchanged_for_gated_runs():
    """The fix must not move -rlr for any gated run -- every paper checkpoint is
    addressed by a name of this shape."""
    trunk = wikitext(64, 512, True)
    assert trunk.endswith("_skip42-shock0.5-rlr50.0_lres0.5")
    assert finetune_run_name(trunk, dataset="squad1", max_steps=15000,
                             router_lr_multiplier=50.0) == (
        "squad1_gpt_L64_H8_emb512_steps15000"
        "_skip42-shock0.5-rlr50.0_lres0.5_from_wikitext-103")


# --------------------------------------------------------------------------
# Characterization: shapes that existing checkpoints on Drive depend on.
#
# These assert current behaviour, not desirable behaviour. Run directories are
# addressed by name, so changing them renames runs that already exist and orphans
# their checkpoints and TensorBoard history. Change only alongside a deliberate
# migration of the affected directories.
# --------------------------------------------------------------------------


@pytest.mark.parametrize("origin,expected", [
    # Hand-appended suffixes distinguishing runs that the config alone does not
    # (pretrain budget, LR sweep arms, architecture variants). They ride along
    # inside the origin segment and must survive a further fine-tune intact.
    ("squad1_gpt_L32_H8_emb512_steps15000_from_wikitext-103_20kpre",
     "triviaqa_gpt_L32_H8_emb512_steps15000_from_wikitext-103_20kpre"),
    ("triviaqa_gpt_L64_H8_emb512_steps15000_from_wikitext-103_lr5e-5_no_lrm",
     "squad1_gpt_L64_H8_emb512_steps15000_from_wikitext-103_lr5e-5_no_lrm"),
])
def test_manual_origin_suffixes_survive_refinetuning(origin, expected):
    assert finetune_run_name(origin, dataset=expected.split("_gpt_")[0],
                             max_steps=15000, router_lr_multiplier=1.0) == expected
