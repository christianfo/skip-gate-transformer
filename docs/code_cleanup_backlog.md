# Code Cleanup Backlog

Low-priority cleanup tasks deferred to avoid churn during active experiments.
All items target the post-paper-submission cleanup pass unless noted otherwise.

---

## Pre-open-source triage and README pass (planned 2026-10-01; backlog W10, W11)

**Done 2026-11-12 on `fix/repo-triage`**, one commit per group, with these departures
from the lists below: `figure_specs.md` stays in `docs/` (rebuilt as the figure index in
PR #65); `paper_outline.md`, `research_plan.md` and `colab_bootstrap.ipynb` were archived
rather than kept; `paper_submission_checklist.md` was folded into `backlog.md` (items W12,
W13) and deleted; `run_backlog.md` became `backlog.md` and `paper_draft.md` became
`paper.md`. The local-branch audit below is still open. The repository has no licence
file, so the README's citation block stands alone.

To do as the project closes, as one branch: one commit per group below, every link
the moves break fixed in the same commit, `pytest tests/cpu/` before the push.
Approve the lists before anything moves. Each candidate was checked on 2026-10-01
for its last commit and for every tracked file that references it.

### Delete (dead or superseded; git history keeps them)

| path | why |
|---|---|
| `legacy/` (2 files) | pre-May data loaders, nothing imports them; one has a corrupted header |
| `.vscode/launch.json` | tracked although `.gitignore` excludes `.vscode/` |
| `tools/rename_tb_tags.py` | one-off TensorBoard tag migration, done in June |
| `bench/attribute_batched_bwd.py`, `bench/probe_dout_capture.py` | the batched-backward direction, abandoned in July |
| `Notebooks/launch_tensorboard.ipynb`, `Notebooks/local_bootstrap.ipynb` | March and May; referenced by nothing |
| `SQuAD_L90_Fine-Tuning_Eval_Loss.png`, `SQuAD_L90_Fine-Tuning_F1-Clean.png`, `WikiText-103_L90_Pre-Training_Eval_Loss.png` | April, SQuAD 2.0 era; used only by README sections the pass drops |
| `run_tests.py`, `docs/testing.md` | the unittest runner; CLAUDE.md and the runbook's test cell use `pytest`. Update the three references (both notebooks, README) |

### Move to `docs/archive/` (historical analysis, no longer current)

| path | superseded by |
|---|---|
| `docs/capacity_management_theory.md` (May) | paper §2 |
| `docs/experiment_analysis.md` (April) | `eval_results.md` |
| `docs/squad_skip_gate_routing_analysis.md` (May, "ghost layers") | paper §6.1 |
| `docs/figure_specs.md` (June) | `docs/figures/render_*.py` |
| `docs/perf_plan.md` (June) | investigation closed; `triton_perf_analysis.md` keeps the record. Drop the CLAUDE.md pointer |

### Move to `docs/figures/`

`Transformer-Graph-Architecture.svg` and `.pdf`; update the image path in the paper
(§3.1, Figure 2) and the README.

### Decide

- `Notebooks/colab_bootstrap.ipynb`: the runbook has its own Part 0 setup and is the
  entry point in use; if the README points newcomers at the runbook, the bootstrap
  can go.
- `docs/paper_outline.md`, `docs/research_plan.md`: both cited by CLAUDE.md as
  canonical, both outgrown by the draft. Keep until submission, then archive.
- Keep: `docs/code_cleanup_backlog.md`, `docs/related_research.md`,
  `docs/paper_submission_checklist.md`, every `tools/` script the runbook calls
  (`analyze_*`, `audit_*`, `compare_*`, `diagnose_gate_motion`, `run_info`),
  `tools/loss_compare.py` (re-home its one reference when `testing.md` goes).

### Local branches to audit (added 2026-10-07)

**Closed 2026-12-08.** The public repository started from a single commit, so none of these
branches or stashes exists in it. They remain in the private development repository.

Twenty-two local branches predate the current work. For each, compare its tip against the commit
that absorbed it (squash merges defeat `--merged`); delete those with nothing `main` lacks, locally
and on the remote where a copy exists, and list what any survivor still holds. Stashes 1–4 (LR-audit
columns, two-pass dgate work, a README update) get the same treatment.

- `archive/batched-skip-backward-investigation`
- `backward-speed-fix`
- `blackwell-autotune`
- `data/generalization-datasets`
- `diagnostic/qa-loss-debug`
- `exp/fp8-bwd-fix`
- `exp/prefetch-skip-ptr`
- `exp/skip-fwd-bandwidth`
- `exp/two-pass-dgate`
- `experimental/fp8-innov`
- `feat/compare-residual-scales`
- `feat/final-step-rescore-cell`
- `feat/synthetic-reasoning`
- `fix/gate-distance-miner`
- `fix/gate-type-in-run-name`
- `fix/no-residual-layer0-embedding-gate`
- `fix/related-work-2026-refresh`
- `perf/source-outer-dinnov`
- `scratch-merge2`
- `sync-fix-v1`
- `test/remove-eot-fix`
- `tmp-save`

### Known broken link

The README's documentation table links `docs/project_invariants.md`, which does not
exist.

### README pass (after the triage, so the links and the table reflect what stays)

Target about a quarter of the current 398 lines. The current abstract, results and
analysis sections are stale copies of earlier drafts (SQuAD 2.0 L90 numbers, the
pre-15k L32 headline); none of that is repeated. Shape:

1. Title and the statement on how the work was made (already in place).
2. What the project is and what it found: two paragraphs, with the link to
   `docs/paper.md` for everything quantitative.
3. What is in the repo: a short map (`model.py`, `train.py`, `evaluate.py`,
   `sample.py`, the Triton engine, `run_names.py`, `tools/`, `bench/`, `tests/`,
   `docs/`, `Notebooks/`).
4. How to run: the runbook on Colab as the entry point; the three scripts locally
   with one example command each; `pytest tests/cpu/` (and `tests/gpu/` on CUDA);
   the CPU fallback caveat from CLAUDE.md.
5. The documentation table, rebuilt from what survives the triage.
6. Citation block for the paper and the licence.

## ~~Remove `include_embedding_skip` entirely~~ — done 2026-09-16

The flag, the `_no-eg` run-name suffix, the `TransformerConfig` field and every
branch guarding on it are gone; the embedding source is unconditional. `params.py`
now counts the embedding gates exactly (one row per receiving layer past the
first, sized by gate type) and is verified against a real L64 checkpoint.

The three held no-embedding-gate OpenWebText checkpoints can no longer be loaded —
their gate tensors are shaped for a model without the embedding source. `train.py`,
`evaluate.py` and `sample.py` detect `include_embedding_skip=False` in a saved
config and refuse it with a message pointing at a pre-2026-09-16 commit. Paper
§6.1 cites one of them, so its replacement is `backlog.md` item 12; the three
can be deleted whenever convenient (item 13), no longer "after" anything.

Two things this turned up, both fixed here: `params.py` had been counting
`n_layer` embedding gates as scalars regardless of gate type, where the model
creates `n_layer - 1` sized by gate type; and `sample.py` built its config with
`TransformerConfig(**cfg_dict)`, which breaks on any checkpoint carrying a field
the dataclass no longer declares — it now filters to declared fields.

---

## Purge the no-embedding-gate vocabulary from everything a reader sees

**Why:** `include_embedding_skip`, `_no-eg` / `_noeg`, and "emb-gate" name a
distinction that no longer exists: embedding gates are the architecture, and the
flag, the suffix and the config field are all gone. To anyone outside this
project the terms are noise — they describe an option that cannot be set and runs
that cannot be loaded. Every remaining mention costs a reader a detour.

**Keep exactly two kinds of mention:**
1. `docs/backlog.md` — the three held OpenWebText directories are named
   `_no-eg` on Drive, so the note that identifies them has to spell it.
2. `docs/code_cleanup_backlog.md` — this file, as the record of the removal.

**Everything else goes:**

- **`docs/eval_results.md`** — the largest share. Rows labelled "Gated no-eg",
  "Δ gated vs noeg" comparisons, the noeg reference values in the pretrain-table
  note, and the `_noeg` / `_no-eg` checkpoint names in the name lists. These
  compare the current architecture against a retired one, which was useful while
  the retirement was in progress and is now archaeology. Either delete the rows or
  move them under a single clearly-marked historical heading.
- **`docs/paper_outline.md`** — §6.4/§6.5 planning text still discusses "the
  emb-gate contribution" and "⏳ emb-gate pending" as open questions. They are
  neither open nor pending.
- **`CLAUDE.md`** — the naming-convention section explains what was removed and
  when. Once the vocabulary is gone everywhere else, this can shrink to a line
  saying embedding gates are unconditional.
- **`docs/triton_perf_analysis.md`** — three table rows tagged `+emb-gate`.

**Done in the source files (2026-09-16):** `model.py`'s comment, `sample.py`'s
config-filter comment, `tools/rename_tb_tags.py` (`_has_emb_gate_tags` →
`_has_embedding_tags`, docstring, help text), and the field name inside the
refusal messages in `train.py`, `evaluate.py` and `sample.py`. Three mentions
remain and cannot be reworded: each of those three files reads
`cfg_dict.get("include_embedding_skip")` to detect a retired checkpoint. They go
with the checks when the three held runs are deleted (`backlog.md` item 13).

`tools/rename_tb_tags.py` may be retirable outright — it renamed
`SkipEmbedGates/` TensorBoard tags to `SkipGates/` — but that needs a check that
no run still depends on it.

**Why deferred:** `eval_results.md` is the audit trail for every number in the
paper, so editing its rows is not a mechanical find-and-replace — each row has to
be checked against what the paper actually cites first.

**How to apply:** After `backlog.md` item 13. Do `eval_results.md` as its own
commit, separate from the cosmetic ones.

---

## Remove `--no-fused-layer-kernel` flag and the per-source step-kernel stack

**Why:** The layer-fused kernel (`skiptriton::fused_skip_layer`) has been the default since V14 and is ~20% faster than the chunk-8 / per-source step kernel it replaced. `--no-fused-layer-kernel` reverts to the old stack, which is never used in paper runs and is kept only as a debug escape hatch. Removing it eliminates a large block of dead code and simplifies the dispatch logic in the forward pass.

**What gets deleted:**
- Triton kernels: `fused_skip_fwd_step_kernel` (~line 92), `fused_skip_bwd_step_kernel` (~line 124)
- Python callers: `_fused_skip_cuda_fwd`, `_fused_skip_cuda_bwd` (~line 198)
- `torch.library` op registrations: `skiptriton::fused_skip` and `skiptriton::fused_skip_bwd` — both the first registration block (~lines 46–83) and the duplicate second block (~lines 466–508)
- `FusedSkipFunction` (legacy `torch.autograd.Function`, ~line 447)
- `fused_layer_kernel: bool` field in `TransformerConfig`
- `--fused-layer-kernel` / `--no-fused-layer-kernel` CLI flags in `train.py` and the `_noflk` run-name suffix
- `fused_layer_kernel` from the `TransformerConfig(...)` call in `train.py` and the `cfg_dict.get` in `evaluate.py`
- The `if self.config.fused_layer_kernel` branch in the forward pass (keep the layer-fused body, delete the else branch)

**What stays:**
- `fused_skip_fwd_layer_kernel`, `fused_skip_bwd_layer_kernel` (the layer-fused Triton kernels)
- `_fused_skip_cuda_bwd_layer` (the layer-fused backward Python function)
- `skiptriton::fused_skip_layer` op and its registrations

**Note on fp8 branch interaction:** `_fused_skip_cuda_bwd` was patched on `exp/fp8-bwd-fix` to handle the fp8 dtype. When this dead-code removal lands, that patch goes away with the function — no conflict, just be aware the two changes touch the same function.

**Why deferred:** The step-kernel stack is unreachable in all production runs.

**How to apply:** Bundle with rank>0 dead-code removal. Both changes simplify the same `if gate_rank > 0 / elif fused_layer_kernel` dispatch chain in the Combined Skip Engine.

---

## ~~Remove rank>0 (projection gate) dead code from model.py~~ — done 2026-09-21

`gate_rank`, the `skip_gates` ModuleDict, `skip_scalars`, `SwiGLUGate` and the
`--gate-rank` flag are gone, along with the forward and stats branches that read
them. §5.5's gate-parameterization ablation is scalar vs vector only, so nothing
cites the removed path.

Two things surfaced during the removal. `gate_type` defaulted to `"mlp"`, which at
`gate_rank == 0` fell through to the *vector* branch — so a run omitting
`--gate-type` silently got per-dimension gates. The default is now `scalar`, which
is what every paper run passes explicitly. And `gate_rank` is in every saved
config, so `checkpoint_compat` knows it: silent at 0, a clear refusal above 0,
where the checkpoint holds gate modules the model no longer builds.

---

## Move `learnable_residual` and `include_embedding_skip` from recipe list to structural list

**Why:** Both fields are structural — they determine whether `residual_scale` / `emb_skip_gates` parameters exist on the model. A fine-tune with a mismatched value would crash in `load_state_dict` with a cryptic missing-key error. They sit in the recipe inheritance list in `load_config_from_checkpoint` (`train.py`) only because the original design respected explicit CLI overrides, but in practice that override path is non-viable. Structural-list semantics (always force-override, with a clean warning on mismatch) better reflect what's actually safe.

**Plan:** In `load_config_from_checkpoint` (`train.py`):
1. Remove `"learnable_residual"` and `"include_embedding_skip"` from the `recipe` list.
2. Add them to the `structural` list.
3. Keep their defaults in the `defaults` dict (used by both branches).
4. Repeat the same edit at the second recipe/defaults block (the INFO-message path).
5. Update the regression tests in `tests/cpu/test_finetune_logic.py` to cover the new structural behavior.

**Why deferred:** No correctness impact today — if the user omits these flags on fine-tune commands, inheritance already does the right thing. The cleanup replaces "cryptic missing-key crash on mismatch" with "clean warning on mismatch".

**How to apply:** Bundle with any other `recipe` / `structural` field reshuffling. Don't bundle into a research-result PR.

---

## Token-level head cap for QA contexts (replace char-level hardcoded 1800)

**Why:** `data.py` (triviaqa and hotpotqa loaders) uses a hardcoded 1800-char upstream cap, sized for `n_context=512` at ~3.8 chars/token. Two problems:

1. The 1800 doesn't scale with `n_context` — at `n_context=256` it overshoots; at `n_context=1024` it undershoots. Any future experiment varying `n_context` silently uses the wrong cap.
2. ~5% of dense-text examples tokenize at ~3 chars/token, so 1800 chars produces 600+ tokens — overflows the downstream budget and triggers tail-keeping, feeding those examples the article footer (the failure mode that crashed TriviaQA F1 ~32% → ~10% on 2026-05-31 v4).

**Plan:**
1. Tokenize-and-cap at cache-build time: take the first `int(0.95 * avail)` tokens, decode back to text.
2. Add `n_context` as a parameter to `load_dataset_text`; thread through all callers.
3. Include `n_context` in cache filenames (e.g. `triviaqa_rc_v6_n512_train.txt`) so caches for different context sizes coexist.
4. `tools/evaluate.py` does the same tokenize-and-cap at eval time so train/eval match exactly.
5. Add a regression test verifying cached examples all tokenize to ≤ avail under the matching `n_context`.

**Why deferred:** 1800 hardcoded works for the current `n_context=512` experiments.

**How to apply:** Bundle with any `n_context` ablation or as a standalone cleanup pass when paper data is locked.

---

## fp8 innovation storage — abandoned; branch `exp/fp8-bwd-fix` not merged

**Why abandoned:** The goal was to halve skip-pool DRAM bandwidth by casting `innov_pool` entries to `torch.float8_e4m3fn`. Two blockers made the approach not worth pursuing:

1. **No memory saving with `--learnable-residual`:** The bf16 innovations are already saved for the `d_alpha` backward (`x = x + alpha * innovation` requires `innovation` to compute the gradient of the learnable scalar). fp8 storage adds a second fp8 copy on top of the bf16 copy — 1.5× baseline, not 0.5×.

2. **Triton LLIR PassManager can't handle fp8 in auto-generated kernels:** AOT autograd/Inductor inserts a `_to_copy(bf16→fp8)` cast to normalize gradient accumulators for fp8-typed tracked tensors; that cast lands in an Inductor-generated Triton kernel that fails at `pm.run(mod, 'make_llir')`. Workarounds tried: (a) declaring fp8 in `register_fake` — fails (Triton LLIR error); (b) declaring bf16 in `register_fake` (lying) — fails (Inductor reads fp8 memory as bf16, illegal memory access). Clean fix requires a dual-source `fused_skip_layer` op that takes tracked bf16 sources for gradient routing and untracked fp8 sources for kernel computation — a non-trivial refactor of the custom op layer, not worth it given blocker 1.

**If revisiting:** The bandwidth-only argument (no memory saving) needs a clear >5% throughput measurement before the refactor is justified. Also check whether Triton's LLIR fp8 support has improved in the target Colab runtime.

---

## Rename existing fine-tune dir suffixes to drop `-rlr{...}` (cosmetic only)

**Why:** As of the `fix/persist-router-lr-multiplier` PR (merged 2026-05-30), fine-tune dir names no longer include the inherited `-rlr{...}` suffix from pretrain. Existing fine-tune dirs from before the fix retain misleading `-rlr50.0` suffixes. Cosmetic inconsistency only.

**Plan:** ~20-line script `tools/rename_finetune_dirs.py`: walk `OUTPUT_DIR`, identify dirs containing `_from_`, strip `-rlr[\d.]+`, rename with `--apply` flag. Then sweep `docs/eval_results.md` to update any checkpoint-name references.

**Why deferred:** Renaming dirs that `eval_results.md` references creates a small risk of breaking the audit trail mid-research.

**How to apply:** One-shot cleanup pass when paper data is locked.

---

## Design lesson: custom `autograd.Function` state belongs on `ctx`, not `self`

**Why noted:** On `feat/batched-skip-backward`, a custom `autograd.Function` (`_SkipBackwardFinalizer`) stashed per-call state (`self._skip_dout_buffer`, `self._skip_innov_stack`, `self._skip_stack_order`) as plain instance attributes on the `GPT` module, written in `forward()` and read back in the `Function`'s `backward()`. This crashed under `torch.compile` with `AttributeError: 'GPT' object has no attribute '_skip_stack_order'` — AOTAutograd traces the backward without reliably replaying that forward-time side effect. Independent of compile, it was already the wrong pattern: `self.attr` is module-wide and not scoped to a single forward/backward call (two overlapping forward passes would stomp on each other's state), whereas `ctx` is scoped correctly and is the documented mechanism for exactly this. Every other custom op in `model.py` already follows the correct pattern (e.g. `_fused_skip_layer_setup_context` saves onto `ctx`, not `self`).

**How to apply:** Any future custom-autograd/kernel work in this codebase — thread call-scoped state through `ctx.save_for_backward(...)` (tensors) or `ctx.attr = ...` (non-tensors, or tensors you intend to mutate in place — see `dout_capture`'s `capture_slot` for why `save_for_backward` is wrong for a deliberately-mutated buffer), never through `self`. Data that's genuinely static across calls (depends only on config, not on runtime tensors) belongs in `__init__`, not recomputed per forward.

---

## Design lesson (refinement): `ctx`-owned state must be a tensor mutated via `.copy_()`, not a Python container mutated by reference reassignment

**Why noted:** Fixing the `ctx`-vs-`self` bug above was necessary but not sufficient. A follow-up attempt replaced a preallocated tensor buffer (`innov_stack`, filled via 63 per-layer `.copy_()` calls) with a plain Python list of tensor *references* (`innov_list[row] = innovation`, zero data movement) — still stored on `ctx`, following the "correct" ownership pattern above. It broke `torch.compile` again: Dynamo's `autograd_function_apply` HOP tracing captured a **stale snapshot** of the list (still `[None, ...]`) when tracing the backward, even though eager execution always populates every slot correctly by the time backward runs. This crashed with `AttributeError: 'NoneType' object has no attribute 'reshape'` deep inside the compiled region — which Dynamo can't recover from, so it silently abandoned compilation and fell back to eager for the whole call (same symptom shape as the original bug: a chain of downstream `_build_ptr_tensor` graph-break messages that had nothing to do with the real cause).

The distinction: `tensor.copy_(...)` mutates a tensor's underlying **data** in place — the object's identity never changes, so Dynamo can represent "this memory holds this value" as a real graph node and reliably replay it. `container[i] = tensor` **reassigns which object a slot references** — a generic Python-level operation, not a tensor op — and Dynamo's HOP tracing does not reliably replay that kind of mutation when it happens to an object already captured on `ctx`, even though `ctx` ownership itself is correct.

**How to apply:** When threading per-call state through a custom `autograd.Function`'s `ctx` for later mutation (state written after `.apply()` returns, read back in `backward()`): use a **preallocated tensor**, filled via `.copy_()`, `index_copy_()`, or similar in-place tensor ops — never a Python list/dict of tensor references, even though the container itself lives on `ctx` "correctly." If minimizing data movement matters, reduce the *number* of copies (e.g. one bulk `torch.stack(...)` + `.copy_()` instead of many small per-item copies) rather than trying to eliminate the copy via reference-only bookkeeping.
