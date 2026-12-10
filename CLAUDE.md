# CLAUDE.md

Project and workflow rules for the **skip-gate-transformer** research project.

---

## Environment

**Local machine (Windows 11)**
- Used for: code editing, tooling, analysis scripts, git operations, and CPU unit tests.
- No GPU — the Triton kernel path is unavailable; the pure-PyTorch fallback (`unbind` + `addcmul` / scalar multiply-add over a Python loop) activates automatically. Correct but slow; intended for CPU testing and isolated unit verification only.
- Run `pytest tests/cpu/ -v` here before every push.

**Google Colab (Blackwell preferred, A100 fallback)**
- Used for: all heavy pre-training and fine-tuning, GPU kernel validation, and performance benchmarks.
- Entry point: `Notebooks/colab_paper_runbook.ipynb` (Part 0 sets up the session). Never commit notebook output cells.

---

## Git Workflow

**Branch naming**
| Prefix | Use |
|--------|-----|
| `feat/` | New model feature or capability (e.g., `feat/embedding-skip-as-source`) |
| `fix/`  | Bug fix |
| `exp/`  | Experiment run or ablation |

**When to branch vs. commit to main**
- Code, model changes, kernels, training-loop edits → always on a branch.
- Standalone documentation edits → fine to commit directly to `main`.
- Documentation that describes code introduced on a branch → must live on that branch and merge with it.

`main` should always be in a known-good, runnable state.

**Commit discipline**
- One logical change per commit — do not bundle a kernel tweak and a CLI rename.
- Each commit must be independently revertable.
- Commit messages are short imperative sentences explaining *why*, not *what* (the diff shows what).

**Destructive operations**
Force-pushes, branch deletions, history rewrites, and `git reset --hard` require explicit per-instance authorization. A one-time yes for a specific operation does not extend to any other.

**Pull Requests**
When preparing a PR, always output the title and body as pastable markdown code blocks (one for the title, one for the body) so they can be copied directly into the GitHub UI.

**Branch cadence**
One branch/PR in flight at a time. Merge back to `main` quickly. Abandoning a direction means simply not merging — no reverts needed. Do not suggest long-running parallel branches or stack experimental branches on top of each other; rebase onto `main` as soon as dependencies land.

**Always pull main before branching**
Run `git pull origin main` before creating any new branch. Branching from a stale local `main` causes the branch to be missing upstream commits, producing a bloated PR diff and requiring a rebase later.

**Merging**
Keep a code feature branch alive until its eval numbers are recorded in `docs/eval_results.md`. Only merge to `main` once results are logged.

---

## Testing

**Layout**
- `tests/cpu/` — pure-PyTorch, no GPU required. Run locally on Windows.
- `tests/gpu/` — Triton kernel correctness and gradient checks. Run on Colab or local GPU.

**Rules for growing the test suite**
- Every new model feature or CLI flag gets a CPU test in `tests/cpu/`.
- When a bug is fixed, add a regression test that would have caught it.
- Do not mock the skip-gate math — tests must exercise the real forward/backward path, even on CPU.
- GPU tests follow the patterns in `tests/gpu/test_skip_gate_grads.py` and `test_tracing_grad.py`.

**What CPU tests can verify**
- Shape correctness (3D output invariant, buffer registration)
- Gate initialization (shock_init value, softplus mapping)
- Skip-source index semantics (relative `0..S-1`, not absolute layer indices)
- Optimizer param-group structure (trunk group vs. gate group)
- Data loading and loss masking logic (SQuAD, TriviaQA)

Performance-critical changes must additionally be verified on CUDA hardware.

---

## Architecture Invariants

Violating these has historically caused shape errors, gradient severance, illegal memory accesses, and silent perf loss.

### 1. 3D-Native Sequence Invariant
Skip-gate engine outputs must be 3D tensors of shape `(B, T, C)`.

Triton kernels operate on flattened 2D token pools `(B*T, C)` for memory coalescing. If a custom op returns 2D, PyTorch Autograd passes back a 2D `grad_out` in the backward, breaking broadcasting against the saved 3D innovation tensors. The fused-skip custom op (`skiptriton::fused_skip` / `fused_skip_layer`) calls `.view(B, T, C)` before returning, so Autograd hands back a matching 3D `grad_out` and the backward kernel broadcasts correctly.

### 2. CUDA / Triton required for real performance
The fused-skip Triton kernel is dispatched via a `torch.library` custom op (`skiptriton::fused_skip` and `skiptriton::fused_skip_layer`) so that both forward and backward are opaque to `torch.compile` / Inductor. The **layer-fused kernel** (`--fused-layer-kernel`, on by default) issues one Triton launch per layer that internally iterates over all S sources via a pointer-of-pointers (an `(S,)` int64 tensor of source base addresses), cutting launch count from `~L × S` to `L`. See `docs/triton_perf_analysis.md` for the design and the perf record.

The CPU fallback is for correctness and unit tests only.

### 3. Gate initialization
Use `--shock-init 0.5` to start gates partially open. Starting closed (`shock_init=0`) gives "dead" skip paths: the gradient `Σ(d_output · innovation)` vanishes when the gate is zero, so the optimizer receives no signal to open it. Math and the binary-threshold empirical finding live in `docs/archive/research_plan.md` Core Narrative §5.

`--gates-lr-multiplier` (a.k.a. router LR multiplier) is `50` in every paper run, pre-train and fine-tune, and the run names carry it as `rlr50.0`. The flag's default is 1.0, so a run meant to be comparable with the paper must pass it explicitly. A fine-tune ablation found no measurable effect (TriviaQA at L64: 48.96 F1 with it off against 48.75 with it on). Whether it matters during pre-training is untested (paper §3.4). Don't change the value for canonical runs without running that ablation.

**`--init-residual-scale` defaults to `0.5`** (changed from `1.0` on 2026-05-26). This throttles the per-layer learnable residual `α_j` to half-strength at init when `--learnable-residual` is on, forcing the gated paths to contribute from the start. All canonical paper runs use this value; the old `1.0` default was effectively a no-op. Vanilla (non-gated) runs are unaffected — the flag only takes effect when `--learnable-residual` is enabled.

### 4. Softplus mapping
All gate weights are stored as pre-activation values and passed through `F.softplus()` before use — ensures non-negativity and avoids the trapped-at-zero issue.
- `shock_init > 0`: `init_val = log(exp(shock_init) - 1)` (inverse softplus to target post-activation value)
- `shock_init = 0`: `init_val = -5.0` (starts nearly closed, `softplus(-5) ≈ 0.007`)

### 5. Mandatory skip-source buffers
Every layer using the fused-skip engine MUST have its source indices registered as a buffer:
- Attribute: `self._layer_sources_idx_{i}` (where `i` is the layer index)
- Registration: `self.register_buffer(..., persistent=False)`
- **Index semantics**: values are **relative indices** `0, 1, ..., S-1` into the local innovation pool passed to the kernel — **not** absolute layer indices. Absolute indices into a pool of size S < L cause `cudaErrorIllegalAddress`.

### 6. Triton `BLOCK_SIZE`
The Triton C-dimension block size is pre-calculated on the model instance:
- Attribute: `self.BLOCK_SIZE` (also passed as kernel arg named `bc`)
- Calculation: `triton.next_power_of_2(config.n_embd)`
- Hard-coding block sizes or skipping initialization causes either runtime failures or significant perf loss.

---

## Checkpoint Naming Convention

**Embedding gates are unconditional.** Every gated run has them; there is no flag to turn them off and no suffix marking their presence. `--no-emb-gates` and the `_noeg` / `_no-eg` suffix were removed on 2026-09-16, along with the runs that used them.

Names are derived in one place, `run_names.py`, and pinned by `tests/cpu/test_run_names.py`. Never re-implement the derivation elsewhere — `evaluate.py`, `tools/`, and the notebooks all import it.

`include_embedding_skip` is gone from `TransformerConfig` as of 2026-09-16, and the embedding source is unconditional. Directories named `_no-eg` still exist on Drive — three OpenWebText checkpoints that paper §6.1 cites — but they can no longer be loaded: their gate tensors are shaped for a model with no embedding source. `train.py`, `evaluate.py` and `sample.py` refuse them with a message pointing at an older commit. Their replacement is `docs/backlog.md` item 12.

TensorBoard gate labels use 1-based layer indices: L0 = embedding, L1..Ln = transformer layers. The first valid embedding gate is L0→L2 (post-PR#34); L0→L1 was removed as redundant (embedding fed twice at layer 0).

**Terminology in conversations and documents:** call the default architecture simply "gated". "Emb-gate" as a term is retired; the embedding gate is just part of what "gated" means. Reserve "noeg" for the three held historical runs.

---

## Research / Data Quality

**LR audit before any cross-run comparison**
Before publishing a depth-scaling or width-scaling table, verify the fine-tune learning rate is identical across all runs. Read it from the artifact:
- TensorBoard: `Params/LearningRate_Trunk` (post-warmup peak = `args.lr`)
- Checkpoint: `ckpt["optimizer"]["param_groups"][0]["initial_lr"]` — trunk group. Do **not** read `g['lr']`, which is the current cosine-decayed value.

Incident: L96 fine-tunes ran at LR=5e-6 while L32/L64 used LR=1e-5; caught before publication but nearly invalidated the depth-scaling narrative.

**Canonical sources of truth**
| What | Where |
|------|-------|
| All paper eval numbers | `docs/eval_results.md` |
| Raw evaluate.py output log | `docs/evaluation_results.txt` |
| The paper | `docs/paper.md` |
| Pre-submission ablations | `docs/paper_experiments.md` |

`evaluation_results.txt` is a chronological log of all `evaluate.py` runs pasted directly from Colab. If a checkpoint appears more than once, the **last occurrence is the most recent and canonical** result. Use it to verify numbers before updating `docs/eval_results.md`.

Never report numbers from memory or notebook history — always re-read from `docs/eval_results.md`.

---

## Scope Discipline

- Fix one thing per session. Do not bundle a kernel change, a CLI flag, and a doc update.
- Do not add features, refactors, or cleanup beyond what was explicitly requested.
- For exploratory questions ("what could we do about X?"), give a 2–3 sentence recommendation with the main tradeoff, then wait for confirmation before implementing.

---

## Writing Style

Applies to the paper, the docs and commit messages.

- No em-dashes or en-dashes as punctuation. Use a comma, a colon, parentheses, or a new sentence. A numeric range such as "layers 43–50" or "2–3 sentences" is fine.
- One idea per sentence. If a sentence needs an aside, it needs to be two sentences.
