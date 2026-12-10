# Skip-Gate Transformer

Skip-gate routing for deep transformers: a learned scalar per layer-to-layer connection lets a narrow model match and beat a 50% wider one. This repository holds the model, the training and evaluation scripts, the Triton kernel, every run's configuration, and the paper.

> **How this project was made.** This is the work of a single author, a retired
> software engineer doing ML research for the pleasure of it, with substantial
> assistance from Claude (Anthropic). The model wrote most of the code, the analysis
> scripts and the documents under the author's direction; the research questions,
> the design decisions, the choice of experiments, the review of every change and
> result, and the claims are the author's. The paper carries the same statement.

## The paper

**[Gated Skip Connections Substitute for Width in Deep Transformers](docs/paper.md)** (`docs/paper.md`) is the write-up. Everything quantitative lives there and in [docs/eval_results.md](docs/eval_results.md), which records every number the paper quotes together with the command that produced it.

In short: a GPT-style transformer adds its layers' outputs to one residual stream. We give each layer a set of learnable scalar gates, one per earlier layer within reach, through which it reads those earlier outputs (their *innovations*) directly instead of only through the accumulated stream. The embedding is one more source. A gated model at depth 64 and width 512 adds 2,873 parameters to a 228-million-parameter base.

<table align="center"><tr><td width="600">
<img src="docs/figures/architecture.svg" width="600" alt="Skip-gate architecture">
<p><em>The first layers of a gated model. Each layer emits an innovation that later layers read directly through learned scalar skip gates, and the token embedding is one more source at depth 0. At each layer input the gated contributions are summed with the residual stream, itself throttled by a learnable scalar. The paper's §3 gives the construction and the parameter count.</em></p>
</td></tr></table>

On WikiText-103 pre-training followed by SQuAD 1.1 fine-tuning, the gates add +10.91 / +8.17 / +11.87 pp F1 at depths 32 / 64 / 96. Widening the same base by 50% adds only +2.43 / +3.64 / +1.52 pp F1, at a cost of 139 to 391 million parameters. The gated narrow model beats the wider one at every depth, and the advantage carries over to TriviaQA and HotpotQA. The paper's §6 looks inside the trained models: which routes open, how little the routing moves during fine-tuning, and what the learned residual scalars do.

<table align="center"><tr><td width="600">
<img src="docs/figures/figure1_topology_vs_width.png" width="600" alt="SQuAD F1 at three depths: vanilla D=512, gated D=512, vanilla D=768">
<p><em>SQuAD 1.1 F1 at depths 32, 64 and 96. Adding the gates to the narrow model (blue) does more than widening it by 50% (orange), for five orders of magnitude fewer added parameters. The paper's §5 has the table behind the chart, the TriviaQA and HotpotQA counterparts, and the ablations.</em></p>
</td></tr></table>

## What is in the repository

| Path | What |
|---|---|
| `model.py` | The model, the skip-gate engine and the Triton kernels (`skiptriton::fused_skip_layer`), with a pure-PyTorch fallback when CUDA is absent |
| `train.py`, `cli.py`, `run_names.py` | Pre-training and fine-tuning; `cli.py` defines the flags, `run_names.py` derives a run's directory name from them |
| `evaluate.py`, `eval_qa.py` | Scoring: validation loss for language modelling, EM and F1 for the QA tasks |
| `sample.py` | Text generation from a checkpoint |
| `data.py`, `tokenizer.py` | Dataset loading and caching (WikiText-103, OpenWebText, SQuAD 1.1, TriviaQA rc, HotpotQA distractor) and the GPT-2 tokenizer |
| `params.py`, `checkpoint_compat.py` | Parameter accounting; loading checkpoints saved by earlier versions of the code |
| `Notebooks/colab_paper_runbook.ipynb` | Every experiment in the paper, in paper order, with the command that produces it |
| `tests/cpu/`, `tests/gpu/` | The test suite, split by hardware |
| `tools/` | Checkpoint and TensorBoard analysis scripts the runbook calls |
| `bench/` | Kernel benchmarks and profiles behind the paper's §5.6 |
| `docs/` | The paper, its figures and their renderers, the results log, the backlog, the related-work survey |

## Running it

### On Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/christianfo/skip-gate-transformer/blob/main/Notebooks/colab_paper_runbook.ipynb)

The runbook, [`Notebooks/colab_paper_runbook.ipynb`](Notebooks/colab_paper_runbook.ipynb), holds every experiment in the paper, in paper order. A session goes like this.

1. **Open the runbook in Colab.** Click the badge above. To open another branch or a fork, use File, Open notebook in Colab, choose the GitHub tab, enter the repository (`christianfo/skip-gate-transformer` or your fork), pick the branch, and select `Notebooks/colab_paper_runbook.ipynb`. Colab opens the notebook without saving it. Use File, Save a copy in Drive if you want to keep your edits.

2. **Choose the runtime.** Go to Runtime, Change runtime type. Select the G4 GPU, which always comes with high RAM. This is the RTX PRO 6000 Blackwell (96 GB) the paper's runs were made on, available with Colab Pro+. An A100 also works, with the memory-relief flags the runbook attaches to the larger configurations. Do this first, because changing the runtime type restarts the session.

3. **Set the repository and the branch, if they are not the defaults.** The first code cell (0.1) clones `main` of this repository. Working from a fork, set `REPO_OWNER` to your GitHub user name. To run a feature branch, set `BRANCH`. The branch you opened the notebook from and the branch this cell clones are independent: the first decides which notebook you see, the second which code runs.

4. **Run Part 0.** Scroll to the cell headed "▲ Run everything above this line, once per session", click it, and choose Runtime, Run before (`Ctrl/⌘ + F8`). Approve the Google Drive prompt when it appears. Part 0 runs five steps:

   | Step | What it does | What to check |
   |---|---|---|
   | 0.1 Runtime bootstrap | Mounts Drive, clones the repository into `/content/skip-gate-transformer` and installs `requirements.txt`. Creates three folders in My Drive: `skip_gate_transformer_data` (dataset cache), `skip_gate_transformer_outputs` (checkpoints and TensorBoard logs) and `skip_gate_transformer_exp` (throwaway profiling runs). | The last line reads "Bootstrap complete." |
   | 0.2 GPU diagnostics | Prints the GPU, its memory and the PyTorch and Triton versions. | The GPU is the one you chose in step 2. |
   | 0.3 Test suite | Runs `tests/cpu/` and `tests/gpu/`. | Every test passes. Do not trust a number from a session where one fails. |
   | 0.4 TensorBoard | Serves the outputs folder in a separate browser window. | Allow the pop-up if the browser blocks it. |
   | 0.5 Run registry | Defines every run in the paper and the helpers `sh()`, `show()`, `log_watch()` and `log_tail()`, then checks the run names against the recorded ones. | The registry self-check prints no failure. |

5. **Run an experiment.** The sections after the banner are numbered like the paper, and none depends on another. Each section cell defines its runs and carries one commented-out launch line per step, such as `# sh(TRUNKS["L64 D512 gated"])`. Delete the leading `# ` on one line and run the cell. Running a cell as written never starts anything. Section 0.5 of the runbook, "Run registry", explains how the launch lines are written. A training run is a `train.py` flag string, the same text you would type at a shell, with the shorthands `BASE`, `GATED` and `FT` for the parts every run shares. An evaluation is built from a run by `ev()`, which produces the matching `evaluate.py` command at the paper's sample budget. The section also says where each run is stored, and how `show()` and `evals()` print the fully expanded commands. The flags themselves are listed in the table under [Locally](#locally).

6. **Follow a long run.** A pre-train takes hours, and Colab loses a cell's output on a reconnect. Launch with `sh(..., bg=True)`, then call `log_watch()` in the next cell. All output is also appended to `skip_gate_transformer_runbook.log` in My Drive, and `log_tail(match="F1")` pulls the metric lines out of it.

7. **Start a new session.** After a disconnect or on another day, repeat steps 2 and 4. The dataset cache, the checkpoints and the logs live on Drive, so nothing is rebuilt. Relaunching a training line resumes it from its `latest.pt`.

A full reproduction is about 20 pre-training runs and 25 fine-tunes at 15,000 steps each, which is days of GPU time. Most cells exist so that a single number can be re-derived on demand.

### Locally

```bash
pip install -r requirements.txt
export OUTPUT_DIR=./checkpoints     # where runs are written; defaults to this
export DATA_DIR=./data              # dataset cache, filled on first use
```

The paper's headline pair at depth 64, width 512. The vanilla trunk:

```bash
python train.py --dataset wikitext-103 --n-layer 64 --n-embd 512 --n-head 8 \
  --max-steps 15000 --n-context 512 --compile
```

The gated trunk, which adds the gate recipe from the paper's §3:

```bash
python train.py --dataset wikitext-103 --n-layer 64 --n-embd 512 --n-head 8 \
  --max-steps 15000 --n-context 512 --compile \
  --max-skip 42 --gate-type scalar --shock-init 0.5 \
  --learnable-residual --init-residual-scale 0.5 --gates-lr-multiplier 50.0
```

Each run writes `latest.pt` to a subdirectory of `OUTPUT_DIR` named from its flags, here `wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5` for the gated trunk. Pass `--from <that name>` to fine-tune; the architecture is inherited from the checkpoint:

```bash
python train.py --dataset squad1 \
  --from wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5 \
  --lr 1e-5 --max-steps 15000 --label-smoothing 0.1 --gates-lr-multiplier 50.0 --compile
```

Score the final checkpoint with the paper's protocol (1,000 examples, seed-42 shuffle), and sample from any run:

```bash
python evaluate.py "$OUTPUT_DIR/squad1_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5_from_wikitext-103/latest.pt" \
  --dataset squad1 --limit 1000 --label-smoothing 0.1

python sample.py --model-name wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5 \
  --prompt "The future of transformer routing is"
```

`python train.py --help` lists every flag. Training resumes from `latest.pt` when a run's directory already exists.

The flags that define the paper's architecture and its ablations, with the section each one belongs to:

| Flag | Paper | What it does |
|------|-------|--------------|
| `--max-skip R` | §3.3 | Adds skip gates with reach `R`: every layer reads the innovations at distances 2 to `R`. The paper uses ⌊2L/3⌋, so 21, 42 and 64 at depths 32, 64 and 96. The default 0 is the vanilla model. |
| `--skip-pattern` | §5.5.4 | Which distances within the reach carry a gate: `contiguous` (default), `hybrid`, or `custom:d1,d2,...` for an explicit set. |
| `--gate-type` | §3.2, §5.5.3 | `scalar` (default, one learned scalar per route, the paper's gates) or `vector` (one vector per route). |
| `--shock-init` | §3.2 | The gate value at initialisation. The paper uses 0.5; gates started at 0 never open. |
| `--learnable-residual`, `--init-residual-scale` | §3.2, §5.5.1 | Per-layer residual scalar α and its starting value (0.5). `--learnable-residual` without `--max-skip` is the residual-only control of §5.5.1. |
| `--no-residual` | §5.5.2 | Removes the residual carry entirely: a layer's input is the gated sum of earlier innovations. |
| `--no-embedding-source` | §5.5.5 | Drops the token embedding as a skip source, leaving the layer-to-layer gates only. |
| `--reach-limited-embedding` | §5.5.5 | Limits the embedding source to the pattern's reach, like every other source. |
| `--gates-lr-multiplier` | §3.4 | Learning-rate multiplier for the gate and residual scalars. The paper's runs use 50. |
| `--seed` | §5.7 | Sets initialisation and data order. 1337 is the seed behind every table but the seed study. |
| `--from RUN` | §5.1 | Fine-tunes from a pre-trained run's final checkpoint, the run's name or a path. |

Without a GPU the skip engine falls back to a PyTorch loop over sources. It is exact but slow, meant for the CPU tests and for checking a change in isolation, not for training. The Triton kernel needs CUDA and `triton`, which has no Windows wheels.

### Tests

```bash
python -m pytest tests/cpu/ -v   # anywhere, no GPU needed
python -m pytest tests/gpu/ -v   # Triton kernel correctness and gradient checks, needs CUDA
```

## Documentation

| Document | What |
|---|---|
| [docs/paper.md](docs/paper.md) | The paper |
| [docs/eval_results.md](docs/eval_results.md) | Every number in the paper, with the methodology and the command behind each row |
| [docs/evaluation_results.txt](docs/evaluation_results.txt) | The raw `evaluate.py` log the results file is checked against |
| [docs/figures/](docs/figures/) | The figures and the scripts that render them from `eval_results.md` and the checkpoints |
| [docs/tex/](docs/tex/) | The LaTeX build of the paper: `build_paper.py` generates the `.tex` and `.bib` from `paper.md` and compiles them, `--arxiv` adds the upload bundle |
| [docs/paper_experiments.md](docs/paper_experiments.md) | The ablations run before submission and what each decided |
| [docs/triton_perf_analysis.md](docs/triton_perf_analysis.md) | The fused-skip kernel: design, FLOP accounting and the perf record |
| [docs/related_research.md](docs/related_research.md) | The related-work survey behind the paper's §4 |
| [docs/backlog.md](docs/backlog.md) | Open work: runs, writing, and the LaTeX port |
| [docs/code_cleanup_backlog.md](docs/code_cleanup_backlog.md) | Deferred code cleanups and design lessons |
| [docs/archive/](docs/archive/) | Earlier planning and analysis documents the paper superseded |

This repository starts from a single commit. The pull-request numbers (PR #1 to #71) and branch names that the documents cite belong to the private development history and cannot be opened here.

## Licence and citation

Everything in this repository, code, paper and figures, is released under the [MIT licence](LICENSE).

To cite the paper:

```bibtex
@misc{fortini2026skipgate,
  title  = {Gated Skip Connections Substitute for Width in Deep Transformers},
  author = {Christian Fortini},
  year   = {2026},
  url    = {https://github.com/christianfo/skip-gate-transformer}
}
```
