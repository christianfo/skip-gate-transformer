"""Audit learning rates across runs: the trunk LR (for cross-run fairness) and
whether the gate-LR multiplier was active.

For every run dir under OUTPUT_DIR (or --log-dir), report:
  - the actual **trunk** and **gate** peak LRs, read from the optimizer's
    `param_groups[i]["initial_lr"]` (the post-warmup peak, NOT the cosine-decayed
    `lr` — see CLAUDE.md "LR audit" rule). Only `latest.pt` persists the optimizer;
    `best.pt` saves omit it, so trunk/gate LR read back as "—" when only best.pt exists.
  - L / D / dataset from the saved config, so paper runs (e.g. gated D512 vs
    vanilla D768) can be identified without knowing the exact dir names.
  - whether TB has a `Params/LearningRate_Gates` curve (ground truth for the
    multiplier — only logged when the 2-group optimizer was built, i.e.
    router_lr_multiplier != 1.0)
  - `router_lr_multiplier` from the saved checkpoint config (only present in
    post-2026-05-28 checkpoints — earlier saves don't persist the field)
  - the `-rlr{...}` suffix in the run name, if any (may be inherited from
    pretrain dir name on legacy fine-tune runs — not reliable as the source of truth)
  - inferred multiplier status: ACTIVE, FROZEN, or UNCLEAR
  - run kind: pretrain vs fine-tune (detected by `_from_` in the dir name)

Fairness audit (the reason this exists): before any cross-run comparison, confirm
the runs share a trunk LR. Fine-tune runs should read trunk ≈ 1e-5, pretrain runs
≈ 3e-4. The gate multiplier only touches gate params (which vanilla models lack),
so it never unbalances a gated-vs-vanilla comparison — the trunk column is what
must match.

Usage:
    python tools/audit_router_lr.py                        # text table to stdout
    python tools/audit_router_lr.py --csv > audit.csv      # CSV output
    python tools/audit_router_lr.py --kind finetune        # only fine-tune runs
    python tools/audit_router_lr.py --filter mismatch      # only rows where name suffix disagrees with actual

The TB-based detection is the source of truth for the multiplier. The saved-config
field exists for forensics only; the run-name suffix is informational and may lag
(especially on pre-fix fine-tune dirs whose names copied pretrain's `-rlr50.0` even
when the fine-tune itself trained at trunk LR).
"""
import argparse
import csv
import os
import re
import sys
from pathlib import Path

import torch

# Reuse the default log dir constant
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_tb import DEFAULT_LOG_DIR


RLR_RE = re.compile(r"-rlr([\d.]+)")

# We just need to know whether the tag name appears anywhere in the TB events,
# not parse the scalar values. Byte-level search on the literal tag name avoids
# parsing every protobuf Event (which is slow over Google Drive). The tag is
# encoded in the event file as a UTF-8 string with surrounding protobuf framing.
TAG_GATES = b"Params/LearningRate_Gates"
TAG_TRUNK = b"Params/LearningRate_Trunk"


def extract_rlr_from_name(name: str):
    m = RLR_RE.search(name)
    return float(m.group(1)) if m else None


def fmt_lr(x) -> str:
    return "—" if x is None else f"{x:.2e}"


def load_ckpt_info(run_dir: Path) -> dict:
    """Load run identity + LR facts from a single checkpoint read.

    Prefers latest.pt because it is the only save that persists the optimizer, and
    the optimizer's `param_groups[i]["initial_lr"]` is the only source of the actual
    trunk/gate peak LR (the saved `config` dict does not store `lr`). Falls back to
    best.pt for the config-only fields (L/D/dataset/rlr) when latest.pt is absent —
    in that case trunk_lr/gate_lr come back None.

    We read `initial_lr`, never `lr`: the latter is the cosine-decayed current value
    and would misrepresent the run's LR (CLAUDE.md "LR audit" rule).

    Returns a dict with keys: rlr, n_layer, n_embd, dataset, trunk_lr, gate_lr, src
    (any field None when unavailable; src is the filename read, or None).
    """
    info = {"rlr": None, "n_layer": None, "n_embd": None, "dataset": None,
            "trunk_lr": None, "gate_lr": None, "src": None}
    for cand in ("latest.pt", "best.pt", "best_loss.pt"):
        p = run_dir / cand
        if not p.exists():
            continue
        try:
            ckpt = torch.load(p, map_location="cpu", weights_only=False)
        except Exception:
            continue
        cfg = ckpt.get("config", {}) or {}
        info["rlr"] = cfg.get("router_lr_multiplier")
        info["n_layer"] = cfg.get("n_layer")
        info["n_embd"] = cfg.get("n_embd")
        info["dataset"] = cfg.get("dataset")
        opt = ckpt.get("optimizer") or {}
        pgs = opt.get("param_groups") or []
        if pgs:
            info["trunk_lr"] = pgs[0].get("initial_lr")   # trunk group; peak, not decayed
            if len(pgs) > 1:
                info["gate_lr"] = pgs[1].get("initial_lr")  # boosted gate group (rlr != 1)
        info["src"] = cand
        return info
    return info


def tb_has_gates_lr(run_dir: Path, chunk_size: int = 1 << 20) -> bool | None:
    """Returns True if `Params/LearningRate_Gates` tag appears in any TB event file
    in the dir, False if TB exists but the tag is absent (we also require seeing
    Params/LearningRate_Trunk so we know logging actually started), None if no
    event files at all.

    Implementation: streaming byte search over the raw event files, short-circuits
    as soon as the gates tag is found. Avoids parsing every protobuf Event, which
    is slow over Google Drive."""
    event_files = sorted(run_dir.glob("events.out.tfevents.*"))
    if not event_files:
        return None

    found_gates = False
    found_trunk = False

    for ef in event_files:
        try:
            with open(ef, "rb") as f:
                # Streaming search across chunk boundaries: keep a small tail from
                # the previous chunk so a tag spanning two chunks isn't missed.
                tail = b""
                max_tag = max(len(TAG_GATES), len(TAG_TRUNK))
                while True:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        break
                    buf = tail + chunk
                    if not found_gates and TAG_GATES in buf:
                        found_gates = True
                    if not found_trunk and TAG_TRUNK in buf:
                        found_trunk = True
                    if found_gates and found_trunk:
                        return True
                    # Keep last (max_tag - 1) bytes as tail to handle tags split across chunks
                    tail = buf[-(max_tag - 1):]
        except Exception:
            continue

    # If we saw trunk but not gates, training definitely ran without the boosted group.
    if found_trunk:
        return False
    # No trunk tag either — TB is empty/corrupt; treat as no signal.
    return None


def classify(tb_has: bool | None, cfg_rlr, name_rlr) -> str:
    if tb_has is True:
        return "ACTIVE"
    if tb_has is False:
        return "FROZEN"
    # tb_has is None → no TB; fall back to config / name
    if cfg_rlr is not None:
        return "ACTIVE_from_cfg" if cfg_rlr != 1.0 else "FROZEN_from_cfg"
    if name_rlr is not None:
        return "UNCLEAR_name_only"
    return "UNCLEAR"


def name_kind(name: str) -> str:
    return "finetune" if "_from_" in name else "pretrain"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--log-dir", type=str,
                   default=os.environ.get("OUTPUT_DIR", os.environ.get("OUT_DIR", DEFAULT_LOG_DIR)))
    p.add_argument("--csv", action="store_true", help="Emit CSV instead of text table")
    p.add_argument("--kind", choices=("pretrain", "finetune", "all"), default="all",
                   help="Filter to one run kind")
    p.add_argument("--filter", choices=("all", "mismatch", "active", "frozen", "unclear"), default="all",
                   help="Row filter. 'mismatch' = name suffix disagrees with TB-detected status.")
    p.add_argument("--quiet", action="store_true",
                   help="Suppress per-dir progress to stderr (default: show progress).")
    p.add_argument("--no-config", action="store_true",
                   help="Skip loading checkpoint configs (much faster — uses TB + name only).")
    args = p.parse_args()

    log_dir = Path(args.log_dir)
    if not log_dir.exists():
        print(f"[ERROR] Log dir not found: {log_dir}", file=sys.stderr)
        sys.exit(1)

    # First pass: enumerate eligible dirs so we can show progress meaningfully
    all_dirs = sorted(d for d in log_dir.iterdir()
                      if d.is_dir() and not d.name.startswith("."))
    eligible = [d for d in all_dirs if args.kind == "all" or name_kind(d.name) == args.kind]
    if not args.quiet:
        print(f"Scanning {len(eligible)} run dirs under {log_dir}", file=sys.stderr)

    rows = []
    for i, d in enumerate(eligible, start=1):
        if not args.quiet:
            print(f"  [{i}/{len(eligible)}] {d.name} ...", end="", flush=True, file=sys.stderr)
        kind = name_kind(d.name)

        tb_has = tb_has_gates_lr(d)
        if args.no_config:
            info = {"rlr": None, "n_layer": None, "n_embd": None, "dataset": None,
                    "trunk_lr": None, "gate_lr": None, "src": None}
        else:
            info = load_ckpt_info(d)
        cfg_rlr = info["rlr"]
        name_rlr = extract_rlr_from_name(d.name)
        status = classify(tb_has, cfg_rlr, name_rlr)
        if not args.quiet:
            print(f" {status}", file=sys.stderr)

        # Mismatch detection: name says rlr>1 but TB says frozen, or vice versa
        suggests_active = name_rlr is not None and name_rlr != 1.0
        actually_active = (tb_has is True) or (cfg_rlr is not None and cfg_rlr != 1.0)
        mismatch = (suggests_active != actually_active) and (tb_has is not None or cfg_rlr is not None)

        if args.filter == "mismatch" and not mismatch:
            continue
        if args.filter == "active" and not actually_active:
            continue
        if args.filter == "frozen" and actually_active:
            continue
        if args.filter == "unclear" and status not in ("UNCLEAR", "UNCLEAR_name_only"):
            continue

        rows.append({
            "run": d.name,
            "kind": kind,
            "L": "" if info["n_layer"] is None else f"{info['n_layer']}",
            "D": "" if info["n_embd"] is None else f"{info['n_embd']}",
            "dataset": info["dataset"] or "",
            "trunk_lr": fmt_lr(info["trunk_lr"]),
            "gate_lr": fmt_lr(info["gate_lr"]),
            "tb": {True: "yes", False: "no", None: "—"}[tb_has],
            "cfg": "" if cfg_rlr is None else f"{cfg_rlr:g}",
            "cfg_src": info["src"] or "",
            "name_rlr": "" if name_rlr is None else f"{name_rlr:g}",
            "status": status,
            "mismatch": "X" if mismatch else "",
        })

    if args.csv:
        w = csv.DictWriter(sys.stdout, fieldnames=list(rows[0].keys()) if rows else
                          ["run", "kind", "L", "D", "dataset", "trunk_lr", "gate_lr",
                           "tb", "cfg", "cfg_src", "name_rlr", "status", "mismatch"])
        w.writeheader()
        for r in rows:
            w.writerow(r)
        return

    # Text table
    if not rows:
        print("(no rows matched)")
        return

    print(f"{'KIND':<8} {'L':<4} {'D':<5} {'DATASET':<12} {'TRUNK_LR':<9} {'GATE_LR':<9} "
          f"{'STATUS':<18} {'TB':<4} {'MM':<3} RUN")
    print("-" * 130)
    for r in rows:
        print(f"{r['kind']:<8} {r['L']:<4} {r['D']:<5} {r['dataset']:<12} "
              f"{r['trunk_lr']:<9} {r['gate_lr']:<9} {r['status']:<18} {r['tb']:<4} "
              f"{r['mismatch']:<3} {r['run']}")

    # Counts at the bottom
    print()
    by_status = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    print("Summary:")
    for s in sorted(by_status):
        print(f"  {s:<20} {by_status[s]}")
    mismatches = sum(1 for r in rows if r["mismatch"])
    if mismatches:
        print(f"  {'MISMATCHES':<20} {mismatches}  (rerun with --filter mismatch to see them)")


if __name__ == "__main__":
    main()
