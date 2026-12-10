import argparse
import glob
import logging
import os
import struct
import warnings
from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

# Keep CLI output clean: suppress TensorFlow startup/info logs and known deprecation noise.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore", message=".*tf_record_iterator.*deprecated.*")

try:
    from tensorflow.python.framework import tensor_util
    from tensorflow.python.framework.errors_impl import DataLossError
    from tensorflow.python.summary.summary_iterator import summary_iterator
    from tensorflow.core.util.event_pb2 import Event as TFEvent
except Exception as exc:
    raise SystemExit(
        "TensorFlow is required to parse event files. Install with: pip install tensorflow"
    ) from exc

logging.getLogger("tensorflow").setLevel(logging.ERROR)


@dataclass
class RunSummary:
    run: str
    train_step: Optional[int] = None
    train_loss: Optional[float] = None
    val_step: Optional[int] = None
    val_loss: Optional[float] = None
    data_ms: Optional[float] = None
    fwd_ms: Optional[float] = None
    bwd_ms: Optional[float] = None
    opt_ms: Optional[float] = None


TRACKED_TAGS = {
    "Loss/train": "train_loss",
    "Loss/val": "val_loss",
    "Profile/Data_ms": "data_ms",
    "Profile/Forward_ms": "fwd_ms",
    "Profile/Backward_ms": "bwd_ms",
    "Profile/Optimizer_ms": "opt_ms",
}

VAL_ONLY_TRACKED_TAGS = {
    "Loss/val": "val_loss",
}

FAST_PROFILE_TRACKED_TAGS = {
    "Loss/val": "val_loss",
    "Profile/Data_ms": "data_ms",
    "Profile/Forward_ms": "fwd_ms",
    "Profile/Backward_ms": "bwd_ms",
    "Profile/Optimizer_ms": "opt_ms",
}

DEFAULT_RUNS = [
    "wikitext-103_gpt_L96_H8_emb256_steps20000",
    "wikitext-103_gpt_L96_H8_emb256_steps20000_skip47-shock0.5-rlr50.0_lres0.5",
    "wikitext-103_gpt_L96_H8_emb256_steps20000_skip48-shock0.5-rlr50.0_lres0.5",
    "wikitext-103_gpt_L96_H8_emb256_steps20000_skip64-shock0.5-rlr50.0_lres0.5",
    "wikitext-103_gpt_L96_H8_emb256_steps20000_skip96-shock0.5-rlr50.0_lres0.5",
]


def scalar_value(value):
    # Legacy scalar field (common in many TB writers)
    if getattr(value, "simple_value", None) is not None:
        return float(value.simple_value)

    # Tensor-based scalar summaries
    if hasattr(value, "tensor") and value.tensor is not None:
        arr = tensor_util.MakeNdarray(value.tensor)
        try:
            return float(arr.reshape(-1)[0])
        except Exception:
            return None

    return None


def iter_event_files(run_dir: str) -> Iterable[str]:
    pattern = os.path.join(run_dir, "events.out.tfevents.*")
    files = glob.glob(pattern)
    # Older to newer so "last seen" values represent latest logged points
    return sorted(files, key=os.path.getmtime)


# Each TFRecord: [uint64 length][uint32 len_crc][bytes data][uint32 data_crc]
# We skip CRC validation — just use length plausibility + proto parse.
_TFRECORD_HEADER = 12   # 8 (length) + 4 (crc)
_TFRECORD_FOOTER = 4    # 4 (crc)
_MAX_RECORD_BYTES = 1_000_000   # sanity cap; real events are <10 KB
_TAIL_BYTES = 512 * 1024        # initial fast window
_TAIL_WINDOWS = [512 * 1024, 2 * 1024 * 1024, 8 * 1024 * 1024, 32 * 1024 * 1024]


def _iter_tail_events(fpath: str, tail_bytes: int = _TAIL_BYTES):
    """Yield Event protos from only the last tail_bytes of a file.

    Scans forward from the tail offset to find a valid record boundary,
    then streams all remaining records. No CRC validation — proto parse
    failure advances the scan by one byte until a valid record is found.
    """
    file_size = os.path.getsize(fpath)
    offset = max(0, file_size - tail_bytes)

    with open(fpath, "rb") as fh:
        fh.seek(offset)
        buf = fh.read()

    pos = 0
    while pos + _TFRECORD_HEADER <= len(buf):
        length = struct.unpack_from("<Q", buf, pos)[0]
        record_end = pos + _TFRECORD_HEADER + length + _TFRECORD_FOOTER

        if length <= 0 or length > _MAX_RECORD_BYTES or record_end > len(buf):
            pos += 1
            continue

        data = buf[pos + _TFRECORD_HEADER: pos + _TFRECORD_HEADER + length]
        try:
            event = TFEvent()
            event.ParseFromString(data)
            yield event
            pos = record_end          # advance by full record once locked on
        except Exception:
            pos += 1


def summarize_run(base_dir: str, run: str, tracked_tags: dict) -> RunSummary:
    run_dir = os.path.join(base_dir, run)
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    files = list(iter_event_files(run_dir))
    if not files:
        raise FileNotFoundError(f"No TensorBoard event files in: {run_dir}")

    mode = "full"
    if tracked_tags is VAL_ONLY_TRACKED_TAGS:
        mode = "val-only"
    elif tracked_tags is FAST_PROFILE_TRACKED_TAGS:
        mode = "fast-profile"

    use_tail = mode != "full"

    out = RunSummary(run=run)
    best_train_step = -1
    best_val_step = -1
    best_profile_step = -1

    file_iter = reversed(files) if use_tail else files
    for fpath in file_iter:
        found_val_in_file = False
        found_complete_profile_in_file = False

        # Tail modes use adaptive windows to recover latest points even when
        # heavy scalar logging pushes them far from EOF.
        window_sizes = _TAIL_WINDOWS if use_tail else [0]

        for tail_bytes in window_sizes:
            try:
                events = _iter_tail_events(fpath, tail_bytes) if use_tail else summary_iterator(fpath)
                for event in events:
                    if not hasattr(event, "summary") or event.summary is None:
                        continue
                    step = int(getattr(event, "step", 0))
                    for value in event.summary.value:
                        tag = value.tag
                        if tag not in tracked_tags:
                            continue
                        val = scalar_value(value)
                        if val is None:
                            continue

                        if tag == "Loss/train":
                            if step >= best_train_step:
                                best_train_step = step
                                out.train_step = step
                                out.train_loss = val
                        elif tag == "Loss/val":
                            if step >= best_val_step:
                                best_val_step = step
                                out.val_step = step
                                out.val_loss = val
                            found_val_in_file = True
                        else:
                            if step > best_profile_step:
                                best_profile_step = step
                                out.data_ms = None
                                out.fwd_ms = None
                                out.bwd_ms = None
                                out.opt_ms = None
                            if step >= best_profile_step:
                                field = tracked_tags[tag]
                                setattr(out, field, val)
                                found_complete_profile_in_file = all(
                                    v is not None for v in [out.data_ms, out.fwd_ms, out.bwd_ms, out.opt_ms]
                                )
            except DataLossError:
                # Google Drive sync can leave partially written event files.
                # Keep values collected so far and continue with next file.
                continue

            if mode == "val-only" and found_val_in_file:
                break

            if mode == "fast-profile" and found_val_in_file and found_complete_profile_in_file:
                    break

            if not use_tail:
                break

    return out

def f(x: Optional[float], precision: int = 4) -> str:
    return "" if x is None else f"{x:.{precision}f}"


def _strip_common_prefix(names: List[str]) -> List[str]:
    """Return short labels with the longest common prefix removed."""
    if len(names) <= 1:
        return list(names)
    # Split on '_' boundaries so we don't cut mid-token
    prefix = os.path.commonprefix(names)
    # Walk back to the last '_' so labels don't start mid-word
    cut = prefix.rfind("_")
    trim = cut + 1 if cut >= 0 else len(prefix)
    return [n[trim:] if n[trim:] else n for n in names]


def _total_ms(s: RunSummary) -> Optional[float]:
    parts = [s.data_ms, s.fwd_ms, s.bwd_ms, s.opt_ms]
    if all(p is None for p in parts):
        return None
    return sum(p for p in parts if p is not None)


def _itps(total_ms: Optional[float]) -> str:
    if total_ms is None or total_ms <= 0:
        return ""
    return f"{1000.0 / total_ms:.2f}"


def _has_any_profile_data(summaries: List[RunSummary]) -> bool:
    for s in summaries:
        if any(v is not None for v in [s.data_ms, s.fwd_ms, s.bwd_ms, s.opt_ms]):
            return True
    return False


def _val_step_alignment_note(summaries: List[RunSummary]) -> str:
    steps = sorted({s.val_step for s in summaries if s.val_step is not None})
    if len(steps) <= 1:
        return ""
    steps_text = ", ".join(str(step) for step in steps)
    return (
        "NOTE: final validation steps differ across runs "
        f"({steps_text}). dValLoss/dLoss% compare each run's latest available checkpoint, "
        "not a common step."
    )


def _discover_runs(base_dir: str) -> List[str]:
    if not os.path.isdir(base_dir):
        return []
    runs = []
    for name in os.listdir(base_dir):
        path = os.path.join(base_dir, name)
        if os.path.isdir(path) and not name.startswith("."):
            runs.append(name)
    return sorted(runs)


def _filter_runs_by_selectors(runs: List[str], selectors: List[str]) -> List[str]:
    lowered = [s.lower() for s in selectors if s]
    if not lowered:
        return runs
    return [r for r in runs if all(sel in r.lower() for sel in lowered)]


def _print_table(summaries: List[RunSummary]) -> None:
    labels = _strip_common_prefix([s.run for s in summaries])
    baseline_val = summaries[0].val_loss if summaries else None
    baseline_total_ms = _total_ms(summaries[0]) if summaries else None
    baseline_speed = 1000.0 / baseline_total_ms if baseline_total_ms and baseline_total_ms > 0 else None

    rows = []
    for s, label in zip(summaries, labels):
        total = _total_ms(s)
        current_speed = 1000.0 / total if total and total > 0 else None
        
        delta = (
            f"{s.val_loss - baseline_val:+.4f}"
            if s.val_loss is not None and baseline_val is not None and s.run != summaries[0].run
            else ("baseline" if s.run == summaries[0].run else "")
        )
        
        loss_pct = ""
        improve_pct = ""
        if s.val_loss is not None and baseline_val is not None and s.run != summaries[0].run and baseline_val > 0:
            d_pct = ((s.val_loss - baseline_val) / baseline_val) * 100
            i_pct = -d_pct
            loss_pct = f"{d_pct:+.1f}%"
            improve_pct = f"{i_pct:+.1f}%"
        
        speed_pct = ""
        if current_speed is not None and baseline_speed is not None and s.run != summaries[0].run:
            pct = ((current_speed - baseline_speed) / baseline_speed) * 100
            speed_pct = f"{pct:+.1f}%"
        
        rows.append({
            "Run": label,
            "Step": str(s.val_step or s.train_step or ""),
            "TrainLoss": f(s.train_loss),
            "ValLoss": f(s.val_loss),
            "dValLoss": delta,
            "dLoss%": loss_pct,
            "Improve%": improve_pct,
            "Data": f(s.data_ms, 1),
            "Fwd": f(s.fwd_ms, 1),
            "Bwd": f(s.bwd_ms, 1),
            "Opt": f(s.opt_ms, 1),
            "Total(ms)": f"{total:.1f}" if total is not None else "",
            "it/s": _itps(total),
            "Speed%": speed_pct,
        })

    cols = ["Run", "Step", "TrainLoss", "ValLoss", "dValLoss", "dLoss%", "Improve%", "Data", "Fwd", "Bwd", "Opt", "Total(ms)", "it/s", "Speed%"]
    widths = {c: max(len(c), max(len(r[c]) for r in rows)) for c in cols}

    sep = "+-" + "-+-".join("-" * widths[c] for c in cols) + "-+"
    header = "| " + " | ".join(c.ljust(widths[c]) for c in cols) + " |"
    print(sep)
    print(header)
    print(sep)
    for r in rows:
        print("| " + " | ".join(r[c].ljust(widths[c]) for c in cols) + " |")
    print(sep)


def _print_markdown_table(summaries: List[RunSummary]) -> None:
    labels = _strip_common_prefix([s.run for s in summaries])
    baseline_val = summaries[0].val_loss if summaries else None
    baseline_total_ms = _total_ms(summaries[0]) if summaries else None
    baseline_speed = 1000.0 / baseline_total_ms if baseline_total_ms and baseline_total_ms > 0 else None

    rows = []
    for s, label in zip(summaries, labels):
        total = _total_ms(s)
        current_speed = 1000.0 / total if total and total > 0 else None

        delta = (
            f"{s.val_loss - baseline_val:+.4f}"
            if s.val_loss is not None and baseline_val is not None and s.run != summaries[0].run
            else ("baseline" if s.run == summaries[0].run else "")
        )

        loss_pct = ""
        improve_pct = ""
        if s.val_loss is not None and baseline_val is not None and s.run != summaries[0].run and baseline_val > 0:
            d_pct = ((s.val_loss - baseline_val) / baseline_val) * 100
            i_pct = -d_pct
            loss_pct = f"{d_pct:+.1f}%"
            improve_pct = f"{i_pct:+.1f}%"

        speed_pct = ""
        if current_speed is not None and baseline_speed is not None and s.run != summaries[0].run:
            pct = ((current_speed - baseline_speed) / baseline_speed) * 100
            speed_pct = f"{pct:+.1f}%"

        rows.append({
            "Run": label.replace("|", "\\|"),
            "Step": str(s.val_step or s.train_step or ""),
            "TrainLoss": f(s.train_loss),
            "ValLoss": f(s.val_loss),
            "dValLoss": delta,
            "dLoss%": loss_pct,
            "Improve%": improve_pct,
            "Data": f(s.data_ms, 1),
            "Fwd": f(s.fwd_ms, 1),
            "Bwd": f(s.bwd_ms, 1),
            "Opt": f(s.opt_ms, 1),
            "Total(ms)": f"{total:.1f}" if total is not None else "",
            "it/s": _itps(total),
            "Speed%": speed_pct,
        })

    cols = ["Run", "Step", "TrainLoss", "ValLoss", "dValLoss", "dLoss%", "Improve%", "Data", "Fwd", "Bwd", "Opt", "Total(ms)", "it/s", "Speed%"]
    print("| " + " | ".join(cols) + " |")
    print("| " + " | ".join(["---"] * len(cols)) + " |")
    for r in rows:
        print("| " + " | ".join(r[c] for c in cols) + " |")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Compare TensorBoard runs from event files with fast tail-parsing defaults. "
            "By default, the tool reads only Loss/val (fast mode)."
        ),
        epilog=(
            "Mode selection:\n"
            "  default / --val-only : Loss/val only (fastest)\n"
            "  --fast-profile       : Loss/val + Profile/* via tail parsing (fast)\n"
            "  --full               : Full scan for all tracked tags (slowest, most complete)\n\n"
            "Examples:\n"
            "  python tools/loss_compare.py --select L96\n"
            "  python tools/loss_compare.py --select L96 --md\n"
            "  python tools/loss_compare.py --select skip64 --fast-profile --csv\n"
            "  python tools/loss_compare.py --runs runA runB --full"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--base-dir",
        default=os.environ.get("OUTPUT_DIR", r"G:\My Drive\skip_gate_transformer_outputs"),
        help="Directory containing TensorBoard run folders (default: %(default)s)",
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="Explicit run folder names to compare (overrides built-in defaults)",
    )
    parser.add_argument(
        "--select",
        action="append",
        default=[],
        help="Filter discovered runs by case-insensitive substring match. Can be repeated.",
    )
    parser.add_argument(
        "--csv",
        action="store_true",
        help="Emit CSV instead of table output",
    )
    parser.add_argument(
        "--md",
        action="store_true",
        help="Emit a Markdown table (ignored when --csv is used)",
    )
    parser.add_argument(
        "--val-only",
        action="store_true",
        help="Explicitly select val-only mode (default behavior)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Full scan mode: parse all tracked tags including Loss/train and Profile/*",
    )
    parser.add_argument(
        "--fast-profile",
        action="store_true",
        help="Fast mode with profile columns: tail-parse Loss/val + Profile/*",
    )
    args = parser.parse_args()

    # Default to val-only for speed.
    # --full parses everything; --fast-profile tail-parses val+profile tags only.
    tracked_tags = VAL_ONLY_TRACKED_TAGS
    if args.fast_profile:
        tracked_tags = FAST_PROFILE_TRACKED_TAGS
    if args.full:
        tracked_tags = TRACKED_TAGS

    if args.runs:
        selected_runs = list(args.runs)
    else:
        selected_runs = list(DEFAULT_RUNS)

    if args.select:
        # When selectors are provided, discover all runs and filter by substring.
        discovered = _discover_runs(args.base_dir)
        selected_runs = _filter_runs_by_selectors(discovered, args.select)

    if not selected_runs:
        selectors = ", ".join(args.select) if args.select else "(none)"
        raise SystemExit(
            f"No runs matched. base-dir={args.base_dir}; select={selectors}."
        )

    summaries: List[RunSummary] = []
    errors: List[Tuple[str, str]] = []

    for run in selected_runs:
        try:
            summaries.append(summarize_run(args.base_dir, run, tracked_tags))
        except Exception as exc:
            errors.append((run, f"{type(exc).__name__}: {exc}"))

    if args.csv:
        print("Run,TrainStep,TrainLoss,ValStep,ValLoss,DataMs,FwdMs,BwdMs,OptMs")
        for s in summaries:
            print(
                f"{s.run},{s.train_step or ''},{f(s.train_loss)},{s.val_step or ''},{f(s.val_loss)},"
                f"{f(s.data_ms)},{f(s.fwd_ms)},{f(s.bwd_ms)},{f(s.opt_ms)}"
            )
        for run, msg in errors:
            print(f"{run},ERROR,{msg}")
    else:
        if summaries:
            if args.md:
                _print_markdown_table(summaries)
            else:
                _print_table(summaries)
            step_note = _val_step_alignment_note(summaries)
            if step_note:
                print(step_note)
            if not _has_any_profile_data(summaries) and tracked_tags is not VAL_ONLY_TRACKED_TAGS:
                print("NOTE: No Profile/* scalars found in selected runs. Data/Fwd/Bwd/Opt stay blank unless runs were logged with profiling enabled.")
        for run, msg in errors:
            print(f"ERROR [{run}]: {msg}")


if __name__ == "__main__":
    main()

