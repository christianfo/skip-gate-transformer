"""--verbose: the switch that turns the bookkeeping lines back on (backlog item 33).

Off by default, so a pasted log keeps the recipe echo, the checkpoint events and
the eval lines. The flag is not part of the run name.
"""
import shlex
import subprocess
import sys
from pathlib import Path

import train
from cli import build_parser
from run_names import run_name_from_args

GATED = ("--dataset wikitext-103 --n-layer 64 --n-embd 512 --n-head 8 --max-steps 15000 "
         "--max-skip 42 --gate-type scalar --shock-init 0.5 --learnable-residual "
         "--init-residual-scale 0.5 --gates-lr-multiplier 50.0")


def test_verbose_flag_defaults_off():
    args = build_parser().parse_args(shlex.split(GATED))
    assert args.verbose is False
    args = build_parser().parse_args(shlex.split(GATED + " --verbose"))
    assert args.verbose is True


def test_verbose_does_not_change_the_run_name():
    quiet = build_parser().parse_args(shlex.split(GATED))
    loud = build_parser().parse_args(shlex.split(GATED + " --verbose"))
    assert run_name_from_args(quiet) == run_name_from_args(loud)
    assert run_name_from_args(quiet) == "wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5"


def test_evaluate_has_the_same_flag():
    # evaluate.py builds its parser inside main(), so the real parser is reached through --help.
    out = subprocess.run([sys.executable, "evaluate.py", "--help"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[2])
    assert out.returncode == 0, out.stderr
    assert "--verbose" in out.stdout and "--quiet" in out.stdout


def test_vprint_is_silent_unless_verbose(capsys, monkeypatch):
    monkeypatch.setattr(train, "VERBOSE", False)
    train.vprint("hidden")
    assert capsys.readouterr().out == ""
    monkeypatch.setattr(train, "VERBOSE", True)
    train.vprint("shown")
    assert capsys.readouterr().out == "shown\n"
