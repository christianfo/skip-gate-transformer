"""Checkpoint / code compatibility (`checkpoint_compat.py`).

A checkpoint outlives the code that wrote it. These tests pin the two behaviours
that keep an old one from being loaded into a model it does not match: a config
field this code has retired is refused outright, and a field it simply does not
recognise is reported, then named again if the weights fail to load.
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from checkpoint_compat import (  # noqa: E402
    BOOKKEEPING_KEYS,
    IncompatibleCheckpoint,
    check_config,
    config_kwargs,
    load_weights,
)
from model import GPT, TransformerConfig  # noqa: E402


def _cfg(**kw):
    base = dict(vocab_size=64, n_context=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0)
    base.update(kw)
    return TransformerConfig(**base)


# --------------------------------------------------------------------------
# Retired fields
# --------------------------------------------------------------------------

def test_retired_architecture_is_refused():
    """A gated run from before embedding gates: its gate tensors carry no embedding
    row, so the model built today cannot take its weights."""
    with pytest.raises(IncompatibleCheckpoint) as exc:
        check_config({"n_layer": 64, "max_router_skip": 42,
                      "include_embedding_skip": False})
    # The message has to say what to do, not just that something is wrong.
    assert "commit" in str(exc.value)


def test_vanilla_run_from_the_same_era_still_loads():
    """Regression: every pre-embedding-gate checkpoint stores
    include_embedding_skip=False, vanilla ones included. With no skip gates there is
    no embedding gate either, so those load fine — refusing them on the field alone
    locked out the L64 and OpenWebText vanilla baselines the paper reports."""
    assert check_config({"n_layer": 64, "max_router_skip": 0,
                         "include_embedding_skip": False}) == []


def test_current_gated_checkpoint_loads():
    assert check_config({"n_layer": 64, "max_router_skip": 42,
                         "include_embedding_skip": True}) == []


def test_projection_gate_checkpoint_is_refused():
    """gate_rank > 0 means per-edge gate modules the current model does not build."""
    with pytest.raises(IncompatibleCheckpoint) as exc:
        check_config({"n_layer": 32, "max_router_skip": 21, "gate_rank": 32})
    assert "projection gates" in str(exc.value)


def test_gate_rank_zero_is_silent(capsys):
    """Every saved config carries gate_rank; at 0 it says nothing about the model."""
    assert check_config({"n_layer": 32, "max_router_skip": 21, "gate_rank": 0}) == []
    assert capsys.readouterr().out == ""


def test_source_is_named_in_the_refusal():
    with pytest.raises(IncompatibleCheckpoint) as exc:
        check_config({"max_router_skip": 42, "include_embedding_skip": False},
                     source="some/run/best.pt")
    assert "some/run/best.pt" in str(exc.value)


# --------------------------------------------------------------------------
# Unknown fields
# --------------------------------------------------------------------------

def test_known_config_reports_nothing(capsys):
    cfg = {f: getattr(_cfg(), f) for f in TransformerConfig.__dataclass_fields__}
    cfg.update({k: 0 for k in BOOKKEEPING_KEYS})   # 0: gate_rank > 0 is a refusal, tested above
    assert check_config(cfg) == []
    assert capsys.readouterr().out == ""


def test_unknown_field_is_reported_but_not_fatal(capsys):
    unknown = check_config({"n_layer": 2, "gate_temperature": 0.7, "aux_loss": True})
    assert unknown == ["aux_loss", "gate_temperature"]
    out = capsys.readouterr().out
    assert "gate_temperature" in out and "aux_loss" in out


def test_warn_false_stays_quiet(capsys):
    assert check_config({"gate_temperature": 0.7}, warn=False) == ["gate_temperature"]
    assert capsys.readouterr().out == ""


def test_config_kwargs_drops_what_the_dataclass_lost():
    kwargs = config_kwargs({"vocab_size": 64, "n_layer": 4,
                            "gate_temperature": 0.7, "run_name": "x"})
    assert kwargs == {"vocab_size": 64, "n_layer": 4}
    TransformerConfig(**kwargs)          # constructs, which is the point


# --------------------------------------------------------------------------
# Weight loading
# --------------------------------------------------------------------------

def test_matching_weights_load():
    model = GPT(_cfg())
    load_weights(model, GPT(_cfg()).state_dict())


def test_mismatch_names_the_unknown_fields():
    """The failure a reader actually hits: a config field changed the architecture,
    this code ignored it, and the weights then do not fit."""
    model = GPT(_cfg(n_layer=2))
    other = GPT(_cfg(n_layer=3)).state_dict()
    with pytest.raises(IncompatibleCheckpoint) as exc:
        load_weights(model, other, ["gate_temperature"], source="run/best.pt")
    msg = str(exc.value)
    assert "run/best.pt" in msg
    assert "gate_temperature" in msg
    assert "does not match its weights" in msg


def test_mismatch_without_unknown_fields_still_explains():
    model = GPT(_cfg(n_layer=2))
    other = GPT(_cfg(n_layer=3)).state_dict()
    with pytest.raises(IncompatibleCheckpoint) as exc:
        load_weights(model, other)
    assert "does not match its weights" in str(exc.value)


def test_original_error_is_preserved():
    """The torch message names the offending tensors; keep it for diagnosis."""
    model = GPT(_cfg(n_layer=2))
    with pytest.raises(IncompatibleCheckpoint) as exc:
        load_weights(model, GPT(_cfg(n_layer=3)).state_dict())
    assert isinstance(exc.value.__cause__, RuntimeError)
    assert "state_dict" in str(exc.value).lower() or "size mismatch" in str(exc.value).lower()


def test_strict_false_is_passed_through():
    model = GPT(_cfg())
    sd = GPT(_cfg()).state_dict()
    sd.pop(next(iter(sd)))
    result = load_weights(model, sd, strict=False)
    assert result.missing_keys
