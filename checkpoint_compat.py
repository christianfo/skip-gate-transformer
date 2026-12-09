"""Checkpoint / code compatibility checks, in one place.

A checkpoint stores the config it was trained with. When the code moves on — a
field is removed, renamed, or its meaning changes — an old checkpoint can declare
something the current model cannot reproduce. Silently ignoring that yields a
model whose architecture differs from the weights about to be loaded into it;
`load_state_dict` then fails with a wall of missing/unexpected keys that says
nothing about the cause.

Two layers, both used by `train.py`, `evaluate.py` and `sample.py`:

    check_config(cfg_dict)          refuses a checkpoint known to be unloadable,
                                    and reports fields this code does not know
    load_weights(model, sd, ...)    turns a load failure into a message that
                                    names those fields as the likely cause

Retiring a field is then one entry in RETIRED_FIELDS rather than a bespoke check
in three files.
"""

from model import TransformerConfig

# Keys that train.py saves alongside the dataclass fields. They are recipe or
# bookkeeping values, not architecture, so they are expected and not reported.
BOOKKEEPING_KEYS = {
    "batch_size",
    "gate_rank",            # retired 2026-09-21; 0 in every run the paper reports
    "dataset",
    "grad_accum_steps",
    "router_lr_multiplier",
    "run_name",
    "block_size",          # pre-`n_context` name, translated by train.py
}

# Fields this code no longer has. Each entry is a predicate over the saved config
# and what to tell whoever hits it. A predicate, not a value: a field's retired
# setting is often only incompatible in combination — a vanilla run from before
# embedding gates existed carries include_embedding_skip=False and loads fine,
# because with no skip gates there is no embedding gate either.
RETIRED_FIELDS = {
    "gate_rank": (
        lambda cfg: cfg.get("gate_rank", 0) > 0,
        "this checkpoint was trained with projection gates (gate_rank > 0), a "
        "parameterization removed on 2026-09-21. Its per-edge gate modules have no "
        "counterpart in the current model, so it cannot be loaded. Check out a "
        "commit from before that date to read it.",
    ),
    "include_embedding_skip": (
        lambda cfg: cfg.get("include_embedding_skip") is False
        and cfg.get("max_router_skip", 0) > 0,
        "this checkpoint was trained with skip gates but without embedding gates, an "
        "architecture retired on 2026-09-16 along with the flag that produced it. Its "
        "gate tensors are shaped for a model with no embedding source, so it cannot be "
        "loaded by current code. Check out a commit from before that date to read it.",
    ),
}


class IncompatibleCheckpoint(RuntimeError):
    """A checkpoint this code cannot load, with a reason worth printing."""


def check_config(cfg_dict, source="", warn=True):
    """Validate a checkpoint's saved config against what this code understands.

    Raises IncompatibleCheckpoint when the checkpoint declares a retired field at
    the value that makes it unloadable. Otherwise returns the keys this code does
    not know, having printed a warning about them: they are ignored when the model
    is built, so if they did change the architecture, the weight load is where it
    will show. Pass the result to load_weights() so a failure there can say so.
    """
    where = f"{source}: " if source else ""
    for is_incompatible, reason in RETIRED_FIELDS.values():
        if is_incompatible(cfg_dict):
            raise IncompatibleCheckpoint(f"{where}{reason}")

    known = set(TransformerConfig.__dataclass_fields__) | BOOKKEEPING_KEYS | set(RETIRED_FIELDS)
    unknown = sorted(set(cfg_dict) - known)
    if unknown and warn:
        print(f"WARNING: {where}checkpoint config has fields this code does not know: "
              f"{', '.join(unknown)}. They are ignored. If they changed the "
              f"architecture, the weight load below will fail.")
    return unknown


def config_kwargs(cfg_dict):
    """The subset of a saved config that TransformerConfig still accepts."""
    known = TransformerConfig.__dataclass_fields__
    return {k: v for k, v in cfg_dict.items() if k in known}


def load_weights(model, state_dict, unknown_keys=(), source="", strict=True):
    """model.load_state_dict, with the unknown config fields named on failure.

    A shape or key mismatch means the model that was built does not match the
    weights. When the config carried fields this code ignored, they are the first
    thing to suspect, so the error says so instead of only dumping tensor names.
    """
    try:
        return model.load_state_dict(state_dict, strict=strict)
    except RuntimeError as exc:
        where = f"{source}: " if source else ""
        hint = ""
        if unknown_keys:
            hint = (f"\n\nThe checkpoint's config declares {', '.join(unknown_keys)}, "
                    f"which this code ignored when building the model. If those fields "
                    f"changed the architecture, that is the cause — this checkpoint "
                    f"needs the version of the code that wrote it.")
        raise IncompatibleCheckpoint(
            f"{where}the model built from this checkpoint's config does not match its "
            f"weights.{hint}\n\n{exc}") from exc
