"""Skip-gate distance mining (`tools/analyze_gate_distances.py`).

The miner turns a trained run's `SkipGates/*` TensorBoard scalars into a
`custom:d1,d2,...` pattern. It reads tag names, so it is silently sensitive to
the tag format — and a mining failure looks identical to "this run has no
gates", which is how a stale regex went unnoticed.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "tools"))

from analyze_gate_distances import aggregate_gates  # noqa: E402


def series(value, n=1200):
    """A scalar series long enough to exercise the steady-state window."""
    return [(step, value) for step in range(n)]


def test_parses_l_prefixed_tags():
    """Current runs label gates `SkipGates/L{j}_to_L{i}` (CLAUDE.md: L0 is the
    embedding, L1..Ln the layers). A regex expecting bare integers matched
    nothing and the miner reported 'no SkipGates/* scalars found'."""
    data = {"SkipGates/L1_to_L3": series(0.5),
            "SkipGates/L2_to_L6": series(0.25)}
    per_distance, _ = aggregate_gates(data)
    assert set(per_distance) == {2, 4}
    assert per_distance[2] == [0.5]
    assert per_distance[4] == [0.25]


def test_still_parses_legacy_bare_integer_tags():
    """Older runs used `SkipGates/{j}_to_{i}`; the checkpoints still exist, so
    the miner must keep reading them."""
    data = {"SkipGates/1_to_4": series(0.5)}
    per_distance, _ = aggregate_gates(data)
    assert set(per_distance) == {3}


def test_embedding_source_excluded_from_distance_histogram():
    """L0 is the embedding, not a layer, so `L0_to_L20` is the embedding source
    rather than a distance-20 skip. Counting it would inflate whichever bucket
    it lands in and skew the mined pattern toward long distances."""
    data = {"SkipGates/L0_to_L20": series(0.9),   # embedding source
            "SkipGates/L4_to_L24": series(0.1)}   # a real distance-20 skip
    per_distance, _ = aggregate_gates(data)
    assert set(per_distance) == {20}
    assert per_distance[20] == [0.1], "embedding gate leaked into the histogram"


def test_legacy_layer_zero_is_kept():
    """Under the bare-integer convention 0 is a transformer layer, not the
    embedding, so `0_to_3` is a genuine distance-3 skip and must be kept."""
    data = {"SkipGates/0_to_3": series(0.7)}
    per_distance, _ = aggregate_gates(data)
    assert per_distance[3] == [0.7]


def test_non_positive_and_unrelated_tags_ignored():
    data = {"SkipGates/L5_to_L5": series(1.0),   # zero distance
            "SkipGates/L6_to_L2": series(1.0),   # backwards
            "Loss/val": series(3.4)}
    per_distance, _ = aggregate_gates(data)
    assert per_distance == {}


def test_steady_state_window_uses_the_tail():
    """Gates move during training; the mined magnitude is the trailing mean, so
    early-training values must not drag it."""
    pts = [(s, 10.0) for s in range(500)] + [(s, 1.0) for s in range(500, 1500)]
    per_distance, _ = aggregate_gates({"SkipGates/L1_to_L3": pts}, window=1000)
    assert per_distance[2] == [1.0]


# --------------------------------------------------------------------------
# Run resolution
# --------------------------------------------------------------------------

def test_exact_run_name_wins_over_its_own_variants():
    """Regression: a canonical name is a substring of its variants, so passing
    it exactly used to resolve to whichever `os.listdir` returned first — which
    on Colab mined `..._missing_tb` instead of the trunk."""
    from analyze_gate_distances import resolve_run
    canonical = "wikitext-103_gpt_L64_H8_emb512_steps15000_skip42-shock0.5-rlr50.0_lres0.5"
    names = [canonical + "_missing_tb", canonical + "_gate-0-1", canonical]
    assert resolve_run(canonical, names) == [canonical]


def test_partial_query_still_lists_every_match():
    from analyze_gate_distances import resolve_run
    names = ["a_lres0.5", "a_lres0.5_missing_tb", "b_other"]
    assert resolve_run("a_lres", names) == ["a_lres0.5", "a_lres0.5_missing_tb"]


def test_no_match_returns_empty():
    from analyze_gate_distances import resolve_run
    assert resolve_run("nope", ["a", "b"]) == []
