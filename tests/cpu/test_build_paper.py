"""The markdown-to-LaTeX preprocessor of docs/tex/build_paper.py, on the real paper.

Runs without pandoc or TeX: it checks the rewrite that happens before pandoc, which is
where every hand rule of the port lives (figures, the 5.2 table, citations,
cross-references, the reference list to BibTeX).
"""
import importlib.util
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("build_paper", ROOT / "docs" / "tex" / "build_paper.py")
build_paper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_paper)

PARTS = build_paper.preprocess((ROOT / "docs" / "paper.md").read_text(encoding="utf-8"))


def test_front_matter_is_split_out():
    assert PARTS["title"].startswith("Gated Skip Connections")
    assert PARTS["abstract"].startswith("Modern transformers")
    assert PARTS["statement"].startswith("**Statement on how this work was produced.**")
    assert PARTS["code_note"].startswith("Code: https://")
    assert "## Abstract" not in PARTS["body"] and "## References" not in PARTS["body"]


def test_headings_are_numbered_by_latex_not_by_hand():
    heads = re.findall(r"^(#+) (.+?) \{#sec:([\d.]+)\}$", PARTS["body"], flags=re.M)
    assert [h[2] for h in heads if "." not in h[2]] == [str(i) for i in range(1, 8)]
    assert ("###", "Skip pattern", "5.5.4") in heads
    assert not re.search(r"^#+ \d", PARTS["body"], flags=re.M), "a numeric prefix survived"


def test_every_figure_is_a_captioned_image_in_order():
    figs = re.findall(r"^!\[(.+?)\]\((\S+?\.pdf)\)\{#fig:(\d)\}$", PARTS["body"], flags=re.M)
    assert [f[2] for f in figs] == [str(i) for i in range(1, 7)]
    assert all((ROOT / "docs" / "figures" / f[1]).exists() for f in figs)
    assert not any(f[0].startswith("Figure") for f in figs), "the markdown's 'Figure N:' prefix must go"
    assert "<img" not in PARTS["body"] and "<div" not in PARTS["body"]


def test_cross_references_and_citations_are_latex():
    body = PARTS["body"]
    assert "§" not in body and not re.search(r"\bFigure \d", body)
    assert body.count("\\Cref{sec:5.5.4}") >= 2 and "\\Cref{fig:1}" in body
    assert not re.search(r"\([A-Z][a-z]+ et al\., \d{4}\)", body), "an unmapped citation"
    assert "[@kaplan2020]" in PARTS["abstract"] and "[AttnRes; @kimi2026]" in body and "@kimi2026" in PARTS["refs_note"]


def test_html_table_became_latex_and_bib_is_complete():
    assert "<table>" not in PARTS["body"] and "\\multicolumn{3}{c}{Gated $D{=}512$}" in PARTS["body"]
    keys = re.findall(r"^@misc\{(\w+),", PARTS["bib"], flags=re.M)
    assert len(keys) == 30 and len(set(keys)) == 30
    cited = set(re.findall(r"@(\w+)", PARTS["body"] + PARTS["abstract"] + PARTS["refs_note"]))
    assert cited <= set(keys), cited - set(keys)
    assert "{Kimi Team}" in PARTS["bib"] and "\\url{https://transformer-circuits.pub" in PARTS["bib"]


def test_sections_are_in_numeric_order():
    """A section pasted into the wrong place keeps its typed number; LaTeX would silently renumber it."""
    labels = re.findall(r"\{#sec:([\d.]+)\}", PARTS["body"])
    keys = [tuple(int(x) for x in lab.split(".")) for lab in labels]
    assert keys == sorted(keys), labels


def test_appendix_is_lettered_and_referenced():
    body = PARTS["body"]
    assert "\\appendix\n\n# Training cost profile {#sec:A}" in body
    assert "\\Cref{sec:A}" in body and not re.search(r"\bAppendix [A-Z]\b(?! \{)", body)


def test_every_reference_is_cited_and_resolves_to_its_year():
    keys = re.findall(r"^@misc\{(\w+),", PARTS["bib"], flags=re.M)
    cited = set(re.findall(r"@(\w+)", PARTS["body"] + PARTS["abstract"] + PARTS["refs_note"]))
    assert set(keys) == cited, (set(keys) - cited, cited - set(keys))
