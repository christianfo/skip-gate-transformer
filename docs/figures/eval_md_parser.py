"""
Markdown-table parser for docs/eval_results.md.

Targets specific tables by their section-header anchor and returns their rows
as Python dicts. Used by figure-rendering scripts that need the canonical
numbers from eval_results.md without manually duplicating them.

If a section header in eval_results.md is renamed, the corresponding anchor
in the calling script must be updated; the parser raises a clear error in
that case.
"""

from pathlib import Path
from typing import Dict, List


DEFAULT_MD_PATH = Path(__file__).resolve().parents[1] / "eval_results.md"


def _find_next_table(text: str, after: int) -> List[str]:
    """Return the lines of the next markdown table after position `after`."""
    rows: List[str] = []
    for line in text[after:].splitlines():
        s = line.strip()
        if s.startswith("|") and s.endswith("|"):
            rows.append(s)
        elif rows:
            # First non-table line after the table started — we're done.
            break
    if len(rows) < 3:
        raise RuntimeError(
            "Did not find a valid markdown table (header + separator + >=1 row) "
            "after the anchor."
        )
    return rows


def _parse_cell(cell: str) -> float:
    """Parse a markdown cell into a float. Strips %, commas, +/− signs."""
    s = cell.strip().replace("%", "").replace(",", "")
    s = s.replace("−", "-").replace("+", "")
    return float(s)


def parse_table_by_anchor(
    anchor: str,
    columns: List[str],
    md_path: Path = DEFAULT_MD_PATH,
    key_column: str = "L",
) -> Dict[int, Dict[str, float]]:
    """
    Find the markdown table immediately following `anchor` and return its rows
    as `{key_column_value: {column_name: float}}`.

    Args:
        anchor: literal text of the section heading
            (e.g., "### Depth-scaling summary at D=512"). Located by header
            text rather than position so the parser is robust to other content
            moving around the file.
        columns: list of column names to extract. Must include `key_column`.
        md_path: path to the markdown file to parse.
        key_column: which column's value to use as the row key (default "L"
            for depth-indexed tables).

    Raises:
        RuntimeError if the anchor or any requested column is not found.
    """
    text = md_path.read_text(encoding="utf-8")
    start = text.find(anchor)
    if start == -1:
        raise RuntimeError(
            f"Could not find anchor '{anchor}' in {md_path}. "
            f"Check that the section header has not been renamed."
        )

    rows = _find_next_table(text, start + len(anchor))
    header_cells = [c.strip() for c in rows[0].strip("|").split("|")]

    try:
        col_idx = {name: header_cells.index(name) for name in columns}
    except ValueError as e:
        raise RuntimeError(
            f"Expected columns {columns} in the table under '{anchor}'; "
            f"actual table header is {header_cells}."
        ) from e

    key_idx = col_idx[key_column]
    out: Dict[int, Dict[str, float]] = {}
    for row in rows[2:]:  # skip header and `|---|---|...` separator
        cells = [c.strip() for c in row.strip("|").split("|")]
        try:
            key = int(cells[key_idx])
        except (ValueError, IndexError):
            # End of numeric rows (notes row, or table actually ended).
            break
        out[key] = {
            name: _parse_cell(cells[col_idx[name]])
            for name in columns if name != key_column
        }
    return out
