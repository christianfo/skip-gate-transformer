"""Build the LaTeX paper from docs/paper.md.

paper.md is the single source. This script rewrites it into pandoc-friendly markdown
(figures, the one HTML table, citations and cross-references), runs pandoc, restyles
what pandoc emits (booktabs tables, unicode, image sizing), writes refs.bib from the
paper's reference list, and compiles main.tex with latexmk.

    python docs/tex/build_paper.py            # paper_body.tex + refs.bib + main.pdf
    python docs/tex/build_paper.py --no-pdf   # the .tex and .bib only
    python docs/tex/build_paper.py --arxiv    # also arxiv.zip, the source bundle for upload

Needs pandoc and a TeX distribution with latexmk on PATH (on Windows, winget's pandoc
and MiKTeX install under %LOCALAPPDATA% and register themselves for new shells).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
SRC = DOCS / "paper.md"
BODY = HERE / "paper_body.tex"
BIB = HERE / "refs.bib"
AUTHOR = "Christian Fortini"


def which(name):
    p = shutil.which(name)
    if p:
        return p
    local = os.environ.get("LOCALAPPDATA", "")
    for cand in (Path(local) / "Pandoc" / f"{name}.exe",
                 Path(local) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64" / f"{name}.exe"):
        if cand.exists():
            return str(cand)
    sys.exit(f"{name} not found on PATH")


# ----------------------------------------------------------------------------- references

def parse_references(block):
    """'- **Key, YEAR.** Authors. *Title.* Venue. arXiv:ID. (note)' -> bib entries."""
    entries, keys = [], {}
    for line in block.split("\n"):
        m = re.match(r"- \*\*(.+?), (\d{4})\.\*\* (.+?) \*(.+?)\* ?(.*)$", line.strip())
        if not m:
            continue
        label, year, authors, title, rest = m.groups()
        first = re.split(r" et al\.| & | and ", label)[0].split()[0]
        key = re.sub(r"[^a-z]", "", first.lower()) + year
        keys[(label, year)] = key                        # the same surname can appear in two years
        corporate = ("Kimi Team", "ByteDance Seed")
        authors_bib = " and ".join(("{%s}" % a.strip()) if a.strip() in corporate else a.strip()
                                   for a in authors.rstrip(".").split(","))
        eprint = re.search(r"arXiv:(\d{4}\.\d{4,5})", rest)
        venue = rest
        venue = re.sub(r"arXiv:\d{4}\.\d{4,5}\.?", "", venue).strip()
        venue = venue.strip(" .")
        # URLs go through \url (hyperref), so their underscores survive BibTeX and TeX
        venue = re.sub(r"(https?://\S+?)(?=[.,)]?(?:\s|$))", lambda u: "\\url{" + u.group(1) + "}", venue)
        venue = re.sub(rf"\s+{year}$", "", venue)        # "ICLR 2019" prints as "ICLR, 2019" anyway
        # double braces keep the title's capitalisation through plainnat
        fields = [f"  author = {{{authors_bib}}}", f"  title = {{{{{title.rstrip('.').replace('&', chr(92) + '&')}}}}}", f"  year = {{{year}}}"]
        if venue:
            fields.append(f"  howpublished = {{{venue}}}")
        if eprint:
            fields.append(f"  eprint = {{{eprint.group(1)}}}")
            fields.append("  archivePrefix = {arXiv}")
        entries.append(f"@misc{{{key},\n" + ",\n".join(fields) + "\n}\n")
    return "\n".join(entries), keys


def cite_rewrite(text, keys):
    """(Name et al., YEAR) -> [@key]; (Tag; Name et al., YEAR) -> [Tag; @key]; Name (YEAR) -> @key."""
    by_name_year = {}
    for (label, year), key in keys.items():
        by_name_year[(re.sub(r" et al\.$", "", label), year)] = key
    names = sorted({n for n, _ in by_name_year}, key=len, reverse=True)
    alt = "|".join(re.escape(n) for n in names)

    def paren(m):
        prefix, name, year = m.group(1), m.group(2), m.group(3)
        key = by_name_year[(name, year)]
        return f"[{prefix}@{key}]" if prefix else f"[@{key}]"

    text = re.sub(rf"\((?:([A-Za-z][\w\- ]*; ))?({alt})(?: et al\.)?, (\d{{4}})\)", paren, text)
    text = re.sub(rf"\b({alt})(?: et al\.)? \((\d{{4}})\)", lambda m: "@" + by_name_year[(m.group(1), m.group(2))], text)
    return text


# ----------------------------------------------------------------------------- figures and the HTML table

def tex_escape(s):
    return s.replace("%", r"\%").replace("&", r"\&")


def html_table_to_latex(html):
    rows = re.findall(r"<tr>(.*?)</tr>", html, flags=re.S)
    body_rows = [re.findall(r"<td>(.*?)</td>", r) for r in rows if "<td>" in r]
    lines = [
        "```{=latex}",
        r"\begin{table}[H]",
        r"\centering\small",
        r"\fitwidth{\begin{tabular}{r rr rrr rrr rr}",
        r"\toprule",
        r"\multirow{2}{*}{$L$} & \multicolumn{2}{c}{Vanilla $D{=}512$} & \multicolumn{3}{c}{Gated $D{=}512$} & \multicolumn{3}{c}{Vanilla $D{=}768$} & \multicolumn{2}{c}{$\Delta$ (Gated $D{=}512$ $-$ Vanilla $D{=}768$)} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}\cmidrule(lr){7-9}\cmidrule(lr){10-11}",
        r" & F1 & EM & F1 & EM & +params & F1 & EM & +params & F1 & EM \\",
        r"\midrule",
    ]
    for r in body_rows:
        lines.append(" & ".join(tex_escape(c) for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}}", r"\end{table}", "```"]
    return "\n".join(lines)


def preprocess(md):
    # ---- front matter
    title = re.match(r"# (.+)\n", md).group(1)
    md = md[md.index("\n") + 1:]
    code_note = re.search(r"^> (Code: .+)$", md, flags=re.M).group(1)
    md = re.sub(r"^> Code: .+\n", "", md, flags=re.M)
    md = re.sub(r"^---\n", "", md, flags=re.M)
    stmt = re.search(r"\*\*Statement on how this work was produced\.\*\*.*?(?=\n\n)", md, flags=re.S).group(0)
    md = md.replace(stmt, "")
    abstract = re.search(r"## Abstract\n(.*?)(?=\n## )", md, flags=re.S).group(1).strip()
    md = re.sub(r"## Abstract\n.*?(?=\n## )", "", md, flags=re.S)

    # ---- references out, bib in
    refs = md[md.index("## References"):]
    md = md[:md.index("## References")]
    bib, keys = parse_references(refs)
    note = re.search(r"^\*(MRLA .*)\*$", refs, flags=re.M)
    refs_note = note.group(1) if note else ""

    # ---- headings: numbers off, identifiers on, one level up
    def head(m):
        hashes, num, rest = m.group(1), m.group(2), m.group(3)
        return f"{'#' * (len(hashes) - 1)} {rest} {{#sec:{num}}}"
    md = re.sub(r"^(#{2,4}) (\d+(?:\.\d+)*)\.? (.+)$", head, md, flags=re.M)
    # appendices: "## Appendix A. Title" becomes a lettered section after \appendix
    first = re.search(r"^## Appendix [A-Z]\. ", md, flags=re.M)
    if first:
        md = md[:first.start()] + "\\appendix\n\n" + md[first.start():]
        md = re.sub(r"^## Appendix ([A-Z])\. (.+)$", lambda m: f"# {m.group(2)} {{#sec:{m.group(1)}}}", md, flags=re.M)

    # ---- cross-references
    md = re.sub(r"§(\d+(?:\.\d+)*)", lambda m: r"\Cref{sec:" + m.group(1) + "}", md)
    md = re.sub(r"\bAppendix ([A-Z])\b(?! \{)", lambda m: r"\Cref{sec:" + m.group(1) + "}", md)
    # "Figure N" in prose (captions are handled below, before this would touch them)
    # ---- figures: markdown image + italic caption paragraph
    def fig(m):
        n, path, cap = m.group(1), m.group(2), m.group(3).replace("\n", " ")
        pdf = re.sub(r"\.png$", ".pdf", path)
        # bare file name: \graphicspath finds it in ../figures; blank lines around it keep it a figure
        return f"\n![{cap}]({pdf}){{#fig:{n}}}\n\n"
    md = re.sub(r"!\[Figure (\d)\]\(figures/([^)]+)\)\n\n\*Figure \d: (.*?)\*\n", fig, md, flags=re.S)
    # figure 2: the HTML block
    m = re.search(r'<div align="center"[^>]*>\s*<img src="figures/([^"]+)\.svg"[^>]*>\s*<br>\s*<em>Figure (\d): (.*?)</em>\s*</div>\s*<br>\n', md, flags=re.S)
    md = md[:m.start()] + f"\n![{m.group(3).strip()}]({m.group(1)}.pdf){{#fig:{m.group(2)}}}\n\n" + md[m.end():]
    md = re.sub(r"\bFigure (\d)\b", lambda m: r"\Cref{fig:" + m.group(1) + "}", md)
    # pandoc wants a blank line before a list; the markdown sometimes runs one straight after a paragraph
    md = re.sub(r"(?<=\S)\n(- )", lambda m: "\n\n" + m.group(1), md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    # pandoc would otherwise turn the caption's \Cref into text; captions have none left

    # ---- the one HTML table (5.2)
    m = re.search(r"<table>.*?</table>\n", md, flags=re.S)
    md = md[:m.start()] + html_table_to_latex(m.group(0)) + "\n" + md[m.end():]

    # ---- citations
    md = cite_rewrite(md, keys)
    abstract = cite_rewrite(abstract, keys)

    refs_note = cite_rewrite(refs_note, keys)
    return dict(title=title, abstract=abstract, statement=stmt, code_note=code_note,
                body=md, bib=bib, refs_note=refs_note)


# ----------------------------------------------------------------------------- after pandoc

MATH_MAP = {"−": "-", "→": r"\rightarrow ", "×": r"\times ", "Δ": r"\Delta ", "≈": r"\approx ", "≤": r"\leq ", "≥": r"\geq ", "±": r"\pm "}
TEXT_MAP = {"−": "$-$", "→": r"$\rightarrow$", "×": r"$\times$", "Δ": r"$\Delta$", "≈": r"$\approx$", "≤": r"$\leq$", "≥": r"$\geq$", "±": r"$\pm$", "§": r"\S"}


def fix_unicode(tex):
    parts = re.split(r"(\\\(.*?\\\)|\\\[.*?\\\]|\$\$.*?\$\$|\$[^$]*\$)", tex, flags=re.S)
    out = []
    for i, p in enumerate(parts):
        table = MATH_MAP if i % 2 else TEXT_MAP
        for k, v in table.items():
            p = p.replace(k, v)
        out.append(p)
    return "".join(out)


def restyle_tables(tex):
    tex = tex.replace("{\\def\\LTcaptype{none} % do not increment counter\n", "")
    tex = re.sub(r"\\begin\{longtable\}\[\]\{@\{\}(.*?)@\{\}\}",
                 lambda m: "\\begin{table}[H]\n\\centering\\small\n\\fitwidth{\\begin{tabular}{" + m.group(1) + "}", tex)
    tex = tex.replace("\\toprule\\noalign{}", "\\toprule").replace("\\midrule\\noalign{}", "\\midrule").replace("\\bottomrule\\noalign{}", "\\bottomrule")
    tex = re.sub(r"\n\\endhead\n", "\n", tex)
    tex = re.sub(r"\\bottomrule\n\\endlastfoot\n(.*?)\\end\{longtable\}\n\}", lambda m: m.group(1) + "\\bottomrule\n\\end{tabular}}", tex, flags=re.S)
    # the italic note after a table becomes its caption
    tex = re.sub(r"\\end\{tabular\}\}\n\n\\emph\{(.*?)\}\n", lambda m: "\\end{tabular}}\n\\caption*{" + m.group(1) + "}\n\\end{table}\n", tex)
    # the 5.2 raw table closes itself; attach its note the same way
    tex = re.sub(r"\\end\{tabular\}\}\n\\end\{table\}\n\n\\emph\{(.*?)\}\n", lambda m: "\\end{tabular}}\n\\caption*{" + m.group(1) + "}\n\\end{table}\n", tex)
    tex = re.sub(r"\\end\{tabular\}\}\n(?!\\caption|\\end\{table\})", lambda m: "\\end{tabular}}\n\\end{table}\n", tex)
    # the legend takes the table's width (\objcaption in main.tex); this covers the 5.2 raw table too
    tex = tex.replace("\\fitwidth{\\begin{tabular}", "\\objcaption{\\fitwidth{\\begin{tabular}")
    tex = tex.replace("\\end{tabular}}\n", "\\end{tabular}}}\n")
    return tex


def restyle_figures(tex):
    tex = re.sub(r"\\pandocbounded\{\\includegraphics\[keepaspectratio,alt=\{.*?\}\]\{(.*?)\}\}",
                 lambda m: "\\objcaption{\\includegraphics[width=\\linewidth]{" + m.group(1) + "}}", tex, flags=re.S)
    tex = tex.replace("\\begin{figure}\n\\centering", "\\begin{figure}[H]\n\\centering")
    return tex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-pdf", action="store_true")
    ap.add_argument("--arxiv", action="store_true", help="also write arxiv.zip: the source bundle arXiv takes")
    args = ap.parse_args()
    pandoc = which("pandoc")

    def md2tex(snippet):
        return subprocess.run([pandoc, "-f", "markdown+autolink_bare_uris", "-t", "latex", "--natbib", "--columns=1000",
                               "--top-level-division=section"], input=snippet, capture_output=True,
                              text=True, encoding="utf-8", check=True).stdout.strip()

    parts = preprocess(SRC.read_text(encoding="utf-8"))
    (HERE / "_body.md").write_text(parts["body"], encoding="utf-8")   # the intermediate markdown, for inspection (gitignored)
    tex = restyle_figures(restyle_tables(md2tex(parts["body"])))
    front = (f"\\title{{{parts['title']}}}\n\\author{{{AUTHOR}}}\n\\date{{}}\n\\maketitle\n\n"
             f"\\begin{{abstract}}\n{md2tex(parts['abstract'])}\n\\end{{abstract}}\n\n"
             f"\\noindent {md2tex(parts['statement'])}\n\n\\noindent {md2tex(parts['code_note'])}\n\n")
    tex = fix_unicode(front + tex)
    tail = ""
    if parts["refs_note"]:
        tail += "\n\n\\noindent\\emph{" + fix_unicode(md2tex(parts["refs_note"])) + "}\n"
    tail += "\n\\bibliographystyle{plainnat}\n\\bibliography{refs}\n"
    BODY.write_text("% Generated from docs/paper.md by docs/tex/build_paper.py. Edit the markdown, not this file.\n" + tex + tail, encoding="utf-8", newline="\n")
    BIB.write_text("% Generated from the reference list of docs/paper.md by docs/tex/build_paper.py.\n" + parts["bib"], encoding="utf-8", newline="\n")
    print(f"wrote {BODY.name} ({len(tex.splitlines())} lines) and {BIB.name} ({parts['bib'].count('@misc')} entries)")
    if args.no_pdf:
        return
    latexmk = which("latexmk")
    r = subprocess.run([latexmk, "-pdf", "-interaction=nonstopmode", "-halt-on-error", "main.tex"], cwd=HERE,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    log = (HERE / "main.log").read_text(encoding="utf-8", errors="replace") if (HERE / "main.log").exists() else ""
    errs = [l for l in log.splitlines() if l.startswith("!")]
    warns = [l for l in log.splitlines() if "Warning" in l and ("undefined" in l.lower() or "overfull" in l.lower() or "Citation" in l)]
    print("latexmk exit", r.returncode, "| errors:", len(errs), "| undefined/citation warnings:", len(warns))
    for l in errs[:10]:
        print("  ", l)
    for l in warns[:10]:
        print("  ", l)
    if r.returncode and not errs:
        print(r.stdout[-3000:])
    if args.arxiv and not r.returncode:
        import zipfile
        figs = sorted(set(re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", BODY.read_text(encoding="utf-8"))))
        zpath = HERE / "arxiv.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            for name in ("main.tex", "paper_body.tex", "refs.bib", "main.bbl"):
                z.write(HERE / name, name)
            for f in figs:
                z.write(DOCS / "figures" / f, f"figures/{f}")
        print(f"arXiv bundle: {zpath.name} ({len(figs)} figures; main.bbl included, as arXiv requires)")


if __name__ == "__main__":
    main()
