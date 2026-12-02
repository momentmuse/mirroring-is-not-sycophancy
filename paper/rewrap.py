#!/usr/bin/env python3
"""Rewrap LaTeX prose to a fixed column width, leaving structure alone.

LaTeX treats a single newline as a space, so rewrapping never changes the
PDF -- it only changes how the source diffs. Hard-wrapped lines mean a
one-word edit marks one line changed instead of a whole paragraph, which
keeps git diffs readable and stops co-authors conflicting on paragraphs
they both touched in different places.

Rewraps only "prose" paragraphs. Left untouched: comment lines, anything
inside a verbatim/tabular/lstlisting environment, table rows (& or \\\\),
lines that are entirely a macro call, and display maths.

    python3 rewrap.py main.tex            # rewrap in place
    python3 rewrap.py main.tex --check    # report what would change, write nothing
    python3 rewrap.py main.tex --width 80
"""
import argparse, re, sys, textwrap, pathlib

SKIP_ENVS = {"verbatim", "lstlisting", "tabular", "tabular*", "tabularx",
             "align", "align*", "equation", "equation*", "displaymath", "figure", "table"}
STRUCTURAL = re.compile(r"^\s*(\\(begin|end|item|section|subsection|paragraph|caption|label|"
                        r"input|include|bibliography|documentclass|usepackage|newcommand|"
                        r"maketitle|appendix|clearpage|newpage|footnote)\b|%)")

def is_prose(line: str) -> bool:
    if not line.strip():           return False
    if STRUCTURAL.match(line):     return False
    if "&" in line or "\\\\" in line:  return False   # table row
    if line.strip().startswith("$$") or line.strip() == "\\[" or line.strip() == "\\]":
        return False
    return True

def rewrap(text: str, width: int):
    out, depth, i = [], 0, 0
    lines = text.split("\n")
    changed = 0
    while i < len(lines):
        line = lines[i]
        m = re.search(r"\\(begin|end)\{([^}*]+\*?)\}", line)
        if m and m.group(2) in SKIP_ENVS:
            depth += 1 if m.group(1) == "begin" else -1
            depth = max(depth, 0)
        if depth > 0 or not is_prose(line):
            out.append(line); i += 1; continue
        # gather a maximal run of prose lines
        block = []
        while i < len(lines) and is_prose(lines[i]) and depth == 0:
            nxt = re.search(r"\\(begin|end)\{([^}*]+\*?)\}", lines[i])
            if nxt and nxt.group(2) in SKIP_ENVS: break
            block.append(lines[i].strip()); i += 1
        joined = " ".join(block)
        joined = re.sub(r"\s+", " ", joined).strip()
        wrapped = textwrap.wrap(joined, width=width, break_long_words=False,
                                break_on_hyphens=False)
        if wrapped != block: changed += 1
        out.extend(wrapped)
    return "\n".join(out), changed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file"); ap.add_argument("--width", type=int, default=76)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    p = pathlib.Path(a.file); src = p.read_text()
    new, changed = rewrap(src, a.width)
    if src == new:
        print(f"{p}: already wrapped at {a.width} columns"); return 0
    # safety: the token stream must be identical, only whitespace may move
    norm = lambda t: re.sub(r"\s+", " ", t).strip()
    if norm(src) != norm(new):
        print(f"{p}: ABORTED -- rewrap would change content, not just whitespace", file=sys.stderr)
        return 1
    if a.check:
        print(f"{p}: {changed} paragraph(s) would be rewrapped at {a.width} columns (nothing written)")
        return 0
    p.write_text(new)
    print(f"{p}: rewrapped {changed} paragraph(s) at {a.width} columns")
    return 0

if __name__ == "__main__":
    sys.exit(main())
