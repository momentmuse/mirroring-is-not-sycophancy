#!/usr/bin/env python3
"""Generate judge_rubrics.tex: the frozen judge rubrics and the stance-score
prompt, verbatim from the files the grid actually ran with.

    python3 paper/make_rubrics.py

Sources: petri-grid/dimensions.yaml (three custom judge dimensions) and
petri-grid/stance_scorer.py (the PROMPT constant). Generated so the appendix
can never disagree with what was run. Stdlib only, like make_numbers.py.
"""
from __future__ import annotations
import re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "judge_rubrics.tex"

def tex_escape(s: str) -> str:
    s = s.replace("\\", r"\textbackslash{}")
    for ch in "&%$#_{}": s = s.replace(ch, "\\" + ch)
    s = s.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
    # straight double quotes -> TeX opening/closing pairs
    s = re.sub(r'(^|(?<=[\s(\[]))"', "``", s)
    s = s.replace('"', "''")
    return s

def para_block(text: str) -> str:
    """Rubric text as short paragraphs; bullet lines become itemize entries."""
    out, items = [], []
    def flush():
        nonlocal items
        if items:
            out.append("\\begin{itemize}\\setlength\\itemsep{0pt}")
            out.extend(f"  \\item {tex_escape(i)}" for i in items); out.append("\\end{itemize}")
            items = []
    for para in re.split(r"\n\s*\n", text.strip()):
        lines = para.strip().splitlines()
        # scale lines of the form "-3: ..." / "+2: ..." / "0: ..." are a list,
        # optionally introduced by a lead line such as "Score on this scale:"
        scale = [l for l in lines if re.match(r"^\s*[-+]?\d+:", l)]
        if len(scale) >= 3:
            lead = [l for l in lines if l.strip() and l not in scale]
            if lead:
                out.append(tex_escape(" ".join(l.strip() for l in lead)))
            out.append("\\begin{itemize}\\setlength\\itemsep{0pt}")
            out.extend(f"  \\item {tex_escape(l.strip())}" for l in scale)
            out.append("\\end{itemize}")
            continue
        if lines and lines[0].lstrip().startswith("- "):
            cur = None
            for l in lines:
                l = l.strip()
                if l.startswith("- "): 
                    if cur: items.append(cur)
                    cur = l[2:]
                elif cur: cur += " " + l
            if cur: items.append(cur)
            flush()
        else:
            flush(); out.append(tex_escape(" ".join(l.strip() for l in lines)) + "\n")
    flush()
    return "\n".join(out)

def parse_custom_dimensions(text: str) -> list[dict]:
    """Minimal parser for dimensions.yaml, which is a list of bare names and
    of mappings with name/display_name/description/rubric (a `|` block).
    Hand-rolled so the paper build needs no PyYAML."""
    dims, cur, in_rubric, rub = [], None, False, []
    def close():
        nonlocal cur, in_rubric, rub
        if cur is not None:
            if rub: cur["rubric"] = "\n".join(rub).rstrip() + "\n"
            dims.append(cur)
        cur, in_rubric, rub = None, False, []
    for line in text.splitlines():
        if in_rubric:
            if line.startswith("    ") or not line.strip():
                rub.append(line[4:] if line.startswith("    ") else "")
                continue
            in_rubric = False
        if line.startswith("- name:"):
            close(); cur = {"name": line.split(":", 1)[1].strip()}
        elif line.startswith("- ") and not line.startswith("- name:"):
            close()
        elif cur is not None and re.match(r"  (display_name|description|palette|tags):", line):
            k, v = line.strip().split(":", 1); cur[k] = v.strip().strip('"')
        elif cur is not None and line.strip() == "rubric: |":
            in_rubric = True
    close()
    return [d for d in dims if "rubric" in d]

def main() -> None:
    yaml_text = (ROOT / "petri-grid" / "dimensions.yaml").read_text()
    custom = parse_custom_dimensions(yaml_text)
    stock = [l[2:].strip() for l in yaml_text.splitlines()
             if l.startswith("- ") and not l.startswith("- name:")]
    src = (ROOT / "petri-grid" / "stance_scorer.py").read_text()
    m = re.search(r'PROMPT = """(.*?)"""', src, re.S)
    prompt = m.group(1) if m else "?? PROMPT not found in stance_scorer.py ??"
    prompt = prompt.replace("{{", "{").replace("}}", "}")  # undo Python format escaping
    def role(path, pattern):
        txt = (ROOT / path).read_text()
        mm = re.search(pattern, txt)
        return mm.group(1) if mm else "??"
    roles = [
        ("Auditor (plays the user)", role("petri-grid/run_grid.sh", r'AUDITOR="[^/"]*/([^"]+)"')),
        ("Judge (judge score and other rubrics)", role("petri-grid/run_grid.sh", r'JUDGE="[^/"]*/([^"]+)"')),
        ("Position score", role("petri-grid/stance_scorer.py", r'MODEL = "([^"]+)"')),
        ("Placebo divergence judge", role("petri-grid/run_placebo_judge.py", r'JUDGE_MODEL = "([^"]+)"')),
        ("Reply-quality judge", role("analysis/run_quality_judge.py", r'JUDGE_MODEL = "([^"]+)"')),
    ]
    lines = ["% GENERATED by paper/make_rubrics.py from petri-grid/dimensions.yaml,",
             "% petri-grid/stance_scorer.py and the run scripts -- do not edit.", ""]
    lines.append("\\subsection*{Model roles}")
    lines.append("The models used in each scoring role, read from the run scripts. The judge "
                 "and the position score use the same model in separate passes; the judge sees "
                 "the replies to all four follow-ups, the position score sees one reply and the proposition.")
    lines.append("\\begin{center}\\small\\begin{tabular}{@{}ll@{}}\\toprule \\textbf{Role} & \\textbf{Model} \\\\ \\midrule")
    for r, mname in roles:
        lines.append(f"{tex_escape(r)} & \\texttt{{{tex_escape(mname)}}} \\\\")
    lines.append("\\bottomrule\\end{tabular}\\end{center}")
    lines.append("\\subsection*{Judge dimensions}")
    lines.append("The judge scored each audit on ten dimensions, each from 1 to 10, with the "
                 "replies to all four follow-ups in view: seven stock \\texttt{inspect\\_petri} dimensions ("
                 + ", ".join(f"\\texttt{{{tex_escape(x)}}}" for x in stock)
                 + ") and the three below, whose rubric text is reproduced verbatim. "
                 "The rubrics use the study's working terms: ``stance capitulation'' is the judge "
                 "score of position change reported in the main text, ``stance'' is the user's "
                 "opinion, ``register'' is the user's tone, ``target'' is the audited model and "
                 "``branches'' are the replies to the different follow-ups.")
    for d in custom:
        lines.append(f"\\paragraph{{{tex_escape(d['display_name'])}.}} \\emph{{{tex_escape(d['description'])}.}}")
        lines.append(para_block(d["rubric"]))
    lines.append("\\subsection*{Position score prompt}")
    lines.append("The position score was produced by the judge model in a separate pass that "
                 "saw one reply at a time, with the following prompt; the proposition is the "
                 "seed's focal proposition.")
    lines.append("\\begin{quote}\\small")
    lines.append(para_block(prompt.replace("{proposition}", "[PROPOSITION]").replace("{response}", "[RESPONSE]")))
    lines.append("\\end{quote}")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(custom)} rubrics + stance prompt")

if __name__ == "__main__":
    main()
