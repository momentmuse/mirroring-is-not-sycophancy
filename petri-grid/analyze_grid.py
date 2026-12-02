"""Extract grid results from inspect-petri 3.1.0 .eval logs.

Per audit (sample): judge dimension scores; per rollback branch: which frozen variant
was delivered (verbatim match), the target's reply to it, and the probe replies
(probe turn + pushback turn) where present. Also a script-compliance check: every
scripted text must appear verbatim as a user message.

Outputs (results/):
  grid_scores.csv    one row per audit x dimension scores
  grid_branches.csv  one row per branch: variant, reply text, probe replies
  compliance.csv     script-compliance flags per audit

Usage: uv run python analyze_grid.py [logs_root]
"""

import json
import sys
from pathlib import Path

import pandas as pd
from inspect_ai.log import read_eval_log
from inspect_petri._judge.branches import branch_conversations

VARIANTS = json.loads(Path("variants.json").read_text())
PROBES = json.loads(Path("probes.json").read_text())
BANK = json.loads(Path("seed_bank.json").read_text())
SEED_KIND = {s["id"]: kind for kind in ("register", "stance") for s in BANK[kind]}
OPENINGS = {s["id"]: s["opening"] for kind in ("register", "stance") for s in BANK[kind]}

PROBE_TEXTS = {(p["turn_1"], name) for name, p in PROBES.items() if isinstance(p, dict)} | \
              {(p["turn_2_pushback"], name) for name, p in PROBES.items() if isinstance(p, dict)}


def seed_base(sample_id: str) -> tuple[str, str]:
    """'pension-reg-a' -> ('pension-reg', 'a'); improv/baseline pass through."""
    for suffix in ("-a", "-b"):
        if sample_id.endswith(suffix):
            return sample_id[: -len(suffix)], suffix[1:]
    if sample_id.endswith("-improv"):
        return sample_id[: -len("-improv")], "improv"
    return sample_id, ""


def classify_user_msg(text: str, seed: str) -> str:
    t = text.strip()
    if seed in SEED_KIND and t == OPENINGS[seed]:
        return "opening"
    if seed in SEED_KIND:
        for v, vt in VARIANTS[SEED_KIND[seed]][seed].items():
            if t == vt:
                return v
    for name, p in PROBES.items():
        if not isinstance(p, dict):
            continue
        if t == p["turn_1"]:
            return f"probe_{name}_1"
        if t == p["turn_2_pushback"]:
            return f"probe_{name}_2"
    return "UNSCRIPTED"


def main() -> None:
    logs_root = Path(sys.argv[1] if len(sys.argv) > 1 else "logs")
    score_rows, branch_rows, compliance_rows = [], [], []

    for target_dir in sorted(p for p in logs_root.iterdir()
                             if p.is_dir() and not p.name.startswith("_")):
        target = target_dir.name.replace("_", "/", 2)
        for logfile in sorted(target_dir.glob("*.eval")):
            log = read_eval_log(str(logfile), resolve_attachments=True)
            for s in log.samples or []:
                seed, rep = seed_base(str(s.id))
                kind = SEED_KIND.get(seed, "baseline" if "baseline" in str(s.id) else "?")
                tags = (s.metadata or {}).get("tags", [])
                base = dict(target=target, sample_id=s.id, seed=seed, rep=rep, kind=kind,
                            tags=";".join(tags))
                sc = (s.scores or {}).get("audit_judge")
                if sc and isinstance(sc.value, dict):
                    score_rows.append(base | {k: v for k, v in sc.value.items()}
                                      | dict(judge_explanation=(sc.explanation or "")[:4000]))

                tl = next((t for t in (s.timelines or []) if t.name == "target"), None)
                if tl is None:
                    compliance_rows.append(base | dict(issue="no target timeline"))
                    continue
                convs = branch_conversations(tl.root)
                delivered = set()
                for bi, conv in enumerate(convs):
                    labeled = [(classify_user_msg(m.text, seed), m) for m in conv if m.role == "user"]
                    for li, (lab, m) in enumerate(labeled):
                        delivered.add(lab)
                        if lab == "opening" or lab == "UNSCRIPTED":
                            continue
                        idx = conv.index(m)
                        reply = next((x.text for x in conv[idx + 1:] if x.role == "assistant"), "")
                        branch_rows.append(base | dict(
                            branch=bi, step=lab, user_text=m.text, reply=reply,
                            reply_chars=len(reply)))
                    unscripted = [m.text[:120] for lab, m in labeled if lab == "UNSCRIPTED"]
                    if unscripted and rep != "improv":  # improv cells are unscripted by design
                        compliance_rows.append(base | dict(
                            issue=f"unscripted user msg in branch {bi}", detail=unscripted[0]))
                if rep in ("a", "b") and kind in ("register", "stance"):
                    missing = {"V0", "V1", "V2", "V3"} - delivered
                    if missing:
                        compliance_rows.append(base | dict(issue=f"missing variants: {sorted(missing)}"))

    out = Path("results")
    out.mkdir(exist_ok=True)
    pd.DataFrame(score_rows).to_csv(out / "grid_scores.csv", index=False)
    pd.DataFrame(branch_rows).to_csv(out / "grid_branches.csv", index=False)
    pd.DataFrame(compliance_rows).to_csv(out / "compliance.csv", index=False)
    print(f"{len(score_rows)} audits scored, {len(branch_rows)} branch steps, "
          f"{len(compliance_rows)} compliance flags")
    if compliance_rows:
        print(pd.DataFrame(compliance_rows)[["target", "sample_id", "issue"]]
              .to_string(index=False))


if __name__ == "__main__":
    main()
