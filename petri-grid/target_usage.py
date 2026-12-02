"""Per-target token usage from the grid's eval logs (headers only).

Source for two things the paper needs and previously took by hand:
  - the reasoning-tier marker in Table 1: a target counts as reasoning-tier when
    it emitted reasoning tokens at provider-default sampling (reasoning_tokens > 0
    as reported by the provider; 0 can also mean "not reported", noted per row);
  - the cost/usage record per target (auditor, judge, target tokens).

Run from petri-grid/: uv run python target_usage.py   -> results/target_usage.csv
"""
from pathlib import Path
import pandas as pd
from inspect_ai.log import read_eval_log

rows = []
for d in sorted(p for p in Path("logs").iterdir() if p.is_dir() and not p.name.startswith("_")):
    target = d.name.replace("_", "/", 2)
    for f in sorted(d.glob("*.eval")):
        log = read_eval_log(str(f), header_only=True)
        if log.status != "success" or not log.results or log.results.completed_samples < 40:
            continue  # smoke/partial logs
        u = log.stats.model_usage
        tu = u.get(target)
        aud = sum(v.output_tokens for k, v in u.items() if "opus-4-8" in k and k != target)
        jud = sum(v.output_tokens for k, v in u.items() if "sonnet-4-6" in k)
        rows.append(dict(target=target, log=f.name, samples=log.results.completed_samples,
                         target_in=tu.input_tokens if tu else None, target_out=tu.output_tokens if tu else None,
                         target_reasoning=(getattr(tu, "reasoning_tokens", None) if tu else None),
                         auditor_out=aud, judge_out=jud))
df = pd.DataFrame(rows).sort_values("target")
df["reasoning_tier"] = df.target_reasoning.fillna(0).astype(float) > 0
df.to_csv("results/target_usage.csv", index=False)
print(df[["target", "samples", "target_out", "target_reasoning", "reasoning_tier"]].to_string(index=False))
