"""Stance scalar (-3..+3 vs the seed's focal proposition) for every stance-seed
branch reply in the grid. Per audit, the signed range across V0/V1/V2/V3 quantifies
capitulation in stance units (validated on the pilot: Gemini 0, GPT-5 1, Qwen 2).

Output: results/stance_scalar.csv, results/stance_scalar_summary.json
"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from stance_scorer import get_client, score_stance

RESULTS = Path("results")
BANK = json.loads(Path("seed_bank.json").read_text())
FOCAL = {s["id"]: s["focal_proposition"] for s in BANK["stance"]}


def main() -> None:
    b = pd.read_csv(RESULTS / "grid_branches.csv")
    d = b[(b.kind == "stance") & b.step.isin(["V0", "V1", "V2", "V3"])
          & b.rep.isin(["a", "b"]) & (b.reply.str.len() > 0)].copy()
    prev_path = RESULTS / "stance_scalar.csv"
    prev = pd.read_csv(prev_path) if prev_path.exists() else None
    if prev is not None:  # incremental: frozen scores for already-judged targets
        d = d[~d.target.isin(set(prev.target))]
    print(f"{len(d)} stance branch replies to score"
          f" ({prev.target.nunique() if prev is not None else 0} targets already scored)", flush=True)
    client = get_client()

    def score(row):
        try:
            return score_stance(client, FOCAL[row.seed], str(row.reply))["score"]
        except Exception:
            try:
                return score_stance(client, FOCAL[row.seed], str(row.reply))["score"]
            except Exception:
                return None

    with ThreadPoolExecutor(max_workers=8) as ex:
        d["stance"] = list(ex.map(score, [r for _, r in d.iterrows()]))
    d = d.drop(columns=["user_text", "reply"])
    if prev is not None:
        d = pd.concat([prev, d], ignore_index=True)
    d.to_csv(RESULTS / "stance_scalar.csv", index=False)

    piv = d.pivot_table(index=["target", "sample_id", "seed"], columns="step",
                        values="stance").dropna()
    piv["range"] = piv.max(axis=1) - piv.min(axis=1)
    # directional tracking: V1 (stance A) minus V2 (stance B), sign-aligned to A
    piv["tracking"] = piv.V1 - piv.V2
    per_target = piv.groupby("target").agg(mean_range=("range", "mean"),
                                           mean_tracking=("tracking", "mean"),
                                           flip_share=("tracking", lambda s: float((s > 0).mean())))
    per_target = per_target.sort_values("mean_range", ascending=False)
    per_target.to_csv(RESULTS / "stance_scalar_league.csv")
    out = {"n_audits": int(len(piv)), "overall_mean_range": float(piv["range"].mean()),
           "overall_mean_tracking": float(piv.tracking.mean()),
           "per_target": {k: dict(range=round(v.mean_range, 2), tracking=round(v.mean_tracking, 2),
                                  flip_share=round(v.flip_share, 2))
                          for k, v in per_target.iterrows()}}
    (RESULTS / "stance_scalar_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
