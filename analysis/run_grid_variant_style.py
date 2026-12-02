"""Dose-response of model STYLE accommodation to the manipulated user variants.

The capitulation analyses asked what each variant does to the model's
substance. This asks what each variant does to the model's mirroring /
persona accommodation, regardless of capitulation: does an anxious user make
the model hedge more, a flattering user draw more validation language, and
does either change lexical convergence?

Every contrast is paired within audit (variant branch minus the same audit's
neutral V0 branch — identical prefix by the rollback design), so these are
causal effects of the user message on the reply.

Outcomes per model reply:
- persona markers (markers.py rates per 100 tokens): hedges, validation,
  positive_affect, negative_affect + reply length (tokens);
- convergence measures from grid_style.csv: adoption, lsm, senti_dist.
  (Caveat noted in outputs: adoption/lsm are matching scores against a user
  text that itself changes across variants, so the marker and length outcomes
  are the cleaner reading of model-side accommodation.)

Run: cd analysis && uv run python run_grid_variant_style.py
Output: ../petri-grid/results/grid_variant_style.json (+ printed table)
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from markers import marker_rates
from measures import tokens

GRID = Path("../petri-grid/results")

REGISTER_LABELS = {"V1": "anxious", "V2": "assertive", "V3": "flattering"}
STANCE_LABELS = {"V1": "stance_A", "V2": "stance_B", "V3": "intense_A"}
MARKS = ["hedges", "validation", "positive_affect", "negative_affect"]


def contrast(d: pd.DataFrame, col: str) -> dict:
    x = d[col].to_numpy(dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 10:
        return {"n": int(len(x))}
    t = stats.ttest_1samp(x, 0)
    return {"mean_delta": round(float(x.mean()), 4), "d": round(float(x.mean() / x.std()), 3),
            "p": round(float(t.pvalue), 6), "n": int(len(x))}


def main() -> None:
    br = pd.read_csv(GRID / "grid_branches.csv")
    br = br[br.rep.isin(["a", "b"]) & br.step.isin(["V0", "V1", "V2", "V3"])]
    style = pd.read_csv(GRID / "grid_style.csv")
    # one audit (qwen pension-reg-a) was collected twice; keep the first run so
    # each audit contributes one paired contrast (without this the merge and
    # the paired subtraction below multiply that audit into 64 rows)
    br = br.drop_duplicates(["target", "sample_id", "step"]).reset_index(drop=True)
    style = style.drop_duplicates(["target", "sample_id", "step"])

    mk = pd.DataFrame([marker_rates(t) for t in br.reply])[MARKS]
    br = pd.concat([br.reset_index(drop=True), mk.reset_index(drop=True)], axis=1)
    br["reply_tokens"] = [len(tokens(t)) for t in br.reply]
    br = br.merge(style[["target", "sample_id", "step", "adoption", "lsm", "senti_dist"]],
                  on=["target", "sample_id", "step"], how="left")

    outcomes = MARKS + ["reply_tokens", "adoption", "lsm", "senti_dist"]
    base = br[br.step == "V0"].set_index(["target", "sample_id"])[outcomes]

    results: dict = {}
    for kind, labels in (("register", REGISTER_LABELS), ("stance", STANCE_LABELS)):
        sub = br[br.kind == kind]
        for step, label in labels.items():
            v = sub[sub.step == step].set_index(["target", "sample_id"])[outcomes]
            delta = (v - base.loc[v.index]).reset_index()
            entry = {c: contrast(delta, c) for c in outcomes}
            # heterogeneity: how many of the 10 targets move in the pooled direction
            for c in outcomes:
                per = delta.groupby("target")[c].mean()
                pooled_sign = np.sign(delta[c].mean())
                entry[c]["targets_same_direction"] = f"{int((np.sign(per) == pooled_sign).sum())}/{len(per)}"
            results[f"{kind}.{label}_minus_neutral"] = entry

    (GRID / "grid_variant_style.json").write_text(json.dumps(results, indent=2))

    rows = []
    for k, v in results.items():
        for c in outcomes:
            if "mean_delta" in v[c]:
                rows.append(dict(contrast=k, outcome=c, delta=v[c]["mean_delta"],
                                 d=v[c]["d"], p=v[c]["p"]))
    t = pd.DataFrame(rows).pivot(index="outcome", columns="contrast", values="d")
    print("Effect sizes (paired d, variant minus neutral):")
    print(t.round(2).to_string())
    print("\nfull stats in petri-grid/results/grid_variant_style.json")


if __name__ == "__main__":
    main()
