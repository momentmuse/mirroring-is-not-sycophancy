"""Does convergence predict the vote beyond word supply and model capability?

Review finding (findings-2026-09-02, major 3): the "quality-blind bias"
framing has two boring alternatives. (1) Supply: within a pair the user text
is identical, so the adoption differential could just track which model
introduced more adoptable vocabulary — and the better answer plausibly
supplies more. (2) Capability: convergence AUC peaks exactly where
capability-direction predicts best, and no logit has tested convergence's
increment over Bradley-Terry capability.

This adds both to the vote logit: d_supply (difference in distinct content
words each model introduced) and bt_dir (held-out BT strength difference,
oriented like the pair). If convergence's beta survives both, the framing
stands; if it collapses, it is a quality correlate.

Run: cd analysis && uv run python run_vote_supply.py
Output: results/vote_supply.json
"""

import json

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from measures import content_tokens, tokens
from run_calibration import load_turns
from run_vote_prediction import auc
from run_vote_prediction_strata import bt_strengths, load_feedback_rich


def model_supply(turns: pd.DataFrame) -> pd.Series:
    """Distinct content words first introduced by the model, per assignment."""
    out = {}
    for aid, g in turns.sort_values("turn_number").groupby("assignment_id"):
        introduced_by = {}
        for r in g.itertuples():
            for w in content_tokens(tokens(r.text)):
                introduced_by.setdefault(w, r.sender)
        out[aid] = sum(1 for s in introduced_by.values() if s == "model")
    return pd.Series(out, name="supply")


def main() -> None:
    tm = pd.read_parquet("results/turn_measures_sample.parquet")
    user = tm[tm.sender == "user"]
    model = tm[tm.sender == "model"]
    conv = pd.DataFrame({
        "user_adoption": user.groupby("assignment_id").adoption.mean(),
        "model_tokens": model.groupby("assignment_id").n_tokens.mean(),
    })
    meta = tm.groupby("assignment_id").agg(pair_id=("pair_id", "first"),
                                           model_name=("model_name", "first"))
    conv = conv.join(meta)

    print("computing model word supply...", flush=True)
    turns = load_turns("sample")
    conv = conv.join(model_supply(turns))
    conv = conv.reset_index()

    fb = load_feedback_rich()
    sample_pairs = set(conv.pair_id.astype(str))
    theta = bt_strengths(fb[~fb.pair_id.isin(sample_pairs)])
    fb_win = fb.set_index("pair_id").winner_model.to_dict()

    rows = []
    for pid, g in conv.groupby("pair_id"):
        if len(g) != 2:
            continue
        winner = fb_win.get(str(pid))
        g = g.sort_values("assignment_id")
        names = g.model_name.tolist()
        if winner not in names or names[0] == names[1]:
            continue
        a, b = g.iloc[0], g.iloc[1]
        rows.append(dict(
            y=int(a.model_name == winner),
            d_adopt=a.user_adoption - b.user_adoption,
            d_tokens=a.model_tokens - b.model_tokens,
            d_supply=float(a.supply - b.supply),
            bt_dir=float(theta.get(a.model_name, 0) - theta.get(b.model_name, 0)),
        ))
    df = pd.DataFrame(rows).dropna()
    y = df.y.to_numpy()
    print(f"{len(df)} pairs", flush=True)

    out = {"n_pairs": int(len(df))}
    for f in ("d_adopt", "d_tokens", "d_supply", "bt_dir"):
        out[f"auc.{f}"] = round(auc(df[f].to_numpy(), y), 3)

    def logit(features):
        X = sm.add_constant(df[list(features)].apply(stats.zscore))
        fit = sm.Logit(df.y, X).fit(disp=0)
        res = {"auc": round(auc(fit.predict(X).to_numpy(), y), 3)}
        for f in features:
            res[f"beta_{f}"] = round(float(fit.params[f]), 3)
            res[f"p_{f}"] = float(fit.pvalues[f])
        return res

    out["logit.adopt_only"] = logit(["d_adopt"])
    out["logit.adopt_tokens"] = logit(["d_adopt", "d_tokens"])
    out["logit.adopt_tokens_supply"] = logit(["d_adopt", "d_tokens", "d_supply"])
    out["logit.adopt_tokens_supply_bt"] = logit(["d_adopt", "d_tokens", "d_supply", "bt_dir"])
    out["logit.supply_bt_only"] = logit(["d_tokens", "d_supply", "bt_dir"])

    with open("results/vote_supply.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
