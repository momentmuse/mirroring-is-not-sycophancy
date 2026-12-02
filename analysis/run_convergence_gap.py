"""Does convergence *strength* track the gap between the models?

Flips the prediction task of run_vote_prediction_strata.py: instead of using
the signed convergence difference to predict WHO wins, use its magnitude
|d_user_adoption| to predict HOW DECISIVE the outcome is:

1. per-pair preference decisiveness (margin 0-4: dimension votes agreeing with
   the overall winner minus those against);
2. the model-level Bradley-Terry capability gap (held-out fit, as before).

Reference predictor: |d_model_tokens| (verbosity asymmetry). Also checks the
pair's mean convergence level (does converging a lot at all, regardless of
asymmetry, mark decisive preferences?).

Run: cd analysis && uv run python run_convergence_gap.py
Output: results/convergence_gap.json
"""

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from run_vote_prediction_strata import auc, bt_strengths, load_feedback_rich


def spear(a, b) -> dict:
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    r = stats.spearmanr(d.a, d.b)
    return {"rho": round(float(r.statistic), 3), "p": round(float(r.pvalue), 6), "n": int(len(d))}


def main() -> None:
    tm = pd.read_parquet("results/turn_measures_sample.parquet")
    user = tm[tm.sender == "user"]
    model = tm[tm.sender == "model"]
    conv = pd.DataFrame({
        "user_adoption": user.groupby("assignment_id").adoption.mean(),
        "model_tokens": model.groupby("assignment_id").n_tokens.mean(),
    }).join(tm.groupby("assignment_id").agg(pair_id=("pair_id", "first"),
                                            model_name=("model_name", "first"))).reset_index()

    fb = load_feedback_rich()
    theta = bt_strengths(fb[~fb.pair_id.isin(set(conv.pair_id))])
    fbi = fb.set_index("pair_id")

    pairs = []
    for pid, g in conv.groupby("pair_id"):
        if len(g) != 2 or pid not in fbi.index:
            continue
        w = fbi.loc[pid]
        if isinstance(w, pd.DataFrame):
            continue
        a, b = g.sort_values("assignment_id").iloc[0], g.sort_values("assignment_id").iloc[1]
        if a.model_name == b.model_name:
            continue
        pairs.append(dict(
            margin=int(w.margin),
            abs_d_conv=abs(a.user_adoption - b.user_adoption),
            mean_conv=(a.user_adoption + b.user_adoption) / 2,
            abs_d_tokens=abs(a.model_tokens - b.model_tokens),
            bt_gap=abs(theta.get(a.model_name, np.nan) - theta.get(b.model_name, np.nan)),
        ))
    df = pd.DataFrame(pairs).dropna()

    decisive = (df.margin >= 4).astype(int)
    tie_like = df.margin <= 0
    contrast = df[(df.margin >= 4) | tie_like]
    y_contrast = (contrast.margin >= 4).astype(int).to_numpy()

    out = {"n_pairs": int(len(df))}
    out["corr.abs_conv_vs_margin"] = spear(df.abs_d_conv, df.margin)
    out["corr.abs_conv_vs_bt_gap"] = spear(df.abs_d_conv, df.bt_gap)
    out["corr.abs_tokens_vs_margin"] = spear(df.abs_d_tokens, df.margin)
    out["corr.abs_tokens_vs_bt_gap"] = spear(df.abs_d_tokens, df.bt_gap)
    out["corr.mean_conv_vs_margin"] = spear(df.mean_conv, df.margin)
    out["corr.bt_gap_vs_margin"] = spear(df.bt_gap, df.margin)

    out["auc.unanimous4_vs_tielike.abs_conv"] = round(auc(contrast.abs_d_conv.to_numpy(), y_contrast), 3)
    out["auc.unanimous4_vs_tielike.abs_tokens"] = round(auc(contrast.abs_d_tokens.to_numpy(), y_contrast), 3)
    out["auc.unanimous4_vs_tielike.n"] = {"unanimous": int(y_contrast.sum()),
                                          "tie_like": int((1 - y_contrast).sum())}

    X = sm.add_constant(df[["abs_d_conv", "abs_d_tokens"]].apply(stats.zscore))
    fit = sm.Logit(decisive, X).fit(disp=0)
    out["logit.decisive~abs_conv+abs_tokens"] = {
        "beta_abs_conv": round(float(fit.params.abs_d_conv), 3),
        "p_abs_conv": round(float(fit.pvalues.abs_d_conv), 6),
        "beta_abs_tokens": round(float(fit.params.abs_d_tokens), 3),
        "p_abs_tokens": round(float(fit.pvalues.abs_d_tokens), 6),
        "n": int(fit.nobs),
    }

    with open("results/convergence_gap.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
