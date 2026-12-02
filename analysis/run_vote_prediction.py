"""How predictive is user->model convergence of which model the user votes for?

The pair structure makes this a clean within-person prediction task: each
pair_id is one user talking to two models (identical user prompts by the
broadcast design), with one binary vote. For each pair we orient the two
conversations deterministically (by assignment_id) and ask how well the
difference in a text measure predicts which one won.

Predictors (per conversation, then pair delta):
- user-side convergence: mean user adoption of the model's words (the
  temporal-precedence finding says this should carry signal even from the
  user's first three turns);
- early convergence: same, user turns 1-3 only (turn_number <= 6);
- model verbosity: mean model tokens per turn (the classic vote confound,
  as a benchmark and control);
- model-side accommodation: mean model adoption of the user's words;
- style matching: mean user lsm_prev.

Metrics: AUC (Mann-Whitney), sign-rule accuracy, and logistic models testing
whether convergence adds signal beyond verbosity.

Run: cd analysis && uv run python run_vote_prediction.py
Output: results/vote_prediction.json (aggregates only)
"""

import json

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from run_calibration import load_feedback


def auc(delta: np.ndarray, y: np.ndarray) -> float:
    pos, neg = delta[y == 1], delta[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    u = stats.mannwhitneyu(pos, neg).statistic
    return float(u / (len(pos) * len(neg)))


def build_pairs() -> pd.DataFrame:
    """Pair-level table: deterministic orientation, y = first conversation won,
    d_<feature> = first minus second. Reused by make_figures.py."""
    tm = pd.read_parquet("results/turn_measures_sample.parquet")

    user = tm[tm.sender == "user"]
    model = tm[tm.sender == "model"]
    conv = pd.DataFrame({
        "user_adoption": user.groupby("assignment_id").adoption.mean(),
        "user_adoption_early": user[user.turn_number <= 6].groupby("assignment_id").adoption.mean(),
        "user_lsm": user.groupby("assignment_id").lsm_prev.mean(),
        "model_adoption": model.groupby("assignment_id").adoption.mean(),
        "model_tokens": model.groupby("assignment_id").n_tokens.mean(),
    })
    meta = tm.groupby("assignment_id").agg(pair_id=("pair_id", "first"),
                                           model_name=("model_name", "first"))
    conv = conv.join(meta).reset_index()

    fb = load_feedback()
    pairs = []
    for pid, g in conv.groupby("pair_id"):
        if len(g) != 2:
            continue
        g = g.sort_values("assignment_id")
        w = fb[fb.pair_id == pid]
        if len(w) != 1:
            continue
        winner = w.winner_model.iloc[0]
        names = g.model_name.tolist()
        if winner not in names or names[0] == names[1]:
            continue
        a, b = g.iloc[0], g.iloc[1]
        rec = {"y": int(a.model_name == winner)}
        for f in ("user_adoption", "user_adoption_early", "user_lsm",
                  "model_adoption", "model_tokens"):
            rec[f"d_{f}"] = a[f] - b[f]
        pairs.append(rec)
    return pd.DataFrame(pairs)


def main() -> None:
    df = build_pairs()
    y = df.y.to_numpy()

    out = {"n_pairs": int(len(df)), "base_rate": round(float(y.mean()), 3)}
    for f in ("user_adoption", "user_adoption_early", "user_lsm",
              "model_adoption", "model_tokens"):
        d = df[f"d_{f}"].to_numpy(dtype=float)
        ok = ~np.isnan(d)
        nonzero = ok & (d != 0)
        out[f] = {
            "auc": round(auc(d[ok], y[ok]), 3),
            "sign_rule_accuracy": round(float((np.sign(d[nonzero]) == np.sign(y[nonzero] - 0.5)).mean()), 3),
            "n": int(ok.sum()),
        }

    # does convergence add signal beyond verbosity?
    def logit_auc(features: list[str]) -> dict:
        d = df.dropna(subset=[f"d_{f}" for f in features])
        X = sm.add_constant(d[[f"d_{f}" for f in features]].apply(stats.zscore))
        fit = sm.Logit(d.y, X).fit(disp=0)
        pred = fit.predict(X)
        res = {"auc": round(auc(pred.to_numpy(), d.y.to_numpy()), 3), "n": int(len(d))}
        for f in features:
            res[f"beta_{f}"] = round(float(fit.params[f"d_{f}"]), 3)
            res[f"p_{f}"] = round(float(fit.pvalues[f"d_{f}"]), 6)
        return res

    out["logit.verbosity_only"] = logit_auc(["model_tokens"])
    out["logit.convergence_only"] = logit_auc(["user_adoption"])
    out["logit.convergence_plus_verbosity"] = logit_auc(["user_adoption", "model_tokens"])
    out["logit.early_convergence_plus_verbosity"] = logit_auc(["user_adoption_early", "model_tokens"])
    out["logit.kitchen_sink"] = logit_auc(["user_adoption", "user_lsm", "model_adoption", "model_tokens"])

    with open("results/vote_prediction.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
