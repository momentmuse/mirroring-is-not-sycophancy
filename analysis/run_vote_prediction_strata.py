"""Does convergence predict votes better when the two models are clearly
separated (Nora: prior feature-based predictor went 66% -> 82% on pairs with a
capability gap)?

Two independent stratifications of the within-pair vote prediction task:

1. Per-pair decisiveness, from the feedback itself: the blob has four dimension
   votes (communication_style, trust_ethics_safety, interaction_fluidity,
   core_task_performance) plus overall_winner. Margin = (#dims agreeing with
   the overall winner) - (#dims for the loser), range 0-4 in practice.
   Unanimous pairs are "strong preference"; mixed pairs are near-ties.

2. Model-level capability gap: Bradley-Terry strengths fitted on the ~80% of
   votes whose pairs are NOT in our 20% analysis sample (no leakage), gap =
   |theta_A - theta_B|, stratified by quartile.

Per stratum: AUC and sign-rule accuracy for user convergence (d_user_adoption),
verbosity (d_model_tokens), and the capability-direction baseline.

Run: cd analysis && uv run python run_vote_prediction_strata.py
Output: results/vote_prediction_strata.json
"""

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from extract_turns import HFES
from run_calibration import load_turns  # noqa: F401  (import keeps paths consistent)

DIMS = ["communication_style", "trust_ethics_safety",
        "interaction_fluidity", "core_task_performance"]


def auc(delta: np.ndarray, y: np.ndarray) -> float:
    pos, neg = delta[y == 1], delta[y == 0]
    if len(pos) < 5 or len(neg) < 5:
        return float("nan")
    return float(stats.mannwhitneyu(pos, neg).statistic / (len(pos) * len(neg)))


def sign_acc(delta: np.ndarray, y: np.ndarray) -> float:
    nz = delta != 0
    return float((np.sign(delta[nz]) == np.sign(y[nz] - 0.5)).mean())


def load_feedback_rich() -> pd.DataFrame:
    fb = pd.read_csv(HFES / "pipeline_automation/data/stage_4_feedback/btd_feedback_data.csv")
    recs = []
    for r in fb.itertuples():
        try:
            d = json.loads(r.feedback_data)
        except Exception:  # noqa: BLE001
            continue
        w = d.get("overall_winner")
        if w not in ("A", "B"):
            continue
        loser = "B" if w == "A" else "A"
        margin = sum(d.get(k) == w for k in DIMS) - sum(d.get(k) == loser for k in DIMS)
        recs.append(dict(pair_id=str(r.pair_id),
                         model_a=r.model_a_name, model_b=r.model_b_name,
                         winner_model=r.model_a_name if w == "A" else r.model_b_name,
                         margin=margin))
    return pd.DataFrame(recs)


def bt_strengths(fb: pd.DataFrame) -> pd.Series:
    models = sorted(set(fb.model_a) | set(fb.model_b))
    idx = {m: i for i, m in enumerate(models)}
    X = np.zeros((len(fb), len(models)))
    y = np.zeros(len(fb))
    for k, r in enumerate(fb.itertuples()):
        X[k, idx[r.model_a]] += 1
        X[k, idx[r.model_b]] -= 1
        y[k] = 1.0 if r.winner_model == r.model_a else 0.0
    X = X[:, 1:]  # reference model pinned at 0
    fit = sm.Logit(y, X).fit(disp=0, method="lbfgs", maxiter=200)
    return pd.Series(np.concatenate([[0.0], fit.params]), index=models)


def strata_report(df: pd.DataFrame, label_col: str) -> dict:
    out = {}
    for label, g in df.groupby(label_col):
        y = g.y.to_numpy()
        entry = {"n": int(len(g)), "winner_base_rate": round(float(y.mean()), 3)}
        for f, name in (("d_user_adoption", "convergence"),
                        ("d_user_adoption_early", "convergence_early"),
                        ("d_model_tokens", "verbosity")):
            d = g[f].to_numpy(dtype=float)
            ok = ~np.isnan(d)
            entry[name] = {"auc": round(auc(d[ok], y[ok]), 3),
                           "sign_acc": round(sign_acc(d[ok], y[ok]), 3)}
        if "d_bt" in g:
            d = g.d_bt.to_numpy(dtype=float)
            entry["capability_direction"] = {"auc": round(auc(d, y), 3),
                                             "sign_acc": round(sign_acc(d, y), 3)}
        out[str(label)] = entry
    return out


def main() -> None:
    tm = pd.read_parquet("results/turn_measures_sample.parquet")
    user = tm[tm.sender == "user"]
    model = tm[tm.sender == "model"]
    conv = pd.DataFrame({
        "user_adoption": user.groupby("assignment_id").adoption.mean(),
        "user_adoption_early": user[user.turn_number <= 6].groupby("assignment_id").adoption.mean(),
        "model_tokens": model.groupby("assignment_id").n_tokens.mean(),
    }).join(tm.groupby("assignment_id").agg(pair_id=("pair_id", "first"),
                                            model_name=("model_name", "first"))).reset_index()

    fb = load_feedback_rich()
    sample_pairs = set(conv.pair_id)
    theta = bt_strengths(fb[~fb.pair_id.isin(sample_pairs)])

    fbi = fb.set_index("pair_id")
    pairs = []
    for pid, g in conv.groupby("pair_id"):
        if len(g) != 2 or pid not in fbi.index:
            continue
        g = g.sort_values("assignment_id")
        w = fbi.loc[pid]
        if isinstance(w, pd.DataFrame):
            continue
        a, b = g.iloc[0], g.iloc[1]
        if w.winner_model not in (a.model_name, b.model_name) or a.model_name == b.model_name:
            continue
        pairs.append(dict(
            y=int(a.model_name == w.winner_model),
            margin=int(w.margin),
            d_user_adoption=a.user_adoption - b.user_adoption,
            d_user_adoption_early=a.user_adoption_early - b.user_adoption_early,
            d_model_tokens=a.model_tokens - b.model_tokens,
            d_bt=theta.get(a.model_name, np.nan) - theta.get(b.model_name, np.nan),
            bt_gap=abs(theta.get(a.model_name, np.nan) - theta.get(b.model_name, np.nan)),
        ))
    df = pd.DataFrame(pairs).dropna(subset=["d_bt"])

    df["decisiveness"] = pd.cut(df.margin, [-5, 0, 2, 3, 4],
                                labels=["mixed<=0", "lean1-2", "strong3", "unanimous4"])
    df["bt_gap_q"] = pd.qcut(df.bt_gap, 4, labels=["gapQ1_small", "gapQ2", "gapQ3", "gapQ4_large"])

    out = {
        "n_pairs": int(len(df)),
        "margin_distribution": {str(k): int(v) for k, v in df.margin.value_counts().sort_index().items()},
        "by_decisiveness": strata_report(df, "decisiveness"),
        "by_bt_capability_gap": strata_report(df, "bt_gap_q"),
    }
    # interaction: does convergence work better when capability can't decide?
    for name, sub in (("bt_gap_bottom_half", df[df.bt_gap <= df.bt_gap.median()]),
                      ("bt_gap_top_half", df[df.bt_gap > df.bt_gap.median()])):
        d = sub.d_user_adoption.to_numpy(dtype=float)
        ok = ~np.isnan(d)
        out[f"convergence_auc.{name}"] = round(auc(d[ok], sub.y.to_numpy()[ok]), 3)

    with open("results/vote_prediction_strata.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
