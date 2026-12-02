"""Committed source for three headline-adjacent numbers that lived only in prose.

Review (claims audit, 2026-09-02 run 2): the median scorable-user-turn count,
the >=5-turn stratified early-vs-full AUC, and the no-first-turn adoption
slope were cited in the draft but stored in no results file.

Run: cd analysis && uv run python run_early_signal_check.py
Output: results/early_signal_check.json
"""

import json

import numpy as np
import pandas as pd

from run_calibration import load_feedback
from run_vote_prediction import auc


def main() -> None:
    tm = pd.read_parquet("results/turn_measures_sample.parquet")
    u = tm[tm.sender == "user"]
    n_ut = u.groupby("assignment_id").size()
    out = {
        "user_turns_per_conv.median": float(n_ut.median()),
        "user_turns_per_conv.share_le3": round(float((n_ut <= 3).mean()), 3),
        "user_turns_per_conv.share_ge5": round(float((n_ut >= 5).mean()), 3),
    }

    # slope with and without each conversation's first user turn
    def mean_slope(d):
        vals = []
        for _, g in d.groupby("assignment_id"):
            m = g.adoption.notna()
            if m.sum() < 3:
                continue
            x, y = g.turn_number[m].astype(float), g.adoption[m]
            if np.ptp(x.values) == 0:
                continue
            vals.append(np.polyfit(x, y, 1)[0])
        return round(float(np.mean(vals)), 4), len(vals)
    out["slope.all_user_turns"], out["slope.all_user_turns.n"] = mean_slope(u)
    first = u.groupby("assignment_id").turn_number.transform("min")
    out["slope.excluding_first_user_turn"], out["slope.excluding_first_user_turn.n"] = \
        mean_slope(u[u.turn_number > first])

    # early vs full AUC restricted to pairs where both conversations have >=5 user turns
    pair_min = (u.groupby("assignment_id").agg(pair_id=("pair_id", "first"))
                .join(n_ut.rename("nut")).groupby("pair_id").nut.min())
    long_pairs = set(pair_min[pair_min >= 5].index)
    ul = u[u.pair_id.isin(long_pairs)]
    conv = pd.DataFrame({
        "ua": ul.groupby("assignment_id").adoption.mean(),
        "ue": ul[ul.turn_number <= 6].groupby("assignment_id").adoption.mean(),
        "ulate": ul[ul.turn_number >= 7].groupby("assignment_id").adoption.mean(),
    }).join(ul.groupby("assignment_id").agg(pair_id=("pair_id", "first"),
                                            model_name=("model_name", "first"))).reset_index()
    fb = load_feedback().set_index("pair_id").winner_model.to_dict()
    rows = []
    for pid, g in conv.groupby("pair_id"):
        if len(g) != 2 or pid not in fb:
            continue
        g = g.sort_values("assignment_id")
        names = g.model_name.tolist()
        if fb[pid] not in names or names[0] == names[1]:
            continue
        a, b = g.iloc[0], g.iloc[1]
        rows.append({"y": int(a.model_name == fb[pid]), "d_full": a.ua - b.ua, "d_early": a.ue - b.ue, "d_late": a.ulate - b.ulate})
    lp = pd.DataFrame(rows).dropna()
    y = lp.y.to_numpy()
    out["long_pairs.n"] = int(len(lp))
    out["long_pairs.auc_full"] = round(auc(lp.d_full.to_numpy(), y), 3)
    out["long_pairs.auc_early"] = round(auc(lp.d_early.to_numpy(), y), 3)
    out["long_pairs.auc_late_only"] = round(auc(lp.d_late.to_numpy(), y), 3)

    with open("results/early_signal_check.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
