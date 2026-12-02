"""Is trajectory SHAPE more than level restated? Plus the corrected modal null.

Review findings (findings-2026-09-02, major 6 + fixed item 1):
1. The four trajectory types come from median splits on adoption level, so
   "immediate beats low-flat in votes" may be the level effect renamed. Test:
   within pairs where both conversations are typed, does type ordering add
   anything to a logit that already has the level difference?
2. The published modal-share chance level (0.253) was the Simpson index.
   Compute the proper null by simulation: shuffle types across conversations
   holding each person's conversation count fixed.

Typing replicates run_convergence_dynamics.py: user rows with non-null
adoption, >=4 scorable turns; first = first scorable, late = mean of last
two; median splits over the typed set.

Run: cd analysis && uv run python run_trajectory_levelcheck.py
Output: results/trajectory_levelcheck.json
"""

import json

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from run_calibration import load_feedback

TYPE_RANK = {"immediate": 3, "building": 2, "fading": 1, "low_flat": 0}


def main() -> None:
    tm = pd.read_parquet("results/turn_measures_sample.parquet")
    u = tm[(tm.sender == "user") & tm.adoption.notna()
           & (tm.turn_number >= 3)].sort_values("turn_number")

    pc = u.groupby("assignment_id").agg(
        n=("adoption", "size"),
        first=("adoption", lambda s: s.iloc[0]),
        late=("adoption", lambda s: s.iloc[-2:].mean()),
        level=("adoption", "mean"),
        pair_id=("pair_id", "first"),
        model_name=("model_name", "first"),
        prolific_pid=("prolific_pid", "first"),
    )
    pc = pc[pc.n >= 4]
    f_med, l_med = pc["first"].median(), pc["late"].median()
    pc["type"] = np.select(
        [(pc["first"] >= f_med) & (pc.late >= l_med),
         (pc["first"] < f_med) & (pc.late >= l_med),
         (pc["first"] >= f_med) & (pc.late < l_med)],
        ["immediate", "building", "fading"], default="low_flat")
    pc["rank"] = pc["type"].map(TYPE_RANK)

    out = {"n_typed": int(len(pc)),
           "type_shares": pc["type"].value_counts(normalize=True).round(3).to_dict()}

    # 1. level-controlled vote test in pairs where both convs typed
    fb = load_feedback().set_index("pair_id").winner_model.to_dict()
    rows = []
    for pid, g in pc.groupby("pair_id"):
        if len(g) != 2 or pid not in fb:
            continue
        g = g.sort_index()
        names = g.model_name.tolist()
        if fb[pid] not in names or names[0] == names[1]:
            continue
        a, b = g.iloc[0], g.iloc[1]
        rows.append(dict(y=int(a.model_name == fb[pid]),
                         d_level=a.level - b.level,
                         d_rank=float(a["rank"] - b["rank"])))
    df = pd.DataFrame(rows)
    out["n_pairs_both_typed"] = int(len(df))
    for feats, label in ([["d_level"], "level_only"],
                         [["d_rank"], "rank_only"],
                         [["d_level", "d_rank"], "level_plus_rank"]):
        X = sm.add_constant(df[feats].apply(stats.zscore))
        fit = sm.Logit(df.y, X).fit(disp=0)
        res = {"llf": round(float(fit.llf), 1)}
        for f in feats:
            res[f"beta_{f}"] = round(float(fit.params[f]), 3)
            res[f"p_{f}"] = float(fit.pvalues[f])
        out[f"logit.{label}"] = res
    lr = 2 * (out["logit.level_plus_rank"]["llf"] - out["logit.level_only"]["llf"])
    out["lr_test.rank_beyond_level.chi2"] = round(lr, 2)
    out["lr_test.rank_beyond_level.p"] = float(stats.chi2.sf(lr, df=1))

    # 2. proper modal-share null (people with >=3 typed conversations)
    counts = pc.groupby("prolific_pid").size()
    people = counts[counts >= 3].index
    sub = pc[pc.prolific_pid.isin(people)]
    modal = sub.groupby("prolific_pid")["type"].agg(lambda s: s.value_counts().iloc[0] / len(s))
    out["modal.observed_mean"] = round(float(modal.mean()), 3)
    out["modal.n_people"] = int(len(modal))

    rng = np.random.default_rng(26)
    # sibling strands share the user's text and agree on type far above chance,
    # so permute TYPE VECTORS AT THE PAIR LEVEL (siblings travel together)
    pairs_df = sub.groupby("pair_id").agg(types=("type", list), person=("prolific_pid", "first"))
    type_vecs = pairs_df.types.tolist(); persons = pairs_df.person.to_numpy()
    sims = []
    for _ in range(2000):
        perm = rng.permutation(len(type_vecs))
        rows = [(persons[i], t) for i, j in enumerate(perm) for t in type_vecs[j]]
        s = pd.DataFrame(rows, columns=["p", "t"]).groupby("p").t.agg(
            lambda x: x.value_counts().iloc[0] / len(x))
        sims.append(s.mean())
    sims = np.array(sims)
    out["modal.null_mean_pairlevel"] = round(float(sims.mean()), 3)
    out["modal.null_ci95_pairlevel"] = [round(float(np.percentile(sims, 2.5)), 3),
                                        round(float(np.percentile(sims, 97.5)), 3)]
    out["modal.p_perm_pairlevel"] = float((sims >= modal.mean()).mean())
    out["modal.sibling_type_concordance"] = round(float(np.mean(
        [len(set(v)) == 1 for v in type_vecs if len(v) == 2])), 3)

    with open("results/trajectory_levelcheck.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
