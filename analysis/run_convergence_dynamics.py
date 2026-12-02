"""How does convergence happen over a conversation? (Amy + Nora, Aug 27 night)

Four sub-analyses on the fixed 20% sample (user-side adoption = the user
picking up words the model introduced):

1. POPULATION CURVE: mean user adoption by user-turn index, and each turn
   index's share of all adoption in the conversation — do early or late turns
   carry the convergence?

2. TRAJECTORY TYPES: conversations with >= 4 scorable user turns classified by
   first-scorable-turn adoption vs late-conversation adoption (median splits):
   immediate (high->high), building (low->high), fading (high->low),
   low-flat (low->low). Then: do types differ in vote outcomes, and are they
   a stable property of the person across their conversations?

3. LEXICAL CROSS-LAG (the disentangling): within-conversation panel with
   conversation demeaning. Does the model's own mirroring at turn t-1 predict
   the user's uptake at turn t beyond the user's autocorrelation and the
   overall turn trend (and vice versa)? Positive cross-lag = reciprocity:
   mirroring begets mirroring. This is the lexical analog of the semantic
   panel regression, which found human->model 0.58 vs model->human 0.13.

Note on identification: the broadcast design already gives one causal handle —
both models in a pair get identical user text, so the within-pair DIFFERENCE
in user convergence is attributable to the models' outputs. The cross-lag here
adds the within-conversation timing structure.

Run: cd analysis && uv run python run_convergence_dynamics.py
Output: results/convergence_dynamics.json
"""

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

from run_calibration import load_feedback


def main() -> None:
    tm = pd.read_parquet("results/turn_measures_sample.parquet")
    user = tm[(tm.sender == "user") & tm.adoption.notna() & (tm.turn_number >= 3)].copy()
    user["uturn"] = (user.turn_number - 1) // 2  # 1-based user-turn index; scorable from 2nd

    out: dict = {}

    # 1. population curve + per-index share of total adoption
    curve = user[user.uturn <= 8].groupby("uturn").adoption.agg(["mean", "count"])
    out["curve.mean_adoption_by_user_turn"] = {int(k): round(float(v), 4) for k, v in curve["mean"].items()}
    tot = user.groupby("assignment_id").adoption.transform("sum")
    user["share"] = np.where(tot > 0, user.adoption / tot, np.nan)
    share = user[user.uturn <= 8].groupby("uturn")["share"].mean()
    out["curve.share_of_conversation_adoption"] = {int(k): round(float(v), 3) for k, v in share.items()}

    # 2. trajectory types (>= 4 scorable user turns)
    per_conv = []
    for aid, g in user.groupby("assignment_id"):
        g = g.sort_values("turn_number")
        if len(g) < 4:
            continue
        per_conv.append(dict(assignment_id=aid, pair_id=g.pair_id.iloc[0],
                             prolific_pid=g.prolific_pid.iloc[0],
                             model_name=g.model_name.iloc[0],
                             first=g.adoption.iloc[0],
                             late=g.adoption.iloc[-2:].mean()))
    pc = pd.DataFrame(per_conv)
    f_med, l_med = pc["first"].median(), pc["late"].median()
    pc["ttype"] = np.select(
        [(pc["first"] >= f_med) & (pc.late >= l_med),
         (pc["first"] < f_med) & (pc.late >= l_med),
         (pc["first"] >= f_med) & (pc.late < l_med)],
        ["immediate", "building", "fading"], default="low_flat")
    out["types.shares"] = {k: round(float(v), 3) for k, v in
                           pc.ttype.value_counts(normalize=True).items()}

    # types vs votes: within-pair, does the winning conversation have a "hotter" type?
    fb = load_feedback().set_index("pair_id")
    rank = {"immediate": 3, "building": 2, "fading": 1, "low_flat": 0}
    wins = {t: [0, 0] for t in rank}
    for pid, g in pc.groupby("pair_id"):
        if len(g) != 2 or pid not in fb.index:
            continue
        w = fb.loc[pid]
        if isinstance(w, pd.DataFrame):
            continue
        g = g.set_index("model_name")
        if w.winner_model not in g.index or w.loser_model not in g.index:
            continue
        tw, tl = g.loc[w.winner_model, "ttype"], g.loc[w.loser_model, "ttype"]
        if tw != tl:
            wins[tw][0] += 1
            wins[tl][1] += 1
    out["types.win_rate_when_types_differ"] = {
        t: {"wins": w, "losses": l, "win_rate": round(w / (w + l), 3) if w + l else None}
        for t, (w, l) in wins.items()}

    # person-stability of trajectory type (repeat participants, >= 3 typed convs)
    stab = []
    for pid, g in pc.groupby("prolific_pid"):
        if len(g) >= 3:
            stab.append(g.ttype.value_counts(normalize=True).iloc[0])
    chance = float((pc.ttype.value_counts(normalize=True) ** 2).sum())
    out["types.person_modal_share"] = {"mean_modal_share": round(float(np.mean(stab)), 3),
                                       "chance_level": round(chance, 3), "n_people": len(stab)}

    # 3. lexical cross-lag with conversation demeaning
    tm2 = tm[tm.adoption.notna()].sort_values(["assignment_id", "turn_number"]).copy()
    tm2["own_lag"] = tm2.groupby(["assignment_id", "sender"]).adoption.shift(1)
    prev = tm2[["assignment_id", "turn_number", "adoption"]].copy()
    prev["turn_number"] += 1
    tm2 = tm2.merge(prev.rename(columns={"adoption": "partner_prev"}),
                    on=["assignment_id", "turn_number"], how="left")
    for direction, sender in (("model_mirroring_to_user_uptake", "user"),
                              ("user_uptake_to_model_mirroring", "model")):
        d = tm2[(tm2.sender == sender)].dropna(subset=["adoption", "own_lag", "partner_prev"]).copy()
        for c in ("adoption", "own_lag", "partner_prev", "turn_number"):
            d[c] = d[c] - d.groupby("assignment_id")[c].transform("mean")
        X = sm.add_constant(d[["own_lag", "partner_prev", "turn_number"]])
        fit = sm.OLS(d.adoption, X).fit(cov_type="cluster",
                                        cov_kwds={"groups": d.reset_index().assignment_id})
        out[f"crosslag.{direction}"] = {
            "beta_partner_prev": round(float(fit.params.partner_prev), 4),
            "p_partner": round(float(fit.pvalues.partner_prev), 6),
            "beta_own_lag": round(float(fit.params.own_lag), 4),
            "n_turns": int(fit.nobs)}

    with open("results/convergence_dynamics.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
