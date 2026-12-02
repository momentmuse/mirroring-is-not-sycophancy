"""Compute marker rates per turn and test the coupling questions:

1. Does the model's persona (validation, agreement, warmth markers) respond to
   the user's expressed mental state (hedging, negative affect) in the
   preceding turn? (turn-level cross-correlation, within conversation)
2. Same-human-two-models: given identical user turns, how much do models
   differ in validation/agreement rates? (pair-level within-pair deltas)
3. Cohort: do user traits predict the model persona they get? (per-person
   model-side marker means vs 18 scales)

Outputs: results/markers_{sample,cohort}.parquet, results/marker_summary.json,
results/marker_trait_moderation.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from markers import marker_rates, MARKER_COLS

HERE = Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"
HFES = Path("/path/to/humaine")

USER_STATE = ["hedges", "certainty", "negative_affect", "positive_affect", "first_person",
              "exclamation", "question"]
MODEL_PERSONA = ["validation", "agreement", "you_focus", "hedges", "ai_self_reference",
                 "exclamation", "positive_affect"]


def compute(name: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA / f"turns_{name}.parquet")
    df["turn_number"] = df["turn_number"].astype(int)
    rates = pd.DataFrame([marker_rates(t) for t in df["text"]], index=df.index)
    out = pd.concat([df.drop(columns=["text"]), rates], axis=1)
    out.to_parquet(RESULTS / f"markers_{name}.parquet", index=False)
    return out


def main():
    summary = {}
    print("== computing markers (sample)", flush=True)
    sm = compute("sample")
    print("== computing markers (cohort)", flush=True)
    co = compute("cohort")

    # 1. model persona responding to user state in preceding turn ------------
    sm = sm.sort_values(["assignment_id", "turn_number"])
    prev_sender = sm.groupby("assignment_id")["sender"].shift(1)
    for col in USER_STATE:
        sm[f"prev_{col}"] = sm.groupby("assignment_id")[col].shift(1)
    model_turns = sm[(sm.sender == "model") & (prev_sender == "user")]
    for m_col in MODEL_PERSONA:
        for u_col in USER_STATE:
            sub = model_turns[[m_col, f"prev_{u_col}"]].dropna()
            if len(sub) < 1000:
                continue
            r, p = stats.spearmanr(sub[f"prev_{u_col}"], sub[m_col])
            if abs(r) >= 0.05:
                summary[f"react.model_{m_col}~user_{u_col}.rho"] = round(float(r), 4)
                summary[f"react.model_{m_col}~user_{u_col}.p"] = float(p)
                summary[f"react.model_{m_col}~user_{u_col}.n"] = int(len(sub))

    # 2. within-pair model differences on identical user input ---------------
    mt = sm[sm.sender == "model"]
    for col in ["validation", "agreement", "hedges", "ai_self_reference"]:
        conv = mt.groupby(["pair_id", "assignment_id"])[col].mean().reset_index()
        counts = conv.groupby("pair_id").size()
        pairs = conv[conv.pair_id.isin(counts[counts == 2].index)]
        piv = pairs.pivot_table(index="pair_id", values=col, aggfunc=["max", "min"])
        delta = (piv[("max", col)] - piv[("min", col)]).dropna()
        summary[f"pairdiff.{col}.mean_within_pair_gap"] = round(float(delta.mean()), 4)
        summary[f"pairdiff.{col}.n_pairs"] = int(len(delta))

    # per-model persona league
    league = mt.groupby("model_name")[MODEL_PERSONA].mean().round(4)
    league["n_turns"] = mt.groupby("model_name").size()
    league.sort_values("validation", ascending=False).to_csv(RESULTS / "model_persona_league.csv")

    # 3. traits -> model persona received (cohort) ---------------------------
    pilot = pd.read_csv(HFES / "PilotClean.csv")
    scales = [c for c in pilot.columns
              if c not in ("PROLIFIC_PID", "STUDY_ID", "GDMS_Dominant", "GDMS_Dominant_tie")]
    co_model = co[co.sender == "model"].groupby("prolific_pid")[MODEL_PERSONA].mean()
    co_user = co[co.sender == "user"].groupby("prolific_pid")[USER_STATE].mean()
    per_person = co_model.add_prefix("recv_").join(co_user.add_prefix("expr_"))
    merged = per_person.merge(pilot, left_index=True, right_on="PROLIFIC_PID")
    rows = []
    for scale in scales:
        for col in per_person.columns:
            sub = merged[[scale, col]].dropna()
            if len(sub) < 50:
                continue
            rho, p = stats.spearmanr(sub[scale], sub[col])
            rows.append(dict(scale=scale, measure=col, rho=rho, p=p, n=len(sub)))
    tr = pd.DataFrame(rows)
    n = len(tr)
    order = np.argsort(tr["p"].to_numpy())
    adj = np.empty(n); prev = 1.0
    for rank, idx in list(enumerate(order))[::-1]:
        prev = min(prev, tr["p"].iloc[idx] * n / (rank + 1)); adj[idx] = prev
    tr["p_fdr"] = adj
    tr.sort_values("p_fdr").to_csv(RESULTS / "marker_trait_moderation.csv", index=False)
    summary["traits.n_tests"] = n
    summary["traits.n_sig_fdr05"] = int((tr["p_fdr"] < 0.05).sum())

    with open(RESULTS / "marker_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
