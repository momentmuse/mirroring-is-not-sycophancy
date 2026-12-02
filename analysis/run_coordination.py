"""Directional linguistic coordination (Danescu-Niculescu-Mizil et al., WWW 2012).

C^m(b->a) = P(b's reply exhibits marker m | a's preceding turn exhibited m)
          - P(b's reply exhibits m)

Computed over adjacent turn pairs for the 9 function-word marker families,
in both directions:
  user->model coordination: does the USER's reply pick up the model's markers?
    (model->human influence)
  model->user coordination: does the MODEL's reply pick up the user's markers?
    (human->model influence)

Length is the known confound (longer replies exhibit any marker more often),
so we also fit logistic regressions exhibit ~ prev_exhibit + log_len per
marker and report the prev_exhibit coefficient.

Aggregations: overall, per model (league), per person (cohort, for traits).
Outputs: results/coordination_summary.json, results/coordination_by_model.csv,
results/coordination_cohort_traits.csv
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from measures import LSM_CATEGORIES, tokens

HERE = Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"
HFES = Path("/path/to/humaine")


def exhibit_frame(name: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA / f"turns_{name}.parquet")
    df["turn_number"] = df["turn_number"].astype(int)
    df = df.sort_values(["assignment_id", "turn_number"]).reset_index(drop=True)
    tok_lists = [tokens(t) for t in df["text"]]
    df["log_len"] = np.log1p([len(t) for t in tok_lists])
    for cat, words in LSM_CATEGORIES.items():
        df[cat] = [any(t in words for t in toks) for toks in tok_lists]
    df = df.drop(columns=["text"])
    return df


def adjacent_pairs(df: pd.DataFrame) -> pd.DataFrame:
    prev = df.groupby("assignment_id").shift(1)
    mask = prev["sender"].notna() & (prev["sender"] != df["sender"])
    out = df[mask].copy()
    for cat in LSM_CATEGORIES:
        out[f"prev_{cat}"] = prev.loc[mask, cat].astype(bool)
    out["prev_log_len"] = prev.loc[mask, "log_len"]
    return out


def coordination(pairs: pd.DataFrame, replier: str) -> dict:
    """Mean C over markers for replies by `replier`, plus length-controlled beta."""
    sub = pairs[pairs.sender == replier]
    cs, betas = {}, {}
    for cat in LSM_CATEGORIES:
        y = sub[cat].astype(int)
        x = sub[f"prev_{cat}"].astype(int)
        if y.nunique() < 2 or x.nunique() < 2:
            continue
        c = y[x == 1].mean() - y.mean()
        cs[cat] = float(c)
        X = sm.add_constant(pd.DataFrame({"prev": x, "log_len": sub["log_len"]}))
        try:
            fit = sm.Logit(y, X).fit(disp=0)
            betas[cat] = float(fit.params["prev"])
        except Exception:
            pass
    return dict(mean_C=float(np.mean(list(cs.values()))), per_marker_C=cs,
                mean_beta_lencontrolled=float(np.mean(list(betas.values()))) if betas else None,
                n_replies=int(len(sub)))


def main():
    summary = {}
    print("== building exhibit frames", flush=True)
    sample = exhibit_frame("sample")
    cohort = exhibit_frame("cohort")

    pairs = adjacent_pairs(sample)
    print("== overall coordination (sample)", flush=True)
    summary["user_coordinates_to_model"] = coordination(pairs, "user")
    summary["model_coordinates_to_user"] = coordination(pairs, "model")

    print("== per-model league", flush=True)
    rows = []
    for model, g in pairs[pairs.sender == "model"].groupby("model_name"):
        if len(g) < 500:
            continue
        cs = []
        for cat in LSM_CATEGORIES:
            y, x = g[cat].astype(int), g[f"prev_{cat}"].astype(int)
            if y.nunique() < 2 or x.nunique() < 2:
                continue
            cs.append(y[x == 1].mean() - y.mean())
        rows.append(dict(model_name=model, mean_C_to_user=float(np.mean(cs)), n=len(g)))
    league = pd.DataFrame(rows).sort_values("mean_C_to_user", ascending=False)
    league.to_csv(RESULTS / "coordination_by_model.csv", index=False)
    summary["league.top"] = league.head(3).to_dict("records")
    summary["league.bottom"] = league.tail(3).to_dict("records")

    print("== cohort per-person coordination + traits", flush=True)
    cpairs = adjacent_pairs(cohort)
    rows = []
    for pid, g in cpairs[cpairs.sender == "user"].groupby("prolific_pid"):
        if len(g) < 8:
            continue
        cs = []
        for cat in LSM_CATEGORIES:
            y, x = g[cat].astype(int), g[f"prev_{cat}"].astype(int)
            if y.nunique() < 2 or x.nunique() < 2:
                continue
            cs.append(y[x == 1].mean() - y.mean())
        if cs:
            rows.append(dict(prolific_pid=pid, user_coord=float(np.mean(cs)), n=len(g)))
    per_person = pd.DataFrame(rows).set_index("prolific_pid")
    pilot = pd.read_csv(HFES / "PilotClean.csv")
    scales = [c for c in pilot.columns
              if c not in ("PROLIFIC_PID", "STUDY_ID", "GDMS_Dominant", "GDMS_Dominant_tie")]
    merged = per_person.merge(pilot, left_index=True, right_on="PROLIFIC_PID")
    rows = []
    for scale in scales:
        sub = merged[[scale, "user_coord"]].dropna()
        if len(sub) < 50:
            continue
        rho, p = stats.spearmanr(sub[scale], sub["user_coord"])
        rows.append(dict(scale=scale, rho=rho, p=p, n=len(sub)))
    tr = pd.DataFrame(rows).sort_values("p")
    tr.to_csv(RESULTS / "coordination_cohort_traits.csv", index=False)
    summary["cohort.n_persons"] = int(len(per_person))
    summary["cohort.top_trait"] = tr.iloc[0].to_dict() if len(tr) else None

    with open(RESULTS / "coordination_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
