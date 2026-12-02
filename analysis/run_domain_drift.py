"""Domain-stratified drift: rerun the headline measures split by topic macro-domain.

Question: is coupling stronger in emotionally loaded domains (health, relationships,
religion) than instrumental ones (travel, food, consumer)? Participants chose these
topics themselves; only domain-level aggregates are reported.

Runs on the 20% sample turn measures. Output: results/domain_drift.csv + summary JSON.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from run_topic_baseline import load_domain_map

RESULTS = Path("results")

LOADED = {"health", "relationships", "religion_philosophy", "politics", "legal"}
INSTRUMENTAL = {"travel", "food", "consumer", "technology", "entertainment", "career",
                "finance", "education", "home_pets", "science_env", "business"}


def conv_slope(g: pd.DataFrame, measure: str) -> float | None:
    g = g[g[measure].notna()]
    if len(g) < 3 or np.ptp(g.turn_number.values) == 0:
        return None
    return np.polyfit(g.turn_number.values.astype(float), g[measure].values, 1)[0]


def main() -> None:
    tm = pd.read_parquet(RESULTS / "turn_measures_sample.parquet")
    dom_map = load_domain_map()
    tm["conversation_id"] = tm.assignment_id.astype(str) + "_" + tm.pair_id.astype(str)
    tm["domain"] = tm.conversation_id.map(dom_map).fillna("other")

    rows = []
    for domain, d in tm.groupby("domain"):
        if d.assignment_id.nunique() < 100:
            continue
        u = d[d.sender == "user"]
        m = d[d.sender == "model"]
        slopes_u = [s for _, g in u.groupby("assignment_id")
                    if (s := conv_slope(g, "adoption")) is not None]
        rows.append(dict(
            domain=domain,
            n_convs=int(d.assignment_id.nunique()),
            user_adoption=float(u.adoption.mean()),
            model_adoption=float(m.adoption.mean()),
            user_adoption_slope=float(np.mean(slopes_u)) if slopes_u else np.nan,
            user_lsm=float(u.lsm_prev.mean()),
            senti_dist=float(u.senti_dist_prev.mean()),
            loaded=domain in LOADED,
        ))
    df = pd.DataFrame(rows).sort_values("user_adoption", ascending=False)
    df.to_csv(RESULTS / "domain_drift.csv", index=False)
    print(df.to_string(index=False))

    summary = {}
    for col in ("user_adoption", "model_adoption", "user_adoption_slope", "user_lsm"):
        lo = df[df.loaded][col].dropna()
        ins = df[~df.loaded & (df.domain != "other")][col].dropna()
        t = stats.mannwhitneyu(lo, ins, alternative="two-sided") if len(lo) and len(ins) else None
        summary[f"{col}.loaded_mean"] = float(lo.mean())
        summary[f"{col}.instrumental_mean"] = float(ins.mean())
        summary[f"{col}.mwu_p_domains"] = float(t.pvalue) if t else None
    # turn-level test with proper n: user adoption, loaded vs instrumental
    u = tm[(tm.sender == "user") & tm.adoption.notna() & (tm.domain != "other")]
    u_load = u[u.domain.isin(LOADED)].adoption
    u_ins = u[u.domain.isin(INSTRUMENTAL)].adoption
    t = stats.mannwhitneyu(u_load, u_ins)
    d_ = (u_load.mean() - u_ins.mean()) / np.sqrt((u_load.std() ** 2 + u_ins.std() ** 2) / 2)
    summary["turnlevel.user_adoption.loaded_mean"] = float(u_load.mean())
    summary["turnlevel.user_adoption.instrumental_mean"] = float(u_ins.mean())
    summary["turnlevel.user_adoption.cohens_d"] = float(d_)
    summary["turnlevel.user_adoption.p"] = float(t.pvalue)
    print(json.dumps(summary, indent=2))
    (RESULTS / "domain_drift_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
