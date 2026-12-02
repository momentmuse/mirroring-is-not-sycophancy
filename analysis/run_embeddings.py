"""Semantic-level convergence (Amy's proposal, adapted to our topic controls) +
panel lagged regression for directional predictive influence.

Measures (all-MiniLM-L6-v2 embeddings, 20% sample):
  1. Semantic convergence: cos(user_t, model_{t-1}) and cos(model_t, user_{t-1}),
     against a topic-matched shuffled baseline (same macro-domain fake partner).
  2. Panel lagged regression (Granger logic in mixed form): does the partner's
     previous turn predict this turn's embedding beyond the speaker's own previous
     turn? Coefficients per direction; per-model human->model influence ranked
     against the accommodation league.

Output: results/embedding_summary.json, results/embedding_league.csv
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from sentence_transformers import SentenceTransformer

from run_calibration import load_turns
from run_topic_baseline import load_domain_map

RESULTS = Path("results")
RNG_SEED = 26
N_SHUFFLE = 3000


def main() -> None:
    model = SentenceTransformer("all-MiniLM-L6-v2")
    df = load_turns("sample").sort_values(["assignment_id", "turn_number"]).reset_index(drop=True)
    print(f"encoding {len(df)} turns...", flush=True)
    emb = model.encode(df.text.str.slice(0, 1000).tolist(), batch_size=256,
                       show_progress_bar=False, normalize_embeddings=True)
    emb = np.asarray(emb)
    print("encoded.", flush=True)

    # per-turn cosine features
    rows = []
    for aid, g in df.groupby("assignment_id", sort=False):
        idx = g.index.values
        for j in range(len(idx)):
            r = df.loc[idx[j]]
            row = dict(assignment_id=aid, model_name=r.model_name,
                       prolific_pid=r.prolific_pid, pair_id=r.pair_id,
                       sender=r.sender, turn_number=int(r.turn_number))
            if j >= 1 and df.loc[idx[j - 1]].sender != r.sender:
                row["cos_prev_partner"] = float(emb[idx[j]] @ emb[idx[j - 1]])
            if j >= 2 and df.loc[idx[j - 2]].sender == r.sender:
                row["cos_prev_self"] = float(emb[idx[j]] @ emb[idx[j - 2]])
            rows.append(row)
    t = pd.DataFrame(rows)
    print(f"{len(t)} turn rows with lags", flush=True)

    # topic-matched shuffled baseline for cos(user_t, model_{t-1})
    dom_map = load_domain_map()
    df["conversation_id"] = df.assignment_id.astype(str) + "_" + df.pair_id.astype(str)
    df["domain"] = df.conversation_id.map(dom_map).fillna("other")
    by_domain = df.groupby("domain").groups
    rng = random.Random(RNG_SEED)
    user_rows = df[df.sender == "user"].index.tolist()
    model_by_domain = {d: df.loc[ix][df.loc[ix].sender == "model"].index.tolist()
                       for d, ix in by_domain.items()}
    base = []
    for _ in range(N_SHUFFLE):
        ui = rng.choice(user_rows)
        pool = model_by_domain.get(df.loc[ui].domain, [])
        if len(pool) < 2:
            continue
        mi = rng.choice(pool)
        if df.loc[mi].assignment_id == df.loc[ui].assignment_id:
            continue
        base.append(float(emb[ui] @ emb[mi]))
    base = np.array(base)

    summary = {}
    for sender, name in (("user", "m2h_user"), ("model", "h2m_model")):
        v = t[(t.sender == sender)].cos_prev_partner.dropna()
        d_ = (v.mean() - base.mean()) / np.sqrt((v.std() ** 2 + base.std() ** 2) / 2)
        summary[f"semantic.{name}.cos_prev_partner"] = float(v.mean())
        summary[f"semantic.{name}.vs_topic_shuffle_d"] = float(d_)
    summary["semantic.topic_shuffle_mean"] = float(base.mean())
    summary["semantic.topic_shuffle_n"] = int(len(base))

    # panel lagged regression per direction
    for sender, name in (("model", "h2m_model"), ("user", "m2h_user")):
        d = t[(t.sender == sender)].dropna(subset=["cos_prev_partner", "cos_prev_self"])
        m = smf.mixedlm("cos_prev_partner ~ cos_prev_self", d,
                        groups=d.assignment_id).fit(reml=False)
        summary[f"panel.{name}.partner_lag_intercept"] = float(m.params["Intercept"])
        summary[f"panel.{name}.self_lag_beta"] = float(m.params["cos_prev_self"])
        summary[f"panel.{name}.n"] = int(len(d))

    # per-model human->model predictive influence: residualized cross-lag similarity
    d = t[(t.sender == "model")].dropna(subset=["cos_prev_partner", "cos_prev_self"])
    ols = smf.ols("cos_prev_partner ~ cos_prev_self", d).fit()
    d = d.assign(resid=ols.resid)
    league = d.groupby("model_name").agg(influence=("resid", "mean"), n=("resid", "size"))
    league = league[league.n >= 300].sort_values("influence", ascending=False)
    league.to_csv(RESULTS / "embedding_league.csv")

    old = pd.read_csv(RESULTS / "model_accommodation_league.csv", header=[0, 1], index_col=0)
    old_adoption = old[("adoption", "mean")].astype(float)
    common = [m_ for m_ in league.index if m_ in old_adoption.index]
    rho = stats.spearmanr(league.loc[common, "influence"], old_adoption.loc[common])
    summary["league.embedding_vs_adoption_spearman"] = float(rho.statistic)
    summary["league.embedding_vs_adoption_p"] = float(rho.pvalue)
    summary["league.n_models"] = len(common)

    (RESULTS / "embedding_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print("top influence:", league.head(5).to_dict()["influence"])
    print("bottom influence:", league.tail(5).to_dict()["influence"])


if __name__ == "__main__":
    main()
