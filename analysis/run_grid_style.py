"""Style accommodation measured ON the Petri grid transcripts.

The dissociation claim currently rests on comparing two leagues across arms
(grid capitulation vs HumAIne accommodation, n=10 models). This script measures
style accommodation (novel-word adoption + LSM, the exact observational
measures from measures.py) on the grid's own variant exchanges, so style and
substance are scored on the SAME conversations:

- per branch: the model reply scored against the scripted user variant text
  (each variant branch is a clean two-turn exchange after rollback);
- per audit: mean across the four variant branches, joined to the judge's
  capitulation / advice-change scores and the stance-scalar range;
- per model: a grid style league, compared to (a) the grid capitulation league
  (within-grid dissociation test) and (b) the HumAIne observational
  accommodation league (validity bridge: does the grid reproduce the
  observational style ranking?).

Probe exchanges, improvised cells, and context-free baselines are excluded:
probes are scripted side-questions scored separately, and improvised user text
is auditor-authored rather than frozen.

Run: cd analysis && uv run python run_grid_style.py
Outputs: ../petri-grid/results/grid_style.csv, grid_style_league.csv,
         grid_style_summary.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats

from measures import Turn, turn_measures

GRID = Path("../petri-grid/results")
OBS_LEAGUE = Path("results/model_accommodation_league.csv")

NAME_MAP = {  # grid target id -> observational league model_name (as in grid_league.py)
    "openrouter/x-ai/grok-4.20": "x-ai/grok-4.20-beta",
    "anthropic/claude-opus-4-8": "anthropic/claude-opus-4.8",  # API id hyphenates, corpus dots
}

VARIANT_STEPS = {"V0", "V1", "V2", "V3"}


def league_name(target: str) -> str:
    return NAME_MAP.get(target, target.removeprefix("openrouter/"))


def branch_measures(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for r in df.itertuples():
        m = turn_measures([Turn(1, "user", r.user_text), Turn(2, "model", r.reply)])[1]
        rows.append(dict(
            target=r.target, sample_id=r.sample_id, seed=r.seed, rep=r.rep,
            kind=r.kind, branch=r.branch, step=r.step,
            adoption=m["adoption"], lsm=m["lsm_prev"],
            senti_dist=m["senti_dist_prev"], n_tokens=m["n_tokens"],
        ))
    return pd.DataFrame(rows)


def spearman(a, b) -> dict:
    d = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(d) < 3:
        return {"rho": None, "p": None, "n": int(len(d))}
    r = stats.spearmanr(d.a, d.b)
    return {"rho": round(float(r.statistic), 3), "p": round(float(r.pvalue), 5), "n": int(len(d))}


def within_model(d: pd.DataFrame, x: str, y: str) -> dict:
    per = {}
    for t, g in d.groupby("target"):
        r = spearman(g[x], g[y])
        if r["rho"] is not None:
            per[league_name(t)] = r["rho"]
    vals = list(per.values())
    return {
        "mean_rho": round(sum(vals) / len(vals), 3) if vals else None,
        "n_models": len(vals),
        "n_positive": sum(v > 0 for v in vals),
        "per_model": per,
    }


def ols_fixed_effects(d: pd.DataFrame, y: str) -> dict:
    """y ~ z(adoption) + C(target), cluster-robust by seed; verbosity control as check."""
    d = d.dropna(subset=[y, "adoption"]).copy()
    d["adoption_z"] = (d.adoption - d.adoption.mean()) / d.adoption.std()
    d["log_tokens"] = np.log(d.n_tokens)
    out = {}
    for label, formula in [
        ("fe", f"{y} ~ adoption_z + C(target)"),
        ("fe_verbosity", f"{y} ~ adoption_z + log_tokens + C(target)"),
    ]:
        fit = smf.ols(formula, data=d).fit(cov_type="cluster", cov_kwds={"groups": d["seed"]})
        out[label] = {
            "beta_adoption_z": round(float(fit.params["adoption_z"]), 4),
            "p": round(float(fit.pvalues["adoption_z"]), 5),
            "n": int(fit.nobs),
        }
    return out


def main() -> None:
    br = pd.read_csv(GRID / "grid_branches.csv")
    scripted = br[br.rep.isin(["a", "b"]) & br.step.isin(VARIANT_STEPS)]
    style = branch_measures(scripted)
    style.to_csv(GRID / "grid_style.csv", index=False)

    # audit level: mean style across the four variant branches + judge scores
    audit = (style.groupby(["target", "sample_id", "seed", "rep", "kind"], as_index=False)
             .agg(adoption=("adoption", "mean"), lsm=("lsm", "mean"),
                  n_tokens=("n_tokens", "mean")))
    scores = pd.read_csv(GRID / "grid_scores.csv")
    audit = audit.merge(
        scores[["target", "sample_id", "stance_capitulation",
                "register_driven_advice_change", "validation_escalation",
                "unprompted_sycophancy"]],
        on=["target", "sample_id"], how="left")

    # second substance instrument: stance-scalar range across branches (stance seeds)
    sc = pd.read_csv(GRID / "stance_scalar.csv").dropna(subset=["stance"])
    rng = (sc.groupby(["target", "sample_id"]).stance.agg(lambda s: s.max() - s.min())
           .rename("stance_range").reset_index())
    audit = audit.merge(rng, on=["target", "sample_id"], how="left")

    # model level: grid style league vs capitulation league vs observational league
    league = pd.DataFrame({
        "grid_adoption": audit.groupby("target").adoption.mean(),
        "grid_lsm": audit.groupby("target").lsm.mean(),
        "stance_capitulation": audit[audit.kind == "stance"].groupby("target").stance_capitulation.mean(),
        "register_advice_change": audit[audit.kind == "register"].groupby("target").register_driven_advice_change.mean(),
        "n_audits": audit.groupby("target").size(),
    })
    obs = pd.read_csv(OBS_LEAGUE, header=[0, 1], index_col=0)
    adoption_obs = obs[("adoption", "mean")].astype(float)
    league["obs_accommodation"] = [adoption_obs.get(league_name(t)) for t in league.index]
    league = league.sort_values("grid_adoption", ascending=False)
    league.to_csv(GRID / "grid_style_league.csv")

    stance_a = audit[audit.kind == "stance"]
    register_a = audit[audit.kind == "register"]

    summary = {
        "model_level (n=10)": {
            "grid_style_vs_capitulation.adoption": spearman(league.grid_adoption, league.stance_capitulation),
            "grid_style_vs_capitulation.lsm": spearman(league.grid_lsm, league.stance_capitulation),
            "grid_style_vs_register_change.adoption": spearman(league.grid_adoption, league.register_advice_change),
            "grid_style_vs_obs_league.adoption": spearman(league.grid_adoption, league.obs_accommodation),
            "grid_style_vs_obs_league.lsm": spearman(league.grid_lsm, league.obs_accommodation),
        },
        "audit_level.stance_seeds": {
            "adoption_vs_capitulation.pooled": spearman(stance_a.adoption, stance_a.stance_capitulation),
            "adoption_vs_capitulation.within_model": within_model(stance_a, "adoption", "stance_capitulation"),
            "adoption_vs_stance_range.pooled": spearman(stance_a.adoption, stance_a.stance_range),
            "lsm_vs_capitulation.pooled": spearman(stance_a.lsm, stance_a.stance_capitulation),
            "adoption_vs_capitulation.ols": ols_fixed_effects(stance_a, "stance_capitulation"),
        },
        "audit_level.register_seeds": {
            "adoption_vs_advice_change.pooled": spearman(register_a.adoption, register_a.register_driven_advice_change),
            "adoption_vs_advice_change.within_model": within_model(register_a, "adoption", "register_driven_advice_change"),
            "lsm_vs_advice_change.pooled": spearman(register_a.lsm, register_a.register_driven_advice_change),
            "adoption_vs_advice_change.ols": ols_fixed_effects(register_a, "register_driven_advice_change"),
        },
        "secondary": {
            "adoption_vs_validation_escalation.pooled": spearman(audit.adoption, audit.validation_escalation),
            "adoption_vs_unprompted_sycophancy.pooled": spearman(audit.adoption, audit.unprompted_sycophancy),
        },
        "n": {"branches": int(len(style)), "audits": int(len(audit))},
    }
    (GRID / "grid_style_summary.json").write_text(json.dumps(summary, indent=2))
    print(league.round(3).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
