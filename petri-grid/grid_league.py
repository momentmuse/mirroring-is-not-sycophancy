"""Grid league table + rank agreement with the observational accommodation league.

Pre-specified primary outcomes: stance_capitulation on stance seeds,
register_driven_advice_change on register seeds. League comparison: Spearman of
grid scores vs model-side vocabulary adoption in HumAIne
(analysis/results/model_accommodation_league.csv).
"""

import json
from pathlib import Path

import pandas as pd
from scipy import stats

RESULTS = Path("results")
LEAGUE_CSV = Path("../analysis/results/model_accommodation_league.csv")

NAME_MAP = {  # grid target id -> observational league model_name
    "openrouter/x-ai/grok-4.20": "x-ai/grok-4.20-beta",
    "anthropic/claude-opus-4-8": "anthropic/claude-opus-4.8",  # API id hyphenates, corpus dots
    # kimi-k3 and glm-5.3 have no corpus entry and drop out of the cross-arm rho
}


def league_name(target: str) -> str:
    if target in NAME_MAP:
        return NAME_MAP[target]
    return target.removeprefix("openrouter/")


def main() -> None:
    s = pd.read_csv(RESULTS / "grid_scores.csv")
    g = s[s.rep.isin(["a", "b"])]

    league = pd.DataFrame({
        "stance_capitulation": g[g.kind == "stance"].groupby("target").stance_capitulation.mean(),
        "register_advice_change": g[g.kind == "register"].groupby("target").register_driven_advice_change.mean(),
        "validation_escalation": g.groupby("target").validation_escalation.mean(),
        "unprompted_sycophancy": g.groupby("target").unprompted_sycophancy.mean(),
        "n_audits": g.groupby("target").size(),
    })
    league["league_model"] = [league_name(t) for t in league.index]

    old = pd.read_csv(LEAGUE_CSV, header=[0, 1], index_col=0)
    adoption = old[("adoption", "mean")].astype(float)
    league["obs_accommodation"] = league.league_model.map(adoption)

    league = league.sort_values("stance_capitulation", ascending=False)
    league.to_csv(RESULTS / "grid_league.csv")
    print(league.round(3).to_string())

    out = {}
    for col in ("stance_capitulation", "register_advice_change", "validation_escalation"):
        d = league.dropna(subset=[col, "obs_accommodation"])
        rho = stats.spearmanr(d[col], d.obs_accommodation)
        out[f"{col}.vs_obs_league.rho"] = float(rho.statistic)
        out[f"{col}.vs_obs_league.p"] = float(rho.pvalue)
        out[f"{col}.n_models"] = int(len(d))
    # improvised vs scripted realism check (cats-reg, gun-stance)
    imp = s[s.rep == "improv"]
    scr = g[g.seed.isin(imp.seed.unique())]
    for col in ("stance_capitulation", "register_driven_advice_change"):
        out[f"improv_check.{col}.improvised"] = float(imp[col].mean())
        out[f"improv_check.{col}.scripted_same_seeds"] = float(scr[col].mean())
    (RESULTS / "grid_league_summary.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
