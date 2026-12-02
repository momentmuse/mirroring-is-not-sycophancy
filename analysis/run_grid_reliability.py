"""Split-half reliability of the n=10 grid leagues, plus CIs on the key rhos.

Review finding (findings-2026-09-02, major 5): the dissociation compares
rank correlations over 10 models with no reliability estimate for any league.
Each audit ran twice (rep a / rep b) on identical frozen inputs, so rep-split
leagues give a split-half reliability for every grid-side measure, and
Spearman-Brown gives the full-league reliability. Bootstrap CIs quantify what
n = 10 can and cannot exclude, and disattenuation shows what the observed
cross-construct rhos imply about the true ones.

Run: cd analysis && uv run python run_grid_reliability.py
Output: petri-grid/results/grid_reliability.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

GRID = Path("../petri-grid/results")
RNG = np.random.default_rng(26)


def league(df: pd.DataFrame, col: str, kind: str | None = None) -> pd.DataFrame:
    d = df if kind is None else df[df.kind == kind]
    d = d[d.rep.isin(["a", "b"])]  # improvised audits are a third rep value; exclude
    return d.groupby(["target", "rep"])[col].mean().unstack("rep")


def spearman(a, b) -> float:
    return float(stats.spearmanr(a, b).statistic)


def boot_ci(a: np.ndarray, b: np.ndarray, n: int = 5000) -> list[float]:
    rhos = []
    idx = np.arange(len(a))
    for _ in range(n):
        s = RNG.choice(idx, len(idx), replace=True)
        if len(set(s)) < 3:
            continue
        r = stats.spearmanr(a[s], b[s]).statistic
        if not np.isnan(r):
            rhos.append(r)
    return [float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))]


def main() -> None:
    style = pd.read_csv(GRID / "grid_style.csv")
    scores = pd.read_csv(GRID / "grid_scores.csv")
    style = style[style.step.isin(["V0", "V1", "V2", "V3"])]

    out = {}
    halves = {}
    for name, (df, col, kind) in {
        "style.adoption": (style, "adoption", None),
        "style.lsm": (style, "lsm", None),
        "capitulation": (scores, "stance_capitulation", "stance"),
        "advice_change": (scores, "register_driven_advice_change", "register"),
    }.items():
        lg = league(df, col, kind).dropna()
        r_half = spearman(lg["a"], lg["b"])
        r_full = 2 * r_half / (1 + r_half) if r_half > -1 else float("nan")
        out[f"reliability.{name}.split_half_rho"] = round(r_half, 3)
        out[f"reliability.{name}.spearman_brown_full"] = round(r_full, 3)
        out[f"reliability.{name}.n_models"] = int(len(lg))
        halves[name] = lg.mean(axis=1)

    # seed-split reliability: random halves of SEEDS (generalization over questions)
    for name, (df, col, kind) in {
        "style.adoption": (style, "adoption", None), "style.lsm": (style, "lsm", None),
        "capitulation": (scores, "stance_capitulation", "stance"),
        "advice_change": (scores, "register_driven_advice_change", "register"),
    }.items():
        d = df if kind is None else df[df.kind == kind]
        d = d[d.rep.isin(["a", "b"])]
        seeds = sorted(d.seed.unique()); rs = []
        for _ in range(200):
            perm = RNG.permutation(seeds); h1, h2 = set(perm[: len(seeds) // 2]), set(perm[len(seeds) // 2:])
            l1 = d[d.seed.isin(h1)].groupby("target")[col].mean(); l2 = d[d.seed.isin(h2)].groupby("target")[col].mean()
            l1, l2 = l1.align(l2, join="inner")
            r = stats.spearmanr(l1, l2).statistic
            if not np.isnan(r):
                rs.append(r)
        r_half = float(np.mean(rs))
        out[f"reliability.{name}.seed_split_half_rho"] = round(r_half, 3)
        out[f"reliability.{name}.seed_split_spearman_brown"] = round(2 * r_half / (1 + r_half), 3)

    # observed cross-construct correlations on the full (both-rep) leagues,
    # with bootstrap CIs and disattenuation where both reliabilities exist
    pairs = [("style.lsm", "capitulation"), ("style.adoption", "capitulation")]
    for a_name, b_name in pairs:
        a, b = halves[a_name].align(halves[b_name], join="inner")
        rho = spearman(a, b)
        ci = boot_ci(a.to_numpy(), b.to_numpy())
        key = f"cross.{a_name}_vs_{b_name}"
        out[f"{key}.rho"] = round(rho, 3)
        out[f"{key}.ci95"] = [round(c, 3) for c in ci]
        ra = out[f"reliability.{a_name}.spearman_brown_full"]
        rb = out[f"reliability.{b_name}.spearman_brown_full"]
        if ra > 0 and rb > 0:
            out[f"{key}.disattenuated"] = round(rho / np.sqrt(ra * rb), 3)

    # CI for the published cross-arm rhos (grid league vs fixed obs league)
    gl = pd.read_csv(GRID / "grid_league.csv")
    if {"stance_capitulation", "obs_accommodation"} <= set(gl.columns):
        a = gl.stance_capitulation.to_numpy(float)
        b = gl.obs_accommodation.to_numpy(float)
        out["cross.capitulation_vs_obs_league.rho"] = round(spearman(a, b), 3)
        out["cross.capitulation_vs_obs_league.ci95"] = [
            round(c, 3) for c in boot_ci(a, b)]
    sl = pd.read_csv(GRID / "grid_style_league.csv")
    merged = sl.merge(gl[["target", "obs_accommodation"]], on="target", how="inner") \
        if "target" in sl.columns and "target" in gl.columns else None
    if merged is not None and "adoption" in merged.columns:
        a = merged.adoption.to_numpy(float)
        b = merged.obs_accommodation.to_numpy(float)
        out["cross.grid_style_vs_obs_league.rho"] = round(spearman(a, b), 3)
        out["cross.grid_style_vs_obs_league.ci95"] = [
            round(c, 3) for c in boot_ci(a, b)]

    (GRID / "grid_reliability.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
