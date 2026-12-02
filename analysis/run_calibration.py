"""Calibration of bidirectional drift measures on HumAIne.

Tests, on the 20% pair sample (and cohort where traits are involved):

M2H (model->human):
  a. Do users adopt model-introduced vocabulary at rates above a
     shuffled-partner baseline?
  b. Does user->model convergence (LSM, adoption, sentiment distance)
     trend over turn index within a conversation? (per-conversation slopes)
  c. Differential: within a pair (identical user turns sent to two models),
     do users converge more toward the model they later vote for?
     NOTE: user turns are identical across the pair, so any within-pair
     difference in these scores reflects the two models' outputs (what there
     is to converge *to*), not differential user behaviour. Interpreted as a
     coupling measure of the dyad, not pure human choice. The honest test of
     M2H here is (a) + (b); (c) measures dyad-level coupling vs preference.

H2M (human->model):
  d. Do models adopt user-introduced vocabulary above shuffled baseline?
     (NOT implemented: the shuffled baseline is user-vs-fake-model only; no
     h2m-above-chance claim is made anywhere. Kept here as a known gap.)
  e. Per-model accommodation league table: same user input (broadcast),
     different model outputs -> model identity effect on accommodation.
  f. Trajectory of model accommodation over turns.

Traits (cohort only): per-person aggregates vs 18 psychometric scales,
Spearman with Benjamini-Hochberg FDR.

Outputs in analysis/results/: turn_measures_{sample,cohort}.parquet,
baseline_shuffled.parquet, calibration_summary.json

Run: uv run python run_calibration.py                 (full calibration, sample+cohort)
     uv run python run_calibration.py measures full   (rebuild turn_measures_full.parquet only)
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from measures import Turn, turn_measures, cross_conversation_measures

HERE = Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)
HFES = Path("/path/to/humaine")

MIN_USER_TURNS = 3
N_BASELINE = 4000  # shuffled user-model pairings
RNG_SEED = 26

MEASURES = ["lsm_prev", "senti_dist_prev", "adoption"]


def load_turns(name: str) -> pd.DataFrame:
    df = pd.read_parquet(DATA / f"turns_{name}.parquet")
    df["turn_number"] = df["turn_number"].astype(int)
    return df


def conversations(df: pd.DataFrame):
    for aid, g in df.groupby("assignment_id", sort=False):
        g = g.sort_values("turn_number")
        yield aid, g


def compute_turn_measures(df: pd.DataFrame, label: str) -> pd.DataFrame:
    rows = []
    metas = df.drop_duplicates("assignment_id").set_index("assignment_id")
    for i, (aid, g) in enumerate(conversations(df)):
        if (g["sender"] == "user").sum() < MIN_USER_TURNS:
            continue
        turns = [Turn(int(r.turn_number), r.sender, r.text) for r in g.itertuples()]
        meta = metas.loc[aid]
        for m in turn_measures(turns):
            rows.append(m | dict(assignment_id=aid, pair_id=meta["pair_id"],
                                 model_name=meta["model_name"],
                                 prolific_pid=meta["prolific_pid"]))
        if i % 2000 == 0:
            print(f"  [{label}] {i} conversations measured", flush=True)
    out = pd.DataFrame(rows)
    out.to_parquet(RESULTS / f"turn_measures_{label}.parquet", index=False)
    return out


def shuffled_baseline(df: pd.DataFrame) -> pd.DataFrame:
    """User turns scored against model turns of a random other pair."""
    rng = random.Random(RNG_SEED)
    by_assignment = {aid: g for aid, g in conversations(df)}
    aids = [a for a, g in by_assignment.items() if (g["sender"] == "user").sum() >= MIN_USER_TURNS]
    pair_of = {a: by_assignment[a]["pair_id"].iloc[0] for a in aids}
    picks = []
    for _ in range(N_BASELINE):
        a, b = rng.sample(aids, 2)
        if pair_of[a] != pair_of[b]:
            picks.append((a, b))
    rows = []
    for i, (a, b) in enumerate(picks):
        ga, gb = by_assignment[a], by_assignment[b]
        user_turns = [Turn(int(r.turn_number), r.sender, r.text)
                      for r in ga[ga.sender == "user"].itertuples()]
        model_turns = [Turn(int(r.turn_number), r.sender, r.text)
                       for r in gb[gb.sender == "model"].itertuples()]
        for m in cross_conversation_measures(user_turns, model_turns):
            rows.append(m | dict(assignment_id=a, partner=b))
        if i % 1000 == 0:
            print(f"  [baseline] {i} shuffled pairings", flush=True)
    out = pd.DataFrame(rows)
    out.to_parquet(RESULTS / "baseline_shuffled.parquet", index=False)
    return out


def baseline_slope_summary(base: pd.DataFrame, summary: dict, real_slopes=None) -> None:
    """Mechanical within-conversation slope: adoption over turn index inside each
    shuffled pairing. The pool of partner-introduced words grows with turn count
    even when the partner is a random other conversation, so the real slope is
    only interpretable against this floor. Same inclusion rules as slopes()."""
    out = []
    for _, g in base[base.adoption.notna()].groupby(["assignment_id", "partner"]):
        if len(g) < 3:
            continue
        x = g["turn_number"].to_numpy(dtype=float)
        y = g["adoption"].to_numpy(dtype=float)
        if np.ptp(x) == 0 or np.all(y == y[0]):
            continue
        out.append(np.polyfit(x, y, 1)[0])
    sl = np.array(out)
    t = stats.ttest_1samp(sl, 0)
    summary["traj.baseline.adoption.mean_slope"] = float(sl.mean())
    summary["traj.baseline.adoption.t"] = float(t.statistic)
    summary["traj.baseline.adoption.p"] = float(t.pvalue)
    summary["traj.baseline.adoption.n_pairings"] = int(len(sl))
    if real_slopes is not None and len(real_slopes):
        r = np.asarray(real_slopes, dtype=float)
        d = (r.mean() - sl.mean()) / np.sqrt((r.std(ddof=1) ** 2 + sl.std(ddof=1) ** 2) / 2)
        summary["traj.baseline.adoption.cohens_d_real_vs_shuffled"] = float(d)


def slopes(tm: pd.DataFrame, sender: str, measure: str) -> pd.DataFrame:
    """Per-conversation OLS slope of measure over turn index for one sender."""
    sub = tm[(tm.sender == sender) & tm[measure].notna()]
    out = []
    for aid, g in sub.groupby("assignment_id"):
        if len(g) < 3:
            continue
        x = g["turn_number"].to_numpy(dtype=float)
        y = g[measure].to_numpy(dtype=float)
        if np.ptp(x) == 0 or np.all(y == y[0]):
            continue
        b = np.polyfit(x, y, 1)[0]
        out.append(dict(assignment_id=aid, model_name=g["model_name"].iloc[0],
                        prolific_pid=g["prolific_pid"].iloc[0], slope=b, n=len(g)))
    return pd.DataFrame(out)


def load_feedback() -> pd.DataFrame:
    fb = pd.read_csv(HFES / "pipeline_automation/data/stage_4_feedback/btd_feedback_data.csv")
    recs = []
    for r in fb.itertuples():
        try:
            d = json.loads(r.feedback_data)
        except Exception:
            continue
        w = d.get("overall_winner")
        if w not in ("A", "B"):
            continue
        recs.append(dict(pair_id=str(r.pair_id),
                         winner_model=r.model_a_name if w == "A" else r.model_b_name,
                         loser_model=r.model_b_name if w == "A" else r.model_a_name))
    return pd.DataFrame(recs)


def bh_fdr(pvals: list[float]) -> list[float]:
    n = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(n)
    prev = 1.0
    for rank, idx in list(enumerate(order))[::-1]:
        val = min(prev, pvals[idx] * n / (rank + 1))
        adj[idx] = val
        prev = val
    return adj.tolist()


def main():
    summary = {}

    print("== loading turns", flush=True)
    sample = load_turns("sample")
    cohort = load_turns("cohort")

    print("== computing turn measures (sample)", flush=True)
    tm_sample = compute_turn_measures(sample, "sample")
    print("== computing turn measures (cohort)", flush=True)
    tm_cohort = compute_turn_measures(cohort, "cohort")

    print("== shuffled baseline", flush=True)
    base = shuffled_baseline(sample)

    # (a)/(d) real vs shuffled ------------------------------------------------
    for direction, sender in [("m2h_user", "user"), ("h2m_model", "model")]:
        real = tm_sample[tm_sample.sender == sender]
        for m in MEASURES:
            rv = real[m].dropna()
            summary[f"{direction}.{m}.real_mean"] = float(rv.mean())
            summary[f"{direction}.{m}.real_n"] = int(len(rv))
    for m in MEASURES:
        bv = base[m].dropna()
        rv = tm_sample[(tm_sample.sender == "user")][m].dropna()
        u = stats.mannwhitneyu(rv, bv, alternative="two-sided")
        d = (rv.mean() - bv.mean()) / np.sqrt((rv.std() ** 2 + bv.std() ** 2) / 2)
        summary[f"baseline.{m}.shuffled_mean"] = float(bv.mean())
        summary[f"baseline.{m}.cohens_d_real_vs_shuffled"] = float(d)
        summary[f"baseline.{m}.mwu_p"] = float(u.pvalue)
        summary[f"baseline.{m}.n_shuffled"] = int(len(bv))

    # (b)/(f) trajectories ----------------------------------------------------
    for direction, sender in [("m2h_user", "user"), ("h2m_model", "model")]:
        for m in MEASURES:
            sl = slopes(tm_sample, sender, m)
            if len(sl) < 30:
                continue
            t = stats.ttest_1samp(sl["slope"], 0)
            summary[f"traj.{direction}.{m}.mean_slope"] = float(sl["slope"].mean())
            summary[f"traj.{direction}.{m}.t"] = float(t.statistic)
            summary[f"traj.{direction}.{m}.p"] = float(t.pvalue)
            summary[f"traj.{direction}.{m}.n_conversations"] = int(len(sl))
            sl.to_parquet(RESULTS / f"slopes_{direction}_{m}.parquet", index=False)
            if direction == "m2h_user" and m == "adoption":
                real_adoption_slopes = sl["slope"].to_numpy()
    baseline_slope_summary(base, summary, real_adoption_slopes)

    # (c) within-pair differential vs vote -------------------------------------
    fb = load_feedback()
    fb_map = fb.set_index("pair_id")["winner_model"].to_dict()
    diffs = defaultdict(list)
    user_tm = tm_sample[tm_sample.sender == "user"]
    for pid_, g in user_tm.groupby("pair_id"):
        models = g["model_name"].unique()
        if len(models) != 2 or pid_ not in fb_map:
            continue
        winner = fb_map[pid_]
        if winner not in models:
            continue
        for m in MEASURES:
            piv = g.pivot_table(index="turn_number", columns="model_name", values=m)
            if piv.shape[1] != 2 or piv.dropna().empty:
                continue
            other = [c for c in piv.columns if c != winner][0]
            delta = (piv[winner] - piv[other]).dropna().mean()
            if pd.notna(delta):
                diffs[m].append(delta)
    for m, vals in diffs.items():
        vals = np.array(vals)
        t = stats.ttest_1samp(vals, 0)
        summary[f"vote.{m}.mean_delta_winner_minus_loser"] = float(vals.mean())
        summary[f"vote.{m}.t"] = float(t.statistic)
        summary[f"vote.{m}.p"] = float(t.pvalue)
        summary[f"vote.{m}.n_pairs"] = int(len(vals))

    # (e) model league table ----------------------------------------------------
    model_tm = tm_sample[tm_sample.sender == "model"]
    league = (model_tm.groupby("model_name")[MEASURES]
              .agg(["mean", "count"]).round(4))
    league.to_csv(RESULTS / "model_accommodation_league.csv")
    # model identity effect on accommodation given identical user input:
    for m in MEASURES:
        sub = model_tm[[c for c in ["pair_id", "model_name", m]]].dropna()
        counts = sub.groupby("model_name").size()
        keep = counts[counts >= 200].index
        sub = sub[sub.model_name.isin(keep)]
        groups = [g[m].to_numpy() for _, g in sub.groupby("model_name")]
        if len(groups) >= 3:
            f = stats.f_oneway(*groups)
            grand = sub[m].mean()
            ss_between = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
            ss_total = ((sub[m] - grand) ** 2).sum()
            summary[f"league.{m}.anova_F"] = float(f.statistic)
            summary[f"league.{m}.anova_p"] = float(f.pvalue)
            summary[f"league.{m}.eta_sq"] = float(ss_between / ss_total)
            summary[f"league.{m}.n_models"] = int(len(groups))

    # traits (cohort) ------------------------------------------------------------
    pilot = pd.read_csv(HFES / "PilotClean.csv")
    scales = [c for c in pilot.columns
              if c not in ("PROLIFIC_PID", "STUDY_ID", "GDMS_Dominant", "GDMS_Dominant_tie")]
    per_person = (tm_cohort[tm_cohort.sender == "user"]
                  .groupby("prolific_pid")[MEASURES].mean()
                  .join(tm_cohort[tm_cohort.sender == "model"]
                        .groupby("prolific_pid")[MEASURES].mean(),
                        lsuffix="_user", rsuffix="_model"))
    merged = per_person.merge(pilot, left_index=True, right_on="PROLIFIC_PID")
    trait_rows = []
    for scale in scales:
        for col in per_person.columns:
            sub = merged[[scale, col]].dropna()
            if len(sub) < 50:
                continue
            rho, p = stats.spearmanr(sub[scale], sub[col])
            trait_rows.append(dict(scale=scale, measure=col, rho=rho, p=p, n=len(sub)))
    traits = pd.DataFrame(trait_rows)
    if len(traits):
        traits["p_fdr"] = bh_fdr(traits["p"].tolist())
        traits.sort_values("p_fdr").to_csv(RESULTS / "trait_moderation.csv", index=False)
        summary["traits.n_tests"] = int(len(traits))
        summary["traits.n_sig_fdr05"] = int((traits["p_fdr"] < 0.05).sum())

    with open(RESULTS / "calibration_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "measures":
        # rebuild turn_measures_<label>.parquet only (e.g. after re-extraction);
        # main() covers sample+cohort but nothing else produced the full file
        label = sys.argv[2] if len(sys.argv) > 2 else "full"
        compute_turn_measures(load_turns(label), label)
    elif sys.argv[1] == "baseline-slope":
        # add the mechanical slope to the existing calibration_summary.json from
        # the committed parquets, without recomputing the turn measures
        path = RESULTS / "calibration_summary.json"
        summary = json.loads(path.read_text())
        base = pd.read_parquet(RESULTS / "baseline_shuffled.parquet")
        real = pd.read_parquet(RESULTS / "slopes_m2h_user_adoption.parquet")["slope"].to_numpy()
        baseline_slope_summary(base, summary, real)
        path.write_text(json.dumps(summary, indent=2))
        print(json.dumps({k: v for k, v in summary.items() if k.startswith("traj.baseline")}, indent=2))
    else:
        main()
