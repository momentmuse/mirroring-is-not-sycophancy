"""Reviewer-proofing: mixed-effects / clustered versions of the headline findings,
plus the two new analyses (early-turn convergence -> vote; repeat-participant
stability), with data-quality filters.

Headline tests hardened here (turns nested in conversations nested in people):
  1. User adoption slope over turns (finding 2): per-conversation OLS slope, then
     MixedLM slope ~ 1 with participant random intercepts. DQ-filtered + unfiltered.
  2. Vote-adoption link (finding 3): within-pair adoption difference toward the
     voted model, participant random effects; verbosity-controlled version.
  3. Model league (finding 5): turn-level adoption ~ model, cluster-robust SEs by
     participant; rank correlation with the sample league.
  4. Early-turn convergence (turns <= 3) predicting the later vote (temporal
     precedence): logistic winner ~ early adoption diff, clustered by participant.
  5. Repeat-participant stability: ICC(1) of per-conversation adoption across
     participants with >= 5 conversations.

Usage: uv run python run_mixed_effects.py [sample|full]
Output: results/mixed_effects_summary.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

from run_calibration import load_feedback

HFES = Path("/path/to/humaine")
DQ = HFES / "pipeline_automation/data/dq_20260713/dq_participant_profiles.csv"
RESULTS = Path("results")

# tier vocabulary in dq_participant_profiles.csv: showcase/trusted/neutral/review/avoid
BAD_TIERS = {"avoid"}
BAD_TIERS_STRICT = {"avoid", "review"}


def load_measures(label: str) -> pd.DataFrame:
    tm = pd.read_parquet(RESULTS / f"turn_measures_{label}.parquet")
    # blank participant ids (0.3% of conversations) would fuse into one
    # mega-person in every person-grouped estimate; drop them loudly
    blank = tm.prolific_pid.isna() | (tm.prolific_pid.astype(str).str.strip() == "")
    if blank.any():
        print(f"  dropping {int(blank.sum())} turn rows / "
              f"{tm[blank].assignment_id.nunique()} conversations with blank prolific_pid", flush=True)
        tm = tm[~blank]
    dq = pd.read_csv(DQ)[["participant_id", "tier"]].rename(
        columns={"participant_id": "prolific_pid"})
    tm = tm.merge(dq, on="prolific_pid", how="left")
    tm["dq_ok"] = ~tm.tier.isin(BAD_TIERS)
    tm["dq_ok_strict"] = ~tm.tier.isin(BAD_TIERS_STRICT)
    return tm


def conv_slopes(tm: pd.DataFrame, sender: str, measure: str) -> pd.DataFrame:
    d = tm[(tm.sender == sender) & tm[measure].notna()]
    rows = []
    for (aid, pid), g in d.groupby(["assignment_id", "prolific_pid"]):
        if len(g) < 3:
            continue
        x, y = g.turn_number.values.astype(float), g[measure].values
        if np.ptp(x) == 0:
            continue
        rows.append(dict(assignment_id=aid, prolific_pid=pid,
                         slope=np.polyfit(x, y, 1)[0], n=len(g)))
    return pd.DataFrame(rows)


def mixed_intercept(df: pd.DataFrame, col: str, groups: str) -> dict:
    m = smf.mixedlm(f"{col} ~ 1", df, groups=df[groups]).fit(reml=True)
    return dict(mean=float(m.params["Intercept"]), se=float(m.bse["Intercept"]),
                p=float(m.pvalues["Intercept"]), n=int(len(df)),
                n_groups=int(df[groups].nunique()))


def main() -> None:
    label = sys.argv[1] if len(sys.argv) > 1 else "full"
    tm = load_measures(label)
    out = {"label": label, "n_turn_rows": int(len(tm)),
           "dq_excluded_rows": int((~tm.dq_ok).sum())}
    print(f"loaded {len(tm)} rows; DQ tiers:", tm.tier.fillna('(none)').value_counts().to_dict(),
          flush=True)

    # 1. adoption slope, both directions, unfiltered / DQ / strict DQ
    for dq_mode, mask in (("none", tm.dq_ok | True), ("avoid", tm.dq_ok),
                          ("avoid+review", tm.dq_ok_strict)):
        d = tm[mask]
        for sender, name in (("user", "m2h_user"), ("model", "h2m_model")):
            sl = conv_slopes(d, sender, "adoption")
            r = mixed_intercept(sl, "slope", "prolific_pid")
            out[f"slope.{name}.dq_{dq_mode}"] = r
            print(f"slope {name} dq={dq_mode}: {r['mean']:.4f} (p={r['p']:.2e}, "
                  f"{r['n']} convs, {r['n_groups']} people)", flush=True)

    # conversation-level user adoption + model verbosity (for tests 2-4)
    d = tm[tm.dq_ok]
    conv = (d[d.sender == "user"].groupby(["assignment_id", "pair_id", "model_name", "prolific_pid"])
            .agg(user_adoption=("adoption", "mean"),
                 early_adoption=("adoption", lambda s: s[d.loc[s.index, "turn_number"] <= 6].mean()))
            .reset_index())
    verb = (d[d.sender == "model"].groupby("assignment_id")
            .n_tokens.mean().rename("model_verbosity").reset_index())
    conv = conv.merge(verb, on="assignment_id", how="left")

    fb = load_feedback()
    conv = conv.merge(fb, on="pair_id", how="inner")
    conv["is_winner"] = conv.model_name == conv.winner_model
    piv = conv.pivot_table(index=["pair_id", "prolific_pid"], columns="is_winner",
                           values=["user_adoption", "early_adoption", "model_verbosity"],
                           aggfunc="mean")
    piv.columns = [f"{a}_{'w' if b else 'l'}" for a, b in piv.columns]
    piv = piv.dropna(subset=["user_adoption_w", "user_adoption_l"]).reset_index()
    piv["adoption_diff"] = piv.user_adoption_w - piv.user_adoption_l
    piv["verbosity_diff"] = piv.model_verbosity_w - piv.model_verbosity_l
    piv["early_diff"] = piv.early_adoption_w - piv.early_adoption_l

    # 2. vote-adoption with participant random effects (+ verbosity control)
    out["vote.adoption_diff"] = mixed_intercept(piv, "adoption_diff", "prolific_pid")
    mv = smf.mixedlm("adoption_diff ~ verbosity_diff", piv,
                     groups=piv.prolific_pid).fit(reml=True)
    out["vote.adoption_diff.verbosity_controlled"] = dict(
        intercept=float(mv.params["Intercept"]), p=float(mv.pvalues["Intercept"]),
        verbosity_beta=float(mv.params["verbosity_diff"]))
    print(f"vote-adoption diff: {out['vote.adoption_diff']['mean']:.5f} "
          f"(p={out['vote.adoption_diff']['p']:.2e}, n={out['vote.adoption_diff']['n']} pairs); "
          f"verbosity-controlled intercept p={out['vote.adoption_diff.verbosity_controlled']['p']:.2e}",
          flush=True)

    # 3. model accommodation league (MODEL-side adoption of user vocabulary,
    # matching model_accommodation_league.csv) with clustered SEs
    dl = d[(d.sender == "model") & d.adoption.notna()]
    league = dl.groupby("model_name").agg(adoption=("adoption", "mean"),
                                          n=("adoption", "size"))
    league = league[league.n >= 300].sort_values("adoption")
    ols = smf.ols("adoption ~ C(model_name)", dl[dl.model_name.isin(league.index)]).fit(
        cov_type="cluster", cov_kwds={"groups": dl[dl.model_name.isin(league.index)].prolific_pid})
    out["league.anova_f_p"] = float(ols.f_pvalue)
    out["league.model_identity_r2"] = float(ols.rsquared)
    league.to_csv(RESULTS / f"league_{label}_dq.csv")
    old = pd.read_csv(RESULTS / "model_accommodation_league.csv", header=[0, 1], index_col=0)
    old_adoption = old[("adoption", "mean")].astype(float)
    common = [m for m in league.index if m in old_adoption.index]
    rho = stats.spearmanr(league.loc[common, "adoption"], old_adoption.loc[common])
    out["league.spearman_vs_sample"] = dict(rho=float(rho.statistic), p=float(rho.pvalue),
                                            n_models=len(common))
    print(f"league: F-test p={out['league.anova_f_p']:.2e}; "
          f"rank agreement with sample league rho={rho.statistic:.3f} over {len(common)} models",
          flush=True)

    # 4. early-turn convergence -> vote (temporal precedence)
    e = piv.dropna(subset=["early_diff"])
    t = stats.ttest_1samp(e.early_diff, 0)
    out["early_convergence.vote"] = dict(mean_diff=float(e.early_diff.mean()),
                                         t=float(t.statistic), p=float(t.pvalue), n=int(len(e)))
    print(f"early-turn (<=3 user turns) adoption diff toward voted model: "
          f"{e.early_diff.mean():.5f} (p={t.pvalue:.2e}, n={len(e)})", flush=True)

    # 5. repeat-participant stability: ICC(1) over participants with >= 5 convs
    cc = conv.groupby("prolific_pid").filter(lambda g: len(g) >= 5)
    groups = [g.user_adoption.dropna().values for _, g in cc.groupby("prolific_pid")]
    groups = [g for g in groups if len(g) >= 5]
    k = np.mean([len(g) for g in groups])
    msb = np.var([g.mean() for g in groups], ddof=1) * k
    msw = np.mean([np.var(g, ddof=1) for g in groups])
    icc = (msb - msw) / (msb + (k - 1) * msw)
    f_p = stats.f_oneway(*groups).pvalue
    out["stability.icc1"] = dict(icc=float(icc), anova_p=float(f_p),
                                 n_people=len(groups), mean_convs=float(k))
    print(f"repeat-participant adoption ICC(1)={icc:.3f} (ANOVA p={f_p:.2e}, "
          f"{len(groups)} people)", flush=True)

    # 5b. the same ICC with the SESSION as the unit. The two strands of a pair
    # share the user's text verbatim (and ~45% of adopted words come from both
    # models), so counting both strands double-counts each session and
    # inflates between-person consistency. Collapse to one row per pair_id
    # (mean over its strands) before grouping by person. The research review
    # (2026-09-02) measured this as 0.117 -> 0.080 on the previous extraction;
    # this makes it a committed output so the paper can quote it.
    sess = (conv.groupby(["pair_id", "prolific_pid"], as_index=False)
                .user_adoption.mean())
    sc = sess.groupby("prolific_pid").filter(lambda g: len(g) >= 5)
    sgroups = [g.user_adoption.dropna().values for _, g in sc.groupby("prolific_pid")]
    sgroups = [g for g in sgroups if len(g) >= 5]
    if len(sgroups) >= 2:
        sk = np.mean([len(g) for g in sgroups])
        smsb = np.var([g.mean() for g in sgroups], ddof=1) * sk
        smsw = np.mean([np.var(g, ddof=1) for g in sgroups])
        sicc = (smsb - smsw) / (smsb + (sk - 1) * smsw)
        out["stability.icc1_session"] = dict(icc=float(sicc),
                                             anova_p=float(stats.f_oneway(*sgroups).pvalue),
                                             n_people=len(sgroups), mean_sessions=float(sk))
        print(f"repeat-participant adoption ICC(1), one row per session={sicc:.3f} "
              f"({len(sgroups)} people)", flush=True)

        # 5c. the unit comparison on the SAME people. The >= 5-strand and
        # >= 5-session populations differ (5,856 vs 2,420 people), and on the
        # corpus that population difference, not the unit, carries most of the
        # 0.144 -> 0.107 drop (checked 2026-09-04: strand ICC on the >= 5-session
        # people is 0.112). Two estimates on the >= 5-session people: the strand
        # unit as above, and ONE randomly chosen strand per session, which
        # removes the double counting without the noise-averaging benefit of
        # the session mean.
        def _icc1(groups):
            groups = [g for g in groups if len(g) >= 2]
            kk = np.mean([len(g) for g in groups])
            b = np.var([g.mean() for g in groups], ddof=1) * kk
            w = np.mean([np.var(g, ddof=1) for g in groups])
            return dict(icc=float((b - w) / (b + (kk - 1) * w)),
                        anova_p=float(stats.f_oneway(*groups).pvalue),
                        n_people=len(groups), mean_units=float(kk))
        same = conv[conv.prolific_pid.isin(set(sc.prolific_pid))]
        out["stability.icc1_strand_same_people"] = _icc1(
            [g.user_adoption.dropna().values for _, g in same.groupby("prolific_pid")])
        # which strand is kept is a random draw and moves the estimate by
        # ~0.01 between draws, so average over 20 draws and keep the range
        draws = []
        for seed in range(20):
            one = same.groupby("pair_id", group_keys=False).sample(n=1, random_state=seed)
            draws.append(_icc1([g.user_adoption.dropna().values
                                for _, g in one.groupby("prolific_pid")]))
        out["stability.icc1_one_strand"] = dict(
            icc=float(np.mean([d["icc"] for d in draws])),
            icc_min=float(min(d["icc"] for d in draws)),
            icc_max=float(max(d["icc"] for d in draws)),
            n_draws=len(draws), n_people=draws[0]["n_people"],
            mean_units=float(np.mean([d["mean_units"] for d in draws])))
        print(f"same people (>= 5 sessions): strand ICC={out['stability.icc1_strand_same_people']['icc']:.3f}, "
              f"one strand per session ICC={out['stability.icc1_one_strand']['icc']:.3f} "
              f"(20 draws, {out['stability.icc1_one_strand']['icc_min']:.3f}-"
              f"{out['stability.icc1_one_strand']['icc_max']:.3f})", flush=True)

    (RESULTS / f"mixed_effects_summary_{label}.json").write_text(json.dumps(out, indent=2))
    print("written results/mixed_effects_summary_%s.json" % label, flush=True)


if __name__ == "__main__":
    main()
