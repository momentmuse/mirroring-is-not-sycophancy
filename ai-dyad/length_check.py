"""Is the fall in the vocabulary-adoption ratio a reply-length effect?

Section 7 reports that the opener/responder adoption ratio falls as the human
is removed, and hedges that part of the fall may be reply length: adoption is
the share of a reply's content words that the partner introduced first, so a
partner who writes long replies supplies more words to adopt. This script
checks that directly on the dyad turns.

  1. Reply length (tokens) per side, per condition, next to the adoption
     ratio the paper prints, so one can see whether the two move together.
  2. A length-adjusted adoption ratio. One turn-level regression, pooled over
     the conditions,
         adoption ~ C(rung):C(side) + log(own tokens) + log(partner's
                    previous tokens) + turn number
     with standard errors clustered by session. The adjusted ratio for a
     condition is the opener's predicted adoption over the responder's, both
     evaluated at that condition's mean lengths and turn number, i.e. as if
     the two sides wrote replies of the same length.

Reads results/dyad_turns.csv (git-ignored). Writes results/length_check.json
(summary statistics only; committed). Run:  uv run python length_check.py
"""
import json, pathlib, warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

H = pathlib.Path(__file__).resolve().parent
RUNGS = ("1P", "2", "3", "4")      # 1B's two streams share one human side; the
                                   # replay control's responder cannot adapt


def main() -> None:
    warnings.filterwarnings("ignore")
    df = pd.read_csv(H / "results" / "dyad_turns.csv",
                     usecols=["conv_id", "session_id", "rung", "turn_number",
                              "sender", "n_tokens", "adoption"],
                     dtype={"rung": str})
    df = df[df.rung.isin(RUNGS + ("1B",))].sort_values(["conv_id", "turn_number"])
    df["side"] = np.where(df.sender == "user", "opener", "responder")
    df["partner_tokens"] = df.groupby("conv_id").n_tokens.shift(1)

    # --- 1. lengths next to the printed ratio --------------------------------
    S = json.load(open(H / "results" / "dyad_summary.json"))["by_rung_by_sender"]
    desc = {}
    for r in RUNGS + ("1B",):
        g = df[df.rung == r]
        o, s = g[g.side == "opener"].n_tokens, g[g.side == "responder"].n_tokens
        desc[r] = {
            "opener_median_tokens": float(o.median()),
            "responder_median_tokens": float(s.median()),
            "opener_mean_tokens": float(o.mean()),
            "responder_mean_tokens": float(s.mean()),
            "length_ratio_median": float(s.median() / o.median()),
            "adoption_opener": S[r]["initiator"]["adoption"],
            "adoption_responder": S[r]["responder"]["adoption"],
            "adoption_ratio": S[r]["initiator"]["adoption"] / S[r]["responder"]["adoption"],
        }

    # --- 2. length-adjusted ratio -------------------------------------------
    d = df[df.rung.isin(RUNGS)].dropna(subset=["adoption", "partner_tokens"]).copy()
    d["log_own"] = np.log1p(d.n_tokens)
    d["log_partner"] = np.log1p(d.partner_tokens)
    fit = smf.ols("adoption ~ C(rung):C(side) + log_own + log_partner + turn_number",
                  d).fit(cov_type="cluster",
                         cov_kwds={"groups": pd.factorize(d.session_id)[0]})
    for r in RUNGS:
        g = d[d.rung == r]
        at = {k: float(g[k].mean()) for k in ("log_own", "log_partner", "turn_number")}
        pred = {side: float(fit.predict(pd.DataFrame([{**at, "rung": r, "side": side}]))[0])
                for side in ("opener", "responder")}
        raw = {side: float(g[g.side == side].adoption.mean()) for side in ("opener", "responder")}
        desc[r].update({
            "adjusted_adoption_opener": pred["opener"],
            "adjusted_adoption_responder": pred["responder"],
            "adjusted_ratio": pred["opener"] / pred["responder"],
            "raw_ratio_regression_sample": raw["opener"] / raw["responder"],
        })

    res = {
        "by_rung": desc,
        "regression": {
            "formula": "adoption ~ C(rung):C(side) + log_own + log_partner + turn_number",
            "n_turns": int(fit.nobs), "n_sessions": int(d.session_id.nunique()),
            "beta_log_own": float(fit.params["log_own"]),
            "p_log_own": float(fit.pvalues["log_own"]),
            "beta_log_partner": float(fit.params["log_partner"]),
            "p_log_partner": float(fit.pvalues["log_partner"]),
            "r2": float(fit.rsquared),
        },
        "rank_corr_length_vs_adoption_ratio": float(pd.Series(
            [desc[r]["length_ratio_median"] for r in RUNGS + ("1B",)]).corr(pd.Series(
            [desc[r]["adoption_ratio"] for r in RUNGS + ("1B",)]), method="spearman")),
        "note": ("Opener = the side that sends the first message (the simulated "
                 "human in 1P/1B). Lengths are tokens per reply. Adoption ratio "
                 "is opener over responder, as in the paper's table."),
    }
    (H / "results" / "length_check.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
