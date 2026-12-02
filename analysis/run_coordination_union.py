"""Coordination asymmetry with the user leg repaired.

Review finding (findings-2026-09-02, major 2): the published 5x ratio
(model-to-user C = 0.030 vs user-to-model C = 0.006) compares a clean leg
against a doubly attenuated one. (a) The user read BOTH replies, but the user
leg conditions on the own-strand reply only, so exposure is mismeasured
one-sidedly. (b) Exhibits are any-occurrence, which saturates on long model
turns, leaving the user leg little variance to condition on.

Repairs, on session-deduplicated user replies (one per pair per turn):
  union exposure   user leg conditions on the OR of both strands' preceding
                   model turns (the exposure the user actually had)
  density models   logistic exhibit ~ partner's previous marker RATE +
                   own log-length, both directions (rates do not saturate)

Run: cd analysis && uv run python run_coordination_union.py
Output: results/coordination_union.json
"""

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm

from measures import LSM_CATEGORIES, tokens
from run_calibration import load_turns


def main() -> None:
    df = load_turns("sample").sort_values(["assignment_id", "turn_number"]).reset_index(drop=True)
    toks = [tokens(t) for t in df.text]
    df["log_len"] = np.log1p([len(t) for t in toks])
    for cat, words in LSM_CATEGORIES.items():
        df[f"ex_{cat}"] = [any(t in words for t in tl) for tl in toks]
        df[f"rate_{cat}"] = [sum(t in words for t in tl) / max(len(tl), 1) for tl in toks]
    df = df.drop(columns=["text"])

    # previous partner turn within strand
    prev = df.groupby("assignment_id").shift(1)
    is_reply = prev["sender"].notna() & (prev["sender"] != df["sender"])
    for cat in LSM_CATEGORIES:
        df[f"prev_ex_{cat}"] = prev[f"ex_{cat}"].where(is_reply)
        df[f"prev_rate_{cat}"] = prev[f"rate_{cat}"].where(is_reply)

    # sibling strand's aligned previous model turn, for user replies
    model_prev = df[df.sender == "model"][["pair_id", "turn_number", "assignment_id"]
                                          + [f"ex_{c}" for c in LSM_CATEGORIES]
                                          + [f"rate_{c}" for c in LSM_CATEGORIES]].copy()
    model_prev["turn_number"] += 1  # aligns with the user turn that follows it
    users = df[(df.sender == "user") & is_reply].copy()
    sib = users.merge(model_prev, on=["pair_id", "turn_number"],
                      suffixes=("", "_sib"))
    sib = sib[sib.assignment_id != sib.assignment_id_sib]
    # one user reply per session per turn (both strands carry identical text)
    sib = sib.sort_values("assignment_id").drop_duplicates(["pair_id", "turn_number"])

    def c_and_beta(frame, ex_col, prev_ex_fmt, prev_rate_fmt) -> dict:
        cs, betas_any, betas_rate = {}, {}, {}
        for cat in LSM_CATEGORIES:
            y = frame[ex_col.format(cat)].astype(int)
            x = frame[prev_ex_fmt.format(cat)].astype(int)
            if y.nunique() < 2 or x.nunique() < 2:
                continue
            cs[cat] = float(y[x == 1].mean() - y.mean())
            X = sm.add_constant(pd.DataFrame({
                "prev": x, "log_len": frame.log_len}))
            try:
                betas_any[cat] = float(sm.Logit(y, X).fit(disp=0).params["prev"])
            except Exception:  # noqa: BLE001
                pass
            pr = frame[prev_rate_fmt.format(cat)].astype(float)
            pr = (pr - pr.mean()) / (pr.std() or 1.0)  # z-scored for cross-leg comparability
            Xr = sm.add_constant(pd.DataFrame({"prev_rate": pr, "log_len": frame.log_len}))
            try:
                betas_rate[cat] = float(sm.Logit(y, Xr).fit(disp=0).params["prev_rate"])
            except Exception:  # noqa: BLE001
                pass
        return dict(mean_C=float(np.mean(list(cs.values()))),
                    mean_beta_any=float(np.mean(list(betas_any.values()))),
                    mean_beta_rate=float(np.mean(list(betas_rate.values()))),
                    n=int(len(frame)))

    out = {}
    # user leg: strand replication on deduped sessions, then union exposure
    out["user.strand"] = c_and_beta(sib, "ex_{}", "prev_ex_{}", "prev_rate_{}")
    for cat in LSM_CATEGORIES:
        sib[f"prev_ex_u_{cat}"] = (sib[f"prev_ex_{cat}"].astype(bool)
                                   | sib[f"ex_{cat}_sib"].astype(bool))
        sib[f"prev_rate_u_{cat}"] = (sib[f"prev_rate_{cat}"].astype(float)
                                     + sib[f"rate_{cat}_sib"].astype(float)) / 2
    out["user.union"] = c_and_beta(sib, "ex_{}", "prev_ex_u_{}", "prev_rate_u_{}")

    # model leg unchanged (its exposure was always correct)
    models = df[(df.sender == "model") & is_reply]
    out["model.strand"] = c_and_beta(models, "ex_{}", "prev_ex_{}", "prev_rate_{}")

    out["ratio.published_style"] = round(out["model.strand"]["mean_C"]
                                         / out["user.strand"]["mean_C"], 2) \
        if out["user.strand"]["mean_C"] else None
    out["ratio.union_corrected"] = round(out["model.strand"]["mean_C"]
                                         / out["user.union"]["mean_C"], 2) \
        if out["user.union"]["mean_C"] else None
    out["ratio.rate_betas"] = round(out["model.strand"]["mean_beta_rate"]
                                    / out["user.union"]["mean_beta_rate"], 2) \
        if out["user.union"]["mean_beta_rate"] else None

    with open("results/coordination_union.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
