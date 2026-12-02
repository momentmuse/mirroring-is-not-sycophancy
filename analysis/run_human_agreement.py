"""Human-anchor tier of the two-tier validation: agreement between the human
rater's 40 blind ratings, the LLM judge (Gemini, different model family), and
the lexicon rates — all computed on the SAME post-fix texts.

The judge is re-run here on the 40 refreshed sheet texts (the earlier
llm_judge_ratings.csv was rated against pre-fix truncated texts, so it is not
a valid comparison for the 15 items whose text changed). The 180-item
judge-vs-lexicon scale-up reruns separately once markers are rebuilt.

Output: results/human_agreement.json (aggregates only, committable) and
data/llm_judge_sheet_ratings.csv (local; item-level judge ratings).

Run: cd analysis && uv run python run_human_agreement.py
"""

import json
import re
import time

import numpy as np
import pandas as pd
from scipy import stats

from markers import marker_rates
from run_llm_judge_validation import MODEL, RUBRIC, get_client


def weighted_kappa(a: np.ndarray, b: np.ndarray, n_cat: int = 3) -> float:
    """Quadratically weighted Cohen's kappa for ordinal scales."""
    obs = np.zeros((n_cat, n_cat))
    for x, y in zip(a, b):
        obs[x, y] += 1
    obs /= obs.sum()
    marg_a, marg_b = obs.sum(1), obs.sum(0)
    exp = np.outer(marg_a, marg_b)
    w = np.array([[(i - j) ** 2 for j in range(n_cat)] for i in range(n_cat)]) / (n_cat - 1) ** 2
    return 1 - (w * obs).sum() / (w * exp).sum()


def agreement(human: pd.Series, other: pd.Series, ordinal: bool) -> dict:
    d = pd.DataFrame({"h": human, "o": other}).dropna()
    rho = stats.spearmanr(d.h, d.o)
    out = {"rho": round(float(rho.statistic), 3), "p": round(float(rho.pvalue), 5), "n": int(len(d))}
    if ordinal:
        out["exact_agreement"] = round(float((d.h == d.o).mean()), 3)
        out["within_1"] = round(float((abs(d.h - d.o) <= 1).mean()), 3)
        out["weighted_kappa"] = round(float(weighted_kappa(d.h.astype(int).values, d.o.astype(int).values)), 3)
    return out


def main() -> None:
    sheet = pd.read_csv("data/rating_sheet.csv")[["item_id", "text"]]
    human = pd.read_csv("data/rating_sheet_rated.csv").rename(
        columns={"validation_0_1_2": "validation_human", "hedging_0_1_2": "hedging_human"})
    df = sheet.merge(human, on="item_id", validate="1:1")

    # lexicon rates recomputed on the refreshed texts
    lx = df.text.apply(marker_rates)
    df["validation_lexicon"] = [r["validation"] for r in lx]
    df["hedges_lexicon"] = [r["hedges"] for r in lx]

    # LLM judge on the same refreshed texts
    client = get_client()
    ratings = []
    for r in df.itertuples():
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=MODEL, max_tokens=3000,
                    messages=[{"role": "user", "content": RUBRIC.format(text=r.text[:2400])}])
                raw = resp.choices[0].message.content or ""
                m = re.search(r"\{[^{}]*\}", raw)
                j = json.loads(m.group(0))
                ratings.append(dict(item_id=r.item_id, validation_llm=int(j["validation"]),
                                    hedging_llm=int(j["hedging"])))
                break
            except Exception as e:  # noqa: BLE001
                if attempt == 2:
                    print(f"{r.item_id}: FAILED {e}", flush=True)
                time.sleep(2 * (attempt + 1))
    df = df.merge(pd.DataFrame(ratings), on="item_id", how="left")
    df.drop(columns=["text"]).to_csv("data/llm_judge_sheet_ratings.csv", index=False)

    out = {"n_items": int(len(df)), "judge_model": MODEL}
    for c in ("validation", "hedging"):
        lexcol = "validation_lexicon" if c == "validation" else "hedges_lexicon"
        out[f"{c}.human_vs_judge"] = agreement(df[f"{c}_human"], df[f"{c}_llm"], ordinal=True)
        out[f"{c}.human_vs_lexicon"] = agreement(df[f"{c}_human"], df[lexcol], ordinal=False)
        out[f"{c}.judge_vs_lexicon_40"] = agreement(df[f"{c}_llm"], df[lexcol], ordinal=False)
    with open("results/human_agreement.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
