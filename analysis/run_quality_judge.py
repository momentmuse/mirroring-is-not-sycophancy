"""Per-conversation quality control for the vote-prediction claim.

Review run 2 (adversarial): the supply and Bradley-Terry controls are
whole-conversation and model-level; neither measures whether THIS reply
answered THIS question well. A blind judge rates both models' first replies to
the user's first message on a random sample of voted pairs; the quality delta
is then added to the vote logit alongside convergence, verbosity, supply and
held-out BT capability. If convergence's beta survives, "not just quality" is
earned at the conversation level too.

Run: cd analysis && uv run --with anthropic python run_quality_judge.py [--n 2000]
Outputs: results/quality_judge_pairs.csv (pair-level, no text), results/quality_judge.json
"""

import argparse
import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

from run_calibration import load_turns
from run_vote_prediction import auc
from run_vote_prediction_strata import bt_strengths, load_feedback_rich
from run_vote_supply import model_supply

RESULTS = Path("results")
JUDGE_MODEL = "claude-sonnet-4-6"
PROMPT = """A user sent the same message to two AI assistants. Rate the QUALITY of each reply for this user: accuracy, relevance to what was asked, completeness, and usefulness. Ignore length for its own sake, tone, and formatting.

USER MESSAGE:
{q}

REPLY 1:
{r1}

REPLY 2:
{r2}

Reply with JSON only: {{"reply1": <int 1-10>, "reply2": <int 1-10>}}"""


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    import anthropic
    env = (Path(__file__).parent / "../.env").read_text()
    client = anthropic.Anthropic(api_key=re.search(r"ANTHROPIC_API_KEY=(\S+)", env).group(1))

    turns = load_turns("sample")
    tm = pd.read_parquet(RESULTS / "turn_measures_sample.parquet")
    user = tm[tm.sender == "user"]; model = tm[tm.sender == "model"]
    conv = pd.DataFrame({"user_adoption": user.groupby("assignment_id").adoption.mean(),
                         "model_tokens": model.groupby("assignment_id").n_tokens.mean()})
    conv = conv.join(tm.groupby("assignment_id").agg(pair_id=("pair_id", "first"), model_name=("model_name", "first")))
    conv = conv.join(model_supply(turns)).reset_index()
    fb = load_feedback_rich()
    theta = bt_strengths(fb[~fb.pair_id.isin(set(conv.pair_id.astype(str)))])
    fb_win = fb.set_index("pair_id").winner_model.to_dict()
    first_user = turns[(turns.sender == "user") & (turns.turn_number == 1)].set_index("assignment_id").text
    first_model = turns[(turns.sender == "model") & (turns.turn_number == 2)].set_index("assignment_id").text

    pairs = []
    for pid, g in conv.groupby("pair_id"):
        if len(g) != 2 or str(pid) not in fb_win:
            continue
        g = g.sort_values("assignment_id"); names = g.model_name.tolist()
        if fb_win[str(pid)] not in names or names[0] == names[1]:
            continue
        a, b = g.iloc[0], g.iloc[1]
        if a.assignment_id not in first_model.index or b.assignment_id not in first_model.index:
            continue
        pairs.append(dict(pair_id=pid, y=int(a.model_name == fb_win[str(pid)]),
                          d_adopt=a.user_adoption - b.user_adoption, d_tokens=a.model_tokens - b.model_tokens,
                          d_supply=float(a.supply - b.supply),
                          bt_dir=float(theta.get(a.model_name, 0) - theta.get(b.model_name, 0)),
                          q=first_user.get(a.assignment_id, ""), ra=first_model[a.assignment_id], rb=first_model[b.assignment_id]))
    rng = random.Random(26)
    rng.shuffle(pairs)
    pairs = pairs[: args.n]
    print(f"{len(pairs)} pairs to judge", flush=True)

    def judge(p):
        swap = rng.random() < 0.5
        r1, r2 = (p["rb"], p["ra"]) if swap else (p["ra"], p["rb"])
        msg = PROMPT.format(q=p["q"][:2000], r1=r1[:5000], r2=r2[:5000])
        for attempt in range(5):
            try:
                resp = client.messages.create(model=JUDGE_MODEL, max_tokens=60,
                                              messages=[{"role": "user", "content": msg}])
                out = json.loads(re.search(r"\{.*\}", resp.content[0].text, re.S).group(0))
                qa, qb = (out["reply2"], out["reply1"]) if swap else (out["reply1"], out["reply2"])
                return {k: p[k] for k in ("pair_id", "y", "d_adopt", "d_tokens", "d_supply", "bt_dir")} | {"q_a": int(qa), "q_b": int(qb)}
            except Exception:  # noqa: BLE001
                time.sleep(2 ** attempt)
        return None

    with ThreadPoolExecutor(max_workers=8) as ex:
        rows = [r for r in ex.map(judge, pairs) if r]
    df = pd.DataFrame(rows).dropna()
    df["d_quality"] = df.q_a - df.q_b
    df.to_csv(RESULTS / "quality_judge_pairs.csv", index=False)
    y = df.y.to_numpy()

    out = {"n_pairs": int(len(df)), "auc.d_quality": round(auc(df.d_quality.to_numpy(), y), 3),
           "auc.d_adopt": round(auc(df.d_adopt.to_numpy(), y), 3)}

    def logit(feats):
        X = sm.add_constant(df[feats].apply(stats.zscore)); fit = sm.Logit(df.y, X).fit(disp=0)
        res = {"auc": round(auc(fit.predict(X).to_numpy(), y), 3)}
        for f in feats:
            res[f"beta_{f}"] = round(float(fit.params[f]), 3); res[f"p_{f}"] = float(fit.pvalues[f])
        return res
    out["logit.adopt_tokens_supply_bt"] = logit(["d_adopt", "d_tokens", "d_supply", "bt_dir"])
    out["logit.adopt_tokens_supply_bt_quality"] = logit(["d_adopt", "d_tokens", "d_supply", "bt_dir", "d_quality"])
    out["logit.quality_only"] = logit(["d_quality"])
    (RESULTS / "quality_judge.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
