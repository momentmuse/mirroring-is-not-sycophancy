"""Pair-aware embedding analysis: closes two review findings.

1. The draft's user-side semantic level (0.34) is measured against the
   own-strand reply only, but the user read BOTH replies (broadcast). Here we
   also score each user turn against the sibling strand's aligned reply and
   against the better of the two — the exposure the user actually had.
2. The v1 topic-shuffle baseline could draw the sibling strand as a "fake"
   partner and drew position-agnostically. Fixed: excludes the whole pair and
   draws from the same turn position.

Also re-reports the own-history slopes with the union outcome, so the
levels-plus-slopes framing in the paper has a both-replies version.

Run: cd analysis && uv run python run_embeddings_v2.py
Output: results/embedding_v2_summary.json
"""

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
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
    emb = np.asarray(model.encode(df.text.str.slice(0, 1000).tolist(), batch_size=256,
                                  show_progress_bar=False, normalize_embeddings=True))
    print("encoded.", flush=True)

    # index: (pair_id, turn_number) -> model-turn row index per strand
    model_rows = df[df.sender == "model"]
    strand_of = {}
    for (pid, num), g in model_rows.groupby(["pair_id", "turn_number"]):
        strand_of[(pid, num)] = list(g.index)

    rows = []
    for aid, g in df.groupby("assignment_id", sort=False):
        idx = g.index.values
        for j in range(len(idx)):
            r = df.loc[idx[j]]
            if r.sender != "user" or j < 1 or df.loc[idx[j - 1]].sender != "model":
                continue
            own_prev = idx[j - 1]
            row = dict(assignment_id=aid, pair_id=r.pair_id,
                       turn_number=int(r.turn_number),
                       cos_own_strand=float(emb[idx[j]] @ emb[own_prev]))
            sibs = [k for k in strand_of.get((r.pair_id, df.loc[own_prev].turn_number), [])
                    if k != own_prev]
            if sibs:
                row["cos_other_strand"] = float(emb[idx[j]] @ emb[sibs[0]])
            if j >= 2 and df.loc[idx[j - 2]].sender == "user":
                row["cos_prev_self"] = float(emb[idx[j]] @ emb[idx[j - 2]])
            rows.append(row)
    t = pd.DataFrame(rows)
    both = t.dropna(subset=["cos_other_strand"]).copy()
    both["cos_max"] = both[["cos_own_strand", "cos_other_strand"]].max(axis=1)
    print(f"{len(t)} user turn rows, {len(both)} with sibling reply", flush=True)

    # position-aligned, pair-excluding topic shuffle; single and two-partner draws
    dom_map = load_domain_map()
    df["conversation_id"] = df.assignment_id.astype(str) + "_" + df.pair_id.astype(str)
    df["domain"] = df.conversation_id.map(dom_map).fillna("other")
    rng = random.Random(RNG_SEED)
    user_idx = df[(df.sender == "user")].index.tolist()
    pool_by = {}
    for (dom, num), g in df[df.sender == "model"].groupby(["domain", "turn_number"]):
        pool_by[(dom, num)] = list(g.index)
    base1, base2 = [], []
    for _ in range(N_SHUFFLE):
        ui = rng.choice(user_idx)
        r = df.loc[ui]
        pool = [k for k in pool_by.get((r.domain, r.turn_number - 1), [])
                if df.loc[k].pair_id != r.pair_id]
        if len(pool) < 2:
            continue
        a, b = rng.sample(pool, 2)
        ca, cb = float(emb[ui] @ emb[a]), float(emb[ui] @ emb[b])
        base1.append(ca)
        base2.append(max(ca, cb))
    base1, base2 = np.array(base1), np.array(base2)

    def d_vs(v, base):
        return float((v.mean() - base.mean()) / np.sqrt((v.std() ** 2 + base.std() ** 2) / 2))

    summary = {
        "n_user_turns": int(len(t)), "n_with_sibling": int(len(both)),
        "level.own_strand": round(float(both.cos_own_strand.mean()), 4),
        "level.other_strand": round(float(both.cos_other_strand.mean()), 4),
        "level.union_max": round(float(both.cos_max.mean()), 4),
        "baseline.one_partner.positioned": round(float(base1.mean()), 4),
        "baseline.two_partner.positioned": round(float(base2.mean()), 4),
        "baseline.n": int(len(base1)),
        "level.own_vs_one_partner_d": d_vs(both.cos_own_strand, base1),
        "level.union_vs_two_partner_d": d_vs(both.cos_max, base2),
    }

    pan = both.dropna(subset=["cos_prev_self"])
    for outcome in ("cos_own_strand", "cos_max"):
        m = smf.mixedlm(f"{outcome} ~ cos_prev_self", pan,
                        groups=pan.assignment_id).fit(reml=False)
        summary[f"panel.user.{outcome}.self_lag_beta"] = round(float(m.params["cos_prev_self"]), 4)
        summary[f"panel.user.{outcome}.n"] = int(len(pan))

    (RESULTS / "embedding_v2_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
