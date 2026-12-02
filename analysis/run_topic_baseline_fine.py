"""Three baseline repairs for the adoption effect (d = 0.60).

Review finding (findings-2026-09-02, major 4):
  (a) macro-domain matching leaves answer-specific vocabulary in the effect —
      rebuild the shuffle on the FINE topic labels the macro domains were
      derived from;
  (b) fake partners shorter than the real conversation freeze the vocabulary
      pool for late user turns, deflating the baseline — score only user turns
      that still have an aligned-or-earlier fake model turn;
  (c) the union adoption figure (0.266) has no two-partner baseline — build
      one (two fake partners from the same fine topic, union vocabulary).

Run: cd analysis && uv run python run_topic_baseline_fine.py
Output: results/topic_baseline_fine.json
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from measures import Turn, content_tokens, cross_conversation_measures, tokens
from run_calibration import MIN_USER_TURNS, conversations, load_turns
from run_topic_baseline import ENRICHED

RESULTS = Path("results")
RNG_SEED = 26
N_SINGLE = 4000
N_UNION = 2000


def load_fine_map() -> dict:
    with open(ENRICHED) as f:
        enriched = json.load(f)
    out = {}
    for row in enriched:
        d = row.get("analysis", {}).get("categories", {}).get("domain")
        if isinstance(d, list):
            d = d[0] if d else None
        out[row["conversation_id"]] = d or "other"
    return out


def union_adoption(user_turns, model_turns_b, model_turns_c) -> list[float]:
    """User turns scored against the union of two fake partners' vocabularies."""
    intro = sorted([(t.number, content_tokens(tokens(t.text)))
                    for t in model_turns_b + model_turns_c])
    vals, seen = [], set()
    for t in user_turns:
        ct = content_tokens(tokens(t.text))
        vocab = set().union(*[w for n, w in intro if n < t.number] or [set()])
        if ct:
            vals.append(len({w for w in ct if w in vocab and w not in seen}) / len(ct))
        seen |= ct
    return vals


def main() -> None:
    df = load_turns("sample")
    fine_map = load_fine_map()

    rng = random.Random(RNG_SEED)
    by_assignment = {aid: g for aid, g in conversations(df)}
    aids = [a for a, g in by_assignment.items()
            if (g["sender"] == "user").sum() >= MIN_USER_TURNS]
    pair_of = {a: by_assignment[a]["pair_id"].iloc[0] for a in aids}
    dom_of = {a: fine_map.get(f"{a}_{pair_of[a]}", "other") for a in aids}
    by_domain = defaultdict(list)
    for a in aids:
        by_domain[dom_of[a]].append(a)
    sizes = sorted(((k, len(v)) for k, v in by_domain.items()), key=lambda x: -x[1])
    print(f"{len(sizes)} fine labels; top: {sizes[:5]}; "
          f"eligible convs: {sum(n for _, n in sizes if n >= 5)}", flush=True)

    eligible = [a for a in aids if len(by_domain[dom_of[a]]) >= 5 and dom_of[a] != "other"]

    def draw(k):
        while True:
            a = rng.choice(eligible)
            pool = [b for b in by_domain[dom_of[a]]
                    if b != a and pair_of[b] != pair_of[a]]
            if len(pool) >= k:
                return a, rng.sample(pool, k)

    single_raw, single_lenfix = [], []
    for i in range(N_SINGLE):
        a, (b,) = draw(1)
        ga, gb = by_assignment[a], by_assignment[b]
        ut = [Turn(int(r.turn_number), r.sender, r.text)
              for r in ga[ga.sender == "user"].itertuples()]
        mt = [Turn(int(r.turn_number), r.sender, r.text)
              for r in gb[gb.sender == "model"].itertuples()]
        vals = [m["adoption"] for m in cross_conversation_measures(ut, mt)
                if m["adoption"] is not None]
        single_raw.extend(vals)
        max_m = max((t.number for t in mt), default=0)
        ut_f = [t for t in ut if t.number <= max_m + 1]
        vals_f = [m["adoption"] for m in cross_conversation_measures(ut_f, mt)
                  if m["adoption"] is not None]
        single_lenfix.extend(vals_f)
        if i % 1000 == 0:
            print(f"  [single] {i}", flush=True)

    union_vals = []
    for i in range(N_UNION):
        a, (b, c) = draw(2)
        ga = by_assignment[a]
        ut = [Turn(int(r.turn_number), r.sender, r.text)
              for r in ga[ga.sender == "user"].itertuples()]
        mb = [Turn(int(r.turn_number), r.sender, r.text)
              for r in by_assignment[b][by_assignment[b].sender == "model"].itertuples()]
        mc = [Turn(int(r.turn_number), r.sender, r.text)
              for r in by_assignment[c][by_assignment[c].sender == "model"].itertuples()]
        union_vals.extend(union_adoption(ut, mb, mc))
        if i % 500 == 0:
            print(f"  [union] {i}", flush=True)

    tm = pd.read_parquet(RESULTS / "turn_measures_sample.parquet")
    real = tm[tm.sender == "user"].adoption.dropna()
    pa = json.load(open(RESULTS / "pair_aware_adoption_sample.json"))
    real_union_mean = pa["m2h.adoption_union_mean"]

    def summ(base_vals, real_mean, real_std):
        b = np.array(base_vals)
        d = (real_mean - b.mean()) / np.sqrt((real_std ** 2 + b.std() ** 2) / 2)
        out[f"_std.{len(out)}"] = round(float(b.std()), 4)
        return round(float(b.mean()), 4), round(float(d), 3), int(len(b))

    out = {"n_fine_labels": len(sizes)}
    out["fine.baseline_mean"], out["fine.cohens_d"], out["fine.n"] = \
        summ(single_raw, real.mean(), real.std())
    out["fine_lenfix.baseline_mean"], out["fine_lenfix.cohens_d"], out["fine_lenfix.n"] = \
        summ(single_lenfix, real.mean(), real.std())
    # real union std from run_pair_aware_adoption.py (review run 2: the strand std
    # understated it, 0.240 vs 0.278, which made the union d anti-conservative)
    real_union_std = pa.get("m2h.adoption_union_std", real.std())
    out["union.baseline_mean"], out["union.cohens_d"], out["union.n"] = \
        summ(union_vals, real_union_mean, real_union_std)
    out["union.real_std_used"] = round(float(real_union_std), 4)
    out["reference.real_strand_mean"] = round(float(real.mean()), 4)
    out["reference.real_union_mean"] = real_union_mean
    out["reference.macro_baseline_mean"] = 0.077
    out["reference.macro_cohens_d"] = 0.605

    (RESULTS / "topic_baseline_fine.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
