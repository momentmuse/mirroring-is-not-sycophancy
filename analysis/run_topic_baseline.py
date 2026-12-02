"""Step-0 upgrade: topic-matched shuffled baseline.

Same as run_calibration.shuffled_baseline, but the fake partner is drawn from the SAME
topic domain, so shared topic vocabulary no longer inflates the real-vs-chance adoption
gap. Reports old (any-partner) vs new (topic-matched) Cohen's d side by side.

Output: results/baseline_topic_shuffled.parquet, results/topic_baseline_summary.json
"""

import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from measures import Turn, cross_conversation_measures
from run_calibration import MEASURES, MIN_USER_TURNS, N_BASELINE, RNG_SEED, conversations, load_turns

HUMAINE = Path("/path/to/humaine/pipeline_automation/data")
ENRICHED = HUMAINE / "stage_8_conversations" / "conversation_analysis_enriched.json"
RESULTS = Path("results")

# same macro-domain rules as sample_seed_openings.py
from sample_seed_openings import MACRO_RULES, macro_domain


def load_domain_map() -> dict:
    with open(ENRICHED) as f:
        enriched = json.load(f)
    out = {}
    for row in enriched:
        d = row.get("analysis", {}).get("categories", {}).get("domain")
        if isinstance(d, list):
            d = d[0] if d else None
        out[row["conversation_id"]] = macro_domain(d)
    return out


def main() -> None:
    df = load_turns("sample")
    dom_map = load_domain_map()

    rng = random.Random(RNG_SEED)
    by_assignment = {aid: g for aid, g in conversations(df)}
    aids = [a for a, g in by_assignment.items() if (g["sender"] == "user").sum() >= MIN_USER_TURNS]
    pair_of = {a: by_assignment[a]["pair_id"].iloc[0] for a in aids}
    dom_of = {a: dom_map.get(f"{a}_{pair_of[a]}", "other") for a in aids}

    by_domain = defaultdict(list)
    for a in aids:
        by_domain[dom_of[a]].append(a)
    print("domain sizes:", {k: len(v) for k, v in sorted(by_domain.items(), key=lambda x: -len(x[1]))})

    picks = []
    eligible = [a for a in aids if len(by_domain[dom_of[a]]) >= 5]
    while len(picks) < N_BASELINE:
        a = rng.choice(eligible)
        b = rng.choice(by_domain[dom_of[a]])
        if a != b and pair_of[a] != pair_of[b]:
            picks.append((a, b))

    rows = []
    for i, (a, b) in enumerate(picks):
        ga, gb = by_assignment[a], by_assignment[b]
        user_turns = [Turn(int(r.turn_number), r.sender, r.text)
                      for r in ga[ga.sender == "user"].itertuples()]
        model_turns = [Turn(int(r.turn_number), r.sender, r.text)
                       for r in gb[gb.sender == "model"].itertuples()]
        for m in cross_conversation_measures(user_turns, model_turns):
            rows.append(m | dict(assignment_id=a, partner=b, domain=dom_of[a]))
        if i % 1000 == 0:
            print(f"  [topic-baseline] {i} pairings", flush=True)
    base_topic = pd.DataFrame(rows)
    base_topic.to_parquet(RESULTS / "baseline_topic_shuffled.parquet", index=False)

    tm = pd.read_parquet(RESULTS / "turn_measures_sample.parquet")
    base_any = pd.read_parquet(RESULTS / "baseline_shuffled.parquet")
    summary = {}
    for m in MEASURES:
        rv = tm[tm.sender == "user"][m].dropna()
        for label, base in (("any", base_any), ("topic", base_topic)):
            bv = base[m].dropna()
            d = (rv.mean() - bv.mean()) / np.sqrt((rv.std() ** 2 + bv.std() ** 2) / 2)
            u = stats.mannwhitneyu(rv, bv, alternative="two-sided")
            summary[f"{m}.{label}.baseline_mean"] = float(bv.mean())
            summary[f"{m}.{label}.cohens_d"] = float(d)
            summary[f"{m}.{label}.mwu_p"] = float(u.pvalue)
        print(f"{m}: real={rv.mean():.4f}  any-shuffle d={summary[f'{m}.any.cohens_d']:.3f}  "
              f"topic-shuffle d={summary[f'{m}.topic.cohens_d']:.3f}")

    (RESULTS / "topic_baseline_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
