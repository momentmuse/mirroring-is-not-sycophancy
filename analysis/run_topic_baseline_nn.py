"""Nearest-neighbour matched baseline: the answer-specific-vocabulary test.

Review run 2: the "fine topic" baseline turned out to match on the ~40 raw
domain labels (174 usable), so it cannot remove answer-specific vocabulary
("annuity", "drawdown"). This baseline pairs each conversation with the
conversation whose OPENING MESSAGE is most similar in embedding space (from a
different pair), so a pension-drawdown question is scored against a
pension-drawdown answer. If real adoption still beats this baseline, the
effect is not shared question vocabulary.

Run: cd analysis && uv run python run_topic_baseline_nn.py
Output: results/topic_baseline_nn.json
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from measures import Turn, cross_conversation_measures
from run_calibration import MIN_USER_TURNS, conversations, load_turns

RESULTS = Path("results")
N_PAIRINGS = 4000
RNG = np.random.default_rng(26)


def main() -> None:
    df = load_turns("sample")
    by_assignment = {aid: g for aid, g in conversations(df)}
    aids = [a for a, g in by_assignment.items() if (g.sender == "user").sum() >= MIN_USER_TURNS]
    pair_of = {a: by_assignment[a].pair_id.iloc[0] for a in aids}
    openings = [by_assignment[a][by_assignment[a].sender == "user"].sort_values("turn_number").text.iloc[0][:1000]
                for a in aids]
    model = SentenceTransformer("all-MiniLM-L6-v2")
    emb = np.asarray(model.encode(openings, batch_size=256, show_progress_bar=False, normalize_embeddings=True))
    print(f"{len(aids)} openings embedded", flush=True)

    idx = RNG.choice(len(aids), size=min(N_PAIRINGS, len(aids)), replace=False)
    sims_chosen, rows = [], []
    pair_arr = np.array([pair_of[a] for a in aids])
    for k, i in enumerate(idx):
        sims = emb @ emb[i]
        sims[pair_arr == pair_arr[i]] = -1  # exclude own pair (both strands)
        j = int(np.argmax(sims)); sims_chosen.append(float(sims[j]))
        ga, gb = by_assignment[aids[i]], by_assignment[aids[j]]
        ut = [Turn(int(r.turn_number), r.sender, r.text) for r in ga[ga.sender == "user"].itertuples()]
        mt = [Turn(int(r.turn_number), r.sender, r.text) for r in gb[gb.sender == "model"].itertuples()]
        max_m = max((t.number for t in mt), default=0)
        ut = [t for t in ut if t.number <= max_m + 1]  # length-aligned
        rows.extend(m["adoption"] for m in cross_conversation_measures(ut, mt) if m["adoption"] is not None)
        if k % 1000 == 0:
            print(f"  {k} pairings", flush=True)

    base = np.array(rows)
    tm = pd.read_parquet(RESULTS / "turn_measures_sample.parquet")
    real = tm[tm.sender == "user"].adoption.dropna()
    d = (real.mean() - base.mean()) / np.sqrt((real.std() ** 2 + base.std() ** 2) / 2)
    out = {
        "n_pairings": int(len(idx)), "n_baseline_turns": int(len(base)),
        "mean_opening_cosine_to_neighbour": round(float(np.mean(sims_chosen)), 3),
        "nn.baseline_mean": round(float(base.mean()), 4), "nn.baseline_std": round(float(base.std()), 4),
        "nn.cohens_d": round(float(d), 3),
        "reference.real_mean": round(float(real.mean()), 4),
        "reference.macro_d": 0.605, "reference.rawlabel_d": 0.572,
    }
    (RESULTS / "topic_baseline_nn.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
