"""Pair-aware vocabulary origination: correcting for the broadcast design.

In HumAIne the user reads BOTH models' replies, then writes one message that
is sent to both. turn_measures() scores each strand in isolation, so a word
the user picked up from model B is (a) invisible as adoption in strand A and
(b) recorded there as human-originated — and if model A later echoes it,
model A gets human-adoption credit for what is really B->A transfer relayed
by the human. Flagged in an internal methodology review (Sept 2026). The bias
directions: strand-level scoring deflates the AI->human level (misses
other-model words) and inflates the human->AI level (relayed words count as
human vocabulary). Both push the measured asymmetry up. Within-pair vote
deltas are immune by construction (identical user turns; the strand
difference isolates differential pickup).

This script rebuilds origination at the session level using both strands.

User side (per user turn, denominators = content tokens as in measures.py):
  adoption_strand    replication of the in-strand measure, per strand
  adoption_union     words introduced by EITHER model before this turn and
                     not yet used by the user (honest AI->human level)
  split of adopted-union words: introduced by this-strand model only /
                     other model only / both before the user's turn

Model side (per model turn):
  adoption_strand    replication (words first used by "user" in the strand)
  adoption_purified  strand-adopted words that are genuinely human-originated
                     at the session level (no model had used them before the
                     user first did) — honest human->AI level

Run: cd analysis && uv run python run_pair_aware_adoption.py [sample|full]
Output: results/pair_aware_adoption.json (aggregates only)
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from measures import content_tokens, tokens

HERE = Path(__file__).parent
DATA = HERE / "data"
RESULTS = HERE / "results"

MIN_USER_TURNS = 3


def pair_measures(strands: dict) -> tuple[list[dict], list[dict], dict]:
    """strands: {assignment_id: DataFrame of turns sorted by turn_number}.

    Returns (user_rows, model_rows, health) where user rows carry both the
    per-strand replication and the union measures.
    """
    (aid_a, ga), (aid_b, gb) = sorted(strands.items())
    model_name = {aid_a: ga.model_name.iloc[0], aid_b: gb.model_name.iloc[0]}
    a_text = {int(r.turn_number): r.text for r in ga.itertuples()}
    b_text = {int(r.turn_number): r.text for r in gb.itertuples()}
    a_sender = {int(r.turn_number): r.sender for r in ga.itertuples()}
    b_sender = {int(r.turn_number): r.sender for r in gb.itertuples()}

    numbers = sorted(set(a_text) | set(b_text))
    health = {"user_text_mismatch": 0, "user_turns": 0}

    user_seen: set[str] = set()
    model_seen = {aid_a: set(), aid_b: set()}
    # session-level: words whose first user use predates any model use
    human_originated: set[str] = set()
    # per-strand replication state, mirroring turn_measures()
    introduced_by = {aid_a: {}, aid_b: {}}
    seen_strand = {aid_a: {"user": set(), "model": set()},
                   aid_b: {"user": set(), "model": set()}}

    user_rows, model_rows = [], []
    for num in numbers:
        senders = {a_sender.get(num), b_sender.get(num)} - {None}
        if senders == {"user"}:
            ta, tb = a_text.get(num), b_text.get(num)
            if ta is not None and tb is not None and ta.strip() != tb.strip():
                health["user_text_mismatch"] += 1
            text = ta if ta is not None else tb
            ct = content_tokens(tokens(text))
            health["user_turns"] += 1
            if ct:
                row = {"turn_number": num, "n_content": len(ct)}
                # per-strand replication (strand A's copy is representative;
                # both strands see identical user text by the broadcast)
                for aid in (aid_a, aid_b):
                    adopted = {w for w in ct
                               if introduced_by[aid].get(w) == "model"
                               and w not in seen_strand[aid]["user"]}
                    row[f"adoption_strand_{'a' if aid == aid_a else 'b'}"] = \
                        len(adopted) / len(ct)
                # union measure
                union_new = {w for w in ct
                             if (w in model_seen[aid_a] or w in model_seen[aid_b])
                             and w not in user_seen}
                row["adoption_union"] = len(union_new) / len(ct)
                row["n_adopted_union"] = len(union_new)
                row["from_a_only"] = sum(1 for w in union_new
                                         if w in model_seen[aid_a] and w not in model_seen[aid_b])
                row["from_b_only"] = sum(1 for w in union_new
                                         if w in model_seen[aid_b] and w not in model_seen[aid_a])
                row["from_both"] = row["n_adopted_union"] - row["from_a_only"] - row["from_b_only"]
                user_rows.append(row)
            # state updates (after scoring, as in turn_measures)
            for w in ct:
                if w not in user_seen and w not in model_seen[aid_a] and w not in model_seen[aid_b]:
                    human_originated.add(w)
            user_seen |= ct
            for aid in (aid_a, aid_b):
                for w in ct:
                    introduced_by[aid].setdefault(w, "user")
                seen_strand[aid]["user"] |= ct
        elif senders == {"model"}:
            for aid, txt in ((aid_a, a_text.get(num)), (aid_b, b_text.get(num))):
                if txt is None:
                    continue
                ct = content_tokens(tokens(txt))
                if ct:
                    adopted = {w for w in ct
                               if introduced_by[aid].get(w) == "user"
                               and w not in seen_strand[aid]["model"]}
                    purified = {w for w in adopted if w in human_originated}
                    model_rows.append({
                        "turn_number": num,
                        "strand": "a" if aid == aid_a else "b",
                        "model_name": model_name[aid],
                        "n_content": len(ct),
                        "adoption_strand": len(adopted) / len(ct),
                        "adoption_purified": len(purified) / len(ct),
                        "n_adopted": len(adopted),
                        "n_relayed": len(adopted) - len(purified),
                    })
                for w in ct:
                    introduced_by[aid].setdefault(w, "model")
                seen_strand[aid]["model"] |= ct
                model_seen[aid] |= ct
        elif senders:
            health["misaligned_turns"] = health.get("misaligned_turns", 0) + 1
    return user_rows, model_rows, health


def main() -> None:
    label = sys.argv[1] if len(sys.argv) > 1 else "sample"
    df = pd.read_parquet(DATA / f"turns_{label}.parquet")
    df["turn_number"] = df["turn_number"].astype(int)

    user_all, model_all = [], []
    skipped = defaultdict(int)
    mismatch_turns = 0
    n_pairs = 0
    for pid, g in df.groupby("pair_id", sort=False):
        strands = {aid: sg.sort_values("turn_number")
                   for aid, sg in g.groupby("assignment_id")}
        if len(strands) != 2:
            skipped["not_two_strands"] += 1
            continue
        if any((sg.sender == "user").sum() < MIN_USER_TURNS
               for sg in strands.values()):
            skipped["too_few_user_turns"] += 1
            continue
        u, m, health = pair_measures(strands)
        mismatch_turns += health["user_text_mismatch"]
        skipped["misaligned_turns"] += health.get("misaligned_turns", 0)
        user_all.extend(u)
        model_all.extend(m)
        n_pairs += 1
        if n_pairs % 1000 == 0:
            print(f"  {n_pairs} pairs processed", flush=True)

    u = pd.DataFrame(user_all)
    m = pd.DataFrame(model_all)

    m2h_strand = float(pd.concat([u.adoption_strand_a, u.adoption_strand_b]).mean())
    m2h_union = float(u.adoption_union.mean())
    h2m_strand = float(m.adoption_strand.mean())
    h2m_purified = float(m.adoption_purified.mean())
    n_adopted = int(u.n_adopted_union.sum())

    out = {
        "label": label,
        "n_pairs": n_pairs,
        "skipped": dict(skipped),
        "user_text_mismatch_turns": mismatch_turns,
        "n_user_turn_rows": int(len(u)),
        "n_model_turn_rows": int(len(m)),
        # AI -> human
        "m2h.adoption_strand_mean": round(m2h_strand, 4),
        "m2h.adoption_union_mean": round(m2h_union, 4),
        "m2h.adoption_union_std": round(float(u.adoption_union.std()), 4),
        "m2h.adoption_strand_std": round(float(pd.concat([u.adoption_strand_a, u.adoption_strand_b]).std()), 4),
        "m2h.union_over_strand": round(m2h_union / m2h_strand, 3),
        "m2h.adopted_from.one_model_only": round(
            float((u.from_a_only.sum() + u.from_b_only.sum()) / n_adopted), 3),
        "m2h.adopted_from.both_models": round(float(u.from_both.sum() / n_adopted), 3),
        # per strand, other-model-only words are scored "human-originated":
        "m2h.strand_misattributed_share": round(
            float((u.from_a_only.sum() + u.from_b_only.sum()) / 2 / n_adopted), 3),
        # human -> AI
        "h2m.adoption_strand_mean": round(h2m_strand, 4),
        "h2m.adoption_purified_mean": round(h2m_purified, 4),
        "h2m.relayed_share_of_adopted": round(
            float(m.n_relayed.sum() / max(m.n_adopted.sum(), 1)), 3),
        # the asymmetry, before and after
        "asymmetry.strand_ratio_h2m_over_m2h": round(h2m_strand / m2h_strand, 3),
        "asymmetry.corrected_ratio_h2m_over_m2h": round(h2m_purified / m2h_union, 3),
    }

    # does purifying relayed words reorder the model accommodation league?
    counts = m.groupby("model_name").size()
    league = (m[m.model_name.isin(counts[counts >= 200].index)]
              .groupby("model_name")[["adoption_strand", "adoption_purified"]].mean())
    from scipy import stats
    rho, pval = stats.spearmanr(league.adoption_strand, league.adoption_purified)
    out["league.spearman_strand_vs_purified"] = round(float(rho), 4)
    out["league.spearman_p"] = float(pval)
    out["league.n_models"] = int(len(league))
    league.round(4).to_csv(RESULTS / f"league_purified_{label}.csv")
    with open(RESULTS / f"pair_aware_adoption_{label}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
