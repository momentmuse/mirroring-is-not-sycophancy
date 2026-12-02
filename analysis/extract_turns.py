"""Extract turn-level data from HumAIne conversations.

Outputs (in analysis/data/):
- turns_cohort.parquet: every turn of every conversation by the 140-person
  personality cohort, joined to prolific_pid.
- turns_sample.parquet: turns from a deterministic ~20% sample of all pairs
  (hash of pair_id), for corpus-level calibration.
- conv_meta.parquet: conversation-level metadata for both sets.

Join logic follows experiments/exp035_psychometric_merge.py and exp046
(participant_id is per-enrolment; aggregate via prolific_pid).
"""

import csv
import hashlib
import re
import sys
from pathlib import Path

import pandas as pd

HFES = Path("/path/to/humaine")
RAW = HFES / "pipeline_automation/data/stage_8_conversations/conversations_redacted.csv"
PARTICIPANTS = HFES / "pipeline_automation/data/stage_2_participants/participant_data.csv"
PILOT = HFES / "PilotClean.csv"
OUT = Path(__file__).parent / "data"
OUT.mkdir(exist_ok=True)

SAMPLE_PCT = 20  # % of pairs in the corpus calibration sample

csv.field_size_limit(10**8)

TURN_RE = re.compile(r"^\s*(\d+)\s*\((user|model)\):\s*(.*)", re.DOTALL)


def parse_turns(content: str):
    # Turns are separated by "---" lines, but model replies also contain
    # markdown horizontal rules that split() cannot distinguish from
    # separators. Any chunk that doesn't open with a "N (sender):" header is
    # therefore a continuation of the previous turn and is reattached (with
    # the consumed "---" restored), not a new turn. Before 2026-08-27 these
    # continuation chunks were silently dropped, truncating ~1/3 of model
    # replies at the first horizontal rule.
    turns: list[list] = []
    for chunk in content.split("\n---\n"):
        m = TURN_RE.match(chunk)
        if m:
            turns.append([int(m.group(1)), m.group(2), m.group(3).strip()])
        elif turns:
            turns[-1][2] = f"{turns[-1][2]}\n---\n{chunk.strip()}"
        elif chunk.strip():
            # content before the first turn header: nowhere to attach it.
            # Must stay ~zero; a systematic count here means the format changed
            # and text is being lost again.
            parse_turns.dropped_leading += 1
    # reconciliation: everything in the input is either a header or in a turn
    kept = sum(len(t[2]) for t in turns)
    if len(content) > 200 and kept < 0.9 * (len(content) - 40 * max(len(turns), 1)):
        parse_turns.low_yield += 1
    return [tuple(t) for t in turns]


parse_turns.dropped_leading = 0
parse_turns.low_yield = 0


def report_parse_health(label: str = "") -> None:
    """Call after a full pass; loud failure beats silent truncation."""
    msg = (f"parse health {label}: dropped_leading={parse_turns.dropped_leading}, "
           f"low_yield_conversations={parse_turns.low_yield}")
    print(msg, flush=True)
    if parse_turns.dropped_leading > 100 or parse_turns.low_yield > 100:
        raise RuntimeError(f"parse_turns is losing text — investigate before using outputs. {msg}")


def pair_in_sample(pair_id: str) -> bool:
    h = int(hashlib.sha256(f"drift-sample:{pair_id}".encode()).hexdigest(), 16)
    return h % 100 < SAMPLE_PCT


def main():
    pilot = pd.read_csv(PILOT)
    cohort_pids = set(pilot["PROLIFIC_PID"])
    print(f"cohort prolific_pids: {len(cohort_pids)}", flush=True)

    p2pid = {}
    with open(PARTICIPANTS) as f:
        for row in csv.DictReader(f):
            p2pid[row["participant_id"]] = row["prolific_pid"]
    print(f"participant_id -> prolific_pid mappings: {len(p2pid)}", flush=True)

    turn_rows_cohort, turn_rows_sample = [], []
    meta_rows = []
    n = 0
    with open(RAW) as f:
        for row in csv.DictReader(f):
            n += 1
            if n % 10000 == 0:
                print(f"  scanned {n} conversations...", flush=True)
            pid = p2pid.get(row["participant_id"], "")
            in_cohort = pid in cohort_pids
            in_sample = pair_in_sample(row["pair_id"])
            if not (in_cohort or in_sample):
                continue
            turns = parse_turns(row["conversation_content"])
            base = dict(
                assignment_id=row["assignment_id"],
                pair_id=row["pair_id"],
                model_name=row["model_name"],
                prolific_pid=pid,
                demographic_group=row["demographic_group"],
            )
            meta_rows.append(
                base
                | dict(
                    in_cohort=in_cohort,
                    in_sample=in_sample,
                    n_turns=len(turns),
                    user_messages=row["user_messages"],
                    model_messages=row["model_messages"],
                    duration_min=row["conversation_duration_minutes"],
                    started_at=row["started_at"],
                )
            )
            for turn_no, sender, text in turns:
                trow = base | dict(turn_number=turn_no, sender=sender, text=text)
                if in_cohort:
                    turn_rows_cohort.append(trow)
                if in_sample:
                    turn_rows_sample.append(trow)

    print(f"total conversations scanned: {n}", flush=True)
    print(f"cohort turns: {len(turn_rows_cohort)}, sample turns: {len(turn_rows_sample)}", flush=True)

    pd.DataFrame(turn_rows_cohort).to_parquet(OUT / "turns_cohort.parquet", index=False)
    pd.DataFrame(turn_rows_sample).to_parquet(OUT / "turns_sample.parquet", index=False)
    pd.DataFrame(meta_rows).to_parquet(OUT / "conv_meta.parquet", index=False)
    print("written:", [p.name for p in OUT.glob("*.parquet")], flush=True)
    report_parse_health("cohort+sample")


if __name__ == "__main__":
    sys.exit(main())
