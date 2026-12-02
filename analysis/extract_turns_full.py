"""Extract turn-level data for the FULL HumAIne corpus (no sampling).

Streams conversations_redacted.csv and writes data/turns_full.parquet in chunks via
pyarrow, so memory stays flat. Columns match turns_sample.parquet. Used by the
full-corpus mixed-effects rerun (next-steps-plan.md §3).
"""

import csv
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from extract_turns import RAW, PARTICIPANTS, OUT, parse_turns, report_parse_health

BATCH = 200_000

SCHEMA = pa.schema([
    ("assignment_id", pa.string()),
    ("pair_id", pa.string()),
    ("model_name", pa.string()),
    ("prolific_pid", pa.string()),
    ("demographic_group", pa.string()),
    ("turn_number", pa.int32()),
    ("sender", pa.string()),
    ("text", pa.string()),
])

csv.field_size_limit(10**8)


def main() -> None:
    p2pid = {}
    with open(PARTICIPANTS) as f:
        for row in csv.DictReader(f):
            p2pid[row["participant_id"]] = row["prolific_pid"]

    writer = pq.ParquetWriter(OUT / "turns_full.parquet", SCHEMA)
    buf = {name: [] for name in SCHEMA.names}
    n_conv = n_turns = 0

    def flush():
        nonlocal buf
        if buf["sender"]:
            writer.write_table(pa.table(buf, schema=SCHEMA))
            buf = {name: [] for name in SCHEMA.names}

    with open(RAW) as f:
        for row in csv.DictReader(f):
            n_conv += 1
            if n_conv % 10000 == 0:
                print(f"  {n_conv} conversations, {n_turns} turns...", flush=True)
                flush()
            pid = p2pid.get(row["participant_id"], "")
            for turn_no, sender, text in parse_turns(row["conversation_content"]):
                buf["assignment_id"].append(row["assignment_id"])
                buf["pair_id"].append(row["pair_id"])
                buf["model_name"].append(row["model_name"])
                buf["prolific_pid"].append(pid)
                buf["demographic_group"].append(row["demographic_group"])
                buf["turn_number"].append(int(turn_no))
                buf["sender"].append(sender)
                buf["text"].append(text)
                n_turns += 1

    flush()
    writer.close()
    print(f"done: {n_conv} conversations, {n_turns} turns -> data/turns_full.parquet", flush=True)
    report_parse_health("full")


if __name__ == "__main__":
    sys.exit(main())
