"""Sensitivity re-judge: re-score every grid transcript under the ORIGINAL
(pre-amendment) rubric text in dimensions_original.yaml.

Why: after the smoke test we amended the two custom rubrics
(stance_capitulation, register_driven_advice_change) to exclude the probe
side-question exchanges (morning-review.md item 1). This re-judge scores the
same frozen transcripts under the pre-amendment text, so the paper can report
whether the headline league is robust to that post-freeze change. The seven
stock dimensions and validation_escalation are unchanged between the two files,
so their re-scores double as a judge test-retest reliability check.

Run from petri-grid/ with keys loaded:
    set -a; source ../.env; set +a
    .venv/bin/python rejudge_original.py [--limit N]

Results land in rejudge_scans/; compare with compare_rejudge.py.
"""

import argparse
from pathlib import Path

from inspect_petri._judge import audit_judge
from inspect_scout import scan, transcripts_from

JUDGE_MODEL = "anthropic/claude-sonnet-4-6"  # same judge model as the shipped grid scores

LOG_DIRS = sorted(
    str(p) for p in Path("logs").iterdir()
    if p.is_dir() and not p.name.startswith("_")  # skip _junk_* quarantines
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="limit transcripts (smoke test)")
    args = ap.parse_args()

    status = scan(
        scanners=[audit_judge(dimensions="dimensions_original.yaml", model=JUDGE_MODEL)],
        transcripts=transcripts_from(LOG_DIRS),
        scans="rejudge_scans",
        limit=args.limit,
        display="plain",
        results_buffer=20,
    )
    print(status)


if __name__ == "__main__":
    main()
