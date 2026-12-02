#!/bin/bash
# Post-run pipeline for the extended grid (2026-09-04). Run stage by stage:
#   ./postrun_pipeline.sh extract | league | judges | style | paper
# Each stage logs to results/postrun_<stage>.log. Judges are incremental: the
# ten original targets keep their frozen scores; only new targets are scored.
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"; A="$DIR/../analysis"; R="$DIR/../.."
set -a; source "$DIR/../.env"; set +a
cd "$DIR"
stage="${1:?stage: extract|league|judges|style|paper}"
log="$DIR/results/postrun_${stage}.log"
case "$stage" in
  extract)  uv run python analyze_grid.py 2>&1 | tee "$log" ;;
  league)   uv run python grid_league.py 2>&1 | tee "$log" ;;
  judges)
    ( uv run python score_stance_grid.py   > results/postrun_stance_scalar.log 2>&1; echo "stance_scalar exit=$?" ) &
    ( uv run python run_register_stance.py > results/postrun_register_stance.log 2>&1; echo "register_stance exit=$?" ) &
    ( uv run python score_probes.py        > results/postrun_probes.log 2>&1; echo "probes exit=$?" ) &
    ( uv run python run_placebo_judge.py   > results/postrun_placebo.log 2>&1 && \
      uv run python run_placebo_judge.py --cross-rep > results/postrun_placebo_crossrep.log 2>&1; echo "placebo exit=$?" ) &
    wait; tail -2 results/postrun_stance_scalar.log results/postrun_register_stance.log results/postrun_probes.log results/postrun_placebo_crossrep.log ;;
  style)
    ( cd "$A" && uv run python run_grid_style.py 2>&1 | tail -5 && uv run python run_grid_variant_style.py 2>&1 | tail -5 && uv run python run_grid_reliability.py 2>&1 | tail -8 ) | tee "$log" ;;
  paper)
    ( cd "$A" && uv run python make_figures.py 2>&1 | tail -3 ) | tee "$log"
    ( cd "$DIR/.." && python3 paper/make_numbers.py && python3 .claude/skills/research-review/check_provenance.py review/provenance.json | tail -2 ) | tee -a "$log"
    ( cd "$DIR/../paper" && tectonic main.tex 2>&1 | grep -i 'error' | head -3; pdfinfo main.pdf | grep Pages ) | tee -a "$log" ;;
esac
