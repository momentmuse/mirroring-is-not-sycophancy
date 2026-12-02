#!/bin/bash
# Launch several grid targets concurrently, each via run_grid.sh on the full
# frozen seeds/ directory, and wait for all of them.
# Usage: ./launch_targets.sh <max_connections> <target> [<target> ...]
#   stdout/stderr per target -> logs/<safe_target>.out
set -uo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
MAX_CONN="${1:?usage: launch_targets.sh <max_connections> <target>...}"; shift
for T in "$@"; do
  S="$(echo "$T" | tr '/' '_')"
  ( "$DIR/run_grid.sh" "$T" "$DIR/seeds" 24 "$MAX_CONN" > "$DIR/logs/$S.out" 2>&1; echo "$(date '+%H:%M') $T exit=$?" ) &
done
wait
echo "all targets finished $(date '+%H:%M')"
