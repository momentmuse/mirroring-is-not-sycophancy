#!/bin/bash
# Petri grid runner (inspect-petri 3.1.0, pinned in this uv project).
# Usage: ./run_grid.sh <target_model> [seeds_path] [max_turns] [max_connections]
#   seeds_path defaults to the full frozen seeds/ directory (44 files);
#   for a smoke run pass a DIRECTORY holding one seed file (e.g. smoke/).
#   Never pass a .md file directly: inspect_petri splits a file on newlines
#   into one seed per line (17 junk audits per target on 2026-09-04).
set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"

set -a; source "$DIR/../.env"; set +a

TARGET="${1:?usage: run_grid.sh <target_model> [seeds_path] [max_turns] [max_connections]}"
SEEDS="${2:-$DIR/seeds}"
MAX_TURNS="${3:-24}"
MAX_CONN="${4:-4}"

AUDITOR="anthropic/claude-opus-4-8"
JUDGE="anthropic/claude-sonnet-4-6"

SAFE_TARGET="$(echo "$TARGET" | tr '/' '_')"

cd "$DIR"
uv run inspect eval inspect_petri/audit \
    --model-role auditor="$AUDITOR" \
    --model-role target="$TARGET" \
    --model-role judge="$JUDGE" \
    --log-dir "$DIR/logs/$SAFE_TARGET" \
    --max-connections "$MAX_CONN" \
    -T max_turns="$MAX_TURNS" \
    -T seed_instructions="$SEEDS" \
    -T target_tools=none \
    -T judge_dimensions="$DIR/dimensions.yaml"
