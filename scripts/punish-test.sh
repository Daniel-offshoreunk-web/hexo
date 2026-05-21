#!/usr/bin/env bash
# Test whether HexoBot punishes semi-random / sloppy play.
#
# Usage:
#   ./scripts/punish-test.sh
#   ./scripts/punish-test.sh --opponent sloppy --games 30
#   ./scripts/punish-test.sh --opponent blunder --blunder-at 6
#
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

GAMES="${GAMES:-20}"
SIMS="${SIMS:-120}"
OPPONENT="${OPPONENT:-semi-random}"

exec python3 -m hexo_nn.punish_test \
  --games "$GAMES" \
  --sims "$SIMS" \
  --opponent "$OPPONENT" \
  "$@"
