#!/usr/bin/env bash
# Benchmark the bot vs random, heuristic, and Orca.
#
# Usage:
#   ./scripts/eval.sh
#   SIMS=400 GAMES=50 ./scripts/eval.sh
#
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

SIMS="${SIMS:-200}"
GAMES="${GAMES:-20}"

exec python3 -m hexo_nn.evaluate --sims "$SIMS" --games "$GAMES" "$@"
