#!/usr/bin/env bash
# Generate Seal vs Seal JSONL for supervised training (orca.sft).
#
# Persistent run (survives logout):
#   cd /path/to/hexo
#   mkdir -p logs data
#   nohup ./scripts/generate_seal_data.sh >> logs/seal_data.nohup.log 2>&1 &
#   echo $! > logs/seal_data.pid
#   tail -f logs/seal_data.log
#
# Stop gracefully:
#   kill -TERM "$(cat logs/seal_data.pid)"

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p logs data

GAMES="${GAMES:-0}"              # 0 = until you stop it
TIME_LIMIT="${TIME_LIMIT:-0.8}"  # base seconds per Seal turn (higher = stronger + more variety)
TIME_JITTER="${TIME_JITTER:-0.35}"
NOISE_RATE="${NOISE_RATE:-0.08}"
OUTPUT="${OUTPUT:-data/seal_games.jsonl}"
REPORT_EVERY="${REPORT_EVERY:-10}"

exec python3 -m hexo_nn.generate_seal_data \
  --games "$GAMES" \
  --time-limit "$TIME_LIMIT" \
  --time-jitter "$TIME_JITTER" \
  --noise-rate "$NOISE_RATE" \
  --output "$OUTPUT" \
  --log logs/seal_data.log \
  --report-every "$REPORT_EVERY" \
  "$@"
