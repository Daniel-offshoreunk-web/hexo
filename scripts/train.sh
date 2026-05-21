#!/usr/bin/env bash
# Train the neural network (AlphaZero self-play).
#
# Usage:
#   ./scripts/train.sh              # CPU-friendly defaults
#   ./scripts/train.sh --fast       # smaller net, quicker iterations
#   ./scripts/train.sh --gpu        # CUDA profile (if available)
#   ./scripts/train.sh --fresh      # ignore existing checkpoints
#
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# Defaults tuned for 16GB RAM / 8 CPU / no GPU (see HARDWARE.md)
CONFIG="${CONFIG:-standard}"
ITERS="${ITERS:-10000}"
GAMES="${GAMES:-8}"
SIMS="${SIMS:-35}"
WORKERS="${WORKERS:-1}"
TRAIN_STEPS="${TRAIN_STEPS:-30}"
PROFILE="${PROFILE:-cpu-only}"
EXTRA=()

for arg in "$@"; do
  case "$arg" in
    --fast)
      CONFIG=fast
      GAMES=12
      SIMS=30
      ;;
    --gpu)
      PROFILE=cuda-single
      WORKERS=4
      SIMS=100
      ;;
    --fresh)
      EXTRA+=(--fresh)
      ;;
    --resume)
      EXTRA+=(--resume)
      ;;
    *)
      EXTRA+=("$arg")
      ;;
  esac
done

# Resume unless --fresh passed (use existing buffer + checkpoint)
if [[ " ${EXTRA[*]} " != *" --fresh "* ]] && [[ " ${EXTRA[*]} " != *" --resume "* ]]; then
  EXTRA+=(--resume)
fi

export PYTHONUNBUFFERED=1

echo "Hardware: 16GB RAM, 8 CPU, no CUDA (see HARDWARE.md)"
echo "Training: config=$CONFIG iters=$ITERS games/iter=$GAMES sims=$SIMS workers=$WORKERS profile=$PROFILE"
exec python3 -u -m hexo_nn.train \
  --config "$CONFIG" \
  --iterations "$ITERS" \
  --games-per-iter "$GAMES" \
  --mcts-sims "$SIMS" \
  --workers "$WORKERS" \
  --train-steps "$TRAIN_STEPS" \
  --profile "$PROFILE" \
  --no-threat-aware \
  "${EXTRA[@]}"
