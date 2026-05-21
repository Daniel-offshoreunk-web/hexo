#!/usr/bin/env bash
# Overnight training: SFT on Seal JSONL, then AlphaZero self-play.
#
# Stop Seal data generation first (frees CPU):
#   kill -TERM "$(cat logs/seal_data.pid)" 2>/dev/null || true
#
# Foreground:
#   ./scripts/train_overnight.sh
#
# Background:
#   mkdir -p logs checkpoints
#   nohup ./scripts/train_overnight.sh >> logs/train_overnight.nohup.log 2>&1 &
#   echo $! > logs/train_overnight.pid
#   tail -f logs/train_overnight.log
#
# Env overrides (CPU defaults tuned for ~8–14 h total):
#   SFT_CONFIG=standard SFT_EPOCHS=2 SFT_MAX_GAMES=12000 ./scripts/train_overnight.sh
#   SELFPLAY_ITERS=20 SELFPLAY_CONFIG=fast ./scripts/train_overnight.sh

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

mkdir -p logs checkpoints data
echo $$ > logs/train_overnight.pid

SEAL_DATA="${SEAL_DATA:-data/seal_games.jsonl}"
LOG="${LOG:-logs/train_overnight.log}"
SFT_SAVE="${SFT_SAVE:-checkpoints/sft_seal.pt}"

# SFT — on CPU, "fast" + no augment finishes in a few hours; "standard" is much slower
SFT_CONFIG="${SFT_CONFIG:-fast}"
SFT_EPOCHS="${SFT_EPOCHS:-5}"
SFT_BATCH="${SFT_BATCH:-128}"
SFT_MAX_GAMES="${SFT_MAX_GAMES:-999999}"
SFT_FROM_CKPT="${SFT_FROM_CKPT:-}"  # optional: checkpoints/hex_checkpoint_1.pt

# Self-play after SFT
SELFPLAY_CONFIG="${SELFPLAY_CONFIG:-$SFT_CONFIG}"
SELFPLAY_ITERS="${SELFPLAY_ITERS:-15}"
SELFPLAY_GAMES="${SELFPLAY_GAMES:-8}"
SELFPLAY_SIMS="${SELFPLAY_SIMS:-40}"
SELFPLAY_WORKERS="${SELFPLAY_WORKERS:-2}"
SELFPLAY_SEAL="${SELFPLAY_SEAL:-0}"  # 1 = mix Seal games (slow on CPU)

log() { echo "[$(date -u +'%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "$LOG"; }

if [[ ! -f "$SEAL_DATA" ]]; then
  echo "Missing $SEAL_DATA — run ./scripts/generate_seal_data.sh first" >&2
  exit 1
fi

GAMES_COUNT="$(wc -l < "$SEAL_DATA" | tr -d ' ')"
log "Seal data: $GAMES_COUNT games in $SEAL_DATA ($(du -h "$SEAL_DATA" | cut -f1))"

SFT_ARGS=(
  -m orca.sft
  --data "$SEAL_DATA"
  --config "$SFT_CONFIG"
  --epochs "$SFT_EPOCHS"
  --batch-size "$SFT_BATCH"
  --no-augment
  --max-games "$SFT_MAX_GAMES"
  --save "$SFT_SAVE"
)
if [[ -n "$SFT_FROM_CKPT" && -f "$SFT_FROM_CKPT" ]]; then
  SFT_ARGS+=(--checkpoint "$SFT_FROM_CKPT")
  log "SFT resume weights: $SFT_FROM_CKPT"
fi

log "Phase 1: SFT config=$SFT_CONFIG epochs=$SFT_EPOCHS batch=$SFT_BATCH max_games=$SFT_MAX_GAMES"
python3 "${SFT_ARGS[@]}" 2>&1 | tee -a "$LOG"

# Next hex_checkpoint index (don't overwrite existing runs)
NEXT=1
for f in checkpoints/hex_checkpoint_*.pt; do
  [[ -e "$f" ]] || continue
  n="${f##*_}"
  n="${n%.pt}"
  if [[ "$n" =~ ^[0-9]+$ ]] && (( n >= NEXT )); then
    NEXT=$((n + 1))
  fi
done
SEED_OUT="checkpoints/hex_checkpoint_${NEXT}.pt"
log "Seeding self-play from $SFT_SAVE -> $SEED_OUT"
python3 -m hexo_nn.seed_checkpoint \
  --source "$SFT_SAVE" \
  --dest "$SEED_OUT" \
  --iteration $((NEXT - 1)) \
  --arch "$SELFPLAY_CONFIG"

TRAIN_EXTRA=(--config "$SELFPLAY_CONFIG" --fresh)
if [[ "$SELFPLAY_SEAL" == "1" ]]; then
  TRAIN_EXTRA+=(--seal)
else
  TRAIN_EXTRA+=(--no-seal)
fi

log "Phase 2: self-play iters=$SELFPLAY_ITERS games/iter=$SELFPLAY_GAMES sims=$SELFPLAY_SIMS workers=$SELFPLAY_WORKERS seal=$SELFPLAY_SEAL"
ITERS="$SELFPLAY_ITERS" \
GAMES="$SELFPLAY_GAMES" \
SIMS="$SELFPLAY_SIMS" \
WORKERS="$SELFPLAY_WORKERS" \
CONFIG="$SELFPLAY_CONFIG" \
PROFILE=cpu-only \
  ./scripts/train.sh "${TRAIN_EXTRA[@]}" 2>&1 | tee -a "$LOG"

log "Done. Latest checkpoints in checkpoints/ — play: python -m hexo_nn.play"
