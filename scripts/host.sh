#!/usr/bin/env bash
# Single entry point: host all Hexo NN web pages on one port.
#
# Usage:
#   ./scripts/host.sh
#   PORT=9000 ./scripts/host.sh
#   ./scripts/host.sh --train          # also start background training
#
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"
EXTRA=()

for arg in "$@"; do
  case "$arg" in
    --train) EXTRA+=(--train) ;;
    *) EXTRA+=("$arg") ;;
  esac
done

if ! python3 -c "import flask" 2>/dev/null; then
  echo "Installing dependencies…"
  pip install -r requirements.txt -q
fi

exec python3 -m hexo_nn.web --host "$HOST" --port "$PORT" "${EXTRA[@]}"
