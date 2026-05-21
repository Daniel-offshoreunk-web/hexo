#!/usr/bin/env bash
# Play one demo game vs the bot in the terminal.
#
# Usage:
#   ./scripts/play.sh
#   ./scripts/play.sh --opponent orca --games 10
#
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
exec python3 -m hexo_nn.play "$@"
