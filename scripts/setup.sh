#!/usr/bin/env bash
# Install Python dependencies for Hexo NN.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -m pip install -r requirements.txt
echo "Done. Run: ./scripts/run.sh or ./scripts/train.sh"
