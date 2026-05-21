#!/usr/bin/env bash
# Kaggle shell startup (paste into notebook cells).
# Notebook settings: GPU on, Internet on, add hexo-checkpoints as Input.
set -euo pipefail

export HEXO_KAGGLE_DATASET="${HEXO_KAGGLE_DATASET:-yourusername/hexo-checkpoints}"
export HEXO_KAGGLE_ROOT="${HEXO_KAGGLE_ROOT:-/kaggle/working/hexo_project}"

mkdir -p "${HEXO_KAGGLE_ROOT}"/{data,checkpoints,logs}
cd "${HEXO_KAGGLE_ROOT}/checkpoints"

pip install -q hexbot tqdm

echo "Input mounts:"
ls -la /kaggle/input/ 2>/dev/null || true
echo "Checkpoints in dataset:"
find /kaggle/input -name 'hex_checkpoint_*.pt' 2>/dev/null | tail -5 || true

python -m hexo_nn.train --resume --no-seal --profile colab-t4
