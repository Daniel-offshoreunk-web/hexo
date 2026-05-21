#!/usr/bin/env bash
# Colab shell one-liners (paste into notebook cells with !bash or ! prefix lines).
# Edit KAGGLE_* before running if using Colab→Kaggle sync.
set -euo pipefail

# Cell 1 — mount Drive (run in Python instead: see colab_startup.py)
# from google.colab import drive
# drive.mount('/content/drive')

# Cell 2 — project root on Drive
mkdir -p /content/drive/MyDrive/hexo_project
cd /content/drive/MyDrive/hexo_project

# Cell 3 — dependencies
pip install -q hexbot tqdm onnxscript onnxruntime kaggle

# Cell 4 — train (use GPU runtime: T4)
export KAGGLE_USERNAME="${KAGGLE_USERNAME:-your_kaggle_username}"
export KAGGLE_KEY="${KAGGLE_KEY:-your_api_key}"
export HEXO_KAGGLE_DATASET="${HEXO_KAGGLE_DATASET:-yourusername/hexo-checkpoints}"

python -m hexo_nn.train --resume --no-seal --profile colab-t4
