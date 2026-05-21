# Google Colab (free T4)

Training auto-detects Colab and uses Google Drive paths. Core Orca/hexbot logic is unchanged.

## Quick start files (project root)

| File | Use |
|------|-----|
| [`colab_startup.py`](colab_startup.py) | Run in Colab: `%run colab_startup.py` or copy Cell blocks |
| [`colab_startup.sh`](colab_startup.sh) | Shell one-liners for `!bash` cells |

## One-time setup (notebook)

```python
# Cell 1 — mount Drive
from google.colab import drive
drive.mount("/content/drive")

# Cell 2 — project on Drive (clone once or upload your hexo folder)
!mkdir -p /content/drive/MyDrive/hexo_project
%cd /content/drive/MyDrive/hexo_project
# !git clone <your-repo-url> .   # or upload files

# Cell 3 — deps
!pip install -q hexbot tqdm onnxscript onnxruntime

# Cell 4 — optional Kaggle handoff (night training on Kaggle)
import os
os.environ["KAGGLE_USERNAME"] = "your_kaggle_username"
os.environ["KAGGLE_KEY"] = "your_api_key"
os.environ["HEXO_KAGGLE_DATASET"] = "yourusername/hexo-checkpoints"
!pip install -q kaggle

# Cell 5 — train (4h GPU session limit on free tier)
# Saves to Drive every 5 iters by default; syncs .pt to Kaggle after each save
!python -m hexo_nn.train --resume --no-seal --profile colab-t4
```

See [KAGGLE.md](KAGGLE.md) for the full Colab↔Kaggle workflow.

Paths when Colab is detected:

| Local | Colab |
|-------|--------|
| `./data/` | `/content/drive/MyDrive/hexo_project/data/` |
| `./checkpoints/` | `/content/drive/MyDrive/hexo_project/checkpoints/` |

Directories are created with `os.makedirs` before training starts.

## Console output

Each iteration prints one line (loss, ELO, timing) so the Colab UI shows activity. Progress bars go to stderr; milestones append to `checkpoints/training.log` on Drive.

## Copy checkpoints from laptop

Upload `hex_checkpoint_*.pt` and `replay_buffer.pkl` into the Drive `checkpoints/` folder, then `--resume`.

## Force environment (testing)

```bash
HEXO_FORCE_COLAB=1 python -m hexo_nn.train   # use Drive paths locally
HEXO_FORCE_LOCAL=1 python -m hexo_nn.train  # use local paths in Colab
```
