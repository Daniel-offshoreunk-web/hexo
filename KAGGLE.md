# Kaggle night training (Colab ↔ Kaggle bridge)

Hands-off handoff: **Colab (day)** trains on Drive; **Kaggle (night)** resumes from a private dataset updated by the Kaggle API.

## One-time Kaggle setup

1. Create a **private** dataset on Kaggle (e.g. `yourusername/hexo-checkpoints`).
2. Upload an initial `hex_checkpoint_8.pt` (or empty folder) via the Kaggle website.
3. Create an API token: Kaggle → Account → API → Create New Token.

## Colab (day)

```python
import os
os.environ["KAGGLE_USERNAME"] = "your_kaggle_username"
os.environ["KAGGLE_KEY"] = "your_api_key"
os.environ["HEXO_KAGGLE_DATASET"] = "yourusername/hexo-checkpoints"

!pip install -q kaggle hexbot tqdm

from google.colab import drive
drive.mount("/content/drive")
%cd /content/drive/MyDrive/hexo_project

!python -m hexo_nn.train --resume --no-seal --profile colab-t4
```

Defaults on Colab (lighter Google Drive use):

| Setting | Default |
|---------|---------|
| `--checkpoint-every` | 5 (full `.pt` every 5 iterations) |
| `--buffer-every` | 2 (replay buffer only on every 2nd checkpoint save) |
| `--autosave-minutes` | 60 (model-only autosave) |
| Kaggle sync | On after each checkpoint save (GPU runtime) |

Override examples:

```bash
# Save even less often on Drive
python -m hexo_nn.train --resume --checkpoint-every 10 --no-autosave

# Disable Kaggle upload
python -m hexo_nn.train --resume --no-kaggle-sync
```

## Empty notebook + checkpoint on Google Drive

Use this when you have **no Kaggle dataset yet**, only a shared Drive `.pt` link.

1. **Notebook settings:** Accelerator → **GPU**, Internet → **On**.
2. **Add your code** as a Kaggle dataset (zip `hexo_nn/`, `opponents/`, `kaggle_startup.py`, etc.) *or* clone your repo in cell 1.
3. Run the cells below (replace the file id if your link changes).

```python
# Cell 1 — deps + layout
!pip install -q hexbot tqdm gdown

import os, sys, shutil
from pathlib import Path

ROOT = Path("/kaggle/working/hexo_project")
for sub in ("data", "checkpoints", "logs"):
    (ROOT / sub).mkdir(parents=True, exist_ok=True)
os.chdir(ROOT / "checkpoints")
sys.path.insert(0, str(ROOT))
```

```python
# Cell 2 — copy code from a Kaggle dataset (skip if you git-cloned into ROOT)
# Add dataset "hexo-code" (your uploaded zip) via Input, then:
CODE_INPUT = Path("/kaggle/input/hexo-code")  # rename to match your dataset slug
if CODE_INPUT.is_dir():
    for item in CODE_INPUT.iterdir():
        dest = ROOT / item.name
        if item.is_dir():
            shutil.copytree(item, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dest)
    print("Copied code from input dataset")
```

```python
# Cell 3 — download checkpoint from Google Drive
import gdown

DRIVE_FILE_ID = "1EpNlitknBvOSg1DgS-OADTLW4jtLiIaY"  # from share link
url = f"https://drive.google.com/uc?id={DRIVE_FILE_ID}"
tmp = ROOT / "checkpoints" / "_download.pt"
gdown.download(url, str(tmp), quiet=False)

import torch
ckpt = torch.load(tmp, map_location="cpu", weights_only=False)
# Orca saves as hex_checkpoint_{iteration+1}.pt; ckpt["iteration"] is 0-based
n = int(ckpt.get("iteration", 0)) + 1
dest = ROOT / "checkpoints" / f"hex_checkpoint_{n}.pt"
shutil.move(tmp, dest)
print(f"Saved {dest.name} (iteration field in file: {ckpt.get('iteration')})")
```

Optional — if you also have `replay_buffer.pkl` on Drive, download it the same way into `ROOT / "checkpoints" / "replay_buffer.pkl"`.

```python
# Cell 4 — train
!python -m hexo_nn.train --resume --no-seal --profile colab-t4
```

**Share link used above:** `https://drive.google.com/file/d/1EpNlitknBvOSg1DgS-OADTLW4jtLiIaY/view`

After the first successful run, create a private Kaggle dataset from `checkpoints/` so later nights can use [kaggle_startup.py](kaggle_startup.py) without Drive.

## Quick start files (project root)

| File | Use |
|------|-----|
| [`kaggle_startup.py`](kaggle_startup.py) | Run in Kaggle: `%run kaggle_startup.py` or copy Cell blocks |
| [`kaggle_startup.sh`](kaggle_startup.sh) | Shell one-liners for notebook cells |

## Kaggle (night)

1. Add your dataset **`hexo-checkpoints`** as a notebook input.
2. Enable **GPU** and **Internet** (for `pip install` / API if you version back).
3. Run:

```python
!pip install -q hexbot tqdm

# Repo: upload hexo_nn/ or clone into /kaggle/working
%cd /kaggle/working/hexo_project

!python -m hexo_nn.train --resume --no-seal --profile colab-t4
```

On Kaggle, the trainer:

- Scans `/kaggle/input/<dataset>/hex_checkpoint_*.pt` for the highest iteration number.
- Copies that file (+ `replay_buffer.pkl` if present) into `/kaggle/working/hexo_project/checkpoints/`.
- Resumes with Orca’s normal `--resume` logic.

Writable outputs live under `/kaggle/working/` (not Drive).

## Environment variables

| Variable | Purpose |
|----------|---------|
| `KAGGLE_USERNAME` | API user (required for Colab sync) |
| `KAGGLE_KEY` | API key |
| `HEXO_KAGGLE_DATASET` | Slug `username/dataset-name` (default: `hexo-checkpoints`) |
| `HEXO_KAGGLE_ROOT` | Working root on Kaggle (default: `/kaggle/working/hexo_project`) |

## How sync works

After each checkpoint save on Colab (`COLAB_GPU` set), `sync_checkpoint_to_kaggle()` stages the `.pt` under `/tmp/hexo_kaggle_dataset/` and runs:

```bash
kaggle datasets version -p /tmp/hexo_kaggle_dataset -m "hexo hex_checkpoint_N.pt from Colab"
```

Only the latest checkpoint file is uploaded per sync (not your whole Drive folder).

## Testing locally

```bash
HEXO_FORCE_KAGGLE=1 HEXO_KAGGLE_DATASET=user/hexo-checkpoints \
  python -m hexo_nn.train --resume --fresh
```

Place test checkpoints under a fake input tree if needed.
