#!/usr/bin/env python3
"""
Google Colab startup for HeXO training.

Usage in Colab:
  1. Upload/sync this repo to /content/drive/MyDrive/hexo_project
  2. Open this file or copy each "Cell" block into notebook cells
  3. Run All, or:  %run colab_startup.py

See COLAB.md and KAGGLE.md for details.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

# =============================================================================
# Cell 1 — edit credentials (optional Kaggle night handoff)
# =============================================================================

os.environ.setdefault("KAGGLE_USERNAME", "your_kaggle_username")
os.environ.setdefault("KAGGLE_KEY", "your_api_key")
os.environ.setdefault("HEXO_KAGGLE_DATASET", "yourusername/hexo-checkpoints")

HEXO_ROOT = Path("/content/drive/MyDrive/hexo_project")

# =============================================================================
# Cell 2 — mount Google Drive
# =============================================================================


def mount_drive() -> None:
    try:
        from google.colab import drive

        drive.mount("/content/drive")
        print("Drive mounted.", flush=True)
    except ImportError:
        if not Path("/content/drive/MyDrive").is_dir():
            print(
                "Not in Colab (or google.colab missing). "
                "Mount Drive manually or set HEXO_ROOT.",
                file=sys.stderr,
            )


# =============================================================================
# Cell 3 — project directory
# =============================================================================


def setup_project_dir() -> Path:
    HEXO_ROOT.mkdir(parents=True, exist_ok=True)
    os.chdir(HEXO_ROOT)
    if str(HEXO_ROOT) not in sys.path:
        sys.path.insert(0, str(HEXO_ROOT))
    print(f"Working directory: {HEXO_ROOT.resolve()}", flush=True)
    return HEXO_ROOT


# =============================================================================
# Cell 4 — dependencies
# =============================================================================


def install_deps() -> None:
    pkgs = ["hexbot", "tqdm", "onnxscript", "onnxruntime", "kaggle"]
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", *pkgs],
    )
    print("Dependencies installed.", flush=True)


# =============================================================================
# Cell 5 — train (GPU runtime: Runtime → Change runtime type → T4 GPU)
# =============================================================================

TRAIN_CMD = [
    sys.executable,
    "-m",
    "hexo_nn.train",
    "--resume",
    "--no-seal",
    "--profile",
    "colab-t4",
]


def train() -> int:
    print("Starting training:", " ".join(TRAIN_CMD), flush=True)
    return subprocess.call(TRAIN_CMD)


# =============================================================================
# Main — run full Colab pipeline
# =============================================================================


def main() -> int:
    mount_drive()
    setup_project_dir()
    install_deps()
    return train()


if __name__ == "__main__":
    raise SystemExit(main())
