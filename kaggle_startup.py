#!/usr/bin/env python3
"""
Kaggle Notebook startup for HeXO (night training, resume from Colab sync).

Prerequisites (Kaggle notebook settings):
  - Accelerator: GPU
  - Internet: On
  - Add input dataset: your private hexo-checkpoints (or set HEXO_KAGGLE_DATASET)

Usage:
  Upload/sync hexo_nn/ under /kaggle/working/hexo_project, then:
    %run kaggle_startup.py
  Or copy each "Cell" block into notebook cells.

See KAGGLE.md for dataset setup and Colab handoff.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

# =============================================================================
# Cell 1 — dataset slug (must match notebook Input → Add dataset)
# =============================================================================

os.environ.setdefault("HEXO_KAGGLE_DATASET", "yourusername/hexo-checkpoints")
HEXO_ROOT = Path(os.environ.get("HEXO_KAGGLE_ROOT", "/kaggle/working/hexo_project"))

# =============================================================================
# Cell 2 — working directories (writable; not /kaggle/input)
# =============================================================================


def setup_project_dir() -> Path:
    for sub in ("data", "checkpoints", "logs"):
        (HEXO_ROOT / sub).mkdir(parents=True, exist_ok=True)
    os.chdir(HEXO_ROOT / "checkpoints")
    if str(HEXO_ROOT) not in sys.path:
        sys.path.insert(0, str(HEXO_ROOT))
    print(f"[hexo] Kaggle working root: {HEXO_ROOT}", flush=True)
    print(f"[hexo] Checkpoints dir: {(HEXO_ROOT / 'checkpoints').resolve()}", flush=True)
    return HEXO_ROOT


# =============================================================================
# Cell 3 — list checkpoints visible from Colab sync (read-only input)
# =============================================================================


def list_input_checkpoints() -> None:
    from hexo_nn.kaggle_bridge import find_latest_kaggle_checkpoint, kaggle_input_roots

    slug = os.environ["HEXO_KAGGLE_DATASET"]
    print(f"[hexo] Dataset slug: {slug}", flush=True)
    for root in kaggle_input_roots(slug):
        if root.is_dir():
            pts = sorted(root.glob("hex_checkpoint_*.pt"))
            print(f"  {root}: {len(pts)} checkpoint(s)", flush=True)
            for p in pts[-3:]:
                print(f"    - {p.name}", flush=True)
    latest = find_latest_kaggle_checkpoint(slug)
    if latest:
        print(f"[hexo] Will resume from: {latest}", flush=True)
    else:
        print(
            "[hexo] No hex_checkpoint_*.pt in /kaggle/input — "
            "add dataset as notebook input or upload a .pt",
            flush=True,
        )


# =============================================================================
# Cell 4 — dependencies
# =============================================================================


def install_deps() -> None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "hexbot", "tqdm"],
    )
    print("Dependencies installed.", flush=True)


# =============================================================================
# Cell 5 — train (auto-resumes latest checkpoint from input dataset)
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
# Main
# =============================================================================


def main() -> int:
    if "KAGGLE_KERNEL_RUN_TYPE" not in os.environ:
        print(
            "Warning: KAGGLE_KERNEL_RUN_TYPE not set — "
            "are you running on Kaggle?",
            flush=True,
        )
    setup_project_dir()
    install_deps()
    # Import after pip / path setup
    if str(HEXO_ROOT) not in sys.path:
        sys.path.insert(0, str(HEXO_ROOT))
    try:
        list_input_checkpoints()
    except ImportError as e:
        print(f"[hexo] Could not scan inputs (install hexo_nn on path): {e}", flush=True)
    return train()


if __name__ == "__main__":
    raise SystemExit(main())
