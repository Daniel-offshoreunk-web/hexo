"""
Cloud vs local path configuration for Hexo training.

Detects Google Colab and switches base paths to Google Drive; otherwise uses
project-relative ./data/ and ./checkpoints/.
"""

from __future__ import annotations

import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path


# ---------------------------------------------------------------------------
# Configuration block (edit Colab destination here if needed)
# ---------------------------------------------------------------------------

COLAB_DRIVE_BASE = Path("/content/drive/MyDrive/hexo_project")
LOCAL_PROJECT_ROOT = Path(__file__).resolve().parents[1]


def is_kaggle() -> bool:
    """True when running inside a Kaggle Notebook kernel."""
    if os.environ.get("HEXO_FORCE_KAGGLE") == "1":
        return True
    if os.environ.get("HEXO_FORCE_LOCAL") == "1":
        return False
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def is_colab() -> bool:
    """True when running inside Google Colab."""
    if is_kaggle():
        return False
    if os.environ.get("HEXO_FORCE_COLAB") == "1":
        return True
    if os.environ.get("HEXO_FORCE_LOCAL") == "1":
        return False
    try:
        import google.colab  # noqa: F401

        return True
    except ImportError:
        pass
    return bool(os.environ.get("COLAB_RELEASE_TAG"))


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved directories for the current environment."""

    root: Path
    data_dir: Path
    checkpoint_dir: Path
    logs_dir: Path
    is_colab: bool
    is_kaggle: bool

    def ensure_directories(self) -> None:
        """Create data/checkpoint/log trees (required before training on Drive)."""
        for directory in (self.root, self.data_dir, self.checkpoint_dir, self.logs_dir):
            os.makedirs(directory, exist_ok=True)

    def verify_colab_drive(self) -> None:
        """Warn if Colab is active but Drive is not mounted."""
        if not self.is_colab:
            return
        if Path("/content/drive/MyDrive").is_dir():
            return
        print(
            "Colab detected but Google Drive is not mounted.\n"
            "Run in a notebook cell:\n"
            "  from google.colab import drive\n"
            "  drive.mount('/content/drive')\n"
            f"Then ensure {COLAB_DRIVE_BASE} exists (or clone your repo there).",
            file=sys.stderr,
            flush=True,
        )


KAGGLE_WORKING_BASE = Path("/kaggle/working/hexo_project")


def resolve_runtime_paths(
    *,
    colab_base: Path | None = None,
    local_root: Path | None = None,
) -> RuntimePaths:
    """Return path layout for Kaggle, Colab Drive, or local development."""
    if is_kaggle():
        root = Path(os.environ.get("HEXO_KAGGLE_ROOT", str(KAGGLE_WORKING_BASE)))
        return RuntimePaths(
            root=root,
            data_dir=root / "data",
            checkpoint_dir=root / "checkpoints",
            logs_dir=root / "logs",
            is_colab=False,
            is_kaggle=True,
        )
    if is_colab():
        root = Path(colab_base or COLAB_DRIVE_BASE)
        return RuntimePaths(
            root=root,
            data_dir=root / "data",
            checkpoint_dir=root / "checkpoints",
            logs_dir=root / "logs",
            is_colab=True,
            is_kaggle=False,
        )
    root = Path(local_root or LOCAL_PROJECT_ROOT)
    return RuntimePaths(
        root=root,
        data_dir=root / "data",
        checkpoint_dir=root / "checkpoints",
        logs_dir=root / "logs",
        is_colab=False,
        is_kaggle=False,
    )


# Module-level default (import once per process)
RUNTIME = resolve_runtime_paths()


def setup_runtime(*, print_banner: bool = True) -> RuntimePaths:
    """
    Verify environment, create directories, and optionally print a short banner.
    Call at training startup before chdir into checkpoints.
    """
    paths = resolve_runtime_paths()
    paths.verify_colab_drive()
    paths.ensure_directories()

    if print_banner:
        if paths.is_kaggle:
            env = "Kaggle"
        elif paths.is_colab:
            env = "Google Colab"
        else:
            env = "local"
        print(
            f"[hexo] Runtime: {env}\n"
            f"  root:        {paths.root}\n"
            f"  data:        {paths.data_dir}\n"
            f"  checkpoints: {paths.checkpoint_dir}",
            flush=True,
        )
    return paths


class ColabHeartbeat:
    """One concise stdout line per iteration so Colab sees active output."""

    def __init__(self) -> None:
        self._start = time.time()
        self._iter_start = self._start
        self._last_iter = 0

    def on_iteration_complete(self, metrics: dict) -> None:
        iteration = int(metrics.get("iteration", 0))
        loss = metrics.get("loss", {})
        total_loss = loss.get("total", 0) if isinstance(loss, dict) else float(loss or 0)
        elapsed_iter = time.time() - self._iter_start
        elapsed_total = time.time() - self._start
        self._iter_start = time.time()
        print(
            f"[hexo] iter {iteration:4d} | loss {total_loss:.4f} | "
            f"elo {metrics.get('elo', 0):.0f} | "
            f"games {metrics.get('games', 0)} | "
            f"buf {metrics.get('buffer_size', 0)} | "
            f"iter {elapsed_iter / 60:.1f}m | total {elapsed_total / 3600:.2f}h",
            flush=True,
        )
        self._last_iter = iteration
