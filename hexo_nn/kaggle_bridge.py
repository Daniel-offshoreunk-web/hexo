"""
Colab ↔ Kaggle checkpoint bridge (Kaggle API).

Colab (day): push `hex_checkpoint_*.pt` to a private Kaggle dataset after saves.
Kaggle (night): resume from `/kaggle/input/<dataset>/` latest checkpoint.

Set credentials before Colab sync:
  export KAGGLE_USERNAME=...
  export KAGGLE_KEY=...
  export HEXO_KAGGLE_DATASET=yourusername/hexo-checkpoints
"""

from __future__ import annotations

import glob
import os
import re
import shutil
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

_CHECKPOINT_RE = re.compile(r"^hex_checkpoint_(\d+)\.pt$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Environment detection
# ---------------------------------------------------------------------------


def is_colab_gpu() -> bool:
    """True on Colab when a GPU runtime is attached (sync trigger)."""
    return "COLAB_GPU" in os.environ


def is_kaggle() -> bool:
    """True inside a Kaggle Notebook kernel."""
    return "KAGGLE_KERNEL_RUN_TYPE" in os.environ


def init_kaggle_credentials(*, required: bool = False) -> bool:
    """
    Verify KAGGLE_USERNAME / KAGGLE_KEY for `kaggle datasets version`.

    Returns True if both are set. Prints setup hints when missing.
    """
    user = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()
    if user and key:
        return True
    msg = (
        "[hexo] Kaggle API credentials missing.\n"
        "  In Colab, add a cell before training:\n"
        "    import os\n"
        "    os.environ['KAGGLE_USERNAME'] = 'your_kaggle_username'\n"
        "    os.environ['KAGGLE_KEY'] = 'your_api_key'  # Account → API\n"
        "  Or upload kaggle.json to ~/.kaggle/kaggle.json\n"
        "  Get a key: https://www.kaggle.com/settings/account"
    )
    if required:
        print(msg, file=sys.stderr, flush=True)
    else:
        print(msg, flush=True)
    return False


def dataset_slug() -> str:
    """Private dataset slug, e.g. `username/hexo-checkpoints`."""
    return os.environ.get("HEXO_KAGGLE_DATASET", "hexo-checkpoints").strip()


def kaggle_input_roots(dataset_slug: str) -> list[Path]:
    """
    Candidate read-only dirs for a mounted Kaggle dataset.

    Slug `user/hexo-checkpoints` → `/kaggle/input/hexo-checkpoints/`
    """
    slug = dataset_slug.strip().rstrip("/")
    name = slug.split("/")[-1].replace("_", "-")
    roots = [Path(f"/kaggle/input/{name}")]
    if "/" in slug:
        roots.append(Path(f"/kaggle/input/{slug.replace('/', '-')}"))
    input_base = Path("/kaggle/input")
    if input_base.is_dir():
        for child in sorted(input_base.iterdir()):
            if child.is_dir() and child not in roots:
                roots.append(child)
    return roots


def parse_checkpoint_iteration(filename: str) -> int:
    """Extract iteration index from `hex_checkpoint_12.pt`; -1 if unknown."""
    m = _CHECKPOINT_RE.match(filename)
    if m:
        return int(m.group(1))
    return -1


def find_latest_kaggle_checkpoint(
    dataset_slug: str | None = None,
) -> Optional[Path]:
    """
    Scan Kaggle input mount(s) for `hex_checkpoint_*.pt` and return the newest.
    """
    if not is_kaggle():
        return None
    slug = dataset_slug or dataset_slug_default()
    best_path: Optional[Path] = None
    best_iter = -1
    for root in kaggle_input_roots(slug):
        if not root.is_dir():
            continue
        pattern = str(root / "hex_checkpoint_*.pt")
        for path_str in glob.glob(pattern):
            p = Path(path_str)
            it = parse_checkpoint_iteration(p.name)
            if it > best_iter:
                best_iter = it
                best_path = p
    return best_path


def dataset_slug_default() -> str:
    return dataset_slug()


def sync_checkpoint_to_kaggle(
    file_path: str | Path,
    dataset_slug: str | None = None,
    *,
    log_fn: Callable[[str], None] | None = None,
) -> bool:
    """
    Push a freshly saved `.pt` checkpoint to a private Kaggle dataset (Colab only).

    Uses `kaggle datasets version -p <staging> -m <message>`.
    """
    _log = log_fn or (lambda m: print(m, flush=True))
    if not is_colab_gpu():
        return False
    path = Path(file_path)
    if not path.is_file() or path.suffix != ".pt":
        _log(f"[hexo] Kaggle sync skipped (not a .pt file): {path}")
        return False
    slug = (dataset_slug or dataset_slug_default()).strip()
    if not slug:
        _log("[hexo] Kaggle sync skipped: empty HEXO_KAGGLE_DATASET")
        return False
    if not init_kaggle_credentials(required=False):
        _log("[hexo] Kaggle sync skipped: no API credentials")
        return False
    if shutil.which("kaggle") is None:
        _log("[hexo] Kaggle sync skipped: install CLI with `pip install kaggle`")
        return False

    staging = Path("/tmp/hexo_kaggle_dataset")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    dest = staging / path.name
    shutil.copy2(path, dest)
    # Pointer file for humans / scripts
    (staging / "LATEST.txt").write_text(path.name + "\n", encoding="utf-8")

    message = f"hexo {path.name} from Colab"
    cmd = [
        "kaggle",
        "datasets",
        "version",
        "-p",
        str(staging),
        "-m",
        message,
    ]
    _log(f"[hexo] Kaggle sync: {slug} ← {path.name} …")
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=600,
            check=False,
        )
    except subprocess.TimeoutExpired:
        _log("[hexo] Kaggle sync timed out (600s)")
        return False
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        _log(f"[hexo] Kaggle sync failed ({proc.returncode}): {err[:500]}")
        return False
    _log(f"[hexo] Kaggle sync OK → {slug}")
    return True


@dataclass
class CloudCheckpointOptions:
    """Colab/Kaggle checkpoint policy (Drive + dataset sync)."""

    kaggle_dataset: str
    enable_kaggle_sync: bool
    checkpoint_every: int
    buffer_every: int
    sync_on_save: bool


def apply_cloud_checkpoint_bridge(
    trainer: Any,
    *,
    checkpoint_dir: Path,
    is_colab: bool,
    opts: CloudCheckpointOptions,
    log_fn: Callable[[str], None] | None = None,
) -> None:
    """
    Patch OrcaTrainer save/restore for Colab↔Kaggle handoff and lighter Drive use.
    """
    import orca.config as orca_cfg
    import orca.train as ot

    _log = log_fn or (lambda m: print(m, flush=True))

    orca_cfg.CHECKPOINT_EVERY = max(1, opts.checkpoint_every)
    _log(
        f"[hexo] Checkpoint every {orca_cfg.CHECKPOINT_EVERY} iteration(s); "
        f"replay buffer every {opts.buffer_every} save(s)"
    )

    _last_synced: dict[str, float] = {}

    _orig_save = trainer._save_checkpoint

    _orig_pickle_save = ot._atomic_pickle_save

    def _save_checkpoint_patched(
        self,
        iteration: int,
        optimizer,
        scheduler,
        replay_buffer,
        auto_tuner,
    ) -> None:
        save_buffer = (iteration + 1) % max(1, opts.buffer_every) == 0
        if save_buffer:
            _orig_save(self, iteration, optimizer, scheduler, replay_buffer, auto_tuner)
        else:
            ot._atomic_pickle_save = lambda *a, **k: None
            try:
                _orig_save(self, iteration, optimizer, scheduler, replay_buffer, auto_tuner)
            finally:
                ot._atomic_pickle_save = _orig_pickle_save
            print(
                f"  (replay_buffer.pkl unchanged — full buffer save every "
                f"{opts.buffer_every} checkpoint(s))",
                flush=True,
            )

        ckpt_file = checkpoint_dir / f"hex_checkpoint_{iteration + 1}.pt"
        if (
            opts.enable_kaggle_sync
            and opts.sync_on_save
            and is_colab_gpu()
            and ckpt_file.is_file()
        ):
            mtime = ckpt_file.stat().st_mtime
            if _last_synced.get(str(ckpt_file)) != mtime:
                if sync_checkpoint_to_kaggle(
                    ckpt_file, opts.kaggle_dataset, log_fn=_log
                ):
                    _last_synced[str(ckpt_file)] = mtime

    trainer._save_checkpoint = types.MethodType(_save_checkpoint_patched, trainer)

    if is_kaggle():
        _orig_restore = trainer._restore_checkpoint

        def _restore_from_kaggle(
            self, optimizer, scheduler, replay_buffer, auto_tuner
        ) -> int:
            kaggle_ckpt = find_latest_kaggle_checkpoint(opts.kaggle_dataset)
            if kaggle_ckpt is not None:
                _log(f"[hexo] Kaggle resume: {kaggle_ckpt}")
                try:
                    shutil.copy2(kaggle_ckpt, checkpoint_dir / kaggle_ckpt.name)
                    buf_path = kaggle_ckpt.parent / "replay_buffer.pkl"
                    if buf_path.is_file():
                        shutil.copy2(buf_path, checkpoint_dir / "replay_buffer.pkl")
                except Exception as e:
                    _log(f"[hexo] Kaggle copy to working dir failed: {e}")
            else:
                _log("[hexo] Kaggle: no hex_checkpoint_*.pt in /kaggle/input")
            return _orig_restore(self, optimizer, scheduler, replay_buffer, auto_tuner)

        trainer._restore_checkpoint = types.MethodType(_restore_from_kaggle, trainer)
        _log(f"[hexo] Kaggle kernel: input dataset `{opts.kaggle_dataset}`")

    elif is_colab and opts.enable_kaggle_sync:
        init_kaggle_credentials(required=False)
        _log(
            f"[hexo] Colab→Kaggle sync on save → `{opts.kaggle_dataset}` "
            f"(requires kaggle CLI + credentials)"
        )
