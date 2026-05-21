"""Background training process management."""

from __future__ import annotations

import glob
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_DIR = ROOT / "checkpoints"


class TrainingManager:
    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self._log_path = CHECKPOINT_DIR / "training.log"

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(
        self,
        *,
        config: str = "standard",
        iterations: int = 10_000,
        games_per_iter: int = 15,
        mcts_sims: int = 40,
        workers: int = 1,
        fresh: bool = True,
    ) -> dict:
        if self.running:
            return {"ok": False, "error": "Training already running"}

        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "hexo_nn.train",
            "--config",
            config,
            "--iterations",
            str(iterations),
            "--games-per-iter",
            str(games_per_iter),
            "--mcts-sims",
            str(mcts_sims),
            "--workers",
            str(workers),
            "--profile",
            "cpu-only",
        ]
        if fresh:
            cmd.append("--fresh")

        log_f = open(self._log_path, "a", encoding="utf-8")
        log_f.write(f"\n--- started {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n")
        log_f.flush()

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT),
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        return {"ok": True, "pid": self._proc.pid, "command": " ".join(cmd)}

    def stop(self) -> dict:
        if not self.running or self._proc is None:
            return {"ok": False, "error": "Not running"}
        try:
            os.killpg(os.getpgid(self._proc.pid), signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            self._proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(self._proc.pid), signal.SIGKILL)
        self._proc = None
        return {"ok": True}

    def _latest_checkpoint(self) -> Optional[dict]:
        paths = glob.glob(str(CHECKPOINT_DIR / "hex_checkpoint_*.pt"))
        if not paths:
            return None
        latest = max(paths, key=os.path.getmtime)

        def _iter_num(p: str) -> int:
            base = os.path.basename(p).replace("hex_checkpoint_", "").replace(".pt", "")
            try:
                return int(base)
            except ValueError:
                return 0

        return {
            "path": os.path.basename(latest),
            "iteration": _iter_num(latest),
            "mtime": os.path.getmtime(latest),
        }

    def _latest_run(self) -> Optional[dict]:
        runs = sorted(glob.glob(str(CHECKPOINT_DIR / "runs" / "*")))
        if not runs:
            return None
        run_dir = Path(runs[-1])
        manifest = run_dir / "manifest.json"
        info: dict[str, Any] = {"run_id": run_dir.name}
        if manifest.exists():
            with open(manifest, encoding="utf-8") as f:
                info["manifest"] = json.load(f)
        log = run_dir / "workers.log"
        if log.exists():
            with open(log, encoding="utf-8", errors="replace") as f:
                lines = f.readlines()
            info["log_tail"] = "".join(lines[-40:])
        return info

    def _training_log_tail(self, n: int = 60) -> str:
        if not self._log_path.exists():
            return ""
        with open(self._log_path, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-n:])

    def status(self) -> dict:
        ckpt = self._latest_checkpoint()
        return {
            "running": self.running,
            "pid": self._proc.pid if self.running and self._proc else None,
            "checkpoint": ckpt,
            "run": self._latest_run(),
            "log_tail": self._training_log_tail(),
        }
