"""HexoBot — AlphaZero-style MCTS + CNN for infinite hexagonal tic-tac-toe."""

from __future__ import annotations

import glob
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from hexbot import Bot, HexGame

from hexo_nn.tactics import analyze_position, pick_tactical_move

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "checkpoints"


def find_latest_checkpoint(directory: Path | None = None) -> Optional[Path]:
    """Return the newest hex_checkpoint_*.pt in the checkpoints folder."""
    directory = directory or CHECKPOINT_DIR
    patterns = [
        str(directory / "hex_checkpoint_*.pt"),
        str(directory / "hexo_*.pt"),
        str(directory / "pretrained.pt"),
    ]
    candidates: list[Path] = []
    for pattern in patterns:
        candidates.extend(Path(p) for p in glob.glob(pattern))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)


class HexoBot:
    """Neural network bot for HeXO (infinite hexagonal Connect-6).

    Uses a residual CNN policy/value network with MCTS search, trained via
    AlphaZero-style self-play (see ``python -m hexo_nn.train``).

    With ``use_tactics=True`` (default), the bot runs threat detection and
    situational evaluation before MCTS: instant wins, forced blocks, threat
    sequences, and fork awareness.
    """

    def __init__(
        self,
        checkpoint: str | Path | None = None,
        sims: int = 200,
        use_orca_fallback: bool = True,
        use_tactics: bool = True,
        threat_depth: int = 6,
    ):
        self.sims = sims
        self.use_tactics = use_tactics
        self.threat_depth = threat_depth
        self._inner: Bot

        ckpt_path = Path(checkpoint) if checkpoint else find_latest_checkpoint()
        if ckpt_path and ckpt_path.exists():
            self._inner = Bot.load(str(ckpt_path))
            self._inner._sims = sims
            self._inner._init_searcher()
            self.checkpoint = ckpt_path
        elif use_orca_fallback:
            self._inner = Bot.orca(sims=sims)
            self.checkpoint = None
        else:
            raise FileNotFoundError(
                f"No checkpoint in {CHECKPOINT_DIR}. "
                "Train with: python -m hexo_nn.train"
            )

    def best_move(self, game: HexGame) -> Tuple[int, int]:
        """Choose (q, r) for the current position."""
        if self.use_tactics:
            tactical = pick_tactical_move(game, threat_depth=self.threat_depth)
            if tactical is not None:
                return tactical

        return self._inner.best_move(game)

    def analyze(self, game: HexGame) -> Dict[str, Any]:
        """Situational evaluation: threats, forks, top moves, NN value."""
        net = self._inner._net if self._inner._net is not None else None
        return analyze_position(
            game,
            net=net,
            threat_depth=self.threat_depth,
        )

    def policy(self, game: HexGame):
        return self._inner.policy(game)

    def evaluate(self, game: HexGame) -> float:
        return self._inner.evaluate(game)

    def __repr__(self) -> str:
        ckpt = self.checkpoint.name if self.checkpoint else "orca (pretrained)"
        tac = "tactics+nn" if self.use_tactics else "nn-only"
        return f"HexoBot({ckpt!r}, sims={self.sims}, {tac})"
