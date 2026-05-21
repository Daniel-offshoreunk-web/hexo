"""Weak opponents for testing whether HexoBot punishes mistakes."""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from hexbot import Bot, evaluate_moves
from hexgame import HexGame

Coord = Tuple[int, int]


class SemiRandomBot:
    """Mostly reasonable, sometimes random — good for blunder-punish tests.

    With probability ``blunder_rate``, picks a uniformly random legal move.
    Otherwise picks among the top ``top_n`` heuristic moves (with slight noise).
    """

    def __init__(
        self,
        blunder_rate: float = 0.35,
        top_n: int = 5,
        seed: Optional[int] = None,
    ):
        self.blunder_rate = blunder_rate
        self.top_n = top_n
        if seed is not None:
            random.seed(seed)

    def best_move(self, game: HexGame) -> Coord:
        legal = game.legal_moves()
        if not legal:
            return (0, 0)

        if random.random() < self.blunder_rate:
            return random.choice(legal)

        scored = evaluate_moves(game, top_n=max(self.top_n, len(legal)))
        if not scored:
            return random.choice(legal)

        pool = scored[: self.top_n]
        # Weighted pick: better moves more likely, but not always the best
        weights = [max(1, s) for _, s in pool]
        (q, r), _ = random.choices(pool, weights=weights, k=1)[0]
        return (q, r)

    def __repr__(self) -> str:
        return f"SemiRandomBot(blunder={self.blunder_rate:.0%}, top_n={self.top_n})"


class SloppyBot:
    """Half-decent: uses heuristic ranking but often picks from the weak half."""

    def __init__(self, slip_rate: float = 0.5, seed: Optional[int] = None):
        self.slip_rate = slip_rate
        if seed is not None:
            random.seed(seed)

    def best_move(self, game: HexGame) -> Coord:
        legal = game.legal_moves()
        if not legal:
            return (0, 0)

        scored = evaluate_moves(game, top_n=len(legal))
        if not scored:
            return random.choice(legal)

        if random.random() < self.slip_rate:
            mid = max(1, len(scored) // 2)
            pool = scored[mid:]
            if not pool:
                pool = scored[-3:] if len(scored) >= 3 else scored
        else:
            pool = scored[: max(1, len(scored) // 4)]

        (q, r), _ = random.choice(pool)
        return (q, r)

    def __repr__(self) -> str:
        return f"SloppyBot(slip={self.slip_rate:.0%})"


class BlunderBot:
    """Plays well until a blunder, then one terrible move, then normal again.

    Useful for a single clear mistake to see if the other side capitalizes.
    """

    def __init__(
        self,
        blunder_at_stone: int = 8,
        blunder_rate_after: float = 0.2,
        seed: Optional[int] = None,
    ):
        self.blunder_at_stone = blunder_at_stone
        self.blunder_rate_after = blunder_rate_after
        self._blunder_done = False
        if seed is not None:
            random.seed(seed)

    def best_move(self, game: HexGame) -> Coord:
        legal = game.legal_moves()
        if not legal:
            return (0, 0)

        stones = game.total_stones
        if not self._blunder_done and stones >= self.blunder_at_stone:
            self._blunder_done = True
            return self._worst_move(game, legal)

        if self._blunder_done and random.random() < self.blunder_rate_after:
            return random.choice(legal)

        # Otherwise top heuristic
        scored = evaluate_moves(game, top_n=3)
        if scored:
            return scored[0][0]
        return random.choice(legal)

    def _worst_move(self, game: HexGame, legal: List[Coord]) -> Coord:
        scored = evaluate_moves(game, top_n=len(legal))
        if len(scored) >= 2:
            return scored[-1][0]
        return random.choice(legal)

    def __repr__(self) -> str:
        return f"BlunderBot(blunder_at={self.blunder_at_stone} stones)"


def make_opponent(name: str, seed: Optional[int] = None, **kwargs):
    """Factory matching play.py / evaluate.py opponent names."""
    name = name.lower()
    if name == "random":
        return Bot.random()
    if name == "heuristic":
        return Bot.heuristic()
    if name == "orca":
        return Bot.orca(sims=kwargs.get("sims", 200))
    if name in ("seal", "sealbot", "ramora"):
        from hexo_nn.seal.bot import SealPlayWrapper

        return SealPlayWrapper(time_limit=kwargs.get("time_limit", 1.0))
    if name in ("semi-random", "semirandom"):
        return SemiRandomBot(
            blunder_rate=kwargs.get("blunder_rate", 0.35),
            top_n=kwargs.get("top_n", 5),
            seed=seed,
        )
    if name == "sloppy":
        return SloppyBot(slip_rate=kwargs.get("slip_rate", 0.5), seed=seed)
    if name == "blunder":
        return BlunderBot(
            blunder_at_stone=kwargs.get("blunder_at", 8),
            seed=seed,
        )
    raise ValueError(f"Unknown opponent: {name}")
