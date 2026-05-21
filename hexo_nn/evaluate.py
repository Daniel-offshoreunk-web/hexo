#!/usr/bin/env python3
"""Benchmark HexoBot against reference opponents."""

from __future__ import annotations

import argparse

from hexbot import Arena, Bot

from hexo_nn.bot import HexoBot
from hexo_nn.opponents import make_opponent


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate HexoBot strength")
    parser.add_argument("--sims", type=int, default=200)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument(
        "--include-weak",
        action="store_true",
        help="Also run vs semi-random and sloppy opponents",
    )
    args = parser.parse_args()

    bot = HexoBot(checkpoint=args.checkpoint, sims=args.sims)
    print(f"Evaluating {bot}\n")

    opponents = [
        ("random", Bot.random()),
        ("heuristic", Bot.heuristic()),
        ("semi-random", make_opponent("semi-random", blunder_rate=0.35)),
        ("sloppy", make_opponent("sloppy", slip_rate=0.5)),
        ("orca", Bot.orca(sims=args.sims)),
    ]
    if not args.include_weak:
        opponents = [o for o in opponents if o[0] not in ("semi-random", "sloppy")]

    for name, opp in opponents:
        print(f"vs {name} ({args.games} games)...")
        result = Arena(bot, opp, num_games=args.games).play(verbose=False)
        wr = result.win_rate[0]
        print(f"  {result}  →  HexoBot win rate: {wr:.1%}\n")


if __name__ == "__main__":
    main()
