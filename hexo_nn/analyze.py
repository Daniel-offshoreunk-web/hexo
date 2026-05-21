#!/usr/bin/env python3
"""Print situational evaluation (threats + NN value) for a position."""

from __future__ import annotations

import argparse
import json

from hexgame import HexGame

from hexo_nn.bot import HexoBot


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a HeXO position")
    parser.add_argument(
        "--moves",
        type=str,
        default="0,0",
        help="Comma-separated q,r pairs, e.g. '0,0,1,0,1,-1'",
    )
    parser.add_argument("--sims", type=int, default=80)
    parser.add_argument("--no-nn", action="store_true", help="Tactics only, skip NN value")
    args = parser.parse_args()

    parts = [int(x) for x in args.moves.replace(" ", "").split(",")]
    if len(parts) % 2:
        raise SystemExit("Moves must be pairs of q,r integers")

    game = HexGame()
    for i in range(0, len(parts), 2):
        game.place(parts[i], parts[i + 1])

    bot = HexoBot(sims=args.sims, use_tactics=True)
    if args.no_nn:
        from hexo_nn.tactics import analyze_position

        report = analyze_position(game, net=None)
    else:
        report = bot.analyze(game)

    print(report["summary"])
    print()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
