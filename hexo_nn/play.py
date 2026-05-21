#!/usr/bin/env python3
"""Play games with HexoBot — arena matches or a single demo game."""

from __future__ import annotations

import argparse
import random

from hexbot import Arena, Bot, HexGame

from hexo_nn.bot import HexoBot
from hexo_nn.opponents import make_opponent


def play_demo(bot: HexoBot, opponent: Bot, seed: int | None = None) -> None:
    """Play one game and print moves."""
    if seed is not None:
        random.seed(seed)

    game = HexGame()
    bots = [bot, opponent]
    move_no = 0

    print("HeXO demo (P0 = HexoBot, P1 = opponent)")
    print("Opening: P0 places one stone at the center, then both players place two per turn.\n")

    while not game.is_over:
        player = game.current_player
        q, r = bots[player].best_move(game)
        game.place(q, r)
        move_no += 1
        tag = "HexoBot" if player == 0 else "Opponent"
        print(f"  {move_no:3d}. {tag:8s} P{player} → ({q:4d}, {r:4d})  stones={len(game.moves)}")

    winner = game.winner
    if winner is None:
        print("\nDraw.")
    else:
        name = "HexoBot" if winner == 0 else "Opponent"
        print(f"\n{name} wins after {move_no} placements.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Play HeXO with the neural network bot")
    parser.add_argument("--sims", type=int, default=200, help="MCTS simulations per move")
    parser.add_argument(
        "--checkpoint", type=str, default=None, help="Path to .pt checkpoint"
    )
    parser.add_argument(
        "--opponent",
        choices=[
            "orca",
            "seal",
            "heuristic",
            "random",
            "semi-random",
            "sloppy",
            "blunder",
        ],
        default="heuristic",
        help="Opponent bot (semi-random/sloppy/blunder = weak, for punish tests)",
    )
    parser.add_argument(
        "--blunder-rate",
        type=float,
        default=0.35,
        help="semi-random: probability of a random legal move",
    )
    parser.add_argument(
        "--slip-rate",
        type=float,
        default=0.5,
        help="sloppy: probability of picking from the weak half of moves",
    )
    parser.add_argument(
        "--games", type=int, default=1, help="Number of arena games (1 = demo with moves)"
    )
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    bot = HexoBot(checkpoint=args.checkpoint, sims=args.sims)
    print(bot)

    if args.opponent in ("orca", "heuristic", "random"):
        opponents = {
            "orca": lambda: Bot.orca(sims=args.sims),
            "heuristic": Bot.heuristic,
            "random": Bot.random,
        }
        opponent = opponents[args.opponent]()
    else:
        opponent = make_opponent(
            args.opponent,
            seed=args.seed,
            blunder_rate=args.blunder_rate,
            slip_rate=args.slip_rate,
            sims=args.sims,
        )
        print(f"Opponent: {opponent}")

    if args.games == 1:
        play_demo(bot, opponent, seed=args.seed)
    else:
        result = Arena(bot, opponent, num_games=args.games).play()
        print(result)
        print(f"Win rate HexoBot: {result.win_rate[0]:.1%}")


if __name__ == "__main__":
    main()
