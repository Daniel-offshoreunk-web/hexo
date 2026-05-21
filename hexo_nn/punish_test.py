#!/usr/bin/env python3
"""Test whether HexoBot capitalizes on weak / semi-random opponent play."""

from __future__ import annotations

import argparse
import random
from dataclasses import dataclass

from hexbot import Arena, Bot, HexGame, nn_evaluate

from hexo_nn.bot import HexoBot
from hexo_nn.opponents import BlunderBot, SemiRandomBot, SloppyBot, make_opponent


@dataclass
class PunishResult:
    games: int
    bot_wins: int
    weak_wins: int
    draws: int
    avg_eval_swing: float
    blunder_punished: int  # games where eval improved by >= 0.15 after weak mistake


def _eval_for_player(game: HexGame, net, player: int) -> float:
    """NN value from ``player``'s perspective (positive = good for that player)."""
    _, v = nn_evaluate(game, net)
    return v if game.current_player == player else -v


def play_punish_game(
    bot: HexoBot,
    weak,
    *,
    bot_is_p0: bool,
    track_blunder: bool,
) -> tuple[int | None, float, bool]:
    """Play one game. Returns (winner, eval_swing, punished_blunder)."""
    game = HexGame()
    bots = [bot, weak] if bot_is_p0 else [weak, bot]
    bot_player = 0 if bot_is_p0 else 1

    eval_before_blunder: float | None = None
    eval_after_blunder: float | None = None
    punished = False
    net = bot._inner._net

    while not game.is_over:
        p = game.current_player
        if track_blunder and isinstance(weak, BlunderBot) and not weak._blunder_done:
            stones_before = game.total_stones
            if stones_before >= weak.blunder_at_stone - 1 and net is not None:
                try:
                    eval_before_blunder = _eval_for_player(game, net, bot_player)
                except Exception:
                    pass

        q, r = bots[p].best_move(game)
        game.place(q, r)

        if (
            track_blunder
            and isinstance(weak, BlunderBot)
            and weak._blunder_done
            and eval_after_blunder is None
            and net is not None
        ):
            try:
                eval_after_blunder = _eval_for_player(game, net, bot_player)
                if eval_before_blunder is not None:
                    swing = eval_after_blunder - eval_before_blunder
                    if swing >= 0.15:
                        punished = True
            except Exception:
                pass

    swing = 0.0
    if eval_before_blunder is not None and eval_after_blunder is not None:
        swing = eval_after_blunder - eval_before_blunder

    winner = game.winner
    return winner, swing, punished


def run_suite(
    bot: HexoBot,
    opponent_name: str,
    games: int,
    seed: int | None,
    **opp_kwargs,
) -> PunishResult:
    if seed is not None:
        random.seed(seed)

    bot_wins = weak_wins = draws = 0
    swings: list[float] = []
    punished_count = 0
    track = opponent_name == "blunder"

    for g in range(games):
        weak = make_opponent(opponent_name, seed=None if seed is None else seed + g, **opp_kwargs)
        if isinstance(weak, BlunderBot):
            weak._blunder_done = False

        bot_is_p0 = g % 2 == 0
        winner, swing, punished = play_punish_game(
            bot, weak, bot_is_p0=bot_is_p0, track_blunder=track
        )
        swings.append(swing)
        if punished:
            punished_count += 1

        if winner is None:
            draws += 1
        elif (winner == 0) == bot_is_p0:
            bot_wins += 1
        else:
            weak_wins += 1

    return PunishResult(
        games=games,
        bot_wins=bot_wins,
        weak_wins=weak_wins,
        draws=draws,
        avg_eval_swing=sum(swings) / max(len(swings), 1),
        blunder_punished=punished_count,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Test HexoBot vs weak opponents that make mistakes"
    )
    parser.add_argument("--games", "-n", type=int, default=20)
    parser.add_argument("--sims", type=int, default=120)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument(
        "--opponent",
        choices=["semi-random", "sloppy", "blunder", "random", "heuristic"],
        default="semi-random",
    )
    parser.add_argument(
        "--blunder-rate",
        type=float,
        default=0.35,
        help="For semi-random: fraction of pure random moves",
    )
    parser.add_argument(
        "--slip-rate", type=float, default=0.5, help="For sloppy: weak-move fraction"
    )
    parser.add_argument("--blunder-at", type=int, default=8, help="Stone count for one-shot blunder")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    bot = HexoBot(checkpoint=args.checkpoint, sims=args.sims)
    print(f"Testing {bot} vs {args.opponent} ({args.games} games)\n")

    result = run_suite(
        bot,
        args.opponent,
        args.games,
        args.seed,
        blunder_rate=args.blunder_rate,
        slip_rate=args.slip_rate,
        blunder_at=args.blunder_at,
        sims=args.sims,
    )

    wr = result.bot_wins / max(result.games, 1)
    print(f"HexoBot wins:  {result.bot_wins}/{result.games} ({wr:.1%})")
    print(f"Weak wins:    {result.weak_wins}/{result.games}")
    print(f"Draws:        {result.draws}")
    print(f"Avg eval swing after mistakes: {result.avg_eval_swing:+.3f}")
    if args.opponent == "blunder":
        print(
            f"Blunders punished (eval +0.15+): {result.blunder_punished}/{result.games}"
        )

    if wr >= 0.7:
        print("\nStrong — bot usually capitalizes on weak play.")
    elif wr >= 0.5:
        print("\nModerate — bot wins about half; more training may help.")
    else:
        print("\nWeak — bot struggles to exploit mistakes yet.")


if __name__ == "__main__":
    main()
