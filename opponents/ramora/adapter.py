"""Play Orca / HexoBot vs SealBot (official HeXO WASM engine)."""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parents[1]

if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from opponents.ramora.game import HexGame, Player  # noqa: E402


class SealBotUnavailable(ImportError):
    """Seal WASM worker could not be started."""


def create_ramora_bot(time_limit: float = 1.0):
    """Create SealBot (WASM). Interface matches hexbot opponents.ramora.adapter."""
    try:
        from hexo_nn.seal.bot import SealWasmBot

        bot = SealWasmBot(time_limit=time_limit)  # get_move(game) API for play_match
        print(
            f"  | SealBot loaded (WASM): time={time_limit}s/move, "
            f"worker={_PROJECT_ROOT / 'botWorker-CkQj6wnM.js'}"
        )
        return bot
    except Exception as e:
        raise SealBotUnavailable(str(e)) from e


def play_match(
    orca_search,
    orca_net,
    ramora_bot,
    orca_plays_first=True,
    max_moves=200,
):
    """Full game: Orca (MCTS) vs SealBot. Returns hexbot-compatible result dict."""
    ramora_game = HexGame()
    from orca.encoding import CGameState

    orca_game = CGameState(max_total_stones=max_moves)
    move_history = []
    orca_policies = []
    total_stones = 0

    while not ramora_game.game_over and total_stones < max_moves:
        is_orca_turn = (ramora_game.current_player == Player.A) == orca_plays_first

        if is_orca_turn:
            stones_to_play = ramora_game.moves_left_in_turn
            for _ in range(stones_to_play):
                if ramora_game.game_over or orca_game.is_terminal:
                    break
                policy = orca_search.search(
                    orca_game, temperature=0.15, add_noise=True
                )
                if not policy:
                    break
                q, r = max(policy, key=policy.get)
                ramora_game.make_move(q, r)
                orca_game.place_stone(q, r)
                move_history.append(("orca", q, r))
                orca_policies.append(policy)
                total_stones += 1
        else:
            result = ramora_bot.get_move(ramora_game)
            if not result:
                break
            for m in result:
                if ramora_game.game_over:
                    break
                q, r = m
                ramora_game.make_move(q, r)
                orca_game.place_stone(q, r)
                move_history.append(("ramora", q, r))
                total_stones += 1

    if ramora_game.winner == Player.NONE:
        winner = "draw"
    elif (ramora_game.winner == Player.A) == orca_plays_first:
        winner = "orca"
    else:
        winner = "ramora"

    return {
        "winner": winner,
        "moves": move_history,
        "num_moves": total_stones,
        "ramora_depth": getattr(ramora_bot, "last_depth", 0),
        "orca_policies": orca_policies,
    }
