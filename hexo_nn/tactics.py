"""Threat detection and situational position evaluation for HeXO.

In connect-6, a *threat* is a line of 4–5 stones that can extend to six.
Multiple simultaneous threats (a *fork*) are often unstoppable because each
turn only allows two blocks.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from hexbot import (
    HexGame,
    count_threats,
    detect_fork,
    evaluate_moves,
    find_forced_move,
    find_threats,
    find_winning_moves,
    nn_evaluate,
    threat_search,
)

Coord = Tuple[int, int]


def _coords(moves: List[Coord]) -> List[dict]:
    return [{"q": q, "r": r} for q, r in moves]


def analyze_position(
    game: HexGame,
    *,
    net=None,
    threat_depth: int = 6,
    include_rollout: bool = False,
) -> Dict[str, Any]:
    """Full situational evaluation of the current position.

    Returns structured threat data, heuristic move scores, and optional NN value.
    """
    player = game.current_player
    opponent = 1 - player

    our_wins = find_winning_moves(game, player)
    opp_wins = find_winning_moves(game, opponent)
    our_threats = find_threats(game, player)
    opp_threats = find_threats(game, opponent)
    forced = find_forced_move(game)
    sequence = threat_search(game, depth=threat_depth) if threat_depth > 0 else None

    scored = evaluate_moves(game, top_n=12)
    top_moves = [
        {"q": q, "r": r, "score": score, "is_threat": (q, r) in our_threats}
        for (q, r), score in scored
    ]

    nn_value: Optional[float] = None
    if net is not None:
        try:
            _, nn_value = nn_evaluate(game, net)
        except Exception:
            pass

    our_win_cells = count_threats(game, player)
    opp_win_cells = count_threats(game, opponent)

    summary_parts: List[str] = []
    if our_wins:
        summary_parts.append(f"You can win now ({len(our_wins)} cell(s)).")
    if opp_wins:
        summary_parts.append(f"Opponent threatens win ({len(opp_wins)} cell(s)) — block.")
    if detect_fork(game, player):
        summary_parts.append("You have a fork (3+ winning cells).")
    if detect_fork(game, opponent):
        summary_parts.append("Opponent has a fork — urgent defense.")
    if our_threats and not our_wins:
        summary_parts.append(f"You have {len(our_threats)} extension threat(s).")
    if opp_threats and not opp_wins:
        summary_parts.append(f"Opponent has {len(opp_threats)} threat(s) to watch.")
    if forced and forced not in our_wins:
        summary_parts.append(f"Forced reply at ({forced[0]}, {forced[1]}).")
    if sequence:
        summary_parts.append(f"Winning sequence starts at ({sequence[0]}, {sequence[1]}).")
    if nn_value is not None:
        summary_parts.append(f"NN score: {nn_value:+.2f} (positive = good for you).")
    if not summary_parts:
        summary_parts.append("Quiet position — shape and connectivity decide.")

    return {
        "current_player": player,
        "summary": " ".join(summary_parts),
        "our_winning_moves": _coords(our_wins),
        "opp_winning_moves": _coords(opp_wins),
        "our_threats": _coords(our_threats),
        "opp_threats": _coords(opp_threats),
        "our_fork": detect_fork(game, player),
        "opp_fork": detect_fork(game, opponent),
        "our_win_cell_count": our_win_cells,
        "opp_win_cell_count": opp_win_cells,
        "forced_move": {"q": forced[0], "r": forced[1]} if forced else None,
        "threat_sequence_start": (
            {"q": sequence[0], "r": sequence[1]} if sequence else None
        ),
        "top_moves": top_moves,
        "nn_value": nn_value,
    }


def pick_tactical_move(
    game: HexGame,
    *,
    threat_depth: int = 6,
) -> Optional[Coord]:
    """Choose a move from pure tactics (no neural net). Returns None to defer to MCTS."""
    wins = find_winning_moves(game)
    if wins:
        return wins[0]

    forced = find_forced_move(game)
    if forced:
        return forced

    if threat_depth > 0:
        seq = threat_search(game, depth=threat_depth)
        if seq:
            return seq

    opponent = 1 - game.current_player
    opp_wins = find_winning_moves(game, opponent)
    if opp_wins:
        # Block the most central urgent threat
        opp_wins.sort(key=lambda c: abs(c[0]) + abs(c[1]) + abs(c[0] + c[1]))
        return opp_wins[0]

    our_threats = find_threats(game)
    if our_threats:
        scored = {m[:2]: m[2] for m in game.scored_moves(len(our_threats) + 5)}
        our_threats.sort(key=lambda c: scored.get(c, 0), reverse=True)
        return our_threats[0]

    return None
