"""Hexagonal Connect-6 game rules (axial coords) for SealBot matches."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class Player(Enum):
    NONE = 0
    A = 1
    B = 2


HEX_DIRECTIONS = [(1, 0), (0, 1), (1, -1)]


@dataclass
class HexGame:
    win_length: int = 6

    board: dict = field(default_factory=dict, init=False, repr=False)
    current_player: Player = field(default=Player.A, init=False)
    moves_left_in_turn: int = field(default=1, init=False)
    move_count: int = field(default=0, init=False)
    winner: Player = field(default=Player.NONE, init=False)
    winning_cells: list = field(default_factory=list, init=False)
    game_over: bool = field(default=False, init=False)

    def __post_init__(self):
        self.reset()

    def reset(self):
        self.board = {}
        self.current_player = Player.A
        self.moves_left_in_turn = 1
        self.move_count = 0
        self.winner = Player.NONE
        self.winning_cells = []
        self.game_over = False

    def is_valid_move(self, q, r):
        if self.game_over:
            return False
        return (q, r) not in self.board

    def make_move(self, q, r):
        if not self.is_valid_move(q, r):
            return False

        self.board[(q, r)] = self.current_player
        self.move_count += 1

        if self._check_win(q, r):
            self.winner = self.current_player
            self.game_over = True
            return True

        self.moves_left_in_turn -= 1
        if self.moves_left_in_turn <= 0:
            self._switch_player()

        return True

    def _switch_player(self):
        if self.current_player == Player.A:
            self.current_player = Player.B
        else:
            self.current_player = Player.A
        self.moves_left_in_turn = 2

    def _check_win(self, q, r):
        player = self.board[(q, r)]

        for dq, dr in HEX_DIRECTIONS:
            cells = [(q, r)]
            for i in range(1, self.win_length):
                nq, nr = q + dq * i, r + dr * i
                if self.board.get((nq, nr)) == player:
                    cells.append((nq, nr))
                else:
                    break
            for i in range(1, self.win_length):
                nq, nr = q - dq * i, r - dr * i
                if self.board.get((nq, nr)) == player:
                    cells.append((nq, nr))
                else:
                    break
            if len(cells) >= self.win_length:
                self.winning_cells = cells
                return True

        return False
