"""SealBot via the official HeXO WASM worker (botWorker + sealEngine.wasm)."""

from __future__ import annotations

import json
import subprocess
import threading
from pathlib import Path
from typing import Any, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
HOST_JS = Path(__file__).resolve().parent / "seal_host.js"

Coord = Tuple[int, int]


class SealBotUnavailable(RuntimeError):
    pass


def _game_to_turn_state(game) -> dict[str, Any]:
    """Convert opponents.ramora.game.HexGame -> Imaseal suggestTurn state."""
    from opponents.ramora.game import Player

    cells = []
    for (q, r), player in game.board.items():
        cells.append(
            {
                "x": q,
                "y": r,
                "occupiedBy": "player1" if player == Player.A else "player2",
            }
        )
    if not cells:
        raise ValueError("SealBot requires at least one stone on the board")

    # Player who moved first in the game is always player1 in the worker API.
    current = (
        "player1" if game.current_player == Player.A else "player2"
    )
    return {
        "cells": cells,
        "currentTurnPlayerId": current,
        "placementsRemaining": game.moves_left_in_turn,
    }


def _hexbot_to_ramora(game):
    """Copy hexbot.HexGame or ramora.HexGame into a fresh ramora.HexGame."""
    from opponents.ramora.game import HexGame, Player

    if isinstance(game, HexGame):
        g = HexGame()
        g.board = dict(game.board)
        g.current_player = game.current_player
        g.moves_left_in_turn = game.moves_left_in_turn
        g.move_count = game.move_count
        g.winner = game.winner
        g.game_over = game.game_over
        g.winning_cells = list(game.winning_cells)
        return g

    # hexbot.HexGame (C engine): replay move list
    g = HexGame()
    for q, r in getattr(game, "_moves", []):
        g.make_move(q, r)
    return g


class SealPlayWrapper:
    """hexbot-style best_move() for CLI play (one stone per call)."""

    def __init__(self, time_limit: float = 1.0):
        self._seal = SealWasmBot(time_limit=time_limit)
        self._pending: list[Coord] = []

    def best_move(self, game) -> Coord:
        if not self._pending:
            ramora = _hexbot_to_ramora(game)
            self._pending = list(self._seal.get_move(ramora))
        if not self._pending:
            return (0, 0)
        return self._pending.pop(0)

    def __repr__(self) -> str:
        return f"SealPlayWrapper(time={self._seal.time_limit}s)"


class SealWasmBot:
    """SealBot backed by botWorker-CkQj6wnM.js + sealEngine.wasm."""

    def __init__(self, time_limit: float = 0.3):
        self.time_limit = time_limit
        self.last_depth = 0
        self.last_score = 0.0
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._ensure_host()

    def _ensure_host(self) -> None:
        if not HOST_JS.exists():
            raise SealBotUnavailable(f"Missing {HOST_JS}")
        wasm = ROOT / "sealEngine.wasm"
        worker_js = ROOT / "botWorker-CkQj6wnM.js"
        if not wasm.exists():
            raise SealBotUnavailable(
                f"Missing {wasm}. Run: wat2wasm sealEngine.wat -o sealEngine.wasm"
            )
        if not worker_js.exists():
            raise SealBotUnavailable(f"Missing {worker_js}")

    def _start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = subprocess.Popen(
            ["node", str(HOST_JS)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            cwd=str(ROOT),
        )
        resp = self._io({"cmd": "init"})
        if not resp.get("ok"):
            raise SealBotUnavailable(resp.get("error", "Seal init failed"))

    def _io(self, payload: dict) -> dict:
        assert self._proc and self._proc.stdin and self._proc.stdout
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        out_line = self._proc.stdout.readline()
        if not out_line:
            raise SealBotUnavailable("Seal host died (no response)")
        return json.loads(out_line)

    def _request(self, payload: dict) -> dict:
        with self._lock:
            self._start()
            return self._io(payload)

    def get_move(self, game, time_limit: float | None = None) -> List[Coord]:
        state = _game_to_turn_state(game)
        resp = self._request(
            {
                "cmd": "suggestTurn",
                "state": state,
                "timeLimit": time_limit if time_limit is not None else self.time_limit,
            }
        )
        if not resp.get("ok"):
            raise SealBotUnavailable(resp.get("error", "suggestTurn failed"))
        meta = resp.get("metadata") or {}
        try:
            self.last_depth = int(meta.get("depth", 0))
        except (TypeError, ValueError):
            self.last_depth = 0
        try:
            self.last_score = float(meta.get("score", 0))
        except (TypeError, ValueError):
            self.last_score = 0.0
        moves: List[Coord] = [tuple(m) for m in resp.get("moves", [])]
        n = game.moves_left_in_turn
        return moves[:n] if moves else []

    def close(self) -> None:
        if self._proc and self._proc.poll() is None:
            try:
                self._request({"cmd": "shutdown"})
            except Exception:
                pass
            self._proc.terminate()
        self._proc = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
