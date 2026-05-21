"""In-memory game sessions for the web UI."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from hexgame import HexGame

from hexo_nn.bot import HexoBot
from hexo_nn.opponents import make_opponent

Coord = Tuple[int, int]


def _stones_map(game: HexGame) -> Dict[str, int]:
    stones: Dict[str, int] = {}
    replay = HexGame(max_stones=game._max_stones)
    for q, r in game.moves:
        p = replay.current_player
        stones[f"{q},{r}"] = p
        replay.place(q, r)
    return stones


@dataclass
class GameSession:
    id: str
    game: HexGame
    mode: str = "human"  # human | watch
    human_player: int = 1
    bot_sims: int = 80
    use_tactics: bool = True
    opponent_name: str = "heuristic"
    blunder_rate: float = 0.35
    slip_rate: float = 0.5
    _bot: Optional[HexoBot] = field(default=None, repr=False)
    _opponent: Optional[object] = field(default=None, repr=False)

    def bot(self) -> HexoBot:
        if self._bot is None:
            self._bot = HexoBot(sims=self.bot_sims, use_tactics=self.use_tactics)
        return self._bot

    def opponent(self):
        if self._opponent is None:
            if self.mode == "human":
                self._opponent = self.bot()
            else:
                self._opponent = make_opponent(
                    self.opponent_name,
                    blunder_rate=self.blunder_rate,
                    slip_rate=self.slip_rate,
                    sims=self.bot_sims,
                )
        return self._opponent

    def hexo_side(self) -> HexoBot:
        return self.bot()

    def state(self, *, include_analysis: bool = True) -> dict:
        g = self.game
        out = {
            "session_id": self.id,
            "mode": self.mode,
            "moves": [{"q": q, "r": r} for q, r in g.moves],
            "stones": _stones_map(g),
            "current_player": g.current_player,
            "stones_per_turn": g.stones_per_turn,
            "stones_this_turn": g.stones_this_turn,
            "human_player": self.human_player,
            "is_over": g.is_over,
            "winner": g.winner,
            "legal_moves": [{"q": q, "r": r} for q, r in g.legal_moves()],
            "opponent_name": self.opponent_name,
        }
        if include_analysis and self.use_tactics and not g.is_over:
            out["analysis"] = self.bot().analyze(g)
        return out

    def human_turn(self) -> bool:
        return (
            self.mode == "human"
            and not self.game.is_over
            and self.game.current_player == self.human_player
        )

    def play_human(self, q: int, r: int) -> dict:
        if not self.human_turn():
            raise ValueError("Not your turn")
        legal = {(m[0], m[1]) for m in self.game.legal_moves()}
        if (q, r) not in legal:
            raise ValueError("Illegal move")
        self.game.place(q, r)
        events: List[dict] = [{"player": self.human_player, "q": q, "r": r}]
        if self.game.is_over:
            return {"state": self.state(), "events": events}
        self._bot_moves(events)
        return {"state": self.state(), "events": events}

    def tick_watch(self) -> dict:
        """Advance watch mode by one stone (hexo=P0, opponent=P1)."""
        if self.mode != "watch" or self.game.is_over:
            return {"state": self.state(), "events": []}

        events: List[dict] = []
        player = self.game.current_player
        if player == 0:
            q, r = self.hexo_side().best_move(self.game)
        else:
            q, r = self.opponent().best_move(self.game)
        self.game.place(q, r)
        events.append({"player": player, "q": q, "r": r})
        return {"state": self.state(), "events": events}

    def _bot_moves(self, events: List[dict]) -> None:
        bot_player = 1 - self.human_player
        bot = self.bot()
        while not self.game.is_over and self.game.current_player == bot_player:
            q, r = bot.best_move(self.game)
            self.game.place(q, r)
            events.append({"player": bot_player, "q": q, "r": r})

    def start_with_bot_opening(self) -> dict:
        events: List[dict] = []
        if self.mode == "human" and self.human_player == 1 and not self.game.moves:
            q, r = 0, 0
            self.game.place(q, r)
            events.append({"player": 0, "q": q, "r": r})
        elif self.mode == "watch" and not self.game.moves:
            q, r = 0, 0
            self.game.place(q, r)
            events.append({"player": 0, "q": q, "r": r})
        return {"state": self.state(), "events": events}


class GameStore:
    def __init__(self) -> None:
        self._sessions: Dict[str, GameSession] = {}

    def create(
        self,
        *,
        mode: str = "human",
        human_player: int = 1,
        bot_sims: int = 80,
        use_tactics: bool = True,
        opponent_name: str = "heuristic",
        blunder_rate: float = 0.35,
        slip_rate: float = 0.5,
    ) -> GameSession:
        sid = uuid.uuid4().hex[:12]
        session = GameSession(
            id=sid,
            game=HexGame(),
            mode=mode,
            human_player=human_player,
            bot_sims=bot_sims,
            use_tactics=use_tactics,
            opponent_name=opponent_name,
            blunder_rate=blunder_rate,
            slip_rate=slip_rate,
        )
        self._sessions[sid] = session
        return session

    def get(self, session_id: str) -> Optional[GameSession]:
        return self._sessions.get(session_id)

    def delete(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)
