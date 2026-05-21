"""Background evaluation jobs for the web UI."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from hexbot import Arena, Bot

from hexo_nn.bot import HexoBot
from hexo_nn.opponents import make_opponent
from hexo_nn.punish_test import run_suite


@dataclass
class EvalJob:
    id: str
    kind: str
    status: str = "queued"  # queued | running | done | error
    progress: str = ""
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)


class EvalJobManager:
    def __init__(self) -> None:
        self._jobs: Dict[str, EvalJob] = {}
        self._lock = threading.Lock()

    def get(self, job_id: str) -> Optional[EvalJob]:
        with self._lock:
            return self._jobs.get(job_id)

    def list_jobs(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        return [self._job_dict(j) for j in jobs[:limit]]

    def _job_dict(self, job: EvalJob) -> Dict[str, Any]:
        return {
            "id": job.id,
            "kind": job.kind,
            "status": job.status,
            "progress": job.progress,
            "result": job.result,
            "error": job.error,
            "created_at": job.created_at,
        }

    def _start(self, kind: str, fn: Callable[[EvalJob], None]) -> EvalJob:
        job = EvalJob(id=uuid.uuid4().hex[:10], kind=kind)
        with self._lock:
            self._jobs[job.id] = job

        def runner() -> None:
            job.status = "running"
            try:
                fn(job)
                job.status = "done"
            except Exception as e:
                job.status = "error"
                job.error = str(e)

        threading.Thread(target=runner, daemon=True).start()
        return job

    def start_arena(
        self,
        *,
        hexo_sims: int,
        games: int,
        opponents: List[str],
        checkpoint: Optional[str],
        use_tactics: bool,
        blunder_rate: float,
        slip_rate: float,
    ) -> EvalJob:
        def work(job: EvalJob) -> None:
            bot = HexoBot(
                checkpoint=checkpoint, sims=hexo_sims, use_tactics=use_tactics
            )
            results = {}
            for name in opponents:
                job.progress = f"Playing vs {name}…"
                if name in ("orca", "heuristic", "random"):
                    opp = make_opponent(name, sims=hexo_sims)
                else:
                    opp = make_opponent(
                        name,
                        blunder_rate=blunder_rate,
                        slip_rate=slip_rate,
                        sims=hexo_sims,
                    )
                ar = Arena(bot, opp, num_games=games).play(verbose=False)
                results[name] = {
                    "wins": ar.wins[0],
                    "losses": ar.wins[1],
                    "draws": ar.draws,
                    "win_rate": ar.win_rate[0],
                    "avg_moves": ar.avg_length,
                }
            job.result = {
                "hexo": repr(bot),
                "games_per_matchup": games,
                "matchups": results,
            }

        return self._start("arena", work)

    def start_punish(
        self,
        *,
        hexo_sims: int,
        games: int,
        opponent: str,
        checkpoint: Optional[str],
        blunder_rate: float,
        slip_rate: float,
        blunder_at: int,
    ) -> EvalJob:
        def work(job: EvalJob) -> None:
            job.progress = f"Punish test vs {opponent}…"
            bot = HexoBot(checkpoint=checkpoint, sims=hexo_sims, use_tactics=True)
            r = run_suite(
                bot,
                opponent,
                games,
                seed=42,
                blunder_rate=blunder_rate,
                slip_rate=slip_rate,
                blunder_at=blunder_at,
            )
            job.result = {
                "hexo": repr(bot),
                "opponent": opponent,
                "bot_wins": r.bot_wins,
                "weak_wins": r.weak_wins,
                "draws": r.draws,
                "win_rate": r.bot_wins / max(r.games, 1),
                "avg_eval_swing": r.avg_eval_swing,
                "blunder_punished": r.blunder_punished,
                "games": r.games,
            }

        return self._start("punish", work)

    def start_orca_benchmark(
        self,
        *,
        hexo_sims: int,
        orca_sims: int,
        games: int,
        checkpoint: Optional[str],
        use_tactics: bool,
    ) -> EvalJob:
        """HexoBot (fast budget) vs Orca reference bot (higher sims = more thinking time)."""

        def work(job: EvalJob) -> None:
            job.progress = "Loading HexoBot…"
            hexo = HexoBot(
                checkpoint=checkpoint, sims=hexo_sims, use_tactics=use_tactics
            )
            job.progress = f"Loading Orca ({orca_sims} MCTS sims)…"
            orca = Bot.orca(sims=orca_sims)

            job.progress = f"Playing {games} games (Hexo {hexo_sims} vs Orca {orca_sims})…"
            ar = Arena(hexo, orca, num_games=games).play(verbose=False)

            job.result = {
                "hexo": repr(hexo),
                "hexo_sims": hexo_sims,
                "orca_sims": orca_sims,
                "note": (
                    "Increase orca_sims later for a stronger reference; "
                    "keep hexo_sims lower for speed until your checkpoint is stronger."
                ),
                "hexo_wins": ar.wins[0],
                "orca_wins": ar.wins[1],
                "draws": ar.draws,
                "hexo_win_rate": ar.win_rate[0],
                "avg_moves": ar.avg_length,
                "games": games,
            }

        return self._start("orca_benchmark", work)
