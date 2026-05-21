"""Quiet Orca stdout spam; show tqdm progress for all training phases."""

from __future__ import annotations

import builtins
import re
import sys
import threading
import time
import types
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Optional

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None  # type: ignore


# ---------------------------------------------------------------------------
# Orca config patches (ELO hang fix)
# ---------------------------------------------------------------------------

def apply_orca_safety_patches(orca_cfg: Any) -> None:
    """Disable SealBot in ELO eval (WASM hang) and keep eval lightweight."""
    orca_cfg.ELO_SEALBOT_GAMES = 0
    # Generational + random + heuristic only (~25 games on defaults)
    orca_cfg.ELO_EVAL_GAMES = 5
    orca_cfg.ELO_MAX_OPPONENTS = 3
    orca_cfg.ELO_BASELINE_GAMES = 5
    orca_cfg.ELO_EVAL_SIMS = 30


# ---------------------------------------------------------------------------
# Progress UI
# ---------------------------------------------------------------------------

class _OrcaStdoutFilter:
    """Filter Orca log lines to stderr/tqdm without patching builtins.print."""

    def __init__(self, ui: "ProgressUI", stream: Any):
        self._ui = ui
        self._stream = stream
        self._passthrough = False
        self._line_buf = ""

    def write(self, s: str) -> int:
        if not s:
            return 0
        if self._passthrough:
            return self._stream.write(s)
        self._line_buf += s
        while "\n" in self._line_buf:
            line, self._line_buf = self._line_buf.split("\n", 1)
            self._ui._process_orca_line(line)
        return len(s)

    def flush(self) -> None:
        if self._line_buf and not self._passthrough:
            self._ui._process_orca_line(self._line_buf)
            self._line_buf = ""
        self._stream.flush()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class ProgressUI:
    """Two-level progress: overall iterations + current phase."""

    def __init__(
        self,
        log_path: Optional[Path] = None,
        total_iterations: int = 100,
        start_iteration: int = 0,
    ):
        self.log_path = log_path
        self.total_iterations = total_iterations
        self.start_iteration = start_iteration
        self._orig_print: Callable[..., Any] = builtins.print
        self._main: Any = None
        self._phase: Any = None
        self._phase_name = ""
        self._grad_step = 0
        self._grad_total = 0
        self._sp_game = 0
        self._sp_total = 0
        self._elo_game = 0
        self._elo_total = 0
        self._postfix: dict[str, Any] = {}
        self._real_stdout: Any = sys.stdout
        self._stdout_filter: Optional[_OrcaStdoutFilter] = None

    def log(self, msg: str) -> None:
        if not self.log_path:
            return
        ts = time.strftime("%H:%M:%S")
        try:
            with open(self.log_path, "a", encoding="utf-8") as f:
                f.write(f"[{ts}] {msg}\n")
        except OSError:
            pass

    def _close_phase(self) -> None:
        if self._phase is not None:
            try:
                self._phase.close()
            except Exception:
                pass
            self._phase = None
        self._phase_name = ""

    def suspend_for_onnx(self) -> None:
        """ONNX export must not run while tqdm/print hooks are active."""
        self._close_phase()
        if self._stdout_filter is not None:
            self._stdout_filter._passthrough = True

    def resume_after_onnx(self) -> None:
        if self._stdout_filter is not None:
            self._stdout_filter._passthrough = False
        # Gradients phase starts when Orca prints "Training: N steps"

    def _start_phase(self, name: str, total: Optional[int] = None) -> None:
        self._close_phase()
        self._phase_name = name
        if tqdm is None:
            self._orig_print(f"  → {name}" + (f" ({total})" if total else ""), flush=True)
            return
        desc = f"{name:12}"
        if total and total > 0:
            self._phase = tqdm(
                total=total,
                desc=desc,
                leave=False,
                unit="step" if name == "gradients" else "game",
                file=sys.stderr,
                dynamic_ncols=True,
            )
        else:
            self._phase = tqdm(
                total=None,
                desc=desc,
                leave=False,
                file=sys.stderr,
                dynamic_ncols=True,
                bar_format="{desc}: {elapsed}",
            )

    def _ensure_main(self) -> None:
        if self._main is not None or tqdm is None:
            return
        self._main = tqdm(
            total=self.total_iterations,
            initial=self.start_iteration,
            desc="Iterations",
            unit="iter",
            file=sys.stderr,
            dynamic_ncols=True,
        )
        self._update_main_postfix()

    def _update_main_postfix(self) -> None:
        if self._main is None:
            return
        parts = []
        if "loss" in self._postfix:
            parts.append(f"loss={self._postfix['loss']:.3f}")
        if "elo" in self._postfix:
            parts.append(f"elo={self._postfix['elo']:.0f}")
        if "buffer" in self._postfix:
            parts.append(f"buf={self._postfix['buffer']}")
        if parts:
            self._main.set_postfix_str(", ".join(parts), refresh=False)

    def _advance_phase(self, n: int = 1) -> None:
        if self._phase is not None and hasattr(self._phase, "update"):
            self._phase.update(n)

    def _process_orca_line(self, line: str) -> None:
        stripped = line.strip()
        if not stripped:
            return

        # Always log milestones to file
        if any(
            k in stripped
            for k in (
                "Checkpoint saved",
                "Iteration ",
                " complete:",
                "ELO:",
                "ELO eval error",
                "Training complete",
                "TRAINING COMPLETE",
                "error:",
                "Error",
            )
        ):
            self.log(stripped)

        # Parse Orca messages → progress bars (suppress verbose stdout)
        if "ONNX export:" in stripped:
            return

        if m := re.search(r"Training:\s*(\d+)\s*steps", stripped):
            self._grad_total = int(m.group(1))
            self._grad_step = 0
            self._close_phase()
            self._start_phase("gradients", self._grad_total)
            return

        if "Training done:" in stripped or "Training skipped:" in stripped:
            if self._grad_total and self._phase:
                remaining = self._grad_total - self._grad_step
                if remaining > 0:
                    self._advance_phase(remaining)
            m_loss = re.search(r"loss=([\d.]+)", stripped)
            if m_loss:
                self._postfix["loss"] = float(m_loss.group(1))
                self._update_main_postfix()
            self._close_phase()
            return

        if "Self-play:" in stripped or "Self-play done:" in stripped:
            if "done:" in stripped:
                if self._sp_total and self._sp_game < self._sp_total:
                    self._advance_phase(self._sp_total - self._sp_game)
                self._sp_game = self._sp_total
                self._close_phase()
            else:
                self._close_phase()
                self._start_phase("self-play", self._sp_total or None)
            return

        if "Augmentation:" in stripped:
            self._close_phase()
            self._start_phase("augment", total=None)
            m_buf = re.search(r"buffer=(\d+)/", stripped)
            if m_buf:
                self._postfix["buffer"] = int(m_buf.group(1))
                self._update_main_postfix()
            return

        if "ELO evaluation" in stripped:
            self._close_phase()
            m_games = re.search(r"\((\d+)\s*games", stripped)
            self._elo_total = int(m_games.group(1)) if m_games else 25
            self._elo_game = 0
            self._start_phase("elo", self._elo_total)
            return

        if stripped.startswith("|  ELO:") or stripped.startswith("  |  ELO:"):
            m_elo = re.search(r"ELO:\s*([\d.]+)", stripped)
            if m_elo:
                self._postfix["elo"] = float(m_elo.group(1))
                self._update_main_postfix()
            if self._elo_total and self._elo_game < self._elo_total:
                self._advance_phase(self._elo_total - self._elo_game)
                self._elo_game = self._elo_total
            self._close_phase()
            return

        if "Iteration " in stripped and "complete:" in stripped:
            self._close_phase()
            if self._main is not None:
                self._main.update(1)
                self._update_main_postfix()
            return

        if "Checkpoint saved:" in stripped:
            self._start_phase("checkpoint", total=None)
            self._close_phase()
            return

        if stripped.startswith("=" * 10) or stripped.startswith("  ORCA TRAINING"):
            self._orig_print(line, file=self._real_stdout)
            return

        # Startup / config lines (not Orca per-step spam)
        if not stripped.startswith("|") and not stripped.startswith("  |"):
            if not stripped.startswith("+--"):
                self._orig_print(line, file=self._real_stdout)
            return

        # Default: suppress Orca pipeline noise

    @contextmanager
    def attached(self):
        if tqdm is None:
            self._orig_print(
                "Install tqdm for progress bars: pip install tqdm", file=sys.stderr
            )
            yield self
            return

        self._real_stdout = sys.stdout
        self._stdout_filter = _OrcaStdoutFilter(self, self._real_stdout)
        sys.stdout = self._stdout_filter
        try:
            yield self
        finally:
            sys.stdout = self._real_stdout
            self._stdout_filter = None
            self._close_phase()
            if self._main is not None:
                try:
                    self._main.close()
                except Exception:
                    pass
                self._main = None


class TqdmHexoObserver:
    """Feeds self-play game progress into ProgressUI."""

    def __init__(self, ui: ProgressUI):
        self.ui = ui
        self._stop = threading.Event()

    def on_iteration_start(self, iteration: int, total: int) -> None:
        self.ui.total_iterations = total
        self.ui.start_iteration = iteration
        self.ui._ensure_main()
        if self.ui._main is not None:
            self.ui._main.set_description(f"Iter {iteration + 1}/{total}")
        self.ui._close_phase()
        self.ui._start_phase("export", total=None)

    def on_game_complete(
        self,
        game_idx: int,
        total_games: int,
        move_history: list,
        result: float,
        num_samples: int,
        analysis_data: list = None,
        game_type: str = "selfplay",
        orca_result: float = None,
    ) -> None:
        self.ui._sp_total = total_games
        self.ui._sp_game = game_idx
        if self.ui._phase_name != "self-play":
            self.ui._close_phase()
            self.ui._start_phase("self-play", total_games)
        self.ui._advance_phase(1)
        if self.ui._phase is not None and hasattr(self.ui._phase, "set_postfix"):
            n_mv = len(move_history)
            if num_samples == 0 and n_mv < 10:
                tag = f"skip {n_mv}mv"
            elif result > 0:
                tag = f"P0 {n_mv}mv"
            elif result < 0:
                tag = f"P1 {n_mv}mv"
            else:
                tag = f"cap {n_mv}mv" if n_mv >= 190 else f"draw {n_mv}mv"
            self.ui._phase.set_postfix_str(
                f"{game_idx}/{total_games} {tag}",
                refresh=False,
            )

    def on_iteration_complete(self, metrics: dict) -> None:
        loss = metrics.get("loss", {})
        self.ui._postfix["loss"] = loss.get("total", 0)
        self.ui._postfix["elo"] = metrics.get("elo", 0)
        self.ui._postfix["buffer"] = metrics.get("buffer_size", 0)
        self.ui._update_main_postfix()
        self.ui.log(
            f"Iter {metrics.get('iteration')}: loss={loss.get('total', 0):.4f} "
            f"elo={metrics.get('elo', 0):.0f} games={metrics.get('games', 0)}"
        )

    def on_training_complete(self) -> None:
        self.ui.log("Training complete.")

    def should_stop(self) -> bool:
        return self._stop.is_set()

    def request_stop(self) -> None:
        self._stop.set()

    def reset_stop(self) -> None:
        self._stop.clear()


def _wrap_train_step(ui: ProgressUI, orig_fn: Callable) -> Callable:
    def wrapped(*args: Any, **kwargs: Any) -> dict:
        losses = orig_fn(*args, **kwargs)
        ui._grad_step += 1
        ui._advance_phase(1)
        if ui._phase is not None and hasattr(ui._phase, "set_postfix"):
            ui._phase.set_postfix_str(
                f"loss={losses['total']:.3f}", refresh=False
            )
        return losses

    return wrapped


def _wrap_elo_evaluate(ui: ProgressUI, orig_fn: Callable) -> Callable:
    """GenerationalArena.evaluate with per-game progress (no SealBot)."""

    def evaluate(self, current_net, vault, current_elo: float) -> float:
        import math

        from bot import MCTS

        current_net.eval()
        mcts_cur = MCTS(current_net, num_simulations=self.num_sims)

        total_wins = total_losses = total_draws = 0
        matchups = {}

        n_opp = 0
        n = len(vault)
        if n > 0:
            opponent_indices = self._select_opponents(n)
            n_opp = len(opponent_indices)
            for opp_idx in opponent_indices:
                opp_net = vault.get_net(opp_idx, self.device)
                mcts_opp = MCTS(opp_net, num_simulations=self.num_sims)
                opp_iter = vault.models[opp_idx][0]
                w = l = d = 0
                for g in range(self.games_per_opponent):
                    if g % 2 == 0:
                        r = self._play(mcts_cur, mcts_opp)
                    else:
                        r = -self._play(mcts_opp, mcts_cur)
                    if r > 0:
                        w += 1
                    elif r < 0:
                        l += 1
                    else:
                        d += 1
                    ui._elo_game += 1
                    ui._advance_phase(1)
                    if ui._phase and hasattr(ui._phase, "set_postfix"):
                        ui._phase.set_postfix_str(
                            f"gen_{opp_iter} {g + 1}/{self.games_per_opponent}",
                            refresh=False,
                        )
                matchups[f"gen_{opp_iter}"] = {"w": w, "l": l, "d": d}
                total_wins += w
                total_losses += l
                total_draws += d
                del opp_net, mcts_opp

        if self.baseline_games > 0:
            w_rand, l_rand = self._play_vs_baseline(mcts_cur, "random")
            matchups["vs_random"] = {"w": w_rand, "l": l_rand, "d": 0}
            total_wins += w_rand
            total_losses += l_rand
            ui._elo_game += self.baseline_games
            ui._advance_phase(self.baseline_games)

        if self.baseline_games > 0:
            w_heur, l_heur = self._play_vs_baseline(mcts_cur, "heuristic")
            matchups["vs_heuristic"] = {"w": w_heur, "l": l_heur, "d": 0}
            total_wins += w_heur
            total_losses += l_heur
            ui._elo_game += self.baseline_games
            ui._advance_phase(self.baseline_games)

        self.matchup_history.append(matchups)

        total_games = total_wins + total_losses + total_draws
        if total_games == 0:
            return current_elo

        gen_score = (total_wins + 0.5 * total_draws) / total_games
        gen_elo = current_elo + 16 * (gen_score - 0.5) * max(1, n_opp)

        if self.baseline_games > 0:
            rand_wr = w_rand / max(self.baseline_games, 1)
            heur_wr = w_heur / max(self.baseline_games, 1)
            rand_wr = max(0.05, min(0.95, rand_wr))
            heur_wr = max(0.05, min(0.95, heur_wr))
            rand_elo = 500 + 400 * math.log10(rand_wr / (1 - rand_wr))
            heur_elo = 1000 + 400 * math.log10(heur_wr / (1 - heur_wr))
            new_elo = 0.6 * gen_elo + 0.2 * rand_elo + 0.2 * heur_elo
        else:
            new_elo = gen_elo

        return new_elo

    return evaluate


def _wrap_restore_checkpoint(ui: ProgressUI, orig_fn: Callable) -> Callable:
    def restore(self, optimizer, scheduler, replay_buffer, auto_tuner):
        start = orig_fn(self, optimizer, scheduler, replay_buffer, auto_tuner)
        ui.start_iteration = start
        ui.total_iterations = self.num_iterations
        ui._ensure_main()
        ui.log(f"Resumed at iter {start}")
        return start

    return restore


def _wrap_export_onnx(ui: ProgressUI, orig_fn: Callable) -> Callable:
    def export_onnx(net: Any, path: str = "/tmp/hex_model.onnx") -> None:
        ui.suspend_for_onnx()
        try:
            return orig_fn(net, path)
        finally:
            ui.resume_after_onnx()

    return export_onnx


def install_training_ui(
    trainer: Any,
    *,
    train_steps_cap: Optional[int] = None,
    log_path: Optional[Path] = None,
) -> ProgressUI:
    """Patch trainer + orca modules for progress bars and safe ELO."""
    import orca.data as od
    import orca.train as ot

    ui = ProgressUI(
        log_path=log_path,
        total_iterations=trainer.num_iterations,
        start_iteration=0,
    )

    trainer.observer = TqdmHexoObserver(ui)

    wrapped_ts = _wrap_train_step(ui, od.train_step)
    od.train_step = wrapped_ts
    ot.train_step = wrapped_ts

    ot.GenerationalArena.evaluate = _wrap_elo_evaluate(ui, ot.GenerationalArena.evaluate)

    import bot as bot_mod

    _orig_export = bot_mod.export_onnx
    _export_wrapped = _wrap_export_onnx(ui, _orig_export)
    bot_mod.export_onnx = _export_wrapped
    ot.export_onnx = _export_wrapped

    _orig_restore = ot.OrcaTrainer._restore_checkpoint
    restore_fn = _wrap_restore_checkpoint(ui, _orig_restore)

    if train_steps_cap is not None:

        def restore_capped(self, optimizer, scheduler, replay_buffer, auto_tuner):
            start = restore_fn(self, optimizer, scheduler, replay_buffer, auto_tuner)
            auto_tuner.params["train_steps"] = train_steps_cap
            ui.log(f"CPU train_steps capped to {train_steps_cap}")
            return start

        trainer._restore_checkpoint = types.MethodType(restore_capped, trainer)
    else:
        trainer._restore_checkpoint = types.MethodType(restore_fn, trainer)

    _orig_at_init = ot.AutoTuner.__init__
    _orig_run = ot.OrcaTrainer.run

    def _at_init(at_self, dry_run: bool = False):
        _orig_at_init(at_self, dry_run)
        if train_steps_cap is not None:
            at_self.params["train_steps"] = train_steps_cap

    def _run_with_ui(self):
        ot.AutoTuner.__init__ = _at_init
        try:
            with ui.attached():
                return _orig_run(self)
        finally:
            ot.AutoTuner.__init__ = _orig_at_init

    trainer.run = types.MethodType(_run_with_ui, trainer)
    return ui
