"""
Performance hooks for Hexo AlphaZero training (wraps Orca without forking hexbot).

Important: Orca/hexbot use 7×19×19 encodings and MCTS per move — not [B, 3, 15, 15].
Batched NN inference is already inside BatchedMCTS/CMCTSSearch; this module:
  - Raises MCTS leaf batch sizes (GPU + workers)
  - Uses threaded GPU self-play when CUDA is available
  - Skips per-iter ONNX export on CPU (V2 path does not need it)
  - Enables AMP on CUDA, memory cleanup each iter
  - Time-based lightweight autosaves (model weights) during long runs
"""

from __future__ import annotations

import gc
import os
import threading
import time
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional


@dataclass
class PerformanceOptions:
    """Tunable performance settings applied via monkey-patches."""

    mcts_batch_size: int = 64
    """Leaf batch size for BatchedMCTS / CMCTSSearch during self-play."""

    skip_onnx_export: bool = True
    """Skip ONNX export each iter when using C-engine V2 (saves CPU time)."""

    threaded_selfplay_cuda: bool = True
    """Use threaded BatchedMCTS self-play on CUDA (Orca default)."""

    enable_amp: bool = True
    """torch.amp autocast + GradScaler on CUDA training steps."""

    memory_cleanup_each_iter: bool = True
    """gc.collect() + empty CUDA cache after each iteration."""

    autosave_minutes: float = 15.0
    """Write hex_checkpoint_autosave.pt every N minutes (model only)."""


class _AutosaveThread:
    """Background model-only checkpoint while OrcaTrainer.run() is active."""

    def __init__(self, trainer: Any, interval_sec: float, checkpoint_dir: Path):
        self._trainer = trainer
        self._interval = interval_sec
        self._dir = checkpoint_dir
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._path = checkpoint_dir / "hex_checkpoint_autosave.pt"

    def start(self) -> None:
        if self._interval <= 0:
            return

        def _loop() -> None:
            while not self._stop.wait(timeout=60.0):
                self._maybe_save()

        self._thread = threading.Thread(target=_loop, name="hexo-autosave", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _maybe_save(self) -> None:
        t = self._trainer
        net = getattr(t, "net", None)
        if net is None:
            return
        import torch

        iteration = getattr(t, "_current_iter", 0)
        try:
            state = {
                "iteration": iteration,
                "model_state_dict": {
                    k.replace("_orig_mod.", ""): v.cpu()
                    for k, v in net.state_dict().items()
                },
                "saved_at": time.time(),
                "_hexbot_meta": {
                    "arch": getattr(t, "net_config", "standard"),
                    "iteration": iteration + 1,
                    "autosave": True,
                },
            }
            tmp = self._path.with_suffix(".pt.tmp")
            torch.save(state, tmp)
            tmp.replace(self._path)
        except Exception as exc:
            print(f"[hexo] autosave failed: {exc}", flush=True)


def iteration_memory_cleanup(device: Any) -> None:
    """Reduce 16GB RAM thrashing between iterations."""
    gc.collect()
    try:
        import torch

        if device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        pass


def apply_performance_patches(
    trainer: Any,
    opts: PerformanceOptions,
    *,
    checkpoint_dir: Path,
    log_fn: Optional[Callable[[str], None]] = None,
) -> _AutosaveThread:
    """
    Patch OrcaTrainer + workers for throughput and resilience.
    Call before install_training_ui() / trainer.run().
    """
    import orca.train as ot

    _log = log_fn or (lambda msg: print(msg, flush=True))

    # --- AMP (CUDA only; Orca already implements train_step AMP when enabled) ---
    trainer.use_mixed_precision = bool(
        opts.enable_amp and trainer.device.type == "cuda"
    )
    if trainer.device.type == "cuda":
        _log(f"AMP: {'on' if trainer.use_mixed_precision else 'off'} (CUDA)")
    else:
        trainer.use_mixed_precision = False

    trainer.mcts_batch_size = opts.mcts_batch_size

    # --- Skip ONNX export for V2 self-play (major CPU savings) ---
    if opts.skip_onnx_export:
        os.environ["HEXO_SKIP_ONNX"] = "1"
        import bot as bot_mod

        _orig_export = bot_mod.export_onnx

        def _export_maybe_skip(net: Any, path: str = "/tmp/hex_model.onnx") -> None:
            if os.environ.get("HEXO_SKIP_ONNX") == "1":
                # V2 workers use PyTorch weights, not ONNX; leave stale file if any.
                return
            return _orig_export(net, path)

        bot_mod.export_onnx = _export_maybe_skip
        ot.export_onnx = _export_maybe_skip
        _log("ONNX export: skipped each iter (V2 self-play uses PyTorch weights)")

    # --- Worker: larger MCTS inference batches ---
    mcts_bs = opts.mcts_batch_size

    def _self_play_worker_v2_batched(
        net_state_dict: dict,
        net_config: str,
        num_sims: int,
        games: int,
        positions: Optional[list] = None,
        use_alphabeta: bool = False,
        ab_depth: int = 8,
        mcts_batch_size: int = 64,
    ) -> list:
        try:
            from bot import (
                BatchedMCTS,
                create_network,
                migrate_checkpoint_5to7,
                migrate_checkpoint_filters,
                self_play_game_v2,
            )
        except ImportError as e:
            print(f"  |  FATAL: Worker import failed: {e}")
            return []

        import time as _time

        import torch as _torch

        t_load = _time.perf_counter()
        net = create_network(net_config)
        raw = {k.replace("_orig_mod.", ""): v for k, v in dict(net_state_dict).items()}
        migrated = migrate_checkpoint_5to7(raw)
        migrated = migrate_checkpoint_filters(migrated)
        net.load_state_dict(migrated, strict=False)
        net.eval()

        _dev = "cpu"
        try:
            if _torch.backends.mps.is_available():
                net = net.to("mps")
                _dev = "mps"
        except Exception:
            pass
        try:
            if _dev == "cpu" and _torch.cuda.is_available():
                net = net.to("cuda")
                _dev = "cuda"
        except Exception:
            pass
        t_load = _time.perf_counter() - t_load

        bs = min(mcts_batch_size, num_sims)
        try:
            from orca.c_mcts import CMCTSSearch

            searcher = CMCTSSearch(net, num_simulations=num_sims, batch_size=bs)
        except Exception:
            searcher = BatchedMCTS(net, num_simulations=num_sims, batch_size=bs)

        results = []
        for gi in range(games):
            entry = positions[gi] if positions and gi < len(positions) else None
            pos, hints = None, None
            if isinstance(entry, tuple) and len(entry) == 2:
                pos, hints = entry
            elif isinstance(entry, dict):
                pos = entry
            samples, move_history, analysis_data = self_play_game_v2(
                net, searcher, start_position=pos, hint_moves=hints
            )
            ser = []
            for s in samples:
                ser.append(
                    {
                        "state": s.encoded_state.numpy(),
                        "policy": s.policy_target,
                        "player": s.player,
                        "result": s.result,
                        "threat": s.threat_label,
                        "priority": s.priority,
                    }
                )
            result_val = samples[0].result if samples else 0.0
            results.append(
                (
                    ser,
                    [list(m) for m in move_history],
                    result_val,
                    len(samples),
                    analysis_data,
                )
            )
        return results

    ot._self_play_worker_v2 = _self_play_worker_v2_batched

    # --- GPU threaded self-play: configurable MCTS batch ---
    _orig_gpu_sp = ot.OrcaTrainer._run_gpu_self_play

    def _run_gpu_self_play_patched(
        self,
        current_sims: int,
        current_games: int,
        all_positions: list,
        replay_buffer: Any,
    ) -> dict:
        from concurrent.futures import ThreadPoolExecutor, as_completed
        import threading

        from orca.data import self_play_game_v2
        from orca.search import BatchedMCTS

        bs = min(getattr(self, "mcts_batch_size", 64), current_sims)
        self.net.eval()
        mcts = BatchedMCTS(self.net, num_simulations=current_sims, batch_size=bs)

        total_samples = 0
        total_moves = 0
        wins = [0, 0, 0]
        game_idx = 0
        collected_samples = []
        results_lock = threading.Lock()

        def _play_one_game(game_num: int):
            import contextlib
            import io

            entry = all_positions[game_num] if game_num < len(all_positions) else None
            pos, hints = None, None
            if isinstance(entry, tuple) and len(entry) == 2:
                pos, hints = entry
            elif isinstance(entry, dict):
                pos = entry
            with contextlib.redirect_stdout(io.StringIO()):
                samples, moves, *rest = self_play_game_v2(
                    self.net, mcts, start_position=pos, hint_moves=hints
                )
            result_val = samples[0].result if samples else 0.0
            return samples, moves, result_val, rest[0] if rest else None

        with ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            futures = {pool.submit(_play_one_game, i): i for i in range(current_games)}
            for future in as_completed(futures):
                if self.observer.should_stop():
                    break
                try:
                    samples, moves, result_val, ana_data = future.result()
                except Exception as e:
                    self._log_worker_error("gpu_selfplay", e, self._current_iter)
                    continue
                with results_lock:
                    for s in samples:
                        replay_buffer.push(s)
                        collected_samples.append(s)
                    total_samples += len(samples)
                    total_moves += len(moves)
                    if result_val > 0:
                        wins[0] += 1
                    elif result_val < 0:
                        wins[1] += 1
                    else:
                        wins[2] += 1
                    game_idx += 1
                    self.observer.on_game_complete(
                        game_idx,
                        current_games,
                        [list(m) for m in moves],
                        result_val,
                        len(samples),
                        analysis_data=ana_data,
                    )

        return {
            "game_idx": game_idx,
            "total_samples": total_samples,
            "total_moves": total_moves,
            "wins": wins,
            "collected_samples": collected_samples,
        }

    ot.OrcaTrainer._run_gpu_self_play = _run_gpu_self_play_patched

    # --- Per-iteration memory cleanup + autosave lifecycle ---
    _orig_run = ot.OrcaTrainer.run
    autosave = _AutosaveThread(trainer, opts.autosave_minutes * 60.0, checkpoint_dir)

    def _run_with_perf(self) -> None:
        autosave.start()
        try:
            return _orig_run(self)
        finally:
            autosave.stop()
            iteration_memory_cleanup(self.device)

    trainer.run = types.MethodType(_run_with_perf, trainer)

    # Hook observer iteration end for memory cleanup
    _orig_on_iter_complete = None
    observer = trainer.observer

    if hasattr(observer, "on_iteration_complete"):
        _orig_on_iter_complete = observer.on_iteration_complete

        def _on_iter_complete_with_cleanup(self, metrics: dict) -> None:
            _orig_on_iter_complete(metrics)
            if opts.memory_cleanup_each_iter:
                iteration_memory_cleanup(trainer.device)

        observer.on_iteration_complete = types.MethodType(
            _on_iter_complete_with_cleanup, observer
        )

    _log(f"Perf: mcts_batch={mcts_bs}, autosave={opts.autosave_minutes:.0f}m")
    return autosave
