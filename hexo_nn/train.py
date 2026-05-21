#!/usr/bin/env python3
"""Train HexoBot via AlphaZero self-play (wraps orca.train / OrcaTrainer)."""

from __future__ import annotations

import argparse
import os
import sys
import types
from pathlib import Path

from hexo_nn.runtime_paths import setup_runtime

# Project root for imports (source tree); data/checkpoints resolved in main().
_LOCAL_ROOT = Path(__file__).resolve().parents[1]
if str(_LOCAL_ROOT) not in sys.path:
    sys.path.insert(0, str(_LOCAL_ROOT))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a neural network for infinite hexagonal tic-tac-toe",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--iterations", "-n", type=int, default=100, help="Training iterations"
    )
    parser.add_argument(
        "--games-per-iter", type=int, default=30, help="Self-play games per iteration"
    )
    parser.add_argument(
        "--train-steps", type=int, default=200, help="Gradient steps per iteration"
    )
    parser.add_argument(
        "--mcts-sims", type=int, default=100, help="MCTS simulations per move"
    )
    parser.add_argument(
        "--config",
        choices=["fast", "standard", "large", "hybrid", "orca-transformer"],
        default="standard",
        help="Neural network architecture",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Parallel self-play workers"
    )
    parser.add_argument(
        "--fresh", action="store_true", help="Ignore existing checkpoints"
    )
    parser.add_argument(
        "--resume", action="store_true", default=True, help="Resume from latest checkpoint"
    )
    parser.add_argument(
        "--profile",
        choices=["mps-laptop", "cuda-single", "cuda-multi", "cpu-only", "colab-t4"],
        help="Hardware profile (overrides unset flags)",
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Run SFT on scraped games before self-play (needs data/games.jsonl)",
    )
    parser.add_argument(
        "--bootstrap-seal",
        action="store_true",
        help="SFT on data/seal_games.jsonl, seed hex_checkpoint, then self-play",
    )
    parser.add_argument(
        "--sft-epochs",
        type=int,
        default=5,
        help="Epochs for --bootstrap-seal SFT phase",
    )
    parser.add_argument(
        "--sft-config",
        choices=["fast", "standard", "large", "hybrid", "orca-transformer"],
        default=None,
        help="Net config for --bootstrap-seal (default: same as --config)",
    )
    parser.add_argument(
        "--threat-aware",
        action="store_true",
        default=True,
        help="Train with threat head blending and blocking-priority samples (default: on)",
    )
    parser.add_argument(
        "--no-threat-aware",
        action="store_false",
        dest="threat_aware",
        help="Disable threat-aware training tweaks",
    )
    parser.add_argument(
        "--seal",
        action="store_true",
        default=True,
        help="Train vs SealBot WASM when available (default: on)",
    )
    parser.add_argument(
        "--no-seal",
        action="store_false",
        dest="seal",
        help="Self-play only (disable SealBot games)",
    )
    parser.add_argument(
        "--mcts-batch-size",
        type=int,
        default=None,
        help="MCTS leaf inference batch size during self-play (default: 64 CPU, 128 CUDA)",
    )
    parser.add_argument(
        "--autosave-minutes",
        type=float,
        default=None,
        help="Autosave model-only hex_checkpoint_autosave.pt every N min (default: 60 Colab, 15 local)",
    )
    parser.add_argument(
        "--no-autosave",
        action="store_true",
        help="Disable time-based autosave",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=None,
        help="Save hex_checkpoint_N.pt every N iterations (default: 5 Colab, 1 elsewhere)",
    )
    parser.add_argument(
        "--buffer-every",
        type=int,
        default=None,
        help="Write replay_buffer.pkl every N checkpoint saves (default: 2 on Colab)",
    )
    parser.add_argument(
        "--kaggle-dataset",
        type=str,
        default=None,
        help="Private Kaggle dataset slug (user/name). Env: HEXO_KAGGLE_DATASET",
    )
    parser.add_argument(
        "--no-kaggle-sync",
        action="store_true",
        help="Disable Colab→Kaggle dataset upload after checkpoint saves",
    )
    parser.add_argument(
        "--export-onnx-each-iter",
        action="store_true",
        help="Export ONNX every iteration (slow on CPU; not needed for V2 self-play)",
    )
    parser.add_argument(
        "--no-amp",
        action="store_true",
        help="Disable CUDA automatic mixed precision",
    )
    args = parser.parse_args()

    # Cloud-ready paths: Colab → Drive; local → ./data/ and ./checkpoints/
    paths = setup_runtime()
    root = paths.root
    data_dir = paths.data_dir
    checkpoint_dir = paths.checkpoint_dir

    if paths.is_colab and args.profile is None:
        args.profile = "colab-t4"
    if paths.is_kaggle and args.profile is None:
        args.profile = "colab-t4"

    os.chdir(checkpoint_dir)

    from hexo_nn.kaggle_bridge import (
        CloudCheckpointOptions,
        apply_cloud_checkpoint_bridge,
        dataset_slug,
        init_kaggle_credentials,
        is_colab_gpu,
    )

    init_kaggle_credentials(required=False)

    ckpt_every = args.checkpoint_every
    if ckpt_every is None:
        ckpt_every = 5 if (paths.is_colab or paths.is_kaggle) else 1
    buffer_every = args.buffer_every
    if buffer_every is None:
        buffer_every = 2 if paths.is_colab else 1
    kaggle_ds = args.kaggle_dataset or dataset_slug()
    enable_kaggle_sync = not args.no_kaggle_sync and (paths.is_colab or is_colab_gpu())

    import orca.config as orca_cfg
    import orca.train as orca_train

    from hexo_nn.performance import PerformanceOptions, apply_performance_patches
    from hexo_nn.training_progress import apply_orca_safety_patches, install_training_ui

    apply_orca_safety_patches(orca_cfg)

    if args.threat_aware and args.profile != "cpu-only":
        orca_cfg.THREAT_POLICY_BLEND = 0.5
        orca_cfg.BLOCKING_PRIORITY_BOOST = 5.0
        orca_cfg.USE_AB_HYBRID = True
        print("Threat-aware training: policy blend + blocking priority + AB hybrid")
    elif args.threat_aware and args.profile == "cpu-only":
        print("Threat-aware disabled on cpu-only (use GPU profile to enable)")

    # SealBot via botWorker + sealEngine.wasm (see hexo_nn/seal/)
    import shutil

    use_seal = args.seal and shutil.which("node") and (
        (root / "sealEngine.wasm").is_file()
        and (root / "botWorker-CkQj6wnM.js").is_file()
    )
    if args.seal and not use_seal:
        print(
            "SealBot disabled: need Node.js, sealEngine.wasm, and botWorker-CkQj6wnM.js"
        )

    if use_seal:
        orca_cfg.RAMORA_GAME_FRACTION = 0.9
        print(
            f"SealBot training enabled: {orca_cfg.RAMORA_GAME_FRACTION:.0%} games vs Seal, "
            f"{orca_cfg.RAMORA_TIME_LIMIT}s/move"
        )
    else:
        orca_cfg.RAMORA_GAME_FRACTION = 0.0

        def _noop_ramora_batch(
            self, n_games, current_sims, replay_buffer, collected_samples
        ):
            return {"wins": 0, "losses": 0, "draws": 0, "samples": 0}

        orca_train.OrcaTrainer._play_vs_ramora_batch = _noop_ramora_batch

    if args.bootstrap:
        games_path = data_dir / "games.jsonl"
        if not games_path.exists():
            print(f"Missing {games_path}. Run: python -m hexo_nn.bootstrap")
            sys.exit(1)
        print(f"Supervised fine-tuning from {games_path}...")
        from orca.sft import main as sft_main

        sys.argv = [
            "sft",
            "--data",
            str(games_path),
            "--then-selfplay",
            str(min(args.iterations, 50)),
        ]
        sft_main()
        if args.iterations <= 50:
            return

    if args.bootstrap_seal:
        seal_path = data_dir / "seal_games.jsonl"
        if not seal_path.exists():
            print(f"Missing {seal_path}. Run: ./scripts/generate_seal_data.sh")
            sys.exit(1)
        sft_cfg = args.sft_config or args.config
        sft_out = checkpoint_dir / "sft_seal.pt"
        resume_ckpt = None
        if not args.fresh:
            latest = max(
                checkpoint_dir.glob("hex_checkpoint_*.pt"),
                key=lambda p: p.stat().st_mtime,
                default=None,
            )
            if latest:
                resume_ckpt = str(latest)
        print(f"Seal SFT: {seal_path} ({sum(1 for _ in open(seal_path))} games)")
        from orca.sft import sft_train

        sft_train(
            str(seal_path),
            epochs=args.sft_epochs,
            batch_size=128 if sft_cfg == "fast" else 64,
            net_config=sft_cfg,
            checkpoint_path=resume_ckpt,
            augment=False,
            save_path=str(sft_out),
        )
        from hexo_nn.seed_checkpoint import seed_from_weights

        next_idx = 1
        for p in checkpoint_dir.glob("hex_checkpoint_*.pt"):
            try:
                next_idx = max(next_idx, int(p.stem.split("_")[-1]) + 1)
            except ValueError:
                pass
        seed_path = checkpoint_dir / f"hex_checkpoint_{next_idx}.pt"
        seed_from_weights(sft_out, seed_path, iteration=next_idx - 1, arch=sft_cfg)
        print(f"Seeded {seed_path} — starting self-play")
        args.config = sft_cfg
        args.fresh = False
        args.resume = True

    from orca.config import get_profile
    from orca.train import OrcaTrainer

    profile_kwargs: dict = {}
    if args.profile:
        profile_kwargs = get_profile(args.profile)
        # CLI flags win over profile defaults (cpu-only profile sets sims=50, games=10)
        if args.profile == "cpu-only":
            profile_kwargs["mcts_sims"] = args.mcts_sims
            profile_kwargs["games_per_iter"] = args.games_per_iter
            if args.workers:
                profile_kwargs["workers"] = args.workers
        print(f"Profile {args.profile}: {profile_kwargs}")

    # Orca imports BATCH_SIZE=512 at module load; on CPU that makes each iter
    # look "stuck" (200 steps × huge batch). Apply profile batch to all consumers.
    # 32 on CPU reduces swap thrashing on 16GB machines (standard net + 10k buffer)
    train_batch = profile_kwargs.get("batch_size") or 64
    if args.profile == "cpu-only":
        train_batch = min(train_batch, 32)
    orca_cfg.BATCH_SIZE = train_batch
    import bot as _bot_mod
    import orca.data as _orca_data

    _bot_mod.BATCH_SIZE = train_batch
    _orca_data.BATCH_SIZE = train_batch
    orca_train.BATCH_SIZE = train_batch
    print(f"Training batch size: {train_batch} (CPU needs 32–64, not 512)")

    # On CPU, auto_tuner restores train_steps=200 from checkpoint and hides progress
    # for many minutes; keep CLI/profile steps instead.
    use_auto_tuner = args.profile != "cpu-only"

    mcts_batch = args.mcts_batch_size
    if mcts_batch is None:
        mcts_batch = 128 if args.profile in ("cuda-single", "cuda-multi", "colab-t4") else 64

    trainer = OrcaTrainer(
        iterations=args.iterations,
        games_per_iter=profile_kwargs.get("games_per_iter", args.games_per_iter),
        train_steps=args.train_steps,
        resume=not args.fresh and args.resume,
        net_config=args.config,
        num_workers=profile_kwargs.get("workers", args.workers),
        mcts_sims=profile_kwargs.get("mcts_sims", args.mcts_sims),
        mcts_batch_size=mcts_batch,
        batch_size=profile_kwargs.get("batch_size"),
        use_curriculum=True,
        use_auto_tuner=use_auto_tuner,
        use_mixed_precision=not args.no_amp,
    )

    # cpu-only profile forces 2 workers; override for stability on small machines
    if args.workers:
        trainer.num_workers = args.workers

    if args.no_autosave:
        autosave_min = 0.0
    elif args.autosave_minutes is not None:
        autosave_min = args.autosave_minutes
    elif paths.is_colab:
        autosave_min = 60.0
    else:
        autosave_min = 15.0

    perf_opts = PerformanceOptions(
        mcts_batch_size=mcts_batch,
        skip_onnx_export=not args.export_onnx_each_iter,
        enable_amp=not args.no_amp,
        autosave_minutes=autosave_min,
    )
    apply_performance_patches(
        trainer,
        perf_opts,
        checkpoint_dir=checkpoint_dir,
        log_fn=lambda m: print(m, flush=True),
    )

    train_steps_cap = args.train_steps if args.profile == "cpu-only" else None
    log_path = checkpoint_dir / "training.log"
    install_training_ui(
        trainer,
        train_steps_cap=train_steps_cap,
        log_path=log_path,
    )

    apply_cloud_checkpoint_bridge(
        trainer,
        checkpoint_dir=checkpoint_dir,
        is_colab=paths.is_colab,
        opts=CloudCheckpointOptions(
            kaggle_dataset=kaggle_ds,
            enable_kaggle_sync=enable_kaggle_sync,
            checkpoint_every=ckpt_every,
            buffer_every=buffer_every,
            sync_on_save=True,
        ),
    )

    if paths.is_colab:
        from hexo_nn.runtime_paths import ColabHeartbeat

        heartbeat = ColabHeartbeat()
        observer = trainer.observer
        _orig_complete = observer.on_iteration_complete

        def _on_iteration_complete(self, metrics: dict) -> None:
            _orig_complete(metrics)
            heartbeat.on_iteration_complete(metrics)

        observer.on_iteration_complete = types.MethodType(
            _on_iteration_complete, observer
        )
    if args.profile == "cpu-only":
        print(
            f"CPU: {args.train_steps} grad steps/iter, progress bars on stderr, "
            f"milestones → {log_path.name}",
            flush=True,
        )
    else:
        print(f"Progress bars on stderr, milestones → {log_path.name}", flush=True)

    print(f"Checkpoints → {checkpoint_dir.resolve()}")
    trainer.run()
    print("Done. Play with: python -m hexo_nn.play")


if __name__ == "__main__":
    main()
