"""Copy an SFT (or other) weight file into hex_checkpoint_N.pt for OrcaTrainer resume."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch


def seed_from_weights(
    source: str | Path,
    dest: str | Path,
    *,
    iteration: int = 0,
    arch: str = "standard",
    elo: float = 1000.0,
) -> Path:
    """Write a minimal hex_checkpoint usable by OrcaTrainer --resume."""
    source = Path(source)
    dest = Path(dest)
    ckpt = torch.load(source, map_location="cpu", weights_only=False)
    sd = ckpt.get("model_state_dict", ckpt)

    try:
        from bot import _make_checkpoint_meta
    except ImportError:
        _make_checkpoint_meta = None

    meta = {}
    if _make_checkpoint_meta is not None:
        meta = _make_checkpoint_meta(arch=arch, iteration=iteration + 1, elo=elo)

    out = {
        "iteration": iteration,
        "model_state_dict": sd,
        "metrics": {
            "iterations": [],
            "elo_history": [],
            "current_elo": elo,
            "total_games": 0,
        },
        "_hexbot_meta": meta,
    }
    dest.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, dest)
    return dest


def main() -> None:
    p = argparse.ArgumentParser(description="Seed hex_checkpoint from SFT or .pt weights")
    p.add_argument("--source", required=True, help="sft_checkpoint.pt or similar")
    p.add_argument("--dest", required=True, help="e.g. checkpoints/hex_checkpoint_2.pt")
    p.add_argument("--iteration", type=int, default=0, help="iteration index in checkpoint")
    p.add_argument("--arch", default="standard", help="network config name for metadata")
    args = p.parse_args()
    path = seed_from_weights(
        args.source, args.dest, iteration=args.iteration, arch=args.arch
    )
    print(f"Wrote {path.resolve()}")


if __name__ == "__main__":
    main()
