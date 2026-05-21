#!/usr/bin/env python3
"""Download human games from hexo.did.science for supervised pre-training."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scrape games from hexo.did.science into data/games.jsonl"
    )
    parser.add_argument(
        "--games", "-n", type=int, default=1000, help="Number of games to download"
    )
    parser.add_argument("--min-elo", type=int, default=1000, help="Minimum player ELO")
    parser.add_argument("--min-moves", type=int, default=10, help="Minimum game length")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSONL path (default: data/games.jsonl)",
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    output = Path(args.output) if args.output else DATA_DIR / "games.jsonl"

    cmd = [
        sys.executable,
        "-m",
        "orca.scrape",
        "--output",
        str(output),
        "--games",
        str(args.games),
        "--min-elo",
        str(args.min_elo),
        "--min-moves",
        str(args.min_moves),
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"\nSaved games to {output}")
    print("Train with human games first:")
    print(f"  python -m orca.sft --data {output} --then-selfplay 50")
    print("Or bootstrap + self-play in one step:")
    print("  python -m hexo_nn.train --bootstrap --iterations 100")


if __name__ == "__main__":
    main()
