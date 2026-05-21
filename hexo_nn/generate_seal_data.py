#!/usr/bin/env python3
"""Generate Seal vs Seal games as JSONL for supervised training (orca.sft)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import signal
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA_DIR = ROOT / "data"
DEFAULT_OUTPUT = DATA_DIR / "seal_games.jsonl"
DEFAULT_LOG = ROOT / "logs" / "seal_data.log"

_stop_requested = False


def _handle_signal(signum, _frame) -> None:
    global _stop_requested
    _stop_requested = True
    print(f"\n[{signum}] Finishing current game, then exiting…", flush=True)


def _count_completed_games(path: Path) -> int:
    if not path.exists():
        return 0
    n = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _moves_hash(moves: list[tuple[int, int]]) -> str:
    return hashlib.sha256(repr(moves).encode()).hexdigest()[:16]


@dataclass
class DiversityConfig:
    time_limit: float = 0.4
    time_jitter: float = 0.25  # per-game uniform [t*(1-j), t*(1+j)]
    noise_rate: float = 0.08  # random legal move instead of Seal
    opening_jitter: float = 0.15  # random 2nd-player stone on first 2-stone turn
    seed: Optional[int] = None


def _play_seal_game(
    seal,
    *,
    max_stones: int = 200,
    diversity: DiversityConfig,
    rng: random.Random,
):
    """Play one game on hexbot rules (8-hex locality) with Seal for both sides."""
    from hexbot import HexGame
    from hexo_nn.seal.bot import _hexbot_to_ramora

    game = HexGame()
    moves: list[tuple[int, int]] = []
    t0 = time.perf_counter()

    # Per-game search time — breaks deterministic lock-step when Seal uses time-based search
    jitter = max(0.0, min(diversity.time_jitter, 0.9))
    lo = diversity.time_limit * (1.0 - jitter)
    hi = diversity.time_limit * (1.0 + jitter)
    turn_time = rng.uniform(lo, hi)

    game.place(0, 0)
    moves.append((0, 0))
    p2_stones_placed = 0

    while not game.is_over and game.total_stones < max_stones and not _stop_requested:
        legal = game.legal_moves()
        if not legal:
            break

        # Optional opening variety: first stone of P2's first turn
        if (
            diversity.opening_jitter > 0
            and game.total_stones == 1
            and game.current_player == 1
            and p2_stones_placed == 0
            and rng.random() < diversity.opening_jitter
        ):
            q, r = rng.choice(legal)
            game.place(q, r)
            moves.append((q, r))
            p2_stones_placed += 1
            continue

        use_noise = diversity.noise_rate > 0 and rng.random() < diversity.noise_rate
        if use_noise:
            batch = [rng.choice(legal)]
        else:
            ramora = _hexbot_to_ramora(game)
            batch = seal.get_move(ramora, time_limit=turn_time)
            batch = [(q, r) for q, r in batch if (q, r) in legal]
            if not batch:
                batch = [rng.choice(legal)]

        need = game.stones_per_turn - game.stones_this_turn
        for q, r in batch[: max(1, need)]:
            if game.is_over:
                break
            if (q, r) not in game.legal_moves():
                continue
            game.place(q, r)
            moves.append((q, r))
            if game.current_player == 1 or game.total_stones <= 3:
                p2_stones_placed += 1

    elapsed = time.perf_counter() - t0
    w = game.winner
    if w is None:
        result, winner = 0.0, "draw"
    elif w == 0:
        result, winner = 1.0, "A"
    else:
        result, winner = -1.0, "B"

    return {
        "moves": moves,
        "result": result,
        "winner": winner,
        "num_moves": len(moves),
        "elapsed_s": round(elapsed, 2),
        "turn_time_s": round(turn_time, 3),
        "source": "seal_vs_seal",
    }


def _append_game(path: Path, record: dict) -> None:
    line = json.dumps(record, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def _log(msg: str, log_path: Optional[Path]) -> None:
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate SealBot vs SealBot training games (JSONL for orca.sft)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--games",
        "-n",
        type=int,
        default=0,
        help="Stop after N new unique games (0 = run until interrupted)",
    )
    parser.add_argument(
        "--time-limit",
        type=float,
        default=0.4,
        help="Base Seal search time (seconds) per turn",
    )
    parser.add_argument(
        "--time-jitter",
        type=float,
        default=0.25,
        help="Per-game time uniform spread: [t*(1-j), t*(1+j)]",
    )
    parser.add_argument(
        "--noise-rate",
        type=float,
        default=0.08,
        help="Probability of a random legal move (diversity)",
    )
    parser.add_argument(
        "--opening-jitter",
        type=float,
        default=0.15,
        help="Chance to randomize P2's first stone after 0,0",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="RNG seed for diversity (default: random)",
    )
    parser.add_argument(
        "--max-stones",
        type=int,
        default=200,
        help="Max stones per game before draw",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Append games to this JSONL file",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=DEFAULT_LOG,
        help="Progress log file",
    )
    parser.add_argument(
        "--min-moves",
        type=int,
        default=10,
        help="Discard games shorter than this",
    )
    parser.add_argument(
        "--report-every",
        type=int,
        default=10,
        help="Log aggregate stats every N unique games written",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        default=True,
        help="Continue counting from existing output file",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Truncate output file before starting",
    )
    parser.add_argument(
        "--allow-duplicates",
        action="store_true",
        help="Write duplicate move sequences (NOT recommended)",
    )
    args = parser.parse_args()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.fresh and args.output.exists():
        args.output.unlink()

    existing = _count_completed_games(args.output) if args.resume else 0
    target = (existing + args.games) if args.games > 0 else None

    from hexo_nn.seal.bot import SealBotUnavailable, SealWasmBot

    try:
        seal = SealWasmBot(time_limit=args.time_limit)
    except SealBotUnavailable as e:
        print(f"SealBot not available: {e}", file=sys.stderr)
        print(
            "Need: Node.js, botWorker-CkQj6wnM.js, sealEngine.wasm in project root.",
            file=sys.stderr,
        )
        sys.exit(1)

    rng = random.Random(args.seed)
    diversity = DiversityConfig(
        time_limit=args.time_limit,
        time_jitter=args.time_jitter,
        noise_rate=args.noise_rate,
        opening_jitter=args.opening_jitter,
        seed=args.seed,
    )

    seen_hashes: set[str] = set()
    if args.resume and args.output.exists() and not args.fresh:
        with args.output.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    g = json.loads(line)
                    seen_hashes.add(_moves_hash([tuple(m) for m in g["moves"]]))
                except (json.JSONDecodeError, KeyError):
                    pass

    _log(
        f"Seal data generation started | base_time={args.time_limit}s "
        f"jitter=±{args.time_jitter:.0%} noise={args.noise_rate:.0%} "
        f"| output={args.output} | existing={existing} unique_in_file={len(seen_hashes)}"
        + (f" | target={target}" if target else " | target=∞"),
        args.log,
    )

    written = existing
    session_ok = 0
    session_skip = 0
    session_dup = 0
    session_start = time.perf_counter()
    winners: dict[str, int] = {}

    try:
        while not _stop_requested:
            if target is not None and written >= target:
                break

            record = _play_seal_game(
                seal, max_stones=args.max_stones, diversity=diversity, rng=rng
            )
            if record is None or record["num_moves"] < args.min_moves:
                session_skip += 1
                continue

            mh = _moves_hash(record["moves"])
            if not args.allow_duplicates and mh in seen_hashes:
                session_dup += 1
                continue
            seen_hashes.add(mh)

            out = {
                "moves": [[q, r] for q, r in record["moves"]],
                "result": record["result"],
                "winner": record["winner"],
                "num_moves": record["num_moves"],
                "elapsed_s": record["elapsed_s"],
                "turn_time_s": record.get("turn_time_s"),
                "source": record["source"],
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }
            _append_game(args.output, out)
            written += 1
            session_ok += 1
            winners[record["winner"]] = winners.get(record["winner"], 0) + 1

            if session_ok % args.report_every == 0:
                elapsed_h = (time.perf_counter() - session_start) / 3600
                rate = session_ok / max(elapsed_h, 1e-9)
                _log(
                    f"unique={written} (+{session_ok} written, dup_skipped={session_dup}, "
                    f"bad={session_skip}) | ~{rate:.1f} unique games/hr | "
                    f"last: {record['num_moves']} plies, {record['elapsed_s']}s, "
                    f"winner={record['winner']}, winners={dict(winners)}",
                    args.log,
                )
    finally:
        seal.close()

    _log(
        f"Stopped. Total lines in {args.output}: {written} "
        f"(+{session_ok} unique this run, dup_skipped={session_dup}, bad={session_skip}) "
        f"| winners={dict(winners)}",
        args.log,
    )
    if session_dup > session_ok and session_ok < 5:
        print(
            "\nWARNING: Almost all games were duplicates. Use --noise-rate 0.1 "
            "--time-jitter 0.4 --time-limit 1.0 or stop and run with --fresh after updating.",
            file=sys.stderr,
        )
    print(f"\nTrain on this file:")
    print(f"  python -m orca.sft --data {args.output} --epochs 10")
    print(f"  python -m orca.sft --data {args.output} --epochs 5 --then-selfplay 50")


if __name__ == "__main__":
    main()
