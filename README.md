# Hexo NN — Neural Network for Infinite Hexagonal Tic-Tac-Toe

AlphaZero-style bot for [HeXO](https://hexo.did.science/) (infinite hexagonal Connect-6): place two stones per turn on an infinite hex grid and connect **six in a row** on any axis to win.

Built on the [hexbot](https://github.com/Saiki77/hexbot-building-framework) framework (fast C engine, MCTS, residual CNN). You can bootstrap training from games scraped off the live site and the community **Orca** reference bot.

## Game rules (short)

| Turn | Player | Moves |
|------|--------|-------|
| Opening | P1 | 1 stone at center `(0, 0)` |
| Turn 2 | P2 | 2 stones |
| All later | Both | 2 stones per turn |

- Board is **infinite**; new stones must be within **8 hexes** of existing stones.
- **Six connected** stones on any of the three hex axes wins immediately.

Full rules: [hexo.did.science/rules](https://hexo.did.science/rules)

## Setup

```bash
cd /path/to/hexo
./scripts/setup.sh
# or: pip install -r requirements.txt
```

## Shell scripts

| Script | Purpose |
|--------|---------|
| `./scripts/setup.sh` | Install dependencies |
| `./scripts/run.sh` | Web UI at http://127.0.0.1:8765 |
| `./scripts/train.sh` | AlphaZero training (threat-aware by default) |
| `./scripts/play.sh` | Terminal demo / arena |
| `./scripts/eval.sh` | Benchmark vs reference bots |

```bash
./scripts/train.sh --fast          # quick experiments
./scripts/train.sh --gpu --fresh   # CUDA, new run
./scripts/run.sh --no-train        # UI only
ITERS=200 ./scripts/train.sh
```

## Threats & situational evaluation

HeXO is won by building **lines toward six**. The bot can reason about **threats** (4–5 in a row), **forks** (3+ winning cells at once), and **forced blocks** before calling MCTS:

```python
from hexgame import HexGame
from hexo_nn import HexoBot, analyze_position

game = HexGame()
game.place(0, 0)
game.place(1, 0)
game.place(1, -1)

bot = HexoBot(use_tactics=True, threat_depth=6)
print(bot.analyze(game)["summary"])
move = bot.best_move(game)
```

CLI: `python -m hexo_nn.analyze --moves "0,0,1,0,1,-1"`

In the web UI, enable **Threats & situational eval** to highlight:
- **Gold** — your winning cells  
- **Red** — opponent must-block cells  
- **Green / pink** — extension threats  

Training uses threat-aware settings by default (`--threat-aware`: NN threat head blend, blocking-priority samples, alpha-beta hybrid in MCTS). Disable with `--no-threat-aware`.

**Parallel training threads** (self-play workers): set `WORKERS=4 ./scripts/train.sh` or `--workers 4`.

### Does `train.sh` use evolution?

**No — not genetic evolution.** Training is **AlphaZero-style**:

1. **Self-play** — the network plays against itself (MCTS + current weights).
2. **Replay buffer** — positions and MCTS policies are stored.
3. **Gradient updates** — the net learns to match those policies and win/loss values.
4. **Checkpoint selection** — each iteration saves `hex_checkpoint_N.pt`. The trainer tracks an approximate **ELO** by playing newer nets vs older ones in a **model vault**, plus baselines (random, heuristic). That is *generational comparison*, not a population of mutated genomes.

There is no crossover, mutation, or fitness-proportional breeding of weight vectors. Strength comes from self-play + learning. More iterations and higher `--mcts-sims` usually beat “picking the best checkpoint” alone — though keeping the highest-ELO checkpoint is still useful.

### Punish-test: weak opponents

Test whether the bot **exploits bad play**:

| Opponent | Behavior |
|----------|----------|
| `semi-random` | ~35% pure random moves, else top heuristic picks |
| `sloppy` | Often plays from the **weak half** of heuristic-ranked moves |
| `blunder` | Plays OK, then **one intentional worst move** around stone 8 |

```bash
./scripts/punish-test.sh
./scripts/punish-test.sh --opponent sloppy --games 30
./scripts/play.sh --opponent semi-random --blunder-rate 0.4 --games 10

python -m hexo_nn.punish_test --opponent blunder --blunder-at 6 --games 20
```

`punish_test` reports win rate and (for `blunder`) how often the NN evaluation jumps after the mistake.

Requires a C compiler (`gcc`/`clang`) — hexbot compiles its engine on first import.

### SealBot training (official WASM engine)

If you have `botWorker-CkQj6wnM.js` and `sealEngine.wasm` in the project root (compile with `wat2wasm sealEngine.wat -o sealEngine.wasm`), training mixes **90% games vs SealBot** by default. Requires [Node.js](https://nodejs.org/) 18+.

```bash
./scripts/train.sh              # Seal on when files + node are present
./scripts/train.sh --no-seal    # pure self-play only
python -m hexo_nn.play --opponent seal --games 4
```

**Seal vs Seal training data** (overnight JSONL for `orca.sft`):

```bash
mkdir -p logs data
nohup ./scripts/generate_seal_data.sh >> logs/seal_data.nohup.log 2>&1 &
echo $! > logs/seal_data.pid
tail -f logs/seal_data.log

# Then supervised pre-train:
python -m orca.sft --data data/seal_games.jsonl --epochs 10 --then-selfplay 50
```

## Web interface (all pages, one port)

```bash
./scripts/host.sh
# Open http://127.0.0.1:8765
```

| URL | Page |
|-----|------|
| `/play` | Play vs HexoBot or **watch** Hexo vs semi-random / sloppy / blunder / Orca |
| `/train` | Start/stop AlphaZero training, live log |
| `/evaluate` | Batch win rates vs weak strategies |
| `/punish` | Punish-test (exploit bad play) |
| `/benchmark` | **HexoBot vs Orca** — separate MCTS budgets (fast Hexo / longer Orca) |
| `/about` | Strategies & tactics docs |
| `/sitemap.xml` | Sitemap |

```bash
PORT=9000 ./scripts/host.sh
./scripts/host.sh --train    # also start background training
```

## Quick play (CLI, pretrained Orca)

Before you train anything, play with the bundled Orca checkpoint:

```bash
python -m hexo_nn.play --opponent heuristic --games 10
```

## Train your own network

### 1. Self-play only (AlphaZero)

```bash
python -m hexo_nn.train --iterations 100 --config standard --mcts-sims 100
```

Checkpoints are saved under `checkpoints/hex_checkpoint_*.pt`.

**Profiles** (auto-tune batch size / workers):

```bash
python -m hexo_nn.train --profile cuda-single --iterations 200
python -m hexo_nn.train --profile cpu-only --iterations 50 --mcts-sims 50
```

### 2. Bootstrap from online games (recommended)

Download strong human games from [hexo.did.science](https://hexo.did.science/):

```bash
python -m hexo_nn.bootstrap --games 2000 --min-elo 1200
```

Then supervised fine-tuning + self-play:

```bash
python -m orca.sft --data data/games.jsonl --then-selfplay 50
python -m hexo_nn.train --iterations 100 --resume
```

Or in one step:

```bash
python -m hexo_nn.train --bootstrap --iterations 100
```

### Architectures

| `--config` | Params | Notes |
|------------|--------|-------|
| `fast` | ~656K | Quick experiments |
| `standard` | ~3.9M | Default, good balance |
| `large` | ~14.5M | Strongest CNN, slower |
| `orca-transformer` | ~4.4M | CNN + attention |

## Evaluate

```bash
python -m hexo_nn.evaluate --games 20 --sims 200
```

## Use in code

```python
from hexbot import HexGame
from hexo_nn import HexoBot

game = HexGame()  # P1 center stone already placed
bot = HexoBot(sims=400)  # loads latest checkpoint, else Orca

while not game.is_over:
    q, r = bot.best_move(game)
    game.place(q, r)
```

## Project layout

```
hexo/
├── hexo_nn/
│   ├── bot.py        # HexoBot (MCTS + CNN + tactics)
│   ├── train.py      # AlphaZero training wrapper
│   ├── play.py       # Demo / arena play
│   ├── evaluate.py   # Benchmark vs Orca / heuristic
│   └── bootstrap.py  # Scrape games from hexo.did.science
├── checkpoints/      # Training outputs (gitignored)
├── data/               # Scraped games JSONL (gitignored)
└── requirements.txt
```

## References

- [HeXO — infinite hexagonal tic-tac-toe](https://hexo.did.science/)
- [hexbot / Orca framework](https://github.com/Saiki77/hexbot-building-framework)
- [Official web client](https://github.com/WolverinDEV/infhex-tic-tac-toe)

## License

MIT — game engine and training stack via hexbot (MIT).
