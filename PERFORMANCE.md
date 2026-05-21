# Training performance (Hexo NN)

This project wraps **Orca/hexbot** AlphaZero training. Some common “GPU batch env” prompts do not map 1:1 to this codebase.

## Board tensor shape

| Prompt assumption | Actual stack |
|-------------------|--------------|
| `[B, 3, 15, 15]` | **`[B, 7, 19, 19]`** (`NUM_CHANNELS`, `BOARD_SIZE`) |

Changing to 3×15×15 would require a new encoder, network stem, C engine bindings, and checkpoint migration — not a small refactor.

## Where time goes (CPU)

Self-play cost ≈ `games × moves × MCTS_sims × (tree + encode + batched NN)`.

NN inference is **already batched inside each search** via `BatchedMCTS` / `CMCTSSearch` (`forward_pv` on stacked leaf states). The bottleneck is usually **simulation count** and **process-based workers**, not a missing GPU batch dimension.

## What `hexo_nn/performance.py` does

| Feature | Implementation |
|---------|----------------|
| Larger MCTS batches | `CMCTSSearch` / `BatchedMCTS` with `--mcts-batch-size` (default 64 CPU, 128 CUDA) |
| CUDA self-play | Orca threaded path + higher `batch_size` in `_run_gpu_self_play` |
| Skip ONNX export | Default on CPU V2 (`HEXO_SKIP_ONNX=1`) — saves ~3–5 s/iter |
| AMP | `use_mixed_precision` on CUDA (`torch.amp` in Orca `train_step`) |
| Memory cleanup | `gc.collect()` + `torch.cuda.empty_cache()` after each iteration |
| Autosave | `hex_checkpoint_autosave.pt` every `--autosave-minutes` (default 15) |
| Full checkpoint | Still every iteration via Orca (`hex_checkpoint_N.pt` + `replay_buffer.pkl`) |

## CLI flags

```bash
./scripts/train.sh --resume --no-seal
./scripts/train.sh --mcts-batch-size 96 --autosave-minutes 10
./scripts/train.sh --export-onnx-each-iter   # re-enable slow ONNX export
./scripts/train.sh --gpu --no-amp            # CUDA without FP16
```

## Preserved training logic

- Self-play + replay buffer + gradient updates (AlphaZero)
- Optional SFT bootstrap (`--bootstrap`, `--bootstrap-seal`)
- Threat-aware training on GPU profiles
- Curriculum / ELO (ELO SealBot eval disabled in `training_progress.py`)

## Not implemented (would be a new project)

- True **multi-game vectorized environment** (one tensor step for B unrelated games)
- Replacing MCTS with a single GPU rollout without search

For serious speedups on your hardware: **CUDA instance**, `--profile colab-t4`, lower `--mcts-sims` / `--games-per-iter`, or `--fast` net config.
