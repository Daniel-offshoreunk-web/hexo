# Training hardware profile

Recorded for this machine (do not assume GPU).

| Resource | Value |
|----------|--------|
| OS | Fedora Linux 6.19 (fc44) |
| CPU | 8 cores |
| RAM | 16 GiB |
| GPU | **None** (`torch.cuda.is_available() == False`) |
| PyTorch | 2.11.0+cu130 (CPU-only in practice) |

## Safe training defaults

- Profile: `cpu-only`
- Workers: **1** (2+ risks OOM with `standard` net + replay buffer)
- `games-per-iter`: 8–10
- `mcts-sims`: 30–40
- Network: `standard` (matches `hex_checkpoint_1.pt`)
- Always **resume** unless intentionally retraining from scratch (`--fresh`)

## OOM notes

- Do not run **two** `hexo_nn.train` processes at once.
- Do not run heavy web UI + training + Seal WASM on 16GB without monitoring.
- Replay buffer ~115MB + model ~15MB + worker copies dominated prior OOM.
