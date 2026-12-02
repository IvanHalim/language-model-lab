# Architecture and extension points

The project keeps reusable numerical code separate from interfaces.

| Module | Responsibility |
|---|---|
| `tokenizers.py` | Deterministic character, UTF-8 byte, and educational BPE encoding; JSON serialization |
| `data.py` | Corpus loading, fingerprints, document splits, bounded next-token windows |
| `ngram.py` | Smoothed count model and shared metric conversion |
| `models.py` | MLP, explicit causal attention, Transformer blocks, and MiniGPT |
| `training.py` | Seeds, stochastic target sampling, AdamW training, full evaluation |
| `sampling.py` | Temperature, top-k, top-p, greedy decoding, seeded generation |
| `checkpoint.py` | JSON plus weights-only state-dictionary save/load |
| `runner.py` | One complete train/validate/save/report workflow |
| `experiments.py` | Controlled conditions, multiple seeds, reports, sampling comparison |
| `cli.py` | Command parsing and file-based workflows |
| `server.py` | Loopback-only standard-library HTTP server for the local playground |
| `assets/playground.html` | Self-contained responsive interface; no CDN assets |

Notebooks import the same implementations used by the CLI. Small manual derivations
are asserted equal to package computations instead of silently maintaining separate
model implementations. Each notebook starts with a fresh dataset split and seed.

The server loads one checkpoint at startup and performs inference serially on CPU.
It binds to `127.0.0.1`, limits request sizes and generation length, and renders user
text with DOM text nodes. It is a local teaching tool, not a multi-user production
service. Open the exact `127.0.0.1` URL printed by the CLI.

The tests cover hand-derived probability calculations, information-flow constraints,
corpus boundaries, exact tokenizer round trips, reproducibility, checkpoint logits,
CLI evaluation, and real HTTP requests. See `VALIDATION.md` for executed evidence.
