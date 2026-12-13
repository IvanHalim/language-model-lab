# Reading the implementation

| Question | Start here | Inspect |
|---|---|---|
| How does text become IDs? | `tokenizers.py` | Unicode code points, bytes, deterministic BPE pair counts and reversible pieces |
| What is a training example? | `data.py` | Raw spans, group-aware splits, maximal windows and shifted block labels |
| Where does probability come from? | `ngram.py`, `models.py` | Smoothed suffix backoff, embedding MLP, explicit Q/K/V projection, mask, scaled scores, pre-norm residual updates |
| Which logits see loss? | `training.py` | Final or many-target cross-entropy, sampled locations, token-weighted intervals and validation |
| What is saved at an update? | `checkpoint.py`, `runner.py` | Atomic snapshot, RNG restoration, state validation, best/last inference exports |
| What changes at inference? | `sampling.py`, `diagnostics.py` | Cropped contexts, logits, filtering, paired position IDs and block alignment |
| Where are the comparisons? | `experiments.py`, `scripts/run_study.py`, `scripts/study_demo_training.py` | Historical reference, budgeted studies and checkpoint-scale ablations |
| How does the playground work? | `cli.py`, `server.py`, `assets/playground.html` | Local seedable inference, visible context and last-layer attention weights |

All module paths in the table are relative to `src/language_model_lab/` except `scripts/`. Notebooks use these implementations and reconstruct selected computations explicitly. The Transformer uses PyTorch tensor products, masking, softmax, LayerNorm, GELU and autodiff. Each attention and feedforward residual branch is visible in the block's forward method.

Generation calls the ordinary full-context forward pass for every new token. This keeps cropped-window and position semantics inspectable. The server serves packaged HTML and handles loopback requests serially on CPU. It exposes raw model probabilities separately from the filtered sampling distribution. Attention cells are weights on value vectors in a particular head. Other heads and the residual stream contribute to the output.
