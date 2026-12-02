# Experimental methodology

## Prediction task

For every document, create `[BOS] + encode(text) + [EOS]`. Every text token and EOS
is a target exactly once at evaluation. Its input is at most C immediately
preceding tokens from the same document, left-padded with PAD. No cross-document
contexts are permitted. BOS and PAD are never targets. Unknown characters are
UNK targets only for the character tokenizer.

Training samples target positions uniformly with replacement. Both neural models
optimize one final-position target per context window. This makes the example
construction identical for MLP and GPT but is less efficient than usual all-position
GPT training. The model exposes `sequence_logits` for teaching and future extensions.
The GPT's causal mask prevents any position from attending to a later position.
Padding keys are masked; padding queries are ignored by the loss.

## Models

- **N-gram:** orders 1–3, add-alpha smoothing over the complete vocabulary,
  backoff to the longest observed context suffix, default alpha=0.1. Counts are
  fitted on training documents with document-local BOS/EOS.
- **MLP:** token embeddings, fixed-position concatenation, linear hidden layer,
  tanh, optional dropout, vocabulary projection. Padding embeddings remain zero.
- **GPT:** learned token and position embeddings, pre-norm causal multi-head
  self-attention, residual connections, a 4×-width GELU feedforward branch,
  final layer normalization, and an untied vocabulary projection.

Position indices count only non-padding input tokens and reset after truncating
long histories. The model has no KV cache. Autoregressive generation recomputes
the current cropped context, keeping the implementation inspectable.

## Splits and leakage

Shuffle whole documents once using `random.Random(split_seed)` and take 80/10/10
percent for train/validation/test. Fit character/BPE vocabulary only on training.
Reject exact duplicates before splitting. The manifest records indices, per-document
SHA-256 hashes, split seed, and a hash of the ordered document corpus.

Synthetic templates are intentionally shared across splits. This is not a
source-held-out or template-held-out evaluation. User-provided data needs its
own near-duplicate and source grouping policy. CLI checkpoint evaluation refuses
a corpus with a different fingerprint.

## Metrics

- **NLL:** total negative log probability divided by the number of targets, in nats.
- **Perplexity:** exp(NLL). Compare only with identical tokenization/protocol.
- **Bits per byte:** total NLL / (ln(2) × number of raw UTF-8 text bytes).
  Includes EOS cost in the numerator; no BOS/EOS bytes in the denominator.
  Undefined (`null`) for zero-byte corpora or unknown character targets.

Bits/byte is a tokenizer-conditioned coding-rate proxy. It is not actual compressed
file size and does not sum probabilities over alternative segmentations of the
same string. It helps compare fixed deterministic encodings, but does not eliminate
compute or context-coverage confounders. Character and byte encodings coincide on
this ASCII corpus except for vocabulary size.

Evaluation leaves the full softmax intact, including mass on reserved symbols.
Loss is summed per target, then normalized across the full dataset; short final
batches are not overweighted. No temperature or truncation is applied during
metric evaluation. Training-curve points average stochastic training batch loss
since the preceding checkpoint, while validation points evaluate the full split.

## Experiment protocol

The suite trains five configurations with 250 updates and batch size 64 for seeds
7 and 19, with one common corpus split seed (42):

| Condition | Tokenizer | Context | Width | Layers/heads | Hidden width (MLP) |
|---|---|---:|---:|---|---:|
| MLP | Character | 16 | 32 | N/A | 96 |
| GPT | Character | 16 | 32 | 1/4 | N/A |
| GPT | Character | 32 | 32 | 1/4 | N/A |
| GPT | Byte | 32 | 32 | 1/4 | N/A |
| GPT | BPE, 32 merges | 32 | 32 | 1/4 | N/A |

Optimizer: AdamW, learning rate 0.003, weight decay 0.01, gradient clipping norm 1.
Dropout is zero. Evaluate every 50 steps. The suite reports validation metrics
from the final checkpoint, not the best checkpoint, and does not evaluate test.
Two seeds give a mean and sample standard deviation, not strong inferential evidence.

The budget controls updates and batch size, not FLOPs, parameter count, training
bytes, or an exhaustive hyperparameter search. The MLP and GPT are not matched in
parameter count. Larger contexts cost more attention work; BPE changes raw context
coverage and vocabulary. Count baselines are fitted once and are deterministic.
Sampling comparisons use a single fixed character GPT checkpoint and seed.

## Checkpoints and reproducibility

Run initialization and batch sampling are seeded. CPU execution with one thread
is the reference. Bitwise reproducibility across PyTorch versions, hardware, or
CUDA backends is not guaranteed. The release includes exact environment versions
and a recorded same-environment rerun check.

`last/` is updated at each evaluation boundary. `best/` means the lowest observed
validation loss among training checkpoints (the untrained initial model is not a
candidate). Both are inference checkpoints: JSON configuration/tokenizer/metadata
plus a weights-only PyTorch state dictionary. No optimizer or RNG state is saved
for resume. Do not call a restarted run a continuation of an interrupted training run.

The demo checkpoint is trained for 2,000 steps with `configs/tiny_gpt.json` plus a
steps override. Its score is separate from the fixed-budget suite. The test split
is evaluated at the end of that demonstration run; no test-based selection is used.
