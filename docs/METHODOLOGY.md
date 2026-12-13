# Prediction, supervision and measurement

## The unit of evaluation

Encode each document separately as `[BOS, t1, …, tN, EOS]`. There are N+1 targets. For target j, give the model the immediately preceding min(j,C) tokens from that document. Left-pad short windows, give BOS zero byte length, and score only the last logit. Consecutive windows overlap as inputs. Their scored targets are distinct. A minibatch boundary never resets an evaluation history. The MLP and all GPT training modes share this protocol. No decoding filters affect the likelihood.

Every valid GPT token receives a learned position starting at zero in its **current** window. Left padding does not increment position. After cropping a long prompt, counting restarts at zero. All experiments and generation use that rule. The explicit position override in the diagnostic changes only the vector selected from the absolute position table.

## Three ways to spend an update

| Training configuration | Unit drawn uniformly with replacement | Loss positions |
|---|---|---|
| `mode=final` | A document-local target from the entire training partition | Last logit of its maximal window |
| `mode=final, vary_context=true` | Same target distribution, independently draw a cap K uniformly from 1 through C | Last logit with min(K, available history) tokens |
| `mode=sequence` | A row from the configured sequence layout | Every nonpadding label in the row |

For C=3, the document `abcd` has fixed blocks with input/target pairs `[BOS,a,b] / [a,b,c]` and `[c,d,PAD] / [d,EOS,IGNORE]`. The next document begins a fresh row. A block in the middle starts with its preceding real token. It receives no invented BOS. Each attention head scales its dot products by the square root of its head dimension and masks future keys and PAD keys. PAD-query logits can be computed but have zero loss gradient. The global vocabulary softmax includes reserved symbols. BOS and PAD never serve as labels.

* **Fixed layout.** Divide each document's target positions into blocks of at most C. Sampling a block uniformly gives each target equal inclusion probability per draw. Short tails contribute fewer labels. A particular target always occupies the same within-block position in this layout.
* **All offsets.** For N targets numbered 0 through N−1, enumerate virtual starts s from 1−C through N−1. A row contains targets in the intersection of [s,s+C) and [0,N). Clip inputs at the document boundary and pad the tail. For a given target j, precisely the C starts j−C+1 through j include it. Uniform row sampling therefore gives equal inclusion probability to interior and edge targets. BOS and EOS keep their document meanings. This changes which history lengths a given target can see over successive visits. It uses O(number of tokens + documents × C) row indices and constructs the selected token windows on demand.

The optimizer minimizes the **sum of cross-entropies divided by the number of scored labels in that update**. Logging accumulates that sum and count over an interval. When batches have different numbers of labels, averaging their means would change the reported NLL. Targets within a block are correlated. Equal marginal inclusion probability does not make an optimizer step equivalent to independent target draws. At an exact target limit the last update scores only the required row-major prefix of valid labels.

For the separate block-alignment diagnostic, score disjoint target blocks once each, using either C or C/2 targets in the first block. Every later block holds up to C targets. The report gives target counts and context-length histograms. Both partitions restart history more often than maximal-window evaluation. Their losses have different conditioning information.

## The positional intervention

Score the same targets three times with a trained GPT in inference mode.

1. Use the original C-token input.
2. Keep only the last K tokens. Use ordinary window-local position IDs.
3. Use the identical K-token suffix but retain the position IDs it had in the original window. Only the supplied embedding indices change between steps 2 and 3. Causality, padding, tokens, targets and learned parameters stay fixed.

Full versus retained measures removal of the earlier information, including how it affected intermediate representations of retained tokens. Retained versus reset measures a position intervention conditional on the suffix. These differences can interact. A lower suffix loss can occur under distribution shift. Separate true document prefixes (history ≤K), intermediate histories (K<history<C) and full windows (history ≥C). Only the last two groups lose input tokens. Exact equality up to floating-point precision in the first group is a control.

## Splits, tokenizers and metrics

Fit the character alphabet and BPE merges on training texts only. The synthetic document split retains the original shuffled indices and ordered-text fingerprint. With a group field, sort unique group labels, shuffle them with the split seed, and allocate whole groups using floor cutoffs at 80% and 90%, reserving at least one for each holdout. Counts by document can depart from those percentages. The manifest records indices, text hashes, group assignments and the ordered group-label digest. Version 2 inference exports include a digest of the whole manifest. The original demo supplies its original ordered corpus fingerprint and split seed.

NLL is total negative log probability in nats divided by the number of scored targets. Perplexity is its exponential. Compare perplexity within an identical tokenizer, target set and conditioning protocol. The fully normalized softmax charges models for probability assigned to unused symbols.

Bits per UTF-8 byte equals total NLL divided by raw text bytes times ln(2) in the denominator. EOS contributes to the numerator. BOS, EOS and padding occupy zero text bytes. The measure describes the cost of the deterministic encoding under the model. It excludes the cost of the model and tokenizer and does not marginalize over alternative segmentations or measure compressed file size. A character UNK discards original information, so bits/byte is null whenever any target is unknown. Unknown-character rate uses raw Unicode code points as denominator, excluding EOS. UTF-8 round trips test a tokenizer property. Any claim about multilingual prediction would require training and evaluating on appropriate held-out languages.

## Accounts of work

* `work.predicted_targets` counts real label occurrences including EOS. `target_bytes` sums their original UTF-8 span lengths, counting repeats. `unique_targets` and `unique_target_bytes` count distinct corpus locations reached at least once. A repeated letter at two offsets represents two corpus locations.
* Histograms index token ID and effective history length for **scored** logits. Entry zero of the length histogram is zero. For GPT, length L places the predicting token at local index L−1. `validation_mean_context_bytes` averages the actual visible text bytes at every evaluation target.
* Equal updates fix opportunities for AdamW parameter changes. Equal targets fix the number of labels and can give a sequence method many fewer updates. The timed arms stop after the first completed update crossing the requested active-training wall time. One update of overshoot is possible. Active time includes sampling, optimization and accounting. It excludes validation, exports and startup. The study also records each complete training/report run's wall time, whole-suite wall time and the process high-water RSS where available. None of these budgets fixes FLOPs or raw-text coverage.
* The current studies pair seeds within each condition. They record all runs, training curves, samples and sample standard deviations. Standard deviations describe variation in training on one split. They do not measure uncertainty over authors or corpora. Character validation NLL selects the synthetic condition. Chapter selection compares the prespecified lossless byte/BPE candidates by validation bits/byte. For each seed the candidate checkpoint is its minimum measured validation loss after training begins, with the earlier step retained on a tie. Test is opened after all candidates and seeds are scored. The longer profile can run validation-only.

## Training continuation

A new run claims an empty directory. A single writer holds an OS-released lock. The authoritative `training.pt` contains the version, model and tokenizer, split manifest, configuration and software identity, AdamW moments, model weights, CPU/private sampler/Python/NumPy RNG states, CUDA states when applicable, best checkpoint, partial loss interval, visited corpus positions and histogram counts. AdamW has a constant learning rate and the scheduler slot is empty. The trainer saves before the first update, at evaluation boundaries, and at an explicit pause. After an unexpected interruption it replays from the last committed boundary.

A temporary file in the same directory is flushed, fsynced and atomically replaced. Lightweight inference exports preserve separately inspectable JSON and weights. The loader verifies the digest of the exact weight bytes it loads. A torn export fails verification. Resume uses the single training snapshot and can reconstruct exports after a final snapshot commit. A version 1 inference checkpoint remains readable.

Use the same software, data, split, tokenizer, model, optimizer settings and thread count for continuation. The resume command reads them from the snapshot and can check a supplied configuration. A moved corpus is accepted after manifest verification. Completed runs require a new directory for a new training trajectory. Fixed-update and fixed-target CPU runs support exact replay on the tested setup. Wall-time stopping depends on machine load. CPU hardware, library versions and GPU kernels can change numerical results.
