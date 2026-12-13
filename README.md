# Language Model Lab

Build a language model one prediction at a time. Start with text and byte-pair merges, count n-grams, train an embedding MLP, then reconstruct and train a small decoder-only Transformer. Four executable notebooks connect the equations to the same PyTorch code used by the CLI and playground.

The experiments here ask how targets, context, tokenization and training data change a model's behavior. The companion **llm-tuning** project studies methods for searching hyperparameters. [llm-tuning](https://github.com/IvanHalim/llm-tuning)

## Start with a trained model

Use Python 3.10 or newer. The measured setup uses Python 3.12, one CPU training thread and no external service. From the extracted project directory, create and activate an environment. On Windows PowerShell the activation command is `.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[learn,dev]"
lmlab serve examples/demo_checkpoint
```

Open **http://127.0.0.1:8765**. Inspect the next-token distribution, change temperature, generate a continuation, or look at one attention head. The interface identifies cropped prompt tokens, BOS and the active positions. Raw model probabilities and sampling probabilities have separate columns. All data, model weights and page assets needed for the demos are local. On Linux or Windows, an optional CPU wheel can be installed first with `python -m pip install torch --index-url https://download.pytorch.org/whl/cpu`.

Two additional inference exports are ready to explore. Use `lmlab serve examples/sequence_checkpoint` for the 2,000-update all-offset GPT or `lmlab serve examples/alice_checkpoint` for a model trained on Carroll prose.

## Work through the notebooks

```bash
jupyter lab notebooks
```

| Notebook | Calculation or experiment |
|---|---|
| 01 · Text and tokenization | Trace four BPE merges, inspect unknown characters, count the UTF-8 bytes visible in 16 tokens of Carroll prose |
| 02 · Counts to neural prediction | Derive smoothed probabilities and cross-entropy, reconstruct an MLP, watch four training documents overfit and select a validation checkpoint |
| 03 · Build a mini GPT | Reconstruct Q/K/V, attention, normalization and residual branches, test causal invariance, shift sequence targets and mask padding |
| 04 · Controlled experiments | Reproduce the positional diagnostic, compare training budgets and seed variation, inspect generated failures and chapter-held-out results |

Each notebook runs independently from a clean kernel. The ZIP includes executed outputs. Scratch runs use new directories below `notebook_runs/`.

## Train and continue on CPU

```bash
lmlab baseline --order 3
lmlab train --config configs/tiny_mlp.json --output runs/mlp
lmlab train --config configs/sequence_fast.json --output runs/sequence --stop-after 47
lmlab resume runs/sequence --config configs/sequence_fast.json
lmlab evaluate runs/sequence/best
lmlab generate runs/sequence/best --prompt "The library" --temperature 0.8 --top-p 0.9
```

The pause falls inside a logging interval. Continuation restores AdamW, dropout and sampler RNG, target counts, the partial loss interval and the best validation weights. A new training run needs a new or empty directory. `training.pt` holds resumable state. `last/` and `best/` are inference exports. Each metrics file identifies the checkpoint used for its final scores and sample. The original configs report the final update. The new teaching configs select the best evaluated validation step.

```bash
lmlab train --config configs/sequence_fast.json --mode final --output runs/final
lmlab train --config configs/sequence_fast.json --mode final --vary-context --output runs/varied
lmlab train --config configs/sequence_fast.json --sequence-layout all_offsets --output runs/offsets
lmlab train --config configs/alice_sequence.json --output runs/alice
```

A fixed sequence block supervises every valid next token within one document. All-offset sampling varies where those blocks begin. The final-target reference scores one label per sampled window. These modes share the same maximal-history evaluation. Compare the recorded predicted targets, visible raw bytes, updates and elapsed time alongside the loss. [Training and evaluation protocol](docs/METHODOLOGY.md)

## Evaluate the right population

The original Field Notes split mixes familiar templates across document-disjoint partitions. A separate generator option labels templates for a structure-held-out experiment. The English natural-text case study contains 167 paragraphs of *Alice's Adventures in Wonderland* grouped by chapter. Its source, rights notice, hashes and offline preparation procedure are included. [Data card](docs/DATA_CARD.md)

```bash
lmlab evaluate examples/demo_checkpoint
lmlab positions examples/demo_checkpoint --keep 16 --split test
lmlab baseline --corpus @alice
lmlab evaluate examples/alice_checkpoint --corpus @alice
lmlab evaluate-external examples/demo_checkpoint --corpus @alice
python scripts/prepare_alice.py --output runs/rebuilt-alice.jsonl
```

`evaluate` checks the training corpus and reproduces its original split. `evaluate-external` uses the frozen tokenizer on **all** supplied documents and identifies the new corpus in its output. The character demo maps 3.51% of the Carroll code points to UNK, so its external bits/byte is undefined. Byte and BPE encodings preserve input bytes. Compare per-token perplexity only with identical tokenization and conditioning.

For custom training data, supply UTF-8 JSONL with at least ten unique nonempty texts. Include a source field for related documents and use `--group-by source`. `evaluate-external` also accepts a single document.

## Reproduce the experiments

```bash
python scripts/run_study.py --config configs/study_fast.json --output runs/fast-study
python scripts/run_study.py --config configs/study_long.json --validation-only --output runs/long-study
python scripts/study_demo_training.py --output runs/demo-layouts
python scripts/reproduce_reference.py --output runs/legacy
```

| Profile | Work and resources |
|---|---|
| `sequence_fast.json` | One 120-update, width-32 GPT on one CPU thread. A few seconds after installation on the reference host |
| `study_fast.json` | 42 runs, three seeds, 240 updates in the equal-update arm. About five minutes and 0.5 GB peak process RSS on the measured host |
| `study_long.json` | 70 runs, five seeds, 1,000 updates in the equal-update arm, plus target- and runtime-limited arms. Measured 13.7 minutes and 0.52 GB peak process RSS. Allow half an hour on a laptop CPU |
| Demo training study | Four matched 62,400-parameter GPTs, 2,000 updates each, one seed. Allow 5–15 minutes on a laptop CPU |

Allow about 2 GB free disk for a CPU Python environment and 100 MB for either study's intermediate run directories. Times depend on the CPU, PyTorch build and competing work. All suites retain every seed, validation curve and sample. The final-test policy is explicit in the study script. The historical two-seed comparison also remains available through `lmlab experiments`.

On the supplied checkpoint, shortening the context from 32 to 16 increased test NLL from **0.2565 to 4.5591**. Keeping the same 16 tokens at their original learned positions gave **0.5028**. All three conditions agreed on genuine short prefixes. The report examines how the training objective, available history and block alignment affect this result. [Findings, limitations and measured costs](IMPROVEMENT_REPORT.md)

## Validate and package

```bash
python -m pytest
python -m ruff check .
python scripts/execute_notebooks.py --output runs/executed-notebooks
python -m build
python scripts/package_project.py --output dist/language-model-lab-0.2.0.zip
```

The notebook runner also supports `--engine ipython` for environments without kernel sockets. The project archive builder verifies its release manifest and includes the notebooks, source, data, rights notices, tests, configurations, measured results and lightweight trained weights. The historical Linux environment is in `requirements-reference.txt`. The current validation record includes installation from a wheel, CLI, HTTP, browser and archive checks. [Improvement report](IMPROVEMENT_REPORT.md)

Project code, notebooks and original synthetic data use the MIT license. The Carroll edition has a separate rights notice. [Project license](LICENSE) · [Edition license](src/language_model_lab/assets/ALICE_LICENSE.md)
