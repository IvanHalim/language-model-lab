# Language Model Lab

An inspectable journey from n-grams to a small GPT, with step-by-step notebooks,
a local interactive playground, and reproducible CPU experiments.

**v1 is a language-model learning project.** Models learn next-token prediction
from a small synthetic corpus. They are not instruction-tuned assistants and do
not have ChatGPT-like knowledge or conversation ability.

## Start here

Python **3.10+** is required; Python 3.12 on Linux CPU is the tested reference.
From the extracted `language-model-lab` directory:

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install and launch the included trained demo:

```bash
python -m pip install -e ".[learn,dev]"
python -m language_model_lab serve examples/demo_checkpoint
```

Open **http://127.0.0.1:8765**. The playground runs locally and works without an
internet connection after dependencies are installed. It has token inspection,
raw and sampled next-token probabilities, text generation, and attention maps.
No API key is needed. A tiny trained checkpoint is included so training is optional.

If you want a CPU-only PyTorch installation on Linux/Windows, run this **before**
the editable install (macOS users should use the normal install above):

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Learning path

```bash
jupyter lab notebooks
```

| Notebook | What you build and investigate |
|---|---|
| `01_Text_and_Tokenization.ipynb` | Document splits, character/UTF-8 byte/BPE tokens, unknowns and compression |
| `02_Counts_to_Neural_Prediction.ipynb` | Smoothed n-grams, embeddings, a neural predictor, loss and generalization |
| `03_Build_a_Mini_GPT.ipynb` | Scaled attention, causal masks, positional embeddings, residual blocks, training and checkpoints |
| `04_Controlled_Experiments.ipynb` | Context and tokenizer comparisons, seed variation, sampling, honest interpretation |

Every notebook is standalone and runs from top to bottom. Notebooks explain
small mathematical implementations and check them against the reusable package.
The ZIP includes executed outputs; re-running creates temporary notebook run
folders automatically, without overwriting prior work.

## Train, evaluate, generate

```bash
python -m language_model_lab baseline --order 3
python -m language_model_lab train --config configs/tiny_mlp.json --output runs/mlp
python -m language_model_lab train --config configs/tiny_gpt.json --output runs/gpt
python -m language_model_lab evaluate runs/gpt/last
python -m language_model_lab generate runs/gpt/last --prompt "The library" --temperature 0.8 --top-p 0.9
python -m language_model_lab serve runs/gpt/last
```

Choose a **new output directory** for each run. Training saves `last/` and `best/`
at evaluation boundaries, a split manifest, and `metrics.json`. Reported final
validation/test metrics and samples use **last**; `best` means lowest validation
loss among evaluated training checkpoints. Checkpoints support inference, not
optimizer-state resume in v1. Training uses one target per context window for
both neural architectures; see [the methodology](docs/METHODOLOGY.md).

CLI overrides are explicit, for example:

```bash
python -m language_model_lab train --config configs/tiny_gpt.json --steps 100 --context-length 16 --output runs/short
python -m language_model_lab train --config configs/tiny_bpe_gpt.json --output runs/bpe
```

The default device is CPU. `--device cuda` is optional; CUDA is not required and
was not used for the supplied verification. Training time depends on hardware.
See [VALIDATION.md](VALIDATION.md) for the actual tested environment and results.
The included demo used 2,000 training steps; the default training config uses 600.

## Controlled experiments

```bash
python -m language_model_lab experiments --output runs/comparison --steps 250 --seeds 7 19
```

This runs three character n-gram baselines and five neural configurations across
two seeds, varying architecture, context length, and tokenizer. It also compares
sampling settings on one fixed checkpoint. The bundled results are under
`examples/reference/`. Per-token perplexity **must not** be used to rank different
tokenizers; compare bits per raw UTF-8 byte and inspect vocabulary, compute, and
unknown-character rates. These are teaching experiments, not general NLP rankings.

## Use your own corpus

Supply a UTF-8 JSONL file with at least 10 unique, nonempty documents, one per line:

```json
{"text": "Your first complete document."}
{"text": "A different document with its own boundaries."}
```

```bash
python -m language_model_lab train --corpus my_documents.jsonl --tokenizer bpe --output runs/custom
python -m language_model_lab evaluate runs/custom/last --corpus my_documents.jsonl
```

The two lines above illustrate the format, not a sufficient training corpus.
Splitting is 80/10/10 by whole document. Exact duplicates are rejected. Near
duplicates and related sources require your own grouping/deduplication before
import; there is no automatic source-aware split. The tokenizer sees training text
only. Character models map unseen characters to UNK; byte/BPE models accept any
UTF-8 input. Generated bytes may still form invalid UTF-8, rendered as `�`.

## Verify

```bash
python -m pytest
python -m ruff check .
python scripts/execute_notebooks.py --output runs/executed-notebooks
python -m build
```

On a restricted host where Jupyter kernel sockets cannot start, use the explicit
socket-free runner instead:

```bash
python scripts/execute_notebooks.py --engine ipython --output runs/executed-notebooks
```

This executes all cells with IPython in a fresh process per notebook and saves
text and plot outputs. It does not verify the Jupyter server/kernel transport.
That is the mode used for this release's executed notebooks.

Reproduce the bundled suite and demo, including an exact same-environment check:

```bash
python scripts/reproduce_reference.py --output runs/reproduction --check-bundled
```

`requirements-reference.txt` captures the exact verified Linux/Python 3.12 environment;
`pyproject.toml` declares the portable supported version ranges. Other versions or
hardware may produce slightly different numerical results.

[VALIDATION.md](VALIDATION.md) records actual checks. The GitHub Actions workflow
runs tests, lint, notebooks, and packaging if you later upload this project.

## Map of the project

- `src/language_model_lab/`: tokenizers, datasets, models, training, evaluation,
  sampling, checkpoints, experiments, CLI, and local server.
- `notebooks/`: four independent, explanatory walkthroughs.
- `configs/`: small CPU-friendly model configurations.
- `tests/`: mathematical, data-boundary, training, serialization, CLI, and API checks.
- `examples/`: an included demo checkpoint and actual reference experiments.
- `scripts/`: recreate the corpus, execute notebooks, reproduce reference artifacts.
- `docs/`: methodology, data card, architecture, extensions, and references.

## Limits and next steps

The bundled 360-document corpus is original synthetic template text. Shared
patterns across splits make it useful for fast learning demonstrations, but
unrepresentative of real language. Low held-out loss here does not establish
reasoning, factual accuracy, or broad generalization. No retrieval, classification,
stance detection, instruction tuning, or preference optimization is included in v1.
Attention maps show attention weights, not reliable causal explanations.

See [the data card](docs/DATA_CARD.md), [methodology](docs/METHODOLOGY.md), and
[extension guide](docs/EXTENSIONS.md) before scaling up. Code and original teaching
data are MIT licensed. References are acknowledged in [REFERENCES.md](docs/REFERENCES.md).
