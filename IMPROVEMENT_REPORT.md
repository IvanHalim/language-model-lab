# Language Model Lab · improvement report

6 December 2026. The reference checkout was `d531797833c95e887ee93dde2cbe95e0a84cd4e2`. Release 0.2.0 keeps the count model, neural predictor and explicit Transformer. Its central experiment asks **which next-token predictions a training update actually teaches**.

On the supplied GPT, all three historical positional measurements reproduced. On a new GPT with the same architecture and 2,000-update budget, changing the alignment of sequence-training blocks brought maximal-history validation NLL from **1.341 to 0.135**. On a short exact-target budget, sequence training instead finished far behind the final-target reference. The experiments below specify the denominator, data and checkpoint for each result.

## Baseline on the starting commit

* A clean local export passed all **48 tests**. Four independent IPython executions passed **35 code cells**. The original attention mask blocked future positions, masked padding keys and passed causal invariance tests. All-position logits existed, but training applied cross-entropy only to the final logit.
* The original split manifest reproduced exactly. There were 360 distinct documents and six generating templates. A document split held out new combinations, with templates shared across partitions. The comparison used seeds 7 and 19, 250 updates and 64 final labels per update. Context length, vocabulary, parameter count, input bytes and computational work differed across conditions.
* The original inference checkpoint contained architecture, tokenizer, metadata and weights. AdamW moments, the private sampler, RNG states and partial progress were absent. Weights and JSON were separate writes without a digest linking the pair.
* On this macOS/arm64 host with PyTorch 2.6.0, the original comparison and 2,000-step demo both ran to completion. The supplied Linux/PyTorch 2.15.0 exact comparison returned **false**. The locally retrained demo had test NLL **0.286263**, and 0 of 29 state tensors exactly equaled the shipped tensors. Inference from the shipped weights gave **0.256488**. In a same-host rerun through the updated final-target path, every historical numerical field, all samples and all best/last tensors for the ten comparison runs and demo matched the unchanged checkout exactly. [Baseline measurements](examples/validation/baseline.json) · [Local reproduction comparison](examples/studies/legacy_local_reproduction.json)
* The documented original MLP, character GPT and BPE GPT configs achieved validation/test NLL **0.4454/0.3967**, **0.6839/0.6109** and **0.5626/0.5059**, respectively, in their own token units. The 100-step context-16 override gave **1.9996/1.9766**. The character trigram achieved **1.1437/1.1341**.

## Implementation and guarantees

| Area | Implemented and verified |
|---|---|
| Sequence targets | Shift labels by one inside a single document. Score text and EOS, right-pad tail inputs, ignore padded labels. Fixed blocks partition targets exactly. All-offset blocks give each target the same number of possible containing rows. Tests enumerate both populations, including very short documents |
| Loss and evaluation | Mean over valid labels in the update, token-weighted interval loss, full-softmax evaluation. Overlapping windows only score their last target. Independent prefix-by-prefix losses and a manual multi-update calculation check the arithmetic. N-gram evaluation now counts bytes and characters in the same pass, including for one-shot iterators |
| What the model saw | Record actual supervised token IDs and context lengths, total and unique target locations, byte spans, vocabulary, parameters, timing and validation context coverage. Every time or target cap remains subject to its stated maximum update count |
| Continuation | One atomically replaced versioned file stores the model, AdamW, RNGs, sampler, partial loss interval, history, best weights, work counts, run recipe and split/tokenizer identity. Exports have a digest binding JSON to the exact weights. Tests interrupt mid-interval with dropout, change the process RNGs, recover from an interrupted export and compare weights, optimizer tensors, curves, samples and both best/last exports |
| Data identity | Original document-split compatibility, normalized duplicate rejection, explicit group splits, train-only tokenizer fitting, separate frozen-tokenizer external evaluation. The natural corpus has pinned source files, per-file hashes, an edition license and an offline preparer |
| Teaching tools | Four independent notebooks retain the hand reconstruction of attention and the complete Transformer forward pass. New exercises derive the masked loss, trace multiple BPE merges, compare context distributions, diagnose block alignment and select an overfitting MLP checkpoint. The playground shows cropped tokens, active positions and labeled head weights |

The optimizer uses constant-rate AdamW. No scheduler advances. A timed run's stopping step depends on elapsed time and machine load. Exact continuation was tested on the local deterministic CPU configuration. We did not validate CUDA replay or bitwise equivalence across hardware and library versions. [Implementation protocol](docs/METHODOLOGY.md)

## Position, available history and block alignment

**Supplied final-target model, original test split.** Each row scores the same target IDs under all three interventions. History includes BOS when visible.

| Available history | Targets | Full 32 | Last 16, reset IDs | Last 16, retained IDs |
|---|---:|---:|---:|---:|
| All | 6,023 | 0.2565 | 4.5591 | 0.5028 |
| Natural prefixes, 1–16 | 576 | 0.4051 | 0.4051 | 0.4051 |
| Intermediate, 17–31 | 540 | 0.7421 | 4.6629 | 0.9736 |
| Full window, ≥32 | 4,907 | 0.1856 | 5.0353 | 0.4625 |

Removing earlier tokens while retaining suffix indices cost about 0.246 nats/target overall. Changing just the indices on that suffix cost another 4.056. Removing tokens also removes their effect on intermediate representations. The prefix control loses neither content nor positions. This is a distribution-shift diagnostic. A separate future-token perturbation tests the causal mask directly. [Paired results](examples/studies/demo_positions.json)

**Matched training intervention, original validation split.** Four width-48, two-layer character GPTs used seed 42, C=32, batch 64, 2,000 updates and the same initialization and optimizer recipe. We report the final checkpoint across all 5,956 validation targets. Aligned and shifted block scores each use all those targets once, restarting context at their respective block cuts.

| Training | Predicted labels | Full | Suffix reset | Suffix retained | Aligned blocks | Shifted blocks | Update seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Final target, maximal history | 128,000 | 0.350 | 4.491 | 0.626 | 4.172 | 4.413 | 73.4 |
| Final target, uniform random history cap | 128,000 | 0.565 | 0.468 | 0.588 | 0.631 | 0.628 | 86.4 |
| Sequence, fixed blocks | 3,745,266 | 1.341 | 1.496 | 1.556 | 0.476 | 2.277 | 82.2 |
| Sequence, all block offsets | 3,439,904 | 0.135 | 0.142 | 0.144 | 0.270 | 0.283 | 86.0 |

The final-target reference supervised length 32 on **80.9%** of labels, compared with **2.5%** for varied-final, **2.8%** for fixed blocks and **2.5%** for all offsets. At maximal-history validation, 4,840/5,956 targets have length 32. Varied-final changes the training history distribution while keeping the final-target count fixed. It greatly reduced sensitivity to renumbering, with worse full-window NLL. Sequence supervision alone also did not guarantee good sliding-window loss.

Fixed blocks repeatedly assign a particular corpus target to the same prediction position. Moving validation block cuts by 16 raised their NLL by 1.802. For all-offset training the corresponding change was 0.013. These block tests also change the available history at some targets. Their interaction with the training layout, together with the paired suffix experiment, supports varying block starts for this corpus. Position numbering during ordinary inference stayed the same. The first recorded step beating the character trigram was 400 for final, 1,300 for varied-final and 300 for all offsets. Fixed blocks never crossed it at the measured checkpoints. The four runs took **484.8 s wall time**. This matched architecture experiment has one seed. [Full curves, distributions and measurements](examples/studies/demo_training.json)

## Budgets, capacity and data

The 42-run fast study uses paired seeds 7, 19 and 42. The table reports means of last-checkpoint validation scores. “±” is sample standard deviation across seeds. Active update time includes sampling, forward/backpropagation, clipping, optimizer and work accounting. Run wall time additionally includes setup, validation, persistence and final reporting. Some independent jobs ran concurrently on this host, so hardware throughput should be remeasured locally.

| Field Notes condition | Mean updates | Mean labels | Active seconds | Run wall seconds | Character validation NLL |
|---|---:|---:|---:|---:|---:|
| Final reference | 240 | 7,680 | 2.247 | 6.844 | 2.149 ± 0.065 |
| Fixed sequence, equal updates | 240 | 224,554 | 1.943 | 5.901 | 2.012 ± 0.021 |
| All offsets, equal updates | 240 | 206,262 | 2.017 | 6.141 | 2.001 ± 0.049 |
| Fixed sequence, equal targets | 9 | 7,680 | 0.075 | 1.822 | 3.415 ± 0.061 |
| Final, 1.5 active seconds | 145 | 4,629 | 1.506 | 5.366 | 2.352 ± 0.033 |
| Fixed sequence, 1.5 active seconds | 142 | 132,463 | 1.506 | 5.072 | 2.167 ± 0.025 |

At equal updates the fixed-block model reached 99.3% of training text bytes at least once, compared with 15.1% for the final-target model. At equal targets the two covered about 15.1% each, but the sequence model received only nine AdamW updates. Equal runtime shows a modest NLL improvement and many more labels for sequence training on this host. The character trigram still beat **all** short-budget GPTs on the familiar-template split. Correlated labels, optimizer opportunities and hardware cost answer different questions. [All fast runs and all samples](examples/studies/fast.json)

Changing fixed-block context from 32 to 8 at width 32 improved short-budget NLL from **2.012 to 1.798 ± 0.030** while reducing mean supervised labels to 60,304 and mean visible validation bytes from 28.81 to 7.78. Keeping C=32 and increasing width from 32 to 48 raised parameters from 16,608 to 34,128 and gave **1.792 ± 0.060**. The two means differ by only 0.006. Three seeds on one split give little basis to rank those two candidates. The prespecified validation rule selected width 48. Its best-per-seed test NLLs were **1.814, 1.824, 1.729**.

On the template-disjoint partition, the fixed C=32 model scored **2.568 ± 0.100** versus **2.012 ± 0.021** on familiar templates. The template split changes the training document count (246), validation composition and character vocabulary. It isolates a different evaluation population, with 61 unknown code points in 9,085 validation characters and undefined character bits/byte. The corresponding trigram scored **1.710**. On the natural-text split, 126 paragraphs trained, 14 validated and 27 tested. All texts come from the same book. [Dataset provenance and scope](docs/DATA_CARD.md)

| Chapter validation, 240 updates | Vocabulary | Parameters | Actual mean context bytes | Mean supervised raw bytes | Mean bits/UTF-8 byte |
|---|---:|---:|---:|---:|---:|
| Character | 69 | 18,208 | 30.92 | 237,132 | 3.444 |
| Byte | 260 | 30,432 | 30.50 | 226,427 | 3.419 |
| BPE, 8 merges | 268 | 30,944 | 35.42 | 262,122 | 3.385 |
| BPE, 48 merges | 308 | 33,504 | 45.87 | 337,223 | 3.117 |

The held-out chapter has 4,824 code points and 4,898 bytes. Character validation had full coverage here. BPE-48 covered longer raw contexts and more target bytes and used a larger vocabulary projection. The comparison cannot attribute its rate change to merges alone. The character trigram scored **2.780 bits/byte**, better than all four short-budget neural models. Validation selected BPE-48 among the prespecified byte/BPE candidates. Its test rates were **3.094, 3.118, 3.084**. Every run and its curve are included. No cross-tokenizer perplexity ranking is used.

On all 167 external Carroll paragraphs the original synthetic character demo scored **6.063 NLL**, losing **1,210 of 34,486 code points (3.51%)** to UNK. Its raw-text bits/byte is therefore null. A fixed Chrome generation test produced “The library was she qund nolsetng. Then L”. The study retains every prescribed sample, including malformed words and premature EOS. These examples and round-trip checks measure different properties. [External metrics](examples/studies/external_demo_on_alice.json) · [Browser checks](examples/validation/browser.json)

## What changed at 1,000 updates

The longer profile completed **70 runs in 819.2 s** (13.7 minutes), peak process RSS **518,668,288 bytes**. Seeds were 7, 19, 42, 73 and 101. All original test metrics remained null. The first three seeds overlap the short study. The longer run evaluated every 200 updates, so crossing times are the first observed checkpoints and can lag the actual crossover.

| Familiar Field Notes, character GPT | Last validation NLL, five-seed mean ± SD | Mean labels |
|---|---:|---:|
| Final target | 1.126 ± 0.045 | 32,000 |
| Varied final target | 2.130 ± 0.048 | 32,000 |
| Fixed sequence, C=32 | 1.201 ± 0.077 | 936,319 |
| All-offset sequence, C=32 | 0.414 ± 0.040 | 859,766 |
| Fixed sequence, C=8 | 0.777 ± 0.037 | 251,149 |
| Fixed sequence, width 48 | 0.899 ± 0.089 | 936,319 |
| Fixed sequence, exact 32,000 labels | 2.703 ± 0.066 | 32,000 |

On these repeated templates, the all-offset model passed the trigram at step 600 in four seeds and at 800 in the fifth. Four of five final-target runs passed it at the 1,000-step observation. Only one fixed C=32 run passed. The stronger showing of C=8 among fixed-block models depends on the layout and budget. The 6-second timed comparison also changes the short-budget ordering. Final averaged **1.260 ± 0.041** against **1.323 ± 0.101** for fixed sequence, despite about 28,038 versus 810,872 predicted labels. This small difference and hardware-dependent stopping support no general runtime winner.

Longer training hurt some held-out populations. Fixed sequence rose to **3.167 ± 0.079** on unseen validation template 1. Chapter BPE-48 reached **3.887 bits/byte** at the last update, worse than its short-budget 3.117. Character, byte and BPE-8 ended at **3.281, 3.291 and 3.452 bits/byte**. The count baseline remained at **2.780**. BPE-48 selected step 200 in all five seeds. Test data did not determine when to stop. [All five seeds, individual trajectories and selection steps](examples/studies/long.json)

## Execution record

The checkout and wheel were tested on macOS 13.4 arm64, Python 3.12.16, PyTorch 2.6.0 and NumPy 2.5.5. Training used one CPU thread. The historical Linux artifacts were kept intact. Commands below use paths from this run. Each training command used a new output directory unless it explicitly resumed. [Installed Python packages](examples/validation/python-packages.txt)

### Original checkout and local installation

```bash
mkdir -p /private/tmp/lmlab-baseline-d531797
git archive HEAD | tar -x -C /private/tmp/lmlab-baseline-d531797
cd /private/tmp/lmlab-baseline-d531797
env PYTHONPATH=/private/tmp/lmlab-baseline-d531797/src /private/tmp/miniaz-env/bin/python -m pytest -q
env PYTHONPATH=src IPYTHONDIR=/private/tmp/lmlab-ipython MPLCONFIGDIR=/private/tmp/lmlab-mpl /private/tmp/miniaz-env/bin/python scripts/execute_notebooks.py --engine ipython --output runs/baseline-books
env PYTHONPATH=src /private/tmp/miniaz-env/bin/python scripts/reproduce_reference.py --output runs/baseline-reproduction --check-bundled
export PYTHONPATH=/private/tmp/lmlab-baseline-d531797/src
export OMP_NUM_THREADS=1
/private/tmp/miniaz-env/bin/python -m language_model_lab baseline --order 3
for cfg in tiny_mlp tiny_gpt tiny_bpe_gpt; do
  /private/tmp/miniaz-env/bin/python -m language_model_lab train --config "configs/$cfg.json" --output "runs/config-$cfg"
done
/private/tmp/miniaz-env/bin/python -m language_model_lab train --config configs/tiny_gpt.json --steps 100 --context-length 16 --output runs/config-short
```

The initial sandboxed test attempts failed in the subprocess/HTTP workflow tests. The loopback bind was denied. The unchanged baseline passed 48/48 with loopback access. The strict Linux reference comparison exited 1 with both exact-match flags false. The original local suite took 36.2 cumulative training seconds for the neural comparison and 76.6 for the demo. The four notebooks passed using the socket-free runner.

In the project root, a local Python 3.12 runtime and wheelhouses provided the dependencies. The ordinary portable command is `python -m pip install -e ".[learn,dev]"`.

```bash
/private/tmp/miniaz-env/bin/python -m venv .venv
.venv/bin/pip install --no-index --find-links=/private/tmp/llmt-core-wheels --find-links=/private/tmp/llmt-learn-wheels --find-links=/private/tmp/causal-lab-wheelhouse setuptools wheel build '.[learn]' pytest
.venv/bin/pip install --no-index --no-build-isolation -e .
.venv/bin/pip download --no-deps ruff -d /private/tmp/lmlab-wheels
.venv/bin/pip install --no-index --find-links=/private/tmp/lmlab-wheels --no-build-isolation -e '.[learn,dev]'
.venv/bin/pip check
```

Dependency consistency passed. Initial restricted DNS requests could not acquire the source revision and Ruff. Network-enabled retries obtained the pinned Standard Ebooks archive and the Ruff wheel. The shipped XHTML and the prepared JSONL support offline reproduction.

### Experiments, tests and UI

```bash
.venv/bin/python scripts/make_corpus.py --output runs/rebuilt-field-notes.jsonl
.venv/bin/python scripts/make_corpus.py --with-templates --output runs/annotated.jsonl
.venv/bin/python scripts/prepare_alice.py --output runs/rebuilt-alice.jsonl
cmp runs/rebuilt-field-notes.jsonl src/language_model_lab/assets/field_notes.jsonl
cmp runs/rebuilt-alice.jsonl src/language_model_lab/assets/alice.jsonl
.venv/bin/python -m language_model_lab train --config configs/sequence_fast.json --output runs/quick --stop-after 47
.venv/bin/python -m language_model_lab resume runs/quick --config configs/sequence_fast.json
.venv/bin/python -m language_model_lab positions examples/demo_checkpoint --keep 16 --split test --output examples/studies/demo_positions.json
.venv/bin/python -m language_model_lab evaluate-external examples/demo_checkpoint --corpus @alice > examples/studies/external_demo_on_alice.json
.venv/bin/python scripts/reproduce_reference.py --output runs/reproduction --check-bundled
.venv/bin/python scripts/check_reference_runs.py /private/tmp/lmlab-baseline-d531797/runs/baseline-reproduction runs/reproduction --output examples/studies/legacy_local_reproduction.json
.venv/bin/python scripts/run_study.py --config configs/study_fast.json --output runs/study-fast-v2
.venv/bin/python scripts/study_demo_training.py --output runs/demo-layouts
.venv/bin/python scripts/run_study.py --config configs/study_long.json --validation-only --output runs/study-long
.venv/bin/python -m pytest -q --junitxml=runs/validation/release-tests.xml
.venv/bin/ruff check .
env MPLCONFIGDIR=/private/tmp/lmlab-mpl IPYTHONDIR=/private/tmp/lmlab-ipython JUPYTER_RUNTIME_DIR=/private/tmp/lmlab-jupyter .venv/bin/python scripts/execute_notebooks.py --output runs/notebooks-release
env PYTHONPATH=src /private/tmp/miniaz-env/bin/python scripts/check_playground_browser.py --executable '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' --output runs/browser
```

Both corpus regenerations matched byte-for-byte. The quick run resumed at update 48 and completed 120 updates and 56,456 labels. Its selected-checkpoint test NLL was 2.22061. The updated strict historical check exited 1 on this host, including the new comparison of all demo weights. The local pre/post comparator passed every run and export.

The fast study took **288.6 s**, with **490,127,360 bytes** peak process RSS. Before the all-offset follow-up, a 39-run pilot (`runs/study-fast`) and a three-arm, 2,000-update pilot (`runs/demo-training`) took 219.1 s and 292.0 s respectively. They used the same commands with those output paths before the extra condition was added. The follow-up was motivated by fixed-block **validation** behavior. The fast script evaluates the selected condition per domain after all validation runs. The longer study holds its original test splits closed. The learning notebooks also ran once during development in `runs/notebooks` before the final execution.

The updated suite passed **69 tests** in 10.23 s. Ruff passed. All four final notebooks executed in fresh Jupyter kernels, **45 code cells and 14 embedded figures**, with consecutive execution counts, no cell errors and no captured stderr. The overfitting exercise selected step 60 (validation 2.257) versus 2.600 at step 240. Chrome 158 exercised the real HTTP server at 1280×900 and 390×844. Both layouts passed context cropping, empty BOS, head selection, Unicode, literal token display, generation, length-error recovery and page-width checks. Both full-page screenshots were visually inspected. The attention matrix scrolls within its panel on the narrow viewport. Safari, Firefox, physical touch devices, Windows and CUDA were not tested. [Tests](examples/validation/tests.json) · [Notebook execution](examples/validation/notebooks.json) · [Desktop screenshot](examples/validation/desktop.png) · [Mobile screenshot](examples/validation/mobile.png)

### Installation and archive acceptance

The wheel and sdist built with isolated setuptools 84.2.1 and wheel 0.48.0. We installed the wheel in a fresh venv outside the checkout with its CPU dependencies. The installed console script evaluated the original demo and the Carroll BPE checkpoint, reproduced the paired position scores, generated from the all-offset GPT, scored an external corpus and served real HTML and prediction JSON. All five packaged assets matched their source bytes. The installed Carroll checkpoint scored **3.093510 test bits/byte**. [Wheel acceptance results](examples/validation/installed.json)

The reviewed release inventory contains **109 files**, including its SHA-256 manifest and three inference weight files. The source distribution contained every release file byte-for-byte. Running the extracted tests against the installed wheel passed **69/69**. Repacking the extracted source produced an identical ZIP. The archive contains the prepared natural corpus and upstream chapter sources for offline use. Generated run directories, training-state dumps, environments, Git metadata and credentials are excluded.

The build and acceptance commands below use the original checkout as the initial working directory. The wheel environment first installed the locally built candidate and pytest from the offline wheelhouses. We then installed the release wheel and repeated the checks against the extracted project.

```bash
.venv/bin/python -m venv /private/tmp/lmlab-wheel-verify
.venv/bin/python -m build --no-isolation --outdir /private/tmp/lmlab-prebuild
/private/tmp/lmlab-wheel-verify/bin/pip install --no-index --find-links=/private/tmp/llmt-core-wheels --find-links=/private/tmp/causal-lab-wheelhouse /private/tmp/lmlab-prebuild/language_model_lab-0.2.0-py3-none-any.whl pytest
env PIP_NO_INDEX=1 PIP_FIND_LINKS=/private/tmp/causal-lab-wheelhouse .venv/bin/python -m build --outdir dist
.venv/bin/python scripts/package_project.py --output dist/language-model-lab-0.2.0.zip
.venv/bin/python -m zipfile -t dist/language-model-lab-0.2.0.zip
.venv/bin/python -m zipfile -e dist/language-model-lab-0.2.0.zip /private/tmp/lmlab-delivery-final
.venv/bin/python /private/tmp/lmlab-delivery-final/language-model-lab/scripts/package_project.py --output /private/tmp/lmlab-final-repeat.zip
cmp dist/language-model-lab-0.2.0.zip /private/tmp/lmlab-final-repeat.zip
/private/tmp/lmlab-wheel-verify/bin/pip install --no-index --no-deps --force-reinstall /Users/ivan/Documents/GitHub/language-model-lab/dist/language_model_lab-0.2.0-py3-none-any.whl
cd /private/tmp
/private/tmp/lmlab-wheel-verify/bin/pip check
/private/tmp/lmlab-wheel-verify/bin/python -m pytest -q /private/tmp/lmlab-delivery-final/language-model-lab/tests --junitxml=/private/tmp/lmlab-final-tests.xml
/private/tmp/lmlab-wheel-verify/bin/python /private/tmp/lmlab-delivery-final/language-model-lab/scripts/check_installed.py --output /private/tmp/lmlab-final-installed.json
cmp /private/tmp/lmlab-delivery-final/language-model-lab/examples/validation/installed.json /private/tmp/lmlab-final-installed.json
```

The socket-free fallback also executed all 45 cells with `env MPLCONFIGDIR=/private/tmp/lmlab-mpl IPYTHONDIR=/private/tmp/lmlab-ipython .venv/bin/python scripts/execute_notebooks.py --engine ipython --output runs/notebooks-socket-free`. The notebooks in the archive contain the Jupyter-kernel outputs. The original jsdom record remains historical. Current interaction and visual evidence came from native Chrome.

## Remaining limitations and next experiments

The sharp alignment effects come from a template-rich corpus and a single seed at the larger architecture. The study seeds share a corpus split, and the natural case has just one author and one validation chapter. Template-disjoint loss also reflects a changed character alphabet. A useful next experiment would repeat the matched-layout comparison across independent source splits and vary effective history lengths while controlling raw bytes and model size. Report document-level paired uncertainty as well as training-seed variation. Generation still uses the explicit reference forward pass. Any future cache needs equivalence checks at sliding-window position resets. [Further experiments](docs/EXTENSIONS.md)
