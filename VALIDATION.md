# Archived baseline validation

The following report accompanies the original Linux artifacts. The current validation commands, environment, outcomes and known differences are in [IMPROVEMENT_REPORT.md](IMPROVEMENT_REPORT.md).

# Validation report — v0.1.0

Verified 2 December 2026. This report records executed checks, not intended outcomes.

## Environment

Fresh Python virtual environment; Python 3.12.16,
PyTorch 2.15.0+cpu, Linux CPU, one training thread. No paid API,
GPU, remote model, or external dataset was required. `requirements-reference.txt`
contains the exact installed dependency versions. The initial environment did not
contain PyTorch or the notebook tooling; they were installed before validation.

## Results

| Check | Actual result |
|---|---|
| Automated Python tests | 48 passed; includes numerical, causal, boundary, training, checkpoint, CLI, and HTTP tests |
| Ruff lint | Passed |
| Python source and wheel builds | Passed |
| Dependency consistency (`pip check`) | Passed |
| Wheel import outside the repository | Passed; corpus loaded, baseline evaluated, checkpoint generated text |
| Notebook execution | All 4 notebooks / 35 code cells passed in separate fresh IPython processes |
| Notebook outputs | 9 embedded plot images; no stored error outputs |
| Runner failure probe | Deliberate cell exception correctly stopped execution |
| Comparison reproducibility | All 10 neural runs, three baselines, curves, aggregates, and sampled outputs matched exactly on rerun, excluding elapsed time |
| Demo reproducibility | All recorded metrics, curves, and sampled output matched exactly on rerun, excluding elapsed time/environment metadata |
| Interactive DOM/API checks | 8 interaction checks passed using jsdom with the real loopback HTTP server; no JavaScript errors |
| Native browser visual/layout check | Not completed: available Chromium launcher lacked its binary; browser download was unavailable |

The UI checks exercised initial metadata, token display, probability rows, generation,
attention-head selection, literal rendering of HTML-like input, generation-limit error
feedback, and recovery from that error. This verifies behavior, not pixel layout or
mobile rendering. The optional harness is `scripts/check_playground_dom.cjs`.

## Notebook execution details

Normal Jupyter/nbclient kernel startup was blocked by the host's ZeroMQ socket
restrictions. Both TCP and IPC startup failed. The successful run used the documented
`--engine ipython` fallback: each notebook runs in a separate process through IPython's
cell runner, captures text and rich display output, and stops on an exception. All
mathematical assertions and model training cells executed; none were skipped or mocked.

This verifies notebook content end to end, but **does not verify the Jupyter server
or kernel transport** on this host. The default nbclient execution path remains
available for ordinary local environments and in the provided CI workflow.

| Notebook | Executed code cells | Recorded execution time |
|---|---:|---:|
| 01_Text_and_Tokenization.ipynb | 9 | 2.89 s |
| 02_Counts_to_Neural_Prediction.ipynb | 9 | 3.46 s |
| 03_Build_a_Mini_GPT.ipynb | 10 | 6.51 s |
| 04_Controlled_Experiments.ipynb | 7 | 4.53 s |

See `examples/notebook_execution.json` for the execution record. Times depend on hardware.

## Included demo checkpoint

- Architecture: 2-layer character GPT, width 48, 4 heads, context 32, 62,400 parameters.
- Training: 2,000 updates, batch size 64, seed 42, learning rate 0.003.
- Full validation NLL: 0.318484 nats/token.
- Final test NLL: 0.256488; perplexity: 1.292383.
- Final test bits/byte: 0.372259; unknown targets: 0.
- Recorded initial training time: 60.85 seconds on this host.

These low losses reflect a small repetitive synthetic corpus, not broad language ability.
Generated text can contain malformed words and repeated fragments. The tiny model has
no instruction tuning or factual knowledge guarantee. The full measured fixed-budget
comparison is in `examples/reference/COMPARISON.md`; that suite uses validation only.

## Reproduce

```bash
python -m pip install -e ".[learn,dev]"
python -m pytest
python -m ruff check .
python -m pip check
python scripts/execute_notebooks.py --output runs/notebooks
python -m build
python scripts/reproduce_reference.py --output runs/reproduction --check-bundled
```

On a restricted host, replace the notebook command with:

```bash
python scripts/execute_notebooks.py --engine ipython --output runs/notebooks
```

Optional DOM integration check (Node.js 24; start the Python playground separately):

```bash
npm install --no-save jsdom
node scripts/check_playground_dom.cjs
```

The ordinary application has no Node.js or jsdom dependency. Browser visual checks,
Windows/macOS execution, GPU execution, and other dependency versions were not verified.
Exact numerical matching is expected only within the recorded CPU/software environment.
