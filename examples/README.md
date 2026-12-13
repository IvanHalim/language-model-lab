# Measured artifacts

| Path | How to read it |
|---|---|
| `demo_checkpoint/`, `demo_metrics.json`, `demo_split_manifest.json` | Original 2,000-update character GPT, final-target supervision, seed 42 |
| `sequence_checkpoint/` | Same architecture, seed and update count, all-offset sequence supervision. Final weights from the validation-only demo training study |
| `alice_checkpoint/` | Fast study's validation-selected chapter condition, BPE with 48 merges. Seed 7 is the first prespecified seed. The study JSON includes every seed |
| `studies/fast.json` | Three seeds × 14 conditions, complete training-work histograms, validation curves, samples, resource use and selected test results |
| `studies/long.json` | Five seeds × 14 conditions. Longer validation-only comparison |
| `studies/demo_positions.json` | Paired test interventions on the original supplied weights |
| `studies/demo_training.json` | Four matched 2,000-update trainings. Paired validation interventions, aligned and shifted blocks and all curves |
| `studies/external_demo_on_alice.json` | All 167 external documents scored with the original Field Notes tokenizer |
| `studies/splits/` | Source and template manifests. The original shuffled manifest is at the top level |
| `validation/`, `studies/legacy_local_reproduction.json` | Current baseline measurements, tests, notebook execution, browser evidence, package versions and local numerical reproduction |
| `reference/`, `reproducibility.json`, `ui_validation.json`, `notebook_execution.json` | Archived original Linux results, jsdom checks and notebook execution record |

Training snapshots can be regenerated from the configurations and commands in the report. Only the inference weights needed for offline demonstrations are distributed. [Improvement report](../IMPROVEMENT_REPORT.md)
