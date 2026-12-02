# Validators

The `scripts/` folder of the `agentomics` skill holds executable checks that encode the Agentomics-ML contracts. Use them instead of writing your own checks for these rules; write extra checks only for what they do not cover (for example entity overlap found during exploration).

## Running them

`<validators>` is the absolute path of that `scripts/` folder. The coordinator resolves it once at intake, records it in the brief and repeats it in every assignment. Run each script with the run's Python, which needs `numpy`, `pandas` and `scikit-learn` (plus `scipy` for regression):

```text
python <validators>/<script>.py --help
```

Every script prints a JSON report to stdout: `{"tool", "ok", "checks": [{"check", "ok", "detail"}], "data"}`. Exit code `0` means every check passed, `1` means at least one failed, `2` means the arguments were wrong. Save the report in the attempt directory (for example `checks/split.json`) and cite it in `result.md`. A failed check is a failed criterion: fix the cause and rerun. Never edit a report or skip a check.

`smoke_train.py`, `check_inference.py` and `check_export.py` execute generated code. Pass `--python <interpreter>` when the run uses a separate environment, and `--timeout` within the per-command limit.

## Worker runs

The worker runs these before writing `result.md`, and saves the reports.

| Stage | Script | Arguments |
| --- | --- | --- |
| split | `check_split.py` | `--split-dir <attempt>/split --dataset-dir <dataset>` |
| design-model | `check_architecture.py` | `"<architecture>"` |
| train | `check_scripts.py` | `--train-script <attempt>/train.py --run-root <run>` |
| train | `smoke_train.py` | `--train-script <attempt>/train.py --mini-train <mini_train>` |
| train | `check_architecture.py` | `"<trained_architecture>"` |
| infer | `check_inference.py` | `--inference-script <attempt>/inference.py --artifacts-dir <training_artifacts> --split-dir <mini_train> --dataset-dir <dataset>` |
| infer | `check_scripts.py` | `--inference-script <attempt>/inference.py --run-root <run>` |
| evaluate | `check_predictions.py` | `--predictions <file> --labels <split>/labels.csv --dataset-dir <dataset>` |
| evaluate | `compute_metrics.py` | `--predictions <file> --labels <split>/labels.csv --dataset-dir <dataset> --split <split> --output <attempt>/metrics_<split>.json` |

## Coordinator runs

The coordinator runs the dataset, selection, export and final-evaluation checks itself, and reruns the worker's checks before accepting a stage.

| When | Script | Arguments |
| --- | --- | --- |
| After dataset preparation | `check_dataset.py` | `--dataset-dir <run>/dataset --reserved <run>/reserved/test` |
| Before intake, on a user's raw Agentomics-format dataset (optional) | `check_dataset.py` | `--raw --dataset-dir <source> --task-type <type>` |
| Accepting split, design-model, train, infer | the worker's scripts | same arguments as the worker |
| Accepting evaluate | `compute_metrics.py` | the worker's arguments plus `--expect <attempt>/metrics.json` |
| After each accepted evaluation | `compare_best.py` | `--metric <M> --dataset-dir <dataset> --candidate <metrics.json> --candidate-split split-N [--best best/metrics.json --best-split split-K]` |
| Before replacing `best/` | `check_export.py` | `--export-dir <run>/best-staging --validation-split <split>/validation --evaluated-predictions <file> --dataset-dir <dataset>` |
| Final held-out evaluation | `check_inference.py`, then `compute_metrics.py --split test` | `--inference-script best/model_inference/inference.py --artifacts-dir best/model_training/training_artifacts --split-dir <run>/reserved/test --dataset-dir <dataset> --keep-output final/test_predictions.csv` |

## What they do not do

They check structure, schemas, membership, portability, reproducibility and metric arithmetic. They do not judge leakage between related samples, representation quality or scientific validity, and they do not stop a worker from reading `reserved/`; the test set is protected only by the instruction not to read it.
