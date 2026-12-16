# Validators

The `scripts/` folder of the `agentomics` skill holds executable checks that encode the Agentomics contracts. Use them instead of writing your own checks for these rules; write extra checks only for what they do not cover (for example entity overlap found during exploration or any `unverified_inputs` reported by `check_split.py`).

## Running them

`<validators>` is the absolute path of that `scripts/` folder. The coordinator resolves it once at intake, records it in the brief and repeats it in every assignment. Run each script with the run's Python, which needs `numpy`, `pandas` and `scikit-learn` (plus `scipy` for regression):

```text
python <validators>/<script>.py --help
```

Every script prints a JSON report to stdout: `{"tool", "ok", "checks": [{"check", "ok", "detail"}], "data"}`. Exit code `0` means every check passed, `1` means at least one failed, `2` means the arguments were wrong. Save the report in the attempt directory (for example `checks/split.json`) and cite it in `result.md`. A failed check is a failed criterion: fix the cause and rerun. Never edit a report or skip a check.

`smoke_train.py`, `check_inference.py`, `evaluate.py`, `export_best.py` and `check_export.py` execute generated code with `PYTHONDONTWRITEBYTECODE=1`. Pass `--python <interpreter>` when the run uses a separate environment, and `--timeout` within the per-command limit.

## Worker runs

The worker runs these before writing `result.md`, and saves the reports.

| Stage | Script | Arguments |
| --- | --- | --- |
| split | `check_split.py` | `--split-dir <attempt>/split --dataset-dir <dataset>` |
| design-model | `check_architecture.py` | `"<architecture>"` |
| train | `smoke_train.py` | `--train-script <attempt>/train.py --mini-train <mini_train> --smoke-only` (before full training) |
| train | `check_scripts.py` | `--train-script <attempt>/train.py --run-root <run>` |
| train | `check_architecture.py` | `"<trained_architecture>"` |
| infer | `check_inference.py` | `--inference-script <attempt>/inference.py --artifacts-dir <training_artifacts> --split-dir <mini_train> --dataset-dir <dataset> --keep-output <attempt>/eval_predictions_dry_run.csv` |
| infer | `compute_metrics.py` | `--predictions <attempt>/eval_predictions_dry_run.csv --labels <mini_train>/labels.csv --dataset-dir <dataset> --split dry_run` |
| infer | `check_scripts.py` | `--inference-script <attempt>/inference.py --run-root <run>` |

## Coordinator runs

The coordinator runs dataset checks, deterministic evaluation, selection, export and final-evaluation checks itself, and reruns the worker's checks before accepting a stage.

| When | Script | Arguments |
| --- | --- | --- |
| Before preparation, on the staged raw dataset | `check_dataset.py` | `--raw --dataset-dir <staged> --task-type <type>` |
| After dataset preparation | `check_dataset.py` | `--dataset-dir <run>/dataset` (add `--reserved <run>/reserved/test` only when held-out test data exists) |
| Accepting split | `check_split.py`, then `store_split.py` | `--split-dir <attempt>/split --dataset-dir <dataset>`, then `store_split.py --source-split <attempt>/split --dest-split <run>/splits/split-N --dataset-dir <dataset>` |
| Accepting design-model | `check_architecture.py` | `"<architecture>"` |
| Accepting train | `check_scripts.py`, `smoke_train.py` (without `--smoke-only`), `check_architecture.py` | same paths as worker; full `smoke_train.py` verifies `training_artifacts/` has no leftovers |
| Accepting infer | `check_scripts.py`, `check_inference.py` | same paths as worker (without `--keep-output`) |
| Evaluation stage (no worker) | `evaluate.py` | `--inference-script <attempt>/inference.py --artifacts-dir <training_artifacts> --split-dir <split> --dataset-dir <dataset> --output-dir <run>/iterations/iteration-N/evaluate/attempt-1` |
| After each accepted evaluation | `compare_best.py` | `--metric <M> --dataset-dir <dataset> --candidate <eval>/metrics.json --candidate-split split-N [--best best/metrics.json --best-split split-K]` |
| Publishing a new `best/` | `export_best.py` (runs `check_export.py` internally) | `--train-dir <train_attempt> --infer-dir <infer_attempt> --metrics <eval>/metrics.json --evaluated-predictions <eval>/eval_predictions_validation.csv --validation-split <split>/validation --dataset-dir <dataset> --best-dir <run>/best --iteration <N> --split-id split-N --metric <M>` (or `--inference-script <infer_attempt>/inference.py` when there are no sibling helpers; add `--mini-train <split>/mini_train` to also verify portable retraining) |
| Re-checking an existing `best/` | `check_export.py` | `--export-dir <run>/best --validation-split <split>/validation --evaluated-predictions <eval>/eval_predictions_validation.csv --dataset-dir <dataset>` (add `--mini-train <split>/mini_train` to also verify retraining) |
| Final held-out evaluation | `check_inference.py`, then `compute_metrics.py --split test` | `--inference-script best/model_inference/inference.py --artifacts-dir best/model_training/training_artifacts --split-dir <run>/reserved/test --dataset-dir <dataset> --keep-output final/test_predictions.csv` |

## What they do not do

They check structure, schemas, membership, portability, reproducibility and metric arithmetic. They do not judge leakage between related samples, representation quality or scientific validity, and they do not stop a worker from reading `reserved/`; the test set is protected only by the instruction not to read it.
