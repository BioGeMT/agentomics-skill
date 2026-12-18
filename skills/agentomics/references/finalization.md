# Selection, export and reporting

## Best-model selection

After a successful evaluation the coordinator decides whether the iteration is the new best using `compare_best.py`:

- No finite `validation/<primary metric>` value: not best. A training score alone never qualifies.
- No current best: best.
- Different split identity from the current best: best, without comparing scores. Older results remain history.
- Same split: best only on strict improvement in the configured direction. Ties keep the existing best.

Only iterations whose evaluation succeeded are eligible. A failed prediction analysis does not remove eligibility.

## Portable export

Use `export_best.py` (see [validators](validators.md)) to stage, verify and publish `best/` (replacing any prior export via a sibling backup and restoring it on failure):

- `model_training/train.py`, `model_training/training_artifacts/` and any sibling helper or copied supplementary files imported/used by `train.py`, copied as regular files from the accepted train attempt (excluding `assignment.md`, `result.md`, `train.log`, `checks/`, `smoke_artifacts/` and caches).
- `model_inference/inference.py` and any sibling helper or copied supplementary files from the accepted infer attempt (excluding `assignment.md`, `result.md`, `checks/`, `eval_predictions_dry_run.csv` and caches).
- `metrics.json` copied from the winning evaluation attempt's `metrics.json` (used by future `compare_best.py --best best/metrics.json --best-split <split>` calls).
- `runtime_info/`: Python version, installed package list (`pip freeze`) and platform information.
- `manifest.md`: iteration, split identity, metric name/direction/value, source attempt paths and exact `<relative path>: <SHA-256>` entries for every exported file (excluding `manifest.md` itself).

`export_best.py` verifies `metrics.json` against `--evaluated-predictions` and checks the staged copy with `check_export.py` before replacing `best/`: it checks the layout, rejects symlinks and caches, verifies every exported file's exact path-to-SHA-256 pair in `manifest.md` (with no missing, stale or duplicate entries), runs the exported `inference.py` from a fresh working directory on the validation input (requiring identical IDs and classes and probabilities or values within the export tolerance, `1e-5` default), and re-verifies that running exported code did not modify or dirty the export. Pass `--mini-train <split>/mini_train` to also smoke-verify that exported `model_training/train.py` retrains cleanly from a fresh working directory; without `--mini-train`, `best/` guarantees portable inference and preserves `train.py` for provenance. On failure `export_best.py` keeps the previous `best/` untouched and returns exit code 1 (refusing to overwrite a non-export directory). If interrupted mid-rename, restore the sibling `.best-previous-*` backup directory.

## Lessons

After each stage the coordinator updates `lessons.md` when the attempt shows a crash, an incorrect result, substantial wasted work, context bloat, or a problem caught before damage that another worker could easily miss. Write short bullets that say what to do or avoid and why, keeping the triggering condition (data property, library, input size). Exclude typos, experiment rankings, plans, things already in the instructions, provider outages and unobserved claims. Merge duplicates; remove a lesson only when evidence contradicts it. Reference a file only if it contains working code that helps apply the lesson, as iteration, stage and filename. Pass `lessons.md` to every subsequent worker.

## Final held-out evaluation

When iterations stop, and only for the final `best/` export: run `check_inference.py --inference-script best/model_inference/inference.py --artifacts-dir best/model_training/training_artifacts --split-dir reserved/test --dataset-dir dataset --keep-output final/test_predictions.csv`, then `compute_metrics.py --split test` on those predictions to compute all task metrics against `reserved/test/labels.csv` and save them under `final/`. Do not tune, re-select or rerun iterations after seeing test results. If no test data exists, state that.

## Report

Write `report.md` with:

- Outcome and run status, task, dataset identity and prepared layout.
- Iteration table: iteration, split identity, trained architecture (canonical notation), validation sample count (`Val. n`), validation metrics, primary-metric change vs. previous iteration (omitted when the split changes), best flag, status/failure.
- Best model: representation, planned and trained architecture, training summary, validation and test metrics, artifact paths and checksums.
- How to run inference with the export, using the exact command and required environment.
- Prediction-analysis findings for the best iteration.
- Time used per stage, provider/model, cost if measurable (otherwise unknown).
- Limitations: always state that this run used the Agentomics skill, not the Agentomics CLI/app, so nothing was enforced: code ran without a sandbox, the iteration, time and cost limits were instructions, validators ran only where their reports are cited, and the test data was protected only by an instruction not to read it. State the delegation mode; in single-agent mode, add that every stage and its checks ran in one context, without separate workers. Then: leakage risks not excluded by ID checks, small-run variance, untested behaviors. Metrics describe this run; they are not scientific acceptance.

Link every number to the file it came from.
