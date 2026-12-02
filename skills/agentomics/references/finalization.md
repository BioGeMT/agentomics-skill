# Selection, export and reporting

## Best-model selection

After a successful evaluation the coordinator decides whether the iteration is the new best:

- No `validation/<primary metric>` value: not best. A training score alone never qualifies.
- No current best: best.
- Different split identity from the current best: best, without comparing scores. Older results remain history.
- Same split: best only on strict improvement in the configured direction. Ties keep the existing best.

Only iterations whose evaluation succeeded are eligible. A failed prediction analysis does not remove eligibility.

## Portable export

Stage a new export in `best-staging/`, check it, then replace `best/`:

- `model_training/train.py` and `model_training/training_artifacts/` copied as regular files from the accepted train attempt.
- `model_inference/inference.py` from the accepted infer attempt.
- `runtime_info/`: Python version, installed package list (for example `pip freeze`), platform and CPU/GPU information.
- `manifest.md`: iteration, split identity, metric name/direction/value, source attempt paths and SHA-256 of every exported file.

Check the staged copy with `check_export.py` (see [validators](validators.md)): it runs the exported `inference.py` from a fresh working directory on the validation input and requires identical IDs and classes and probabilities or values within `1e-9`, and checks the layout and manifest checksums. Exclude caches and transient content. On failure keep the previous `best/` and record the failure.

## Lessons

After each stage the coordinator updates `lessons.md` when the attempt shows a crash, an incorrect result, substantial wasted work, context bloat, or a problem caught before damage that another worker could easily miss. Write short bullets that say what to do or avoid and why, keeping the triggering condition (data property, library, input size). Exclude typos, experiment rankings, plans, things already in the instructions, provider outages and unobserved claims. Merge duplicates; remove a lesson only when evidence contradicts it. Reference a file only if it contains working code that helps apply the lesson, as iteration, stage and filename. Pass `lessons.md` to every subsequent worker.

## Final held-out evaluation

When iterations stop, and only for the final `best/` export: run `check_inference.py --inference-script best/model_inference/inference.py --artifacts-dir best/model_training/training_artifacts --split-dir reserved/test --dataset-dir dataset --keep-output final/test_predictions.csv`, then `compute_metrics.py --split test` on those predictions to compute all task metrics against `reserved/test/labels.csv` and save them under `final/`. Do not tune, re-select or rerun iterations after seeing test results. If no test data exists, state that.

## Report

Write `report.md` with:

- Outcome and run status, task, dataset identity and prepared layout.
- Iteration table: iteration, split identity, trained architecture (canonical notation), validation metrics, best flag, status/failure.
- Best model: representation, planned and trained architecture, training summary, validation and test metrics, artifact paths and checksums.
- How to run inference with the export, using the exact command and required environment.
- Prediction-analysis findings for the best iteration.
- Time used per stage, provider/model, cost if measurable (otherwise unknown).
- Limitations: always state that this run used the Agentomics skills, not Agentomics-ML, so nothing was enforced: code ran without a sandbox, the iteration, time and cost limits were instructions, validators ran only where their reports are cited, and the test data was protected only by an instruction not to read it. State the delegation mode; in single-agent mode, add that every stage and its checks ran in one context, without separate workers. Then: leakage risks not excluded by ID checks, small-run variance, untested behaviors. Metrics describe this run; they are not scientific acceptance.

Link every number to the file it came from.
