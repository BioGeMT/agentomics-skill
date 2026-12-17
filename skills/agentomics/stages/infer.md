# Write inference

You are the `infer` stage worker dispatched by the `agentomics` coordinator. Your assignment file (`assignment.md`) gives every path used below: the run root `<run>`, `<dataset>`, the split folders, `<attempt>` (your attempt directory, the only place you write), `<validators>` (the folder of check scripts), the Python interpreter, and the `result.md` template to fill in.

Read the assignment, brief, accepted plan, split, representation, training result and artifacts, the label map in the brief, and `lessons.md`. Follow the plan's `model_inference_instructions`. Never read `reserved/` or test data.

Write `inference.py` in the attempt directory accepting exactly `--input INPUT_DIRECTORY --output PREDICTIONS_CSV --artifacts-dir ARTIFACTS`. It writes one row per input sample with IDs preserved exactly: for classification `id,prediction,probability_0,...,probability_K-1`, where `prediction` is the integer class ID from the label map and each row's probabilities sum to 1; for regression `id,prediction`. Use the same architecture and the artifacts produced by `train.py` (using GPU if available and beneficial); require `--artifacts-dir` (no default path in the script) and resolve every artifact through the supplied argument. Enumerate samples from `input/` alone; never open `labels.csv`.

Verify directly through the validators (do not run a separate manual dry run first):

1. Run `python <validators>/check_inference.py --inference-script <attempt>/inference.py --artifacts-dir <training_artifacts> --split-dir <mini_train> --dataset-dir <dataset> --keep-output <attempt>/eval_predictions_dry_run.csv` and save its report as `checks/inference.json`. This runs `inference.py` from a fresh working directory, checks the prediction schema and ID set, and writes the dry-run predictions only if all checks pass.
2. Run `python <validators>/compute_metrics.py --predictions <attempt>/eval_predictions_dry_run.csv --labels <mini_train>/labels.csv --dataset-dir <dataset> --split dry_run` and save its report as `checks/dry_run_metrics.json` (a metric computation failure fails the dry run), then delete `<attempt>/eval_predictions_dry_run.csv`.
3. Run `python <validators>/check_scripts.py --inference-script <attempt>/inference.py --run-root <run>` and save its report as `checks/scripts.json` (portability).

All checks must pass. The script must not reference iteration, attempt or split paths, `labels.csv`, `supplementary/` or absolute run paths. More detail: [scripts](../references/scripts.md).

Write `result.md` with output fields `path_to_inference_file`, `inference_summary` and `unresolved_issues`, plus commands, check results and dry-run metrics labelled as mini-train smoke values (not model performance).
