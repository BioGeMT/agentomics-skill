---
name: agentomics-evaluate
description: "Stage worker for the agentomics skill: runs the accepted inference script on the validation and training splits, checks the predictions and computes task metrics, as a fixed procedure with no modeling decisions. Use only when dispatched by the agentomics coordinator with an assignment file; for a direct user request use the agentomics skill instead."
license: MIT
metadata:
  credits: "Adapted from palexiou/agentomics-distill@6c1751b by Panagiotis Alexiou; validators and packaging by BioGeMT"
---

# Evaluate on validation

Run this skill only as a stage worker dispatched by the `agentomics` coordinator. Your prompt names an `assignment.md`; if it does not, stop and tell the user to start with the `agentomics` skill. The assignment gives every path used below: the run root `<run>`, `<dataset>`, the split folders, `<attempt>` (your attempt directory, the only place you write), `<validators>` (the folder of check scripts), the Python interpreter, and the `result.md` template to fill in.

Read the assignment, brief, split, training and inference results. This stage is deterministic: do not change the model, scripts or splits. Never read `reserved/` or test data.

For `validation` then `train`:

1. Run `inference.py --input <split>/input --output <attempt>/eval_predictions_<split>.csv --artifacts-dir <training_artifacts>` from the attempt directory. Save stdout/stderr and exit status.
2. Run `python <validators>/check_predictions.py --predictions <file> --labels <split>/labels.csv --dataset-dir <dataset>`; it must pass.
3. Run `python <validators>/compute_metrics.py --predictions <file> --labels <split>/labels.csv --dataset-dir <dataset> --split <split> --output <attempt>/metrics_<split>.json`, then merge both splits into `metrics.json` as `{"<split>/<METRIC>": value}` which holds only those metric keys. Record the scikit-learn version in `result.md`, not in `metrics.json`.

If inference or checks fail on either split, report `failed` with the error; do not repair the model or scripts here. A metric that cannot be computed is reported unavailable with the reason.

Write `result.md` with output fields `metrics` and `status`, the prediction-file and `metrics.json` SHA-256s, commands and logs. Leave `is_new_best` to the coordinator.
