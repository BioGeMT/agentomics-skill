---
name: agentomics-infer
description: "Stage worker for the agentomics skill: writes a label-free inference.py for the trained model in the required prediction schema and verifies it with a mini-train dry run. Use only when dispatched by the agentomics coordinator with an assignment file; for a direct user request use the agentomics skill instead."
license: MIT
metadata:
  credits: "Adapted from palexiou/agentomics-distill@6c1751b by Panagiotis Alexiou; validators and packaging by BioGeMT"
---

# Write inference

Run this skill only as a stage worker dispatched by the `agentomics` coordinator. Your prompt names an `assignment.md`; if it does not, stop and tell the user to start with the `agentomics` skill. The assignment gives every path used below: the run root `<run>`, `<dataset>`, the split folders, `<attempt>` (your attempt directory, the only place you write), `<validators>` (the folder of check scripts), the Python interpreter, and the `result.md` template to fill in.

Read the assignment, brief, accepted plan, split, representation, training result and artifacts, the label map in the brief, and `lessons.md`. Follow the plan's `model_inference_instructions`. Never read `reserved/` or test data.

Write `inference.py` in the attempt directory accepting exactly `--input INPUT_DIRECTORY --output PREDICTIONS_CSV --artifacts-dir ARTIFACTS`. It writes one row per input sample with IDs preserved exactly: for classification `id,prediction,probability_0,...,probability_K-1`, where `prediction` is the integer class ID from the label map and each row's probabilities sum to 1; for regression `id,prediction`. Use the same architecture and the artifacts produced by `train.py`; require `--artifacts-dir` (no default path in the script) and resolve every artifact through the supplied argument. Enumerate samples from `input/` alone; never open `labels.csv`.

Dry run from a different working directory:

```text
python <attempt>/inference.py --input <mini_train>/input --output <attempt>/eval_predictions_dry_run.csv --artifacts-dir <training_artifacts>
```

Then run each of these with `python <validators>/<script>`: `check_inference.py --inference-script <attempt>/inference.py --artifacts-dir <training_artifacts> --split-dir <mini_train> --dataset-dir <dataset>` (reruns the dry run from a fresh directory and checks the prediction schema and ID set), `compute_metrics.py` on the dry-run predictions (a metric failure fails the dry run) and `check_scripts.py --inference-script <attempt>/inference.py --run-root <run>` (portability). All must pass. Save their reports and delete the dry-run predictions after recording their checksum.

The script must not reference iteration, attempt or split paths, `labels.csv`, `supplementary/` or absolute run paths. More detail: [scripts](../agentomics/references/scripts.md).

Write `result.md` with output fields `path_to_inference_file`, `inference_summary` and `unresolved_issues`, plus commands, check results and dry-run metrics labelled as mini-train smoke values (not model performance).
