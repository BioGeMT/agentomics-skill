---
name: agentomics-train
description: "Stage worker for the agentomics skill: writes and runs train.py, producing portable training artifacts from the full training split after a mini-train smoke check. Use only when dispatched by the agentomics coordinator with an assignment file; for a direct user request use the agentomics skill instead."
license: MIT
metadata:
  credits: "Adapted from palexiou/agentomics-distill@6c1751b by Panagiotis Alexiou; validators and packaging by BioGeMT"
---

# Train the model

Run this skill only as a stage worker dispatched by the `agentomics` coordinator. Your prompt names an `assignment.md`; if it does not, stop and tell the user to start with the `agentomics` skill. The assignment gives every path used below: the run root `<run>`, `<dataset>`, the split folders, `<attempt>` (your attempt directory, the only place you write), `<validators>` (the folder of check scripts), the Python interpreter, and the `result.md` template to fill in.

Read the assignment, brief, accepted plan, split, representation, design and `lessons.md`. Follow the plan's `model_training_instructions`. Never read `reserved/` or test data.

1. Write `train.py` directly in the attempt directory, implementing the representation and design. It accepts exactly `--train-data TRAIN_SPLIT --validation-data VALIDATION_SPLIT --artifacts-dir ARTIFACTS`, where the split arguments are folders holding `input/` and `labels.csv`. Fit every transformation on the training split only, apply the early stopping and checkpoint choice the design specifies (none for a closed-form or fixed-round model), and print progress at epoch or round boundaries with the validation value of the primary metric. Install any missing declared package into the run's Python environment only, and record it.
2. Smoke-check on mini-train: run `train.py --train-data <mini_train> --validation-data <mini_train> --artifacts-dir <attempt>/smoke_artifacts`. Fix failures before continuing. Delete `smoke_artifacts/` afterwards.
3. Train on the full split: `train.py --train-data <train> --validation-data <validation> --artifacts-dir <attempt>/training_artifacts`, within the per-command time limit and thread limit. Save stdout/stderr to `train.log` and record exit status, wall time and peak memory if measurable.
4. Run `python <validators>/check_scripts.py --train-script <attempt>/train.py --run-root <run>` and `python <validators>/smoke_train.py --train-script <attempt>/train.py --mini-train <mini_train>`; both must pass. Save their JSON reports. They check the file layout, flags, portability, symlinks and caches, rerun training on mini-train from a fresh directory and reject leftover artifacts. Also confirm the model file exists and that `training_artifacts/` holds only what inference needs (model, tokenizers, fitted preprocessing, small metadata): no caches, split tensors, downloaded packages or foundation-model weights.

If the intended model cannot be implemented or trained (missing package, insufficient memory, timeout), say what went wrong in `unresolved_issues`; do not silently substitute a different model unless the design allows a fallback.

Write `result.md` with output fields `path_to_train_file`, `path_to_model_file`, `path_to_artifacts_dir`, `training_summary` (implementation summary, no metrics), `trained_architecture` (the architecture you actually trained, in the notation of the design's `architecture`, which may differ from the plan; check it with `python <validators>/check_architecture.py` and save the report as `checks/architecture.json`) and `unresolved_issues`, plus commands, logs and artifact SHA-256s. Remove temporary caches before finishing. More detail: [scripts](../agentomics/references/scripts.md).
