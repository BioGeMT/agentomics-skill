---
name: agentomics-split
description: "Stage worker for the agentomics skill: creates the train, validation and mini-train split folders, checks them with check_split.py and records the splitting strategy. Use only when dispatched by the agentomics coordinator with an assignment file; for a direct user request use the agentomics skill instead."
license: MIT
metadata:
  credits: "Adapted from palexiou/agentomics-distill@6c1751b by Panagiotis Alexiou; validators and packaging by BioGeMT"
---

# Split the data

Run this skill only as a stage worker dispatched by the `agentomics` coordinator. Your prompt names an `assignment.md`; if it does not, stop and tell the user to start with the `agentomics` skill. The assignment gives every path used below: the run root `<run>`, `<dataset>`, the split folders, `<attempt>` (your attempt directory, the only place you write), `<validators>` (the folder of check scripts), the Python interpreter, and the `result.md` template to fill in.

Read the assignment, brief, accepted plan and exploration, and `<dataset>/dataset_metadata.json`. Each split folder holds exactly `input/` and `labels.csv` (`id,numeric_label`), and its `input/` has the same top-level entries as `<dataset>/train/input/`. Never read `reserved/` or any test data.

If the assignment names an existing accepted split and the plan gives no reason to change it, return that split's paths and strategy unchanged; do not create new folders.

Otherwise write a split script in the attempt directory and create `train/`, `validation/` and `mini_train/` in a subfolder `<attempt>/split/` that holds nothing else (the check rejects other files beside them):

- If the dataset supplies `validation/`, keep train and validation as supplied and create only `mini_train/`.
- Otherwise choose a validation set that represents new unseen data for the task. Use the exploration's group, entity, time or duplicate findings; a random stratified split is acceptable only when those findings do not indicate related samples crossing the boundary, or when you state the remaining risk explicitly. For classification, every class appears in validation.
- `mini_train/` takes exactly `min(100, available)` samples per class from train (classification) or `min(100, train size)` samples (regression).
- Use a fixed seed and record it.
- Write each `labels.csv` as a new file with the prepared header. Write each split's `input/` with only that split's samples, preserving the `input/` interface and the ID-to-data mapping. Link unchanged per-sample files instead of copying them; write a filtered copy only where a shared file such as `data.csv` must be subset.

Run `python <validators>/check_split.py --split-dir <attempt>/split --dataset-dir <dataset>` and save its JSON report; fix the split until it passes. It verifies folder names, the `input/` interface, labels, that each `input/` holds exactly its split's samples, train/validation disjointness, labels unchanged from the source, mini-train membership and counts, all classes in validation, and linked rather than copied sample files. Also measure and report entity overlap between train and validation where exploration identified related samples (for example shared sequences).

Write `result.md` with output fields `train_path`, `val_path`, `mini_train_path`, `splitting_strategy` (method, seed, sizes per class, rationale, residual leakage risk), plus membership file SHA-256s and the `check_split.py` report. The coordinator stores accepted splits under `splits/`. More detail: [data contract](../agentomics/references/data-contract.md).
