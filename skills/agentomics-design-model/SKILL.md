---
name: agentomics-design-model
description: "Stage worker for the agentomics skill: chooses the model architecture and hyperparameters for the accepted representation, task and resource budget. Use only when dispatched by the agentomics coordinator with an assignment file; for a direct user request use the agentomics skill instead."
license: MIT
metadata:
  credits: "Adapted from palexiou/agentomics-distill@6c1751b by Panagiotis Alexiou; validators and packaging by BioGeMT"
---

# Choose the model

Run this skill only as a stage worker dispatched by the `agentomics` coordinator. Your prompt names an `assignment.md`; if it does not, stop and tell the user to start with the `agentomics` skill. The assignment gives every path used below: the run root `<run>`, `<dataset>`, the split folders, `<attempt>` (your attempt directory, the only place you write), `<validators>` (the folder of check scripts), the Python interpreter, and the `result.md` template to fill in.

Read the assignment, brief, accepted plan, exploration, split result, representation, `lessons.md` and prior iteration results supplied by the coordinator. Follow the plan's `model_architecture_instructions`. This stage writes a decision record; training implements it.

Write `design.md` with three output fields:

- `architecture_description`: model family and structure, loss/objective, how class imbalance or target scale is handled, and, for a model trained in rounds or epochs, the early-stopping signal and how the best checkpoint is chosen. State whether validation data is used for that or kept for reporting only; either is acceptable when the plan says so and you say which.
- `hyperparameters`: concrete values and any bounded search (grid size, budget), with seeds.
- `architecture`: the planned architecture in the Agentomics notation, for example `cnn` or `ensemble(random_forest, hybrid(cnn, transformer))`. A family is one of the names `check_architecture.py --help` lists, or `other`. Use `ensemble(...)` when the members are trained separately and their predictions are combined, and `hybrid(...)` when they are parts of one model trained as a whole; each needs at least 2 members. A random forest or gradient boosted trees model is a family, not an ensemble. Run `python <validators>/check_architecture.py "<architecture>"`, save the report as `checks/architecture.json` and record the canonical form it prints.

Estimate training time and memory from data size and the representation, and keep the full training command within the per-command limit and the threads/memory limits. Prefer a model that will finish and expose problems quickly over one that may not finish. Declare package requirements. In later iterations, explain how the design responds to prior validation and prediction-analysis evidence.

Do not train. Finish with `result.md`.
