---
name: agentomics-plan
description: "Stage worker for the agentomics skill: plans the next experiment iteration from the run brief, previous validation results and remaining budget. Use only when dispatched by the agentomics coordinator with an assignment file; for a direct user request use the agentomics skill instead."
license: MIT
metadata:
  credits: "Adapted from palexiou/agentomics-distill@6c1751b by Panagiotis Alexiou; validators and packaging by BioGeMT"
---

# Plan the iteration

Run this skill only as a stage worker dispatched by the `agentomics` coordinator. Your prompt names an `assignment.md`; if it does not, stop and tell the user to start with the `agentomics` skill. The assignment gives every path used below: the run root `<run>`, `<dataset>`, the split folders, `<attempt>` (your attempt directory, the only place you write), `<validators>` (the folder of check scripts), the Python interpreter, and the `result.md` template to fill in.

Read the supplied brief, dataset description, accepted prior results and `lessons.md`. Work only on the assigned planning task. Limits and the remaining allowance are in the brief and assignment; if they are missing, report `blocked`. Use the supplied metadata/history; raw-data exploration and experimental tool use belong to later workers. File reads/writes for this plan are permitted.

For the first iteration, choose a feasible baseline that can expose data/implementation problems quickly. For later iterations, distinguish model deficiencies from data/measurement failures; propose one coherent change supported by validation/error evidence. Preserve the primary metric, test reservation and split policy. Do not claim a better score before execution.

Write `plan.md` with the iteration objective, intended representation/model direction, dependencies, and a feasible resource allocation. Give concrete instructions under these upstream field names: `data_exploration_instructions`, `data_split_instructions`, `data_representation_instructions`, `model_architecture_instructions`, `model_training_instructions`, `model_inference_instructions`, `prediction_exploration_instructions`, and optional `other_instructions`. Identify reused artifacts by exact iteration and filename instead of vague references to “previous” work. Carry forward known ID mapping and supplementary insights. Use conditional instructions only when a preceding stage's result determines the choice. Instruct each stage only within what its stage skill does: do not ask one stage for another's outputs, and keep stages sequential.

Allocate the remaining allowance across the stages, keeping the coordinator's finalization reserve and room for one bounded repair. Give training a time limit that fits the per-command limit. Favor a working baseline before expensive novelty; do not prescribe a fixed model family for every data type. If the coordinator states a stopping point earlier than prediction analysis, mark later stages as future proposals.

A proposed split change needs a reason, a new identity and reset of score comparability; flag it for the coordinator rather than silently changing the holdout. In later iterations say explicitly whether exploration and the split are reused (name the accepted result) or rerun, and why. Reuse earlier exploration only with referenced matching inputs; an initial run cannot skip unknown data properties. Avoid repeating a failed/non-improving strategy unless new evidence justifies the revision. If no feasible work fits, recommend handoff and explain why. Finish with `result.md` linking the plan; no training or literature search is needed merely to complete this planning stage.
