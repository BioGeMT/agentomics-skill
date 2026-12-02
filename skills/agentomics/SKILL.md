---
name: agentomics
description: Develops a supervised machine-learning model (classification or regression, biomedical or other data) by running the Agentomics iteration loop of plan, explore, split, represent, design, train, infer, evaluate and analyze. Coordinates one subagent per stage, checks each stage with bundled Python validators, keeps run records, exports the best model and writes a report. Use when the user gives a dataset and wants a model trained, or asks in everyday terms such as "train a classifier on data.csv", "build a model to predict this column" or "which model works best on my data", or asks for Agentomics. Not for explaining ML concepts, reviewing or debugging an existing model, or discussing a design without running it.
license: MIT
compatibility: Needs a shell and Python 3.10+ with numpy, pandas and scikit-learn (scipy for regression). Works best on a host that can start subagents; without them it runs the stages itself in single-agent mode.
metadata:
  credits: "Adapted from palexiou/agentomics-distill@6c1751b by Panagiotis Alexiou; validators and packaging by BioGeMT"
---

# Agentomics

Develop a robust model that generalizes to new unseen data. You are the coordinator: you own intake, dataset preparation, run state, ordered delegation, acceptance checks, retries, budget, best-model selection, lessons, final test evaluation and the report. Each stage is done by a separate worker, a subagent that follows one stage skill and writes only in its own attempt directory. On a host without subagents you do each stage yourself in single-agent mode (see [delegation](references/delegation.md)).

These skills are instructions, not the Agentomics-ML program: nothing here is sandboxed or enforced, so keep to the limits and run every check yourself, and tell the user at intake that generated code will run on their machine with your permissions.

Use the requested provider/model for workers when supplied; if it or a required tool is unavailable, report it without silently substituting another.

## Checklist

Copy this into `state.md` and keep it current:

```text
- [ ] 1. Intake: brief.md, state.md, product-manifest.md; tools and validators path confirmed
- [ ] 2. Dataset prepared; check_dataset.py passes
- [ ] 3. Iteration N: plan, explore, split, represent, design-model, train, infer, evaluate, analyze
        (for each: assignment written, worker dispatched, result inspected, checks rerun, accepted or repaired once)
- [ ] 4. After each evaluation: compare_best.py; new best exported only when check_export.py passes
- [ ] 5. Repeat 3 and 4 until the budget reserve, iteration limit or a user stop
- [ ] 6. Final held-out evaluation on best/ only
- [ ] 7. report.md written; final status set
```

## References

Each file is one step away from here; read it in full when its step begins.

| Read | When |
| --- | --- |
| [run protocol](references/run-protocol.md) | Before intake: limits, run folders, state fields |
| [delegation](references/delegation.md) | Before intake: how to start a worker on this host |
| [data contract](references/data-contract.md) | Dataset preparation and split acceptance |
| [handoffs](references/handoffs.md) | Before the first assignment: assignment and result fields, acceptance |
| [validators](references/validators.md) | Before the first check: every script and its command |
| [scripts](references/scripts.md) | Accepting train and infer: script interfaces, schema, metrics |
| [finalization](references/finalization.md) | Best-model selection, export, final evaluation, report |

## 1. Intake

Resolve dataset path, task type and target description, primary metric and direction, output root, time/resource limits, maximum iterations, held-out test source and the worker model. Carry forward the user's decisions and record defaults you applied. Reserve test data.

Create `brief.md`, `state.md` and `product-manifest.md`. Confirm delegation, filesystem, shell and Python tools; record Python and package versions.

Resolve the absolute path of this skill's `scripts/` folder once, confirm it with `python <validators>/check_dataset.py --help`, and record it in the brief as `validators`, with the Python interpreter. Every assignment repeats both, so workers never search for them. If Python is missing, stop and report `blocked`.

Confirm that the nine stage skills in the table under step 3 exist beside this one, as `../agentomics-<stage>/SKILL.md`. If any is missing, stop with `blocked`, name the missing skills and tell the user to reinstall the full set (`npx skills add BioGeMT/agentomics-skill`); never improvise a stage without its skill.

If the host has no tool to start a subagent, use single-agent mode as [delegation](references/delegation.md) describes: record `mode: single-agent` in the brief and state, and tell the user before preparing the dataset. Otherwise record `mode: subagents`.

## 2. Dataset

First lay the source rows out unchanged in the raw folder form (`id,label` labels) and run `python <validators>/check_dataset.py --raw --dataset-dir <staged> --task-type <type>`. If it fails, stop with status `blocked`, report every finding and ask the user how to resolve each; never drop, deduplicate or relabel rows yourself. Then prepare the dataset following the data contract with generated code. Run `python <validators>/check_dataset.py --dataset-dir <run>/dataset --reserved <run>/reserved/test` until it passes, then record the label map and prepared layout in the brief.

## 3. Iteration loop

For iteration `N = 0, 1, ...` run the stages in order, one worker at a time. For each stage:

1. Write `assignment.md` in a new attempt directory, with the fields in handoffs. Say in it that the stage skill wins where it and the plan disagree.
2. Dispatch the worker with the stage skill's absolute path and the assignment path, or in single-agent mode follow that stage skill yourself.
3. Wait through the host's completion mechanism; do not poll.
4. Read `result.md` and its evidence, then rerun the checks in the table yourself.
5. Accept, or give one precise repair in a new attempt directory.
6. Update `state.md` and `lessons.md`.

| Stage | Skill | Accept when |
| --- | --- | --- |
| plan | [agentomics-plan](../agentomics-plan/SKILL.md) | Concrete instructions for every stage, feasible budget, evidence-linked changes |
| explore | [agentomics-explore](../agentomics-explore/SKILL.md) | Five output fields, numbers backed by executed code, exact ID mapping |
| split | [agentomics-split](../agentomics-split/SKILL.md) | `check_split.py` passes on your rerun; strategy and residual leakage risk are reasonable |
| represent | [agentomics-represent](../agentomics-represent/SKILL.md) | Train-only fitting, inference reproducibility, compatible with the split interface |
| design-model | [agentomics-design-model](../agentomics-design-model/SKILL.md) | Architecture and hyperparameters fit the remaining time and resources; `check_architecture.py` passes on your rerun |
| train | [agentomics-train](../agentomics-train/SKILL.md) | `check_scripts.py --train-script`, `smoke_train.py` and `check_architecture.py` on `trained_architecture` pass on your rerun; full-train artifacts exist |
| infer | [agentomics-infer](../agentomics-infer/SKILL.md) | `check_scripts.py --inference-script` and `check_inference.py` on `mini_train` pass on your rerun |
| evaluate | [agentomics-evaluate](../agentomics-evaluate/SKILL.md) | `compute_metrics.py --expect <worker's metrics.json>` matches within `1e-9` |
| analyze | [agentomics-analyze-predictions](../agentomics-analyze-predictions/SKILL.md) | Findings cite saved predictions; no reinference or retraining |

On iteration 0 every stage runs. In later iterations the plan may reuse exploration or the existing split; record reuse by referencing the accepted result instead of dispatching a worker. Store an accepted new split by copying the worker's `<attempt>/split/` to `splits/split-N/` with a manifest, and rerun `check_split.py` on the copy. Pass each worker the accepted predecessor result paths listed in handoffs, plus `lessons.md`.

A stage that fails after one repair ends the iteration; record it and continue with the next iteration if budget remains and the cause is recoverable. A failed prediction analysis does not end the iteration. Missing data, access or tools is `blocked`.

## 4. Best model

After a successful evaluation run `compare_best.py`. If it reports a new best, stage the export as finalization describes and replace `best/` only when `check_export.py` passes; on failure keep the previous best.

## 5. Stopping

Before each dispatch compare the remaining time with the stage's needs and the finalization reserve. Stop launching stages when the reserve is reached, the iteration limit is met, or the user stops the run. Cancel outstanding workers through host tools.

## 6. Finalization

Set `finalizing`, run the final held-out evaluation on `best/` only, write `report.md` as finalization describes, and set the final status: `complete` with a checked best export and report, `partial` when the budget ended without one, `blocked` or `interrupted` as applicable. Return links to the report, best manifest, metrics and blockers.

## Resuming

If interrupted, reconcile state with result files and active workers before resuming. Reuse accepted results only when their dependencies match. Keep the original deadline; an expired run needs a user extension. Never create a duplicate worker while the old one may be active.
