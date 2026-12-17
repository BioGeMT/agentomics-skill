# Run protocol

Version: 2. Implements the full Agentomics iteration loop through soft instructions and bundled Python validators in an existing coding-agent host. The bundle contains Markdown instructions and check scripts under `scripts/`; workers generate and execute run-specific code in the run workspace.

## Scope and intake

Use supplied local training/validation paths and task description. For a named public dataset, record source URL/version, published size/checksum and actual downloaded SHA-256 before use. Download only the files the run needs. Ask for genuinely missing target meaning or access decisions; reuse earlier authorization within scope.

Record in the brief before dispatch: task type, primary metric and direction, run deadline, finalization reserve, maximum iterations, per-command time limit, CPU/GPU/thread/memory/output limits and whether a held-out test set is reserved (yes or no, without putting the held-out source path in `brief.md`). Store the held-out test source path only in coordinator-owned `reserved/source.md` so workers do not see it when reading `brief.md`. When the user gives no limit, start from these defaults for a small CPU run, scale them to the host and the dataset, and record what you chose and why:

| Limit | Default | Reason |
| --- | --- | --- |
| Wall time, including preparation | 90 minutes | Room for a baseline and one or two improvements on a small dataset |
| Finalization reserve | 15 minutes | Held-out evaluation, export check and report must always fit |
| Iterations | at most 3 | A baseline plus evidence-driven changes; more rarely fits the time |
| Repairs per stage | 1 | A second failure usually means the plan is wrong, not the attempt |
| Per training command | 10 minutes | Keeps one training run from consuming the iteration |
| Threads / memory / generated output | 4 / 4 GiB / 1 GiB | Safe on a typical laptop; raise on a larger host |

Record actual enforcement and unavailable measurements. These are defaults for an execution request, not a trigger to start work while the user is only discussing a design.

Use the user's specified provider/model and options when available. Start workers as [delegation](delegation.md) describes. No model fallback is implied. Workers do not delegate. No container, scientific acceptance or paid external compute is included unless the user authorizes it.

## Dataset preparation

The coordinator converts supplied data into the folder contract in [data contract](data-contract.md) before planning, using generated code saved under `preparation/`. Keep the original source unchanged and record public source checksums. Place the public dataset under `dataset/` and any held-out test data under `reserved/`. Workers receive only `dataset/` paths. Test reservation relies on instruction alone: workers can technically read `reserved/`, so instruct them not to and report the boundary as unenforced.

## Records

Choose a fresh run root or resume an explicitly supplied one. Source files and accepted artifacts are read-only by instruction. Shared records are coordinator-owned; each worker writes only its assigned attempt directory.

- `brief.md`: the absolute `validators` path and Python interpreter, task/description, public source inputs, prepared dataset layout, label map, allowed scope, prior decisions, metric/direction, time/resource limits, host/provider/model/options, held-out test reserved (yes/no) and authorization source.
- `state.md`: fields below.
- `preparation/`: conversion code, log and checks.
- `dataset/`: prepared public dataset (`train/`, optional `validation/`, `dataset_metadata.json`, `dataset_description.md`, optional `supplementary/`).
- `reserved/`: coordinator-only until finalization (`source.md` recording held-out source path/checksum, and prepared `test/` split).
- `splits/split-N/`: accepted `train/`, `validation/`, `mini_train/` and `manifest.md` (with membership checksums).
- `iterations/iteration-N/<stage>/attempt-M/`: assignment, generated code/artifacts, logs and `result.md` (for `evaluate`, coordinator-run `evaluate.py` outputs: `eval_predictions_validation.csv`, `eval_predictions_train.csv`, `metrics_validation.json`, `metrics_train.json`, `metrics.json`, `report.json`). Stages: `plan`, `explore`, `split`, `represent`, `design-model`, `train`, `infer`, `evaluate`, `analyze`.
- `best/`: accepted portable export; see [finalization](finalization.md).
- `lessons.md`, `report.md` and `final/`.

Run code, measurements and logs can use Python, CSV or JSON. Raw data and local/private paths stay out of Git.

## State

Use named Markdown fields/tables for: run ID, delegation mode (`subagents` or `single-agent`), contract version, UTC start/deadline/finalization cutoff/update, remaining budget, resource limits, current iteration/stage/attempt, accepted result paths (including winning evaluate `metrics.json` path), active split identity, best pointer and metric, active worker/task ID or none, failures/repairs, unresolved issues and next action.

Statuses: `initialized`, `running`, `finalizing`, `complete`, `partial`, `blocked`, `interrupted`. `complete` requires a valid model, inference check, validation evidence, portable best export and report. Before dispatch persist the assignment and pending worker identity; add the returned identifier at the next supported parent continuation. Follow the host tool's completion instructions; do not poll tools that tell the parent to end its turn and await a wakeup.

At stop/deadline cancel outstanding work through host tools, confirm exit where possible and record uncertainty if not. Inspect a worker result before acceptance; files merely existing is not success. On resume check ownership and files before replacement dispatch, retain the original deadline and reuse accepted stages only with unchanged dependencies.

## Evidence

Read [handoffs](handoffs.md) for assignment/result fields, [data contract](data-contract.md) for datasets and splits, [scripts](scripts.md) for training/inference interfaces and metrics, and [finalization](finalization.md) for selection, export and reporting. Report actual measured observations and keep unresolved assumptions explicit. Host runtime permissions are not enforced by these instructions.
