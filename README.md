<img src="assets/icon.svg" width="64" height="64" alt="">

# Agentomics agent skills

A distilled [Agentomics](https://github.com/BioGeMT/agentomics-ml) for coding agents (Claude Code, Codex, Gemini CLI, Cursor, Copilot and others). Your agent develops a supervised ML model itself by following the Agentomics loop, with subagents for each stage, persistent run records, a best-model export and a report. Nothing needs Docker or the Agentomics CLI, and nothing is enforced the way it is there: read [how this differs](#how-this-differs-from-agentomics-ml) before relying on a result. The skills follow the open [Agent Skills](https://agentskills.io/specification) format.

| Skill | Role |
| --- | --- |
| [`agentomics`](skills/agentomics/SKILL.md) | Coordinator: intake, dataset preparation, run state, ordered delegation, acceptance checks, retries, budget, best-model selection, final test evaluation and the report |
| [`agentomics-plan`](skills/agentomics-plan/SKILL.md) | Plan the iteration from the brief, prior results and remaining budget |
| [`agentomics-explore`](skills/agentomics-explore/SKILL.md) | Measure data properties and establish the ID-to-sample mapping |
| [`agentomics-split`](skills/agentomics-split/SKILL.md) | Create train, validation and mini-train splits |
| [`agentomics-represent`](skills/agentomics-represent/SKILL.md) | Features and encodings, fitted on training data only |
| [`agentomics-design-model`](skills/agentomics-design-model/SKILL.md) | Architecture and hyperparameters within budget |
| [`agentomics-train`](skills/agentomics-train/SKILL.md) | `train.py` and portable training artifacts |
| [`agentomics-infer`](skills/agentomics-infer/SKILL.md) | Label-free `inference.py` |
| [`agentomics-evaluate`](skills/agentomics-evaluate/SKILL.md) | Validation and training metrics from saved predictions |
| [`agentomics-analyze-predictions`](skills/agentomics-analyze-predictions/SKILL.md) | Where the model succeeds, fails and is biased |

Ask in plain language, for example "Use agentomics to develop a classifier for data/train.csv. Work for up to 90 minutes on CPU and keep the best model, inference code and a report." Or name the skill: `/agentomics` in Claude Code, `$agentomics` in Codex. The stage skills are dispatched by the coordinator and stop if used without an assignment.

## How this differs from Agentomics-ML

These skills are **instructions** that a general coding agent chooses to follow. [Agentomics-ML](https://github.com/BioGeMT/agentomics-ml) (the CLI and desktop app) is a **program** that enforces its rules. The skills copy the workflow and its checks, not the guarantees. Use Agentomics-ML when you need the guarantees; use the skills when you cannot run it, or want the workflow inside the agent you already use.

| | Agentomics-ML (CLI and app) | These skills |
| --- | --- | --- |
| **Safety** | Generated code runs in a Docker container. Your datasets are mounted read-only and the run can write only to its own workspace folder. | No sandbox. Generated code runs on your machine with whatever permissions your agent has. Review what it runs, or run the agent in a container or VM yourself. |
| **Iteration limit** | `--iterations` is enforced by the program. | A number written in the brief. The agent is asked to stop; nothing makes it. |
| **Time limit** | `--timeout` stops the run; each code execution has its own timeout. | The agent is asked to watch the clock. A long worker or a missed check can overrun. |
| **Cost** | A spend limit can be set on a temporary OpenRouter key (`--use-provisioning-key --spend-limit`). | No budget or spend control. Cost is whatever your agent's plan or API key allows; each stage worker used roughly 75k to 110k tokens in our runs. |
| **Validation** | Every step's output must pass its validators before the step can finish; a failure sends the agent back to retry, up to a fixed number of times. | The validators are scripts the agent is told to run. It decides whether to run them, can misread a report, and nothing blocks a stage that skipped one. |
| **Validator code** | The original implementation. | A separate reimplementation written from the Agentomics-ML source. It can lag behind or differ from it; only the metrics are cross-checked in tests. |
| **Context** | Agentomics-ML builds each step's context itself: the system prompt, summarized outputs of earlier steps and the lessons so far. | The host agent's own context, which Agentomics does not control. The coordinator's context fills up over a run, the host may compact it, and earlier instructions can be lost. Workers start from an assignment file to limit this, but what each one reads is its own choice. |
| **Test-set isolation** | The test split is never mounted for the agents; a separate step scores only the best model on it. | Relies on the agent obeying an instruction. The test data sits in `reserved/` on the same disk and workers are told not to read it; nothing prevents them. |
| **Reproducibility** | The run's conda environment is exported with the model. | Whatever Python the agent used, recorded as a package list. |
| **Result** | A working model every time with the recommended settings, per the Agentomics paper. | No such claim. Four evaluation scenarios passed on one host and one model; see [evals](evals/README.md). |

In short: with the skills, the iteration count, the time and cost, the checks and the test-set boundary all depend on the agent doing what it was asked. Treat a result from the skills as a draft to verify, and state which one you used when you report it.

## Validators

[`skills/agentomics/scripts/`](skills/agentomics/scripts) holds executable checks that encode the Agentomics-ML contracts, so stages are accepted on evidence rather than on a worker's word. Each prints a JSON report and exits non-zero when a check fails. See [validators](skills/agentomics/references/validators.md) for when each runs.

| Script | Checks | Mirrors in Agentomics-ML |
| --- | --- | --- |
| `check_dataset.py` | Folder layout, `labels.csv` contract, `input/` interface, label map, disjoint splits; raw or prepared datasets | `datasets/data_contract.py`, `dataset_preparation.py` |
| `check_split.py` | Split names, interface, disjoint train/validation, labels unchanged, mini-train counts, all classes in validation, per-split inputs, linked not copied | `steps/data_split.py` |
| `check_scripts.py` | `train.py` / `inference.py` names, flags, portability, no symlinks or caches in artifacts | `steps/model_training.py`, `model_inference.py` |
| `smoke_train.py` | Reruns `train.py` on mini-train from a fresh directory; rejects leftover artifacts | `ModelTrainingStep._validate_training_run` |
| `check_inference.py` | Dry-runs `inference.py` from a fresh directory and checks its predictions | `ModelInferenceStep._validate_dry_run` |
| `check_predictions.py` | Prediction schema, ids, classes, probabilities | `_validate_dry_run_predictions` |
| `compute_metrics.py` | The Agentomics metric definitions; verifies reported values | `utils/ml_tasks/` |
| `check_architecture.py` | The architecture notation: families, `ensemble(...)` and `hybrid(...)` | `steps/model_architecture.py` |
| `compare_best.py` | The best-iteration rule | `ValidationEvaluationStep.is_new_best_iteration` |
| `check_export.py` | Export layout, manifest checksums, predictions reproduce within 1e-9 | finalization export check |

They need Python 3.10+ with numpy, pandas and scikit-learn (scipy for regression). They do not protect the test set: nothing stops an agent from reading `reserved/`.

## Install

### Any agent: `npx skills` or `gh skill`

Both copy the skill into the right folder for your agent; nothing else from this repository is installed.

```bash
npx skills add BioGeMT/agentomics-skill
```

```bash
gh skill install BioGeMT/agentomics-skill
```

Add `-a <agent>` (`npx skills`) or `--agent <agent>` (`gh skill`, GitHub CLI 2.90+) to target one agent, and `-g` for a global install with `npx skills`.

### Claude Code

On Claude Code 2.1.275 or later, in one step:

```bash
/plugin install agentomics --marketplace BioGeMT/agentomics-skill
```

On older versions, add the marketplace first:

```bash
/plugin marketplace add BioGeMT/agentomics-skill
```

```bash
/plugin install agentomics@agentomics
```

### Codex

```bash
codex plugin marketplace add BioGeMT/agentomics-skill
```

Then open `/plugins` (CLI) or Plugins in the Codex app and install Agentomics. The coordinator dispatches subagents, so enable them in `~/.codex/config.toml` (without them it falls back to single-agent mode, with less isolation):

```toml
[features]
multi_agent = true
```

### Antigravity CLI

```bash
agy plugin install https://github.com/BioGeMT/agentomics-skill
```

### Gemini CLI

```bash
gemini extensions install https://github.com/BioGeMT/agentomics-skill
```

### GitHub Copilot CLI

```bash
copilot plugin marketplace add BioGeMT/agentomics-skill
```

```bash
copilot plugin install agentomics@agentomics
```

### Cursor

In Cursor, open Settings → Plugins and add the plugin from GitHub with `https://github.com/BioGeMT/agentomics-skill`. Or clone the repository and run `/add-plugin <path to the clone>` in Agent chat. Team admins can instead import the repository as a team marketplace from the Cursor dashboard.

### Copy by hand

Copy every folder under [`skills/`](skills/) into your agent's skills folder, side by side (the stage skills link to the coordinator):

| Agent | Project | Personal |
| --- | --- | --- |
| Claude Code | `.claude/skills/` | `~/.claude/skills/` |
| Codex | `.agents/skills/` | `~/.agents/skills/` |
| Cursor | `.agents/skills/` | `~/.cursor/skills/` |
| Gemini CLI | `.agents/skills/` | `~/.gemini/skills/` |
| GitHub Copilot | `.agents/skills/` | `~/.copilot/skills/` |
| OpenCode | `.agents/skills/` | `~/.config/opencode/skills/` |

### claude.ai

Zip each skill folder and upload them under Settings → Capabilities → Skills. claude.ai has no subagents or local Python runtime, so a full run is not expected to work there.

## What gets installed

Plugin installs (Claude Code, Codex, Copilot CLI, Antigravity, Gemini CLI, Cursor) clone this repository; `npx skills` and `gh skill` copy only the skill folders.

## Development

```bash
pip install numpy pandas scikit-learn scipy pytest
```

```bash
pytest tests
```

The tests build a synthetic run, check that every validator passes it and fails each rule it guards, and, when the `agentomics` package is installed, that the metrics match Agentomics-ML to 1e-12.

[`evals/`](evals/README.md) holds four agent scenarios (a classification, a grouped regression, a broken dataset that must stop, and a stage skill used alone) with the expectations to check after each run. They are run by hand in a real agent session.

## Credits

The skills are adapted, with permission, from agentomics-distill by Panagiotis Alexiou (commit `6c1751b`). The validators follow the Agentomics-ML source.
