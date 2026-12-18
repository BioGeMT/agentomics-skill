<img src="assets/icon.svg" width="64" height="64" alt="">

# Agentomics agent skill

A distilled [Agentomics](https://github.com/BioGeMT/agentomics-ml) skill for coding agents (Claude Code, Codex, Antigravity, Gemini CLI, Cursor, Copilot and others). Your agent develops a supervised ML model itself by following the Agentomics loop, with subagents for each modeling stage, deterministic Python evaluation and validators, persistent run records, a best-model export and a report. Nothing needs Docker or the Agentomics CLI, and nothing is enforced the way it is there: read [how this differs](#how-this-differs-from-agentomics) before relying on a result. The skill follows the open [Agent Skills](https://agentskills.io/specification) format.

Ask in plain language, for example "Use agentomics to develop a classifier for data/train.csv. Work for up to 90 minutes on CPU and keep the best model, inference code and a report." Or name the skill: `/agentomics` in Claude Code, `$agentomics` in Codex.

## Install

Verification status: `npx skills add` and running Claude Code from a local path have been tested; the host-specific plugin manifests below are checked for JSON validity, asset paths and version sync in `tests/test_skill_metadata.py`, but their live host installs have not yet been tested end to end.

### Any agent: `npx skills` or `gh skill`

Both copy the `agentomics` skill into the right folder for your agent; nothing else from this repository is installed.

```bash
npx skills add BioGeMT/agentomics-skill
```

```bash
gh skill install BioGeMT/agentomics-skill agentomics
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

In Cursor, open Settings -> Plugins and add the plugin from GitHub with `https://github.com/BioGeMT/agentomics-skill`. Or clone the repository and run `/add-plugin <path to the clone>` in Agent chat. Team admins can instead import the repository as a team marketplace from the Cursor dashboard.

### Copy by hand

Copy [`skills/agentomics/`](skills/agentomics/) into your agent's skills folder:

| Agent | Project | Personal |
| --- | --- | --- |
| Claude Code | `.claude/skills/` | `~/.claude/skills/` |
| Codex | `.agents/skills/` | `~/.agents/skills/` |
| Antigravity | `.agents/skills/` | `~/.gemini/config/skills/` |
| Cursor | `.agents/skills/` | `~/.cursor/skills/` |
| Gemini CLI | `.agents/skills/` | `~/.gemini/skills/` |
| GitHub Copilot | `.agents/skills/` | `~/.copilot/skills/` |
| OpenCode | `.agents/skills/` | `~/.config/opencode/skills/` |

### claude.ai

Zip `skills/agentomics/` and upload it under Settings -> Capabilities -> Skills. claude.ai has no subagents or local Python runtime, so a full run is not expected to work there.

### What gets installed

Plugin installs (Claude Code, Codex, Copilot CLI, Antigravity, Gemini CLI, Cursor) clone this repository; `npx skills` and `gh skill` copy only `skills/agentomics/`.

## How this differs from Agentomics

This skill is a set of **instructions** that a general coding agent chooses to follow. [Agentomics](https://github.com/BioGeMT/agentomics-ml) (the CLI and desktop app) is a **program** that enforces its rules. The skill copies the workflow and its checks, not the guarantees. Use Agentomics when you need the guarantees; use the skill when you cannot run it, or want the workflow inside the agent you already use.

**Upstream baseline:** aligned with [`BioGeMT/agentomics-ml`](https://github.com/BioGeMT/agentomics-ml) `main` at commit [`e2c892a`](https://github.com/BioGeMT/agentomics-ml/commit/e2c892a4c57558a7209f63ac917f7e837bae69e0) (`v2.1.0` plus `#196` and `#180` summary-table fields; core's PDF/plot report generation is omitted to avoid extra dependencies).

| | Agentomics (CLI and app) | This skill |
| --- | --- | --- |
| **Safety** | Generated code runs in a Docker container. Your datasets are mounted read-only and the run can write only to its own workspace folder. | No sandbox. Generated code runs on your machine with whatever permissions your agent has. Review what it runs, or run the agent in a container or VM yourself. |
| **Iteration limit** | `--iterations` is enforced by the program. | A number written in the brief. The agent is asked to stop; nothing makes it. |
| **Time limit** | `--timeout` stops the run; each code execution has its own timeout. | The agent is asked to watch the clock. A long worker or a missed check can overrun. |
| **Cost** | A spend limit can be set on a temporary OpenRouter key (`--use-provisioning-key --spend-limit`). | No budget or spend control. Cost is whatever your agent's plan or API key allows; each stage worker used roughly 75k to 110k tokens in our runs. |
| **Validation** | Every step's output must pass its validators before the step can finish; a failure sends the agent back to retry, up to a fixed number of times. | The validators are scripts the agent is told to run. It decides whether to run them, can misread a report, and nothing blocks a stage that skipped one. |
| **Validator code** | The original implementation, coupled to `pydantic-ai`, `Config`, `conda run` and Docker step state. | Standalone Python reimplementation written from Agentomics `e2c892a` (`v2.1.0` + `#196`), with stricter data, prediction and export checks to compensate for the lack of a sandbox. Only the metric formulas are cross-checked against PyPI `agentomics` in CI. |
| **Context** | Agentomics builds each step's context itself: the system prompt, summarized outputs of earlier steps and the lessons so far. | The host agent's own context, which Agentomics does not control. The coordinator's context fills up over a run, the host may compact it, and earlier instructions can be lost. Workers start from an assignment file to limit this, but what each one reads is its own choice. |
| **Test-set isolation** | The test split is never mounted for the agents; a separate step scores only the best model on it. | Relies on the agent obeying an instruction. The test data sits in `reserved/` on the same disk and workers are told not to read it; nothing prevents them. |
| **Reproducibility** | The run's conda environment is exported with the model. | Whatever Python the agent used, recorded as a package list. |
| **Result** | A working model every time with the recommended settings, per the Agentomics paper. | No such claim. Three scenarios passed on one host and one model under the earlier multi-skill workflow; the revised single-skill workflow is awaiting rerun. See [evals](evals/README.md). |

In short: with the skill, the iteration count, the time and cost, the checks and the test-set boundary all depend on the agent doing what it was asked. Treat a result from the skill as a draft to verify, and state which one you used when you report it.

## Structure

Everything ships inside one skill folder, [`skills/agentomics/`](skills/agentomics/):

| Component | Role |
| --- | --- |
| [`SKILL.md`](skills/agentomics/SKILL.md) | Coordinator: intake, dataset preparation, run state, ordered delegation, acceptance checks, deterministic evaluation, retries, budget, best-model selection, final test evaluation and the report |
| [`stages/`](skills/agentomics/stages) | Eight stage instruction files dispatched by the coordinator (`plan.md`, `explore.md`, `split.md`, `represent.md`, `design-model.md`, `train.md`, `infer.md`, `analyze.md`) |
| [`references/`](skills/agentomics/references) | Protocol, delegation, data contract, handoffs, scripts, validators and finalization references |
| [`scripts/`](skills/agentomics/scripts) | Standalone Python validators and deterministic `evaluate.py`, mirroring the [Agentomics](https://github.com/BioGeMT/agentomics-ml) contracts |

The scripts in [`skills/agentomics/scripts/`](skills/agentomics/scripts) print a JSON report and exit non-zero on failure; see [`references/validators.md`](skills/agentomics/references/validators.md) for the list and invocation rules. They need Python 3.10+ with `numpy`, `pandas` and `scikit-learn` (`scipy` for regression), and they do not protect `reserved/`.

## Development

```bash
pip install numpy pandas scikit-learn scipy pytest pyyaml
```

```bash
pytest tests
```

The tests build a synthetic run, check that every validator passes it and fails each rule it guards, verify skill metadata and manifest version sync, and, when the `agentomics` package is installed, check that the metrics match Agentomics to 1e-12.

[`evals/`](evals/README.md) holds three agent scenarios (a classification, a grouped regression, and a broken dataset that must stop) with the expectations to check after each run. They are run by hand in a real agent session.

## Credits

The skill is adapted, with permission, from `agentomics-distill` by Panagiotis Alexiou (commit `6c1751b`). The workflow and validators follow [Agentomics](https://github.com/BioGeMT/agentomics-ml) at commit [`e2c892a`](https://github.com/BioGeMT/agentomics-ml/commit/e2c892a4c57558a7209f63ac917f7e837bae69e0) (`v2.1.0` + `#196`, `#180`).
