# Delegation by host

The coordinator dispatches one worker at a time. A worker is a subagent that follows one stage file in `stages/`. The instructions say "worker"; this file maps that to the tool each host provides. Trust the tools actually available in your session over this table when they disagree.

| Host | Dispatch a worker | Notes |
| --- | --- | --- |
| Claude Code | `Agent` (Task) tool, `subagent_type: general-purpose` | Put the assignment path and the stage file's absolute path in the prompt. Wait for the completion notification; do not poll. |
| Codex | `spawn_agent` with an isolated fork (`fork_turns: "none"`) | Requires `[features] multi_agent = true` in `~/.codex/config.toml`. Resume a worker for its repair with a follow-up message instead of spawning a duplicate. |
| Antigravity | `invoke_subagent` (or `delegate_task` in T3 Code when crossing providers/models) | Give the same assignment path and stage file path. Wait for completion; do not poll. |
| Gemini CLI, Cursor, Copilot, OpenCode and others | The host's subagent or task tool, if it has one | Give the same assignment and stage file path. |

## Worker prompt

Every dispatch carries the same content, whatever the tool:

```text
You are the <stage> worker for Agentomics iteration <N>, attempt <M>.
Read and follow <skill root>/stages/<stage>.md.
Your assignment is <run root>/iterations/iteration-<N>/<stage>/attempt-<M>/assignment.md.
Do the stage yourself without further delegation, write only inside the attempt
directory, never read reserved/, and finish by writing result.md there.
Reply with your status and the result.md path.
```

## Single-agent mode

If the host has no way to start a worker, do not stop. Tell the user at intake that delegation is unavailable, name the missing tool, and say that you will run every stage yourself, with less isolation than subagents give: one context carries all stages, you check your own work, and the reserved test data sits in the same session as the modelling. Mention that the Agentomics CLI (`pip install agentomics`) runs the stages in separate, enforced steps. Then continue:

- Write each `assignment.md` exactly as for a worker, then read and follow `<skill root>/stages/<stage>.md` as if you were that worker: write only inside the attempt directory and finish with `result.md`.
- Before accepting a stage, rerun its checks from a fresh shell as the coordinator would; a check passing is the acceptance, not your memory of the work.
- Keep to one stage at a time and do not carry unrecorded decisions between stages; anything the next stage needs goes in `result.md`, `state.md` or `lessons.md`.
- Never read `reserved/` before finalization.

Do not claim that subagents ran. Record `mode: single-agent` in the brief, state and report.
