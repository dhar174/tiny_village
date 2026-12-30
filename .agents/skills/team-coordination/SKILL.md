---
name: team-coordination
description: "Use when coordinating multi-subsystem work, delegating to Tiny Village subagents, running bounded QA checks, or closing out reviews and Memory Bank tasks in Antigravity. Don't use for trivial single-file edits that need no delegation."
---

# Tiny Village Project Coordination (Antigravity)

This skill is the Antigravity adapter to [`docs/agents/team-coordination.md`](../../../docs/agents/team-coordination.md), the canonical contributor-team policy. Read root [`AGENTS.md`](../../../AGENTS.md), [`GEMINI.md`](../../../GEMINI.md), and that policy before substantive delegated work. Apply this repository's stricter one-writer policy rather than generic multi-writer permissions.

## Start with the right context

Identify the active workspace root, Git branch/revision, local changes, authorized task scope, relevant accepted decisions, and evidence gates. Read [`memory-bank/memory-bank-instructions.md`](../../../memory-bank/memory-bank-instructions.md), the core Memory Bank summaries (`projectbrief.md`, `productContext.md`, `activeContext.md`, `systemPatterns.md`, `techContext.md`, `progress.md`), relevant `memory-bank/tasks/` records, and applicable entries in [`docs/decisions.md`](../../../docs/decisions.md). Verify remembered or summarized claims against current source files.

If an external memory MCP server (such as `mem0ry4ai`) is connected in the current environment, use scope `project:tiny_village` for historical retrieval without duplicating `docs/decisions.md` or `memory-bank/`. Otherwise rely directly on `memory-bank/`, `docs/decisions.md`, and current source inspection.

For a multi-subsystem change, shared contract change, or unclear ownership, route current-source mapping to `tiny-village-architecture-scout`. For a known single-subsystem question, route directly to the owning specialist.

The primary Antigravity session is the coordinator and **sole repository file writer**. Ten `tiny-village-*` specialists are mechanically read-only (`view_file`, `send_message`, `commandExecutionPolicy: off`): no edits, no shell, no agent spawning. `tiny-village-qa-runner` is the single Antigravity-only command-running validator (`view_file`, `run_command`, `send_message`, with `manage_task` auto-paired; `commandExecutionPolicy: sandbox`, no edit/write tools); its non-mutation boundary is prompt-enforced and verified via before/after `git status --short`.

If acting as a delegated specialist, keep the parent's assignment and tool boundaries. Never reinterpret these rules as permission to edit files or spawn subagents. Report missing paths, evidence gaps, or contract conflicts to the coordinator.

## Choose the project specialist

Use `invoke_subagent` with the exact advertised `TypeName` from `.agents/agents/tiny-village-*.md` (always pass `Model: "inherit"` unless the user explicitly asks otherwise, and default workspace `inherit`). If custom subagents are not yet auto-discovered (for example, before a fresh session or under Remote Agents fallback), use `define_subagent` with the matching `.agents/agents/tiny-village-*.md` instructions or perform the checks directly and report plainly that no independent specialist review occurred. Keep `defined`, `discovered`, and `invoked` verification layers separate.

| Agent | Mode | Use for | Required task-specific context |
| --- | --- | --- | --- |
| `tiny-village-architecture-scout` | Read-only | Cross-system architecture, ownership, constraints, active work | Objective/snapshot, relevant decisions and Memory Bank excerpts, suspected call path, repo file list or `rg` output if needed |
| `tiny-village-planning-actions` | Read-only | GOAP/utility/goals, preconditions/effects, plan validation/caching/replanning | `tiny_goap_system.py`, `actions.py`, `tiny_actor_goals.py`, `tiny_strategy_manager.py`, `goap_evaluator.py`, input state and expected/actual plan |
| `tiny-village-world-state` | Read-only | GraphManager/WorldState ownership, identity, coherence, time/events, snapshots/restore | `tiny_graph_manager.py`, `world_state.py`, `tiny_globals.py`, `tiny_snapshot.py`, `tiny_*_restore.py`, `tiny_economy_snapshot.py`, mutation/recovery scenario |
| `tiny-village-llm-contracts` | Read-only | Strategy routing, prompts, model I/O, parsing/normalization, fallbacks, decision-loop wiring | `tiny_prompt_builder.py`, `tiny_brain_io.py`, `tiny_output_interpreter.py`, `tiny_strategy_manager.py`, prompt/output example and expected action |
| `tiny-village-runtime-memory` | Read-only | In-game villager memory recording/recall, basic vs full capability, retrieval, lazy init | `tiny_memories.py`, character/prompt consumers, `cosine_threshold_query.py`, dependency profile, observed vs expected capability |
| `tiny-village-social-narrative` | Read-only | Relationships, social actions, economy/jobs, achievements, events, storytelling continuity | `social_model.py`, `tiny_jobs.py`, `tiny_economic_simulation.py`, `tiny_achievements.py`, `tiny_storytelling_*`, starting state and causal expectation |
| `tiny-village-ui-simulation` | Read-only | Pygame presentation, controller/map/art/animation, headless boundaries | `tiny_gameplay_controller.py`, `tiny_map_controller.py`, `tiny_village_art.py`, `main.py`, `assets/`, headless vs visual mode and reproduction evidence |
| `tiny-village-test-ci` | Read-only | Check design, regression analysis, dependency profiles, CI failure diagnosis | Changed contract, test files, `scripts/run_ci_checks.py`, profile/platform, actual command receipts and gaps |
| `tiny-village-reviewer` | Read-only | Independent final review of scope, contracts, permissions, integration, evidence | Exact final diff/snapshot, approved scope, decisions/invariants, actual command receipts, clean-tree receipts, explicitly unverified layers |
| `tiny-village-security-reviewer` | Read-only | OWASP Top 10 & LLM Top 10, prompt/output injection, save/load deserialization, supply-chain audit | Target files (`tiny_brain_io.py`, `tiny_output_interpreter.py`, `tiny_snapshot.py`, `tiny_*_restore.py`, `requirements/`, `.github/workflows/`), threat surface |
| `tiny-village-qa-runner` | Command validator (`sandbox`, no edits) | Running `scripts/run_ci_checks.py`, targeted `pytest`/off-tree coverage, bug repros, read-only `rg`/`git`/`gh` inspection | Exact authorized commands, expected pass/fail criteria, off-tree output dir `/tmp/tiny-village-qa/`, required before/after `git status --short` |

Parallelize distinct read-only questions against the same snapshot. Keep dependent steps sequential. Do not dispatch all 11 subagents automatically or ask one agent to "review everything" without a bounded question.

## Assignment, path-packet, and review contracts

Because the 10 read-only Antigravity specialists only hold `view_file` and `send_message` (no shell search), every packet to them **must include concrete repository-relative file paths** and any needed `rg`/`git diff` excerpts (gathered by the coordinator or `tiny-village-qa-runner`).

```text
Task ID and objective: [TV identifier; one bounded question or deliverable]
Repository root/revision: [absolute path; branch + commit/working-tree snapshot]
Paths and evidence packet: [concrete repo-relative files/symbols + rg/diff/command excerpts]
Instructions: [root AGENTS.md; docs/agents/team-coordination.md sections; applicable .github/instructions/*]
Accepted decisions: [relevant D0xx entries and evidence limits]
Scope/exclusions: [ownership; neighboring contracts and deferred work excluded]
Allowed operations: [view_file + send_message only (no edits, no shell) OR bounded validation commands for tiny-village-qa-runner]
Dependencies: [earlier findings or command receipts]
Acceptance and effort bound: [what makes the answer usable]
Escalate if: [missing paths, conflicting contract, or network/sandbox block]
Return: ID/status; paths/symbols examined; findings with path/line evidence;
observed/inferred/proposed labels; recommendations and owners; commands run (or not run)
and before/after git status (for qa-runner); uncertainties/blockers; checked/unchecked review scope.
```

The coordinator reconciles specialist recommendations against actual code and accepted decisions, then makes edits directly. Review is independent: give `tiny-village-reviewer` the final diff, acceptance criteria, and real command receipts without steering it toward approval. Fix valid defects on the coordinator and re-verify.

## Integration invariants, checks, and closeout

- Keep `GraphManager` (`tiny_graph_manager.py` via `tiny_globals.py`) as the sole authoritative world model; flag, do not extend, the known `social_model.py`/`WorldState` exception.
- Keep prompt templates, model I/O, output parsing, executable actions, effects, memory, events, and graph feedback aligned as one contract.
- Respect accepted decisions: D003 (human decisions only in `docs/decisions.md`), D013 (both headless and Pygame presentations required), D014 (broader vision preserved), D015 (AI required in the final product).
- Use `python -B scripts/run_ci_checks.py --profile <core|dev|visual> --artifacts /tmp/tiny-village-qa/<run-id>` for Python code checks (CPython 3.12 on Linux x86-64; fresh dir per run); keep offline ML checks (`nlp`, `llm-cpu`) separate; never invent repo lint/type-check configs or add permissive mocks. For docs/agent-config tasks, run proportional static definition/link/budget checks rather than gameplay or model execution.
- Keep contributor Memory Bank (`memory-bank/`), human decisions (`docs/decisions.md`), in-game villager memory (`tiny_memories.py`), and any optional external memory MCP server strictly separate. When updating Memory Bank tasks, date the task file and `memory-bank/tasks/_index.md` identically and record verified receipts alongside unverified runtime layers.
