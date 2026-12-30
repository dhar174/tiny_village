---
trigger: always_on
description: "Tiny Village contributor team coordination — primary coordinator is the sole repository writer, delegating to read-only specialists and the bounded QA runner under docs/agents/team-coordination.md."
---

# Tiny Village Team Coordination (Always On)

Full canonical policy: [`docs/agents/team-coordination.md`](../../docs/agents/team-coordination.md).  
Antigravity coordination runbook: [`.agents/skills/team-coordination/SKILL.md`](../skills/team-coordination/SKILL.md).  
Root `AGENTS.md` stays the canonical contributor guide; this rule binds Antigravity delegated work to the canonical policy.

- Before substantive delegated work, read `docs/agents/team-coordination.md` (routing table §4, assignment template §6, return contract §7, invariants §9) and `.agents/skills/team-coordination/SKILL.md`.
- **One writer:** The primary session coordinates and is the sole repository file writer.
- **Ten mechanically read-only specialists** (`.agents/agents/tiny-village-*.md` except `tiny-village-qa-runner`): `read_file` and `send_message` only (`commandExecutionPolicy: off`). Supply concrete repository-relative file paths (and relevant `rg`/`git diff` excerpts) in each assignment packet. They investigate, review, and propose; they never edit, run commands, or repair what they review, and their recommendations are not human acceptance.
- **Bounded QA runner (Antigravity-only):** `.agents/agents/tiny-village-qa-runner.md` (`read_file`, `run_command`, `send_message`, with `manage_task` auto-paired; `commandExecutionPolicy: sandbox`, no edit/write tools) runs authorized CI checks, targeted tests, off-tree coverage (`/tmp/tiny-village-qa/`), and read-only repo/CI inspections. Non-mutation is prompt-enforced and verified via before/after `git status --short`.
- Schedule independent investigations concurrently and dependent work in order; reconcile conflicting findings against repository evidence.
- Durable human decisions live only in `docs/decisions.md` (D003); resumable task context lives only in `memory-bank/`. Do not create competing logs.
- If native custom subagent discovery is unavailable (for example, before a fresh session or under Remote Agents fallback), use `define_subagent` with the matching `.agents/agents/` prompt or perform the checks directly and report plainly that no independent specialist review occurred.
