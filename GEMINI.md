# GEMINI.md

Entry point for Gemini CLI / Antigravity sessions in the Tiny Village
repository. Tiny Village is a single-repo Python simulation built around an
autonomous character decision loop (GOAP, graph state, memory, optional LLM
routing).

## Read first

1. Root `AGENTS.md` — the canonical contributor guide (folder layout, core
   behaviors, conventions, working agreements).
2. [`docs/agents/team-coordination.md`](docs/agents/team-coordination.md) — the
   canonical specialist-team coordination policy. Read it before any
   substantive delegated work.

Antigravity additionally loads the always-on rule
[`.agents/rules/team-coordination.md`](.agents/rules/team-coordination.md),
the project coordination skill
[`.agents/skills/team-coordination/SKILL.md`](.agents/skills/team-coordination/SKILL.md),
and the 11 native custom subagents under `.agents/agents/tiny-village-*.md`
(10 strictly read-only specialists plus the Antigravity-only command-bounded
`tiny-village-qa-runner`). Keep this file consistent with `AGENTS.md` and
`docs/agents/team-coordination.md`.

## Coordination contract (summary)

- The primary session is the repository coordinator and the sole writer of
  repository files. It interprets objectives, recovers context, decomposes
  work, routes specialists, reconciles conflicting findings against evidence,
  makes edits, runs or delegates bounded checks, obtains independent review,
  and reports.
- Ten specialists (`.agents/agents/tiny-village-*.md` except
  `tiny-village-qa-runner`) are mechanically read-only (`view_file`,
  `send_message`); supply concrete repo-relative paths and any needed search
  excerpts in each assignment packet (§6). `tiny-village-qa-runner` is the
  single Antigravity-only bounded command validator (sandboxed shell, no
  edit/write tools, off-tree `/tmp/tiny-village-qa/` outputs, verified via
  before/after `git status --short`).
- Specialists return findings under the standard return contract (§7). A
  specialist's recommendation is not human acceptance; accepted decisions live
  only in `docs/decisions.md`.
- Use the five-stage lifecycle proportionately; trivial changes need no
  specialists. If native specialist discovery is unavailable (for example, in a
  Remote Agents session pending fresh-session verification), fall back to
  `define_subagent` or perform checks directly and report plainly that no
  independent specialist review occurred.
- Preserve the repository invariants in the coordination policy §9: single
  GraphManager source of truth, prompt/parse/action alignment, explicit
  integration boundaries, both headless and Pygame presentations (D013), AI
  required in the final product (D015), no permissive mocks, and no reopening
  settled decisions.
