# TASK045 — Antigravity customizations, specialist subagents, and curated skills

**Status:** In Progress — rules, 41/41 skills, and 11/11 subagent discovery verified in fresh Remote Agents session (`32ce5e5`); `read_file` → `view_file` subagent invocation fix applied on `fix/antigravity-subagent-view-file`; fresh-session invocation re-verification pending  
**Added:** 2026-12-29  
**Updated:** 2026-12-30

## Request and decision

dhar174 requested native Antigravity (local IDE and Remote Agents) support for Tiny Village's team-coordination policy, specialist subagents, and repo-relevant skills under `.agents/`, ignoring `.agents/007/` and `.codex/`.

Design and scope were settled in the approved specification [`docs/superpowers/specs/2026-12-29-antigravity-customizations-design.md`](../../docs/superpowers/specs/2026-12-29-antigravity-customizations-design.md) and implementation plan [`docs/superpowers/plans/2026-12-29-antigravity-customizations.md`](../../docs/superpowers/plans/2026-12-29-antigravity-customizations.md) under the following explicit choices:

- **Approach 2 (Option A + selective Option C):** Direct `.agents/` native layout (no `.agents/plugins/` bundle), 10 strictly read-only specialists + 1 Antigravity-only command-bounded QA validator (`tiny-village-qa-runner`). No writable implementer subagent; the primary coordinator remains the sole repository file writer.
- **Option 1A (`tiny-village-qa-runner` boundary):** Omit `edit_file` and `write_file`; allow `tools: [view_file, run_command, send_message]` (Antigravity automatically pairs `manage_task` whenever `run_command` is active; using `view_file` — `BuiltinTools.VIEW_FILE` — matches Remote Agents and official Marketplace plugins) with `commandExecutionPolicy: sandbox`. Explicitly document in [`docs/agents/team-coordination.md`](../../docs/agents/team-coordination.md) and [`.agents/agents/tiny-village-reviewer.md`](../../.agents/agents/tiny-village-reviewer.md) that Antigravity's sandbox mounts workspace folders read-write (and Remote Agents defaults to `Turbo`), so non-mutation of tracked repo files is prompt-enforced and verified via mandatory before/after `git status --short`, with off-tree scratch outputs under `/tmp/tiny-village-qa/`.
- **Option 2A (`.zcode/` boundary):** Mark both `tiny-village-security-reviewer` and `tiny-village-qa-runner` as **Antigravity-only** in [`docs/agents/team-coordination.md`](../../docs/agents/team-coordination.md). Restrict `.zcode/` changes strictly to the two stale `.mdc` cross-link fixes in [`.zcode/AGENTS.md`](../../.zcode/AGENTS.md) and [`.zcode/agents/tiny-village-reviewer.md`](../../.zcode/agents/tiny-village-reviewer.md). Leave `.zcode/skills/` and `.github/` untouched.
- **Curated skills & lean preload:** Import 26 skills (`team-coordination` from `.zcode/skills/` + 25 curated repo-relevant skills from `.github/skills/`) alongside the 15 existing AAS catalog skills (41 total; existing 15 strictly unmodified). Wire only `//.agents/skills/team-coordination` in subagent YAML frontmatter `skills:` so preloading stays under 10 KB (avoiding the 24 KB preload truncation ceiling on untouched 31.2 KB `agent-memory-systems/SKILL.md`), and list domain skills in each subagent's `Recommended On-Demand Skills` table for `view_file` loading.
- **Out of scope:** Runtime gameplay Python edits, dependency lock changes, `.agents/007/`, `.github/`, `docs/decisions.md` (D003 requires a verbatim human confirmation quote; no decision record was added).

## Plan

1. Mirror canonical team-coordination policy in [`docs/agents/team-coordination.md`](../../docs/agents/team-coordination.md), replace `.agents/rules/team-coordination.mdc` with valid Antigravity always-on rule [`.agents/rules/team-coordination.md`](../../.agents/rules/team-coordination.md), update [`GEMINI.md`](../../GEMINI.md), [`AGENTS.md`](../../AGENTS.md), and the two `.zcode/` cross-links, and create preload-safe [`.agents/skills/team-coordination/SKILL.md`](../../.agents/skills/team-coordination/SKILL.md).
2. Import and LF-normalize 9 AI/agent & context-engineering skills from `.github/skills/` into `.agents/skills/`.
3. Import and LF-normalize 10 LangChain/LangGraph/LangSmith skills from `.github/skills/` into `.agents/skills/` with clean Markdown headings, repo-root-safe `.agents/skills/.../scripts/` paths and `python3` fallbacks, preserved `ChatAnthropic(model="claude-...")` examples, and team-coordination boundaries.
4. Import and adapt 6 Python/repo workflow skills (`pytest-coverage`, `refactor`, `gh-fix-ci`, `git-commit`, `documentation-writer`, `mermaid-diagrams`) for Antigravity, Tiny Village's `scripts/run_ci_checks.py`, non-interactive `gh`, and one-writer boundaries.
5. Author 11 Antigravity custom subagents under `.agents/agents/tiny-village-*.md` (9 ported read-only specialists + Antigravity-only read-only `tiny-village-security-reviewer` + Antigravity-only command-bounded `tiny-village-qa-runner`) using verified Antigravity wire tool names and refreshed Nov–Dec 2026 focus paths.
6. Record `TASK045` in Memory Bank, run the full static + diff-scope audit, obtain a fresh read-only independent review, merge PR #859, and validate runtime discovery/invocation in a fresh Antigravity session.

## Progress

- **PR #859 merged to `main` (`32ce5e5`, 2026-12-29):** Delivered Tasks 1–6, whole-branch independent review fixes (`899e2fe`), and PR review fix adding `--artifacts /tmp/tiny-village-qa/<run-id>` to `scripts/run_ci_checks.py` commands (`ddcda3a`).
- **Fresh Remote Agents verification on `main` (`32ce5e5`, 2026-12-30):**
  - Rules (`team-coordination.md` `always_on`, `AGENTS.md`, `GEMINI.md`) loaded cleanly.
  - All 41/41 workspace skills discovered, loaded via `lookup_skills`, sampled via `get_skill_resources`, and passed asset/syntax checks (37 `.py`, 12 `.js`, 1 `.sh`, 8 `.json`, plus `classify_error.py` smoke test).
  - All 11/11 `tiny-village-*` subagents auto-discovered, **but 0/11 invoked**: all 11 failed at executor construction with `failed to construct executor: no tool converter registered for read_file`. (Temporary `define_subagent` fallback `tv-scout-fallback-test` passed and read `GEMINI.md`.)
- **Follow-up fix (`fix/antigravity-subagent-view-file`, 2026-12-30):** Verified against installed official Antigravity Marketplace plugin agents under `/opt/antigravity/plugins/` (`gc-ai`, `zohobooks-antigravity`, `zoho-crm-plugin`, `zoho-desk-antigravity`, `coderabbit`, `vercel-plugin`, `firebase`, `flutter`, `endor-labs-agent-kit`) and [Antigravity SDK Tools docs](https://antigravity.google/docs/sdk/tools/) (`BuiltinTools.VIEW_FILE` → `view_file`) that Remote Agents registers `view_file` rather than `read_file`. Switched `read_file` → `view_file` across all 11 `.agents/agents/tiny-village-*.md` files and synced `.agents/rules/team-coordination.md`, `.agents/skills/team-coordination/SKILL.md`, `docs/agents/team-coordination.md`, `GEMINI.md`, and `TASK045`.
- **Optional local Zcode note:** Because `.zcode/agents/tiny-village-reviewer.md` received a 1-line cross-link update in PR #859 (`.agents/rules/*.mdc` → `.agents/rules/*.md`, `.agents/agents/*.md`), contributors who previously installed copies into `~/.zcode/agents/` per [`TASK023`](TASK023-zcode-specialist-team.md) and [`.zcode/README.md`](../../.zcode/README.md) can optionally re-sync `~/.zcode/agents/tiny-village-reviewer.md` locally.

## Verification

Verification layers are reported separately per [`docs/agents/team-coordination.md`](../../docs/agents/team-coordination.md):

- **Defined (Complete on `main` @ `32ce5e5` + `fix/antigravity-subagent-view-file`):**
  - 1 always-on rule: [`.agents/rules/team-coordination.md`](../../.agents/rules/team-coordination.md) (`.agents/rules/team-coordination.mdc` removed).
  - 11 custom subagents under `.agents/agents/tiny-village-*.md` (10 strictly read-only with `tools: [view_file, send_message]` and `commandExecutionPolicy: off`; 1 Antigravity-only command validator `tiny-village-qa-runner` with `tools: [view_file, run_command, send_message]` — `manage_task` auto-paired by Antigravity — and `commandExecutionPolicy: sandbox`).
  - 41 total skills under `.agents/skills/*/SKILL.md` (15 untouched AAS catalog skills + `team-coordination` + 25 curated `.github/skills/` imports).
  - Canonical policy and entry-point alignment across [`docs/agents/team-coordination.md`](../../docs/agents/team-coordination.md), [`GEMINI.md`](../../GEMINI.md), [`AGENTS.md`](../../AGENTS.md), [`.zcode/AGENTS.md`](../../.zcode/AGENTS.md), and [`.zcode/agents/tiny-village-reviewer.md`](../../.zcode/agents/tiny-village-reviewer.md).
- **Independent Review (Complete for PR #859):**
  - Whole-branch read-only independent review over `310bcde..4eac18f` (`0` Critical; `3` Important + `1` promoted security finding resolved in `899e2fe`), plus PR #859 Codex review finding (`--artifacts` required by `scripts/run_ci_checks.py`) resolved in `ddcda3a`.
- **Statically Verified (Re-run Clean After `view_file` Fix):**
  - Full stdlib audit across all 1 rule, 41 skills, and 11 subagents passes with zero errors: LF line endings, valid YAML frontmatter, `.agents/rules/team-coordination.md` `trigger: always_on` (< 24 KB), `.agents/skills/team-coordination/SKILL.md` < 10 KB, 10 read-only agents strictly `[view_file, send_message]` (`off`) and `tiny-village-qa-runner` strictly `[view_file, run_command, send_message]` (`sandbox`), zero remaining `read_file` references in `.agents/agents/`, `.agents/rules/`, `.agents/skills/team-coordination/`, `GEMINI.md`, or `docs/agents/team-coordination.md` (other than the explanatory runtime note in §3), all relative links resolve, and metadata stays comfortably under the 20,000-token budget.
- **Discovered (Runtime — Verified in Remote Agents on `32ce5e5`, 2026-12-30; local Antigravity App/CLI still unverified):**
  - Rules: Pass (`team-coordination.md` `always_on`, `AGENTS.md`, `GEMINI.md`).
  - Skills: Pass (`41/41` discovered via `list_skills`, `41/41` loaded cleanly via `lookup_skills`, sampled `get_skill_resources` clean).
  - Subagents: Pass (`11/11` auto-discovered as invocable types in Remote Agents).
  - Pre-existing note outside PR #859: untouched AAS skills `brooks-audit`/`brooks-test` reference missing `../_shared/*.md`.
- **Invoked (Runtime — Failed `0/11` on `32ce5e5` due to `read_file`; Pending fresh-session re-verification after `view_file` fix):**
  - On `32ce5e5`, all 11 subagents failed executor construction with `no tool converter registered for read_file`; `define_subagent` fallback succeeded.
  - After merging `fix/antigravity-subagent-view-file`, re-verify in a fresh Remote Agents session (and spot-check in local Antigravity App/CLI `v2.43+` if used):
    1. Dispatch one small read-only assignment to `tiny-village-architecture-scout` or `tiny-village-planning-actions` with explicit file paths and verify clean structured return via `view_file` + `send_message`.
    2. Dispatch one bounded validation assignment to `tiny-village-qa-runner` (`python -B scripts/run_ci_checks.py --profile core --artifacts /tmp/tiny-village-qa/<run-id>`) and verify clean execution and clean before/after `git status --short` with zero tracked-file mutations.
