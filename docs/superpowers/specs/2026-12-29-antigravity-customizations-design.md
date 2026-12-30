# Antigravity Customizations Design: Team Coordination, Subagents, and Curated Skills

**Date:** 2026-12-29  
**Status:** Ready for owner approval  
**Scope:** Repository agent configuration under `.agents/`, canonical coordination documentation (`docs/agents/team-coordination.md`, `AGENTS.md`, `GEMINI.md`), and two minimal cross-link fixes in `.zcode/`.

---

## 1. Intent and Why

Tiny Village already maintains a structured specialist team for Zcode (`.zcode/agents/tiny-village-*.md`), a canonical coordination policy (`docs/agents/team-coordination.md`), GitHub Copilot agents (`.github/agents/*.agent.md`), and multi-platform skill collections (`.agents/skills/`, `.zcode/skills/`, `.github/skills/`). However, in Antigravity (local App/CLI/IDE and Remote Agents):

1. `.agents/rules/team-coordination.mdc` is silently ignored because Antigravity requires `.agents/rules/*.md` with `trigger: always_on` YAML frontmatter rather than Cursor's `.mdc` / `alwaysApply: true` format. (Verified: Zcode does not use `.mdc`.)
2. None of the repository's specialist subagents load in Antigravity because no `.agents/agents/*.md` definitions exist yet (the policy previously assumed Antigravity had no native custom subagent mechanism).
3. The project-specific coordination skill (`.zcode/skills/team-coordination/`) and curated Tiny Village-relevant skills in `.github/skills/` (including the LangChain/LangGraph/LangSmith skills indexed in `AGENTS.md §2.1`, AI/agent/context skills, and Python/CI workflow skills) are not discoverable by Antigravity.

The goal is to give Antigravity first-class native access to Tiny Village's coordination rules, specialist subagents, and curated repo-relevant skills while preserving the one-writer architecture, staying well inside Antigravity's token budgets, and keeping Zcode and Copilot workflows intact.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Mirror `team-coordination` natively for Antigravity as both an always-on workspace rule (`.agents/rules/team-coordination.md`) and an Antigravity-native project skill (`.agents/skills/team-coordination/SKILL.md`), keeping `docs/agents/team-coordination.md` as the single canonical policy updated first.
- Port all 9 `tiny-village-*` specialists from `.zcode/agents/` into native Antigravity custom subagents under `.agents/agents/`, enriched with concrete domain checklists from the 6 Tiny Village-specific `.github/agents/*.agent.md` files and refreshed focus paths for the 8 core runtime modules added since Oct 2026.
- Add two curated Antigravity-only extensions from `.github/agents/` tailored for Tiny Village:
  - `tiny-village-security-reviewer` (strictly read-only, adapted from `.github/agents/se-security-reviewer.agent.md`) to cover OWASP, OWASP LLM Top 10, prompt/output handling, save/load deserialization safety, and supply-chain checks without importing `007`.
  - `tiny-village-qa-runner` (command-running validator with no file-edit tools, adapted from `.github/agents/qa-subagent.agent.md` and `.github/agents/system-integration.agent.md`) to fill the bounded validation-runner slot anticipated in `docs/agents/team-coordination.md §3`.
- Import `.zcode/skills/team-coordination/` plus 25 curated repo-relevant skills from `.github/skills/` into `.agents/skills/`, reformatted to Antigravity conventions and aligned with `team-coordination` role boundaries.
- Fix the two stale `.agents/rules/team-coordination.mdc` prose references inside `.zcode/AGENTS.md` and `.zcode/agents/tiny-village-reviewer.md` when replacing `.mdc` with `.md`, leaving all Zcode subagent/skill mechanics untouched.
- Stay well within Antigravity's shared 20,000-token customization budget, 20,000-token rules budget, and per-file limits (24 KB / 800 lines).
- Verify all deliverables statically (frontmatter, tool allowlists, links/paths, line endings, token budgets, policy parity) and obtain an independent read-only review before closeout, keeping `defined`, `discovered`, and `invoked` verification layers explicitly separate.

### Non-Goals
- No changes to Tiny Village Python runtime code, gameplay logic, tests, CI workflows, or dependency locks.
- No importing `.agents/007/`, `.codex/`, or off-stack/Copilot-only/duplicate skills from `.github/skills/`.
- No writable implementation subagent (e.g., `tiny-village-implementer`); the primary coordinator remains the sole file writer.
- No adding new Zcode agent templates or modifying `.zcode/skills/`, `.zcode/README.md`, or `.github/` definitions (only the two stale `.mdc` path lines in `.zcode/AGENTS.md` and `.zcode/agents/tiny-village-reviewer.md` are updated).
- No new `docs/decisions.md` entry (D003 requires an explicit human decision record; agent tooling/config work follows the TASK023 precedent).
- No Antigravity `hooks.json`, `mcp_config.json`, or workspace plugin bundle (`.agents/plugins/`).

### Anti-Goals (What Would Make This a Failure)
- **Violating the one-writer invariant:** Granting `edit_file`/`write_file` to any subagent, or allowing `tiny-village-qa-runner` to leave mutations or artifacts in tracked repository paths.
- **Subagent hangs from unmapped tools:** Listing legacy or foreign tool names (`Read`, `Grep`, `Glob`, `Bash`, `grep_search`, `find_by_name`, `list_dir`) in `.agents/agents/*.md` `tools:` arrays—Antigravity documents a known issue where unmapped/misspelled tool names cause custom subagents to hang.
- **Preloaded skill truncation or prompt bloat:** Wiring large or numerous skills into subagent frontmatter `skills:` where inline preloading could silently truncate >24 KB catalog skills (e.g., `agent-memory-systems` at 31.2 KB) or inject ~27 KB+ of prompt text per turn.
- **Budget exhaustion or trigger noise:** Importing bloated/off-stack skills or verbose descriptions that push metadata toward the 20,000-token customization budget or cause overlapping skills to over-trigger.
- **Mutating the existing 15 `.agents/skills/` catalog copies:** The 15 existing AAS catalog skills in `.agents/skills/` are tracked as byte-exact copies per `AGENTS.md §2 & §4` and must not be modified.
- **Overclaiming verification:** Treating static file checks as proof of runtime discovery or invocation in a fresh Antigravity local or Remote Agents session.

---

## 3. Platform Constraints and Repository Invariants

### Antigravity Runtime Constraints
- **Discovery paths:**
  - Rules: `AGENTS.md`, `GEMINI.md`, and immediate `.md` children under `.agents/rules/*.md` (YAML frontmatter with valid `trigger: always_on | model_decision | glob | manual` required; missing/invalid trigger causes silent discard).
  - Skills: `.agents/skills/<name>/SKILL.md` (one level deep; `name` and `description` YAML frontmatter; supporting files under `references/`, `scripts/`, `assets/`, `examples/`, `resources/`).
  - Custom subagents: `.agents/agents/<name>.md` (one level deep; YAML frontmatter: `name`, `description`, `tools`, `subagent`, `mainAgent`, `model`, `commandExecutionPolicy`, `skills`).
- **Remote Agents caveats:**
  - Remote Agents subagents always run in `workspace: "inherit"` mode (no isolated `branch`/`share` Git worktrees).
  - Official Remote Agents documentation explicitly guarantees automatic loading of `AGENTS.md`, `GEMINI.md`, and `.agents/skills/` from attached GitHub repositories; runtime auto-discovery of `.agents/rules/*.md` and `.agents/agents/*.md` in Remote Agents must be verified in a fresh session after committing/pushing (and fallback via `GEMINI.md` / `AGENTS.md` / `define_subagent` remains documented).
- **Verified Antigravity subagent tool names:** `read_file`, `edit_file`, `write_file`, `run_command`, `manage_task`, `search_web`, `send_message`, `invoke_subagent`, `manage_subagents`, `ask_question`, `generate_image`.
  - Because Remote Agents does not expose legacy `grep_search`/`find_by_name`/`list_dir` tools, strictly read-only subagents (`tools: [read_file, send_message]`) cannot run broad directory searches themselves: the coordinator supplies target file paths and any grep/diff excerpts in the assignment packet (or dispatches `tiny-village-qa-runner` for read-only search/validation commands), and a read-only specialist returns `blocked` naming the exact search command if critical paths are missing.
- **Sandbox enforcement reality for `tiny-village-qa-runner`:**
  - Antigravity's `commandExecutionPolicy: sandbox` mounts workspace directories read-write, and Remote Agents defaults to `Always proceed (Turbo)`. Therefore, omitting `edit_file`/`write_file` prevents direct editor writes, while shell-level non-mutation is **prompt-enforced plus verified post-hoc via `git status --short`** (owner decision 1A). Local sandboxes also block outbound network access by default, so read-only `gh pr checks`/`gh run view` works in Remote Agents or unsandboxed CLI and falls back to the coordinator when blocked locally.
- **Token and size limits:**
  - Rules: 24 KB per file; 20,000-token aggregate rules budget.
  - Skills & subagents: 20,000-token shared customization metadata budget across all user skills, custom subagents, workflows, and MCP tools; per-read file ceiling of 800 lines / 45 KiB; preloaded skill body ceiling of 24 KB; recommended bounds of `name` <= 64 chars, `description` <= 1,024 chars, body <= 500 lines (hard ceiling 800 lines / 24 KB).

### Repository Invariants (`docs/agents/team-coordination.md §9` & `AGENTS.md`)
- Single authoritative `GraphManager` world model via `tiny_globals.py` (`social_model.py`/`WorldState` is a known exception: flag, do not extend).
- Prompt contracts, output parsing, executable actions, and effects stay aligned as one contract.
- AI capabilities remain required in the final product (D015); both headless and Pygame presentations remain required (D013); broader product vision preserved (D014).
- Canonical test runner is `python -B scripts/run_ci_checks.py --profile <core|dev|visual>` on CPython 3.12 Linux x86-64 (no repo-level linter/type-checker config; no permissive mocks).
- Durable human decisions live only in `docs/decisions.md` (D003); resumable task context lives only in `memory-bank/`.

---

## 4. Approaches Considered

| Approach | Summary | Trade-offs | Outcome |
| --- | --- | --- | --- |
| **Approach 1: Direct `.agents/` + QA runner + writable implementer** | Standard `.agents/{rules,agents,skills}/` layout with 10 read-only specialists, `tiny-village-qa-runner`, and writable `tiny-village-implementer`. | Adds context isolation for bulky edits and local Git worktree parallelism, **but** Remote Agents has no isolated worktree mode (risking shared-workspace collisions), weakens the cross-platform one-writer invariant, and requires file-ownership locking rules. | Rejected (can be added later via one file if local worktree workflows need it) |
| **Approach 2: Direct `.agents/` + 10 read-only specialists + command-only QA runner (Selected)** | Standard `.agents/{rules,agents,skills}/` layout with 10 strictly read-only specialists (`read_file`, `send_message`), 1 command-only validator (`tiny-village-qa-runner` with sandboxed shell, no edit tools, prompt-enforced + `git status --short` clean-tree check), and coordinator as sole file writer. | Preserves the one-writer invariant across Zcode and Antigravity, fills the exact validation-runner slot anticipated in `team-coordination.md §3`, offloads noisy test/repro execution from the coordinator's context, and works natively across Antigravity surfaces without plugin discovery caveats. | **Selected by owner** (with options **1A** & **2A**) |
| **Approach 3: Workspace plugin bundle (`.agents/plugins/tiny-village/`)** | Package Antigravity rules, subagents, and new skills inside a single `plugin.json` bundle. | Single toggle locally and namespaced skills, **but** splits skills across `.agents/skills/` (existing 15) and `.agents/plugins/...`, triggers local Restricted Mode blocking, and has unverified Remote Agents auto-loading. | Rejected |

---

## 5. Detailed Design

### 5.1 Policy and Entry-Point Alignment (Update Order)

Per `docs/agents/team-coordination.md`, update the canonical policy first, then align all platform entry points:

1. **`docs/agents/team-coordination.md` (Canonical Policy):**
   - **§1 Platform entry points table:** Update the Antigravity / Gemini CLI row to reflect native `.agents/rules/team-coordination.md` (`trigger: always_on`), `.agents/agents/tiny-village-*.md` (11 Antigravity custom subagents), and `.agents/skills/team-coordination/SKILL.md`. Note that Remote Agents discovery of `.agents/agents/` and `.agents/rules/*.md` requires fresh-session runtime verification and keeps `GEMINI.md`/`AGENTS.md` + `define_subagent` as fallback. Keep Zcode and Copilot rows accurate.
   - **§3 One writer and independent specialists:** Keep the strict one-writer rule (only the coordinator edits repository files). Keep the 9 core specialists (Zcode + Antigravity) and `tiny-village-security-reviewer` (Antigravity-only) mechanically read-only (`Read`/`Grep`/`Glob` in Zcode; `read_file`/`send_message` in Antigravity). Document **`tiny-village-qa-runner`** as an **Antigravity-only bounded validation role** (owner decision **1A**):
     - No `edit_file`/`write_file` tools; permitted `run_command`/`manage_task` under `commandExecutionPolicy: sandbox`.
     - Explicitly records the enforcement nuance: Antigravity's sandbox mounts the workspace read-write (and Remote Agents defaults to `Turbo`), so non-mutation of repo files is **prompt-enforced plus verified via `git status --short`** before returning—an explicit, bounded exception to the zero-shell rule applicable *only* to `tiny-village-qa-runner` (never to the 10 read-only specialists or `tiny-village-reviewer`).
     - Lists exact permitted commands, prohibited mutations, `/tmp/tiny-village-qa/` isolated output location, and the `gh` network fallback (allowed where GitHub auth/network is available, e.g. Remote Agents; falls back to coordinator in network-isolated local sandboxes).
   - **§4 Routing table:**
     - Mark both `tiny-village-security-reviewer` and `tiny-village-qa-runner` explicitly as **Antigravity-only** (owner decision **2A**), so the table never advertises nonexistent Zcode agents.
     - Update the `Tools` column to distinguish Zcode (`Read, Grep, Glob`) vs Antigravity (`read_file, send_message`, and `read_file, run_command, manage_task, send_message` for `tiny-village-qa-runner`).
     - *(Designer call — see §6)* Refresh focus paths to include the 8 core runtime modules added since Oct 2026:
       - `tiny-village-planning-actions`: add `tiny_actor_goals.py`
       - `tiny-village-world-state`: add `tiny_snapshot.py`, `tiny_world_restore.py`, `tiny_actor_restore.py`, `tiny_economy_snapshot.py`
       - `tiny-village-social-narrative`: add `tiny_economic_simulation.py`, `tiny_achievements.py`
       - `tiny-village-ui-simulation`: add `tiny_village_art.py`
       - `tiny-village-security-reviewer`: include `tiny_brain_io.py`, `tiny_output_interpreter.py`, `tiny_prompt_builder.py`, `tiny_snapshot.py`, `tiny_world_restore.py`, `tiny_actor_restore.py`, `tiny_economy_snapshot.py`, `requirements/`, `.github/workflows/`
   - **§6 Assignment template:** Add an Antigravity-specific note: because Antigravity read-only specialists have `read_file` + `send_message` without shell search, coordinator assignment packets must include concrete target file paths (and relevant `rg`/`git diff` excerpts—or `tiny-village-qa-runner` search output—when broad discovery is needed).
   - **§12 Verification layers:** Keep `defined`, `installed`, `discovered`, `invoked` explicitly separate for both Zcode and Antigravity (local and Remote Agents).

2. **`.agents/rules/team-coordination.md` (replaces `.agents/rules/team-coordination.mdc`):**
   - Remove the broken Cursor-format `.agents/rules/team-coordination.mdc` and replace it with `.agents/rules/team-coordination.md` using Antigravity's required YAML frontmatter:
     ```yaml
     ---
     trigger: always_on
     description: Tiny Village contributor team coordination — primary coordinator is the sole repository writer, delegating to read-only specialists and the bounded QA runner under docs/agents/team-coordination.md.
     ---
     ```
   - Keep body concise (< 2 KB), referencing `docs/agents/team-coordination.md`, the 11 `.agents/agents/tiny-village-*.md` subagents, `.agents/skills/team-coordination/SKILL.md`, one-writer enforcement, `tiny-village-qa-runner`'s bounded command exception, and fallback behavior.

3. **`GEMINI.md`:**
   - Update rule reference from `.agents/rules/team-coordination.mdc` to `.agents/rules/team-coordination.md`.
   - Note the native `.agents/agents/tiny-village-*.md` subagents (10 read-only specialists + 1 Antigravity-only command-bounded `tiny-village-qa-runner`) and `.agents/skills/team-coordination/SKILL.md`, plus the Remote Agents fresh-session fallback note.

4. **`AGENTS.md`:**
   - Update §2 (`.agents/` description: `rules/team-coordination.md`, `agents/tiny-village-*.md`, `skills/` with the 15 AAS catalog skills + `team-coordination` + 25 curated repo skills; preserve `.agents/007/` note unchanged).
   - Update §2.1 (note that the LangChain/LangGraph/LangSmith skills are mirrored in `.agents/skills/` for Antigravity discovery alongside `.github/skills/` for Copilot).
   - Update §3 & §4 (Antigravity subagent placement under `.agents/agents/*.md`, 10 read-only specialists + Antigravity-only bounded `tiny-village-qa-runner`, coordinator as sole writer, and keeping `.agents/rules/team-coordination.md` in sync with `docs/agents/team-coordination.md`).

5. **Minimal `.zcode/` cross-link updates (owner decision 2A — 2 lines only):**
   - `.zcode/AGENTS.md:56`: update `.agents/rules/team-coordination.mdc` → `.agents/rules/team-coordination.md` (and note `.agents/agents/tiny-village-*.md`).
   - `.zcode/agents/tiny-village-reviewer.md:52`: update `.agents/rules/*.mdc` → `.agents/rules/*.md`, `.agents/agents/*.md` so deleting `.mdc` leaves zero dangling paths in active Zcode docs. *(No frontmatter changes, no new Zcode agent files, no `.zcode/skills/` changes; Zcode subagent/skill discovery is completely unaffected. Closeout will note optional local `~/.zcode/agents/` re-sync if the owner keeps user-level copies.)*

6. **`.agents/skills/team-coordination/SKILL.md`:**
   - Adapted from `.zcode/skills/team-coordination/SKILL.md` for Antigravity:
     - Uses Antigravity subagent invocation (`invoke_subagent` with exact `tiny-village-*` names; `define_subagent` fallback if not auto-discovered in Remote Agents).
     - Includes all 11 Antigravity subagents in the routing table (9 core + `tiny-village-security-reviewer` + `tiny-village-qa-runner`), with explicit path-supply instructions for `read_file`-only specialists and bounded command rules for `tiny-village-qa-runner`.
     - Treats external `mem0ry4ai` MCP tools as optional/conditional ("if an external memory MCP server is connected in the current environment") rather than assuming Zcode's `mcp__plugin_mem0ry4ai_mem0ry4ai__*` tools exist in Antigravity.
     - Retains all Tiny Village integration invariants, D003/D013–D015 gates, canonical CI runner rules, and verification-layer discipline.
     - Kept compact (< 10 KB) so preloading it via subagent frontmatter `skills:` is safe and lightweight.

---

### 5.2 Antigravity Custom Subagents (`.agents/agents/*.md` — 11 Total)

#### Shared Frontmatter Conventions
- `mainAgent: false` and `subagent: true` on all 11 agents.
- `model: inherit` on all 11 agents.
- **Lean frontmatter `skills:` wiring *(designer call — see §6)*:** Every subagent declares **only** `//.agents/skills/team-coordination` in its YAML `skills:` array. Domain-specific skills (including the untouched 31.2 KB / 1,088-line `agent-memory-systems/SKILL.md` and multi-skill sets on `tiny-village-llm-contracts`) are listed in a concise **"Recommended On-Demand Skills"** table in the subagent's Markdown body using exact repo-relative paths (`.agents/skills/<name>/SKILL.md`), with explicit guidance to read only the needed skill (or line ranges for >800-line catalog skills) via `read_file`. This guarantees zero silent 24 KB preload truncation, avoids ~27K-token inline prompt bloat, and works reliably under `tools: [read_file, send_message]`.
- **Strict tool allowlists (verified Antigravity wire names only; zero legacy/Zcode/Copilot tool names):**
  - **10 Read-Only Specialists:**
    ```yaml
    tools:
      - read_file
      - send_message
    commandExecutionPolicy: off
    ```
  - **1 Command-Running Validator (`tiny-village-qa-runner`):**
    ```yaml
    tools:
      - read_file
      - run_command
      - manage_task
      - send_message
    commandExecutionPolicy: sandbox
    ```
- **Body structure:** Preserves the 10-section structure from `.zcode/agents/tiny-village-*.md`, adapted to Antigravity tool semantics, enriched with domain checklists from the 6 Tiny Village `.github/agents/*.agent.md` files, and carrying the refreshed Dec 2026 focus paths. In `.agents/agents/tiny-village-reviewer.md`, explicitly codifies the Option 1A permission standard (mechanical read-only verification for the 10 read-only specialists + verifying `tiny-village-qa-runner` has no `edit_file`/`write_file`, uses `commandExecutionPolicy: sandbox`, and returned clean-tree `git status --short` evidence).

#### Complete Subagent Roster

| # | Filename & `name` | Tier | Sources Merged | On-Demand Domain Skills (in body) |
| --- | --- | --- | --- | --- |
| 1 | `tiny-village-architecture-scout` | Read-only | `.zcode/agents/tiny-village-architecture-scout.md` | `architecture`, `brooks-audit`, `architecture-decision-records` |
| 2 | `tiny-village-planning-actions` | Read-only | `.zcode/agents/tiny-village-planning-actions.md` + `.github/agents/goap-planning.agent.md` + `tiny_actor_goals.py` | `invariant-guard`, `bdi-mental-states`, `game-design` |
| 3 | `tiny-village-world-state` | Read-only | `.zcode/agents/tiny-village-world-state.md` + `tiny_snapshot.py`, `tiny_world_restore.py`, `tiny_actor_restore.py`, `tiny_economy_snapshot.py` | `invariant-guard`, `architecture` |
| 4 | `tiny-village-llm-contracts` | Read-only | `.zcode/agents/tiny-village-llm-contracts.md` + `.github/agents/decision-loop-integration.agent.md` + `.github/agents/output-interpreter.agent.md` | `tool-design`, `context-fundamentals`, `context-degradation`, `context-optimization`, `langchain`, `langgraph`, `langgraph-error-handling` |
| 5 | `tiny-village-runtime-memory` | Read-only | `.zcode/agents/tiny-village-runtime-memory.md` | `agent-memory-systems` (read targeted slices — >800 lines), `context-compression`, `filesystem-context` |
| 6 | `tiny-village-social-narrative` | Read-only | `.zcode/agents/tiny-village-social-narrative.md` + `.github/agents/social-interaction.agent.md` + `.github/agents/storytelling.agent.md` + `tiny_economic_simulation.py`, `tiny_achievements.py` | `bdi-mental-states`, `multi-agent-patterns`, `game-design` |
| 7 | `tiny-village-ui-simulation` | Read-only | `.zcode/agents/tiny-village-ui-simulation.md` + `tiny_village_art.py` | `game-design` |
| 8 | `tiny-village-test-ci` | Read-only | `.zcode/agents/tiny-village-test-ci.md` + `.github/agents/system-integration.agent.md` (test-design checklists; proposes commands) | `brooks-test`, `pytest-coverage`, `gh-fix-ci`, `langgraph-testing-evaluation` |
| 9 | `tiny-village-reviewer` | Read-only | `.zcode/agents/tiny-village-reviewer.md` (updated for `.agents/` scope & Option 1A QA-runner exception) | `brooks-audit`, `brooks-test`, `invariant-guard` |
| 10 | `tiny-village-security-reviewer` *(Antigravity-only)* | Read-only | `.github/agents/se-security-reviewer.agent.md` (tailored to Tiny Village: OWASP Top 10, OWASP LLM Top 10, prompt/output injection, save/load deserialization in `tiny_snapshot.py`/`tiny_*_restore.py`, secrets/supply-chain hygiene; strips web/payment boilerplate and file-creation instructions) | `dependency-management-deps-audit` |
| 11 | `tiny-village-qa-runner` *(Antigravity-only)* | Command-only validator (`sandbox`, no edit/write tools) | `.github/agents/qa-subagent.agent.md` + `.github/agents/system-integration.agent.md` + `docs/agents/team-coordination.md §3` | `diagnosing-bugs`, `pytest-coverage`, `brooks-test`, `gh-fix-ci` |

#### Bounded Execution Contract for `tiny-village-qa-runner`
- **Permitted commands:**
  - Canonical CI checks: `python -B scripts/run_ci_checks.py --profile <core|dev|visual>` (and offline ML profiles only when explicitly authorized by coordinator).
  - Targeted unit/integration tests and coverage: `pytest ...` / `python -B -m unittest ...` with coverage/temp outputs explicitly directed outside the repository working tree (e.g., `--cov-report=annotate:/tmp/tiny-village-qa/cov_annotate`, `COVERAGE_FILE=/tmp/tiny-village-qa/.coverage`, `PYTHONDONTWRITEBYTECODE=1`).
  - Read-only repository inspection: `git status`, `git diff`, `git log`, `rg`, `find`, `ls`, `wc`.
  - Read-only verification scripts (`validate_*.py`, `verify_*.py`, or static check one-liners) only after confirming they do not write into tracked paths.
  - Read-only GitHub Actions inspection via `gh pr checks` / `gh run view` when network and GitHub auth are available (e.g., Remote Agents or unsandboxed CLI); if network-isolated locally, return `blocked` for the coordinator to run. Never run `gh auth login` or mutating `gh` commands.
- **Prohibited actions:**
  - Creating, modifying, or deleting any file inside the repository working tree (including via shell redirection, `sed -i`, `python -c`, `pip install`, or in-tree cache/coverage outputs).
  - Any mutating git operation (`git add`, `commit`, `push`, `checkout`, `reset`, `stash`, `clean`).
  - Network installs, downloading model weights, or modifying `requirements/` lockfiles.
  - Editing code to fix failures it discovers (returns exact repro commands, exit codes, and stdout/stderr evidence to the coordinator).
- **Mandatory clean-tree check:** Capture `git status --short` before and after running commands and report both in the return packet so the coordinator and `tiny-village-reviewer` can confirm zero working-tree side effects.

---

### 5.3 Curated Skills Import (`.agents/skills/` — 26 New + 15 Existing = 41 Total)

#### Existing Skills (Untouched — 15 Skills)
Keep all 15 existing AAS catalog skills under `.agents/skills/` completely unmodified: `address-github-comments`, `agent-evaluation`, `agent-memory-systems`, `agents-md`, `ai-agents-architect`, `architecture`, `architecture-decision-records`, `autonomous-agents`, `brooks-audit`, `brooks-test`, `dependency-management-deps-audit`, `diagnosing-bugs`, `game-design`, `invariant-guard`, `langgraph`.

#### Newly Imported & Reformatted Skills (26 Skills)

| Category | Skills to Import (26) | Source | Key Adaptations |
| --- | --- | --- | --- |
| **Coordination (1)** | `team-coordination` | `.zcode/skills/team-coordination/` | Rewrite for Antigravity native subagents (11-agent roster), `read_file`-only path-packet rule, bounded `tiny-village-qa-runner` (Option 1A), conditional/optional external memory MCP note, LF line endings, < 10 KB body. |
| **AI / Agent & Context Engineering (9)** | `bdi-mental-states`, `multi-agent-patterns`, `context-fundamentals`, `context-compression`, `context-degradation`, `context-optimization`, `filesystem-context`, `tool-design`, `advanced-evaluation` | `.github/skills/<name>/` | Concise third-person `"Use when..."` descriptions with negative triggers (e.g., `advanced-evaluation` disambiguated from existing `agent-evaluation`); replace stray Claude-specific phrasing in `context-fundamentals`; copy supporting `references/` and `scripts/` intact with explicit interpreter calls (`python3 scripts/...`). |
| **LangChain & LangGraph (6)** | `langchain`, `langgraph-project-setup`, `langgraph-agent-patterns`, `langgraph-state-management`, `langgraph-error-handling`, `langgraph-testing-evaluation` | `.github/skills/<name>/` | Normalize CRLF → LF (`langchain`); disambiguate each `langgraph-*` description from existing `langgraph` and from each other using negative triggers; replace stray `Claude` mentions with tool-neutral wording; copy supporting `references/`, `scripts/`, `assets/` intact; add Tiny Village team-coordination boundary note to `langgraph-testing-evaluation`. |
| **LangSmith (4)** | `langsmith-fetch`, `langsmith-trace`, `langsmith-evaluator`, `langsmith-dataset` | `.github/skills/<name>/` | Normalize CRLF → LF; replace `"INVOKE THIS SKILL..."` descriptions with concise third-person `"Use when..."` + negative triggers (require LangSmith platform usage; don't trigger for generic offline evaluation); convert `<oneliner>`/`<setup>` XML wrappers to clean Markdown; replace `Claude` mentions; add team-coordination boundary note (read-only specialists don't run CLI/network fetches or edit code; coordinator/authorized runner executes). |
| **Python & Repo Workflow (6)** | `pytest-coverage`, `refactor`, `gh-fix-ci`, `git-commit`, `documentation-writer`, `mermaid-diagrams` | `.github/skills/<name>/` | Normalize CRLF → LF; drop Claude-specific `allowed-tools:` frontmatter (`git-commit`); omit Codex-only `agents/openai.yaml` from `gh-fix-ci`; replace `gh auth login` with non-interactive `gh auth status` in `gh-fix-ci` (and disambiguate `gh-fix-ci` from `address-github-comments`); align `pytest-coverage` with `scripts/run_ci_checks.py`, `/tmp/tiny-village-qa/` coverage outputs, and Tiny Village's no-permissive-mocks rule; add explicit **Team Coordination Boundaries** sections to `pytest-coverage`, `refactor`, `gh-fix-ci`, `git-commit`, and `documentation-writer` enforcing one-writer rules. |

#### Formatting Standards Applied to Every Imported Skill
1. **Frontmatter:** Only standard Antigravity/Agent Skills fields (`name`, `description`, optional `license`). `name` matches directory name (lowercase kebab-case, <= 64 chars). `description` is concise third-person (`Use when...` + `Don't use for...` where vocabulary overlaps), <= 300 chars target (hard max 1,024 chars).
2. **Line endings & ceilings:** All imported text files use LF (`\n`), UTF-8. Every imported `SKILL.md` body stays strictly <= 24,000 bytes and <= 800 lines.
3. **Budget verification:**
   - Existing 15 `.agents/skills/`: ~1,570 metadata tokens
   - 26 newly imported `.agents/skills/`: ~2,600 metadata tokens (tightened descriptions)
   - 11 `.agents/agents/`: ~900 metadata tokens
   - **Projected total:** ~5,070 tokens (~25% of the 20,000-token shared customization budget), leaving generous headroom for connected plugins and MCP tools without risking description eviction.
4. **Team-coordination compatibility:** Every skill that instructs executing commands, editing code, or performing git/GitHub mutations includes a brief **Team Coordination Boundary** block stating:
   - Read-only specialists (`tiny-village-*` except `tiny-village-qa-runner`) use the skill for analysis/proposals only and return exact commands/patches to the coordinator.
   - `tiny-village-qa-runner` may execute bounded read-only inspection/test commands with off-tree scratch outputs (`/tmp/tiny-village-qa/`), never editing tracked files or committing.
   - Only the primary coordinator edits repository files, commits, or mutates PRs/issues.
5. **Supporting files & scripts:** All bundled `references/`, `scripts/`, and `assets/` from source skills are copied (excluding Codex-only `agents/openai.yaml`). Any script invocation in `SKILL.md` invokes its interpreter explicitly (`python3 scripts/...`, `bash scripts/...`).

---

### 5.4 Memory Bank and Verification Plan

#### Memory Bank Closeout
- Add `memory-bank/tasks/TASK045-antigravity-customizations.md` and register it in `memory-bank/tasks/_index.md` on the same date, recording verified outcomes, static checks, independent review findings, optional `~/.zcode/agents/tiny-village-reviewer.md` local re-sync note, and pending fresh-session runtime verification.

#### Verification Layers (Reported Separately per `team-coordination.md §12`)
1. **Defined (Static checks — verified in this session):**
   - YAML frontmatter validation across `.agents/rules/team-coordination.md`, all 11 `.agents/agents/*.md`, and all 41 `.agents/skills/*/SKILL.md` (required fields, `name` == folder/filename, valid `trigger: always_on` on rule, `description` <= 1,024 chars).
   - Subagent tool allowlist validation: every entry in every `.agents/agents/*.md` `tools:` list belongs strictly to Antigravity's verified wire names (`read_file`, `send_message` for the 10 read-only roles; `read_file`, `run_command`, `manage_task`, `send_message` for `tiny-village-qa-runner`); zero legacy/Zcode/Copilot tool names; zero `edit_file`/`write_file` tools anywhere; frontmatter `skills:` contains only `//.agents/skills/team-coordination`.
   - File & link check: every repository-relative path (including all on-demand skill paths and refreshed runtime module paths) and markdown link in `docs/agents/team-coordination.md`, `AGENTS.md`, `GEMINI.md`, `.agents/rules/team-coordination.md`, `.agents/skills/team-coordination/SKILL.md`, `.agents/agents/*.md`, and the 2 edited `.zcode/` lines exists on disk.
   - Size, line-ending, and budget check: LF line endings on all new/edited text files; `.agents/rules/team-coordination.md` <= 24 KB; every newly imported `SKILL.md` body <= 24 KB and <= 800 lines; aggregate metadata token estimate for all 41 skills + 11 subagents well below 20,000 tokens.
   - Cleanliness check: existing 15 `.agents/skills/` and `.github/` show zero diff; `.zcode/` shows ONLY the 2 targeted `.mdc` link fixes in `.zcode/AGENTS.md` and `.zcode/agents/tiny-village-reviewer.md`; `.agents/rules/team-coordination.mdc` is removed cleanly; no `007` skill added; no Codex `openai.yaml`, Claude `allowed-tools:`, or `gh auth login` left in imported skills.
2. **Independent Review (verified in this session):**
   - Dispatch a fresh read-only reviewer subagent to audit the final diff, policy parity, tool allowlists, Option 1A/2A compliance, and verification receipts. Fix any valid findings and re-check.
3. **Discovered & Invoked (Runtime verification — requires fresh Antigravity session after commit/push):**
   - Report clearly that runtime discovery and invocation of `.agents/rules/team-coordination.md`, `.agents/agents/tiny-village-*.md`, and the 26 newly imported `.agents/skills/` require a **fresh Antigravity session** (both local and Remote Agents after pushing the branch/PR) to confirm:
     1. `.agents/rules/team-coordination.md` appears in `<user_rules>`.
     2. All 41 `.agents/skills/` appear in `list_skills` without description eviction.
     3. All 11 `tiny-village-*` custom subagents appear as invocable types in `invoke_subagent`, and both a read-only specialist (`tiny-village-architecture-scout` or `tiny-village-reviewer`) and `tiny-village-qa-runner` execute cleanly without hanging on tool validation or truncating skills.

---

## 6. Calls Made During Design Review & Left to the Builder

### Designer Calls Settled from Builder Check (For Owner Review)
1. **Lean subagent `skills:` frontmatter (`//.agents/skills/team-coordination` only):** Instead of preloading 2–8 domain skills per subagent in YAML frontmatter (which risks silently truncating the untouched 31.2 KB `agent-memory-systems/SKILL.md` at Antigravity's 24 KB preload cap and inflating `tiny-village-llm-contracts` by ~27K tokens), each subagent preloads only `team-coordination` and lists its domain skills in a **"Recommended On-Demand Skills"** table in the Markdown body for targeted `read_file` loading.
2. **Refreshed runtime focus paths (Nov–Dec 2026 modules):** `docs/agents/team-coordination.md §4` and `.agents/agents/*.md` include the 8 core runtime modules added since TASK023 (`tiny_snapshot.py`, `tiny_world_restore.py`, `tiny_actor_restore.py`, `tiny_economy_snapshot.py`, `tiny_economic_simulation.py`, `tiny_achievements.py`, `tiny_actor_goals.py`, `tiny_village_art.py`)—especially critical for `tiny-village-world-state` and `tiny-village-security-reviewer`—accepting that untouched `.zcode/agents/*.md` keep their Oct 2026 module lists until a future Zcode sync.

### Left to the Builder (Implementation Plan & Execution)
- Exact wording of domain-specific checklists merged from the 6 Tiny Village `.github/agents/*.agent.md` files into the corresponding `.agents/agents/tiny-village-*.md` files.
- Exact copy-and-reformat automation vs manual edits for the 25 `.github/skills/` directories (while guaranteeing every file passes all static checks).
- Exact phrasing of negative triggers in skill descriptions and the concise Team Coordination Boundary callout block.
- Exact disposable static verification script/commands (run inline via `python3 -c`, not committed to the repo).
- Exact formatting of `memory-bank/tasks/TASK045-antigravity-customizations.md` matching neighboring `TASK023`/`TASK044` conventions.
