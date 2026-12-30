# Antigravity Customizations Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Mirror Tiny Village's team-coordination policy natively for Antigravity, create 11 Antigravity custom subagents under `.agents/agents/` (10 strictly read-only specialists + 1 Antigravity-only command-bounded QA runner), and import 26 curated repo-relevant skills (1 from `.zcode/skills/`, 25 from `.github/skills/`) into `.agents/skills/`.

**Architecture:** Update the canonical coordination policy (`docs/agents/team-coordination.md`) first, then propagate exact parity to entry points (`AGENTS.md`, `GEMINI.md`, `.agents/rules/team-coordination.md`, `.agents/skills/team-coordination/SKILL.md`, and 2 minimal cross-link fixes in `.zcode/`). Import and normalize all 25 curated `.github/skills/` directories into `.agents/skills/` before authoring the 11 `.agents/agents/tiny-village-*.md` subagents so every wired and on-demand skill path resolves on disk when static checks run.

**Tech Stack:** Markdown + YAML frontmatter (Antigravity Rules, Custom Subagents, Agent Skills open standard), Python 3.12 stdlib (zero external packages needed for static validation), Git.

**Spec:** [`docs/superpowers/specs/2026-12-29-antigravity-customizations-design.md`](../specs/2026-12-29-antigravity-customizations-design.md)

## Global Constraints

- **One-writer invariant (Option 1A):** Primary coordinator is the sole repository file writer. Zero `edit_file` or `write_file` tools on any subagent. Ten read-only specialists use `tools: [read_file, send_message]` and `commandExecutionPolicy: off`. `tiny-village-qa-runner` (Antigravity-only) uses `tools: [read_file, run_command, manage_task, send_message]` and `commandExecutionPolicy: sandbox`, with prompt-enforced non-mutation verified via before/after `git status --short` and off-tree outputs under `/tmp/tiny-village-qa/`.
- **Verified Antigravity wire tool names only:** Only `read_file`, `run_command`, `manage_task`, and `send_message` may appear in `.agents/agents/*.md` `tools:` lists. Never include legacy or foreign names (`Read`, `Grep`, `Glob`, `Bash`, `view_file`, `grep_search`, `find_by_name`, `list_dir`, `edit_file`, `write_file`).
- **Lean subagent preload:** Every `.agents/agents/*.md` sets `mainAgent: false`, `subagent: true`, `model: inherit`, and `skills: [//.agents/skills/team-coordination]` only. Domain skills are listed in a Markdown body table (`Recommended On-Demand Skills`) using repo-relative `.agents/skills/<name>/SKILL.md` paths.
- **Boundary preservation (Option 2A):** Do not modify the existing 15 `.agents/skills/` AAS catalog directories, `.agents/007/`, `.github/`, `docs/decisions.md`, or runtime Python files. Inside `.zcode/`, modify **only** the two stale `.mdc` cross-link lines in `.zcode/AGENTS.md:56` and `.zcode/agents/tiny-village-reviewer.md:52`. Mark both `tiny-village-security-reviewer` and `tiny-village-qa-runner` explicitly as **Antigravity-only** in `docs/agents/team-coordination.md`.
- **Antigravity format & size ceilings:** LF (`\n`) UTF-8 on all created/modified files; `.agents/rules/team-coordination.md` <= 24,000 bytes with `trigger: always_on`; every imported `SKILL.md` frontmatter contains only standard fields (`name`, `description`, optional `license`), `name == directory name` (<= 64 chars), `description` concise third-person <= 1,024 chars (target <= 300 chars), body <= 24,000 bytes and <= 800 lines; `.agents/skills/team-coordination/SKILL.md` < 10,000 bytes; aggregate metadata across all 41 skills + 11 subagents comfortably below the 20,000-token customization budget (target < 8,000 tokens).
- **Verification discipline (`team-coordination.md §12`):** Report `defined`, `discovered`, and `invoked` separately; static validation and independent review run in this session, while runtime discovery/invocation require a fresh Antigravity session after commit/push.

## Review Focus

1. **Unmapped/legacy subagent tool names causing silent hangs:** Any occurrence of `Read`, `Grep`, `Glob`, `Bash`, `view_file`, `grep_search`, `find_by_name`, `list_dir`, `edit_file`, or `write_file` in `.agents/agents/*.md` `tools:` fails Task 5's allowlist check.
2. **Malformed YAML frontmatter, invalid rule triggers, or CRLF leftovers:** Missing/non-matching `name`, unquoted YAML colons, non-standard keys (`allowed-tools:`), missing `trigger: always_on`, or `\r\n` bytes fail Tasks 1–5's stdlib frontmatter parser and line-ending checks.
3. **24 KB preload truncation or 20,000-token metadata budget overrun:** Any subagent wiring more than `//.agents/skills/team-coordination` in frontmatter, any imported `SKILL.md` body > 24,000 bytes or > 800 lines, or total 41-skill + 11-agent metadata > 10,000 estimated tokens fails Tasks 1–5.
4. **Over-broad find/replace corrupting valid examples or leaving foreign tool instructions behind:** Corrupting `ChatAnthropic(model="claude-...")` in `langchain`/`langgraph-project-setup`, leaving `gh auth login` or Codex `agents/openai.yaml` in `gh-fix-ci`, leaving `<oneliner>`/`<setup>`/`INVOKE THIS SKILL`/`Notes for Claude` in `langsmith-*`, or dirtying any of the 15 existing `.agents/skills/` fails Tasks 2–4 & 6.
5. **Cross-document drift or dangling paths after removing `.agents/rules/team-coordination.mdc`:** Any remaining active `.mdc` link, mismatch between the 11-agent roster across `docs/agents/team-coordination.md`, `.agents/skills/team-coordination/SKILL.md`, and `.agents/agents/*.md`, or nonexistent repo/skill path referenced by an agent fails Tasks 1, 5, and 6.

---

## File Structure Map

| Area | Files | Responsibility |
| --- | --- | --- |
| Canonical policy & entry points (Task 1) | `docs/agents/team-coordination.md`, `AGENTS.md`, `GEMINI.md`, `.agents/rules/team-coordination.md` (replaces `.mdc`), `.agents/skills/team-coordination/SKILL.md`, `.zcode/AGENTS.md:56`, `.zcode/agents/tiny-village-reviewer.md:52` | Single source of truth for the 11-agent Antigravity roster, Option 1A QA-runner contract, Option 2A Antigravity-only annotations, refreshed Dec 2026 focus paths, always-on Antigravity rule, and Antigravity coordination skill. |
| AI / Agent & Context skills (Task 2) | `.agents/skills/{bdi-mental-states,multi-agent-patterns,context-fundamentals,context-compression,context-degradation,context-optimization,filesystem-context,tool-design,advanced-evaluation}/` | 9 cognitive-agent and context-engineering skills imported from `.github/skills/` with supporting `references/` and `scripts/`. |
| LangChain / LangGraph / LangSmith skills (Task 3) | `.agents/skills/{langchain,langgraph-project-setup,langgraph-agent-patterns,langgraph-state-management,langgraph-error-handling,langgraph-testing-evaluation,langsmith-fetch,langsmith-trace,langsmith-evaluator,langsmith-dataset}/` | 10 framework & observability skills indexed in `AGENTS.md §2.1`, normalized to LF/Markdown with negative triggers and team-coordination boundaries. |
| Python & Repo Workflow skills (Task 4) | `.agents/skills/{pytest-coverage,refactor,gh-fix-ci,git-commit,documentation-writer,mermaid-diagrams}/` | 6 engineering workflow skills adapted for Antigravity, Tiny Village's `scripts/run_ci_checks.py`, non-interactive `gh`, and one-writer boundaries. |
| Antigravity custom subagents (Task 5) | `.agents/agents/tiny-village-{architecture-scout,planning-actions,world-state,llm-contracts,runtime-memory,social-narrative,ui-simulation,test-ci,reviewer,security-reviewer,qa-runner}.md` | 10 strictly read-only specialists + 1 command-bounded QA runner, all wired to `//.agents/skills/team-coordination` with on-demand skill tables and Dec 2026 focus paths. |
| Memory Bank & closeout (Task 6) | `memory-bank/tasks/TASK045-antigravity-customizations.md`, `memory-bank/tasks/_index.md` | Resumable task record, full static validation receipt, independent read-only review, and explicit pending fresh-session runtime verification checklist. |

---

### Task 1: Canonical Policy, Entry Points, Always-On Rule, and Coordination Skill

**Files:**
- Modify: `docs/agents/team-coordination.md` (§1, §3, §4, §6, §12)
- Delete: `.agents/rules/team-coordination.mdc`
- Create: `.agents/rules/team-coordination.md`
- Modify: `GEMINI.md:1-38`
- Modify: `AGENTS.md:10-16,42-56,94`
- Modify: `.zcode/AGENTS.md:56`
- Modify: `.zcode/agents/tiny-village-reviewer.md:52`
- Create: `.agents/skills/team-coordination/SKILL.md`

**Interfaces:**
- Consumes: Approved spec (`docs/superpowers/specs/2026-12-29-antigravity-customizations-design.md`), `.zcode/skills/team-coordination/SKILL.md`.
- Produces:
  - Canonical 11-agent routing table and Option 1A/2A rules in `docs/agents/team-coordination.md`.
  - Always-on Antigravity rule `.agents/rules/team-coordination.md` (`trigger: always_on`).
  - Preload-safe coordination skill `//.agents/skills/team-coordination` (`< 10,000` bytes, consumed by all 11 subagents in Task 5).

- [ ] **Step 1: Update `docs/agents/team-coordination.md` (canonical policy first)**

Edit `docs/agents/team-coordination.md` to:
1. Update the header prose (line 5) from `.agents/rules/team-coordination.mdc` to `.agents/rules/team-coordination.md`.
2. Update §1 Platform entry points table (Antigravity / Gemini CLI row): loads root `GEMINI.md`, `.agents/rules/team-coordination.md` (`trigger: always_on`), `.agents/skills/team-coordination/SKILL.md`, and 11 native subagents in `.agents/agents/tiny-village-*.md` (noting fresh-session Remote Agents discovery verification and `GEMINI.md`/`AGENTS.md` + `define_subagent` fallback).
3. Update §3 One writer and independent specialists:
   - Retain coordinator as sole repository writer.
   - Keep the 9 core specialists (Zcode + Antigravity) and `tiny-village-security-reviewer` (Antigravity-only) mechanically read-only (`Read, Grep, Glob` in Zcode; `read_file, send_message` with `commandExecutionPolicy: off` in Antigravity).
   - Replace the "no command-running validation role" sentence with the documented Antigravity-only **`tiny-village-qa-runner`** role (Option 1A): `tools: [read_file, run_command, manage_task, send_message]`, `commandExecutionPolicy: sandbox`, no `edit_file`/`write_file`; explicitly document that Antigravity's sandbox mounts workspace folders read-write (and Remote Agents defaults to `Turbo`), so repo non-mutation is prompt-enforced plus verified via before/after `git status --short`; list permitted commands (`python -B scripts/run_ci_checks.py --profile <core|dev|visual>`, targeted `pytest`/`unittest` with off-tree `/tmp/tiny-village-qa/` outputs, read-only `git`/`rg`/`find`/`ls`/`wc`, non-mutating `validate_*.py`/`verify_*.py`, read-only `gh pr checks`/`gh run view` with coordinator fallback on network-isolated local sandboxes) and prohibited actions (no repo file writes, no mutating git, no package/model installs, no lock edits).
4. Update §4 Routing table:
   - Refresh focus paths with the 8 Nov–Dec 2026 core runtime modules: `tiny_actor_goals.py` (`planning-actions`); `tiny_snapshot.py`, `tiny_world_restore.py`, `tiny_actor_restore.py`, `tiny_economy_snapshot.py` (`world-state`); `tiny_economic_simulation.py`, `tiny_achievements.py` (`social-narrative`); `tiny_village_art.py` (`ui-simulation`); update `reviewer` focus paths to `.agents/rules/*.md`, `.agents/agents/*.md`, `.agents/skills/`.
   - Add `tiny-village-security-reviewer` *(Antigravity-only, read-only)* covering `tiny_brain_io.py`, `tiny_output_interpreter.py`, `tiny_prompt_builder.py`, `tiny_snapshot.py`, `tiny_world_restore.py`, `tiny_actor_restore.py`, `tiny_economy_snapshot.py`, `requirements/`, `.github/workflows/`.
   - Add `tiny-village-qa-runner` *(Antigravity-only, command-running validator)* covering `scripts/run_ci_checks.py`, `tests/`, root `test_*.py`, `validate_*.py`, `verify_*.py`, `.github/workflows/`.
   - Clarify `Tools` column for Zcode vs Antigravity.
5. Update §6 Assignment template: note that Antigravity read-only specialists have `read_file` + `send_message` without shell search, so coordinator packets must supply concrete target paths and relevant `rg`/`git diff` excerpts (or `tiny-village-qa-runner` search output).
6. Update §12 Verification layers: apply `defined`, `installed`, `discovered`, `invoked` separately to both Zcode and Antigravity (local + Remote Agents fresh-session check).

- [ ] **Step 2: Replace `.agents/rules/team-coordination.mdc` with `.agents/rules/team-coordination.md`**

Create `.agents/rules/team-coordination.md` (LF, < 2 KB) with exact YAML frontmatter:
```yaml
---
trigger: always_on
description: "Tiny Village contributor team coordination — primary coordinator is the sole repository writer, delegating to read-only specialists and the bounded QA runner under docs/agents/team-coordination.md."
---
```
Body routes to `docs/agents/team-coordination.md`, `.agents/skills/team-coordination/SKILL.md`, and `.agents/agents/tiny-village-*.md`, summarizing the one-writer invariant, the 10 read-only specialists (`read_file` + `send_message`), the Antigravity-only bounded `tiny-village-qa-runner` exception (clean-tree `git status --short`), Memory Bank / `docs/decisions.md` discipline, and fallback reporting. Then remove `.agents/rules/team-coordination.mdc` via `git rm .agents/rules/team-coordination.mdc`.

- [ ] **Step 3: Update `GEMINI.md`, `AGENTS.md`, and the 2 minimal `.zcode/` cross-link lines**

1. `GEMINI.md`: replace `.agents/rules/team-coordination.mdc` with `.agents/rules/team-coordination.md`; note `.agents/agents/tiny-village-*.md` (10 read-only specialists + Antigravity-only `tiny-village-qa-runner`) and `.agents/skills/team-coordination/SKILL.md`, plus fresh-session/fallback note.
2. `AGENTS.md`:
   - Line 11: describe `.agents/` as holding `rules/team-coordination.md`, `agents/tiny-village-*.md` (11 Antigravity subagents), and `skills/` (15 byte-exact AAS catalog skills + `team-coordination` + 25 curated repo skills), preserving `.agents/007/` note.
   - Line 45 (§2.1): note the LangChain/LangGraph/LangSmith skills live in `.github/skills/` for Copilot and are mirrored in `.agents/skills/` for Antigravity discovery.
   - Lines 55 & 94 (§3 & §4): update Antigravity entry points (`.agents/rules/team-coordination.md`, `.agents/agents/tiny-village-*.md`, `.agents/skills/team-coordination/SKILL.md`), note the 10 read-only specialists + Antigravity-only command-bounded `tiny-village-qa-runner` with coordinator as sole writer, and keep `.zcode/` and `.github/` placement rules intact.
3. `.zcode/AGENTS.md:56`: update `Antigravity uses GEMINI.md and .agents/rules/team-coordination.mdc` → `Antigravity uses GEMINI.md, .agents/rules/team-coordination.md, and .agents/agents/tiny-village-*.md`.
4. `.zcode/agents/tiny-village-reviewer.md:52`: update `.agents/rules/*.mdc` → `.agents/rules/*.md`, `.agents/agents/*.md`.

- [ ] **Step 4: Create `.agents/skills/team-coordination/SKILL.md`**

Adapt `.zcode/skills/team-coordination/SKILL.md` for Antigravity (LF, strictly < 10,000 bytes, <= 250 lines):
- YAML frontmatter: `name: team-coordination`, concise third-person `description` (`"Use when coordinating multi-subsystem work, delegating to Tiny Village subagents, running bounded QA checks, or closing out reviews and Memory Bank tasks in Antigravity. Don't use for trivial single-file edits that need no delegation."`).
- Include all 11 Antigravity subagents (`invoke_subagent` with exact `tiny-village-*` names; `define_subagent` fallback if not yet discovered in Remote Agents), refreshed Dec 2026 focus paths, explicit path-packet rule for `read_file`-only specialists, Option 1A bounded execution rules for `tiny-village-qa-runner`, conditional/optional external memory MCP wording (never assuming Zcode's `mem0ry4ai` server exists), D003/D013–D015 invariants, canonical CI runner (`python -B scripts/run_ci_checks.py --profile <core|dev|visual>`), and verification-layer separation.

- [ ] **Step 5: Verify Task 1 statically (stdlib-only)**

Run:
```bash
python3 -c '
import os, re, subprocess

def parse_fm(path):
    raw = open(path, "rb").read()
    assert b"\r\n" not in raw, f"CRLF in {path}"
    txt = raw.decode("utf-8")
    m = re.match(r"^---\n(.*?)\n---\n(.*)", txt, re.S)
    assert m, f"missing frontmatter in {path}"
    fm, body = {}, m.group(2)
    lines = m.group(1).splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            i += 1; continue
        km = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        assert km, f"bad YAML line in {path}: {line!r}"
        k, v = km.group(1), km.group(2).strip()
        assert k not in fm, f"duplicate YAML key {k} in {path}"
        if v in (">", ">-", "|", "|-"):
            parts = []
            i += 1
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                parts.append(lines[i].strip())
                i += 1
            fm[k] = " ".join(p for p in parts if p)
            continue
        elif v == "":
            items = []
            i += 1
            while i < len(lines) and re.match(r"^\s+-\s+", lines[i]):
                items.append(re.sub(r"^\s+-\s+", "", lines[i]).strip().strip("\x27\""))
                i += 1
            fm[k] = items
            continue
        else:
            if (v.startswith("\"") and v.endswith("\"")) or (v.startswith("\x27") and v.endswith("\x27")):
                v = v[1:-1]
            else:
                assert ": " not in v, f"unquoted colon in {path} key {k}: {v!r}"
            fm[k] = v
            i += 1
    return fm, body, raw

assert not os.path.exists(".agents/rules/team-coordination.mdc"), "stale .mdc still exists"

rfm, rbody, rraw = parse_fm(".agents/rules/team-coordination.md")
assert len(rraw) <= 24000, "rule > 24KB"
assert rfm.get("trigger") == "always_on", f"bad trigger: {rfm}"
assert rfm.get("description"), "missing rule description"

sfm, sbody, sraw = parse_fm(".agents/skills/team-coordination/SKILL.md")
assert len(sraw) < 10000, f"skill too large for preload: {len(sraw)}"
assert set(sfm.keys()) <= {"name", "description", "license"}, f"extra keys: {sfm.keys()}"
assert sfm["name"] == "team-coordination"
assert 20 <= len(sfm["description"]) <= 1024

for p in [
    "docs/agents/team-coordination.md", "AGENTS.md", "GEMINI.md",
    ".agents/rules/team-coordination.md", ".agents/skills/team-coordination/SKILL.md",
    ".zcode/AGENTS.md", ".zcode/agents/tiny-village-reviewer.md",
]:
    raw = open(p, "rb").read()
    assert b"\r\n" not in raw, f"CRLF in {p}"
    assert ".mdc" not in raw.decode("utf-8"), f"stale .mdc ref in {p}"

expected_agents = [
    "tiny-village-architecture-scout", "tiny-village-planning-actions",
    "tiny-village-world-state", "tiny-village-llm-contracts",
    "tiny-village-runtime-memory", "tiny-village-social-narrative",
    "tiny-village-ui-simulation", "tiny-village-test-ci",
    "tiny-village-reviewer", "tiny-village-security-reviewer",
    "tiny-village-qa-runner",
]
for p in ["docs/agents/team-coordination.md", ".agents/skills/team-coordination/SKILL.md"]:
    txt = open(p, encoding="utf-8").read()
    for a in expected_agents:
        assert a in txt, f"missing {a} in {p}"

zdiff = subprocess.check_output(["git", "diff", "--name-only", "--", ".zcode/"], text=True).splitlines()
assert set(zdiff) == {".zcode/AGENTS.md", ".zcode/agents/tiny-village-reviewer.md"}, f"unexpected .zcode diff: {zdiff}"
print("TASK 1 PASS")
'
```
Expected: `TASK 1 PASS`

- [ ] **Step 6: Commit Task 1 (including spec & plan)**

```bash
git add docs/superpowers/specs/2026-12-29-antigravity-customizations-design.md docs/superpowers/plans/2026-12-29-antigravity-customizations.md docs/agents/team-coordination.md AGENTS.md GEMINI.md .agents/rules/team-coordination.md .agents/skills/team-coordination/SKILL.md .zcode/AGENTS.md .zcode/agents/tiny-village-reviewer.md
git rm -f --ignore-unmatch .agents/rules/team-coordination.mdc
git commit -m "docs(agents): mirror team-coordination rule, policy, and skill for Antigravity"
```

---

### Task 2: Curated Skills Import — AI/Agent & Context Engineering (9 Skills)

**Files:**
- Create: `.agents/skills/bdi-mental-states/` (from `.github/skills/bdi-mental-states/`)
- Create: `.agents/skills/multi-agent-patterns/` (from `.github/skills/multi-agent-patterns/`)
- Create: `.agents/skills/context-fundamentals/` (from `.github/skills/context-fundamentals/`)
- Create: `.agents/skills/context-compression/` (from `.github/skills/context-compression/`)
- Create: `.agents/skills/context-degradation/` (from `.github/skills/context-degradation/`)
- Create: `.agents/skills/context-optimization/` (from `.github/skills/context-optimization/`)
- Create: `.agents/skills/filesystem-context/` (from `.github/skills/filesystem-context/`)
- Create: `.agents/skills/tool-design/` (from `.github/skills/tool-design/`)
- Create: `.agents/skills/advanced-evaluation/` (from `.github/skills/advanced-evaluation/`)

**Interfaces:**
- Consumes: Source skill folders under `.github/skills/<name>/`.
- Produces: 9 Antigravity-ready skill folders under `.agents/skills/<name>/` referenced by Task 5 subagent on-demand skill tables.

- [ ] **Step 1: Copy all 9 skill directories with supporting `references/` and `scripts/` intact and LF-normalized**

Copy each directory from `.github/skills/<name>/` to `.agents/skills/<name>/`, normalizing `\r\n` → `\n` on all UTF-8 text files (`.md`, `.py`, `.sh`, `.txt`, `.json`, `.yaml`, `.yml`) while preserving any binary files verbatim.

- [ ] **Step 2: Reformat YAML frontmatter, descriptions, and Antigravity/team-coordination alignment across the 9 `SKILL.md` files**

For each of the 9 `.agents/skills/<name>/SKILL.md` files:
1. Keep only `name`, `description`, and optional `license` in YAML frontmatter (`name` matches folder name).
2. Tighten `description` into concise third-person `"Use when..."` form (target <= 260 chars, max 1,024 chars) with explicit negative triggers where vocabulary overlaps:
   - `advanced-evaluation`: add `Don't use for basic evaluation strategy or framework comparisons (use agent-evaluation) or LangSmith platform pipelines (use langsmith-evaluator).`
   - `bdi-mental-states`: focus on Belief-Desire-Intention cognitive modeling and formal mental-state architectures; don't use for general GOAP planning alone.
   - `multi-agent-patterns`: focus on runtime multi-agent architecture (supervisor, swarm, hierarchical, blackboard); don't use for Tiny Village contributor delegation (use `team-coordination`).
   - `context-fundamentals`, `context-compression`, `context-degradation`, `context-optimization`, `filesystem-context`: disambiguate clearly from each other and from in-game villager memory (`agent-memory-systems`).
   - `tool-design`: focus on LLM tool/function-calling schema design and error ergonomics; don't use for MCP server setup.
3. In `context-fundamentals/SKILL.md` (line ~92): replace `CLAUDE.md files` with `AGENTS.md / GEMINI.md files`.
4. Ensure any script invocation in prose uses an explicit interpreter (`python3 scripts/...`, `bash scripts/...`), never bare executable paths.

- [ ] **Step 3: Verify Task 2 statically (stdlib-only)**

Run:
```bash
python3 -c '
import os, re, subprocess

def parse_skill_fm(path):
    raw = open(path, "rb").read()
    assert b"\r\n" not in raw, f"CRLF in {path}"
    txt = raw.decode("utf-8")
    m = re.match(r"^---\n(.*?)\n---\n(.*)", txt, re.S)
    assert m, f"bad frontmatter in {path}"
    fm, body = {}, m.group(2)
    lines = m.group(1).splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip(): i += 1; continue
        km = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        assert km, f"bad YAML line in {path}: {line!r}"
        k, v = km.group(1), km.group(2).strip()
        assert k not in fm, f"duplicate key {k} in {path}"
        if v in (">", ">-", "|", "|-"):
            parts = []; i += 1
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                parts.append(lines[i].strip()); i += 1
            fm[k] = " ".join(p for p in parts if p)
        else:
            if (v.startswith("\"") and v.endswith("\"")) or (v.startswith("\x27") and v.endswith("\x27")):
                v = v[1:-1]
            else:
                assert ": " not in v, f"unquoted colon in {path} key {k}: {v!r}"
            fm[k] = v; i += 1
    return fm, body, txt

skills = [
    "bdi-mental-states", "multi-agent-patterns", "context-fundamentals",
    "context-compression", "context-degradation", "context-optimization",
    "filesystem-context", "tool-design", "advanced-evaluation",
]
for s in skills:
    p = f".agents/skills/{s}/SKILL.md"
    fm, body, txt = parse_skill_fm(p)
    assert set(fm.keys()) <= {"name", "description", "license"}, f"bad keys in {s}: {fm.keys()}"
    assert fm["name"] == s, f"name mismatch in {s}"
    assert 20 <= len(fm["description"]) <= 1024, f"desc len in {s}"
    assert len(body.encode("utf-8")) <= 24000, f"body > 24KB in {s}"
    assert len(body.splitlines()) <= 800, f"body > 800 lines in {s}"
    assert "CLAUDE.md" not in txt, f"CLAUDE.md leftover in {s}"
    src_extras = sum(len(fs) for _, _, fs in os.walk(f".github/skills/{s}")) - 1
    dst_extras = sum(len(fs) for _, _, fs in os.walk(f".agents/skills/{s}")) - 1
    assert src_extras == dst_extras, f"extras mismatch in {s}: {src_extras} vs {dst_extras}"
    for root, _, fs in os.walk(f".agents/skills/{s}"):
        for fn in fs:
            fp = os.path.join(root, fn)
            if fn.endswith((".md", ".py", ".sh", ".txt", ".json", ".yaml", ".yml")):
                assert b"\r\n" not in open(fp, "rb").read(), f"CRLF in {fp}"

assert subprocess.check_output(["git", "diff", "--name-only", "--", ".github/"], text=True).strip() == ""
print("TASK 2 PASS")
'
```
Expected: `TASK 2 PASS`

- [ ] **Step 4: Commit Task 2**

```bash
git add .agents/skills/bdi-mental-states .agents/skills/multi-agent-patterns .agents/skills/context-fundamentals .agents/skills/context-compression .agents/skills/context-degradation .agents/skills/context-optimization .agents/skills/filesystem-context .agents/skills/tool-design .agents/skills/advanced-evaluation
git commit -m "chore(skills): import 9 AI agent and context engineering skills for Antigravity"
```

---

### Task 3: Curated Skills Import — LangChain, LangGraph, and LangSmith (10 Skills)

**Files:**
- Create: `.agents/skills/langchain/` (from `.github/skills/langchain/`)
- Create: `.agents/skills/langgraph-project-setup/` (from `.github/skills/langgraph-project-setup/`)
- Create: `.agents/skills/langgraph-agent-patterns/` (from `.github/skills/langgraph-agent-patterns/`)
- Create: `.agents/skills/langgraph-state-management/` (from `.github/skills/langgraph-state-management/`)
- Create: `.agents/skills/langgraph-error-handling/` (from `.github/skills/langgraph-error-handling/`)
- Create: `.agents/skills/langgraph-testing-evaluation/` (from `.github/skills/langgraph-testing-evaluation/`)
- Create: `.agents/skills/langsmith-fetch/` (from `.github/skills/langsmith-fetch/`)
- Create: `.agents/skills/langsmith-trace/` (from `.github/skills/langsmith-trace/`)
- Create: `.agents/skills/langsmith-evaluator/` (from `.github/skills/langsmith-evaluator/`)
- Create: `.agents/skills/langsmith-dataset/` (from `.github/skills/langsmith-dataset/`)

**Interfaces:**
- Consumes: Source skill folders under `.github/skills/{langchain,langgraph-*,langsmith-*}/`.
- Produces: 10 Antigravity-ready framework & observability skills referenced in `AGENTS.md §2.1` and Task 5 subagent on-demand skill tables.

- [ ] **Step 1: Copy all 10 skill directories with supporting `references/`, `scripts/`, and `assets/` intact and LF-normalized**

Copy all 10 folders from `.github/skills/<name>/` to `.agents/skills/<name>/`, normalizing `\r\n` → `\n` on all UTF-8 text files (`.md`, `.py`, `.js`, `.ts`, `.sh`, `.txt`, `.json`, `.yaml`, `.yml`, `.toml`, `.env.example`) while keeping binary files untouched.

- [ ] **Step 2: Reformat frontmatter, clean XML/harness prose, and add Team Coordination Boundaries**

1. **Preserve legitimate model API examples:** Keep `ChatAnthropic(model="claude-...")` and `- Anthropic (Claude)` intact inside `langchain/SKILL.md` and `langgraph-project-setup/SKILL.md`.
2. **Frontmatter & negative triggers:**
   - Keep only `name`, `description`, and optional `license`.
   - Write concise third-person `"Use when..."` descriptions with explicit negative triggers:
     - Each `langgraph-*` skill: specify its exact niche and add `Don't use for general LangGraph architecture overview (use langgraph) or unrelated LangGraph sub-topics.`
     - Each `langsmith-*` skill: replace `"INVOKE THIS SKILL..."` with third-person `"Use when..."` and add `Requires LangSmith credentials/CLI; don't use for offline or framework-agnostic evaluation (use agent-evaluation or advanced-evaluation).`
3. **Clean harness/XML artifacts in `langsmith-*`:**
   - Convert XML wrapper tags (`<oneliner>`, `<setup>`, and any sibling XML section wrappers found in `langsmith-trace`, `langsmith-evaluator`, `langsmith-dataset`) into standard Markdown headings/sections.
   - In `langsmith-fetch/SKILL.md`: rename `## Notes for Claude` to `## Agent Usage Notes` and replace harness-specific `Claude` wording with tool-neutral `the agent`.
4. **Add concise `## Team Coordination Boundaries` section** to `langgraph-testing-evaluation`, `langsmith-fetch`, `langsmith-trace`, `langsmith-evaluator`, and `langsmith-dataset`:
   - Read-only specialists (`tiny-village-*` except `tiny-village-qa-runner`) use the skill for design/analysis only and propose exact commands/patches to the coordinator.
   - `tiny-village-qa-runner` may execute bounded read-only offline test commands with `/tmp/tiny-village-qa/` outputs (no repo writes, no live API/network mutations without authorization).
   - Only the coordinator edits repository files or runs authorized LangSmith CLI mutations (respecting D015 and offline/live test boundaries).
5. Ensure any script invocation in prose uses an explicit interpreter (`python3 scripts/...`, `bash scripts/...`, `node scripts/...`).

- [ ] **Step 3: Verify Task 3 statically (stdlib-only)**

Run:
```bash
python3 -c '
import os, re

def parse_skill_fm(path):
    raw = open(path, "rb").read()
    assert b"\r\n" not in raw, f"CRLF in {path}"
    txt = raw.decode("utf-8")
    m = re.match(r"^---\n(.*?)\n---\n(.*)", txt, re.S)
    assert m, f"bad frontmatter in {path}"
    fm, body = {}, m.group(2)
    lines = m.group(1).splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip(): i += 1; continue
        km = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        assert km, f"bad YAML line in {path}: {line!r}"
        k, v = km.group(1), km.group(2).strip()
        assert k not in fm, f"duplicate key {k} in {path}"
        if v in (">", ">-", "|", "|-"):
            parts = []; i += 1
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                parts.append(lines[i].strip()); i += 1
            fm[k] = " ".join(p for p in parts if p)
        else:
            if (v.startswith("\"") and v.endswith("\"")) or (v.startswith("\x27") and v.endswith("\x27")):
                v = v[1:-1]
            else:
                assert ": " not in v, f"unquoted colon in {path} key {k}: {v!r}"
            fm[k] = v; i += 1
    return fm, body, txt

skills = [
    "langchain", "langgraph-project-setup", "langgraph-agent-patterns",
    "langgraph-state-management", "langgraph-error-handling", "langgraph-testing-evaluation",
    "langsmith-fetch", "langsmith-trace", "langsmith-evaluator", "langsmith-dataset",
]
boundary_required = {
    "langgraph-testing-evaluation", "langsmith-fetch",
    "langsmith-trace", "langsmith-evaluator", "langsmith-dataset",
}
for s in skills:
    p = f".agents/skills/{s}/SKILL.md"
    fm, body, txt = parse_skill_fm(p)
    assert set(fm.keys()) <= {"name", "description", "license"}, f"bad keys in {s}: {fm.keys()}"
    assert fm["name"] == s
    assert 20 <= len(fm["description"]) <= 1024
    assert "INVOKE THIS SKILL" not in fm["description"], f"loud trigger in {s}"
    assert len(body.encode("utf-8")) <= 24000, f"body > 24KB in {s}"
    assert len(body.splitlines()) <= 800, f"body > 800 lines in {s}"
    assert "Notes for Claude" not in txt, f"Claude heading in {s}"
    assert "<oneliner>" not in txt and "<setup>" not in txt, f"XML tag leftover in {s}"
    if s in boundary_required:
        assert "Team Coordination Boundaries" in txt, f"missing boundary section in {s}"
    src_extras = sum(len(fs) for _, _, fs in os.walk(f".github/skills/{s}")) - 1
    dst_extras = sum(len(fs) for _, _, fs in os.walk(f".agents/skills/{s}")) - 1
    assert src_extras == dst_extras, f"extras mismatch in {s}: {src_extras} vs {dst_extras}"

assert "ChatAnthropic(model=\"claude-" in open(".agents/skills/langchain/SKILL.md").read()
assert "ChatAnthropic(model=\"claude-" in open(".agents/skills/langgraph-project-setup/SKILL.md").read()
print("TASK 3 PASS")
'
```
Expected: `TASK 3 PASS`

- [ ] **Step 4: Commit Task 3**

```bash
git add .agents/skills/langchain .agents/skills/langgraph-project-setup .agents/skills/langgraph-agent-patterns .agents/skills/langgraph-state-management .agents/skills/langgraph-error-handling .agents/skills/langgraph-testing-evaluation .agents/skills/langsmith-fetch .agents/skills/langsmith-trace .agents/skills/langsmith-evaluator .agents/skills/langsmith-dataset
git commit -m "chore(skills): import 10 LangChain, LangGraph, and LangSmith skills for Antigravity"
```

---

### Task 4: Curated Skills Import — Python & Repository Workflow (6 Skills)

**Files:**
- Create: `.agents/skills/pytest-coverage/SKILL.md` (from `.github/skills/pytest-coverage/`)
- Create: `.agents/skills/refactor/SKILL.md` (from `.github/skills/refactor/`)
- Create: `.agents/skills/gh-fix-ci/` (from `.github/skills/gh-fix-ci/`, excluding `agents/openai.yaml`)
- Create: `.agents/skills/git-commit/SKILL.md` (from `.github/skills/git-commit/`)
- Create: `.agents/skills/documentation-writer/SKILL.md` (from `.github/skills/documentation-writer/`)
- Create: `.agents/skills/mermaid-diagrams/SKILL.md` (from `.github/skills/mermaid-diagrams/`)

**Interfaces:**
- Consumes: Source skill folders under `.github/skills/{pytest-coverage,refactor,gh-fix-ci,git-commit,documentation-writer,mermaid-diagrams}/`.
- Produces: 6 Antigravity-ready Python/repo workflow skills completing the 41-skill `.agents/skills/` catalog (15 existing + 26 new).

- [ ] **Step 1: Copy all 6 skill directories with LF normalization and Codex exclusions**

Copy the 6 skills from `.github/skills/` to `.agents/skills/`, normalizing `\r\n` → `\n` on text files and **omitting** `.github/skills/gh-fix-ci/agents/` (Codex `openai.yaml` metadata), while keeping `gh-fix-ci/scripts/inspect_pr_checks.py`, `gh-fix-ci/assets/`, and `gh-fix-ci/LICENSE.txt`.

- [ ] **Step 2: Adapt each of the 6 `SKILL.md` files for Antigravity and Tiny Village team-coordination rules**

1. **`pytest-coverage`:**
   - Rewrite description with negative trigger (`Don't use for full CI profile validation without coverage — run scripts/run_ci_checks.py directly — or test suite structural critique (use brooks-test).`).
   - Align with Tiny Village: prefer `python -B scripts/run_ci_checks.py --profile <core|dev|visual>` for canonical checks; direct coverage artifacts off-tree (`COVERAGE_FILE=/tmp/tiny-village-qa/.coverage pytest --cov=<module> --cov-report=annotate:/tmp/tiny-village-qa/cov_annotate`); enforce Tiny Village's no-permissive-mocks rule (never pad coverage with fake mocks or weakened assertions).
   - Add `## Team Coordination Boundaries` (read-only specialists propose coverage checks; `tiny-village-qa-runner` executes off-tree coverage commands only; only coordinator edits tests).
2. **`refactor`:**
   - Clean YAML frontmatter (`name`, `description`, `license`); concise third-person description.
   - Add `## Team Coordination Boundaries` (read-only specialists propose refactor patches/plans; coordinator applies edits and validates via `scripts/run_ci_checks.py` and `tiny-village-reviewer`).
3. **`gh-fix-ci`:**
   - Disambiguate from existing `address-github-comments` in `description` (`Don't use for PR review comment threads (use address-github-comments).`).
   - Replace interactive `gh auth login` instructions with non-interactive `gh auth status` (if unauthenticated in Remote Agents, tell the user to reconnect the GitHub plugin).
   - Invoke bundled script via explicit interpreter: `python3 scripts/inspect_pr_checks.py ...`.
   - Replace `create-plan` skill hint with Antigravity's planning workflow (`/plan` or `writing-plans`).
   - Add `## Team Coordination Boundaries` (read-only specialists analyze supplied logs; `tiny-village-qa-runner` may run read-only `gh pr checks`/`gh run view`/`python3 scripts/inspect_pr_checks.py` when network/GitHub auth is available and falls back to coordinator in isolated local sandboxes; only coordinator implements fixes or mutates PRs).
4. **`git-commit`:**
   - Drop Claude-specific `allowed-tools:` frontmatter key; keep only `name`, `description`, `license`.
   - Add `## Team Coordination Boundaries` (strictly coordinator-only execution; read-only specialists and `tiny-village-qa-runner` never stage or commit files and may only propose commit messages).
5. **`documentation-writer`:**
   - Clean LF and frontmatter (`name`, `description`); concise third-person description with negative trigger (`Don't use for Architecture Decision Records (use architecture-decision-records) or AGENTS.md authoring (use agents-md).`).
   - Add `## Team Coordination Boundaries` (read-only specialists draft documentation proposals; only coordinator edits repository docs; durable human decisions belong only in `docs/decisions.md` and task status only in `memory-bank/`).
6. **`mermaid-diagrams`:**
   - Clean LF and frontmatter (`name`, `description`); note Antigravity supported diagram types (`flowchart`, `sequenceDiagram`, `stateDiagram-v2`, `classDiagram`, `erDiagram`, `xychart-beta`) and quoting labels with parentheses/brackets.

- [ ] **Step 3: Verify Task 4 statically (stdlib-only)**

Run:
```bash
python3 -c '
import glob, os, re, subprocess

def parse_skill_fm(path):
    raw = open(path, "rb").read()
    assert b"\r\n" not in raw, f"CRLF in {path}"
    txt = raw.decode("utf-8")
    m = re.match(r"^---\n(.*?)\n---\n(.*)", txt, re.S)
    assert m, f"bad frontmatter in {path}"
    fm, body = {}, m.group(2)
    lines = m.group(1).splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip(): i += 1; continue
        km = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        assert km, f"bad YAML line in {path}: {line!r}"
        k, v = km.group(1), km.group(2).strip()
        assert k not in fm, f"duplicate key {k} in {path}"
        if v in (">", ">-", "|", "|-"):
            parts = []; i += 1
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                parts.append(lines[i].strip()); i += 1
            fm[k] = " ".join(p for p in parts if p)
        else:
            if (v.startswith("\"") and v.endswith("\"")) or (v.startswith("\x27") and v.endswith("\x27")):
                v = v[1:-1]
            else:
                assert ": " not in v, f"unquoted colon in {path} key {k}: {v!r}"
            fm[k] = v; i += 1
    return fm, body, txt, m.group(1)

skills = ["pytest-coverage", "refactor", "gh-fix-ci", "git-commit", "documentation-writer", "mermaid-diagrams"]
boundary_required = {"pytest-coverage", "refactor", "gh-fix-ci", "git-commit", "documentation-writer"}

for s in skills:
    p = f".agents/skills/{s}/SKILL.md"
    fm, body, txt, raw_fm = parse_skill_fm(p)
    assert set(fm.keys()) <= {"name", "description", "license"}, f"bad keys in {s}: {fm.keys()}"
    assert fm["name"] == s
    assert 20 <= len(fm["description"]) <= 1024
    assert len(body.encode("utf-8")) <= 24000
    assert len(body.splitlines()) <= 800
    assert "allowed-tools" not in raw_fm
    assert "gh auth login" not in txt
    if s in boundary_required:
        assert "Team Coordination Boundaries" in txt, f"missing boundary section in {s}"

assert not os.path.exists(".agents/skills/gh-fix-ci/agents"), "Codex agents/ copied into gh-fix-ci"
assert os.path.exists(".agents/skills/gh-fix-ci/scripts/inspect_pr_checks.py")
assert "python3 scripts/inspect_pr_checks.py" in open(".agents/skills/gh-fix-ci/SKILL.md").read()
assert "/tmp/tiny-village-qa/" in open(".agents/skills/pytest-coverage/SKILL.md").read()
assert "run_ci_checks.py" in open(".agents/skills/pytest-coverage/SKILL.md").read()

all_skills = sorted(glob.glob(".agents/skills/*/SKILL.md"))
assert len(all_skills) == 41, f"expected 41 skills, got {len(all_skills)}"
assert not os.path.exists(".agents/skills/007"), "007 should not be imported"

orig_15 = [
    "address-github-comments", "agent-evaluation", "agent-memory-systems", "agents-md",
    "ai-agents-architect", "architecture", "architecture-decision-records", "autonomous-agents",
    "brooks-audit", "brooks-test", "dependency-management-deps-audit", "diagnosing-bugs",
    "game-design", "invariant-guard", "langgraph",
]
changed = subprocess.check_output(["git", "status", "--porcelain", "--"] + [f".agents/skills/{s}" for s in orig_15], text=True).strip()
assert changed == "", f"existing 15 skills modified: {changed}"
print("TASK 4 PASS")
'
```
Expected: `TASK 4 PASS`

- [ ] **Step 4: Commit Task 4**

```bash
git add .agents/skills/pytest-coverage .agents/skills/refactor .agents/skills/gh-fix-ci .agents/skills/git-commit .agents/skills/documentation-writer .agents/skills/mermaid-diagrams
git commit -m "chore(skills): import 6 Python and repo workflow skills for Antigravity"
```

---

### Task 5: Native Antigravity Custom Subagents (`.agents/agents/tiny-village-*.md` — 11 Agents)

**Files:**
- Create: `.agents/agents/tiny-village-architecture-scout.md`
- Create: `.agents/agents/tiny-village-planning-actions.md`
- Create: `.agents/agents/tiny-village-world-state.md`
- Create: `.agents/agents/tiny-village-llm-contracts.md`
- Create: `.agents/agents/tiny-village-runtime-memory.md`
- Create: `.agents/agents/tiny-village-social-narrative.md`
- Create: `.agents/agents/tiny-village-ui-simulation.md`
- Create: `.agents/agents/tiny-village-test-ci.md`
- Create: `.agents/agents/tiny-village-reviewer.md`
- Create: `.agents/agents/tiny-village-security-reviewer.md`
- Create: `.agents/agents/tiny-village-qa-runner.md`

**Interfaces:**
- Consumes:
  - Canonical policy (`docs/agents/team-coordination.md`) and preload skill `//.agents/skills/team-coordination` (Task 1).
  - All 41 skills under `.agents/skills/<name>/SKILL.md` (existing 15 + Tasks 1–4) for verified on-demand skill tables.
  - Source templates in `.zcode/agents/tiny-village-*.md` and enrichment checklists in `.github/agents/{goap-planning,decision-loop-integration,output-interpreter,social-interaction,storytelling,system-integration,se-security-reviewer,qa-subagent}.agent.md`.
- Produces: 11 Antigravity-native custom subagents ready for automatic discovery under `.agents/agents/<name>.md`.

- [ ] **Step 1: Read all 9 `.zcode/agents/*.md` and 8 source `.github/agents/*.agent.md` bodies before authoring**

Inspect every source template so no verified Tiny Village invariant, failure mode, or module path from `.zcode/agents/` is dropped and only accurate, current checklists from `.github/agents/` are merged (do not carry over stale `.github/agents/social-interaction.agent.md` advice to create `tiny_social_system.py` where `social_model.py` already exists, and keep `tiny_storytelling_system.py` factual).

- [ ] **Step 2: Author the 9 ported read-only core specialists under `.agents/agents/`**

Create each file with LF line endings and exact shared Antigravity read-only frontmatter:
```yaml
---
name: tiny-village-<role>
description: >-
  <concise role-specific description ending with Read-only.>
tools:
  - read_file
  - send_message
mainAgent: false
subagent: true
model: inherit
commandExecutionPolicy: off
skills:
  - //.agents/skills/team-coordination
---
```
Preserve the 10-section structure from `.zcode/agents/tiny-village-*.md` adapted to Antigravity (`read_file` + `send_message`; request coordinator/`tiny-village-qa-runner` search output via `blocked` if needed), add the **Recommended On-Demand Skills** table (using exact `.agents/skills/<name>/SKILL.md` paths from spec §5.2, explicitly noting line-slice reading for >800-line `.agents/skills/agent-memory-systems/SKILL.md` in `tiny-village-runtime-memory`), refresh focus paths with the 8 Nov–Dec 2026 modules (`tiny_actor_goals.py`, `tiny_snapshot.py`, `tiny_world_restore.py`, `tiny_actor_restore.py`, `tiny_economy_snapshot.py`, `tiny_economic_simulation.py`, `tiny_achievements.py`, `tiny_village_art.py`), merge verified checklists from the 6 Tiny Village `.github/agents/*.agent.md` files into their matching owners, and codify the Option 1A QA-runner permission check + `.agents/` config scope inside `.agents/agents/tiny-village-reviewer.md`.

- [ ] **Step 3: Author the 2 Antigravity-only additions (`tiny-village-security-reviewer.md` and `tiny-village-qa-runner.md`)**

1. **`.agents/agents/tiny-village-security-reviewer.md`:**
   - Strictly read-only frontmatter (`tools: [read_file, send_message]`, `mainAgent: false`, `subagent: true`, `model: inherit`, `commandExecutionPolicy: off`, `skills: [//.agents/skills/team-coordination]`).
   - Same 10-section specialist structure adapted from `.github/agents/se-security-reviewer.agent.md` tailored to Tiny Village's actual threat surface: OWASP Top 10 & OWASP LLM Top 10 (prompt injection in `tiny_prompt_builder.py`, untrusted LLM response handling/action validation in `tiny_output_interpreter.py` & `tiny_brain_io.py`, save/load JSON/state deserialization safety in `tiny_snapshot.py`, `tiny_world_restore.py`, `tiny_actor_restore.py`, `tiny_economy_snapshot.py`, dependency/hash-lock & workflow supply-chain hygiene in `requirements/` & `.github/workflows/`). Strips web/payment/Zero Trust boilerplate and never creates review files.
   - On-demand skills table: `.agents/skills/dependency-management-deps-audit/SKILL.md`.
2. **`.agents/agents/tiny-village-qa-runner.md`:**
   - Bounded command-validator frontmatter:
     ```yaml
     ---
     name: tiny-village-qa-runner
     description: >-
       Execute bounded Tiny Village CI checks, targeted tests, coverage, and read-only
       repo/CI inspections in Antigravity without editing tracked files. Antigravity-only.
     tools:
       - read_file
       - run_command
       - manage_task
       - send_message
     mainAgent: false
     subagent: true
     model: inherit
     commandExecutionPolicy: sandbox
     skills:
       - //.agents/skills/team-coordination
     ---
     ```
   - Adapted from `.github/agents/qa-subagent.agent.md`, `.github/agents/system-integration.agent.md`, and `docs/agents/team-coordination.md §3` (Option 1A): explicit permitted commands (`python -B scripts/run_ci_checks.py --profile <core|dev|visual>`, targeted `pytest`/`unittest` with `COVERAGE_FILE=/tmp/tiny-village-qa/.coverage` and `/tmp/tiny-village-qa/` outputs, read-only `git`/`rg`/`find`/`ls`/`wc`, non-mutating `validate_*.py`/`verify_*.py`, read-only `gh pr checks`/`gh run view` with `blocked` fallback when network-isolated), explicit prohibited actions (no tracked file edits, no mutating git, no package/model installs, no in-tree artifacts), and mandatory before/after `git status --short` clean-tree verification in every report.
   - On-demand skills table: `diagnosing-bugs`, `pytest-coverage`, `brooks-test`, `gh-fix-ci`.

- [ ] **Step 4: Verify Task 5 statically (stdlib-only: tool allowlists, paths, parity, and full 20k customization budget)**

Run:
```bash
python3 -c '
import glob, os, re

def parse_fm(path):
    raw = open(path, "rb").read()
    assert b"\r\n" not in raw, f"CRLF in {path}"
    txt = raw.decode("utf-8")
    m = re.match(r"^---\n(.*?)\n---\n(.*)", txt, re.S)
    assert m, f"missing frontmatter in {path}"
    fm, body = {}, m.group(2)
    lines = m.group(1).splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        if not line.strip() or line.lstrip().startswith("#"):
            i += 1; continue
        km = re.match(r"^([A-Za-z0-9_-]+):\s*(.*)$", line)
        assert km, f"bad YAML line in {path}: {line!r}"
        k, v = km.group(1), km.group(2).strip()
        assert k not in fm, f"duplicate key {k} in {path}"
        if v in (">", ">-", "|", "|-"):
            parts = []; i += 1
            while i < len(lines) and (lines[i].startswith((" ", "\t")) or not lines[i].strip()):
                parts.append(lines[i].strip()); i += 1
            fm[k] = " ".join(p for p in parts if p)
        elif v == "":
            items = []; i += 1
            while i < len(lines) and re.match(r"^\s+-\s+", lines[i]):
                items.append(re.sub(r"^\s+-\s+", "", lines[i]).strip().strip("\x27\""))
                i += 1
            fm[k] = items
        else:
            if v == "true": fm[k] = True
            elif v == "false": fm[k] = False
            elif (v.startswith("\"") and v.endswith("\"")) or (v.startswith("\x27") and v.endswith("\x27")):
                fm[k] = v[1:-1]
            else:
                assert ": " not in v, f"unquoted colon in {path} key {k}: {v!r}"
                fm[k] = v
            i += 1
    return fm, body

expected = {
    "tiny-village-architecture-scout": (["read_file", "send_message"], "off"),
    "tiny-village-planning-actions": (["read_file", "send_message"], "off"),
    "tiny-village-world-state": (["read_file", "send_message"], "off"),
    "tiny-village-llm-contracts": (["read_file", "send_message"], "off"),
    "tiny-village-runtime-memory": (["read_file", "send_message"], "off"),
    "tiny-village-social-narrative": (["read_file", "send_message"], "off"),
    "tiny-village-ui-simulation": (["read_file", "send_message"], "off"),
    "tiny-village-test-ci": (["read_file", "send_message"], "off"),
    "tiny-village-reviewer": (["read_file", "send_message"], "off"),
    "tiny-village-security-reviewer": (["read_file", "send_message"], "off"),
    "tiny-village-qa-runner": (["read_file", "run_command", "manage_task", "send_message"], "sandbox"),
}
forbidden_tools = {
    "Read", "Grep", "Glob", "Bash", "Edit", "Write", "WebFetch", "WebSearch", "TodoWrite",
    "view_file", "write_to_file", "replace_file_content", "grep_search", "find_by_name",
    "list_dir", "edit_file", "write_file", "*",
}

files = sorted(glob.glob(".agents/agents/*.md"))
assert len(files) == 11, f"expected 11 agents, got {len(files)}"

agent_meta_chars = 0
for p in files:
    stem = os.path.splitext(os.path.basename(p))[0]
    assert stem in expected, f"unexpected agent file: {p}"
    fm, body = parse_fm(p)
    exp_tools, exp_policy = expected[stem]
    assert fm["name"] == stem, f"name mismatch in {p}"
    assert fm.get("mainAgent") is False, f"mainAgent must be false in {p}"
    assert fm.get("subagent") is True, f"subagent must be true in {p}"
    assert fm.get("model") == "inherit", f"model must be inherit in {p}"
    assert fm.get("commandExecutionPolicy") == exp_policy, f"policy mismatch in {p}"
    assert fm.get("tools") == exp_tools, f"tools mismatch in {p}: {fm.get(\"tools\")}"
    assert not (set(fm.get("tools", [])) & forbidden_tools), f"forbidden tool in {p}"
    assert fm.get("skills") == ["//.agents/skills/team-coordination"], f"skills preload mismatch in {p}: {fm.get(\"skills\")}"
    assert 20 <= len(fm["description"]) <= 1024
    agent_meta_chars += len(p) + len(fm["name"]) + len(fm["description"]) + 40

    for skill_ref in re.findall(r"\.agents/skills/[a-z0-9-]+/SKILL\.md", body):
        assert os.path.exists(skill_ref), f"missing skill ref {skill_ref} in {p}"
    for py_ref in re.findall(r"\b(tiny_[a-z0-9_]+\.py|actions\.py|world_state\.py|social_model\.py|main\.py|goap_evaluator\.py|llm_integration_utils\.py|llm_character_utils\.py|cosine_threshold_query\.py|storytelling_integration\.py)\b", body):
        assert os.path.exists(py_ref), f"missing python module {py_ref} in {p}"

all_agent_text = "\n".join(open(p).read() for p in files)
for mod in [
    "tiny_snapshot.py", "tiny_world_restore.py", "tiny_actor_restore.py",
    "tiny_economy_snapshot.py", "tiny_economic_simulation.py",
    "tiny_achievements.py", "tiny_actor_goals.py", "tiny_village_art.py",
]:
    assert mod in all_agent_text, f"refreshed module {mod} missing from .agents/agents/"

skill_meta_chars = 0
for sp in sorted(glob.glob(".agents/skills/*/SKILL.md")):
    stxt = open(sp, encoding="utf-8").read()
    sm = re.match(r"^---\r?\n(.*?)\r?\n---", stxt, re.S)
    skill_meta_chars += len(sp) + len(sm.group(1)) + 40

est_tokens = (skill_meta_chars + agent_meta_chars) // 4
assert est_tokens < 10000, f"customization metadata too large: ~{est_tokens} tokens (limit 20000)"
print(f"TASK 5 PASS (41 skills + 11 agents ~= {est_tokens} metadata tokens / 20000 budget)")
'
```
Expected: `TASK 5 PASS (41 skills + 11 agents ~= <~5500> metadata tokens / 20000 budget)`

- [ ] **Step 5: Commit Task 5**

```bash
git add .agents/agents/
git commit -m "feat(agents): add 11 Antigravity specialist subagents under .agents/agents"
```

---

### Task 6: Memory Bank Closeout, Full Static Audit, and Independent Review

**Files:**
- Create: `memory-bank/tasks/TASK045-antigravity-customizations.md`
- Modify: `memory-bank/tasks/_index.md`

**Interfaces:**
- Consumes: All outputs and commit history from Tasks 1–5 (diffed against `origin/main`).
- Produces: Dated Memory Bank task record (`2026-12-29`), full end-to-end static audit receipt, and independent read-only review pass with any findings resolved.

- [ ] **Step 1: Create `memory-bank/tasks/TASK045-antigravity-customizations.md` and register it in `memory-bank/tasks/_index.md`**

Follow `TASK023-zcode-specialist-team.md` structure:
- Status: `In Progress — deliverables defined, statically verified, and independently reviewed; fresh-session Antigravity runtime discovery/invocation verification pending`.
- Date: `2026-12-29` in both `TASK045-antigravity-customizations.md` and `memory-bank/tasks/_index.md` (same date).
- Record exact scope (spec + plan, policy/rule/skill mirroring, 11 Antigravity subagents under Option 1A + 2A, 26 imported skills, 2 minimal `.zcode/` `.mdc` link fixes), optional local `~/.zcode/agents/tiny-village-reviewer.md` re-sync note, and explicit separation of `defined` vs `discovered` vs `invoked` verification layers.

- [ ] **Step 2: Run full end-to-end static verification and diff scope guard (stdlib-only)**

Run:
```bash
python3 -c '
import os, re, subprocess

changed = subprocess.check_output(["git", "diff", "--name-only", "origin/main"], text=True).splitlines()
untracked = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard"], text=True).splitlines()
all_touched = sorted(set(changed + untracked))

forbidden_prefixes = (".github/", ".agents/007/", "requirements/", "scripts/", "tests/")
orig_15 = {
    f".agents/skills/{s}/" for s in [
        "address-github-comments", "agent-evaluation", "agent-memory-systems", "agents-md",
        "ai-agents-architect", "architecture", "architecture-decision-records", "autonomous-agents",
        "brooks-audit", "brooks-test", "dependency-management-deps-audit", "diagnosing-bugs",
        "game-design", "invariant-guard", "langgraph",
    ]
}
allowed_zcode = {".zcode/AGENTS.md", ".zcode/agents/tiny-village-reviewer.md"}

for path in all_touched:
    assert not path.endswith(".py") or path.startswith(".agents/skills/"), f"unexpected python edit: {path}"
    assert path != "docs/decisions.md", "docs/decisions.md must not be edited (D003)"
    assert not any(path.startswith(pref) for pref in forbidden_prefixes), f"forbidden path touched: {path}"
    assert not any(path.startswith(o) for o in orig_15), f"existing 15 skill touched: {path}"
    if path.startswith(".zcode/"):
        assert path in allowed_zcode, f"unexpected .zcode file touched: {path}"

link_docs = [
    "docs/agents/team-coordination.md", "AGENTS.md", "GEMINI.md",
    ".agents/rules/team-coordination.md", ".agents/skills/team-coordination/SKILL.md",
    "memory-bank/tasks/TASK045-antigravity-customizations.md", "memory-bank/tasks/_index.md",
]
for doc in link_docs:
    txt = open(doc, encoding="utf-8").read()
    base_dir = os.path.dirname(doc) or "."
    for _, target in re.findall(r"\[([^\]]+)\]\(([^)]+)\)", txt):
        if target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        target_file = target.split("#", 1)[0]
        if not target_file:
            continue
        resolved = os.path.normpath(os.path.join(base_dir, target_file))
        assert os.path.exists(resolved), f"broken link in {doc}: {target} -> {resolved}"

print(f"TASK 6 STATIC AUDIT PASS ({len(all_touched)} touched files verified)")
'
```
Expected: `TASK 6 STATIC AUDIT PASS (...)`

- [ ] **Step 3: Dispatch fresh read-only independent reviewer subagent**

Invoke a fresh `research` subagent (read-only) acting under the `.agents/agents/tiny-village-reviewer.md` review contract to audit:
- Complete diff against `docs/superpowers/specs/2026-12-29-antigravity-customizations-design.md`
- Policy parity across `docs/agents/team-coordination.md`, `AGENTS.md`, `GEMINI.md`, `.agents/rules/team-coordination.md`, `.agents/skills/team-coordination/SKILL.md`, and `.agents/agents/*.md`
- Strict tool allowlists and Option 1A/2A compliance
- Skills quality, frontmatter, negative triggers, and token budget
- Verification receipts and explicit `defined` vs `discovered` vs `invoked` honesty

Resolve any valid reviewer findings directly, re-run the static verification scripts, and record the review outcome in `memory-bank/tasks/TASK045-antigravity-customizations.md`.

- [ ] **Step 4: Commit Task 6**

```bash
git add memory-bank/tasks/TASK045-antigravity-customizations.md memory-bank/tasks/_index.md
git commit -m "docs(memory-bank): record TASK045 Antigravity customizations closeout"
```
