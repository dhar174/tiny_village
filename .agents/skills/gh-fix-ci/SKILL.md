---
name: gh-fix-ci
description: >-
  Use when debugging or fixing failing GitHub Actions checks on a pull request
  using the gh CLI to inspect checks and logs, summarize root causes, and draft
  a fix plan. Don't use for PR review comment threads (use address-github-comments).
---

# GitHub PR CI Failure Diagnosis and Fix

## Overview

Use `gh` to locate failing PR checks, fetch GitHub Actions logs for actionable failures, summarize the failure snippet, draft a concise fix plan, and implement fixes only after explicit approval.
- Use Antigravity's planning workflow (`/plan` or `writing-plans`) or a concise inline plan to request approval before implementing.

Prereq: verify GitHub CLI authentication non-interactively with `gh auth status` (repo + workflow scopes required). Do not run interactive login flows inside headless or Remote Agents environments; if unauthenticated, ask the user to connect/reconnect the GitHub plugin (or authenticate locally outside the agent).

## Inputs

- `repo`: path inside the repository (default `.`)
- `pr`: PR number or URL (optional; defaults to current branch PR)
- Non-interactive `gh` authentication for the repo host

## Quick Start

- Run the bundled inspection script from this skill directory with an explicit interpreter:
  - `python3 scripts/inspect_pr_checks.py --repo "." --pr "<number-or-url>"`
- Add `--json` for machine-friendly output.

## Workflow

1. Verify `gh` authentication.
   - Run `gh auth status` in the repo.
   - If unauthenticated, stop and ask the user to reconnect the GitHub plugin (Remote Agents) or re-authenticate `gh` locally before proceeding.
2. Resolve the PR.
   - Prefer the current branch PR: `gh pr view --json number,url`.
   - If the user provides a PR number or URL, use that directly.
3. Inspect failing checks (GitHub Actions only).
   - Preferred: run the bundled script (handles `gh` field drift and job-log fallbacks):
     - `python3 scripts/inspect_pr_checks.py --repo "." --pr "<number-or-url>"`
     - Add `--json` for machine-friendly output.
   - Manual fallback:
     - `gh pr checks <pr> --json name,state,bucket,link,startedAt,completedAt,workflow`
       - If a field is rejected, rerun with the available fields reported by `gh`.
     - For each failing check, extract the run id from `detailsUrl` and run:
       - `gh run view <run_id> --json name,workflowName,conclusion,status,url,event,headBranch,headSha`
       - `gh run view <run_id> --log`
     - If the run log says it is still in progress, fetch job logs to `/tmp/tiny-village-qa/` rather than into the repo tree:
       - `gh api "/repos/<owner>/<repo>/actions/jobs/<job_id>/logs" > "/tmp/tiny-village-qa/job_<job_id>.log"`
4. Scope non-GitHub Actions checks.
   - If `detailsUrl` is not a GitHub Actions run, label it as external and report only the URL.
5. Summarize failures for the user.
   - Provide the failing check name, run URL, and a concise log snippet; call out missing logs explicitly.
6. Draft a fix plan and request approval before implementing.
7. Implement after approval and re-verify locally (e.g., `python -B scripts/run_ci_checks.py --profile <core|dev|visual>`) and against `gh pr checks`.

## Bundled Resources

### `scripts/inspect_pr_checks.py`

Fetch failing PR checks, pull GitHub Actions logs, and extract failure snippets (exits non-zero when failures remain).

Usage examples (from this skill directory):
- `python3 scripts/inspect_pr_checks.py --repo "." --pr "123"`
- `python3 scripts/inspect_pr_checks.py --repo "." --pr "https://github.com/org/repo/pull/123" --json`
- `python3 scripts/inspect_pr_checks.py --repo "." --max-lines 200 --context 40`

## Team Coordination Boundaries

- **Read-only specialists** (`tiny-village-*` except `tiny-village-qa-runner`): analyze coordinator-supplied CI logs and propose fixes without running `gh` or editing files.
- **`tiny-village-qa-runner` (Antigravity-only):** may run read-only `gh auth status`, `gh pr view`, `gh pr checks`, `gh run view`, and `python3 scripts/inspect_pr_checks.py` when network/GitHub auth is available (e.g., Remote Agents), directing any saved logs to `/tmp/tiny-village-qa/`; returns `blocked` for coordinator execution in network-isolated local sandboxes; never edits code or mutates PRs.
- **Primary coordinator:** sole writer of fixes and owner of commits, pushes, or PR actions.
