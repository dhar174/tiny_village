---
name: pytest-coverage
description: >-
  Use when measuring Python pytest line coverage, inspecting uncovered branches,
  or closing real coverage gaps with targeted tests. Don't use for full CI profile
  validation without coverage (run scripts/run_ci_checks.py directly) or test-suite
  structural critique (use brooks-test).
---

# Pytest Coverage

Measure real line coverage on targeted Tiny Village modules and add meaningful regression tests for uncovered branches without introducing permissive mocks or dirtying the working tree.

## Tiny Village Commands (Off-Tree Artifacts)

Run canonical profile checks first when validating behavior (use a fresh unique `<run-id>` per run):

```bash
python -B scripts/run_ci_checks.py --profile core --artifacts /tmp/tiny-village-qa/<run-id>
```

When measuring module-level coverage with `pytest-cov` (if installed in the active environment), direct all coverage files strictly outside the repository working tree:

```bash
mkdir -p /tmp/tiny-village-qa/cov_annotate
COVERAGE_FILE=/tmp/tiny-village-qa/.coverage python -B -m pytest tests/test_your_module.py \
  --cov=your_module_name \
  --cov-report=term-missing \
  --cov-report=annotate:/tmp/tiny-village-qa/cov_annotate
```

## Workflow

1. Inspect uncovered lines in `--cov-report=term-missing` or `/tmp/tiny-village-qa/cov_annotate/` (lines prefixed with `!` were not executed).
2. Prioritize uncovered branches that represent real runtime contracts, error handling, or regression risks rather than chasing 100% mechanically.
3. Preserve Tiny Village's testing invariants: never pad coverage with permissive mocks, fake classes that hide mismatches, or weakened assertions.
4. Re-run targeted tests and the appropriate `python -B scripts/run_ci_checks.py --profile <core|dev|visual> --artifacts /tmp/tiny-village-qa/<run-id>` gate after changes.

## Team Coordination Boundaries

- **Read-only specialists** (`tiny-village-*` except `tiny-village-qa-runner`): use this skill to design targeted coverage checks and identify untested branches; propose exact commands and test cases to the coordinator.
- **`tiny-village-qa-runner` (Antigravity-only):** may run bounded `pytest` coverage commands with `COVERAGE_FILE` and `--cov-report=annotate` strictly under `/tmp/tiny-village-qa/` and report before/after `git status --short`; never edits test files.
- **Primary coordinator:** sole writer of test files and owner of repository edits.
