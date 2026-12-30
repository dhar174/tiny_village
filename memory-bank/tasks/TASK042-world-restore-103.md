# TASK042 — P7-02 world restoration

- Request: implement #103 on the merged snapshot contract at `b3e3d03`.
- Plan: validate the world, stage locations before buildings and ground stacks, and reuse their identity in the visual map. Isolation keeps a failed restore from replacing the active world.
- Progress on 2026-12-14 America/New_York: after fixing ambiguous UUID lookups during review, the focused core checks passed 20 tests and the visual checks passed 2 tests. See the [restore contract and handoff](../../docs/testing/issue-103-world-restore.md) and [draft #847](https://github.com/dhar174/tiny_village/pull/847) for profile evidence. #102 owns the next actor stage.
- Merge review reproduced restore failures for existing building kinds, nullable quest metadata, and saved item history. The adapter now preserves those values and rejects numbers outside the runtime range. Iterative jump scanning lets the map route across a 1,200-cell saved row. See [#847](https://github.com/dhar174/tiny_village/pull/847) for final review and checks.
