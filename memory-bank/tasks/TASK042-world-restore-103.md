# TASK042 — P7-02 world restoration

- Request: implement #103 on the merged snapshot contract at `b3e3d03`.
- Plan: validate the world, stage locations before buildings and ground stacks, and reuse their identity in the visual map. Isolation keeps a failed restore from replacing the active world.
- Progress on 2026-12-14 America/New_York: the focused core checks passed 19 tests and the visual checks passed 2 tests. See the [restore contract and handoff](../../docs/testing/issue-103-world-restore.md). Record full profile evidence on the draft PR. #102 owns the next actor stage.
