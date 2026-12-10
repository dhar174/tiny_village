# TASK041 — P7-01 snapshot contract and atomic saves

- Request: implement the first Phase 7 PR under #755 from H6-approved main `5b0b685`. Keep the ordered world, actor, relationship, economy, and continuation restore work separate.
- Contract: [Snapshot v1 and legacy compatibility](../../docs/testing/issue-755-snapshot-contract.md). Detached v1 validation does not install a world. Both existing save routes use atomic sibling replacement, with checkpoint history updated after commit.
- Progress, 2026-12-09 America/New_York: implemented on `phase7/755-versioned-snapshots`. Maintained coverage lives in `tests.test_snapshot_contract` and the locked core snapshot batch. Keep #755 open for review and #103–#759 out of this patch. Exact-head verification belongs in the PR.
