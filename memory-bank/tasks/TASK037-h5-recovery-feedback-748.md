# TASK037 — H5 recovery feedback (#748)

**Status** — Runtime fix verified locally. Integration and human decision are
separate. The Phase 5 gate remains open.

## Request and approach

Resolve the blocking stock HUD behavior found while auditing [H5](https://github.com/dhar174/tiny_village/issues/748).
In a shared shelter event, Gamma succeeds but Beta fails. The diagnostic
journal records the initial wait. On the following tick the scheduler finds
no replacement and blocks Beta, so the player should no longer see waiting.
Project the current phase of Beta's matching incident from the scheduler
without modifying execution, event history, memory, accounting, or the
recovery journal. Keep the [#747 walkthrough decision](https://github.com/dhar174/tiny_village/issues/747#747-maintainer-decision)
and the fatal-stop path intact.

## Progress

- 2026-12-04 America/New_York — Reproduced both new HUD regressions before the
  change. The candidate `34fc7e4d47d6f04c4f8526a840a7aab184571215` is based on
  `e07687085eac4e340be4a2c1f535aae496770cec` (the [#833](https://github.com/dhar174/tiny_village/pull/833)
  squash merge). It names the affected villager, distinguishes waiting,
  blocked, and queued states, and reports verified progress only after an
  alternative succeeds. A different request cannot lend its phase to the
  failed plan. See the [recovery contract and test instructions](../../docs/testing/issue-137-state-preserving-recovery.md).
- 2026-12-04 America/New_York — The candidate passed the hash-locked core
  (322 tests and 3 CLI probes), dev (20 tests), and visual (78 tests) profiles
  with zero failures, errors, or skips. Five supplementary SDL fixtures
  captured the real HUD and tested diagnostic export and Quit. An independent
  specialist reviewed the supplied implementation, assertions, and captures
  and found no blocker. These are local checks, not candidate hosted results
  or Charles's observations. Evidence is retained under the worktree's
  `.test-artifacts/issue-748/hud-fix/`.

## Handoff

After integrating the fix, verify the target revision and have Charles record
what he sees in the four H5 scenarios. In particular, confirm that the
wait-to-blocked notice and planned-to-verified transition are understandable
and decide whether the diagnostics-only rejection of malformed internal
events is appropriate. This record does not approve H5 or unlock Phase 6.
