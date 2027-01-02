# Phase 7 save and restore gate review

**Human decision pending.** This packet supports #759, the Phase 7 maintainer review. It covers portable schema v1 for the headless `village-economy-v1` episode and the separate unversioned, partial same-session checkpoint. The reviewed `main` revision is `4ad2e8ef765ea0513878f1f3c76519b4bed64adc`. [#759](https://github.com/dhar174/tiny_village/issues/759) · [Phase 7 #754](https://github.com/dhar174/tiny_village/issues/754) · [Snapshot contract](issue-755-snapshot-contract.md)

## Deliveries and prerequisites

All eight delivery issues are closed as completed, with all three acceptance items checked in each. Every squash merge below is an ancestor of the reviewed revision. H6 has an explicit maintainer approval. D044 records the separate #758 walkthrough approval. GitHub denied Project 10 access at the #758 closeout, so that issue’s Decision field is pending synchronization. The H7 native blocker #758 is closed. [H6 decision](https://github.com/dhar174/tiny_village/issues/753#issuecomment-7562575479) · [D044](../decisions.md#d044--approve-the-save-and-load-walkthrough) · [#758 closeout](https://github.com/dhar174/tiny_village/issues/758)

| Delivery | PR head → squash merge | What the evidence covers |
| --- | --- | --- |
| [#755](https://github.com/dhar174/tiny_village/issues/755) | [#846](https://github.com/dhar174/tiny_village/pull/846) `f85bc649` → `b3e3d036` | Detached v1 validation, unsupported versions, atomic replacement and preservation of the prior file on failed writes. The PR records 10 focused contract tests at its head. |
| [#103](https://github.com/dhar174/tiny_village/issues/103) | [#847](https://github.com/dhar174/tiny_village/pull/847) `839d7229` → `1f0dd37c` | Canonical sites, buildings and ground stocks with stable IDs. Seven core and three visual world regressions passed on the merge. |
| [#102](https://github.com/dhar174/tiny_village/issues/102) | [#848](https://github.com/dhar174/tiny_village/pull/848) `4278b25e` → `ed6314e5` | Actor values, careers, roster and inventories with saved instance IDs, plus the next plan action. Shared-site movement preserves the other actor, shared site, canonical home and remaining path. The final PR reported 93 hosted visual tests. |
| [#104](https://github.com/dhar174/tiny_village/issues/104) | [#856](https://github.com/dhar174/tiny_village/pull/856) `9242fbf6` → `1e5e6f6d` | Canonical partner and social edges, including passive actors and retained trust/history. The PR records 45 focused tests and passing hosted profiles. |
| [#105](https://github.com/dhar174/tiny_village/issues/105) | [#857](https://github.com/dhar174/tiny_village/pull/857) `51b7cf15` → `310bcde1` | Settled balances and stock, independent economy time and typed receipts preventing repeat settlement. Legacy saves without economy time use the controller clock, and recapture preserves outstanding receipts if the clocks diverge. The final PR reports 63 focused core tests. |
| [#756](https://github.com/dhar174/tiny_village/issues/756) | [#858](https://github.com/dhar174/tiny_village/pull/858) `269785a6` → `9e7d7cfe` | Paused portable activation, scheduler order and cursor, basic memory, event occurrences, logical clocks and RNG. Final local core passed 478 tests plus three CLI probes. |
| [#757](https://github.com/dhar174/tiny_village/issues/757) | [#862](https://github.com/dhar174/tiny_village/pull/862) `21d5a841` → `4eeef9d0` | Cold continuation, preserved identities and effects, early and late rejection. The final focused run passed 67 tests with eight verified restart children. |
| [#758](https://github.com/dhar174/tiny_village/issues/758) | [#863](https://github.com/dhar174/tiny_village/pull/863) `994634f9` → `4ad2e8ef` | Maintainer-approved replay and recovery wording. A failed evidence-directory setup stops the writer and clears the stale path. |

## Checks at the review revision

Python CI and CodeQL passed on exact `main` revision `4ad2e8ef`. The job logs show eight core test batches and the three CLI probes, four visual batches, and two dev batches passing. The visual lifecycle batch includes `TestRestoredMap` and `TestRestoredActorMap`. CodeQL passed Actions, JavaScript/TypeScript and Python. The counts in the delivery table are historical results from the referenced runs. [Exact-main Python CI](https://github.com/dhar174/tiny_village/actions/runs/53228071511) · [Exact-main CodeQL](https://github.com/dhar174/tiny_village/actions/runs/53228070849)

The fresh review used CPython 3.12.14 on Linux x86-64 in the locked core environment. `python -m pip check` passed. From the review checkout, set `TV_759_EVIDENCE` to a new writable directory and run:

```sh
TINY_TEST_ARTIFACT_DIR="$TV_759_EVIDENCE/focused" python -B -m unittest -v \
  tests.test_village_economy_restart tests.test_village_economy_snapshot tests.test_snapshot_contract \
  tests.test_actor_restore.TestRestoreActors tests.test_world_restore.TestRestoreWorld
```

The focused run exited zero after 67 tests in 56.433 seconds, with zero skips. The eight restart children each recorded `EXITED_ZERO` and `child_ready`, `source_complete`, `atexit_marker`. Their `run.json`, `events.jsonl`, and `stdout.log` are under `focused/restart-*/child-*`. The #758 writer, reader and controller examples also ran successfully. A separate probe forced `mktemp` to exit 7 and observed the guard’s failure message, cleared variable, and unchanged output directory. [Replay commands](issue-758-save-load-walkthrough.md) · [Regression source](../../tests/test_village_economy_restart.py)

The original #862 full local core run failed after watchdog timeouts in `world-execution` and `active-plans`. The runner recorded 457 test executions across all batches and passed the three CLI probes after those timeouts. Bounded follow-ups passed the remaining 15 and 9 tests. #856 and #857 also record historical local watchdog failures and bounded follow-ups in their PRs. Exact-main hosted core passed for this review. The direct headless examples can log animation recovery warnings while completing the checked simulation steps. [#856](https://github.com/dhar174/tiny_village/pull/856) · [#857](https://github.com/dhar174/tiny_village/pull/857) · [#862](https://github.com/dhar174/tiny_village/pull/862)

## Follow the save and continuation

The public writer produced format `tiny-village-snapshot`, schema `1`, and scenario `village-economy-v1`. A fresh reader matched the writer’s visible state at tick 5, stayed there on a paused step, and reached tick 6 after resume. The enriched restart fixture made the following observations:

| Observation | Paused tick 5 | First resumed tick 6 |
| --- | --- | --- |
| Planning and economy time | 5.25 s and 5.75 s, village 08:26:15 | 6.25 s and 6.75 s, village 08:31:15 |
| Emma’s travel plan | Request `d44e3a26-e362-5b4a-b8f0-a483fcac5e1e`, cursor 1, position `(2, 4)` | Same request, cursor 2, position `(3, 4)` |
| Bob’s plan and meal | One pending request, one meal already bought in slot 5 | One meal eaten in slot 6, purchase slot still 5 |
| Home notice | Due at 08:30, security 0 | One occurrence, security 1 through the finish |

The complete paused observation matched across the writer and reader, including saved IDs, pending order, memory order, and RNG state and next draws. Object identity assertions checked the shared home and site, private movement anchors, inventory views, event participants, and actor references in the scheduler. The independently created control comparison omits opaque IDs allocated separately. [Actor and economy contracts](issue-102-actor-restore.md) · [Restart verification](issue-757-restart-verification.md)

At tick 120 the nominal continuation matched the uninterrupted 23-row trace. Both showed one startup event, one Home notice, one 10-credit wage, two purchases, and three meals consumed. The empty-market run preserved Bob’s blocked request and 7.5-second cooldown, reached the same outcome as its control with no purchase, and stayed at tick 120 after loading the Finished save. The Finished reload refused resume.

| Trace | Rows | Recorded digest |
| --- | ---: | --- |
| Nominal | 23 | `b614be308a2a567d850055d8ce2988fa405d2ff73e5bebeeda29420ae13b30f1` |
| Empty market and Finished reload | 17 | `00222fef4c890f5e6b0b3a62e2ede36cdcc6cde24ab43e1e176757574db2f1dd` |

## Follow failure and recovery

| Input | Observed exception | Diagnostic fragment |
| --- | --- | --- |
| Missing file | `FileNotFoundError` | `missing.json` |
| Malformed JSON | `SnapshotFormatError` | `Invalid UTF-8 JSON save` |
| Unsupported schema version 2 | `SnapshotVersionError` | `Unsupported snapshot schema version` |
| Dangling active actor | `SnapshotFormatError` | `active_actor_ids` |
| Missing startup event | `SnapshotFormatError` | `startup_event` |

The startup event case passed detached decoding before candidate binding failed. In each case, the tests checked preservation of the live episode, its graph and default graph, actor and plan bindings, inventory, logical time, RNG and good save bytes. A compatible retry loaded a separate paused episode. The original live episode continued like the control. The atomic writer regressions also kept the prior file and cleaned up the temporary sibling when a save failed. [Restart rejection cases](../../tests/test_village_economy_restart.py) · [Atomic replacement tests](../../tests/test_snapshot_contract.py)

The controller refused the generated portable file and directed the caller to `VillageEconomyEpisode.load_snapshot`. The same-session checkpoint then applied supported fields on the existing controller, preserved actors and the tick, cleared the pending plan execution records, and logged `Partial same-session checkpoint loaded`. The public portable API opens a separate paused episode. [Recovery instructions](issue-758-save-load-walkthrough.md#inspect-rejected-saves-and-recover)

## Scope and decision handoff

- E7’s tracked-work criterion is evidenced by the eight closed deliveries above. The evidence for H7 is ready for the maintainer walkthrough, and the H7 decision is pending.
- The portable contract retains basic memory and the supported fixture state. Wall-clock weather timestamps, storytelling, quests, achievements and the runtime recovery journal stay session-local under that contract. Full model/index persistence and personal-history, preference and banking extensions are tracked separately. [Contract limits](issue-755-snapshot-contract.md#portable-village-saves) · [#614](https://github.com/dhar174/tiny_village/issues/614) · [#140](https://github.com/dhar174/tiny_village/issues/140) · [#141](https://github.com/dhar174/tiny_village/issues/141) · [#142](https://github.com/dhar174/tiny_village/issues/142)
- Phase 8 owns the packaged command and release-facing visuals. The visual lifecycle evidence above covers restored movement in the test fixture. Live generation remains on hold. [#658](https://github.com/dhar174/tiny_village/issues/658) · [Phase 8 #760](https://github.com/dhar174/tiny_village/issues/760)

After the walkthrough, `dhar174` or a delegated maintainer can give one explicit outcome, **Approved**, **Changes requested**, or **Deferred**, with rationale. Record the reviewer, date, reviewed commit, evidence, and any required remediation in the decision log and #759. Link any required remediation as a blocker. Synchronize the Project field with authorized access. Close #759 only after explicit approval. [H7 checklist](https://github.com/dhar174/tiny_village/issues/759) · [Decision log convention](../decisions.md#d003--maintain-decisions-in-one-markdown-file)
