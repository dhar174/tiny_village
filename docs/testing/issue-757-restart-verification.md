# Issue #757 portable village restart verification

The `village-economy-v1` fixture resumes through the public portable API after the save writer exits. The tests compare a separate uninterrupted run against the restored village at the save boundary, on its first resumed tick, and through the final settlement. The baseline is `main` at `9e7d7cfe`. [#757](https://github.com/dhar174/tiny_village/issues/757) · [#858](https://github.com/dhar174/tiny_village/pull/858) · [Portable snapshot contract](issue-755-snapshot-contract.md#portable-village-saves)

## Restart walkthrough

The nominal test runs three interpreters in order. One runs the control scenario, one saves and exits at tick 5, and a cold reader receives the save path. The bounded harness retains stdout, stderr, the exit code, and the PID of each child. The test requires exit zero and the ordered lifecycle markers for startup, source completion, and interpreter shutdown. It checks that the writer and reader are distinct processes and report the same resolved save path. The reader starts with a paused episode and verifies that both `step()` and a controller update leave the saved state intact. [Restart suite](../../tests/test_village_economy_restart.py)

| Observation | At save and paused load | After the first resumed tick |
| --- | --- | --- |
| Tick and logical clocks | Tick 5, planning 5.25 s, economy 5.75 s | Tick 6, planning 6.25 s, economy 6.75 s |
| Emma | Travel request `d44e3a26-e362-5b4a-b8f0-a483fcac5e1e`, revision 1, cursor 1, position `(2, 4)` | Same request and revision, cursor 2, position `(3, 4)` |
| Bob | One owned meal, purchase slot 5, one pending request | Ate the owned meal in slot 6. Purchase slot 5 stayed settled |
| Home notice | Due at `08:30`, Home security 0 | One committed occurrence, Home security 1 through the end |

The reader checks object identity across the graph and actor registries, the shared home and its canonical location, each actor's owned inventory and the economy's view of that stock, and the scheduler and event references. Writer-to-reader comparisons keep saved IDs, including for the newly purchased stock and saved memory. The independent control compares the content and ordering of records whose IDs are allocated anew at runtime. Recent and ranked memory, RNG state and next draws, pending and active plans, and occurrence and settlement data are compared at the split.

The resumed and uninterrupted nominal runs both completed at tick 120 with 23 identical ordered trace rows and digest `b614be308a2a567d850055d8ce2988fa405d2ff73e5bebeeda29420ae13b30f1`. Each committed the startup event and Home notice once, three meals, two purchases, and one 10-credit wage. The test checks the stored event and action counters against those observed outcomes. The market ended with 10 credits and four meals, the employer with 90 credits, and the episode conserved 105 credits and seven meals including consumed meals.

The empty-market fixture saves at tick 9 with Bob blocked. The reader preserves his request, fingerprint, blocked time, and a 7.5-second retry cooldown. At tick 120, the blocked outcome and final observations match the uninterrupted control, excluding independently allocated IDs. Neither run records a purchase or market credit. A further interpreter loads the Finished save, verifies that time and state stay fixed after `step()`, and reads the same 17-row result with digest `00222fef4c890f5e6b0b3a62e2ede36cdcc6cde24ab43e1e176757574db2f1dd`.

## Rejected save walkthrough

| Case | Expected error or diagnostic |
| --- | --- |
| Missing path | `FileNotFoundError` naming `missing.json` |
| Malformed JSON | `SnapshotFormatError` containing `Invalid UTF-8 JSON save` |
| Unsupported schema version | `SnapshotVersionError` identifying the unsupported version |
| Unknown active actor ID | `SnapshotFormatError` naming `active_actor_ids` |
| Missing startup event in otherwise valid v1 data | `SnapshotFormatError` naming `startup_event` after detached validation succeeds |

Each attempt preserves the live episode's object bindings, registry entries, clocks, RNG, plans, memories, inventories and receipts. Both process-wide graph access paths retain the existing default with its locations, edge and attributes. The original valid save stays byte-for-byte intact and still loads as a separate paused episode. The live village takes the same next tick and reaches the same final result as its uninterrupted control.

## Reproduce and review

Run the focused checks with the locked Python 3.12 core environment. Set `TV_757_EVIDENCE` to a fresh writable directory. Run each profile in its own locked environment.

```sh
TINY_TEST_ARTIFACT_DIR="$TV_757_EVIDENCE/focused" python -B -m unittest -v \
  tests.test_village_economy_restart tests.test_village_economy_snapshot tests.test_snapshot_contract \
  tests.test_actor_restore.TestRestoreActors tests.test_world_restore.TestRestoreWorld
python -B scripts/run_ci_checks.py --profile core --artifacts "$TV_757_EVIDENCE/core"
python -B scripts/run_ci_checks.py --profile visual --artifacts "$TV_757_EVIDENCE/visual"
```

The core runner includes these tests in `village-economy`. Use `batches/village-economy/run.json` for its status and duration. In the `children/restart-*/child-*` receipts, `run.json` records the exit status, `events.jsonl` records interpreter lifecycle, and `stdout.log` holds the `VILLAGE_RESTART_RESULT` observations. The nominal receipts record equivalent continuation, canonical identity, and settlement counts. The blocked and Finished receipts cover stopping boundaries. The rejected-save receipt records error diagnostics, live state preservation, and successful continuation with the original episode.

The initial combined local run passed 67 tests. The restart suite passed all three tests with eight successful child exits after the lifecycle and blocked continuation assertions were added. The PR records the full profile and hosted check results separately. [#862](https://github.com/dhar174/tiny_village/pull/862)

For the [#758 walkthrough](https://github.com/dhar174/tiny_village/issues/758), review the paused and resumed trace, canonical bindings, occurrence and reward counts, and the five error reports above. A load error leaves the current session available. Retry with an existing compatible village save. This evidence covers the headless v1 episode and its basic memory. The release command and Pygame presentation are tracked by [#658](https://github.com/dhar174/tiny_village/issues/658), full model and index persistence by [#614](https://github.com/dhar174/tiny_village/issues/614), and the Phase 7 decision by [#759](https://github.com/dhar174/tiny_village/issues/759).
