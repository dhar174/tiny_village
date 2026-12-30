# P7-01 versioned snapshots and atomic saves

[#755](https://github.com/dhar174/tiny_village/issues/755) defines the portable save contract and its file commit boundary. The v1 codec round-trips **detached data only**. The gameplay controller still writes and reads the existing partial same-session format. It rejects versioned input until the ordered restoration work can reconstruct a complete session.

## Snapshot v1

The envelope is a UTF-8 JSON object with `"format": "tiny-village-snapshot"` and integer `"schema_version": 1`. A [representative fixture](../../tests/fixtures/snapshot-v1.json) exercises all record groups. It is a codec example, not a gameplay save.

| Required section | Data and ownership |
| --- | --- |
| `scenario`, `clock` | Scenario ID, JSON configuration, scenario-owned progress/state, Finished flag, non-negative logical tick and elapsed seconds. Do not infer elapsed simulation time from wall time. |
| `world` | Location, building and item-stack arrays. Each record has an opaque stable `id`, a `kind`, and an object `state`. Buildings reference a location. Stacks have non-negative quantities and either a location or one owning actor inventory, never both. This section describes live stacks, not merely registered catalog templates. Building conditions and resources belong to the world/building adapter. |
| `actors`, `active_actor_ids` | All graph actors, including passive employer/market accounts. The separate ordered active roster refers to those IDs. Actor records include name, location ID or null, position, job role or null, inventory stack IDs, goals, and plain actor state. Typed inventory and career data are restored by the actor adapter, not by loading arbitrary object fields. |
| `relationships` | Stable typed edge IDs, actor IDs at both endpoints, and edge state. Graph edges are the authority. |
| `economy` | Exactly one account per graph actor with a non-negative integer balance in cents. Account state carries meal and bound purchase markers and cumulative settlement counters. The actor record holds the work slot. Production state refers to an existing building. The economy's elapsed time and village terms are optional for v1 compatibility. See [settled economy snapshots](issue-102-actor-restore.md#settled-economy-snapshots-105). |
| `events`, `plans` | Pending event records retain their stable IDs, logical due tick, actor and optional location references, and scheduling data including enqueue order. Save attempted and committed occurrence IDs separately. Plan state is keyed by actor ID and carries the active goal, cursor, queue, and receipts needed for continuation. |
| `rng`, `memory` | Named MT19937 streams store the full `Random.getstate()` JSON shape, not only a seed or digest. Plain memory records carry an ID, actor ID, tick, text, and plain metadata. No whole memory managers, models, embeddings, or FAISS indexes. |

IDs are stable strings scoped to the referenced record kind. Retain the source IDs on save and restore. Never recreate them from display names. The codec validates required shapes, JSON-only values, duplicate IDs/members, finite numbers, Unicode scalar values in keys and strings, and the references listed above. It rejects RNG states that Python silently coerces when restored. Section `state` objects are JSON data reserved for their owning adapters. Those adapters must validate the record-specific payloads before installing an isolated candidate world. A valid codec document alone is not evidence of a complete or safe live restore.

## Compatibility and file commit

- The codec accepts v1 only. Unknown versions and malformed or corrupt JSON fail before a restore. A file containing either version marker is never passed to the legacy loader. No portable migration is implemented. Unversioned checkpoints lack world and continuation state and cannot become a v1 restart by filling missing fields with defaults.
- Unversioned loading still applies selected same-session data, including career fields for matching actor IDs. It keeps the established behavior of ignoring career entries for actors not in the current world. It does not rebuild actors or rewind inventories or economic balances. It clears pending plans on success rather than restoring them. Before applying career or other changes, the loader checks the shapes of runtime-consumed weather, counters, achievement maps, and quest data. Extra metadata is preserved in supported sections. Controller success notices label this path partial.
- The shared writer serializes before I/O, writes to a unique sibling temporary file, flushes and syncs it, closes the handle, and replaces the destination with `os.replace`. Before replacement, failure leaves an existing save untouched and removes the temporary file. A successful replacement is the commit point. Checkpoint history, successful timestamp, and retention change only afterward. This is atomic file replacement, not a hardware or power-loss durability guarantee.
- On a missing, corrupt, or incompatible save, keep the live session and existing files. The controller reports failure and logs the cause. Use a known compatible checkpoint for the same session when available. The runtime integrity-halt guard still refuses unsafe saves and restores.

## Verification and handoff

Run the focused checks in locked Python 3.12 core:

```sh
python -B -m unittest -v tests.test_snapshot_contract tests.test_tiny_jobs tests.test_runtime_recovery.TestCoreRecovery
python -B scripts/run_ci_checks.py --profile core --artifacts <core-evidence>
python -B scripts/run_ci_checks.py --profile visual --artifacts <visual-evidence>
```

[#103](https://github.com/dhar174/tiny_village/issues/103) through [#756](https://github.com/dhar174/tiny_village/issues/756) own the restore adapters and eventual activation of portable saves. [#757](https://github.com/dhar174/tiny_village/issues/757) owns fresh-process continuation proof, including failed loads and the paused and Finished states. [#614](https://github.com/dhar174/tiny_village/issues/614) owns full model/index persistence later.
