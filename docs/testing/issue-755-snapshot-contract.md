# P7-01 versioned snapshots and atomic saves

[#755](https://github.com/dhar174/tiny_village/issues/755) defines the portable save contract and its file commit boundary. The v1 codec validates detached data. [#756](https://github.com/dhar174/tiny_village/issues/756) adds the portable file API for the approved village economy episode. The gameplay controller’s checkpoint methods apply the partial same-session format.

## Snapshot v1

The envelope is a UTF-8 JSON object with `"format": "tiny-village-snapshot"` and integer `"schema_version": 1`. A [representative fixture](../../tests/fixtures/snapshot-v1.json) exercises all record groups. It is a codec example, not a gameplay save.

| Required section | Data and ownership |
| --- | --- |
| `scenario`, `clock` | Scenario ID, JSON configuration, scenario-owned progress/state, Finished flag, non-negative logical tick and elapsed seconds. Do not infer elapsed simulation time from wall time. |
| `world` | Location, building and item-stack arrays. Each record has an opaque stable `id`, a `kind`, and an object `state`. Buildings reference a location. Stacks have non-negative quantities and either a location or one owning actor inventory, never both. This section describes live stacks, not merely registered catalog templates. Building conditions and resources belong to the world/building adapter. |
| `actors`, `active_actor_ids` | All graph actors, including passive employer/market accounts. The separate ordered active roster refers to those IDs. Actor records include name, location ID or null, position, job role or null, inventory stack IDs, goals, and plain actor state. Typed inventory and career data are restored by the actor adapter, not by loading arbitrary object fields. |
| `relationships` | Stable typed edge IDs, actor IDs at both endpoints, and edge state. Graph edges are the authority. |
| `economy` | Exactly one account per graph actor with a non-negative integer balance in cents. Account state carries meal and bound purchase markers and cumulative settlement counters. The actor record holds the work slot. Production state refers to an existing building. The economy's elapsed time and village terms are optional for v1 compatibility. See [settled economy snapshots](issue-102-actor-restore.md#settled-economy-snapshots-105). |
| `events`, `plans` | Event records retain stable IDs, logical due tick, actor and optional location references, attempted and committed occurrence IDs, and the next enqueue sequence. The portable adapter stores active and processed event IDs, the event name registry, and each event's queue, sequence, graph registration, graph edges, and cascade due time. Plan state is keyed by actor ID and carries the active goal, cursor, queue, recovery marker, and receipts needed for continuation. |
| `rng`, `memory` | Named MT19937 streams store the full `Random.getstate()` JSON shape, not only a seed or digest. Plain memory records carry an ID, actor ID, tick, text, and plain metadata. Recent and importance-list membership use `recent_index` and `importance_index`; the latter also stores `rank_weight`. |

IDs are stable strings scoped to the referenced record kind. Retain the source IDs on save and restore. Never recreate them from display names. The codec validates required shapes, JSON-only values, duplicate IDs/members, finite numbers, Unicode scalar values in keys and strings, and the references listed above. It rejects RNG states that Python silently coerces when restored. Section `state` objects are JSON data reserved for their owning adapters. Those adapters must validate the record-specific payloads before installing an isolated candidate world. A valid codec document alone is not evidence of a complete or safe live restore.

## Compatibility and file commit

- The codec accepts v1 only. Unknown versions and malformed or corrupt JSON fail before a restore. A file containing either version marker is never passed to the legacy loader. No portable migration is implemented. Unversioned checkpoints lack world and continuation state and cannot become a v1 restart by filling missing fields with defaults.
- Unversioned loading still applies selected same-session data, including career fields for matching actor IDs. It keeps the established behavior of ignoring career entries for actors not in the current world. It does not rebuild actors or rewind inventories or economic balances. It clears pending plans on success rather than restoring them. Before applying career or other changes, the loader checks the shapes of runtime-consumed weather, counters, achievement maps, and quest data. Extra metadata is preserved in supported sections. Controller success notices label this path partial.
- The shared writer serializes before I/O, writes to a unique sibling temporary file, flushes and syncs it, closes the handle, and replaces the destination with `os.replace`. Before replacement, failure leaves an existing save untouched and removes the temporary file. A successful replacement is the commit point. Checkpoint history, successful timestamp, and retention change only afterward. This is atomic file replacement, not a hardware or power-loss durability guarantee.
- On a missing, corrupt, or incompatible save, keep the live session and existing files. The controller reports failure and logs the cause. Use a known compatible checkpoint for the same session when available. The runtime integrity-halt guard still refuses unsafe saves and restores.

## Portable village saves

Call `episode.save_snapshot(path)` between completed episode updates. Call
`VillageEconomyEpisode.load_snapshot(path)` to create a separate paused episode.
Inspect its world or call `resume()` before advancing an unfinished episode
with `step()` or `run()`. A Finished episode can be inspected and saved again.
The caller owns the returned episode and closes it with `close()`.

The loader stages and validates the entire candidate before returning it.
An invalid or unsupported record raises `SnapshotFormatError`. File access
errors use `OSError` and its subclasses. Any episode already owned by the
caller continues independently. The atomic writer replaces a prior save
only after serialization, successful candidate validation, and a successful
file commit. The portable API reads regular files up to 64 MiB and follows
symlinks to regular files. The same size limit applies to portable writes.
To bound action reconstruction, this adapter accepts up to 64 pending requests
per actor, 64 actions or extra actions per request, and 2,048 action records
across a snapshot. These limits apply to capture as well as restore.

This adapter covers the headless `village-economy-v1` fixture, named episode
RNG, basic recent and ranked memory, typed village actions, and native
declarative event schedules. The actor adapter restores supported GOAP
records separately from the approved episode’s request policy. Controller
time uses five village minutes per logical second. The episode tick and the
independent economy clock also travel in the save.

Portable capture rejects scheduled Python callbacks, custom event triggers,
unsupported basic-memory stores, unsupported event graph edges, and autonomous
failure context before replacing a file. Event records preserve the graph's
participant and location edges, including historical attributes and the name
registry. Events use object identity as graph nodes so separate occurrences
with the same attributes remain distinct across scheduling and rename.

Weather conditions and temperature are saved for the episode. Weather checks
use the restored condition. The bounded episode freezes ambient weather changes
and rain energy effects; `last_change` is a process-local wall-clock value.
Storytelling state, quest state, achievements, and the recovery journal remain
session-local. Runtime cascade creation timestamps use the process clock.
The controller's partial `load_game_state()` returns `False` for portable
documents and directs callers to the episode loader.

[#757](https://github.com/dhar174/tiny_village/issues/757) uses this API for
fresh-process continuation proof. [#658](https://github.com/dhar174/tiny_village/issues/658)
owns the release command and presentation. [#614](https://github.com/dhar174/tiny_village/issues/614)
owns full NLP, model, embedding, and FAISS index persistence in Phase 9.

## Verification and handoff

Run the focused checks in the locked Python 3.12 core environment. The visual
profile additionally requires the development and visual locks.

```sh
python -B -m unittest -v tests.test_village_economy_snapshot tests.test_snapshot_contract tests.test_actor_restore.TestRestoreActors tests.test_world_restore.TestRestoreWorld tests.test_tiny_gameplay_controller_event_processing tests.test_tiny_jobs tests.test_runtime_recovery.TestCoreRecovery
python -B scripts/run_ci_checks.py --profile core --artifacts <core-evidence>
python -B scripts/run_ci_checks.py --profile visual --artifacts <visual-evidence>
```

[#103](https://github.com/dhar174/tiny_village/issues/103) through [#756](https://github.com/dhar174/tiny_village/issues/756) supply the world, actor, economy, and continuation adapters used by the portable episode API. [#757](https://github.com/dhar174/tiny_village/issues/757) owns fresh-process continuation proof, including failed loads and the paused and Finished states. [#614](https://github.com/dhar174/tiny_village/issues/614) owns full model/index persistence later.
