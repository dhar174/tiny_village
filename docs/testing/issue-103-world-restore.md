# P7-02 • Restore the world from a v1 snapshot

[Issue #103](https://github.com/dhar174/tiny_village/issues/103) adds the first reconstruction stage to the [v1 contract](issue-755-snapshot-contract.md). Call `tiny_world_restore.restore_world(document)` with the complete decoded snapshot. It validates the envelope, builds real entities with a new isolated graph, and returns a `RestoredWorld` only after all placements succeed. A bad reference or failed registration raises `SnapshotFormatError`. Discard the candidate on error. The running controller continues to accept its partial same-session format and refuse portable loads until all stages can be installed together.

## Saved world fields

Use the [restorable world](../../tests/fixtures/restorable-world-v1.json) as the `world` section of the [codec example](../../tests/fixtures/snapshot-v1.json). The codec example alone lacks the map and runtime details required by this stage.

- `map` contains positive integer width and height and a terrain array of unique `[x, y, cost]` cells with integer coordinates and a positive cost. Unlisted cells cost one. The dense visual grid supports up to 8,192 per axis and 16,777,216 cells. Costs must fit in the runtime float range after accounting for path length across the grid.
- Locations of kind `location`, `outdoor`, `home` or `building` carry a name, integer position and positive size in their state. Bounds are half-open and fit the map. Optional fields include security, threat level, popularity, accessibility (`accessible`), visit count and available activity names. Security, threat, safety and popularity must fit in the runtime float range.
- Building `location_id` selects its registered footprint. The restore adapter accepts the kinds in the interaction, production and service tables, along with the custom map default `generic`. A building has a name, condition from 0 to 100, and a complete resource pool of nonnegative integer counts. Optional height, stories, room count (`num_rooms`) and address describe the structure. The manager receives the saved pool directly, including depleted quantities. An optional `owner_id` must name a saved actor.
- A placed item carries a name, description, value, weight, position inside its location and the typed metadata in `_ITEM_TYPES` (for example, tool type, durability and efficiency). Quest names and objectives allow text or null. Status, usability and ownership history are optional. When supplied, history is an ordered list of names that the runtime graph uses for item ownership queries. Ground stock uses the existing item categories and aliases, excluding doors. Its registry key is its runtime UUID. Its point and active `location_item` edge follow the runtime drop convention. The codec enforces a single placement per stack.
- The visual path calls `MapController.from_restored_world(world)`. It derives pathfinding and art from the saved geometry, and keeps the same location and building objects for interaction. Headless staging requires no renderer.

## Handoff

Use the returned `locations`, `buildings` and `ground_items` dictionaries keyed by the exact saved strings. The graph and building manager hold the same entities and resource pools. UUID strings map to their UUIDs. For opaque IDs, `runtime_uuid(group, identifier)` derives a repeatable UUID using the collection name. Runtime collisions fail before graph registration.

[Actor restoration](https://github.com/dhar174/tiny_village/issues/102) can use `runtime_uuid('actors', actor_id)`, look up the saved location on this candidate, restore the ordered `inventory_items[actor_id]` records, and bind pending `owner_ids[building_id]` after actor registration. The actor stage owns validation of inventory metadata. [Economic restoration](https://github.com/dhar174/tiny_village/issues/105) owns production timing and transaction history. The candidate must stay inactive through the remaining restore stages.

## Locked checks

```sh
python -B -m unittest tests.test_world_restore.TestRestoreWorld tests.test_snapshot_contract tests.test_entity_identity_contracts
python -B -m unittest -v tests.test_world_restore.TestRestoredMap
python -B scripts/run_ci_checks.py --profile core --artifacts <core-evidence>
python -B scripts/run_ci_checks.py --profile visual --artifacts <visual-evidence>
```

Run the map tests and visual profile in the visual environment. The fixture checks the South mill at (220, 260), condition 37, zero materials, four goods and two tools. The Orchard contains two ground stacks. Emma's owned meal stays in the actor handoff. Tests also exercise cold staging, a graph write that fails after insertion, a malformed final stack while another visual session is running, and a route across a 1,200-cell saved map.
