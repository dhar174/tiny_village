# #102 Actor snapshot staging

`GameplayController.capture_actor_snapshot(document)` collects actors, supported relationships, plans, and settled economy state. Capture at a settled tick and supply a detached v1 document with the world, scenario, relationship, economy, event, memory, and RNG sections. The world writer supplies the location, building, and ground-item IDs. Capture uses those IDs for canonical homes, sites, and other world references. It records scheduler elapsed time separately from economy elapsed time.

`restore_actors(document, time_manager=clock)` stages actors, supported relationships, and settled economy state on the graph from `restore_world()`. Supply a separate `GameTimeManager` for the candidate. The result contains the restored world, actor lookup by saved ID, active actors in saved order, validated execution records, and detached copies of unsupported relationship kinds and the source economy payload. `GameplayController.from_actor_snapshot(document, time_manager=clock, config=config)` uses that stage to build a paused controller with its own strategy, map when visual, resolver, and animation service.

The controller’s `load_game_state()` handles same-session checkpoints. [The portable episode API](issue-755-snapshot-contract.md#portable-village-saves) restores `village-economy-v1` from a versioned file. Ordinary v1 codec fixtures decode normally. Actor staging reports the actor ID and invalid or missing field when given a partial actor record.

## Saved state

- Actor records carry profile, narrative, native wellbeing values, exact normalized personality traits, motive names, descriptions and scores, career, inventory, movement, and social disposition. Appearance and physical beauty have their own fields alongside the circumstantial `beauty`.
- An actor's home and site resolve to canonical world objects. Each actor has a private named movement location. Crossing a site boundary updates semantic location and nearby action targeting. The active roster controls who gets a simulation update. Passive actors remain registered in the authoritative graph.
- Owned stacks retain UUIDs, quantity, type, metadata, category order, and ownership history. Equivalent stacks stay separate. They remain owned inventory until a Drop action places them in the graph. Equipment resolves to the appropriate owned stack. Career restore uses `JobManager` for role and progression values, including a null role when the actor has no job.
- Full goals preserve their order, priorities, status buckets, conditions, expected effects, criteria, and item requirements. Entity targets use typed saved IDs. Conditions use supported scalar fields or typed inventory predicates. The goal callback allowlist rebinds the live planner, graph and prompt services. Utility metadata goals use their native numeric target contract in plan requests.
- Plan records preserve request identity, source, priority, queue order, revision, next-action cursor, and elapsed fraction of the configured action interval. The saved request counter also retains arrivals that have left the queue. Supported scheduled actions use the strategy's daily factories for `NoOp`, `Wander`, `Rest`, `Leisure Activity`, and `Exercise`, event factories, and the approved village's bound travel, rest, work, purchase, and meal actions. Active and pending requests retain supported recovery state and event origins. A pending recovery retains its accounting marker across restore, while the original session's recovery journal remains local to that session.

## Historical comparison

The [June 3, 2024 source](https://github.com/dhar174/tiny_village/blob/d9fbaa5f2495a7783657ddc13e0a7c73259dffaf/tiny_characters.py) contains eight classes and 81 distinct Character method names. The [July 19, 2025 source](https://github.com/dhar174/tiny_village/blob/64840c515e8e3d110f921959374f333e286881ac/tiny_characters.py) adds `SteeringBehaviors` and `GoalGenerator`. All 107 distinct Character method names in July remain at the [implementation base](https://github.com/dhar174/tiny_village/blob/1f0dd37c41a030dfc97a84b72e0808a003c8f65e/tiny_characters.py). The January 2024 compiled artifact is supplementary evidence, and pre-2024 source remains unverified.

July's hunger and wealth goals carry distinct requirements and outcomes. Today the economy can buy food, eat owned food, and pay wages on an executable shift. `Find Food` checks inventory, `Cook` checks cooked owned food, `Earn Money` checks employment, and `Invest` checks the actor's stock portfolio. Hunting, cooking, hiring as a planner action, and making investments remain historical design examples. The current actor tick recalls memory, and the July memory helper is evidence for #756's ordered memory, importance, and emotional-impact handoff. The newer movement contract resumes the remaining path from the saved position. The relationship design informs #104's graph-edge restore.

## Regression traces

| Check | Verified transition |
| --- | --- |
| Distinct villagers | With energy 30 and hunger 35 on each villager, the shared catalog ranks `Find Food` first for one and `Earn Money` first for the other. Cooked food and investment conditions differ, and each villager retains the same ranking, prompt inputs, traits, social scores, and career eligibility across staging. |
| Daily plan | Four `Rest` actions leave energy 80, satisfaction 32, cursor 4 and 0.375 of the action interval elapsed. A 30-second paused update leaves the candidate unchanged. The next 0.625 seconds permits one `Leisure Activity`, raising satisfaction to 44 at cursor 5 with matching request ID, revision, and action effects. |
| Shared site | One villager moves from (8, 15) to (9, 15) with waypoint (10, 15) still ahead. The other stays at (12, 15), and the Orchard's bounds and canonical home are preserved. |
| Rejected restore | Malformed actor fields and unknown references fail with their field paths. A failure after registering the second candidate actor leaves the running graph, map, roster, pending plan, clock state and RNG unchanged. |

## Relationship snapshots (#104)

- `social` and `partner` rows each describe one directed edge between saved actor IDs. Capture replaces those rows with live graph state, reuses saved row IDs when available, and carries other kinds through as detached data.
- Social edges retain standing units, trust, and history. An optional `state.interaction_log` is a JSON object keyed by numeric timestamp strings. Each entry carries weight, emotion before, emotion after, and end time. The graph restores numeric keys and tuples for Talk. Sparse edges start at neutral standing, and the historical bond uses the graph’s 0–100 range.
- Partner edges preserve their metadata. The optional boolean `state.exclusive` defaults to false, and each actor can have one outgoing exclusive partner. `Character.get_partners()` resolves canonical partners, including passive actors. Friendship, decay, and Talk discovery use social edges. A Talk choice with no explicit target uses actor UUID order so the same choice survives graph reconstruction. Invalid links fail before a candidate controller is returned.

## Settled economy snapshots (#105)

- Each account stores the exact balance in cents, the last meal and bound purchase slots, and the accumulated wage, meal, goods, and service counters. The actor record owns the last work slot, shift count, job and career. Availability comes from the restored owned stacks. The optional village terms refer to employer and market by saved actor ID, including passive accounts.
- World building records carry resource pools, and economy production rows carry the last successful production tick, including fractional ticks. A live building awaiting its initial pool registration retains that state after restore. Headless and visual candidates use the existing building production rules. A restored workshop keeps its elapsed interval and staffed shifts still supply food.
- Older v1 snapshots without an economy clock use the saved controller clock. Missing receipts use native defaults. Typed older receipts ahead of either clock continue to guard against repeat settlement. Recapture keeps the fallback while the clocks agree. If the clocks diverge before catching up to the receipts, recapture stores the economy clock and `economy.legacy_receipts: true`. Once both clocks reach the saved receipts, capture writes the economy clock alone. Replay protection depends on the history present in the snapshot.
- The funded-village file round trip tests a wage, bound purchase, meal and workshop batch at a settled boundary. The paused update and same-slot retries leave the result unchanged. The next eligible tick matches the uninterrupted game.

## Integration handoffs

- #756 adds the headless `VillageEconomyEpisode.load_snapshot()` portable boundary for supported clock, RNG, event, basic memory, scheduler, and in-flight economic state. `GameplayController.load_game_state()` continues to apply partial same-session checkpoints.
- #757 verifies save, shutdown, restart, and continuation through the public boundary using the full assemblage. Structured personal history, explicit preferences and banking are tracked in #140–#142.
