# P6-05 inventory and transaction choices

[#750](https://github.com/dhar174/tiny_village/issues/750) starts from the merged #198 economy at `2e22f8e`. Draft [#693](https://github.com/dhar174/tiny_village/pull/693) at `6c40b62` supplied the inventory summary and prompt testing ideas. Do not copy its Inventory transfer or drop methods. They predate the graph-owned balance and native stack journals and cannot make a world placement atomic.

## Decision and execution boundaries

- The live economy builds a read-only decision view from the graph node and its native inventory. Categories and quantities use native units. Strategy and both prompts share the definitions of executable choices. A decision prompt displays the same offered IDs its interpreter accepts. The LLM is not an authority for quantity, price, seller, or inventory identity.
- An economic prompt response supplies the displayed action and `parameters.choice_id` only. Exact IDs bind actors, stock and the relevant quote, work slot, meal slot or drop position. A changed offer is refused. An unbound direct native action still follows its own transaction contract. A trade quote is advisory and is not a reservation.
- Display one-unit purchases at the listed price through the existing trade checks and transfer. Direct parties may still supply an explicit price through the #198 API. No market funding or scheduling policy is introduced here.
- A drop subtracts owned stock and creates a new typed graph object at the actor's graph position within one registered location. The new stack has its own UUID and the location–item relation. The original world object's name cannot be overwritten by a same-named stack. Rollback removes partial placement and restores the stock. Unverified restoration halts the tick through the existing recovery lane. Drops do not spend money or change needs.
- Controller spawn registers the actor's starting location. Visual movement publishes the actual map point through GraphManager, so moving invalidates a bound drop. Dropped stacks are readable by UUID or an unambiguous display name.
- Owning an inventory requires an exclusive container and stack identities even when the container is empty. Live actions recheck ownership at settlement. Quantity transactions refuse changes the native numeric type cannot represent exactly. Both live prompt styles use one JSON response contract, and the model adapter preserves it and allows a bounded 256-token response.
- A stack with an active placement edge cannot also be owned by a bag. Object registration alone is not placement. Owned rows, category totals and availability omit stack IDs disputed by an active placement, a duplicate slot, or another actor. Uncontested stock stays visible, while transactions still refuse to use a bag with disputed ownership.

## Verification and handoff

- `tests.test_economic_decisions` uses real registered actors and native inventories. It covers prompt/strategy parity, stale and conflicting choices, affordability, bound purchases, partial and full drops, duplicate/shared stock, and both recoverable and fatal placement failures. The existing #198 cases continue to verify settlement and cadence.
- Run locked Python 3.12 with `python -B scripts/run_ci_checks.py --profile core --artifacts <core-evidence>`. Use the visual profile if changing the shared controller or tick path. Keep exact-head Python CI and CodeQL links with the PR.
- #751 owns funded workshop wages, location-gated market choices, and the deterministic scenario. Ground pickup, inventory UI, and optional ownership are not part of #750.
