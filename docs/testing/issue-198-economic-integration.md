# P6-04 economic integration

## Scope and previous draft

P6-04 ([#198](https://github.com/dhar174/tiny_village/issues/198)) builds on #837–#840. The baseline is `7647e0721db090132bdbdce835e5d647310defd8`. H5 was approved and closed, the three implementation prerequisites #195/#196/#199 were closed, and exact-main Python CI and CodeQL passed. [H5 decision](https://github.com/dhar174/tiny_village/issues/748#issuecomment-7428384164)

Draft [#694](https://github.com/dhar174/tiny_village/pull/694) at `d51a7eb` was reviewed and left unchanged. It identified useful seams (a thin economy bridge and a read-only stock query), but its alternate item classes, name-only stock mutation, direct balance assignments, passive job production, wall clock, and test stubs cannot enforce today's contracts.

## Authoritative paths

| Boundary | Owner and behavior |
| --- | --- |
| Money | Registered Character graph node `wealth_money` is authoritative. Existing action executors synchronize the Character mirror. Trade uses the actor batch executor to debit buyer and credit seller together. Native balances and prices must be finite nonnegative credits representable to whole cents. |
| Work | `WorkAction` and the economy adapter call `JobManager.perform_job`. The job catalog defines pay and costs. `work_shifts_completed`, `work_wages_credited`, `work_goods`, `work_services`, and jobs/skills are recorded on the worker, not in a second economy ledger. The book entries describe what happened, not holdings. |
| Work identity | In a live graph the scheduler issues an integer work slot for each eight logical seconds, using the controller's existing elapsed simulation `dt`. An occurrence is the registered actor and slot, independent of role, route, request, and retries. A queued work action carries its slot once bound, and a reconstructed request must carry the same slot to be a replay. Settlement writes `last_work_slot` with the other changes. Refusal or recoverable failure does not burn a slot. A later interval permits another shift without backfilling skipped intervals. |
| Stock | Graph `inventory` points to the actor's native `ItemInventory`. Farmer/Gardener shifts credit `Farm Produce`, Chef/Baker shifts credit `Prepared Meal`. Both are edible `FoodItem` stacks and enter the same transaction as work. Teacher service output is recorded, not made into an item. Availability reads actor stocks, not cumulative output counters or building service resources. |
| Trade validation | `TradeAction` requires two registered parties and an exact stack UUID or unambiguous name. It rejects self/shared stock, unavailable or equipped stock, non-positive quantity/price, inexact stock deltas, and unaffordable purchases. There is no capacity setting on native `ItemInventory`. Two inventory journals and one actor batch commit the transfer or restore the exact prior buckets/stacks and balances. An unverifiable rollback raises the existing integrity fault and the controller stops the tick. |
| Eating | The controller may offer a native owned-item `EatAction` at hunger 70 or above. Successful Eat, whether selected normally or by the economy cadence, records `last_meal_slot` and `meals_consumed` with the one-unit debit and need effects. The slot is one logical second. Repeated updates do not consume another unit until the next slot. |
| Building and event paths | Live buildings do not passively produce food in parallel with shifts. Their private service resources are not trade stock and the remaining production timer uses simulation time. Market/work notices do not issue wages or stock. The existing project response is not a paid shift. |

Wages are an explicit catalog credit in this starter economy. `work_wages_credited` measures issuance, and a promoted worker gets the destination wage only on a subsequent shift. No employer debit is implied. The separately specified #751 fixture requires a funded employer and a market till. It must use an explicit payer/market counterparty, not treat this wage credit as a conserved transfer. Checkpoints here are same-world career restores. They do not rewind money, inventories, work slots, or simulation time, and no cold-start economy persistence is claimed.

## Verification and handoff

- `tests.test_economic_integration` uses real registered actors and the controller executor. It follows one settled shift, an in-slot duplicate and delayed replay, a later shift, refused and rolled-back trades, transferred food consumed through Eat, repeated short updates, and a tick halted by unverifiable rollback.
- Canonical checks are `python -B scripts/run_ci_checks.py --profile core --artifacts <core-evidence>` and `python -B scripts/run_ci_checks.py --profile visual --artifacts <visual-evidence>` in their locked Python 3.12 environments. Per-test state traces are retained in `children/` next to each applicable profile summary.
- #750 should use current graph balances and owned stack UUIDs when choosing a seller or a meal, and treat a settled slot as unavailable. #751 owns deterministic scenario inputs, location and employer funding policy, and the full autonomous work-to-food demonstration. Neither is implemented here. #174 ownership remains out of scope.
