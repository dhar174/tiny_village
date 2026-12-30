# P6-07 work-to-food-to-recovery scenario

The headless episode exercises the [approved village-economy-v1 fixture](../superpowers/specs/2026-10-20-issue-724-mvp-contract.md) for [#751](https://github.com/dhar174/tiny_village/issues/751). Its base includes the ownership follow-up [#843](https://github.com/dhar174/tiny_village/pull/843). It does not implement the release CLI, renderer acceptance, or save/load replay.

Run the maintained scenario tests under the locked Python 3.12 core profile:

```sh
python -B -m unittest -v tests.test_village_economy_scenario
python -B scripts/run_ci_checks.py --profile core --artifacts <core-evidence-directory>
```

The canonical runner retains fresh-process traces in `children/`. To print the full nominal logical result without invoking a release CLI:

```sh
python -B -c 'import json, logging; logging.basicConfig(level=logging.ERROR); from village_economy_scenario import run_village_economy; print(json.dumps(run_village_economy(), indent=2))'
```

## Runtime paths

- The driver queues goals from current hunger, energy, location, money, and owned stock. The strategy submits real actions to GOAP, the controller admits one action per scheduled villager per tick, and it verifies modeled effects against live state. Movement commits one graph-backed tile step. Idle villagers do not fall back to unrelated daily actions. Logical ticks are one scheduler second and five minutes of fixture time, independent of wall time.
- The three active villagers and both passive accounts are Characters registered in an isolated graph. Running the fixture never adopts or resets the default graph. The native inventory owns stock. Workshop payment and the worker's costs and receipt use one actor batch. The wage transfer is recorded in `work_wages_received`, not issuance in `work_wages_credited`. The market reuses the paired inventory journals and money batch, including the buyer's purchase-slot receipt. A bound purchase rechecks position, stock and slot at settlement. Eating debits one owned unit and rest changes energy alone. Need-unit conversion happens at the fixture boundary.
- The trace records live action outcomes with before/after snapshots, stable actor/tick IDs, reasons, and a digest. The episode checks mirrored actor/graph fields, exclusive inventory ownership, conserved whole credits and meals, one action per villager per tick, and no out-of-band economic writes. Ordinary runtime actions, job catalog issuance and production, and automatic meals are unchanged when this episode is not active.

## Review handoff

| Case | Check |
| --- | --- |
| Nominal, seed 724 | Emma works, buys, eats and rests. Bob rests before buying and eating. Casey eats owned food. At tick 120 hunger is 1 for all three, energy is 8/6/7, and cash is Emma 5, Bob 0, Casey 0, employer 90, market 10. Four meals remain, three were eaten, and totals stay at 105 credits and seven meals. Two fresh runs have identical traces. |
| No stock, no employer funding, or no buying power | No unsupported transaction settles. The affected goal records the reason after 30 ticks without progress. Initial and final resource totals for each variation are reconciled separately. |
| Stale market location and rejected late writes | The purchase is refused off-site. A failed payment restores balances, stock and receipts. A later valid attempt succeeds once. Replaying work or a bound purchase cannot settle it again. |
| Pause and repeat | A paused headless episode does not advance time or issue requests. Its resumed trace matches the uninterrupted run. Two episodes in one process match without mutating the ordinary graph. Renderer attachment remains unverified outside this headless proof. |
| Unverifiable market rollback | The runtime halts before the next villager can act. |

Use these traces for the human walk-through in [#752](https://github.com/dhar174/tiny_village/issues/752). They do not record human approval, advance [H6](https://github.com/dhar174/tiny_village/issues/753), or activate [optional ownership](https://github.com/dhar174/tiny_village/issues/174).
