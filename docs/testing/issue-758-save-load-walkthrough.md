# Issue #758 save and load walkthrough

**Human decision: Approved.** This packet covers portable schema v1 for the headless `village-economy-v1` episode with basic memory and the separate same-session checkpoint boundary. Reviewed runtime `4eeef9d03321ae9e6aa2f60869b5d989e58e8147`, merged from #862 head `21d5a841137ef8c6c0ae5c410a0f8ec80bc6bba2`. #757 is closed as completed, and H6 has a recorded maintainer approval. [Maintainer decision](../decisions.md#d044--approve-the-save-and-load-walkthrough) · [#758](https://github.com/dhar174/tiny_village/issues/758) · [#757](https://github.com/dhar174/tiny_village/issues/757) · [#862](https://github.com/dhar174/tiny_village/pull/862) · [H6 decision](https://github.com/dhar174/tiny_village/issues/753#issuecomment-7562575479)

## Open a portable village save

Use the locked core environment from the repository root. The run used CPython 3.12.14 on Linux x86-64 and passed `python -m pip check`. Make a fresh directory for each walkthrough so the original save and receipts remain available. [Core profile setup](supported-profile-ci.md#profiles-and-local-reproduction)

```sh
if TV_758_EVIDENCE="$(mktemp -d)"; then
    export TV_758_EVIDENCE
    python -B - <<'PYTHON'
from contextlib import closing
import json
import os
from pathlib import Path

from village_economy_scenario import VillageEconomyEpisode

root = Path(os.environ['TV_758_EVIDENCE'])
path = root / 'example-v1.json'
assert not path.exists(), path
with closing(VillageEconomyEpisode()) as episode:
    for _ in range(5):
        assert episode.step()
    assert episode.tick == 5
    episode.save_snapshot(path)
    document = json.loads(path.read_bytes())
    envelope = (document['format'], document['schema_version'], document['scenario']['id'])
    assert envelope == ('tiny-village-snapshot', 1, 'village-economy-v1')
    split = json.dumps({'tick': episode.tick, 'state': episode.snapshot()}, sort_keys=True)
    (root / 'writer-state.json').write_text(split + '\n', encoding='utf-8')
    print(envelope, 'writer PID', os.getpid())
    print(split)
PYTHON
else
    unset TV_758_EVIDENCE
    printf '%s\n' 'Could not create the walkthrough evidence directory.' >&2
    false
fi
```

After the writer exits successfully, run the reader from the same shell. It compares actual state with the writer and verifies the pause boundary before resuming.

```sh
python -B - <<'PYTHON'
from contextlib import closing
import json
import os
from pathlib import Path

from village_economy_scenario import VillageEconomyEpisode

root = Path(os.environ['TV_758_EVIDENCE'])
with closing(VillageEconomyEpisode.load_snapshot(root / 'example-v1.json')) as episode:
    expected = (root / 'writer-state.json').read_text(encoding='utf-8').strip()
    assert episode.controller.paused and episode.tick == 5
    actual = json.dumps({'tick': episode.tick, 'state': episode.snapshot()}, sort_keys=True)
    assert actual == expected
    assert episode.step()
    assert json.dumps({'tick': episode.tick, 'state': episode.snapshot()}, sort_keys=True) == expected
    print('reader PID', os.getpid(), 'paused tick', episode.tick, 'writer state matches')
    assert episode.resume() and episode.step() and episode.tick == 6
    print('resumed tick', episode.tick)
    print(json.dumps({'tick': episode.tick, 'state': episode.snapshot()}, sort_keys=True))
PYTHON
```

The writer reported `tiny-village-snapshot`, version `1`, and `village-economy-v1`. Writer PID `19039` and reader PID `19046` were distinct. The reader matched the writer’s snapshot, stayed at tick 5 during paused `step()`, and reached tick 6 after `resume()` and one step.

## Inspect continuation and identity

```sh
TINY_TEST_ARTIFACT_DIR="$TV_758_EVIDENCE/restart" python -B -m unittest -v tests.test_village_economy_restart
TINY_TEST_ARTIFACT_DIR="$TV_758_EVIDENCE/checkpoint" python -B -m unittest -v tests.test_snapshot_contract.TestSnapshotControllerBoundary
```

Both commands exited zero without skips. The restart suite passed 3 tests in 11.205 s, and the checkpoint suite passed 4 tests in 4.091 s. All eight restart processes recorded `EXITED_ZERO` and the ordered lifecycle markers `child_ready`, `source_complete`, `atexit_marker`. For the enriched fixture below, read `run.json`, `events.jsonl`, and the `VILLAGE_RESTART_RESULT` records in `stdout.log` under `$TV_758_EVIDENCE/restart/restart-*/child-*`. The identity and preservation assertions run in those processes. [Restart test](../../tests/test_village_economy_restart.py) · [Restart verification](issue-757-restart-verification.md)

| Observation | Paused at tick 5 | Resumed tick 6 |
| --- | --- | --- |
| Clocks | Planning 5.25 s, economy 5.75 s, village 08:26:15 | Planning 6.25 s, economy 6.75 s, village 08:31:15 |
| Emma | Request `d44e3a26-e362-5b4a-b8f0-a483fcac5e1e`, revision 1, cursor 1, position `(2, 4)` | Same request and revision, cursor 2, position `(3, 4)` |
| Bob | Owns one meal from purchase slot 5 | Eats the owned meal in slot 6. Purchase slot stays at 5. |
| Home notice | Due 08:30, security 0 | Committed once, security 1 through tick 120 |

Saved actor, site, stock, memory, and event IDs matched across writer and reader. The reader checked canonical actor and inventory objects, shared home and site, private movement anchors, and scheduler and event bindings. Recent and ranked memory, RNG state and next draws, and plans and receipts matched at the split. The independent control comparison excludes IDs that fresh fixtures allocate separately.

The resumed nominal run matched the uninterrupted run’s 23 ordered trace rows at tick 120. The digest was `b614be308a2a567d850055d8ce2988fa405d2ff73e5bebeeda29420ae13b30f1`. The startup event and Home notice each committed once. There were two purchases, three meals consumed, and one 10-credit wage. Final totals conserved 105 credits and seven meals including consumed meals.

The empty-market case saved at tick 9 with Bob’s request blocked and a 7.5-second retry cooldown. It matched the uninterrupted final observations, with no purchase or market credit. The Finished reload stayed at tick 120, `resume()` returned `False`, and its 17-row digest was `00222fef4c890f5e6b0b3a62e2ede36cdcc6cde24ab43e1e176757574db2f1dd`.

## Inspect rejected saves and recover

| Attempt | Observed exception | Verified diagnostic fragment |
| --- | --- | --- |
| Missing path | `FileNotFoundError` | `missing.json` |
| Malformed JSON | `SnapshotFormatError` | `Invalid UTF-8 JSON save` |
| Schema version `2` | `SnapshotVersionError` | `Unsupported snapshot schema version` |
| Missing active actor | `SnapshotFormatError` | `active_actor_ids` |
| Missing startup event | `SnapshotFormatError` | `startup_event` |

The startup event case passed detached JSON validation and failed during candidate binding. After each rejection, the test checked the live episode and default graph, including object bindings, plan and inventory state, logical time, and RNG. The valid save bytes stayed identical. Retrying that file produced a separate paused episode, and the original live episode took the same next tick and reached the same final result as its control. [Rejection and retry assertions](../../tests/test_village_economy_restart.py)

If a portable load raises an exception, keep the current session and the original file. Select an existing compatible v1 village save, inspect the separate paused episode, and resume it when ready. A version mismatch calls for a compatible save. Editing the version number cannot migrate the payload. [Portable save and recovery contract](issue-755-snapshot-contract.md#portable-village-saves)

The controller’s checkpoint API returned `False` for the generated portable save. The live observation was unchanged and the log said `Open a village-economy-v1 portable save with VillageEconomyEpisode.load_snapshot`. A separate unversioned checkpoint loaded on the same controller, preserved the actors, inventory and tick, cleared plan execution records, and logged `Partial same-session checkpoint loaded`. That path applies selected in-session fields. Use the episode loader for a fresh-process continuation with plans, the world, and economic state. [Same-session checkpoint contract](issue-755-snapshot-contract.md#compatibility-and-file-commit)

<details>
<summary>Replay the controller messages and state checks</summary>

Run this from the repository root after creating `example-v1.json` above. It writes a separate checkpoint to the evidence directory.

```sh
python -B - <<'PYTHON'
from contextlib import closing
from copy import deepcopy
import json
import logging
import os
from pathlib import Path
from unittest import TestCase

from tests.test_village_economy_restart import observe
from village_economy_scenario import VillageEconomyEpisode

root = Path(os.environ['TV_758_EVIDENCE'])
with closing(VillageEconomyEpisode()) as live:
    for _ in range(5):
        assert live.step()
    before = observe(live)
    with TestCase().assertLogs(level=logging.ERROR) as rejected:
        assert live.controller.load_game_state(root / 'example-v1.json') is False
    assert observe(live) == before
    assert any('Open a village-economy-v1 portable save with VillageEconomyEpisode.load_snapshot' in line
               for line in rejected.output)
    print(*rejected.output, sep='\n')

    path = root / 'partial-checkpoint.json'
    assert not path.exists()
    assert live.controller.save_game_state(path)
    checkpoint = json.loads(path.read_bytes())
    assert 'format' not in checkpoint and 'schema_version' not in checkpoint
    accounts, state = dict(live.accounts), deepcopy(live.snapshot())
    assert live.controller._plan_records
    with TestCase().assertLogs(level=logging.INFO) as loaded:
        assert live.controller.load_game_state(path)
    assert any('Partial same-session checkpoint loaded' in line for line in loaded.output)
    assert all(live.accounts[key] is actor for key, actor in accounts.items())
    assert live.snapshot() == state and live.tick == 5
    assert not live.controller._plan_records
    print(*loaded.output, sep='\n')
    print('Portable save rejected with live state intact. Partial checkpoint loaded and cleared plan records.')
PYTHON
```

</details>

## Review and record the decision

1. **Snapshot versions, restored values, identity, and corruption.** Inspect the saved envelope, paused and resumed observations, canonical identity assertions, and rejection table. Compare the recorded traces and settlement counts with the child receipts.
2. **Recovery guidance and partial restore.** Check that the failed portable cases preserve the live state and that the successful retry and checkpoint messages describe the scope accurately.
3. **Human decision.** After reviewing this packet, `dhar174` or a delegated maintainer records exactly one outcome, `Approved`, `Changes requested`, or `Deferred`, with reviewer, date, reviewed SHA, rationale, and evidence. Record it in `docs/decisions.md` and #758. Link each required remediation as a blocker before release-facing UI validation. Synchronize the Project Decision with authorized access. The current integration could not read the Project item. Close #758 only after explicit approval. [#758 decision checklist](https://github.com/dhar174/tiny_village/issues/758) · [Decision log](../decisions.md#d003--maintain-decisions-in-one-markdown-file)

On the reviewed merge commit, hosted Python CI passed core, dev, visual, and all three CLI probes. CodeQL passed Python, JavaScript/TypeScript, and Actions. The earlier #862 local core run hit two watchdogs and used passing bounded follow-ups. The current focused run covers the walkthrough and checkpoint boundary. The direct headless example logged animation recovery warnings and continued through its state checks. [Main Python CI](https://github.com/dhar174/tiny_village/actions/runs/53197616052) · [Main CodeQL](https://github.com/dhar174/tiny_village/actions/runs/53197614953) · [Earlier local results](https://github.com/dhar174/tiny_village/pull/862)

Release UI and the packaged command are tracked in #658. Full model and index persistence is tracked in #614. #759 owns the wider Phase 7 decision. Cloud Run deployment and live generation remain on hold. [#658](https://github.com/dhar174/tiny_village/issues/658) · [#614](https://github.com/dhar174/tiny_village/issues/614) · [#759](https://github.com/dhar174/tiny_village/issues/759)
