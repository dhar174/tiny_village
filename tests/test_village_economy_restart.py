"""Prove portable village continuation across independent Python processes."""

from contextlib import closing
from copy import deepcopy
from datetime import timedelta
import json
import os
from pathlib import Path
from random import Random, getstate
from tempfile import TemporaryDirectory, mkdtemp
import textwrap
from unittest.mock import patch
from uuid import UUID

from actions import ActionSystem
from tests.test_graph_initialization import REPO_ROOT, FreshPythonTestCase
from tiny_economic_simulation import VILLAGE_START
from tiny_event_handler import Event
from tiny_globals import get_global_graph_manager, has_global_graph_manager
from tiny_graph_manager import GraphManager
from tiny_locations import Location
from tiny_snapshot import SnapshotFormatError, SnapshotVersionError, decode_snapshot
from village_economy_scenario import HOME, VillageEconomyEpisode


NOTICE = 'Restart notice'
MEMORY = 'Remember the market receipt'
RESULT = 'VILLAGE_RESTART_RESULT '
BLOCKED_COOLDOWN = 7.5


def _json_extra(value):
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=lambda item: json.dumps(item, default=_json_extra, sort_keys=True))
    raise TypeError(f'Unsupported observation value: {type(value).__name__}')


def advance_to(episode, tick):
    for _ in range(tick - episode.tick):
        assert episode.step(), episode.controller.get_recovery_status()
    assert episode.tick == tick


def prepare_mid_turn(episode: VillageEconomyEpisode) -> None:
    advance_to(episode, 5)
    bob, emma = (episode.actors[key] for key in ('villager_bob', 'villager_emma'))
    controller = episode.controller
    active = controller._plan_records[emma.uuid]['active']
    assert (active['phase'], active['cursor']) == ('RUNNING', 1)
    assert episode.turn_state['villager_bob']['last_village_purchase_slot'] >= 0
    assert episode.turn_state['market']['credits'] == 5
    objective = episode.objective('villager_bob', episode.turn_state['villager_bob'])
    request = episode._request(bob, objective)
    assert controller.queue_plan_request(request)

    notice = Event(NOTICE, VILLAGE_START + timedelta(minutes=30), 'general', 1, 0,
                   participants=[bob], location=episode.locations[HOME],
                   effects=[{'type': 'location_change', 'targets': ['location'],
                             'attribute': 'security', 'change_value': 1}],
                   action_system=controller.action_system)
    controller.events.append(notice)
    controller.update_game_state(.25)
    episode.economy.advance(episode.economy.elapsed + .5)
    assert controller.event_handler.get_event(NOTICE) is notice
    assert notice.trigger_count == 0
    assert controller.get_plan_execution_state(emma)['accumulator'] == .25
    assert (controller._planning_time, episode.economy.elapsed) == (5.25, 5.75)
    bob.create_memory(MEMORY, controller.gametime_manager.logical_now(), 10)
    episode.rng.gauss(0, 1)
    assert episode.rng.getstate()[2] is not None


def _execution(controller, actor, entry):
    if entry is None:
        return None
    request = entry['request']
    cursor = entry['cursor']
    actions = entry['actions']
    return {
        'request_id': request.request_id,
        'goal': controller.strategy_manager.goal_key(request),
        'priority': entry['priority'],
        'arrival': entry['arrival'],
        'source': entry['source'],
        'phase': entry['phase'],
        'revision': entry['revision'],
        'cursor': cursor,
        'next_action': controller.strategy_manager.action_key(actions[cursor], actor) if cursor < len(actions) else None,
        'blocked_at': entry['blocked_at'],
        'fingerprint': entry['fingerprint'],
    }


def _memory(memory):
    return (memory.description, memory.creation_time.isoformat(), memory.last_access_time.isoformat(),
            memory.importance_score, memory.snapshot_tick, getattr(memory, 'emotional_impact', None))


def observe(episode: VillageEconomyEpisode) -> dict:
    """Describe live behavior separately from opaque IDs allocated by each run."""
    controller = episode.controller
    handler = controller.event_handler
    rng = Random(0)
    rng.setstate(episode.rng.getstate())
    plans, stock, memory, account_ids = {}, {}, {}, {}
    for key, actor in episode.accounts.items():
        record = controller._plan_records.get(actor.uuid)
        if record is not None:
            plans[key] = {
                'accumulator': record['accumulator'],
                'active': _execution(controller, actor, record['active']),
                'pending': [_execution(controller, actor, entry) for entry in record['pending']],
            }
        items = actor.inventory.get_all_items()
        stock[key] = [(item.name, item.get_quantity()) for item in items]
        flat = actor.memory_manager.flat_access
        memory[key] = {
            'recent': [_memory(entry) for entry in flat.recent_memories],
            'ranked': [(weight, _memory(entry)) for weight, entry in flat.most_importance_memories],
        }
        account_ids[key] = {
            'actor': str(actor.uuid),
            'stock': [str(item.uuid) for item in items],
            'recent': [entry.snapshot_id for entry in flat.recent_memories],
            'ranked': [entry.snapshot_id for _, entry in flat.most_importance_memories],
        }

    home = episode.locations[HOME]
    assert home.security == episode.graph.G.nodes[home]['security']
    # Materialize the trace and other mutable state before taking another tick.
    return json.loads(json.dumps({
        'tick': episode.tick,
        'finished': episode.finished,
        'clock': [controller._planning_time, episode.economy.elapsed,
                  controller.gametime_manager.logical_now().isoformat()],
        'state': episode.snapshot(),
        'roster': [str(identity) for identity in controller.characters],
        'plans': plans,
        'retry_cooldown': controller._retry_cooldown,
        'stock': stock,
        'memory': memory,
        'rng': [episode.rng.getstate(), rng.gauss(0, 1), rng.random()],
        'queue': [(event.name, handler._enqueue_order[id(event)], event.date.isoformat(), event.trigger_count)
                  for event in handler.events],
        'processed_events': [event.name for event in handler.processed_events],
        'occurrences': list(handler.occurrence_history.items()),
        'statistics': controller.game_statistics,
        'home_security': home.security,
        'plan_receipts': list(controller.plan_request_receipts),
        'trace': episode.trace,
        'ids': {'accounts': account_ids, 'home': str(episode.house.uuid),
                'sites': [(point, str(site.uuid)) for point, site in episode.locations.items()],
                'events': [(event.name, event.snapshot_id) for event in handler.events]},
    }, default=_json_extra))


def assert_canonical_bindings(episode):
    graph, controller = episode.graph, episode.controller
    assert controller.graph_manager is graph
    assert controller._restored_world.buildings[str(episode.house.uuid)] is episode.house
    home = episode.locations[HOME]
    assert episode.house.location is graph.resolve_node(home.uuid, 'location') is home
    anchors = set()
    for key, actor in episode.accounts.items():
        assert graph.resolve_node(actor.uuid, 'character') is actor
        assert graph.characters[actor.name] is actor
        assert actor.home is episode.house
        assert actor.location is actor._movement_anchor
        assert not any(actor.location is site for site in episode.locations.values())
        anchors.add(id(actor.location))
        inventory = graph.G.nodes[actor]['inventory']
        assert inventory is actor.inventory
        view = episode.economy.decision_view(actor.uuid)
        assert view.state['inventory'] is inventory
        assert {row['stack_id']: row['quantity'] for row in view.items} == {
            str(item.uuid): item.get_quantity() for item in inventory.get_all_items()}
        if key in episode.actors:
            assert controller.characters[actor.uuid] is episode.actors[key] is actor
        else:
            assert actor.uuid not in controller.characters
    assert len(anchors) == len(episode.accounts)
    assert episode.accounts['market'].inventory.get_all_items()

    bob = episode.actors['villager_bob']
    notice = controller.event_handler.get_event(NOTICE)
    assert graph.events[NOTICE] is notice and notice in graph.G
    assert notice.participants[0] is bob and notice.location is home
    record = controller._plan_records[bob.uuid]
    queued, = record['pending']
    request = queued['request']
    assert record['actor'] is request.goal.character is request.goal.target is bob
    assert request.actor_uuid == bob.uuid
    newest = bob.recall_recent_memories()[-1]
    assert newest.description == MEMORY
    assert any(entry is newest for _, entry in bob.memory_manager.flat_access.most_importance_memories)


def load_cold(path):
    assert not has_global_graph_manager() and GraphManager._instance is None
    ambient_rng = getstate()
    episode = VillageEconomyEpisode.load_snapshot(path)
    try:
        assert episode.controller.paused
        assert not has_global_graph_manager() and GraphManager._instance is None
        assert getstate() == ambient_rng
    except BaseException:
        episode.close()
        raise
    return episode


def continue_run(episode):
    assert episode.step(), episode.controller.get_recovery_status()
    after_step = observe(episode)
    summary = episode.run()
    return {'next': after_step, 'summary': summary, 'final': observe(episode)}


def live_bindings(episode):
    controller = episode.controller
    references = [controller, episode.graph, episode.graph.G, episode.graph.characters, episode.economy,
                  episode.house, episode.actors, episode.accounts, controller.characters,
                  controller._plan_records, controller.event_handler, controller.gametime_manager]
    references.extend(episode.locations.values())
    for actor in episode.accounts.values():
        references.extend((actor, actor.location, actor.inventory))
        references.extend(actor.inventory.get_all_items())
    for record in controller._plan_records.values():
        references.extend((record, record['active'], record['pending'], *record['pending']))
    references.extend(controller.event_handler.events)
    return references


def registry_members(graph):
    return {kind: {key: id(entity) for key, entity in registry.items()}
            for kind, registry in graph.world_state.type_to_dict_map.items()}


def default_world_state(graph):
    return (
        deepcopy(graph.G.graph),
        {id(node): deepcopy(state) for node, state in graph.G.nodes(data=True)},
        {(id(source), id(target), key): deepcopy(state)
         for source, target, key, state in graph.G.edges(keys=True, data=True)},
        registry_members(graph),
        {id(site): deepcopy(site.to_dict()) for site in graph.locations.values()},
    )


def reject_bad_saves(episode, directory):
    good = directory / 'good.json'
    episode.save_snapshot(good)
    original = good.read_bytes()
    missing = directory / 'missing.json'
    corrupt = directory / 'corrupt.json'
    corrupt.write_bytes(b'{bad json')

    version = directory / 'version.json'
    version.write_text(json.dumps({**json.loads(original), 'schema_version': 2}), encoding='utf-8')
    dangling = directory / 'dangling.json'
    dangling.write_text(json.dumps({**json.loads(original), 'active_actor_ids': ['absent']}), encoding='utf-8')
    late = directory / 'late.json'
    document = json.loads(original)
    document['scenario']['state']['startup_event'] = 'absent'
    late.write_text(json.dumps(document), encoding='utf-8')
    decode_snapshot(late.read_bytes())  # The late case is valid at the detached codec boundary.

    # Exercise an already initialized process default as well as the live episode's isolated world.
    default = get_global_graph_manager()
    assert default is not episode.graph
    assert GraphManager._instance is default
    actions = ActionSystem(graph_manager=default)
    gate = Location('Existing gate', 0, 0, 1, 1, actions, security=3)
    garden = Location('Existing garden', 1, 0, 1, 1, actions)
    garden.add_activity('gardening')
    default.add_location_node(gate)
    default.add_location_node(garden)
    default.add_location_location_edge(gate, garden, proximity=1, connectivity=1, rivalry=0, trade_relations=0)
    default.G.graph['district'] = 'Existing settlement'
    default_graph = default.G
    default_state = default_world_state(default)
    bindings = live_bindings(episode)
    registry = registry_members(episode.graph)
    expected = observe(episode)
    ambient_rng = getstate()
    failures = {}
    for path, error_type, fragment in (
        (missing, FileNotFoundError, 'missing.json'),
        (corrupt, SnapshotFormatError, 'Invalid UTF-8 JSON save'),
        (version, SnapshotVersionError, 'Unsupported snapshot schema version'),
        (dangling, SnapshotFormatError, 'active_actor_ids'),
        (late, SnapshotFormatError, 'startup_event'),
    ):
        try:
            candidate = VillageEconomyEpisode.load_snapshot(path)
        except error_type as error:
            assert type(error) is error_type and fragment in str(error), (path.name, str(error))
            failures[path.name] = [type(error).__name__, fragment]
        else:
            candidate.close()
            raise AssertionError(f'{path.name} unexpectedly loaded')

        assert has_global_graph_manager() and get_global_graph_manager() is default, path.name
        assert GraphManager._instance is default, path.name
        assert default.G is default_graph and default_world_state(default) == default_state, path.name
        assert default.resolve_node(garden.uuid, 'location') is garden
        current = live_bindings(episode)
        assert len(current) == len(bindings), path.name
        assert all(left is right for left, right in zip(current, bindings, strict=True)), path.name
        assert registry_members(episode.graph) == registry, path.name
        assert observe(episode) == expected, path.name
        assert getstate() == ambient_rng, path.name
        assert good.read_bytes() == original and not missing.exists(), path.name

    with closing(VillageEconomyEpisode.load_snapshot(good)) as candidate:
        assert candidate.controller.paused
        assert candidate.graph is not episode.graph
        assert observe(candidate) == expected
    assert observe(episode) == expected
    assert get_global_graph_manager() is GraphManager._instance is default
    assert getstate() == ambient_rng
    return failures


def emit(result):
    print(RESULT + json.dumps({'pid': os.getpid(), **result}, sort_keys=True))


class TestVillageEconomyRestart(FreshPythonTestCase):
    maxDiff = 2600

    def setUp(self):
        self.directory = Path(self.enterContext(TemporaryDirectory()))

    def run_child(self, source: str) -> dict:
        root = Path(os.environ.get('TINY_TEST_ARTIFACT_DIR', REPO_ROOT / '.test-artifacts/subprocess'))
        if not root.is_absolute():
            root = REPO_ROOT / root
        root.mkdir(parents=True, exist_ok=True)
        artifact = Path(mkdtemp(prefix='restart-', dir=root))
        prelude = 'from tests import test_village_economy_restart as restart\n'
        with patch.dict(os.environ, TINY_TEST_ARTIFACT_DIR=str(artifact)):
            result = self.run_python(prelude + textwrap.dedent(source), timeout=25)
        receipt_path, = artifact.glob('child-*/run.json')
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        self.assertEqual((receipt['outcome'], receipt['returncode']), ('EXITED_ZERO', 0), receipt_path)
        lifecycle_path = receipt_path.with_name('events.jsonl')
        phases = [json.loads(line)['phase'] for line in lifecycle_path.read_text(encoding='utf-8').splitlines()]
        self.assertEqual(phases, ['child_ready', 'source_complete', 'atexit_marker'], lifecycle_path)
        records = [line.removeprefix(RESULT) for line in result.stdout.splitlines() if line.startswith(RESULT)]
        self.assertEqual(len(records), 1,
                         f'Expected one result in {receipt_path.parent / "stdout.log"}\n{result.stdout[-3000:]}')
        record = json.loads(records[0])
        self.assertEqual(record['pid'], receipt['pid'])
        return record

    def assert_equivalent(self, left, right):
        self.assertEqual({key: value for key, value in left.items() if key != 'ids'},
                         {key: value for key, value in right.items() if key != 'ids'})

    def test_cold_resume_matches_uninterrupted_episode(self):
        baseline = self.run_child('''
            with restart.closing(restart.VillageEconomyEpisode()) as episode:
                restart.prepare_mid_turn(episode)
                split = restart.observe(episode)
                restart.emit({'split': split, **restart.continue_run(episode)})
        ''')
        path = self.directory / 'village.json'
        writer = self.run_child(f'''
            path = restart.Path({str(path)!r}).resolve()
            with restart.closing(restart.VillageEconomyEpisode()) as episode:
                restart.prepare_mid_turn(episode)
                split = restart.observe(episode)
                episode.save_snapshot(path)
                assert restart.observe(episode) == split
            restart.emit({{'path': str(path), 'split': split}})
        ''')
        self.assertTrue(path.is_file())
        reader = self.run_child(f'''
            path = restart.Path({str(path)!r}).resolve(strict=True)
            with restart.closing(restart.load_cold(path)) as episode:
                restart.assert_canonical_bindings(episode)
                split = restart.observe(episode)
                assert episode.step()
                episode.controller.update_game_state(5)
                assert restart.observe(episode) == split
                assert episode.resume()
                restart.emit({{'path': str(path), 'split': split, **restart.continue_run(episode)}})
        ''')
        self.assertEqual(len({baseline['pid'], writer['pid'], reader['pid']}), 3)
        self.assertEqual(writer['path'], reader['path'])
        self.assert_equivalent(baseline['split'], writer['split'])
        self.assertEqual(reader['split'], writer['split'])
        self.assertEqual(reader['next']['tick'], 6)
        self.assert_equivalent(reader['next'], baseline['next'])
        emma_split = reader['split']['plans']['villager_emma']['active']
        emma_next = reader['next']['plans']['villager_emma']['active']
        self.assertEqual((emma_next['request_id'], emma_next['revision'], emma_next['cursor']),
                         (emma_split['request_id'], 1, 2))
        bob = reader['next']['state']['villager_bob']
        self.assertEqual((bob['meals_consumed'], bob['last_meal_slot'], bob['last_village_purchase_slot']), (1, 6, 5))
        self.assert_equivalent(reader['final'], baseline['final'])
        self.assertEqual(reader['summary'], baseline['summary'])
        split_trace = writer['split']['trace']
        self.assertEqual(reader['summary']['trace'][:len(split_trace)], split_trace)
        self.assertEqual(reader['final']['processed_events'], ['scenario_started', NOTICE])
        self.assertEqual(reader['next']['home_security'], reader['split']['home_security'] + 1)
        self.assertEqual(reader['final']['home_security'], reader['next']['home_security'])
        for name, sequence, date, count in reader['final']['queue']:
            self.assertEqual(count, 1, name)
            self.assertIn([f'{sequence}:{date}', True], reader['final']['occurrences'])
        self.assertEqual(len(reader['final']['occurrences']), 2)
        summary = reader['summary']
        statistics = reader['final']['statistics']
        self.assertEqual((statistics['events_processed'], statistics['events_scenario_started'],
                          statistics['events_general']), (2, 1, 1))
        self.assertEqual(statistics['actions_executed'],
                         sum(entry['outcome'] == 'committed' for entry in summary['trace']))
        self.assertEqual(statistics['actions_failed'], sum(entry['outcome'] == 'failed' for entry in summary['trace']))
        self.assertEqual((summary['ticks'], summary['outcome'], summary['totals']),
                         (120, 'complete', {'credits': 105, 'meals': 7}))
        final = summary['final']
        self.assertEqual((final['employer']['credits'], final['market']['credits'], final['market']['meals']), (90, 10, 4))
        self.assertEqual((final['villager_emma']['work_shifts_completed'],
                          final['villager_emma']['work_wages_received']), (1, 10))
        self.assertEqual(sum(actor['meals_consumed'] for actor in final.values()), 3)
        purchases = [entry['actor'] for entry in summary['trace']
                     if entry.get('action') == 'BuyFood' and entry['outcome'] == 'committed']
        self.assertEqual(purchases, ['villager_bob', 'villager_emma'])

    def test_cold_resume_preserves_blocked_and_finished_boundaries(self):
        baseline = self.run_child('''
            with restart.closing(restart.VillageEconomyEpisode(market_meals=0)) as episode:
                episode.controller._retry_cooldown = restart.BLOCKED_COOLDOWN
                restart.advance_to(episode, 9)
                split = restart.observe(episode)
                restart.emit({'split': split, **restart.continue_run(episode)})
        ''')
        blocked_path = self.directory / 'blocked.json'
        finished_path = self.directory / 'finished.json'
        writer = self.run_child(f'''
            with restart.closing(restart.VillageEconomyEpisode(market_meals=0)) as episode:
                episode.controller._retry_cooldown = restart.BLOCKED_COOLDOWN
                restart.advance_to(episode, 9)
                split = restart.observe(episode)
                episode.save_snapshot({str(blocked_path)!r})
                assert restart.observe(episode) == split
            restart.emit({{'split': split}})
        ''')
        self.assertTrue(blocked_path.is_file())
        reader = self.run_child(f'''
            with restart.closing(restart.load_cold({str(blocked_path)!r})) as episode:
                split = restart.observe(episode)
                assert episode.resume()
                continued = restart.continue_run(episode)
                assert episode.finished
                episode.save_snapshot({str(finished_path)!r})
            restart.emit({{'split': split, **continued}})
        ''')
        self.assertTrue(finished_path.is_file())
        finished = self.run_child(f'''
            with restart.closing(restart.load_cold({str(finished_path)!r})) as episode:
                assert episode.finished and episode.tick == 120
                before = restart.observe(episode)
                assert episode.resume() is False
                assert episode.step()
                assert restart.observe(episode) == before
                restart.emit({{'state': before, 'summary': episode.run()}})
        ''')
        self.assertEqual(len({baseline['pid'], writer['pid'], reader['pid'], finished['pid']}), 4)
        self.assert_equivalent(writer['split'], baseline['split'])
        self.assertEqual(reader['split'], writer['split'])
        bob = reader['split']['plans']['villager_bob']['active']
        self.assertEqual(bob['phase'], 'BLOCKED')
        self.assertTrue(bob['request_id'] and bob['fingerprint'])
        self.assertGreater(bob['blocked_at'], 0)
        self.assertEqual(reader['split']['retry_cooldown'], BLOCKED_COOLDOWN)
        self.assert_equivalent(reader['next'], baseline['next'])
        self.assert_equivalent(reader['final'], baseline['final'])
        self.assertEqual(reader['summary'], baseline['summary'])
        self.assertEqual(finished['summary'], baseline['summary'])
        self.assertEqual(finished['state'], reader['final'])
        summary = finished['summary']
        self.assertEqual((summary['ticks'], summary['outcome'], summary['totals']),
                         (120, 'blocked', {'credits': 105, 'meals': 1}))
        self.assertEqual(summary['actors']['villager_bob'], 'blocked')
        bob_rows = [row for row in summary['trace'] if row['actor'] == 'villager_bob']
        self.assertEqual((bob_rows[-1]['outcome'], bob_rows[-1]['reason']), ('blocked', 'Market has no meals'))
        self.assertFalse(any(row.get('action') == 'BuyFood' for row in summary['trace']))
        self.assertEqual(summary['final']['market']['credits'], 0)

    def test_rejected_cold_loads_leave_running_episode_intact(self):
        result = self.run_child(f'''
            with restart.closing(restart.VillageEconomyEpisode()) as control:
                restart.prepare_mid_turn(control)
                expected_split = restart.observe(control)
                expected = restart.continue_run(control)
            with restart.closing(restart.VillageEconomyEpisode()) as episode:
                restart.prepare_mid_turn(episode)
                split = restart.observe(episode)
                failures = restart.reject_bad_saves(episode, restart.Path({str(self.directory)!r}))
                continued = restart.continue_run(episode)
            restart.emit({{'split': split, 'expected_split': expected_split, 'failures': failures,
                           'continued': continued, 'expected': expected}})
        ''')
        self.assert_equivalent(result['split'], result['expected_split'])
        self.assertEqual(result['failures'], {
            'missing.json': ['FileNotFoundError', 'missing.json'],
            'corrupt.json': ['SnapshotFormatError', 'Invalid UTF-8 JSON save'],
            'version.json': ['SnapshotVersionError', 'Unsupported snapshot schema version'],
            'dangling.json': ['SnapshotFormatError', 'active_actor_ids'],
            'late.json': ['SnapshotFormatError', 'startup_event'],
        })
        continued, expected = result['continued'], result['expected']
        self.assert_equivalent(continued['next'], expected['next'])
        self.assert_equivalent(continued['final'], expected['final'])
        self.assertEqual(continued['summary'], expected['summary'])
