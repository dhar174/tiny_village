"""Phase 7 v1 data, failure boundaries, and pre-v1 checkpoint compatibility."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import tracemalloc
import unittest
from unittest.mock import patch

import tiny_snapshot
from tests.test_runtime_recovery import RecoveryWorld


FIXTURE = Path(__file__).with_name('fixtures') / 'snapshot-v1.json'


class TestSnapshotCodec(unittest.TestCase):
    def test_json_validation_handles_wide_values_and_shared_children(self):
        shared = [1]
        tiny_snapshot._json_data({'left': shared, 'right': shared}, 'root')
        wide = [0] * 100_000
        tracemalloc.start()
        try:
            tiny_snapshot._json_data(wide, 'root')
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak, 2_000_000)
        cyclic = []
        cyclic.append(cyclic)
        with self.assertRaisesRegex(tiny_snapshot.SnapshotFormatError, 'acyclic'):
            tiny_snapshot._json_data(cyclic, 'root')

    def test_v1_roundtrip_as_detached_data(self):
        original = json.loads(FIXTURE.read_text(encoding='utf-8'))
        decoded = tiny_snapshot.decode_snapshot(tiny_snapshot.encode_snapshot(original))
        self.assertEqual(decoded, original)
        self.assertEqual(decoded['active_actor_ids'], ['actor-emma'])
        decoded['actors'][0]['state']['energy'] = 0
        self.assertEqual(original['actors'][0]['state']['energy'], 40)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'nested' / 'slot.json'
            tiny_snapshot.write_snapshot(path, original)
            self.assertEqual(tiny_snapshot.decode_snapshot(path.read_bytes()), original)

    def test_rejects_bad_encoding_and_ambiguous_json(self):
        for source in (b'\xff', '{"format":', '{"clock": 1, "clock": 2}', '{"x": NaN}',
                       '{"x": Infinity}', '{"x": 1e999}', '[]'):
            with self.subTest(source=source), self.assertRaises(tiny_snapshot.SnapshotFormatError):
                tiny_snapshot.decode_snapshot(source)

    def test_unicode_scalars_roundtrip_and_invalid_strings_cannot_replace_a_save(self):
        original = json.loads(FIXTURE.read_text(encoding='utf-8'))
        scalar = '\U0001f600'
        pair = '\ud83d\ude00'
        original['scenario']['config'][scalar] = scalar
        good = tiny_snapshot.encode_snapshot(original)
        self.assertEqual(tiny_snapshot.decode_snapshot(good), original)
        self.assertEqual(tiny_snapshot.decode_snapshot(json.dumps(original)), original)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'slot.json'
            path.write_bytes(good)
            for key, value in ((pair, 'duplicates scalar key'), ('bad-value', pair),
                               ('lone-surrogate', '\ud800')):
                broken = deepcopy(original)
                broken['scenario']['config'][key] = value
                with self.subTest(key=key):
                    with self.assertRaisesRegex(tiny_snapshot.SnapshotFormatError, 'Unicode'):
                        tiny_snapshot.write_snapshot(path, broken)
                    self.assertEqual(path.read_bytes(), good)
            with self.assertRaises(UnicodeEncodeError):
                tiny_snapshot.write_json_atomically(path, {scalar: scalar, pair: pair})
            self.assertEqual(path.read_bytes(), good)
        original['scenario']['config']['escaped-lone-surrogate'] = '\ud800'
        with self.assertRaisesRegex(tiny_snapshot.SnapshotFormatError, 'Unicode'):
            tiny_snapshot.decode_snapshot(json.dumps(original))
        with self.assertRaisesRegex(tiny_snapshot.SnapshotFormatError, 'Unicode'):
            tiny_snapshot.decode_save_document('{"weather":{"current_weather":"\\ud800"}}')

    def test_version_gate_rejects_missing_incompatible_and_boolean_versions(self):
        valid = json.loads(FIXTURE.read_text())
        for version in (None, True, 0, 2, '1'):
            with self.subTest(version=version):
                snapshot = deepcopy(valid)
                if version is None:
                    del snapshot['schema_version']
                else:
                    snapshot['schema_version'] = version
                with self.assertRaises(tiny_snapshot.SnapshotVersionError):
                    tiny_snapshot.validate_snapshot(snapshot)
        valid['format'] = 'not-tiny-village'
        with self.assertRaises(tiny_snapshot.SnapshotFormatError):
            tiny_snapshot.validate_snapshot(valid)

    def test_rejects_missing_sections_bad_records_and_broken_references(self):
        original = json.loads(FIXTURE.read_text())
        cases = (
            (('clock', 'tick'), True),
            (('scenario', 'finished'), 'paused'),
            (('scenario', 'state'), []),
            (('actors', 0, 'location_id'), 'missing'),
            (('actors', 0, 'position'), [1, 'east']),
            (('actors', 0, 'state', 'energy'), object()),
            (('actors', 0, 'inventory'), ['missing']),
            (('actors', 0, 'inventory'), ['ground-tool']),
            (('actors', 0, 'inventory'), []),
            (('actors', 1, 'inventory'), ['owned-meal']),
            (('active_actor_ids',), ['missing']),
            (('actors', 1, 'id'), 'actor-emma'),
            (('world', 'items', 0, 'quantity'), -1),
            (('relationships', 0, 'target_id'), 'missing'),
            (('economy', 'accounts', 0, 'balance_cents'), 9.1),
            (('economy', 'production', 0, 'building_id'), 'missing'),
            (('events', 'pending', 0, 'participant_ids'), ['missing']),
            (('events', 'committed_occurrence_ids'), ['unattempted']),
            (('plans', 0, 'actor_id'), 'missing'),
            (('memory', 0, 'actor_id'), 'missing'),
            (('rng', 'scenario', 'state'), [3, [], None]),
            (('rng', 'scenario', 'state', 1, 0), 2 ** 32),
        )
        for path, value in cases:
            with self.subTest(path=path), self.assertRaises(tiny_snapshot.SnapshotFormatError):
                changed = deepcopy(original)
                node = changed
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
                tiny_snapshot.validate_snapshot(changed)
        del original['memory']
        with self.assertRaises(tiny_snapshot.SnapshotFormatError):
            tiny_snapshot.validate_snapshot(original)


class TestAtomicSave(unittest.TestCase):
    def test_atomic_replacement_uses_distinct_siblings_and_syncs_before_commit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'save.json'
            old = b'previous complete save'
            path.write_bytes(old)
            real_replace = tiny_snapshot.os.replace
            temp_paths = []

            def replace(staged, destination):
                staged = Path(staged)
                self.assertEqual(staged.parent, path.parent)
                self.assertNotEqual(staged, path)
                self.assertEqual(Path(destination), path)
                self.assertEqual(synced.call_count, len(temp_paths) + 1)
                if not temp_paths:
                    self.assertEqual(path.read_bytes(), old)
                self.assertEqual(json.loads(staged.read_bytes()), {'score': len(temp_paths) + 1})
                temp_paths.append(staged)
                real_replace(staged, destination)

            sync = tiny_snapshot.os.fsync
            with patch.object(tiny_snapshot.os, 'fsync', wraps=sync) as synced, \
                    patch.object(tiny_snapshot.os, 'replace', side_effect=replace):
                tiny_snapshot.write_json_atomically(path, {'score': 1})
                self.assertEqual(synced.call_count, 1)
                tiny_snapshot.write_json_atomically(path, {'score': 2})
                self.assertEqual(synced.call_count, 2)
            self.assertEqual(len(set(temp_paths)), 2)
            self.assertEqual(list(path.parent.iterdir()), [path])
            self.assertEqual(json.loads(path.read_bytes()), {'score': 2})

    def test_failures_leave_existing_bytes_and_no_temporary_file(self):
        for failure in ('serialize', 'write', 'fsync', 'replace'):
            for existing in (True, False):
                with self.subTest(failure=failure, existing=existing), tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / 'save.json'
                    if existing:
                        path.write_bytes(b'old save')
                    if failure == 'serialize':
                        with self.assertRaises(ValueError):
                            tiny_snapshot.write_json_atomically(path, {'value': float('nan')})
                    elif failure == 'write':
                        real_temp = tiny_snapshot.NamedTemporaryFile

                        def failed_write(*args, **kwargs):
                            file = real_temp(*args, **kwargs)
                            write = file.write

                            def partial_then_fail(data):
                                write(data[:3])
                                raise OSError('injected write failure')

                            file.write = partial_then_fail
                            return file

                        with patch.object(tiny_snapshot, 'NamedTemporaryFile', side_effect=failed_write):
                            with self.assertRaisesRegex(OSError, 'injected write'):
                                tiny_snapshot.write_json_atomically(path, {'score': 7})
                    else:
                        with patch.object(tiny_snapshot.os, failure, side_effect=OSError('injected I/O failure')):
                            with self.assertRaisesRegex(OSError, 'injected I/O'):
                                tiny_snapshot.write_json_atomically(path, {'score': 7})
                    if existing:
                        self.assertEqual(path.read_bytes(), b'old save')
                    self.assertEqual(list(path.parent.iterdir()), [path] if existing else [])


class TestSnapshotControllerBoundary(RecoveryWorld):
    def test_partial_badge_validation_precedes_writes_and_preserves_progress(self):
        self.run_world("""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from tiny_jobs import JobManager

other = second_actor()
jobs = JobManager()
jobs.assign_character_to_job(actor, 'Gardener')
for villager, count, badges in ((actor, 9, {'first_work'}), (other, 3, {'social_butterfly'})):
    apply_attribute_change(villager, graph, 'work_shifts_completed', lambda _, count=count: count)
    villager.achievements = badges
with TemporaryDirectory() as directory:
    path = Path(directory) / 'slot.json'
    assert controller.save_game_state(str(path))
    saved = json.loads(path.read_text())
    first, second = saved['characters'][str(actor.uuid)], saved['characters'][str(other.uuid)]
    assert first['achievement_ids'] == ['first_work'] and first['work_shifts_completed'] == 9
    assert second['achievement_ids'] == ['social_butterfly'] and second['work_shifts_completed'] == 3
    del second['career']  # Badge-only records are still validated and restored.
    jobs.leave_job(actor)
    for villager, count, badges in ((actor, 1, {'wealthy'}), (other, 2, {'hard_worker'})):
        apply_attribute_change(villager, graph, 'work_shifts_completed', lambda _, count=count: count)
        villager.achievements = badges
    old_job = actor.job
    old_stats = dict(controller.game_statistics)
    def unchanged():
        assert actor.job is graph.G.nodes[actor]['job'] is old_job
        assert graph.G.nodes[actor]['work_shifts_completed'] == actor.work_shifts_completed == 1
        assert graph.G.nodes[other]['work_shifts_completed'] == other.work_shifts_completed == 2
        assert actor.achievements == {'wealthy'} and other.achievements == {'hard_worker'}
        assert controller.game_statistics == old_stats

    for key, invalid_value in (('achievement_ids', None), ('achievement_ids', ['unknown']),
                               ('achievement_ids', ['first_work', 'first_work']),
                               ('achievement_ids', [1]), ('work_shifts_completed', -1),
                               ('work_shifts_completed', True), ('work_shifts_completed', 3.0),
                               ('work_shifts_completed', None)):
        invalid = deepcopy(saved)
        invalid['characters'][str(other.uuid)][key] = invalid_value
        path.write_text(json.dumps(invalid))
        with patch.object(graph, 'update_node_attribute', wraps=graph.update_node_attribute) as writes:
            assert not controller.load_game_state(str(path)), (key, invalid_value)
            writes.assert_not_called()
        unchanged()
    path.write_text(json.dumps(saved))
    update = graph.update_node_attribute
    def fail_second(identifier, field, value):
        if identifier is other and field == 'work_shifts_completed':
            raise OSError('second actor rejected')
        return update(identifier, field, value)
    with patch.object(graph, 'update_node_attribute', side_effect=fail_second):
        assert not controller.load_game_state(str(path))
    unchanged()

    legacy = deepcopy(saved)
    for record in legacy['characters'].values():
        record.pop('achievement_ids')
        record.pop('work_shifts_completed')
    path.write_text(json.dumps(legacy))
    assert controller.load_game_state(str(path))
    assert actor.achievements == {'wealthy'} and other.achievements == {'hard_worker'}
    assert graph.G.nodes[actor]['work_shifts_completed'] == actor.work_shifts_completed == 1
    assert graph.G.nodes[other]['work_shifts_completed'] == other.work_shifts_completed == 2
    path.write_text(json.dumps(saved))
    assert controller.load_game_state(str(path))
    assert actor.achievements == {'wealthy', 'first_work'}
    assert other.achievements == {'hard_worker', 'social_butterfly'}
    assert graph.G.nodes[actor]['work_shifts_completed'] == actor.work_shifts_completed == 9
    assert graph.G.nodes[other]['work_shifts_completed'] == other.work_shifts_completed == 3
    with patch.object(graph, 'update_node_attribute', wraps=graph.update_node_attribute) as writes:
        assert controller.load_game_state(str(path))
        assert not any(call.args[1] == 'work_shifts_completed' for call in writes.call_args_list)
""")

    def test_versioned_rejection_does_not_fall_through_to_legacy_restore(self):
        self.run_world("""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

gain(actor)
original = (controller.global_achievements.copy(), controller.game_statistics.copy(),
            controller.weather_system.copy(), controller.quest_system, dict(graph.G.nodes[actor]))
requests = dict(controller._plan_records)
valid = json.loads(Path('tests/fixtures/snapshot-v1.json').read_text())
with TemporaryDirectory() as directory:
    path = Path(directory) / 'slot.json'
    assert not controller.load_game_state(path) and not path.exists()
    for versioned in (valid, {**valid, 'schema_version': 99}, {'schema_version': 1},
                      {'format': 'tiny-village-snapshot'}):
        path.write_text(json.dumps({**versioned, 'statistics': {'changed': 1},
                                    'weather': {'changed': 1}}), encoding='utf-8')
        assert not controller.load_game_state(path)
        assert original == (controller.global_achievements, controller.game_statistics,
                            controller.weather_system, controller.quest_system, dict(graph.G.nodes[actor]))
        assert original[3] is controller.quest_system
        assert requests == controller._plan_records
        assert controller.characters[actor.uuid] is actor
        assert not controller._runtime_halted()
""")

    def test_legacy_validation_rejects_invalid_consumed_fields_before_updating(self):
        self.run_world("""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from tiny_jobs import JobManager

jobs = JobManager()
actor_id = str(actor.uuid)
with TemporaryDirectory() as directory:
    path = Path(directory) / 'slot.json'
    jobs.assign_character_to_job(actor, 'Gardener')
    assert controller.save_game_state(path)
    staged = json.loads(path.read_bytes())
    assert staged['characters'][actor_id]['career']['role'] == 'Gardener'
    jobs.leave_job(actor)
    gain(actor)
    quests = controller.quest_system
    weather = controller.weather_system
    stats = dict(controller.game_statistics)
    achievements = deepcopy(controller.global_achievements)
    requests = dict(controller._plan_records)
    old_job = actor.job
    staged['statistics']['probe_label'] = {'unknown': True}
    staged['weather']['probe_label'] = 'legacy metadata'
    staged['quest_system']['active_quests'][actor_id] = [
        {'name': 'Gather Resources', 'type': 'collection', 'assigned_time': 0,
         'progress': 0, 'target': 100, 'note': {'unknown': True}}
    ]
    for keys, value in (
        (('weather',), []), (('weather',), {}), (('weather', 'last_change'), []),
        (('weather', 'temperature'), False), (('weather', 'current_weather'), {}),
        (('weather', 'current_weather'), chr(0xD800)),
        (('statistics', 'events_processed'), []), (('statistics', 'actions_executed'), True),
        (('achievements',), []), (('achievements', 'village_milestones'), False),
        (('quest_system',), {}), (('quest_system', 'active_quests'), []),
        (('quest_system', 'active_quests', actor_id), [False]),
        (('quest_system', 'active_quests', actor_id, 0, 'progress'), 'almost'),
        (('quest_system', 'completed_quests', actor_id), False),
        (('quest_system', 'quest_templates'), []),
        (('quest_system', 'quest_templates', 0, 'description'), []),
        (('characters', actor_id), None),
    ):
        invalid = deepcopy(staged)
        node = invalid
        for key in keys[:-1]:
            node = node[key]
        node[keys[-1]] = value
        path.write_text(json.dumps(invalid))
        assert not controller.load_game_state(path), keys
        assert actor.job is old_job and graph.G.nodes[actor]['job'] is old_job
        assert controller.game_statistics == stats and controller.global_achievements == achievements
        assert controller.quest_system is quests and controller.weather_system is weather
        assert controller._plan_records == requests
        assert not controller._runtime_halted()
    path.write_text(json.dumps(staged))
    assert controller.load_game_state(path)
    assert actor.job.get_job_name() == 'Gardener'
    assert controller.game_statistics['probe_label'] == {'unknown': True}
    assert controller.weather_system['probe_label'] == 'legacy metadata'
    assert controller.quest_system['active_quests'][actor.uuid][0]['note'] == {'unknown': True}
""")

    def test_checkpoint_overwrite_preserves_old_history_until_commit(self):
        self.run_world("""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

manager = controller.checkpoint_manager
with TemporaryDirectory() as directory:
    manager.checkpoint_dir = directory
    manager.max_checkpoints = 2
    assert manager.create_checkpoint('old.json')
    assert manager.create_checkpoint('replace.json')
    path = Path(directory) / 'replace.json'
    previous = path.read_bytes()
    history = list(manager.checkpoint_history)
    timestamp = manager.last_checkpoint_time
    controller.game_statistics['probe'] = 8
    for point in ('tiny_snapshot.os.fsync', 'tiny_snapshot.os.replace'):
        with patch(point, side_effect=OSError('injected')):
            assert not manager.create_checkpoint('replace.json')
        assert path.read_bytes() == previous
        assert manager.checkpoint_history == history
        assert manager.last_checkpoint_time == timestamp
        assert sorted(p.name for p in Path(directory).iterdir()) == ['old.json', 'replace.json']
    assert manager.create_checkpoint('replace.json')
    assert len(manager.checkpoint_history) == 2
    assert manager.checkpoint_history[0] is history[0]
    assert manager.checkpoint_history[1] is not history[1]
    assert json.loads(path.read_bytes())['statistics']['probe'] == 8
    assert manager.create_checkpoint('new.json')
    assert sorted(p.name for p in Path(directory).iterdir()) == ['new.json', 'replace.json']
""")
