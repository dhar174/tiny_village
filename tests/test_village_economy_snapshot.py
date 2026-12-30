from contextlib import closing
from datetime import timedelta
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from tiny_economic_simulation import VILLAGE_START
from tiny_event_handler import Event
from tiny_items import ItemObject
from tiny_actor_goals import _capture_scheduler_key
from village_economy_snapshot import VillageClock
from tiny_event_snapshot import capture_events
from tiny_memories import Memory
from tiny_snapshot import SnapshotFormatError
from village_economy_scenario import HOME, VillageEconomyEpisode


class TestVillageEconomySnapshot(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / 'village.json'

    def episode(self, **inputs):
        return self.enterContext(closing(VillageEconomyEpisode(**inputs)))

    def load(self):
        return self.enterContext(closing(VillageEconomyEpisode.load_snapshot(self.path)))

    def test_active_and_pending_plans_resume_after_fractional_interval(self):
        episode = self.episode()
        for _ in range(5):
            self.assertTrue(episode.step())
        bob = episode.actors['villager_bob']
        emma = episode.actors['villager_emma']
        controller = episode.controller
        active = controller._plan_records[emma.uuid]['active']
        self.assertEqual(active['phase'], 'RUNNING')
        self.assertGreater(active['cursor'], 0)
        request = episode._request(bob, episode.objective('villager_bob', episode.turn_state['villager_bob']))
        self.assertTrue(controller.queue_plan_request(request))
        controller.update_game_state(.25)
        episode.economy.advance(episode.economy.elapsed + .5)
        episode.save_snapshot(self.path)
        restored = self.load()
        candidate = restored.controller
        saved = candidate._plan_records[emma.uuid]['active']
        self.assertEqual((saved['request'].request_id, saved['cursor'], saved['revision']),
                         (active['request'].request_id, active['cursor'], active['revision']))
        self.assertEqual(candidate._plan_records[bob.uuid]['pending'][0]['request'].request_id, request.request_id)
        self.assertEqual(candidate.get_plan_execution_state(emma.uuid)['accumulator'], .25)
        self.assertEqual(candidate._planning_time, 5.25)
        self.assertEqual(restored.economy.elapsed, 5.75)
        self.assertTrue(candidate.paused)
        candidate.update_game_state(5)
        self.assertTrue(restored.step())
        self.assertEqual(restored.tick, 5)
        self.assertEqual(candidate._planning_time, 5.25)
        self.assertEqual(restored.turn_state, episode.turn_state)
        self.assertIs(restored.actors['villager_emma'].home, restored.house)
        self.assertIs(restored.house.location, restored.locations[HOME])
        self.assertIsNot(restored.actors['villager_emma'].location, restored.house.location)
        self.assertTrue(restored.resume())
        self.assertTrue(restored.step())
        self.assertTrue(episode.step())
        moved = restored.actors['villager_emma']
        self.assertEqual(moved.get_coordinates_location(), restored.graph.G.nodes[moved]['coordinates_location'])
        self.assertIsNotNone(episode.house.get_resource_levels())
        self.assertEqual(restored.house.get_resource_levels(), episode.house.get_resource_levels())
        self.assertEqual(restored.run(), episode.run())
        self.assertEqual(restored.event.trigger_count, 1)

    def test_event_order_pending_cascade_and_rejected_receipts(self):
        episode = self.episode()
        controller = episode.controller
        actions = controller.action_system
        token = ItemObject('Bell', 'Notice for the meeting', 1, 1, 1, item_type='misc',
                           coordinates_location=HOME, action_system=actions)
        episode.graph.add_object_node(token, registry_key=token.uuid)
        episode.graph.add_location_item_edge(episode.locations[HOME], token, 1, 1)
        parent = Event('Parent', VILLAGE_START, 'general', 1, 0, action_system=actions,
                       location=episode.locations[HOME], required_items=(token,),
                       participants=[episode.actors['villager_bob']],
                       recurrence_pattern={'type': 'daily', 'interval': 1},
                       cascading_events=[{'name': 'Child', 'delay': .25}])
        failed = Event('Rejected', VILLAGE_START, 'general', 5, 0, action_system=actions,
                       effects=[{'type': 'attribute_change', 'targets': ['absent'],
                                 'attribute': 'energy', 'change_value': 1}])
        controller.events.extend([parent, failed])
        controller.update_game_state(0)
        handler = controller.event_handler
        self.assertEqual(parent.trigger_count, 1)
        self.assertEqual(failed.trigger_count, 0)
        self.assertEqual(list(handler.occurrence_history.values()), [True, False, True])
        self.assertEqual([event.name for _, event in handler.cascading_event_queue], ['Child'])
        for label in ('First tie', 'Second tie'):
            controller.events.append(Event(label, VILLAGE_START + timedelta(minutes=15),
                                           'general', '1', 0, action_system=actions, coordinates_location=(.5, 0),
                                           participants=[episode.actors['villager_bob']] * 2))
        parent_edge = dict(episode.graph.G[episode.actors['villager_bob']][parent]['character_event'])
        site_edge = dict(episode.graph.G[episode.locations[HOME]][parent]['location_event'])
        parent.participants = [episode.actors['villager_casey']]
        episode.save_snapshot(self.path)
        restored = self.load()
        restored_handler = restored.controller.event_handler
        self.assertEqual(restored_handler.occurrence_history, handler.occurrence_history)
        restored_parent = restored_handler.get_event('Parent')
        self.assertIs(restored_parent.location, restored.locations[HOME])
        restored_token, = restored_parent.required_items
        self.assertIs(restored.graph.resolve_node(token.uuid, 'object'), restored_token)
        self.assertIsNot(restored_token, token)
        self.assertIs(restored_parent.participants[0], restored.actors['villager_casey'])
        self.assertEqual(restored.graph.G[restored.actors['villager_bob']][restored_parent]['character_event'], parent_edge)
        self.assertEqual(restored.graph.G[restored.locations[HOME]][restored_parent]['location_event'], site_edge)
        self.assertFalse(restored.graph.G.has_edge(restored.actors['villager_casey'], restored_parent))
        self.assertEqual(restored_parent.cascading_events, parent.cascading_events)
        self.assertTrue(restored.resume())
        for _ in range(3):
            self.assertTrue(restored.step())
            self.assertTrue(episode.step())
        self.assertEqual([event.name for event in restored_handler.processed_events],
                         [event.name for event in handler.processed_events])
        self.assertEqual(restored_handler.occurrence_history, handler.occurrence_history)
        self.assertEqual(restored_parent.trigger_count, 1)
        self.assertEqual(restored_handler.get_event('Rejected').trigger_count, 0)
        self.assertFalse(restored_handler.cascading_event_queue)
        original = self.path.read_bytes()
        self.assertTrue(handler.remove_event(parent.name))
        controller.events.append(parent)
        with self.assertRaisesRegex(SnapshotFormatError, 'unforwarded event'):
            episode.save_snapshot(self.path)
        self.assertEqual(self.path.read_bytes(), original)

    def test_archived_event_does_not_replace_newer_event_name_binding(self):
        episode = self.episode()
        handler = episode.controller.event_handler
        old = Event('Shared', VILLAGE_START, 'general', 1, 0, action_system=episode.controller.action_system)
        episode.controller.events.append(old)
        episode.controller.update_game_state(0)
        self.assertTrue(handler.remove_event('Shared'))
        current = Event('Shared', VILLAGE_START + timedelta(minutes=5), 'general', 2, 0,
                        action_system=episode.controller.action_system)
        handler.add_event(current)
        episode.save_snapshot(self.path)
        restored = self.load()
        found = restored.graph.events['Shared']
        self.assertEqual(found.snapshot_id, current.snapshot_id)
        self.assertEqual(restored.controller.event_handler.get_event('Shared').snapshot_id, current.snapshot_id)

    def test_memory_rank_recall_and_rng_round_trip(self):
        episode = self.episode()
        bob = episode.actors['villager_bob']
        old = Memory('Worked with neighbors', VILLAGE_START, 10)
        old.emotional_impact = 5
        bob.memory_manager.add_memory(old)
        for index in range(53):
            memory = Memory(f'Observed the market {index}', VILLAGE_START, 2)
            memory.emotional_impact = -1
            bob.memory_manager.add_memory(memory)
        bob.create_memory('Shared good food', VILLAGE_START, 4)
        bob.recall_recent_memories()[-1].last_access_time += timedelta(seconds=5)
        self.assertNotIn(old, bob.recall_recent_memories())
        episode.rng.gauss(0, 1)  # Save a populated Gaussian cache.
        global_state = random.getstate()
        episode.save_snapshot(self.path)
        restored = self.load()
        self.assertEqual(random.getstate(), global_state)
        candidate = restored.actors['villager_bob']
        self.assertEqual([vars(record) for record in candidate.recall_recent_memories()],
                         [vars(record) for record in bob.recall_recent_memories()])
        self.assertEqual(candidate.make_decision_based_on_memories(), bob.make_decision_based_on_memories())
        flat = candidate.memory_manager.flat_access
        self.assertEqual(flat.most_importance_memories[-1][1].snapshot_id, old.snapshot_id)
        self.assertIs(flat.most_importance_memories[-2][1], flat.recent_memories[-1])
        self.assertEqual(restored.rng.gauss(0, 1), episode.rng.gauss(0, 1))
        self.assertEqual(restored.rng.random(), episode.rng.random())
        self.assertEqual(restored.controller.gametime_manager.logical_now(), VILLAGE_START)
        self.assertTrue(restored.resume())
        self.assertTrue(restored.step())
        restored.save_snapshot(self.path)
        recaptured = json.loads(self.path.read_bytes())['memory']
        self.assertEqual(next(row['tick'] for row in recaptured if row['id'] == old.snapshot_id), 0)

    def test_blocked_episode_and_finished_save_keep_their_boundaries(self):
        episode = self.episode(market_meals=0)
        for _ in range(9):
            self.assertTrue(episode.step())
        episode.save_snapshot(self.path)
        restored = self.load()
        bob_id = restored.actors['villager_bob'].uuid
        active = restored.controller._plan_records[bob_id]['active']
        self.assertEqual(active['phase'], 'BLOCKED')
        self.assertEqual(active['fingerprint'], episode.controller._plan_records[bob_id]['active']['fingerprint'])
        self.assertTrue(restored.resume())
        expected = episode.run()
        self.assertEqual(restored.run(), expected)
        restored.save_snapshot(self.path)
        finished = self.load()
        self.assertTrue(finished.finished)
        self.assertFalse(finished.resume())
        self.assertTrue(finished.step())
        self.assertEqual(finished.run(), expected)

    def test_invalid_load_and_failed_atomic_write_keep_the_current_episode(self):
        episode = self.episode()
        self.assertTrue(episode.step())
        episode.save_snapshot(self.path)
        original = self.path.read_bytes()
        with patch('tiny_snapshot.os.replace', side_effect=OSError('write failed')):
            with self.assertRaisesRegex(OSError, 'write failed'):
                episode.save_snapshot(self.path)
        self.assertEqual(self.path.read_bytes(), original)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])
        with self.assertRaises(FileNotFoundError):
            episode.load_snapshot(self.path.with_name('missing.json'))
        unsupported = Event('Invalid descriptor', VILLAGE_START, 'general', 1, 0,
                            action_system=episode.controller.action_system, effects=[{}])
        episode.controller.events.append(unsupported)
        with self.assertRaisesRegex(SnapshotFormatError, 'effects'):
            episode.save_snapshot(self.path)
        self.assertEqual(self.path.read_bytes(), original)
        episode.controller.events.remove(unsupported)
        graph, actors, plans = episode.graph, episode.actors, episode.controller._plan_records
        state, time, rng = episode.snapshot(), episode.controller._planning_time, episode.rng.getstate()
        for member, bad in (('schema_version', 2), ('active_actor_ids', ['absent'])):
            document = json.loads(original)
            document[member] = bad
            self.path.write_text(json.dumps(document), encoding='utf-8')
            with self.assertRaises(SnapshotFormatError):
                episode.load_snapshot(self.path)
        self.path.write_bytes(b'{bad json')
        with self.assertRaises(SnapshotFormatError):
            episode.load_snapshot(self.path)
        document = json.loads(original)
        document['scenario']['state']['startup_event'] = 'absent'
        self.path.write_text(json.dumps(document), encoding='utf-8')
        with self.assertRaisesRegex(SnapshotFormatError, 'startup_event'):
            episode.load_snapshot(self.path)
        self.assertIs(episode.graph, graph)
        self.assertIs(episode.actors, actors)
        self.assertIs(episode.controller._plan_records, plans)
        self.assertEqual((episode.snapshot(), episode.controller._planning_time, episode.rng.getstate()),
                         (state, time, rng))

    def test_inconsistent_clock_event_and_plan_records_are_rejected_before_activation(self):
        episode = self.episode()
        for _ in range(5):
            self.assertTrue(episode.step())
        bob = episode.actors['villager_bob']
        objective = episode.objective('villager_bob', episode.turn_state['villager_bob'])
        self.assertTrue(episode.controller.queue_plan_request(episode._request(bob, objective)))
        episode.save_snapshot(self.path)
        original = self.path.read_bytes()
        for fault in ('clock', 'event', 'forwarded_event', 'plan', 'extras', 'pending_goal', 'objective'):
            with self.subTest(fault=fault):
                document = json.loads(original)
                if fault == 'clock':
                    document['clock']['tick'] = 120
                    document['scenario']['finished'] = True
                    expected = 'clock.elapsed_seconds'
                elif fault == 'event':
                    events = document['events']
                    events['pending'][0]['state']['last_attempted'] = None
                    events['attempted_occurrence_ids'].clear()
                    events['committed_occurrence_ids'].clear()
                    expected = 'trigger count'
                elif fault == 'forwarded_event':
                    events = document['events']
                    events['pending'][0]['state'].update(queue='controller', sequence=None, last_attempted=None)
                    expected = 'unforwarded event'
                elif fault == 'plan':
                    document['plans'][0]['state']['active']['source'] = 'sequence'
                    expected = 'village scenario request'
                elif fault in {'pending_goal', 'extras'}:
                    plan = next(row['state'] for row in document['plans'] if row['actor_id'] == str(bob.uuid))
                    request = plan['pending'][0]['request']
                    if fault == 'extras':
                        request.update(actions=[], extra_actions=['rest'])
                        expected = 'typed village action'
                    else:
                        conditions = request['goal']['conditions'][0]['conditions']
                        conditions.append(conditions[0])
                        expected = 'one supported village completion condition'
                else:
                    document['scenario']['state']['objectives'].pop('villager_emma')
                    expected = 'matching objective'
                self.path.write_text(json.dumps(document), encoding='utf-8')
                with self.assertRaisesRegex(SnapshotFormatError, expected):
                    episode.load_snapshot(self.path)

    def test_review_regressions_for_clock_weather_and_scheduler_keys(self):
        episode = self.episode()
        episode.controller.weather_system['current_weather'] = 'rainy'
        for weather in ('clear', 'rainy'):
            event = Event(weather, VILLAGE_START, 'general', 1, 0,
                          action_system=episode.controller.action_system,
                          preconditions=[{'type': 'weather_check', 'weather': weather}])
            episode.controller.events.append(event)
        episode.save_snapshot(self.path)
        restored = self.load()
        self.assertEqual(restored.controller.weather_system['current_weather'], 'rainy')
        restored.controller.paused = False
        restored.controller.update_game_state(0)
        self.assertEqual(restored.controller.event_handler.get_event('clear').trigger_count, 0)
        self.assertEqual(restored.controller.event_handler.get_event('rainy').trigger_count, 1)
        self.assertTrue(restored.step())
        self.assertTrue(episode.step())
        self.assertEqual(restored.snapshot(), episode.snapshot())
        clock = restored.controller.gametime_manager
        self.assertEqual(clock.to_dict()['calendar']['game_time'], (VILLAGE_START + timedelta(minutes=5)).isoformat())
        self.assertEqual(clock.to_dict()['scheduled_behaviors'], [])
        for value in ({'bad': 1}, ['bad']):
            with self.assertRaisesRegex(SnapshotFormatError, 'scheduler key'):
                _capture_scheduler_key(value, 'key')
        episode.controller.event_handler.occurrence_history = None
        with self.assertRaisesRegex(SnapshotFormatError, 'occurrence_history'):
            capture_events(episode.controller, {}, set())

    def test_cascade_validation_is_symmetric_and_preserves_omitted_fields(self):
        episode = self.episode()
        event = Event('Future', VILLAGE_START + timedelta(minutes=10), 'general', 2, 0,
                      action_system=episode.controller.action_system,
                      cascading_events=[{'delay': .25}])
        episode.controller.events.append(event)
        episode.save_snapshot(self.path)
        original = self.path.read_bytes()
        restored = self.load()
        saved_event = next(e for e in restored.controller.events if e.name == 'Future')
        self.assertEqual(saved_event.cascading_events, [{'delay': .25}])
        bad_cases = ({'unexpected': 1}, {'cascading_events': []}, {'name': ''}, {'type': 2},
                     {'importance': True}, {'impact': 'bad'}, {'delay': -1}, {'delay': 100_000_000},
                     {'coordinates_location': [1]}, {'max_participants': -1})
        for bad in bad_cases:
            with self.subTest(bad=bad):
                event.cascading_events = [bad]
                with self.assertRaises(SnapshotFormatError):
                    episode.save_snapshot(self.path)
                self.assertEqual(self.path.read_bytes(), original)
                document = json.loads(original)
                row = next(row for row in document['events']['pending'] if row['state']['name'] == 'Future')
                row['state']['cascades'] = [bad]
                self.path.write_text(json.dumps(document), encoding='utf-8')
                with self.assertRaises(SnapshotFormatError):
                    episode.load_snapshot(self.path)
                self.path.write_bytes(original)

    def test_inactive_objective_target_is_validated(self):
        episode = self.episode()
        for _ in range(5):
            self.assertTrue(episode.step())
        episode.save_snapshot(self.path)
        document = json.loads(self.path.read_bytes())
        document['scenario']['state']['objectives']['villager_casey'] = {
            'name': 'Rest', 'reason': 'Recovery', 'attribute': 'energy', 'operator': 'ge', 'target': 'bad'}
        self.path.write_text(json.dumps(document), encoding='utf-8')
        with self.assertRaisesRegex(SnapshotFormatError, 'target'):
            episode.load_snapshot(self.path)
