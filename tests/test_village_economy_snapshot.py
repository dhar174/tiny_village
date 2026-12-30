from contextlib import closing
from datetime import timedelta
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from actions import BuyFoodAction, WorkAction
from tiny_economic_simulation import VILLAGE_START
from tiny_event_handler import Event
from tiny_items import ItemObject
from tiny_actor_goals import _capture_scheduler_key, _restore_scheduler_key, _village_action, pack_data, unpack_data
from village_economy_snapshot import (
    MAX_PORTABLE_ACTIONS, MAX_PORTABLE_ACTIONS_PER_ENTRY, MAX_PORTABLE_PENDING_REQUESTS,
    MAX_PORTABLE_SNAPSHOT_BYTES, VillageClock,
)
from tiny_event_snapshot import capture_events
from tiny_memories import Memory
from tiny_snapshot import SnapshotFormatError
from village_economy_scenario import HOME, Objective, VillageEconomyEpisode


class TestVillageEconomySnapshot(TestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.path = Path(directory) / 'village.json'

    def episode(self, **inputs):
        return self.enterContext(closing(VillageEconomyEpisode(**inputs)))

    def load(self):
        return self.enterContext(closing(VillageEconomyEpisode.load_snapshot(self.path)))

    def test_house_activity_list_remains_shared_with_the_graph(self):
        episode = self.episode()
        site = episode.locations[HOME]
        site.activities_available.append('community meeting')
        episode.save_snapshot(self.path)
        restored = self.load()
        site = restored.locations[HOME]
        graph_activities = restored.graph.G.nodes[site]['activities_available']
        self.assertIs(site.activities_available, graph_activities)
        self.assertIn('community meeting', graph_activities)

    def test_invalid_memory_does_not_replace_a_good_save(self):
        episode = self.episode()
        episode.save_snapshot(self.path)
        original = self.path.read_bytes()
        memory = Memory('Worked', VILLAGE_START, 10)
        memory.emotional_impact = 'invalid'
        episode.actors['villager_bob'].memory_manager.add_memory(memory)
        with self.assertRaisesRegex(SnapshotFormatError, 'emotional_impact'):
            episode.save_snapshot(self.path)
        self.assertEqual(self.path.read_bytes(), original)
        memory.emotional_impact = 1
        episode.actors['villager_bob'].memory_manager.flat_access.add_common_memory('work', memory)
        with self.assertRaisesRegex(SnapshotFormatError, 'common_memories'):
            episode.save_snapshot(self.path)
        self.assertEqual(self.path.read_bytes(), original)

    def test_unloadable_event_state_does_not_replace_a_good_save(self):
        episode = self.episode()
        episode.save_snapshot(self.path)
        original = self.path.read_bytes()
        history = episode.controller.event_handler.occurrence_history
        history.clear()
        with self.assertRaisesRegex(SnapshotFormatError, 'receipt'):
            episode.save_snapshot(self.path)
        self.assertEqual(self.path.read_bytes(), original)

    def test_malformed_live_event_and_move_leave_a_good_save_intact(self):
        episode = self.episode()
        episode.save_snapshot(self.path)
        original = self.path.read_bytes()
        episode.controller.event_handler.active_events.append(object())
        with self.assertRaisesRegex(SnapshotFormatError, 'native declarative Event'):
            episode.save_snapshot(self.path)
        self.assertEqual(self.path.read_bytes(), original)
        episode.controller.event_handler.active_events.pop()

        bob = episode.actors['villager_bob']
        objective = Objective('Travel', 'Go to market', 'coordinates_location', (4, 1), 'eq')
        request = episode._request(bob, objective)
        self.assertTrue(episode.controller.queue_plan_request(request))
        request.extra_actions[0].preconditions = []
        with self.assertRaisesRegex(SnapshotFormatError, 'malformed village move'):
            episode.save_snapshot(self.path)
        self.assertEqual(self.path.read_bytes(), original)

    def test_plan_limits_reject_expansion_before_action_construction(self):
        episode = self.episode()
        bob = episode.actors['villager_bob']
        objective = Objective('Travel', 'Go to market', 'coordinates_location', (4, 1), 'eq')
        self.assertTrue(episode.controller.queue_plan_request(episode._request(bob, objective)))
        episode.save_snapshot(self.path)
        original = json.loads(self.path.read_bytes())
        bob_id = str(bob.uuid)
        for fault in ('queue', 'list', 'total'):
            with self.subTest(fault=fault):
                document = json.loads(json.dumps(original))
                plan = next(row['state'] for row in document['plans'] if row['actor_id'] == bob_id)
                entry = plan['pending'][0]
                if fault == 'queue':
                    plan['pending'] = [entry] * (MAX_PORTABLE_PENDING_REQUESTS + 1)
                    expected = 'request queue'
                elif fault == 'list':
                    entry['request']['extra_actions'] = [{}] * (MAX_PORTABLE_ACTIONS_PER_ENTRY + 1)
                    expected = 'action list'
                else:
                    entry['request']['extra_actions'] = [{}] * MAX_PORTABLE_ACTIONS_PER_ENTRY
                    plan['pending'] = [entry] * (MAX_PORTABLE_ACTIONS // MAX_PORTABLE_ACTIONS_PER_ENTRY + 1)
                    expected = 'action records'
                self.path.write_text(json.dumps(document), encoding='utf-8')
                with patch('tiny_actor_goals._village_action', side_effect=AssertionError('constructed action')):
                    with self.assertRaisesRegex(SnapshotFormatError, expected):
                        VillageEconomyEpisode.load_snapshot(self.path)

    def test_objective_bounds_and_live_coordinate_type_are_preserved(self):
        episode = self.episode()
        bob = episode.actors['villager_bob']
        objective = Objective('Travel', 'Go to market', 'coordinates_location', (4, 1), 'eq')
        request = episode._request(bob, objective)
        self.assertTrue(episode.controller.queue_plan_request(request))
        episode.save_snapshot(self.path)
        original = self.path.read_bytes()
        for fault in ('inactive_objective', 'pending_goal'):
            document = json.loads(original)
            if fault == 'inactive_objective':
                document['scenario']['state']['objectives']['villager_bob'] = {
                    'name': 'Travel', 'reason': 'Outside the map', 'attribute': 'coordinates_location',
                    'target': [10**100, 1], 'operator': 'eq',
                }
            else:
                plan = next(row['state'] for row in document['plans'] if row['actor_id'] == str(bob.uuid))
                plan['pending'][0]['request']['goal']['conditions'][0]['conditions'][0]['value'] = [10**100, 1]
            self.path.write_text(json.dumps(document), encoding='utf-8')
            with self.subTest(fault=fault), self.assertRaisesRegex(SnapshotFormatError, 'outside the village'):
                VillageEconomyEpisode.load_snapshot(self.path)
        self.path.write_bytes(original)
        next(request.goal.iter_completion_conditions()).satisfy_value = [4, 1]
        with self.assertRaisesRegex(SnapshotFormatError, 'require a tuple'):
            episode.save_snapshot(self.path)
        self.assertEqual(self.path.read_bytes(), original)

    def test_event_conditions_and_effects_are_validated_on_save_and_load(self):
        episode = self.episode()
        event = Event('Future', VILLAGE_START + timedelta(minutes=10), 'general', 1, 0,
                      action_system=episode.controller.action_system)
        episode.controller.events.append(event)
        episode.save_snapshot(self.path)
        original = self.path.read_bytes()
        bad_cases = (
            ('preconditions', [{'type': 'location_check'}], 'location'),
            ('preconditions', [{'type': 'attribute_check', 'target': 'participants',
                                'attribute': 'energy', 'threshold': []}], 'threshold'),
            ('effects', [{'type': 'attribute_change', 'targets': ['participants'],
                          'attribute': '_private', 'change_value': 1}], 'public effect'),
            ('effects', [{'type': 'attribute_change', 'targets': ['participants'],
                          'attribute': 'energy', 'change_value': True}], 'non-boolean'),
        )
        for field, value, expected in bad_cases:
            with self.subTest(field=field, value=value):
                setattr(event, field, value)
                with self.assertRaisesRegex(SnapshotFormatError, expected):
                    episode.save_snapshot(self.path)
                self.assertEqual(self.path.read_bytes(), original)
                setattr(event, field, [])
                document = json.loads(original)
                row = next(row for row in document['events']['pending'] if row['id'] == event.snapshot_id)
                row['state'][field] = value
                self.path.write_text(json.dumps(document), encoding='utf-8')
                with self.assertRaisesRegex(SnapshotFormatError, expected):
                    VillageEconomyEpisode.load_snapshot(self.path)
                self.path.write_bytes(original)

    def test_portable_loader_rejects_nonregular_and_oversized_files(self):
        if hasattr(os, 'mkfifo') and hasattr(os, 'O_NONBLOCK'):
            fifo = self.path.with_name('pending.fifo')
            os.mkfifo(fifo)
            with self.assertRaisesRegex(SnapshotFormatError, 'regular file'):
                VillageEconomyEpisode.load_snapshot(fifo)
        with patch('village_economy_snapshot.os.close', wraps=os.close) as close:
            with self.assertRaisesRegex(SnapshotFormatError, 'regular file'):
                VillageEconomyEpisode.load_snapshot(self.path.parent)
            self.assertEqual(close.call_count, 1)
        self.path.write_bytes(b'{}')
        with (patch('village_economy_snapshot.os.fdopen', side_effect=OSError('open failed')),
              patch('village_economy_snapshot.os.close', wraps=os.close) as close):
            with self.assertRaisesRegex(OSError, 'open failed'):
                VillageEconomyEpisode.load_snapshot(self.path)
            self.assertEqual(close.call_count, 1)
        with self.path.open('wb') as file:
            file.truncate(MAX_PORTABLE_SNAPSHOT_BYTES + 1)
        with self.assertRaisesRegex(SnapshotFormatError, 'file size'):
            VillageEconomyEpisode.load_snapshot(self.path)

    def test_scheduler_keys_and_plain_data_reject_excessive_nesting(self):
        key = None
        plain = None
        for _ in range(1000):
            key = {'tuple': [key]}
            plain = [plain]
        with self.assertRaisesRegex(SnapshotFormatError, 'deeply nested'):
            _restore_scheduler_key(key, 'key')
        for convert in (pack_data, unpack_data):
            with self.assertRaisesRegex(SnapshotFormatError, 'deeply nested'):
                convert(plain, 'data')
        with self.assertRaisesRegex(SnapshotFormatError, 'duplicate'):
            _restore_scheduler_key({'set': [1, True]}, 'key')

    def test_blocked_fingerprint_must_have_the_scheduler_shape(self):
        episode = self.episode(market_meals=0)
        for _ in range(9):
            self.assertTrue(episode.step())
        episode.save_snapshot(self.path)
        document = json.loads(self.path.read_bytes())
        bob = str(episode.actors['villager_bob'].uuid)
        record = next(row for row in document['plans'] if row['actor_id'] == bob)
        for fingerprint in ({'tuple': []}, {'tuple': [None] * 6}):
            record['state']['active']['fingerprint'] = fingerprint
            self.path.write_text(json.dumps(document), encoding='utf-8')
            with self.assertRaisesRegex(SnapshotFormatError, 'blocked execution'):
                VillageEconomyEpisode.load_snapshot(self.path)

    def test_recovery_accounting_survives_restore(self):
        episode = self.episode()
        for _ in range(5):
            self.assertTrue(episode.step())
        emma = episode.actors['villager_emma']
        active = episode.controller._plan_records[emma.uuid]['active']
        self.assertEqual(active['phase'], 'RUNNING')
        active['recovery_incident'] = 'source-session-incident'
        episode.save_snapshot(self.path)
        restored = self.load()
        self.assertTrue(restored.resume())
        self.assertTrue(restored.step())
        self.assertTrue(episode.step())
        self.assertEqual(restored.controller.game_statistics['errors_recovered'], 1)
        self.assertEqual(restored.controller.game_statistics['errors_recovered'],
                         episode.controller.game_statistics['errors_recovered'])
        self.assertTrue(restored.step())
        self.assertEqual(restored.controller.game_statistics['errors_recovered'], 1)

    def test_village_action_factory_validates_bound_prices_and_slots(self):
        episode = self.episode()
        graph = episode.graph
        worker = episode.actors['villager_emma']
        market = episode.accounts['market']
        item = market.inventory.get_all_items()[0]
        buyer = episode.actors['villager_bob']
        action = BuyFoodAction.for_village_binding(item.uuid, buyer.uuid, market.uuid, 5, 0, graph)
        self.assertIs(type(action.unit_price), float)
        self.assertIs(type(action.preconditions[0].satisfy_value), float)
        self.assertEqual(action.purchase_slot, 0)
        for price in (True, 0, -1, float('nan'), float('inf')):
            with self.subTest(price=price), self.assertRaises(ValueError):
                BuyFoodAction.for_village_binding(item.uuid, buyer.uuid, market.uuid, price, 0, graph)
        for slot in (True, -1, 0.5):
            with self.subTest(slot=slot), self.assertRaises(ValueError):
                BuyFoodAction.for_village_binding(item.uuid, buyer.uuid, market.uuid, 5, slot, graph)
            with self.subTest(occurrence=slot), self.assertRaises(ValueError):
                WorkAction.for_actor(worker, graph, occurrence=slot)
        episode.economy.advance(8)
        self.assertEqual(WorkAction.for_actor(worker, graph, occurrence=0).occurrence, 0)
        for kind in ('work', 'buy_food', 'eat'):
            current = episode.economy.work_slot if kind == 'work' else episode.economy.meal_slot
            with self.subTest(kind=kind), self.assertRaisesRegex(SnapshotFormatError, 'later than'):
                _village_action({'kind': kind, 'slot': current + 1}, worker, 'action')

    def test_fractional_or_out_of_bounds_actor_position_is_rejected(self):
        episode = self.episode()
        episode.save_snapshot(self.path)
        original = json.loads(self.path.read_bytes())
        for point in ([1.5, 1], [100, 1], [0, 0]):
            document = json.loads(json.dumps(original))
            bob_id = str(episode.actors['villager_bob'].uuid)
            bob = next(actor for actor in document['actors'] if actor['id'] == bob_id)
            bob['position'] = point
            self.path.write_text(json.dumps(document), encoding='utf-8')
            with self.assertRaisesRegex(SnapshotFormatError, 'position'):
                VillageEconomyEpisode.load_snapshot(self.path)

    def test_promoted_blocked_request_can_be_saved_before_action(self):
        episode = self.episode()
        bob = episode.actors['villager_bob']
        goal = Objective('Earn meal money', 'Queued request', 'wealth_money', 10, 'ge')
        request = episode._request(bob, goal)
        self.assertTrue(episode.controller.queue_plan_request(request))
        self.assertTrue(episode.step())
        self.assertEqual(episode.controller.get_plan_execution_state(bob)['phase'], 'BLOCKED')
        episode.save_snapshot(self.path)
        restored = self.load()
        self.assertEqual(restored.objectives['villager_bob'], goal)
        self.assertEqual(restored.controller.get_plan_execution_state(
            restored.actors['villager_bob'])['phase'], 'BLOCKED')

    def test_distinct_events_and_removed_graph_event_survive_round_trip(self):
        episode = self.episode()
        handler = episode.controller.event_handler
        date = VILLAGE_START + timedelta(minutes=10)
        events = [Event('Market notice', date, 'general', 1, 0,
                        action_system=episode.controller.action_system) for _ in range(2)]
        for event in events:
            handler.add_event(event)
        self.assertIsNot(events[0], events[1])
        self.assertNotEqual(events[0], events[1])
        self.assertTrue(handler.update_event('Market notice', name='Renamed notice'))
        self.assertIn(events[0], episode.graph.G)
        self.assertIs(episode.graph.events['Renamed notice'], events[0])
        self.assertTrue(handler.remove_event('Renamed notice'))
        episode.save_snapshot(self.path)
        restored = self.load()
        archived = restored.graph.events['Renamed notice']
        self.assertIn(archived, restored.graph.G)
        self.assertNotIn(archived, restored.controller.event_handler.events)
        self.assertEqual(restored.controller.event_handler.get_event('Market notice').snapshot_id,
                         events[1].snapshot_id)

    def test_renaming_current_event_keeps_archived_name_binding(self):
        episode = self.episode()
        handler = episode.controller.event_handler
        old = Event('Notice', VILLAGE_START, 'general', 1, 0,
                    action_system=episode.controller.action_system)
        handler.add_event(old)
        episode.controller.update_game_state(0)
        self.assertTrue(handler.remove_event('Notice'))
        current = Event('Notice', VILLAGE_START + timedelta(minutes=5), 'general', 2, 0,
                        action_system=episode.controller.action_system)
        handler.add_event(current)
        self.assertTrue(handler.update_event('Notice', name='New notice', impact=3))
        self.assertIs(episode.graph.events['Notice'], old)
        self.assertIs(episode.graph.events['New notice'], current)
        self.assertEqual(episode.graph.G.nodes[current]['impact'], 3)
        episode.save_snapshot(self.path)
        restored = self.load()
        self.assertEqual(restored.graph.events['Notice'].snapshot_id, old.snapshot_id)
        candidate = restored.graph.events['New notice']
        self.assertEqual(candidate.snapshot_id, current.snapshot_id)
        self.assertEqual(restored.graph.G.nodes[candidate]['impact'], 3)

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
        episode.accounts['market'].create_memory('Received a delivery', VILLAGE_START, 3)
        bob.recall_recent_memories()[-1].last_access_time += timedelta(seconds=5)
        self.assertNotIn(old, bob.recall_recent_memories())
        episode.rng.gauss(0, 1)  # Save a populated Gaussian cache.
        global_state = random.getstate()
        episode.save_snapshot(self.path)
        restored = self.load()
        self.assertEqual(random.getstate(), global_state)
        candidate = restored.actors['villager_bob']
        self.assertEqual(candidate.memory_manager.mode, 'basic')
        self.assertEqual(candidate.memory_manager.get_capabilities(), bob.memory_manager.get_capabilities())
        self.assertEqual([vars(record) for record in candidate.recall_recent_memories()],
                         [vars(record) for record in bob.recall_recent_memories()])
        self.assertEqual(candidate.make_decision_based_on_memories(), bob.make_decision_based_on_memories())
        flat = candidate.memory_manager.flat_access
        original_ranked = bob.memory_manager.flat_access.most_importance_memories
        self.assertEqual([(weight, vars(memory)) for weight, memory in flat.most_importance_memories],
                         [(weight, vars(memory)) for weight, memory in original_ranked])
        self.assertEqual([vars(memory) for memory in restored.accounts['market'].recall_recent_memories()],
                         [vars(memory) for memory in episode.accounts['market'].recall_recent_memories()])
        self.assertEqual(flat.most_importance_memories[-1][1].snapshot_id, old.snapshot_id)
        self.assertIs(flat.most_importance_memories[-2][1], flat.recent_memories[-1])
        self.assertEqual(restored.rng.gauss(0, 1), episode.rng.gauss(0, 1))
        self.assertEqual(restored.rng.random(), episode.rng.random())
        self.assertEqual(restored.controller.gametime_manager.logical_now(), VILLAGE_START)
        self.assertTrue(restored.resume())
        self.assertTrue(restored.step())
        candidate.create_memory('A new day', restored.controller.gametime_manager.logical_now(), 3)
        restored.save_snapshot(self.path)
        recaptured = json.loads(self.path.read_bytes())['memory']
        self.assertEqual(next(row['tick'] for row in recaptured if row['id'] == old.snapshot_id), 0)
        self.assertEqual(next(row['tick'] for row in recaptured if row['text'] == 'A new day'), 1)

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
        state = (finished.tick, finished.controller._planning_time, finished.snapshot())
        self.assertTrue(finished.step())
        self.assertEqual((finished.tick, finished.controller._planning_time, finished.snapshot()), state)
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
            VillageEconomyEpisode.load_snapshot(self.path.with_name('missing.json'))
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
                self.load()
        self.path.write_bytes(b'{bad json')
        with self.assertRaises(SnapshotFormatError):
            self.load()
        document = json.loads(original)
        document['scenario']['state']['startup_event'] = 'absent'
        self.path.write_text(json.dumps(document), encoding='utf-8')
        with self.assertRaisesRegex(SnapshotFormatError, 'startup_event'):
            self.load()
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
        for fault in ('clock', 'event', 'forwarded_event', 'plan', 'extras', 'actions',
                      'failed_action', 'pending_goal', 'objective'):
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
                elif fault in {'pending_goal', 'extras', 'actions', 'failed_action'}:
                    plan = next(row['state'] for row in document['plans'] if row['actor_id'] == str(bob.uuid))
                    entry = plan['pending'][0]
                    request = entry['request']
                    if fault == 'extras':
                        request['extra_actions'] = ['rest']
                        expected = 'typed village action'
                    elif fault == 'actions':
                        entry['actions'] = ['rest']
                        expected = 'typed village action'
                    elif fault == 'failed_action':
                        entry['failed_action'] = 'rest'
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
                    self.load()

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
                    self.load()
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
            self.load()
