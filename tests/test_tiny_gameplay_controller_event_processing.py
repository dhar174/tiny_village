import textwrap
from types import SimpleNamespace
from tiny_gameplay_controller import GameplayController
from tests.test_graph_initialization import FreshPythonTestCase
from tests.test_goap_graph_contracts import WORLD_SETUP


class TestGameplayControllerEventProcessing(FreshPythonTestCase):
    def setUp(self):
        self.controller = SimpleNamespace(
            game_statistics={
                "actions_executed": 0,
                "actions_failed": 0,
                "characters_created": 0,
                "errors_recovered": 0,
            },
            game_state={},
        )

    def test_normalize_and_prioritize_events_deterministic_sort(self):
        participants = [object()]
        social_event = SimpleNamespace(
            name="social-object",
            type="social",
            importance=3,
            impact=-7,
            participants=participants,
        )
        economic_event = {
            "name": "economic-dict",
            "type": "economic",
            "importance": 8,
            "impact": 2,
        }
        career_event = {
            "name": "career-dict",
            "type": "career",
            "importance": 8,
            "impact": 2,
        }

        update_errors = []
        normalized_events = GameplayController._normalize_and_prioritize_events(
            self.controller,
            [social_event, economic_event, career_event],
            update_errors,
        )

        self.assertEqual(update_errors, [])
        self.assertEqual(
            [event["name"] if isinstance(event, dict) else event.name for event in normalized_events],
            ["career-dict", "economic-dict", "social-object"],
        )
        self.assertIsInstance(normalized_events[0], dict)
        self.assertEqual(normalized_events[0]["_normalized_event_type"], "career")
        self.assertIs(normalized_events[2].participants, participants)
        self.assertEqual(normalized_events[2]._normalized_event_type, "social")
        self.assertEqual(normalized_events[2]._normalized_importance, 3)
        self.assertEqual(normalized_events[2]._normalized_impact, -7)
        self.assertFalse(hasattr(social_event, "_normalized_event_type"))

    def test_normalize_and_prioritize_events_normalizes_event_type_casing(self):
        update_errors = []
        normalized_events = GameplayController._normalize_and_prioritize_events(
            self.controller,
            [{"name": "market-shift", "type": " Economic ", "importance": 2, "impact": -4}],
            update_errors,
        )

        self.assertEqual(update_errors, [])
        self.assertEqual(normalized_events[0]["_normalized_event_type"], "economic")

    def test_apply_event_consequences_uses_normalized_metadata_for_dispatch(self):
        normalized_events = [
            {
                "name": "market-shift",
                "type": "ignored",
                "impact": 999,
                "_normalized_event_type": "economic",
                "_normalized_impact": 3,
            },
            SimpleNamespace(
                name="festival",
                type="ignored",
                impact=999,
                _normalized_event_type="social",
                _normalized_impact=2,
            ),
            SimpleNamespace(
                name="storm",
                type="ignored",
                impact=999,
                _normalized_event_type="weather",
                _normalized_impact=-4,
            ),
            {
                "name": "job-fair",
                "_normalized_event_type": "career",
                "_normalized_impact": 5,
            },
        ]

        update_errors = []
        GameplayController._apply_event_consequences(
            self.controller,
            normalized_events,
            {"processed_events": ["market-shift", "festival", "storm", "job-fair"]},
            update_errors,
        )

        self.assertEqual(update_errors, [])
        self.assertEqual(self.controller.game_statistics["events_processed"], 4)
        self.assertEqual(self.controller.game_statistics["events_economic"], 1)
        self.assertEqual(self.controller.game_statistics["events_social"], 1)
        self.assertEqual(self.controller.game_statistics["events_weather"], 1)
        self.assertEqual(self.controller.game_statistics["events_career"], 1)
        self.assertEqual(self.controller.game_state["economy_stability"], 53)
        self.assertEqual(self.controller.game_state["social_cohesion"], 52)
        self.assertEqual(self.controller.game_state["environment_pressure"], 4)
        self.assertEqual(self.controller.game_state["job_market_activity"], 55)

    def test_apply_event_consequences_ignores_failed_events(self):
        update_errors = []
        normalized_events = [
            {"name": "market-shift", "_normalized_event_type": "economic", "_normalized_impact": 3},
            {"name": "storm", "_normalized_event_type": "weather", "_normalized_impact": -4},
        ]

        GameplayController._apply_event_consequences(
            self.controller,
            normalized_events,
            {"processed_events": ["market-shift"], "failed_events": ["storm"]},
            update_errors,
        )

        self.assertEqual(update_errors, [])
        self.assertEqual(self.controller.game_statistics["events_processed"], 1)
        self.assertEqual(self.controller.game_statistics["events_economic"], 1)
        self.assertNotIn("events_weather", self.controller.game_statistics)
        self.assertEqual(self.controller.game_state["economy_stability"], 53)
        self.assertNotIn("environment_pressure", self.controller.game_state)

    def test_apply_event_consequences_tracks_new_event_type_without_preseeded_counter(self):
        update_errors = []

        GameplayController._apply_event_consequences(
            self.controller,
            [{"name": "harvest-fair", "_normalized_event_type": "festival", "_normalized_impact": 1}],
            {"processed_events": ["harvest-fair"]},
            update_errors,
        )

        self.assertEqual(update_errors, [])
        self.assertEqual(self.controller.game_statistics["events_festival"], 1)
        self.assertNotIn("festival", self.controller.game_state)

    def test_live_events_stage_requests_without_eager_planning(self):
        self.run_python(WORLD_SETUP + """
try:
 from unittest.mock import patch
 actor = next(iter(controller.characters.values()))
 strategy = controller.strategy_manager
 controller.events.append({'name':'Tick day','type':'new_day','importance':5,'participants':[actor]})
 with (
     patch.object(strategy, 'plan_request', wraps=strategy.plan_request) as planning,
     patch.object(strategy, 'update_strategy', wraps=strategy.update_strategy) as legacy,
     patch.object(controller.event_handler, 'process_events_with_receipts',
                  wraps=controller.event_handler.process_events_with_receipts) as poll,
 ):
  controller.update_game_state(.5)
  assert poll.call_count == 1, 'event detection should happen once per tick'
  legacy.assert_not_called()
  assert planning.call_count == 0
  assert controller.game_statistics['actions_executed'] == 0
  controller.update_game_state(.5)
  assert planning.call_count == 1
  assert controller.game_statistics['actions_executed'] == 1
  status = controller.get_plan_execution_state(actor)
  assert status['source'] == 'event:new_day' and status['cursor'] == 1
  controller.update_game_state(.25)
  assert planning.call_count == 1
  assert controller.get_plan_execution_state(actor)['cursor'] == 1
finally:
 controller.close()
""")


MULTI_VILLAGER_SETUP = """
import random
from collections import namedtuple
from datetime import datetime
from unittest.mock import patch
from actions import apply_attribute_change
from tiny_characters import Character
from tiny_event_handler import Event
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager

random.seed(219)
graph = GraphManager()
controller = GameplayController(graph, {
    'headless': True, 'memory': {'mode': 'basic'},
    'characters': {'count': 3, 'use_llm': False, 'use_custom': True,
        'character_data': [
            {'name': name, 'age': 30, 'job': 'unemployed'}
            for name in ('Emma', 'Beta', 'Gamma')
        ]},
    'checkpoint': {'auto_enabled': False},
})
"""


class TestEventActorExecution(FreshPythonTestCase):
    def run_village(self, source, *, visual=False):
        setup = """
villagers = {actor.name: actor for actor in controller.characters.values()}
emma, beta, gamma = (villagers[name] for name in ('Emma', 'Beta', 'Gamma'))
strategy = controller.strategy_manager
stats = controller.game_statistics
history = controller.action_resolver.execution_history
assert all(isinstance(actor, Character) and actor._initialized for actor in villagers.values())
assert all(graph.characters[actor.name] is actor for actor in villagers.values())
# Keep the shelter drill actor-local. Seeded acquaintances introduce unrelated
# social-action candidates into GOAP and are not required for the event handoff.
graph.G.remove_edges_from([
    (source, target, key) for source, target, key in graph.G.edges(keys=True)
    if isinstance(source, Character) and isinstance(target, Character)
])
controller.weather_system['current_weather'] = 'clear'

def set_value(actor, field, value):
    apply_attribute_change(actor, graph, field, lambda _: value)

def action_memories(actor):
    return [record.description for record in actor.recall_recent_memories()
            if record.description.startswith('Performed action: ')]

def observed(actor):
    return (actor.energy, actor.safety, graph.G.nodes[actor]['energy'],
            graph.G.nodes[actor]['safety'])

def shelter_payload(name, **fields):
    return dict(name=name, event_type='Weather', importance=5, impact=-5, **fields)

ReadOnlyWeather = namedtuple('ReadOnlyWeather', 'name event_type importance impact character')

for actor in villagers.values():
    # Give untargeted villagers nothing to do on their ordinary daily turn.
    set_value(actor, 'energy', 70)
    set_value(actor, 'satisfaction', 80)
    set_value(actor, 'safety', 75)
"""
        world = MULTI_VILLAGER_SETUP
        if visual:
            world = world.replace("'headless': True", "'headless': False")
        return self.run_python(
            world + "\ntry:\n"
            + textwrap.indent(textwrap.dedent(setup + textwrap.dedent(source)), "    ")
            + "\nfinally:\n    controller.close()\n"
        )

    def test_typed_event_without_venue_updates_only_the_intended_villager(self):
        self.run_village("""
import json
set_value(beta, 'energy', 60)
event = Event('Shelter drill', datetime.now(), 'weather', 5, -5,
              action_system=controller.action_system, participants=[beta])
controller.event_handler.add_event(event)
with patch.object(controller, 'add_event_notification',
                  wraps=controller.add_event_notification) as notifications:
    controller.update_game_state(1)
    controller.paused = True
    controller.update_game_state(4)
    controller.paused = False
    controller.update_game_state(.25)
    notifications.assert_called_once_with('Beta completed: Take Shelter', 'normal')
assert event.trigger_count == 1
assert graph.G.edges[beta, event, 'character_event']['distance'] is None
assert observed(beta) == (70, 90, 70, 90), observed(beta)
assert observed(emma) == observed(gamma) == (70, 75, 70, 75)
assert stats['actions_executed'] == 1 and stats['actions_failed'] == 0
assert [(row['character_id'], row['action_name'], row['success']) for row in history] == [
    (beta.uuid, 'Take Shelter', True)]
row, = history
assert (row['character_energy_before'], row.get('character_energy_after')) == (60, 70)
assert row['event_origin']['name'] == 'Shelter drill'
assert row['plan']['goal_name'] == 'weather_adaptation'
assert row['plan']['actions'] == ('Take Shelter',)
assert (row['plan']['revision'], row['plan']['cursor']) == (1, 0)
assert row['returned_success'] is True and row['verification'] == 'passed'
assert not row['sink_errors'] and row['attempt_id']
assert {'attribute':'energy', 'operation':'add', 'change':10} in row['modeled_effects']
for field, before, after in (('energy', 60, 70), ('safety', 75, 90)):
    for store in ('object', 'graph'):
        assert row['observed_fields'][field][store] == {
            'before': {'status': 'present', 'value': before},
            'after': {'status': 'present', 'value': after},
        }
assert action_memories(beta) == ['Performed action: Take Shelter']
assert not action_memories(emma) and not action_memories(gamma)
print(json.dumps({'attempt': row, 'action_memory': action_memories(beta),
                  'feedback': notifications.call_args.args, 'success_count':stats['actions_executed'],
                  'failure_count':stats['actions_failed']}, default=str))
""")

    def test_payload_deduplicates_aliases_and_skips_bad_actor_without_replaying(self):
        self.run_village("""
for actor in (beta, gamma):
    set_value(actor, 'energy', 60)
controller.events.append(shelter_payload('Find shelter',
    participants=[str(beta.uuid), 'missing-actor'], targets=[gamma.name, beta],
    subject='bEtA'))
with (
    patch.object(strategy, 'plan_request', wraps=strategy.plan_request) as planning,
    patch.object(controller, '_run_selected_action',
                 wraps=controller._run_selected_action) as attempts,
):
    controller.update_game_state(.5)
    planning.assert_not_called()
    assert not history
    assert controller.get_plan_execution_state(beta)['pending'] == ('event:weather',)
    assert controller.get_plan_execution_state(gamma)['pending'] == ('event:weather',)
    assert not controller.get_plan_execution_state(emma)['pending']
    controller.update_game_state(.5)
    requests = [call.args[0] for call in planning.call_args_list
                if call.args[0].source == 'event:weather']
    assert [request.actor_uuid for request in requests] == [beta.uuid, gamma.uuid]
    assert observed(beta) == observed(gamma) == (70, 90, 70, 90)
    controller.update_game_state(1)
    contexts = [call.kwargs.get('context') for call in attempts.call_args_list]
assert len(contexts) == 2 and all(contexts), 'fanout attempts need context'
assert contexts[0].event_origin == contexts[1].event_origin
assert contexts[0].event_origin.occurrence_id
assert contexts[0].event_origin.route == 'handler_receipt'
assert contexts[0].event_origin.name == 'Find shelter'
assert contexts[0].request_id != contexts[1].request_id
assert stats['events_processed'] == 1 and stats['actions_executed'] == 2
assert [row['character_id'] for row in history] == [beta.uuid, gamma.uuid]
assert action_memories(beta) == action_memories(gamma) == ['Performed action: Take Shelter']
assert observed(emma) == (70, 75, 70, 75) and not action_memories(emma)
""")

    def test_same_named_events_have_distinct_attempt_origins(self):
        self.run_village("""
for actor in (beta, gamma):
    set_value(actor, 'energy', 60)
controller.events.extend([shelter_payload('Storm', participants=[beta]),
                          shelter_payload('Storm', participants=[gamma])])
with patch.object(controller, '_run_selected_action',
                  wraps=controller._run_selected_action) as attempts:
    controller.update_game_state(1)
    contexts = [call.kwargs.get('context') for call in attempts.call_args_list]
assert len(contexts) == 2 and all(contexts), 'selected attempts need context'
assert len({c.event_origin.occurrence_id for c in contexts}) == 2
assert len({c.request_id for c in contexts}) == 2
assert all(c.event_origin.name == 'Storm' and c.event_origin.route == 'handler_receipt'
           and c.actions == ('Take Shelter',) and c.cursor == 0 for c in contexts)
assert [row['character_id'] for row in history] == [beta.uuid, gamma.uuid]
""")

    def test_coalesced_event_keeps_first_admitted_origin(self):
        self.run_village("""
set_value(beta, 'energy', 60)
controller.events.append(shelter_payload('First report', participants=[beta]))
controller.update_game_state(.25)
pending, = controller._plan_records[beta.uuid]['pending']
request_id = pending['request'].request_id
controller.events.append(dict(name='Later report', type='weather', impact=-5,
                              importance=9, participants=[beta]))
controller.update_game_state(.25)
surviving, = controller._plan_records[beta.uuid]['pending']
assert surviving['request'].request_id == request_id
assert surviving['priority'] == (9, 5) and not history
with patch.object(controller, '_run_selected_action',
                  wraps=controller._run_selected_action) as attempts:
    controller.update_game_state(.5)
    attempts.assert_called_once()
    context = attempts.call_args.kwargs.get('context')
assert context is not None and context.event_origin.name == 'First report'
assert context.request_id == request_id
assert len(history) == stats['actions_executed'] == 1
""")

    def test_refused_immediate_action_keeps_selected_actor(self):
        self.run_village("""
from actions import Action

class RefusedAction(Action):
    def execute(self, character=None, graph_manager=None):
        assert character is beta
        return False

action = RefusedAction('Refused for Beta', [], [], initiator=gamma, graph_manager=graph)
with patch.object(controller, 'add_event_notification',
                  wraps=controller.add_event_notification) as feedback:
    assert controller._run_selected_action(action, beta, feedback=True) is False
row, = history
assert (row['character_id'], row['character_name'], row['success']) == (beta.uuid, 'Beta', False)
assert (row['failure_kind'], row['returned_success']) == ('returned_false', False)
assert row['source'] == 'immediate' and row['plan'] is None
assert stats['actions_failed'] == 1 and stats['actions_executed'] == 0
assert not action_memories(beta) and not action_memories(gamma)
feedback.assert_called_once_with('Beta failed: Refused for Beta', 'medium')
""")

    def test_handlerless_fallback_keeps_the_original_actor_and_event_values(self):
        self.run_village("""
set_value(gamma, 'energy', 60)
controller.event_handler = None
controller._legacy_handlerless_events = True
controller.events.append(ReadOnlyWeather('Local storm', 'Weather', 4, -5, gamma.uuid))
controller.update_game_state(.5)
assert controller.events == []
assert controller.get_plan_execution_state(gamma)['pending'] == ('event:weather',)
assert not controller.get_plan_execution_state(emma)['pending']
assert not controller.get_plan_execution_state(beta)['pending']
assert not history
with patch.object(controller, '_run_selected_action',
                  wraps=controller._run_selected_action) as attempts:
    controller.update_game_state(.5)
    attempts.assert_called_once()
    context = attempts.call_args.kwargs.get('context')
assert context is not None and context.event_origin.route == 'handlerless_fallback'
assert observed(gamma) == (70, 90, 70, 90)
assert [(row['character_id'], row['success']) for row in history] == [(gamma.uuid, True)]
assert action_memories(gamma) == ['Performed action: Take Shelter']
""")

    def test_read_only_payload_keeps_world_consequence_and_target(self):
        self.run_village("""
event = ReadOnlyWeather('Read-only storm', 'Weather', 4, -5, beta.uuid)
controller.events.append(event)
controller.update_game_state(.5)
assert controller.game_state.get('environment_pressure') == 5
assert controller.get_plan_execution_state(beta)['pending'] == ('event:weather',)
assert not controller.get_plan_execution_state(gamma)['pending']
assert all(queued is not event for queued in controller.event_handler.events)
""")

    def test_scalar_participant_uuid_is_an_eligible_payload_actor(self):
        self.run_village("""
controller.events.append(shelter_payload('Scalar actor', participants=gamma.uuid))
controller.update_game_state(.5)
assert controller.get_plan_execution_state(gamma)['pending'] == ('event:weather',)
assert not controller.get_plan_execution_state(beta)['pending']
assert stats.get('events_processed') == 1
""")

    def test_typed_participant_aliases_link_only_the_registered_actor(self):
        self.run_village("""
event = Event('Aliased drill', datetime.now(), 'weather', 5, -5,
              action_system=controller.action_system,
              participants=[beta.name, None, beta.uuid, 'absent-actor'])
controller.event_handler.add_event(event)
controller.update_game_state(.5)
assert graph.G.has_edge(beta, event, 'character_event')
assert graph.resolve_node(beta.name) is beta
assert graph.resolve_node(beta.uuid) is beta
assert not any(graph.G.has_node(ref) for ref in (beta.name, beta.uuid, 'absent-actor'))
assert controller.get_plan_execution_state(beta)['pending'] == ('event:weather',)
assert not controller.get_plan_execution_state(gamma)['pending']
""")

    def test_untargeted_event_applies_world_consequence_without_actor_requests(self):
        self.run_village("""
controller.events.append({'name': 'Market prices', 'event_type': 'economic', 'impact': 3})
controller.update_game_state(.5)
assert all(not controller.get_plan_execution_state(actor)['pending']
           for actor in villagers.values()), 'untargeted event must not broadcast'
assert controller.game_state['economy_stability'] == 53
assert stats['events_processed'] == stats['events_economic'] == 1
assert not history and all(not action_memories(actor) for actor in villagers.values())
""")

    def test_failed_payload_does_not_stage_a_plan_for_a_same_named_event(self):
        self.run_village("""
controller.events.extend([
    shelter_payload('Matching report', participants=[emma], effects=[{}]),
    shelter_payload('Matching report', participants=[beta]),
])
controller.update_game_state(.5)
assert not controller.get_plan_execution_state(emma)['pending'], 'failed event queued a plan'
assert controller.get_plan_execution_state(beta)['pending'] == ('event:weather',)
assert stats['events_processed'] == stats['events_weather'] == 1
assert controller.game_state['environment_pressure'] == 5
controller.update_game_state(.5)
assert observed(beta) == (80, 90, 80, 90) and observed(emma) == (70, 75, 70, 75)
assert [row['character_id'] for row in history] == [beta.uuid]
""")

    def test_failed_event_action_has_actor_feedback_but_no_success_credit(self):
        self.run_village("""
for actor in (beta, gamma):
    set_value(actor, 'energy', 60)
payload = shelter_payload('Shelter for two', participants=[beta, gamma])
payload['type'] = payload.pop('event_type')
controller.events.append(payload)
invoke = controller._invoke_action_execute
attempts = []

def fail_beta(action, character):
    if action.name == 'Take Shelter':
        attempts.append(character)
        if character is beta:
            return False
    return invoke(action, character)

with (
    patch.object(controller, '_invoke_action_execute', fail_beta),
    patch.object(controller, 'add_event_notification',
                 wraps=controller.add_event_notification) as notifications,
):
    controller.update_game_state(1)
assert (observed(beta), observed(gamma)) == ((60, 75, 60, 75), (70, 90, 70, 90))
assert stats['actions_executed'] == stats['actions_failed'] == 1
assert attempts == [beta, gamma]
assert [(row['character_id'], row['success']) for row in history] == [
    (beta.uuid, False), (gamma.uuid, True)], history
failed, succeeded = history
assert failed['event_origin'] == succeeded['event_origin']
assert failed['event_origin']['occurrence_id']
assert failed['event_origin']['name'] == 'Shelter for two'
assert failed['plan']['request_id'] != succeeded['plan']['request_id']
assert failed['attempt_id'] != succeeded['attempt_id']
assert failed['failure_kind'] == 'returned_false' and failed['verification'] == 'not_run'
assert failed['character_energy_before'] == failed['character_energy_after'] == 60
assert (succeeded['character_energy_before'], succeeded['character_energy_after']) == (60, 70)
assert not action_memories(beta) and not action_memories(emma)
assert action_memories(gamma) == ['Performed action: Take Shelter']
assert [call.args for call in notifications.call_args_list] == [
    ('Beta failed: Take Shelter', 'medium'), ('Gamma completed: Take Shelter', 'normal')]
print({'attempts': [actor.name for actor in attempts],
       'failure_state': observed(beta), 'success_state': observed(gamma),
       'outcomes': [(row['character_name'], row['success']) for row in history],
       'memories': {actor.name: action_memories(actor) for actor in (beta, gamma)},
       'feedback': [call.args for call in notifications.call_args_list]})
""")


class TestOrderedEventLifecycle(FreshPythonTestCase):
    run_village = TestEventActorExecution.run_village

    def run_timed_village(self, source):
        return self.run_village("""
from datetime import timedelta
from tiny_event_handler import EventHandler

now = datetime(2026, 11, 10, 12)
second = timedelta(seconds=1)
hour = timedelta(hours=1)
handler = controller.event_handler
process = handler.process_events_with_receipts
receipts = []

def poll_at_clock(**kwargs):
    summary, events = process(now, **kwargs)
    receipts.append((summary, events))
    return summary, events

def typed(name, date=None, **fields):
    return Event(name, now if date is None else date,
                 fields.pop('event_type', 'weather'),
                 fields.pop('importance', 5), fields.pop('impact', -5),
                 action_system=controller.action_system, **fields)

def energy(change, operator='add'):
    return {'type': 'attribute_change', 'targets': ['participants'],
            'attribute': 'energy', 'operator': operator, 'change_value': change}

def names(events):
    return [handler._event_name(event) for event in events]

with patch.object(handler, 'process_events_with_receipts', side_effect=poll_at_clock):
""" + textwrap.indent(textwrap.dedent(source), '    '))

    def test_no_early_delivery_repeated_delivery_or_stale_one_shot(self):
        self.run_timed_village("""
    at = now
    scheduled = typed('due', at, participants=[beta], effects=[energy(2)])
    late = typed('late inside grace', at - hour + second, participants=[gamma],
                 effects=[energy(3)])
    expired = typed('expired on boundary', at - hour, participants=[emma],
                    effects=[energy(10)])
    handler.add_event(scheduled)
    now -= second
    controller.update_game_state(0)
    assert not receipts[-1][1], 'typed event ran early'
    assert beta.energy == 70
    now = at
    handler.add_event(late)
    handler.add_event(expired)
    controller.update_game_state(0)
    assert names(receipts[-1][1]) == ['due', 'late inside grace']
    assert (beta.energy, gamma.energy, emma.energy) == (72, 73, 70)
    now += second
    controller.update_game_state(0)
    assert not receipts[-1][1]
    assert scheduled.trigger_count == late.trigger_count == 1
    assert expired.trigger_count == 0
    assert stats['events_processed'] == 2
""")

    def test_unmet_precondition_can_clear_in_grace_using_the_same_clock(self):
        self.run_timed_village("""
    event = typed('guarded', participants=[beta.uuid], effects=[energy(2)], preconditions=[
        {'type': 'attribute_check', 'target': 'participants', 'attribute': 'energy',
         'operator': '>=', 'threshold': 72},
        {'type': 'time_check', 'start_time': now + second, 'end_time': now + hour},
    ])
    handler.add_event(event)
    controller.update_game_state(0)
    assert not receipts[-1][1] and event.trigger_count == 0
    now += second
    set_value(beta, 'energy', 72)
    controller.update_game_state(0)
    assert receipts[-1][1] == (event,)
    assert beta.energy == graph.G.nodes[beta]['energy'] == 74
""")

    def test_missing_required_items_do_not_starve_ready_work(self):
        self.run_timed_village("""
    from tiny_items import ItemObject

    venue = beta.location
    graph.add_location_node(venue)
    item = ItemObject('Lantern', 'Required for drills', 1, 1, 1,
                      action_system=controller.action_system,
                      coordinates_location=venue.coordinates_location)
    blocked = [typed(f'blocked {i}', importance=99, required_items=[item], location=venue)
               for i in range(32)]
    ready = typed('ready', participants=[beta], effects=[energy(2)])
    for event in [*blocked, ready]:
        handler.add_event(event)
    controller.update_game_state(0)
    assert receipts[-1][1] == (ready,) and not receipts[-1][0]['failed_events']
    assert beta.energy == graph.G.nodes[beta]['energy'] == 72
    assert all(not event.trigger_count for event in blocked)
    assert not handler.check_events(now)

    graph.add_object_node(item)
    now += second
    controller.update_game_state(0)
    assert set(names(receipts[-1][1])) == set(names(blocked))
    assert len(receipts[-1][1]) == len(blocked)
    print({'ready_on_first_poll': ready.name, 'unblocked_on_second_poll': len(blocked)})
""")

    def test_absent_participants_and_unmet_effect_conditions_are_valid_noops(self):
        self.run_timed_village("""
    untargeted = typed('World-only weather', effects=[energy(8)])
    low_energy_only = energy(10)
    low_energy_only['conditions'] = [{'attribute':'energy', 'operator':'<', 'threshold':20}]
    guarded_effect = typed('Conditional weather', participants=[beta], effects=[low_energy_only])
    controller.events.extend([untargeted, guarded_effect])
    controller.update_game_state(0)
    summary, successes = receipts[-1]
    assert not summary['failed_events']
    assert successes == (guarded_effect, untargeted)
    assert controller.game_state['environment_pressure'] == 10
    assert all(actor.energy == graph.G.nodes[actor]['energy'] == 70 for actor in villagers.values())
    assert controller.get_plan_execution_state(beta)['pending'] == ('event:weather',)
    assert not controller.get_plan_execution_state(gamma)['pending']
""")

    def test_recurrence_skips_missed_slots_and_preserves_the_calendar_anchor(self):
        self.run_timed_village("""
    h = EventHandler(graph)
    monthly = typed('January anchor', datetime(2024, 1, 31, 12),
                    recurrence_pattern={'type': 'monthly', 'interval': 1},
                    participants=[beta], effects=[energy(2)])
    h.add_event(monthly)
    feb = datetime(2024, 2, 29, 12)
    mar = datetime(2024, 3, 31, 12)
    assert monthly.get_next_occurrence(datetime(2024, 2, 1)) == feb
    assert monthly.get_next_occurrence(feb) == mar
    assert not h.process_events_with_receipts(feb - second)[1]
    assert h.process_events_with_receipts(feb + second)[1] == (monthly,)
    assert not h.process_events_with_receipts(feb + 2 * second)[1]
    assert h.process_events_with_receipts(mar)[1] == (monthly,)
    assert monthly.trigger_count == 2
    assert beta.energy == graph.G.nodes[beta]['energy'] == 74
    leap = typed('leap anchor', feb, recurrence_pattern={'type': 'yearly', 'interval': 1})
    assert leap.get_next_occurrence(feb) == datetime(2025, 2, 28, 12)
    assert leap.get_next_occurrence(datetime(2027, 3, 1)) == datetime(2028, 2, 29, 12)
    fortnightly = typed('weekly anchor', feb, recurrence_pattern={'type':'weekly', 'interval':2})
    assert fortnightly.get_next_occurrence(feb) == feb + timedelta(weeks=2)
    ended = typed('daily ending', feb,
                  recurrence_pattern={'type':'daily', 'interval':1, 'end_date':feb + timedelta(days=1)})
    assert ended.get_next_occurrence(feb) == feb + timedelta(days=1)
    assert ended.get_next_occurrence(feb + timedelta(days=1)) is None
""")

    def test_daily_story_view_reports_only_current_unattempted_recurring_slots(self):
        self.run_timed_village("""
    routine = typed('daily drill', recurrence_pattern={'type':'daily', 'interval':1})
    handler.add_event(routine)
    assert handler.check_daily_events(now - second)['recurring_events'] == []
    assert handler.check_daily_events(now)['recurring_events'] == ['daily drill']
    assert handler.check_daily_events(now + hour - second)['recurring_events'] == ['daily drill']
    assert handler.check_daily_events(now + hour)['recurring_events'] == []
    assert routine.trigger_count == 0
    assert process(now)[1] == (routine,)
    assert handler.check_daily_events(now + second)['recurring_events'] == []
""")

    def test_priority_controls_real_effects_receipts_consequences_and_requests(self):
        self.run_timed_village("""
    lower = dict(name='lower add', event_type=' Weather ', importance=3, impact='-5',
                 participants=[beta], effects=[energy(5)])
    higher = typed('higher set', importance=8, impact=-9, participants=[beta],
                   effects=[energy(40, 'set')])
    tie1 = dict(name='same name', type='weather', importance=2, impact=-1)
    tie2 = ReadOnlyWeather('same name', 'weather', 2, -1, None)
    controller.events.extend([lower, tie1, tie2, higher])
    with (
        patch.object(controller, '_apply_event_consequences',
                     wraps=controller._apply_event_consequences) as consequences,
        patch.object(strategy, 'create_event_requests',
                     wraps=strategy.create_event_requests) as requests,
    ):
        controller.update_game_state(0)
    seen = receipts[-1][1]
    assert all(a is b for a, b in zip(seen, (higher, lower, tie1, tie2), strict=True))
    assert beta.energy == graph.G.nodes[beta]['energy'] == 45
    assert gamma.energy == emma.energy == 70
    assert names(consequences.call_args.args[0]) == names(seen)
    assert [names(call.args[0])[0] for call in requests.call_args_list] == names(seen)
    assert controller.game_state['environment_pressure'] == 16
    assert controller.get_plan_execution_state(beta)['pending']
    assert not controller.get_plan_execution_state(gamma)['pending']
    assert not history, 'plan execution bypassed cadence'
    print({'priority': names(seen), 'energy': beta.energy,
           'graph_energy': graph.G.nodes[beta]['energy'],
           'pressure': controller.game_state['environment_pressure']})
""")

    def test_repeated_payload_reference_deduplicates_actor_and_venue_effects(self):
        self.run_timed_village("""
    venue, decoy = beta.location, gamma.location
    graph.add_location_node(venue)
    graph.add_location_node(decoy)
    venue_before = (venue.threat_level, decoy.threat_level)
    payload = dict(name='Venue hazard', type='weather', impact=-2,
        participants=[beta.name, str(beta.uuid), beta, 'unknown actor'], location=venue,
        effects=[dict(energy(5), targets=['participants', beta.name, str(beta.uuid)]),
                 {'type': 'location_change', 'targets': ['location', venue.name, str(venue.uuid)],
                  'attribute': 'threat_level', 'change_value': 2}])
    controller.events.extend([payload, payload])
    controller.update_game_state(0)
    assert receipts[-1][1] == (payload,)
    assert beta.energy == graph.G.nodes[beta]['energy'] == 75
    assert gamma.energy == emma.energy == 70
    assert venue.threat_level == graph.G.nodes[venue]['threat_level'] == venue_before[0] + 2
    assert decoy.threat_level == graph.G.nodes[decoy]['threat_level'] == venue_before[1]
    controller.update_game_state(0)
    assert not receipts[-1][1]
    assert stats['events_processed'] == 1
""")

    def test_typed_venue_aliases_use_registered_location_for_edges_and_inheritance(self):
        self.run_timed_village("""
    venue = beta.location
    graph.add_location_node(venue)
    threat = {'type':'location_change', 'targets':['location'],
              'attribute':'threat_level', 'change_value':2}
    initial = venue.threat_level
    by_name = typed('Venue by name', location=venue.name, participants=[beta], effects=[threat],
                    coordinates_location=venue.coordinates_location,
                    cascading_events=[{'name':'Venue child','delay':0}])
    by_uuid = typed('Venue by UUID', location=venue.uuid, participants=[gamma], effects=[threat],
                    preconditions=[{'type':'location_check','location':venue.name}])
    controller.events.extend([by_name, by_uuid])
    controller.update_game_state(0)
    summary, actual = receipts[-1]
    first, second_root, child = actual
    assert not summary['failed_events'] and child.name == 'Venue child'
    assert first is by_uuid and second_root is by_name and child.location is venue
    assert by_name.location == venue.name and by_uuid.location == venue.uuid
    assert all(graph.G.has_edge(venue, event, 'location_event') for event in actual)
    assert graph.G.has_edge(beta, child, 'character_event')
    assert graph.G.edges[beta, by_name, 'character_event']['distance'] == (
        venue.distance_to_point_from_center(*by_name.coordinates_location))
    assert graph.G.has_edge(gamma, by_uuid, 'character_event')
    assert venue.threat_level == graph.G.nodes[venue]['threat_level'] == initial + 4
    assert not graph.G.has_node(venue.name) and not graph.G.has_node(venue.uuid)
""")

    def test_detached_venue_is_rejected_before_effects_or_edge_insertion(self):
        self.run_timed_village("""
    from copy import copy
    from tiny_locations import Location

    venue = beta.location
    graph.add_location_node(venue)
    detached = Location('Detached venue', 0, 0, 2, 2, controller.action_system)
    event = typed('Detached venue event', location=detached,
                  participants=[beta], effects=[energy(8)])
    stale = typed('Stale venue reference', location=copy(venue),
                  participants=[gamma], effects=[energy(8)])
    controller.events.extend([event, stale])
    controller.update_game_state(0)
    assert receipts[-1][0]['failed_events'] == [event.name, stale.name]
    assert not receipts[-1][1] and not graph.G.has_node(detached)
    assert not graph.G.has_edge(beta, event, 'character_event')
    assert not graph.G.has_edge(venue, stale, 'location_event')
    assert beta.energy == graph.G.nodes[beta]['energy'] == 70
    assert gamma.energy == graph.G.nodes[gamma]['energy'] == 70
    assert not controller.get_plan_execution_state(beta)['pending']
""")

    def test_malformed_descriptor_is_preflighted_and_dispatch_failure_is_not_replayed(self):
        self.run_timed_village("""
    malformed = dict(name='Bad descriptor', type='weather',
                     participants=[gamma], effects=[energy(9), {}])
    metadata = dict(name='Bad metadata', type='weather', impact=float('nan'),
                    participants=[gamma], effects=[energy(9)])
    bad_interval = typed('Bad interval', now + hour, recurrence_pattern={'interval':0})
    failing = typed('Runtime failure', participants=[beta], effects=[energy(3), energy(8)],
                    cascading_events=[{'name':'must not spawn','delay':0}])
    valid = typed('Valid peer', participants=[gamma], effects=[energy(2)])
    controller.events.extend([failing, valid, malformed, metadata, bad_interval])
    dispatch = handler.effect_dispatcher.apply_effect

    def fail_after_a_write(effect, event, **kwargs):
        if event.name == 'Runtime failure' and effect.change_value == 8:
            return False
        return dispatch(effect, event, **kwargs)

    with patch.object(handler.effect_dispatcher, 'apply_effect', side_effect=fail_after_a_write):
        controller.update_game_state(0)
        summary, successes = receipts[-1]
        assert set(summary['failed_events']) == {
            'Bad descriptor', 'Bad metadata', 'Bad interval', 'Runtime failure'}
        assert successes == (valid,) and not summary['cascading_events']
        assert (beta.energy, gamma.energy, emma.energy) == (73, 72, 70)
        assert failing.trigger_count == 0
        now += second
        controller.update_game_state(0)
        assert not receipts[-1][1] and not receipts[-1][0]['failed_events']
    assert (beta.energy, gamma.energy) == (73, 72)
    assert stats['events_processed'] == 1
""")

    def test_bad_nested_descriptor_prevents_all_prior_effects(self):
        self.run_timed_village("""
    malformed = [dict(energy(3), chain=[None]), dict(energy(3), conditions=[
                 {'attribute':['energy'], 'operator':'>=', 'threshold':10}])]
    for i, invalid in enumerate(malformed):
        controller.events.append(typed(f'malformed nested {i}', participants=[beta],
                                       effects=[energy(5), invalid]))
    with patch.object(handler.effect_dispatcher, 'apply_effect',
                      wraps=handler.effect_dispatcher.apply_effect) as writes:
        controller.update_game_state(0)
    writes.assert_not_called()
    assert receipts[-1][0]['failed_events'] == ['malformed nested 0', 'malformed nested 1']
    assert not receipts[-1][1] and beta.energy == graph.G.nodes[beta]['energy'] == 70
""")

    def test_partial_target_failure_never_emits_success_or_replays(self):
        self.run_timed_village("""
    event = typed('Second target fails', participants=[beta, gamma], effects=[energy(3)],
                  cascading_events=[{'name':'must not spawn', 'delay':0}])
    controller.events.append(event)
    update = graph.update_node_attribute

    def fail_second_target(entity, attribute, value):
        if entity is gamma and attribute == 'energy':
            raise RuntimeError('Gamma graph write failed')
        return update(entity, attribute, value)

    with patch.object(graph, 'update_node_attribute', side_effect=fail_second_target):
        controller.update_game_state(0)
        assert receipts[-1][0]['failed_events'] == [event.name] and not receipts[-1][1]
        now += second
        controller.update_game_state(0)
        assert not receipts[-1][1] and not receipts[-1][0]['failed_events']
    assert beta.energy == graph.G.nodes[beta]['energy'] == 73
    assert gamma.energy == graph.G.nodes[gamma]['energy'] == 70
    assert event.trigger_count == stats.get('events_processed', 0) == 0
    assert not handler.cascading_event_queue and not controller.get_plan_execution_state(beta)['pending']
    print({'failed_without_receipt': event.name, 'beta_energy': beta.energy, 'gamma_energy': gamma.energy})
""")

    def test_failed_chained_write_never_admits_cascades_or_plan(self):
        self.run_timed_village("""
    event = typed('Chain write fails', participants=[beta], effects=[dict(energy(3), chain=['safety'])],
                  cascading_events=[{'name':'must not spawn','delay':0}])
    controller.events.append(event)
    update = graph.update_node_attribute
    health_before = (beta.health_status, graph.G.nodes[beta].get('health_status'))

    def fail_chain(entity, attribute, value):
        if entity is beta and attribute == 'health_status':  # Mapped from safety.
            raise RuntimeError('Beta chained health write failed')
        return update(entity, attribute, value)

    with patch.object(graph, 'update_node_attribute', side_effect=fail_chain):
        controller.update_game_state(0)
    assert receipts[-1][0]['failed_events'] == [event.name] and not receipts[-1][1]
    assert observed(beta) == (73, 75, 73, 75)
    assert (beta.health_status, graph.G.nodes[beta].get('health_status')) == health_before
    assert event.trigger_count == stats.get('events_processed', 0) == 0
    assert not handler.cascading_event_queue and not controller.get_plan_execution_state(beta)['pending']
""")

    def test_cascade_children_share_one_clock_and_deliver_ordered_receipts(self):
        self.run_timed_village("""
    venue, decoy = beta.location, gamma.location
    graph.add_location_node(venue)
    graph.add_location_node(decoy)
    root = typed('root', participants=[beta], location=venue, cascading_events=[
        {'name': 'immediate', 'importance': 99, 'delay': 0, 'effects': [energy(5)]},
        {'name': 'delayed', 'delay': 0.5, 'participants': [gamma], 'location': decoy,
         'effects': [energy(4)]},
        {'name': 'world only', 'delay': 0, 'participants': [], 'location': None},
    ])
    handler.add_event(root)
    with patch.object(strategy, 'create_event_requests',
                      wraps=strategy.create_event_requests) as requests:
        controller.update_game_state(0)
        first = receipts[-1][1]
        assert names(first) == ['root', 'immediate', 'world only']
        assert names([call.args[0][0] for call in requests.call_args_list]) == names(first)
    assert first[1].location is venue and first[1].participants == [beta]
    assert first[2].location is None and not first[2].participants
    assert beta.energy == 75 and gamma.energy == 70
    now += timedelta(minutes=30) - second
    controller.update_game_state(0)
    assert not receipts[-1][1] and gamma.energy == 70
    now += second
    controller.update_game_state(0)
    delayed, = receipts[-1][1]
    assert delayed.name == 'delayed' and delayed.location is decoy
    assert delayed.participants == [gamma] and gamma.energy == 74
    now += second
    controller.update_game_state(0)
    assert not receipts[-1][1]
    assert stats['events_processed'] == 4
    print({'first': names(first), 'delayed': delayed.name,
           'due': delayed.date.isoformat(), 'targets': [beta.name, gamma.name],
           'venue': [venue.name, decoy.name], 'energy': [beta.energy, gamma.energy]})
""")

    def test_cascade_caps_bound_fanout_queue_and_due_attempts(self):
        self.run_timed_village("""
    h = EventHandler(graph)
    for i in range(9):
        size = 9 if i == 0 else 8
        children = [{'name': f'child-{i}-{j}', 'delay': 1}
                    for j in range(size)]
        h.add_event(typed(f'parent-{i}', cascading_events=children))
    h.add_event(typed('nested parent', cascading_events=[
        {'name': 'too deep', 'cascading_events': [{'name':'grandchild'}]}]))
    import logging
    with patch.object(logging, 'warning', wraps=logging.warning) as warnings:
        summary, roots = h.process_events_with_receipts(now)
    diagnostics = [call.args[0] % call.args[1:] for call in warnings.call_args_list]
    assert any('cascade fan-out limit 8' in message for message in diagnostics)
    assert any('cascade queue limit 64' in message for message in diagnostics)
    assert any('Nested cascade definitions are not supported' in message for message in diagnostics)
    assert len(roots) == 10 and not summary['cascading_events']
    assert len(h.cascading_event_queue) == 64
    scheduled = [child.name for _, child in h.cascading_event_queue]
    assert 'child-0-8' not in scheduled and 'too deep' not in scheduled
    assert not h.process_events_with_receipts(now + hour - second)[1]
    batch1 = h.process_events_with_receipts(now + hour)[1]
    assert len(batch1) == len(h.cascading_event_queue) == 32
    batch2 = h.process_events_with_receipts(now + hour + second)[1]
    assert len(batch2) == 32 and not h.cascading_event_queue
    assert names(batch1 + batch2) == sorted(scheduled)
    assert not h.process_events_with_receipts(now + hour + 2 * second)[1]
""")

    def test_legacy_cascade_drain_does_not_replay_a_child_in_live_receipts(self):
        self.run_timed_village("""
    h = EventHandler(graph)
    parent = typed('legacy root', cascading_events=[
        {'name': 'legacy delayed', 'delay': 0.5, 'participants': [beta], 'effects': [energy(2)]}])
    h.add_event(parent)
    assert h.process_events_with_receipts(now)[1] == (parent,)
    due = now + timedelta(minutes=30)
    assert not h.process_cascading_queue(due - second)
    assert h.process_cascading_queue(due) == ['legacy delayed']
    assert not h.process_events_with_receipts(due + second)[1]
    assert not h.process_cascading_queue(due + second)
    assert beta.energy == graph.G.nodes[beta]['energy'] == 72
""")
