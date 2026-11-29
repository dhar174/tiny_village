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
     patch.object(controller.event_handler, 'check_events',
                  wraps=controller.event_handler.check_events) as poll,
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
    def run_village(self, source):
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
        return self.run_python(
            MULTI_VILLAGER_SETUP + "\ntry:\n"
            + textwrap.indent(textwrap.dedent(setup + textwrap.dedent(source)), "    ")
            + "\nfinally:\n    controller.close()\n"
        )

    def test_typed_event_without_venue_updates_only_the_intended_villager(self):
        self.run_village("""
set_value(beta, 'energy', 60)
event = Event('Shelter drill', datetime.now(), 'weather', 5, -5,
              action_system=controller.action_system, participants=[beta])
controller.event_handler.add_event(event)
with patch.object(controller, 'add_event_notification',
                  wraps=controller.add_event_notification) as notifications:
    controller.update_game_state(1)
    notifications.assert_called_once_with('Beta completed: Take Shelter', 'normal')
assert event.trigger_count == 1
assert graph.G.edges[beta, event, 'character_event']['distance'] is None
assert observed(beta) == (70, 90, 70, 90), observed(beta)
assert observed(emma) == observed(gamma) == (70, 75, 70, 75)
assert stats['actions_executed'] == 1 and stats['actions_failed'] == 0
assert [(row['character_id'], row['action_name'], row['success']) for row in history] == [
    (beta.uuid, 'Take Shelter', True)]
assert action_memories(beta) == ['Performed action: Take Shelter']
assert not action_memories(emma) and not action_memories(gamma)
print({'event': event.name, 'actor': beta.name, 'actor_uuid': str(beta.uuid),
       'source': controller.get_plan_execution_state(beta)['source'],
       'action': history[0]['action_name'], 'graph_and_actor': observed(beta),
       'memory': action_memories(beta), 'feedback': notifications.call_args.args})
""")

    def test_payload_deduplicates_aliases_and_skips_bad_actor_without_replaying(self):
        self.run_village("""
for actor in (beta, gamma):
    set_value(actor, 'energy', 60)
controller.events.append(shelter_payload('Find shelter',
    participants=[str(beta.uuid), 'missing-actor'], targets=[gamma.name, beta],
    subject='bEtA'))
with patch.object(strategy, 'plan_request', wraps=strategy.plan_request) as planning:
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
assert stats['events_processed'] == 1 and stats['actions_executed'] == 2
assert [row['character_id'] for row in history] == [beta.uuid, gamma.uuid]
assert action_memories(beta) == action_memories(gamma) == ['Performed action: Take Shelter']
assert observed(emma) == (70, 75, 70, 75) and not action_memories(emma)
""")

    def test_handlerless_fallback_keeps_the_original_actor_and_event_values(self):
        self.run_village("""
set_value(gamma, 'energy', 60)
controller.event_handler = None
controller.events.append(ReadOnlyWeather('Local storm', 'Weather', 4, -5, gamma.uuid))
controller.update_game_state(.5)
assert controller.events == []
assert controller.get_plan_execution_state(gamma)['pending'] == ('event:weather',)
assert not controller.get_plan_execution_state(emma)['pending']
assert not controller.get_plan_execution_state(beta)['pending']
assert not history
controller.update_game_state(.5)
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
