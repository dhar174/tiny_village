"""Fault injection at real Tiny Village recovery boundaries."""

import textwrap

from tests.test_goap_graph_contracts import WORLD_SETUP
from tests.test_graph_initialization import FreshPythonTestCase


SETUP = '''
from actions import apply_attribute_change
from tiny_strategy_manager import PlanRequest
from unittest.mock import patch
actor = next(iter(controller.characters.values()))
controller.weather_system['current_weather'] = 'clear'

def second_actor():
    other = Character('SecondActor', 30, energy=20, graph_manager=graph,
                      memory_mode='basic', personality_traits=actor.personality_traits,
                      gametime_manager=actor.gametime_manager)
    graph.add_character_node(other)
    controller.characters[other.uuid] = other
    return other

def gain(who, total=1, actions=()):
    apply_attribute_change(who, graph, 'tokens', lambda _: 0)
    goal = Goal('Gain tokens', who, who, 1, 'gain',
                {False: [Condition('token target', 'tokens', who, total)]},
                None, None, None, None, None, None, [], graph,
                'Basic Needs', {'tokens': total})
    controller.queue_plan_request(PlanRequest(who.uuid, goal, extra_actions=actions or (
        Action('Gain', [], [{'targets': ['initiator'], 'attribute': 'tokens', 'change_value': 1}],
               graph_manager=graph),
    )))
'''


class RecoveryWorld(FreshPythonTestCase):
    visual = False

    def run_world(self, source):
        world = WORLD_SETUP.replace("'headless': True", "'headless': False") if self.visual else WORLD_SETUP
        self.run_python(
            world + "\ntry:\n" + textwrap.indent(SETUP + textwrap.dedent(source), "    ")
            + "\nfinally:\n    controller.close()\n"
        )


class TestCoreRecovery(RecoveryWorld):
    def test_coherent_partial_write_is_isolated_and_never_replayed(self):
        self.run_world('''
other = second_actor()
partial = Action('Partial', [], [
    {'targets': ['initiator'], 'attribute': 'tokens', 'change_value': 1},
    {'targets': ['initiator'], 'attribute': 'late_field', 'change_value': 1},
], cost=.1, graph_manager=graph)
replacement = Action('Alternative', [], [
    {'targets': ['initiator'], 'attribute': 'tokens', 'change_value': 1},
], cost=.2, graph_manager=graph)
gain(actor, 2, (partial, replacement))
gain(other)
original = graph.update_node_attribute
def fail_late(node, field, value):
    original(node, field, value)
    if field == 'late_field':
        raise OSError('the later write failed')
with patch.object(graph, 'update_node_attribute', side_effect=fail_late):
    controller.update_game_state(1)
assert actor.tokens == graph.G.nodes[actor]['tokens'] == 1
assert not hasattr(actor, 'late_field') and 'late_field' not in graph.G.nodes[actor]
assert other.tokens == graph.G.nodes[other]['tokens'] == 1
resolver = controller.action_resolver
first, other_result = resolver.execution_history
assert [first['success'], other_result['success']] == [False, True]
fault = next(item for item in controller.get_recovery_status()['history']
             if item['attempt_id'] == first['attempt_id'])
assert fault['scope'] == 'actor' and fault['cause'][0]['type'] == 'OSError'
assert 'the later write failed' in fault['cause'][0]['detail']
controller.update_game_state(1)
assert actor.tokens == 1  # The replacement is installed, not executed on this tick.
controller.update_game_state(1)
assert actor.tokens == graph.G.nodes[actor]['tokens'] == 2
assert [row['action_name'] for row in resolver.execution_history if row['character_id'] == actor.uuid] == [
    'Partial', 'Alternative',
]
assert len({row['attempt_id'] for row in resolver.execution_history}) == len(resolver.execution_history)
assert [m.description for m in actor.recall_recent_memories()
        if m.description.startswith('Performed action: ')] == ['Performed action: Alternative']
assert controller.game_statistics['actions_failed'] == 1
assert controller.game_statistics['actions_executed'] == sum(row['success'] for row in resolver.execution_history)
assert controller.game_statistics['errors_recovered'] == 1
assert any(item['incident_id'] == fault['incident_id'] and item['disposition'] == 'recovered'
           for item in controller.get_recovery_status()['history'])
assert controller.get_recovery_status()['state'] == 'trusted'
print({'case': 'partial', 'actor_tokens': actor.tokens, 'other_tokens': other.tokens,
       'failed_then_recovered': fault['incident_id'], 'failed_attempts': 1})
''')

    def test_failed_autonomous_choice_parks_until_explicit_admission(self):
        self.run_world('''
actor.use_llm_decisions = True
choice = Action('Partial choice', [], [{'targets': ['initiator'], 'attribute': 'energy', 'change_value': 3}],
                graph_manager=graph)
def partial(action, subject):
    assert action.execute(subject, graph)
    return False
with (
    patch.object(controller.strategy_manager, 'decide_action_with_llm', return_value=[choice]) as select,
    patch.object(controller, '_invoke_action_execute', side_effect=partial) as invoke,
):
    for _ in range(5):
        controller.update_game_state(1)
    select.assert_called_once()
    invoke.assert_called_once()
assert actor.energy == graph.G.nodes[actor]['energy'] == 23
gain(actor)
controller.update_game_state(1)
assert actor.tokens == 1
assert controller.get_recovery_status()['state'] == 'trusted'
''')

    def test_same_tick_integrity_failure_does_not_run_the_next_actor(self):
        self.run_world('''
other = second_actor()
gain(actor)
gain(other)
handler = controller.event_handler
resolver = controller.action_resolver
real_invoke = controller._invoke_action_execute
invoked = []
def diverge(action, subject):
    invoked.append(subject.uuid)
    result = real_invoke(action, subject)
    if subject is actor:
        subject.tokens = 0
    return result
with patch.object(controller, '_invoke_action_execute', side_effect=diverge):
    controller.update_game_state(1)
    assert invoked == [actor.uuid], invoked
    halted_time = controller._planning_time
    controller.update_game_state(10)
    assert controller._planning_time == halted_time
    assert invoked == [actor.uuid]
status = controller.get_recovery_status()
fault = status["fatal"]
row, = resolver.execution_history
assert status["state"] == "halted" and fault["attempt_id"] == row["attempt_id"]
assert fault["actor_id"] == str(actor.uuid) and "tokens" in fault["reason"]
assert row["failure_kind"] == "verification_mismatch"
assert controller.game_statistics["actions_failed"] == 1
assert controller.game_statistics["actions_executed"] == 0
assert controller.get_plan_execution_state(other)["pending"] == ("explicit",)
assert graph.G.nodes[actor]["tokens"] == 1 and actor.tokens == 0
assert graph.G.nodes[other]["tokens"] == other.tokens == 0
assert controller.graph_manager is graph and controller.event_handler is handler
print({'case': 'integrity_halt', 'graph': graph.G.nodes[actor]['tokens'], 'actor': actor.tokens,
       'other_tokens': other.tokens, 'logical_time': halted_time, 'incident': fault['incident_id']})
''')

    def test_existing_strategy_is_not_a_successful_recovery(self):
        self.run_world('''
original = controller.strategy_manager
assert controller.recovery_manager.attempt_recovery("strategy_manager") is False
assert controller.strategy_manager is original
assert controller.game_statistics["errors_recovered"] == 0
assert controller.get_recovery_status()["state"] == "trusted"
''')

    def test_same_graph_strategy_swap_cannot_clear_queued_requests(self):
        self.run_world('''
gain(actor)
old_strategy = controller.strategy_manager
retained = controller.get_plan_execution_state(actor)
request = old_strategy.create_daily_request(actor)
controller.strategy_manager = type(old_strategy)(graph_manager=graph, use_llm=False)
assert not controller.process_character_turn(actor)
assert not controller.queue_plan_request(request)
controller.update_game_state(1)
assert controller._planning_time == 0
assert controller.get_plan_execution_state(actor) == retained
assert controller.get_recovery_status()["state"] == "halted"
''')

    def test_removed_next_actor_cannot_update_or_lose_its_request(self):
        self.run_world('''
other = second_actor()
gain(actor)
gain(other)
real_invoke = controller._invoke_action_execute
def lose_actor(action, subject):
    result = real_invoke(action, subject)
    if subject is actor:
        graph.world_state.remove_node(other)
    return result
with (
    patch.object(controller, '_invoke_action_execute', side_effect=lose_actor) as invoke,
    patch.object(controller, '_update_character', wraps=controller._update_character) as update,
):
    controller.update_game_state(1)
    assert invoke.call_count == update.call_count == 1
    assert update.call_args.args[0] is actor
assert controller.get_plan_execution_state(other)["pending"] == ("explicit",)
assert controller.get_recovery_status()["state"] == "halted"
''')

    def test_split_read_and_write_graphs_prevent_admission_and_execution(self):
        self.run_world('''
from runtime_recovery import WorldIntegrityError
gain(actor)
request = controller.strategy_manager.create_daily_request(actor)
graph.world_state.graph = graph.G.copy()
assert graph.world_state.graph is not graph.G
assert not controller.queue_plan_request(request)
with patch.object(controller, '_invoke_action_execute') as invoke:
    controller.update_game_state(1)
    invoke.assert_not_called()
assert controller._planning_time == 0
assert controller.get_plan_execution_state(actor)["pending"] == ("explicit",)
try:
    apply_attribute_change(actor, graph, 'energy', lambda energy: energy + 2)
except WorldIntegrityError:
    pass
else:
    raise AssertionError("Scalar writer accepted a split authoritative graph")
assert actor.energy == graph.G.nodes[actor]['energy'] == graph.world_state.graph.nodes[actor]['energy'] == 20
''')

    def test_fatal_scheduled_callback_stops_the_current_tick(self):
        self.run_world('''
from types import SimpleNamespace

request = controller.strategy_manager.create_daily_request(actor)
manager = controller.gametime_manager
faults = []
entered = []
before_halt_energy = []

def energy():
    return actor.energy, graph.G.nodes[actor]['energy']

def refuse_admission():
    entered.append('first')
    before_halt_energy.append(energy())
    graph.world_state.graph = graph.G.copy()
    assert not controller.queue_plan_request(request)
    faults.append(controller.get_recovery_status()['fatal'])
    assert faults[-1]['reason'] == 'Authoritative graph binding changed'

def later_behavior():
    entered.append('second')
    actor.energy += 7

for callback in (refuse_admission, later_behavior):
    manager.add_scheduled_behavior(SimpleNamespace(check_calendar=callback))

map_stub = SimpleNamespace(update=lambda dt: None, buildings=[{'name': 'farm'}])
animation = SimpleNamespace(update=lambda dt: None)
with (
    patch.object(controller, 'map_controller', map_stub),
    patch.object(controller, 'animation_system', animation),
    patch.object(animation, 'update') as animate,
    patch.object(controller.building_manager, 'process_production') as produce,
    patch.object(controller, '_update_feature_systems') as features,
):
    controller.update_game_state(1)
    assert entered == ['first'], entered
    assert energy() == before_halt_energy[0]
    assert controller.get_recovery_status()['fatal'] == faults[0]
    assert controller._planning_time == 1
    controller.update_game_state(1)
    assert controller._planning_time == 1
    assert entered == ['first'], entered
    assert energy() == before_halt_energy[0]
    assert controller.get_recovery_status()['fatal'] == faults[0]
    animate.assert_not_called()
    produce.assert_not_called()
    features.assert_not_called()
print({'callbacks': entered, 'energy_before': before_halt_energy[0], 'energy_after': energy(),
       'fatal': faults[0]['reason'],
       'tick_after_second_update': controller._planning_time})
''')

    def test_late_tick_dispatch_revalidates_after_normal_returns(self):
        order = ('animation', 'first farm', 'second farm', 'weather', 'social', 'quest')
        for phase in ('animation', 'first farm', 'weather', 'social', 'quest', None):
            with self.subTest(phase=phase):
                self.run_world(f'''
from types import SimpleNamespace

fault_phase = {phase!r}
order = {order!r}
entered = []

def dispatch(name):
    entered.append(name)
    if name == fault_phase:
        graph.world_state.graph = graph.G.copy()

map_stub = SimpleNamespace(update=lambda dt: None, buildings=[
    {{'name': 'first farm'}}, {{'name': 'second farm'}},
])
animation = SimpleNamespace(update=lambda dt: dispatch('animation'))
with (
    patch.object(controller, 'map_controller', map_stub),
    patch.object(controller, 'animation_system', animation),
    patch.object(controller.building_manager, 'process_production',
                 side_effect=lambda name, kind, tick: dispatch(name)),
    patch.object(controller, 'implement_weather_system', side_effect=lambda: dispatch('weather')),
    patch.object(controller, '_update_social_relationships', side_effect=lambda dt: dispatch('social')),
    patch.object(controller, '_update_quest_timers', side_effect=lambda dt: dispatch('quest')),
):
    controller.update_game_state(1)
status = controller.get_recovery_status()
expected = order if fault_phase is None else order[:order.index(fault_phase) + 1]
assert tuple(entered) == expected, entered
if fault_phase is None:
    assert status['state'] == 'trusted', status
else:
    assert status['state'] == 'halted', status
    assert status['fatal']['reason'] == 'Authoritative graph binding changed', status
''')

    def test_event_callback_binding_change_stops_before_the_next_occurrence(self):
        self.run_world('''
handler = controller.event_handler
def occurrence(name, importance):
    return {"name": name, "type": "custom", "importance": importance,
            "participants": [actor], "effects": [{"type": "attribute_change",
                "targets": ["participants"], "attribute": "energy", "change_value": 1, "operator": "add"}]}
first, later = occurrence("Break authority", 9), occurrence("Still queued", 6)
handler.add_event(first)
handler.add_event(later)
apply = handler.effect_dispatcher.apply_effect
def split_after_effect(*args, **kwargs):
    result = apply(*args, **kwargs)
    graph.world_state.graph = graph.G.copy()
    return result
with patch.object(handler.effect_dispatcher, "apply_effect", side_effect=split_after_effect) as apply_spy:
    controller.update_game_state(1)
    apply_spy.assert_called_once()
assert [event for event in handler.events if isinstance(event, dict)] == [later]
assert actor.energy == graph.G.nodes[actor]['energy'] == 21
fault = controller.get_recovery_status()["fatal"]
assert fault["phase"] == "events" and fault["event_name"] == first["name"]
assert not controller.action_resolver.execution_history
''')

    def test_failed_event_restoration_stops_dispatch_without_replay(self):
        self.run_world('''
from effect_schema import EffectType

def occurrence(name, field, delta):
    return {"name": name, "type": "custom", "participants": [actor], "effects": [
        {"type": EffectType.ATTRIBUTE_CHANGE.value, "targets": ["participants"],
         "attribute": field, "change_value": delta, "operator": "add"},
    ]}

handler = controller.event_handler
completed = occurrence("Completed", "hunger_level", 1)
broken = occurrence("Broken", "energy", 5)
pending = occurrence("Pending", "energy", 3)
completed["importance"], broken["importance"], pending["importance"] = (9, 8, 7)
for item in (completed, broken, pending):
    handler.add_event(item)

start_hunger = actor.hunger_level
start_energy = actor.energy
real_write = graph.update_node_attribute
real_set = Character.__setattr__
restoring = False
def fail_write(node, field, value):
    global restoring
    real_write(node, field, value)
    if field == "energy":
        restoring = True
        raise OSError("controlled event write")
def refuse_restore(subject, field, value):
    if restoring and subject is actor and field == "energy" and value == start_energy:
        raise RuntimeError("controlled restore failure")
    return real_set(subject, field, value)
with (
    patch.object(graph, "update_node_attribute", side_effect=fail_write),
    patch.object(Character, "__setattr__", refuse_restore),
):
    controller.update_game_state(1)
assert [item for item in handler.events if isinstance(item, dict)] == [pending]
assert actor.hunger_level == graph.G.nodes[actor]["hunger_level"] == start_hunger + 1
assert not controller.action_resolver.execution_history
fault = controller.get_recovery_status()["fatal"]
assert fault["phase"] == "events" and fault["event_name"] == "Broken" and fault["event_id"]
assert [entry["name"] for entry in fault["settled_events"]] == ["Completed"]
assert any("controlled event write" in cause["detail"] for cause in fault["cause"])
assert any("controlled restore failure" in cause["detail"] for cause in fault["cause"])
controller.update_game_state(1)
assert [item for item in handler.events if isinstance(item, dict)] == [pending]
assert actor.hunger_level == start_hunger + 1
print({'case': 'event_stop', 'completed': [entry['name'] for entry in fault['settled_events']],
       'faulted': fault['event_name'], 'queued': pending['name']})
''')

    def test_missing_live_handler_does_not_drain_or_save(self):
        self.run_world('''
import tempfile
from pathlib import Path
gain(actor)
queued = {"name": "Held", "type": "new_day", "participants": [actor]}
controller.events.append(queued)
controller.event_handler = None
controller.update_game_state(1)
assert controller._planning_time == 0
assert controller.events == [queued]
assert controller.get_recovery_status()["safe_actions"] == ("export_diagnostics", "quit")
assert not controller._run_selected_action(Action("No", [], [], graph_manager=graph), actor)
assert not controller._stage_action_sequence(actor, (Action("No", [], []),))
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "diagnostics.json"
    assert not controller.save_game_state(str(path)) and not path.exists()
    assert not controller.checkpoint_manager.create_checkpoint()
    checkpoints = controller.checkpoint_manager
    checkpoints.enable_auto_checkpoint(True)
    assert not checkpoints.should_checkpoint(checkpoints.last_checkpoint_time + checkpoints.checkpoint_interval)
    assert not controller.load_game_state(str(path))
    assert controller.export_recovery_diagnostics(path)
    contents = path.read_text()
    assert "halted" in contents and "Live event handler" in contents
    assert not controller.export_recovery_diagnostics(path)
    assert path.read_text() == contents
assert controller.get_recovery_status()["state"] == "halted"
''')

    def test_stale_actor_binding_blocks_direct_save_before_a_tick(self):
        self.run_world('''
import tempfile
from pathlib import Path
gain(actor)
graph.world_state.remove_node(actor)
with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "state.json"
    assert not controller.save_game_state(path) and not path.exists()
assert controller._planning_time == 0
assert actor.uuid in controller._plan_records
assert controller.get_recovery_status()["fatal"]["phase"] == "bindings"
''')


RENDERED_NOTICE = '''
import pygame

def rendered_notice():
    lines = []
    real_font = pygame.font.Font

    class ObservedFont:
        def __init__(self, *args):
            self.font = real_font(*args)

        def render(self, text, *args):
            lines.append(text)
            return self.font.render(text, *args)

    before = controller.get_recovery_status()
    with patch.object(pygame.font, 'Font', ObservedFont):
        controller._render_recovery_notice()
    assert controller.get_recovery_status() == before, 'drawing changed recovery history'
    return ' '.join(lines)
'''


class TestVisualRecovery(RecoveryWorld):
    visual = True

    def test_actor_notice_names_beta_and_follows_the_blocked_shelter_plan(self):
        from tests.test_tiny_gameplay_controller_event_processing import TestEventActorExecution

        TestEventActorExecution.run_village(self, RENDERED_NOTICE + '''
from actions import Condition
from tiny_characters import Goal
from tiny_strategy_manager import PlanRequest

for villager in (beta, gamma):
    set_value(villager, 'energy', 60)
controller.events.append(shelter_payload('Shelter for two', participants=[beta, gamma]))
invoke = controller._invoke_action_execute

def refuse_beta(action, villager):
    return False if villager is beta and action.name == 'Take Shelter' else invoke(action, villager)

with patch.object(controller, '_invoke_action_execute', refuse_beta):
    controller.update_game_state(1)
assert controller.get_plan_execution_state(beta)['phase'] == 'RECOVERING'
waiting = rendered_notice()
assert [(row['character_name'], row['success']) for row in history] == [('Beta', False), ('Gamma', True)]
assert controller.ui_panels['event_notifications'].notification_queue[-1]['message'] == 'Gamma completed: Take Shelter'
controller.update_game_state(1)
assert controller.get_plan_execution_state(beta)['phase'] == 'BLOCKED'
blocked = rendered_notice()
assert 'blocked' in blocked.lower() and 'waiting' not in blocked.lower(), blocked
assert 'Beta' in waiting and 'Beta' in blocked and 'Gamma' not in blocked, (waiting, blocked)
assert 'waiting' in waiting.lower(), waiting
assert len(history) == 2 and not action_memories(beta)
assert observed(gamma) == (70, 90, 70, 90)

# A different, already-satisfied request must not mark the old recovery complete.
urgent = Goal('Check energy', beta, beta, 1, 'urgent',
              {False: [Condition('current energy', 'energy', beta, 60)]},
              None, None, None, None, None, None, [], graph, 'Basic Needs', {'energy': 60})
assert controller.queue_plan_request(PlanRequest(beta.uuid, urgent, source='urgent', priority=(99, 0)))
controller.update_game_state(1)
assert controller.get_plan_execution_state(beta)['source'] == 'urgent'
queued = rendered_notice()
assert 'Beta' in queued and 'queued' in queued.lower(), queued
assert 'already satisfies' not in queued, queued
print({'waiting': waiting, 'blocked': blocked, 'preempted': queued})
''', visual=True)

    def test_actor_notice_distinguishes_planned_recovery_from_verified_progress(self):
        self.run_world(RENDERED_NOTICE + '''
actions = [Action(name, [], [{'targets': ['initiator'], 'attribute': 'tokens', 'change_value': 1}],
                  cost=cost, graph_manager=graph)
           for name, cost in (('Primary', .1), ('Backup', .2))]
gain(actor, actions=actions)
invoke = controller._invoke_action_execute
with patch.object(controller, '_invoke_action_execute',
                  lambda action, subject: False if action is actions[0] else invoke(action, subject)):
    controller.update_game_state(1)
    controller.update_game_state(1)
    assert controller.get_plan_execution_state(actor)['phase'] == 'RUNNING'
    assert actor.tokens == 0 and controller.game_statistics['errors_recovered'] == 0
    planned = rendered_notice()
    assert 'planned' in planned.lower() and 'verified progress' not in planned, planned
    assert actor.name in planned
    controller.update_game_state(1)
assert actor.tokens == graph.G.nodes[actor]['tokens'] == 1
assert [(row['action_name'], row['success']) for row in controller.action_resolver.execution_history] == [
    ('Primary', False), ('Backup', True)]
recovered = rendered_notice()
assert 'verified progress' in recovered and actor.name in recovered, recovered
assert controller.game_statistics['errors_recovered'] == 1
print({'planned': planned, 'verified': recovered})
''')

    def test_draw_retry_succeeds_only_after_real_presentation(self):
        self.run_world('''
renderer = controller.map_controller
resolver = controller.action_resolver
handler = controller.event_handler
real_draw = renderer.render
with patch.object(renderer, "render", side_effect=OSError("lost presentation")) as failed:
    controller.render()
    controller.render()
    assert failed.call_count == 1
assert controller.get_recovery_status()["safe_actions"] == ("retry_draw",)
with patch.object(renderer, "render", wraps=real_draw) as draw:
    assert controller._force_system_recovery()
    draw.assert_called_once()
assert controller.get_recovery_status()["state"] == "trusted"
assert controller.game_statistics["errors_recovered"] == 1
assert not controller._force_system_recovery()
assert controller.map_controller is renderer and controller.action_resolver is resolver
assert controller.event_handler is handler and controller.graph_manager is graph
''')

    def test_draw_retry_is_bounded_without_rebuilding(self):
        self.run_world('''
renderer = controller.map_controller
with patch.object(renderer, "render", side_effect=OSError("still broken")) as draw:
    controller.render()
    for _ in range(7):
        assert not controller._force_system_recovery()
        controller.render()
    assert draw.call_count == 4  # One failure and three deliberate retries.
status = controller.get_recovery_status()
assert status["state"] == "degraded" and not status["safe_actions"]
assert status["history"][-1]["disposition"] == "exhausted"
assert controller.map_controller is renderer
assert controller.game_statistics["errors_recovered"] == 0
''')

    def test_halted_inputs_keep_only_diagnostics_and_quit(self):
        self.run_world('''
import pygame
controller._halt_runtime("test", "Controlled integrity fault")
with (
    patch.object(controller, "export_recovery_diagnostics", create=True, return_value=True) as export,
    patch.object(controller.map_controller, "handle_event") as mouse,
    patch.object(controller, "save_game_state", return_value=False) as save,
    patch.object(controller, "_reset_characters") as reset,
):
    for key in (pygame.K_SPACE, pygame.K_s, pygame.K_r, pygame.K_F5, pygame.K_l, pygame.K_d):
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
    pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(10, 10)))
    controller.handle_events()
    export.assert_called_once()
    mouse.assert_not_called()
    save.assert_not_called()
    reset.assert_not_called()
assert controller.running and controller.get_recovery_status()["state"] == "halted"
with patch.object(controller.map_controller, "render") as draw:
    controller.render()
    draw.assert_not_called()
pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE))
controller.handle_events()
assert not controller.running
''')
