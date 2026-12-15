"""Actual goal-bearing execution through the live simulation update boundary."""
import textwrap
from tests.test_graph_initialization import FreshPythonTestCase
from tests.test_goap_graph_contracts import WORLD_SETUP


class TestActivePlanExecution(FreshPythonTestCase):
    def run_world(self, source, *, with_neighbor=False, with_second_neighbor=False):
        setup = WORLD_SETUP
        if with_neighbor:
            setup = setup.replace("'count': 1", "'count': 2").replace(
                "'job': 'unemployed', 'energy': 20}]}",
                "'job': 'unemployed', 'energy': 20}, "
                "{'name': 'Neighbor', 'age': 31, 'job': 'unemployed', 'energy': 20}]}",
            )
        if with_second_neighbor:
            setup = setup.replace("'count': 2", "'count': 3").replace(
                "'name': 'Neighbor', 'age': 31, 'job': 'unemployed', 'energy': 20}]}",
                "'name': 'Neighbor', 'age': 31, 'job': 'unemployed', 'energy': 20}, "
                "{'name': 'Third', 'age': 32, 'job': 'unemployed', 'energy': 20}]}",
            )
        return self.run_python(setup + '\ntry:\n' + textwrap.indent('''
character = next(iter(controller.characters.values()))
from actions import apply_attribute_change
from unittest.mock import patch
strategy = controller.strategy_manager
controller.weather_system['current_weather'] = 'clear'
def set_value(name, value):
    return apply_attribute_change(character, graph, name, lambda _: value)
def full_goal(attribute, value):
    return Goal('Tick goal', character, character, 1, 'tick goal',
        {False: [Condition('tick target', attribute, character, value)]},
        None, None, None, None, None, None, [], graph, 'Basic Needs',
        {attribute: value})
''' + textwrap.dedent(source), '    ') + '\nfinally:\n    controller.close()\n')

    def test_legacy_decisions_stage_executables_in_order_on_real_ticks(self):
        self.run_world('''
from collections import UserDict
from types import SimpleNamespace

set_value('tokens', 0)
class LegacyAction:
    def __init__(self, name, delta, actor=None):
        self.name, self.delta, self.character_id = name, delta, actor
        # The legacy resolver treats this list as a malformed mapping. Admission
        # must retain the executable rather than substituting a fallback.
        self.preconditions = ['owned by the action']
    def execute(self, character=None, graph_manager=None):
        apply_attribute_change(character, graph_manager, 'tokens', lambda value: value + self.delta)
        return True

def native(name, delta, actor=None):
    return Action(name, [], [{'targets': ['initiator'], 'attribute': 'tokens',
                              'change_value': delta}], initiator=actor, graph_manager=graph)
def actor_rows():
    return [r for r in controller.action_resolver.execution_history if r['character_id'] == character.uuid]
def run(decision, steps, *, explicit_state=False):
    previous_rows = len(actor_rows())
    initial = character.tokens
    accepted = controller.apply_decision(decision, None) if explicit_state else controller.apply_decision(decision)
    assert accepted is True
    assert character.tokens == initial and len(actor_rows()) == previous_rows
    assert len(controller.get_plan_execution_state(character)['pending']) == 1
    for index, (name, delta) in enumerate(steps):
        controller.update_game_state(1)
        assert character.tokens == graph.G.nodes[character]['tokens'] == initial + sum(x[1] for x in steps[:index+1])
        assert [r['action_name'] for r in actor_rows()[previous_rows:]] == [x[0] for x in steps[:index+1]]
        assert actor_rows()[-1]['success']

run(native('Native single', 1, character), [('Native single', 1)])
run(LegacyAction('Legacy single', 2, str(character.uuid)), [('Legacy single', 2)])
run([native('List first', 3, character.name), LegacyAction('List second', 4)],
    [('List first', 3), ('List second', 4)])
run(UserDict(actions=[native('Mapping first', 5), LegacyAction('Mapping second', 6)],
             character=str(character.uuid)), [('Mapping first', 5), ('Mapping second', 6)], explicit_state=True)
run(SimpleNamespace(actions=(LegacyAction('Object first', 7), native('Object second', 8)),
                    character=character), [('Object first', 7), ('Object second', 8)])
run({'actions': [LegacyAction('Inferred mapping', 9, character.uuid)]}, [('Inferred mapping', 9)])
run(SimpleNamespace(actions=[native('Inferred object', 10, character)]), [('Inferred object', 10)])
''')

    def test_legacy_executable_wrapper_stages_children_not_wrapper(self):
        self.run_world('''
from actions import CompositeAction
set_value('tokens', 0)
def step(name, amount):
    return Action(name, [], [{'targets':['initiator'], 'attribute':'tokens', 'change_value':amount}],
                  graph_manager=graph)
class Wrapper:
    def __init__(self):
        self.character = character
        self.actions = [step('Child one', 2), step('Child two', 3)]
        self.calls = 0
    def execute(self, character=None, graph_manager=None):
        self.calls += 1
        raise AssertionError('The wrapper must not execute')

wrapper = Wrapper()
assert controller.apply_decision(wrapper) is True
assert wrapper.calls == 0 and character.tokens == 0
assert len(controller.get_plan_execution_state(character)['pending']) == 1
controller.update_game_state(1)
assert character.tokens == graph.G.nodes[character]['tokens'] == 2
controller.update_game_state(1)
assert character.tokens == graph.G.nodes[character]['tokens'] == 5
assert wrapper.calls == 0
assert [row['action_name'] for row in controller.action_resolver.execution_history] == ['Child one', 'Child two']
bare = CompositeAction()
bare.initiator = character
bare.actions = [step('Composite child', 4)]
assert controller.apply_decision(bare) is True
controller.update_game_state(1)
assert character.tokens == graph.G.nodes[character]['tokens'] == 9
assert controller.action_resolver.execution_history[-1]['action_name'] == 'Composite child'
''')

    def test_legacy_executable_character_binding_and_conflict(self):
        self.run_world('''
neighbor = next(actor for actor in controller.characters.values() if actor is not character)
set_value('tokens', 0)
apply_attribute_change(neighbor, graph, 'tokens', lambda _: 0)
class BoundAction:
    name = 'Bound action'
    def __init__(self, actor):
        self.character, self.calls = actor, 0
    def execute(self, character=None, graph_manager=None):
        self.calls += 1
        apply_attribute_change(self.character, graph_manager, 'tokens', lambda value: value + 1)
        return True

standalone = BoundAction(character)
assert controller.apply_decision(standalone) is True
assert standalone.calls == 0
controller.update_game_state(1)
assert standalone.calls == 1
assert character.tokens == graph.G.nodes[character]['tokens'] == 1

conflicting = BoundAction(neighbor)
before_nodes = [(node, dict(data)) for node, data in graph.G.nodes(data=True)]
before_edges = [(source, target, key, dict(data)) for source, target, key, data in graph.G.edges(keys=True, data=True)]
before_actors = [(actor.energy, actor.tokens) for actor in (character, neighbor)]
before_queues = [controller.get_plan_execution_state(actor) for actor in (character, neighbor)]
before_history = list(controller.action_resolver.execution_history)
assert controller.apply_decision({'character': character, 'actions': [conflicting]}) is False
assert conflicting.calls == 0
assert [(actor.energy, actor.tokens) for actor in (character, neighbor)] == before_actors
assert [controller.get_plan_execution_state(actor) for actor in (character, neighbor)] == before_queues
assert controller.action_resolver.execution_history == before_history
assert [(node, dict(data)) for node, data in graph.G.nodes(data=True)] == before_nodes
assert [(source, target, key, dict(data)) for source, target, key, data in graph.G.edges(keys=True, data=True)] == before_edges
''', with_neighbor=True)

    def test_legacy_admission_rejects_nested_composites_and_plans(self):
        self.run_world('''
from actions import CompositeAction
from tiny_goap_system import Plan
set_value('tokens', 0)
def step(name):
    return Action(name, [], [{'targets':['initiator'], 'attribute':'tokens', 'change_value':1}],
                  initiator=character, graph_manager=graph)
good = step('Flat step')
composite = CompositeAction()
composite.initiator = character
composite.actions = [step('Nested composite one'), step('Nested composite two')]
plan = Plan('Nested plan', graph_manager=graph)
plan.character_id = character.uuid
plan.add_action(step('Nested plan one'))
plan.add_action(step('Nested plan two'))
before_node = dict(graph.G.nodes[character])
before_queue = controller.get_plan_execution_state(character)
before_history = list(controller.action_resolver.execution_history)
for decision in (plan, [good, plan], [good, composite],
                 {'character': character, 'actions': [good, plan]},
                 {'character': character, 'actions': [good, composite]}):
    assert controller.apply_decision(decision) is False
    assert controller.get_plan_execution_state(character) == before_queue
    assert controller.action_resolver.execution_history == before_history
    assert character.tokens == 0 and dict(graph.G.nodes[character]) == before_node
''')

    def test_legacy_admission_rejects_invalid_or_mixed_actors_atomically(self):
        self.run_world('''
from copy import copy
from types import SimpleNamespace
neighbor = next(actor for actor in controller.characters.values() if actor is not character)
stale = copy(character)
def action(actor):
    return Action('Attempt', [], [{'targets':['initiator'], 'attribute':'energy', 'change_value':1}],
                  initiator=actor, graph_manager=graph)
good, other, obsolete = action(character), action(neighbor), action(stale)
conflicting = action(character)
conflicting.character_id = neighbor.uuid
for decision in (
    None, [], {}, {'actions': []}, {'actions': good, 'character': character},
    {'actions': [good, None]}, {'actions': [good, {'name':'Rest'}]},
    {'actions': [good, 'Rest']}, {'actions': [action(None)]},
    [good, other], [conflicting], {'character': neighbor, 'actions': [good]},
    {'actions': [good, action('missing villager')]},
    {'character': character, 'actions': [good, obsolete]},
    SimpleNamespace(character=character, actions=[good, SimpleNamespace(execute=1)]),
):
    assert controller.apply_decision(decision) is False, repr(decision)
    assert controller.get_plan_execution_state(character)['pending'] == ()
    assert controller.get_plan_execution_state(neighbor)['pending'] == ()
    assert not controller.action_resolver.execution_history
assert controller.apply_decision({'type':'event_response', 'event_id':'festival', 'response':'join'}) is None
assert controller.get_plan_execution_state(character)['pending'] == ()
''', with_neighbor=True)

    def test_social_scoring_uses_mean_outgoing_strength_and_real_motive_units(self):
        self.run_world('''
from tiny_utility_functions import calculate_importance
others = [actor for actor in controller.characters.values() if actor is not character]
neighbor, third = others
for actor in others:
    for source, target in ((character, actor), (actor, character)):
        if graph.G.has_edge(source, target):
            for key in list(graph.G[source][target]):
                graph.G.remove_edge(source, target, key)
for key, value in (('health_status', 80), ('hunger_level', 30), ('social_wellbeing', 40)):
    set_value(key, value)
character.motives.social_wellbeing_motive.score = 8
planner = strategy.goap_planner
social = full_goal('energy', 100)
social.goal_type = 'Social'
basic = full_goal('energy', 100)
basic.goal_type = 'basic'
def score(goal):
    return planner.evaluate_goal_importance(character, goal, graph)
base, basic_base = score(social), score(basic)
# Reverse and unrelated edges must not influence this actor's social score.
graph.G.add_edge(neighbor, character, key='character_character', type='character_character', strength=1.)
graph.G.add_edge(character, neighbor, key='unrelated', type='unrelated', strength=1.)
assert math.isclose(score(social), base) and math.isclose(score(basic), basic_base)
graph.G.add_edge(character, neighbor, key='character_character', type='character_character',
                 strength=25, strength_scale=100)
one = score(social)
expected = calculate_importance(health=.8, hunger=.3, social_needs=.4,
    current_activity=character.current_activity, social_factor=.25,
    event_participation_factor=0, goal_importance=.5*.4 + .3*.25 + .2*.8)
assert math.isclose(one, expected, abs_tol=1e-9)
assert math.isclose(one - base, 1.4*.25, abs_tol=1e-9)
assert math.isclose(score(basic), basic_base)
graph.G.add_edge(character, third, key='character_character', type='character_character',
                 strength=.75, strength_scale=1)
assert math.isclose(score(social) - base, 1.4*.5, abs_tol=1e-9)
assert math.isclose(score(basic), basic_base)
assert 'total_relationships' in graph.analyze_character_relationships(character)
assert neighbor in graph.retrieve_characters_relationships(character)
''', with_neighbor=True, with_second_neighbor=True)

    def test_registered_native_event_does_not_break_goal_refresh_on_tick(self):
        self.run_world('''
from datetime import datetime
from tiny_event_handler import Event
planner = strategy.goap_planner
goal = full_goal('energy', 100)
goal.goal_type = 'Social'
goal.evaluate_utility_function = planner.evaluate_goal_importance
character.goals = [(0, goal)]
before = goal.evaluate_utility()
event = Event('Registered festival', datetime.now(), 'festival', 5, 0,
              action_system=controller.action_system)
graph.add_event_node(event)
assert event in graph.events.values() and event.is_active is False
assert math.isclose(goal.evaluate_utility(), before)
updates = []
update_goals = controller._update_character_goals
def record_update(actor):
    result = update_goals(actor)
    updates.append((actor, result))
    return result
with patch.object(controller, '_update_character_goals', side_effect=record_update):
    controller.update_game_state(.5)
assert any(actor is character and result is True for actor, result in updates)
assert not controller.get_recovery_status()['fatal']
''', with_neighbor=True)

    def test_subsecond_update_does_not_execute(self):
        self.run_world('''
before = controller.game_statistics['actions_executed']
controller.update_game_state(.1)
assert controller.game_statistics['actions_executed'] == before, 'action before interval'
assert character.energy == graph.G.nodes[character]['energy'] == 20
''')

    def test_fixed_goal_rest_work_across_intervals(self):
        self.run_world('''
set_value('job', 'Baker')
set_value('wealth_money', 5)
set_value('energy', 10)
from tiny_gameplay_controller import _ticks_ms
quest = {'name':'Baker practice', 'type':'skill', 'progress':0, 'target':100,
         'assigned_time':_ticks_ms()}
controller.quest_system = {'active_quests': {character.uuid:[quest]}}
from tiny_strategy_manager import PlanRequest
request = PlanRequest(character.uuid, full_goal('wealth_money', 25), source='test')
controller.queue_plan_request(request)
with patch.object(strategy, 'plan_for_goal', wraps=strategy.plan_for_goal) as planning:
    controller.update_game_state(.5)
    assert planning.call_count == 0
    controller.update_game_state(.5)
    first = controller.get_plan_execution_state(character)
    assert first['cursor'] == 1 and first['phase'] == 'RUNNING', first
    assert character.energy == graph.G.nodes[character]['energy'] == 25
    assert character.wealth_money == 5
    assert quest['progress'] == 0
    controller.update_game_state(1)
    final = controller.get_plan_execution_state(str(character.uuid))
    assert final['phase'] == 'COMPLETE' and final['cursor'] == 2, final
    assert final['goal'] is not None and planning.call_count == 1
assert character.energy == graph.G.nodes[character]['energy'] == 5
assert character.wealth_money == graph.G.nodes[character]['wealth_money'] == 178.08
assert request.goal.check_completion()
assert quest['progress'] == 5
controller.update_game_state(.25)
assert quest['progress'] == 5 and controller.game_statistics['actions_executed'] == 2
print({'trace': ['Rest', 'Work'], 'money': character.wealth_money, 'phase': final['phase'],
       'quest_progress': quest['progress']})
''')

    def test_daily_request_is_pure_and_default_plan_completes(self):
        self.run_world('''
with patch.object(strategy, 'plan_for_goal', wraps=strategy.plan_for_goal) as planning:
    request = strategy.create_daily_request(character)
    assert planning.call_count == 0
controller.queue_plan_request(request)
set_value('current_satisfaction', 0)
from tiny_gameplay_controller import _ticks_ms
quest = {'name':'Practice', 'type':'skill', 'progress':0, 'target':100, 'assigned_time':_ticks_ms()}
controller.quest_system = {'active_quests': {character.uuid:[quest]}}
def credit_memories():
    return [m.description for m in character.recall_recent_memories()
            if m.description.startswith('Performed action: ')]
before_memories = credit_memories()
for index in range(8):
    controller.update_game_state(1)
    status = controller.get_plan_execution_state(character)
    assert status['cursor'] == index + 1, status
assert status['phase'] == 'COMPLETE', status
assert character.energy == graph.G.nodes[character]['energy'] == 80
assert character.current_satisfaction == graph.G.nodes[character]['current_satisfaction'] == 80
rows = controller.action_resolver.execution_history
actions = ['Rest'] * 4 + ['Leisure Activity'] * 4
assert [r['action_name'] for r in rows] == actions
assert len({r['attempt_id'] for r in rows}) == 8
assert all(r['success'] and r['verification'] == 'passed' and r['source'] == 'daily'
           and r['event_origin'] is None and r['character_id'] == character.uuid for r in rows)
assert [r['plan']['cursor'] for r in rows] == list(range(8))
assert all(r['plan']['request_id'] == request.request_id for r in rows)
expected_memories = before_memories + ['Performed action: ' + action for action in actions]
assert credit_memories() == expected_memories and quest['progress'] == 0
before = controller.game_statistics['actions_executed']
assert before == 8 and controller.game_statistics['actions_failed'] == 0
controller.update_game_state(1)
assert controller.game_statistics['actions_executed'] == before and len(rows) == 8
assert credit_memories() == expected_memories
print({'daily_trace':actions, 'success_credits':before, 'memory_delta':8, 'energy':character.energy,
       'satisfaction':character.current_satisfaction, 'phase':status['phase']})
''')

    def test_request_outcomes_and_fixed_goal_are_truthful(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
original = full_goal('energy', 30)
request = PlanRequest(character.uuid, original, source='test')
original.completion_conditions[False][0].satisfy_value = 99
proposal = strategy.plan_request(request)
assert proposal.outcome == 'PLAN' and proposal.actions
set_value('energy', 30)
assert strategy.plan_request(request).outcome == 'SATISFIED'
set_value('tokens', 0)
assert strategy.plan_request(PlanRequest(character.uuid, full_goal('tokens', 1))).outcome == 'NO_PLAN'
assert strategy.plan_request(PlanRequest(character.uuid, full_goal('missing_scalar', 1))).outcome == 'ERROR'
''')

    def test_delayed_update_coalesces_and_pause_preserves_fraction(self):
        self.run_world('''
before = controller.game_statistics['actions_executed']
controller.update_game_state(.5)
controller.paused = True
controller.update_game_state(30)
controller.paused = False
controller.update_game_state(2.75)
assert controller.game_statistics['actions_executed'] == before + 1
assert abs(controller.get_plan_execution_state(character)['accumulator'] - .25) < 1e-9
controller.update_game_state(.74)
assert controller.game_statistics['actions_executed'] == before + 1
controller.update_game_state(.01)
assert controller.game_statistics['actions_executed'] == before + 2
for value in (-1, float('nan'), float('inf')):
    try: controller.update_game_state(value)
    except ValueError: pass
    else: raise AssertionError('invalid dt admitted')
''')

    def test_priority_preempts_and_resumes_with_fresh_plan(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
set_value('job', 'Baker'); set_value('wealth_money', 5); set_value('energy', 10)
ordinary = PlanRequest(character.uuid, full_goal('wealth_money', 25), priority=(1,0), source='ordinary')
urgent = PlanRequest(character.uuid, full_goal('energy', 40), priority=(9,0), source='urgent')
controller.queue_plan_request(ordinary)
controller.queue_plan_request(PlanRequest(character.uuid,full_goal('energy',80),priority=(1,0),source='equal'))
controller.queue_plan_request(PlanRequest(character.uuid,full_goal('energy',95),priority=(0,0),source='lower'))
with (
    patch.object(strategy, 'plan_for_goal', wraps=strategy.plan_for_goal) as planning,
    patch.object(controller, '_run_selected_action',
                 wraps=controller._run_selected_action) as attempts,
):
    controller.update_game_state(1)
    assert character.energy == 25
    assert controller.get_plan_execution_state(character)['source'] == 'ordinary'
    controller.queue_plan_request(urgent)
    controller.update_game_state(.5)
    assert character.energy == 25
    controller.update_game_state(.5)
    assert character.energy == 40
    assert controller.get_plan_execution_state(character)['source'] == 'urgent'
    controller.update_game_state(1)
    status = controller.get_plan_execution_state(character)
    assert status['source'] == 'ordinary' and status['phase'] == 'COMPLETE', status
    assert planning.call_count == 3
    assert status['pending'] == ('equal', 'lower')
assert character.wealth_money == 178.08
first, _, resumed = [call.kwargs.get('context') for call in attempts.call_args_list]
assert first is not None and resumed is not None
assert first.request_id == resumed.request_id == ordinary.request_id
assert first.execution_id == resumed.execution_id
assert (first.revision, first.cursor, resumed.revision, resumed.cursor) == (1, 0, 2, 0)
''')

    def test_failed_generated_action_gets_real_multistep_replacement(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
set_value('job', 'Baker'); set_value('wealth_money', 5); set_value('energy', 10)
controller.queue_plan_request(PlanRequest(character.uuid, full_goal('wealth_money',25)))
invoke = controller._invoke_action_execute
attempts = []
def fail_rest(action, actor):
    attempts.append(action.name)
    return False if action.name == 'Rest' else invoke(action,actor)
with patch.object(controller, '_invoke_action_execute', side_effect=fail_rest):
    controller.update_game_state(1)
    assert controller.get_plan_execution_state(character)['cursor'] == 0
    assert len(attempts) == 1
    for _ in range(3): controller.update_game_state(1)
assert attempts == ['Rest', 'Exercise', 'Work as Baker'], attempts
assert controller.get_plan_execution_state(character)['phase'] == 'COMPLETE'
assert character.wealth_money == graph.G.nodes[character]['wealth_money'] == 178.08
assert controller.game_statistics['actions_failed'] == 1
''')

    def test_no_alternative_blocks_until_cooldown_and_relevant_change(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
set_value('tokens', 0)
action = Action('Gain token', [], [{'targets':['initiator'],'attribute':'tokens','change_value':1}], graph_manager=graph)
controller.queue_plan_request(PlanRequest(character.uuid, full_goal('tokens',1), extra_actions=(action,)))
with patch.object(controller, '_invoke_action_execute', return_value=False):
    controller.update_game_state(1)
controller.update_game_state(1)
assert controller.get_plan_execution_state(character)['phase'] == 'BLOCKED'
with patch.object(strategy, 'plan_request', wraps=strategy.plan_request) as planning:
    for _ in range(6): controller.update_game_state(1)
    assert planning.call_count == 0, planning.call_count
    set_value('unrelated_741', 1)
    controller.update_game_state(1)
    assert planning.call_count == 0, 'unrelated scalar woke blocked plan'
    set_value('tokens', .25)
    controller.update_game_state(1)
    assert planning.call_count == 1
    assert character.__dict__['tokens'] == .25
    controller.update_game_state(1)
assert controller.get_plan_execution_state(character)['phase'] == 'COMPLETE'
assert graph.G.nodes[character]['tokens'] == 1.25
''')

    def test_success_without_effects_is_not_credited(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
set_value('tokens', 0)
action = Action('Gain token', [], [{'targets':['initiator'],'attribute':'tokens','change_value':1}], graph_manager=graph)
controller.queue_plan_request(PlanRequest(character.uuid,full_goal('tokens',1),extra_actions=(action,)))
before = controller.game_statistics['actions_executed']
with patch.object(controller, '_invoke_action_execute', return_value=True) as invoke:
    controller.update_game_state(1)
    assert invoke.call_count == 1
status = controller.get_plan_execution_state(character)
assert status['cursor'] == 0 and status['phase'] == 'RECOVERING', status
assert controller.game_statistics['actions_executed'] == before
assert not status['goal'].check_completion()
row, = controller.action_resolver.execution_history
assert (row.get('returned_success'), row.get('verification'), row.get('failure_kind')) == (
    True, 'mismatch', 'verification_mismatch')
assert not any(m.description.startswith('Performed action: ') for m in character.recall_recent_memories())
''')

    def test_event_requests_are_pure_and_explicit_actor_is_preserved(self):
        self.run_world('''
events = [{'type':'crisis','importance':9,'impact':-10,'participants':[str(character.uuid)]}]
with patch.object(strategy,'plan_for_goal',wraps=strategy.plan_for_goal) as planning:
    requests = strategy.create_event_requests(events,default_subjects=tuple(controller.characters.values()))
    assert planning.call_count == 0
assert len(requests) == 1 and requests[0].actor_uuid == character.uuid
assert requests[0].extra_actions and requests[0].priority == (9,10)
errors = []
controller._apply_strategy_result(requests, errors)
assert not errors
assert controller.game_statistics['actions_executed'] == 0
try: strategy.create_event_requests([{'type':'work','participants':['missing actor']}],default_subjects=(character,))
except (ValueError,KeyError): pass
else: raise AssertionError('bad explicit actor broadcast')
''')

    def test_explicit_load_clears_scheduling_but_live_strategy_swap_halts(self):
        self.run_world('''
import tempfile, pathlib
request = strategy.create_daily_request(character)
controller.queue_plan_request(request)
controller.update_game_state(.5)
with tempfile.TemporaryDirectory() as directory:
    path = pathlib.Path(directory)/'state.json'
    path.write_text('{"statistics": {}}')
    assert path.read_text() == '{"statistics": {}}'
    assert controller.load_game_state(str(path))
assert controller.get_plan_execution_state(character)['phase'] == 'IDLE'
controller.update_game_state(.5)
assert controller.game_statistics['actions_executed'] == 0
retained = controller.get_plan_execution_state(character)
controller.strategy_manager = type(strategy)(graph_manager=graph,use_llm=False)
controller.update_game_state(.5)
assert controller.get_recovery_status()['state'] == 'halted'
assert controller.get_plan_execution_state(character) == retained
''')

    def test_legacy_replan_returns_bool_and_executes_complete_replacement(self):
        self.run_world('''
set_value('tokens', 0)
first = Action('Earn token', [], [{'targets':['initiator'],'attribute':'tokens','change_value':1}], initiator=character, graph_manager=graph)
plan = Plan('tokens', [full_goal('tokens',2)], graph_manager=None)
plan.add_action(first)
assert plan.replan() is True
assert len(plan.action_queue) == 2
assert plan.execute() is True
assert character.tokens == graph.G.nodes[character]['tokens'] == 2
assert plan.replan() is True and not plan.action_queue
set_value('tokens', 0)
plan = Plan('blocked', [full_goal('tokens',2)], graph_manager=graph)
plan.add_action(first)
alternative = plan.find_alternative_action(first)
assert alternative is None
assert plan.handle_failure(first) is False and not plan.action_queue
plan = Plan('exhausted', [full_goal('tokens',2)], graph_manager=graph)
plan.add_action(first); plan._replan_count = plan._max_replans
assert plan.replan() is False and not plan.action_queue
''')

    def test_partial_write_failure_recovers_from_actual_state(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
set_value('tokens',0)
partial = Action('Partial',[],[{'targets':['initiator'],'attribute':'tokens','change_value':1},
    {'targets':['initiator'],'attribute':'temp_741','change_value':1}], cost=.1, graph_manager=graph)
alternative = Action('Alternative',[],[{'targets':['initiator'],'attribute':'tokens','change_value':1}], cost=.2,graph_manager=graph)
controller.queue_plan_request(PlanRequest(character.uuid,full_goal('tokens',2),extra_actions=(partial,alternative)))
original = graph.update_node_attribute
def fail_second(node,attribute,value):
    original(node,attribute,value)
    if attribute == 'temp_741': raise RuntimeError('second write failed')
with patch.object(graph,'update_node_attribute',side_effect=fail_second):
    controller.update_game_state(1)
assert character.tokens == graph.G.nodes[character]['tokens'] == 1, (character.tokens, controller.get_plan_execution_state(character))
assert 'temp_741' not in graph.G.nodes[character]
rows = controller.action_resolver.execution_history
partial_row, = rows
assert partial_row.get('failure_kind') == 'returned_false'
for store in ('graph', 'object'):
    fields = partial_row['observed_fields']
    assert fields['tokens'][store] == {
        'before': {'status': 'present', 'value': 0}, 'after': {'status': 'present', 'value': 1}}
    assert fields['temp_741'][store] == {'before': {'status': 'missing'}, 'after': {'status': 'missing'}}
assert controller.game_statistics['actions_executed'] == 0
assert not any(m.description.startswith('Performed action: ') for m in character.recall_recent_memories())
controller.update_game_state(1)
assert character.tokens == 1
controller.update_game_state(1)
assert character.tokens == 2, (character.tokens, controller.get_plan_execution_state(character))
assert controller.get_plan_execution_state(character)['phase'] == 'COMPLETE'
assert controller.game_statistics['actions_failed'] == 1
assert [row['action_name'] for row in rows] == ['Partial', 'Alternative']
assert rows[1]['success'] and rows[1]['attempt_id'] != partial_row['attempt_id']
''')

    def test_graph_change_invalidates_tail_before_execution(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
set_value('job','Baker'); set_value('wealth_money',5); set_value('energy',10)
controller.queue_plan_request(PlanRequest(character.uuid,full_goal('wealth_money',25)))
controller.update_game_state(1)
graph.G.nodes[character]['energy'] = 0
assert character.energy == 25
before = controller.game_statistics['actions_executed']
controller.update_game_state(1)
assert controller.game_statistics['actions_executed'] == before
assert graph.G.nodes[character]['energy'] == 0
controller.update_game_state(1)
assert character.energy == graph.G.nodes[character]['energy'] == 15
for _ in range(3):
    if controller.get_plan_execution_state(character)['phase'] == 'COMPLETE': break
    controller.update_game_state(1)
assert character.wealth_money == graph.G.nodes[character]['wealth_money'] == 178.08
assert controller.get_plan_execution_state(character)['phase'] == 'COMPLETE'
''')

    def test_completed_explicit_goal_releases_llm_slot(self):
        self.run_world('''
character.use_llm_decisions = True
controller.queue_plan_request(strategy.create_daily_request(character))
choice = Action('Idle choice',[],[],graph_manager=graph)
with patch.object(strategy,'decide_action_with_llm',return_value=[choice]) as select:
    controller.update_game_state(.5)
    assert select.call_count == 0
    controller.update_game_state(.5)
    assert select.call_count == 0
controller._clear_plan_execution()
from tiny_strategy_manager import PlanRequest
controller.queue_plan_request(PlanRequest(character.uuid,full_goal('energy',50),source='explicit'))
with patch.object(strategy,'decide_action_with_llm',return_value=[choice]) as select:
    controller.update_game_state(1)
    assert controller.get_plan_execution_state(character)['phase'] == 'COMPLETE'
    assert select.call_count == 0
    controller.update_game_state(.5)
    assert select.call_count == 0
    controller.update_game_state(.5)
    assert select.call_count == 1
''')

    def test_condition_operand_containers_are_frozen(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
original = full_goal('tokens',0)
condition = original.completion_conditions[False][0]
condition.satisfy_value = [1,2]
request = PlanRequest(character.uuid,original)
condition.satisfy_value.append(3)
assert tuple(request.goal.iter_completion_conditions())[0].satisfy_value == [1,2]
''')

    def test_capacity_receipts_preserve_interrupted_active_request(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
ordinary = PlanRequest(character.uuid,full_goal('energy',100),source='ordinary')
controller.queue_plan_request(ordinary)
controller.update_game_state(1)
for index in range(16):
    controller.queue_plan_request(PlanRequest(character.uuid,full_goal('energy',90+index),source=f'pending{index}'))
controller.queue_plan_request(PlanRequest(character.uuid,full_goal('energy',50),source='urgent',priority=(9,0)))
assert controller.plan_request_receipts[-1]['source'] == 'pending15'
assert controller.plan_request_receipts[-1]['phase'] == 'REJECTED_CAPACITY'
controller.update_game_state(1)
status = controller.get_plan_execution_state(character)
assert status['source'] == 'urgent'
assert len(status['pending']) == 16 and 'ordinary' in status['pending']
controller.update_game_state(1)
assert controller.get_plan_execution_state(character)['source'] == 'ordinary'
''')

    def test_time_partitions_have_the_same_daily_trace(self):
        import json
        results = []
        for dt, count in ((1 / 60, 480), (.1, 80)):
            completed = self.run_world(f'''
import json
set_value('current_satisfaction',0)
for _ in range({count}): controller.update_game_state({dt!r})
rows = controller.action_resolver.execution_history
assert len(rows) == len({{row['attempt_id'] for row in rows}}) == 8
assert all(row['source'] == 'daily' and row['success'] and row['event_origin'] is None for row in rows)
memories = [m.description for m in character.recall_recent_memories()
            if m.description.startswith('Performed action: ')]
assert len(memories) == controller.game_statistics['actions_executed'] == 8
print('TRACE:' + json.dumps({{'energy':character.energy,'satisfaction':character.current_satisfaction,
    'actions':[entry['action_name'] for entry in rows], 'memories':memories,
    'cursors':[entry['plan']['cursor'] for entry in rows],
    'phase':controller.get_plan_execution_state(character)['phase']}}))
''')
            results.append(json.loads(next(line[6:] for line in completed.stdout.splitlines() if line.startswith('TRACE:'))))
        self.assertEqual(results[0], results[1])
        self.assertEqual(len(results[0]['actions']), 8)

    def test_unavailable_telemetry_does_not_change_verified_attempt(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
set_value('tokens', 0)
action = Action('Gain token', [], [{'targets':['initiator'],'attribute':'tokens','change_value':1}],
                graph_manager=graph)
controller.queue_plan_request(PlanRequest(character.uuid, full_goal('tokens',1),
                                          extra_actions=(action,)))
with patch('tiny_gameplay_controller.observe_actor_fields',
           side_effect=RuntimeError('controlled observation-only fault')):
    controller.update_game_state(1)
row, = controller.action_resolver.execution_history
assert row['observation_status'] == 'unavailable'
assert row['observed_fields']['tokens']['graph']['before'] == {'status':'unavailable'}
assert row['success'] and row['verification'] == 'passed'
assert character.tokens == graph.G.nodes[character]['tokens'] == 1
assert controller.game_statistics['actions_executed'] == 1
''')

    def test_verifier_exception_invokes_once_and_is_observable(self):
        self.run_world('''
action = Action('Real rest',[],[{'targets':['initiator'],'attribute':'energy','change_value':10}],graph_manager=graph)
def broken_verifier(): raise ValueError('controlled verifier failure')
with patch.object(controller,'_invoke_action_execute',wraps=controller._invoke_action_execute) as invoke:
    assert controller._run_selected_action(action,character,verify_result=broken_verifier) is False
    assert invoke.call_count == 1
assert character.energy == graph.G.nodes[character]['energy'] == 30
assert controller._last_action_result['returned_success'] is True
assert 'controlled verifier failure' in controller._last_action_result['verification_error']
assert controller.game_statistics['actions_executed'] == 0
row, = controller.action_resolver.execution_history
assert (row.get('returned_success'), row.get('verification'), row.get('failure_kind')) == (
    True, 'exception', 'verification_exception')
assert row['diagnostic'] == 'ValueError: controlled verifier failure'
assert (row['character_energy_before'], row['character_energy_after']) == (20, 30)
''')

    def test_object_and_alias_divergence_fail_verification(self):
        for mode in ('object', 'alias'):
            with self.subTest(mode=mode):
                self.run_world(f"mode = {mode!r}\n" + '''
from tiny_strategy_manager import PlanRequest
if mode == 'object':
    field, expected, value, cost = 'tokens', 1, 0, 1
else:
    field, expected, value, cost = 'wealth_money', 25, 5, 20
set_value(field, value)
if mode == 'alias':
    graph.G.nodes[character]['money'] = value
action = Action('Gain', [], [{'targets': ['initiator'], 'attribute': field, 'change_value': cost}],
                graph_manager=graph)
controller.queue_plan_request(PlanRequest(character.uuid, full_goal(field, expected),
                                          extra_actions=(action,)))
invoke = controller._invoke_action_execute
def corrupt(action, actor):
    result = invoke(action, actor)
    if mode == 'object':
        actor.tokens = 0
    else:
        graph.G.nodes[actor]['money'] = 0
    return result
with patch.object(controller, '_invoke_action_execute', side_effect=corrupt):
    controller.update_game_state(1)
assert controller.game_statistics['actions_executed'] == 0
assert controller.get_plan_execution_state(character)['cursor'] == 0
assert controller.get_recovery_status()['state'] == 'halted'
row, = controller.action_resolver.execution_history
assert row['failure_kind'] == 'verification_mismatch'
values = row['observed_fields'][field]
assert values['graph']['after']['value'] == expected
if mode == 'object':
    assert values['object']['after']['value'] == 0
else:
    assert values['object']['after']['value'] == expected
    assert values['graph_aliases']['money'] == {
        'before': {'status': 'present', 'value': 5}, 'after': {'status': 'present', 'value': 0}}
''')

    def test_nameless_legacy_sequence_steps_still_execute_at_cadence(self):
        self.run_world('''
class NoNameAction:
    def __str__(self):
        return 'Legacy step'

    def execute(self, character=None, graph_manager=None):
        apply_attribute_change(character, graph_manager, 'energy', lambda value: value + 3)
        return True

named = Action('First', [], [{'targets':['initiator'],'attribute':'energy','change_value':2}],
               graph_manager=graph)
assert controller._stage_action_sequence(character, [named, NoNameAction()])
controller.update_game_state(1)
assert character.energy == graph.G.nodes[character]['energy'] == 22
from tiny_gameplay_controller import SelectedCharacterPanel
assert SelectedCharacterPanel('selected')._get_character_action(character, controller) == 'RUNNING: Legacy step'
controller.update_game_state(1)
assert character.energy == graph.G.nodes[character]['energy'] == 25
rows = controller.action_resolver.execution_history
assert controller.game_statistics['actions_executed'] == len(rows) == 2
assert [row['action_name'] for row in rows] == ['First', 'Legacy step']
assert all(row['plan']['actions'] == ('First', 'Legacy step') for row in rows)
assert [row['plan']['cursor'] for row in rows] == [0, 1]
''')

    def test_nameless_metadata_goal_does_not_block_execution(self):
        self.run_world('''
from types import SimpleNamespace
from tiny_strategy_manager import PlanRequest
request = PlanRequest(character.uuid, SimpleNamespace(target_effects={'energy':35}))
assert controller.queue_plan_request(request)
controller.update_game_state(1)
assert character.energy == graph.G.nodes[character]['energy'] == 35
row, = controller.action_resolver.execution_history
assert row['success'] and row['plan']['goal_name'] is None
assert row['plan']['request_id'] == request.request_id
''')

    def test_exception_recovery_is_bounded_without_repeated_search(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
set_value('tokens',0)
alternatives = tuple(Action(f'Gain {index}',[],[{'targets':['initiator'],'attribute':'tokens','change_value':1}],cost=index*.1,graph_manager=graph) for index in (1,2,3))
controller.queue_plan_request(PlanRequest(character.uuid,full_goal('tokens',1),extra_actions=alternatives))
with patch.object(controller,'_invoke_action_execute',side_effect=RuntimeError('controlled execution exception')) as invoke:
    for _ in range(5): controller.update_game_state(1)
    assert invoke.call_count == 3
assert controller.get_plan_execution_state(character)['phase'] == 'BLOCKED'
with patch.object(strategy,'plan_request',wraps=strategy.plan_request) as planning:
    for _ in range(6): controller.update_game_state(1)
    assert planning.call_count == 0
assert controller.game_statistics['actions_failed'] == 3
assert character.tokens == graph.G.nodes[character]['tokens'] == 0
''')

    def test_actor_identity_aliases_and_independent_budgets(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
other = Character('contractactor',30,energy=20,graph_manager=graph,memory_mode='basic',personality_traits=character.personality_traits,gametime_manager=character.gametime_manager)
graph.add_character_node(other)
controller.characters[other.name] = other
other.use_llm_decisions = False
for actor in (character,other):
    goal = Goal('Recover',actor,actor,1,'recover',{False:[Condition('energy','energy',actor,35)]},
        None,None,None,None,None,None,[],graph,'Basic Needs',{'energy':35})
    controller.queue_plan_request(PlanRequest(actor.uuid,goal))
for identifier in (character,character.uuid,str(character.uuid),character.name):
    assert controller.get_plan_execution_state(identifier)['actor_uuid'] == character.uuid
try: controller.get_plan_execution_state('CONTRACTACTOR')
except ValueError: pass
else: raise AssertionError('ambiguous alias admitted')
controller.update_game_state(.5)
assert controller.game_statistics['actions_executed'] == 0
controller.update_game_state(.5)
assert controller.game_statistics['actions_executed'] == 2
assert character.energy == other.energy == 35
assert all(controller.get_plan_execution_state(actor)['phase'] == 'COMPLETE' for actor in (character,other))
graph.world_state.remove_node(character)
with patch.object(controller,'_invoke_action_execute',wraps=controller._invoke_action_execute) as invoke:
    controller.update_game_state(1)
    assert all(call.args[1] is not character for call in invoke.call_args_list)
assert character.energy == 35
assert character.uuid in controller._plan_records  # Retain evidence while halted.
assert controller.get_recovery_status()['state'] == 'halted'
''')

    def test_partner_goal_change_wakes_blocked_request(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
other = Character('Partner741',30,energy=20,graph_manager=graph,memory_mode='basic',personality_traits=character.personality_traits,gametime_manager=character.gametime_manager)
graph.add_character_node(other)
goal = full_goal('energy',35)
goal.completion_conditions[False].append(Condition('partner_ready','energy',other,35))
controller.queue_plan_request(PlanRequest(character.uuid,goal))
controller.update_game_state(1)
assert controller.get_plan_execution_state(character)['phase'] == 'BLOCKED'
for _ in range(5): controller.update_game_state(1)
apply_attribute_change(other,graph,'energy',lambda _:35)
controller.update_game_state(1)
assert character.energy == 20
controller.update_game_state(1)
assert character.energy == 35
assert controller.get_plan_execution_state(character)['phase'] == 'COMPLETE'
''')

    def test_interval_configuration_is_validated_and_used(self):
        self.run_python('''
from tiny_gameplay_controller import GameplayController
for config in ({'action_interval_seconds':0},{'action_interval_seconds':float('nan')},
               {'retry_cooldown_seconds':-1},{'max_pending_requests':1.5},{'max_recovery_attempts':True}):
    try: GameplayController(config={'headless':True,'planning':config})
    except ValueError: pass
    else: raise AssertionError(config)
''')
        self.run_python(WORLD_SETUP.replace("'headless': True", "'headless': True, 'planning': {'action_interval_seconds':2}") + '''
try:
 controller.update_game_state(1)
 assert controller.game_statistics['actions_executed'] == 0
 controller.update_game_state(1)
 assert controller.game_statistics['actions_executed'] == 1
finally: controller.close()
''')

    def test_graph_replacement_never_invokes_old_bound_action(self):
        self.run_world('''
controller.queue_plan_request(strategy.create_daily_request(character))
controller.update_game_state(.5)
GraphManager._reset_singleton()
controller.graph_manager = GraphManager()
assert controller.graph_manager is not graph
with patch.object(controller,'_invoke_action_execute',wraps=controller._invoke_action_execute) as invoke:
    controller.update_game_state(1)
    assert invoke.call_count == 0
assert character.uuid in controller._plan_records
assert controller.get_recovery_status()['state'] == 'halted'
assert character.energy == 20
''')

    def test_nested_typed_decisions_preserve_real_action_and_order(self):
        self.run_world('''
set_value('tokens',0)
first = Action('First',[],[{'targets':['initiator'],'attribute':'tokens','change_value':1}],graph_manager=graph)
second = Action('Second',[],[{'targets':['initiator'],'attribute':'tokens','change_value':2}],graph_manager=graph)
decision = {'type':'character_action','character_id':str(character.uuid),'action':first}
errors = []
controller._apply_strategy_result({character.name:[decision,second]},errors)
assert not errors
assert character.tokens == 0
controller.update_game_state(1)
assert character.tokens == 1
controller.update_game_state(1)
assert character.tokens == graph.G.nodes[character]['tokens'] == 3
assert [item['action_name'] for item in controller.action_resolver.execution_history] == ['First','Second']
''')

    def test_native_untargeted_event_uses_explicit_registered_defaults(self):
        self.run_world('''
from datetime import datetime
from tiny_event_handler import Event
event = Event('Village day',datetime.now(),'new_day',5,0,action_system=controller.action_system)
assert event.participants == []
with patch.object(strategy,'plan_for_goal',wraps=strategy.plan_for_goal) as planning:
    requests = strategy.create_event_requests([event],default_subjects=(character,))
    assert planning.call_count == 0
assert len(requests) == 1 and requests[0].actor_uuid == character.uuid
controller.queue_plan_request(requests[0])
controller.update_game_state(1)
assert controller.game_statistics['actions_executed'] == 1
''')

    def test_request_uuid_string_is_canonical_and_coalesced(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
first = PlanRequest(character.uuid,full_goal('energy',35))
second = PlanRequest(str(character.uuid),full_goal('energy',35))
assert controller.queue_plan_request(first)
assert not controller.queue_plan_request(second)
assert second.actor_uuid == character.uuid
controller.update_game_state(1)
assert controller.game_statistics['actions_executed'] == 1
''')

    def test_legacy_repeated_occurrence_dependencies_are_not_lost(self):
        self.run_world('''
set_value('tokens',0)
action = Action('Gain',[],[{'targets':['initiator'],'attribute':'tokens','change_value':1}],cost=.1,graph_manager=graph)
plan = Plan('dependencies',[full_goal('tokens',2)],graph_manager=graph)
plan.add_action(action,dependencies=[])
plan.add_action(action,dependencies=['prepare'])
assert plan.replan() is False
assert not plan.action_queue and character.tokens == 0
''')

    def test_legacy_replan_rechecks_previously_completed_goal(self):
        self.run_world('''
set_value('tokens',0)
action = Action('Gain',[],[{'targets':['initiator'],'attribute':'tokens','change_value':1}],cost=.1,graph_manager=graph)
plan = Plan('fresh goal',[full_goal('tokens',2)],graph_manager=graph)
plan.add_action(action)
assert plan.replan() is True and plan.execute() is True
set_value('tokens',0)
assert plan.replan() is True
assert plan.action_queue, 'historical completion substituted for actual predicate'
assert plan.execute() is True
assert character.tokens == graph.G.nodes[character]['tokens'] == 2
''')

    def test_preempted_legacy_sequence_has_explicit_terminal_receipt(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
set_value('tokens',0)
first = Action('First',[],[{'targets':['initiator'],'attribute':'tokens','change_value':1}],graph_manager=graph)
second = Action('Second',[],[{'targets':['initiator'],'attribute':'tokens','change_value':2}],graph_manager=graph)
controller._apply_strategy_to_character(character,[first,second])
controller.update_game_state(1)
assert character.tokens == 1
controller.queue_plan_request(PlanRequest(character.uuid,full_goal('energy',35),priority=(9,0)))
controller.update_game_state(1)
assert any(receipt['phase']=='CANCELLED_PREEMPTED' and receipt['cursor']==1 for receipt in controller.plan_request_receipts)
controller.update_game_state(1)
assert character.tokens == 1
assert 'Second' not in [item['action_name'] for item in controller.action_resolver.execution_history]
''')

    def test_preemption_labels_nameless_tail_and_executes_urgent_request(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
set_value('tokens', 0)
class NamelessTail:
    def __init__(self):
        self.calls = 0
    def __str__(self):
        return 'Deferred legacy step'
    def execute(self, character=None, graph_manager=None):
        self.calls += 1
        apply_attribute_change(character, graph_manager, 'tokens', lambda value: value + 100)
        raise AssertionError('A cancelled tail must never execute')

first = Action('First', [], [{'targets':['initiator'], 'attribute':'tokens', 'change_value':1}],
               initiator=character, graph_manager=graph)
tail = NamelessTail()
assert controller.apply_decision([first, tail]) is True
assert character.tokens == 0 and tail.calls == 0
controller.update_game_state(1)
assert character.tokens == graph.G.nodes[character]['tokens'] == 1
status = controller.get_plan_execution_state(character)
assert status['phase'] == 'RUNNING' and status['cursor'] == 1 and status['next_action'] is tail
urgent = PlanRequest(character.uuid, full_goal('energy', 35), priority=(9, 0), source='urgent')
assert controller.queue_plan_request(urgent)
controller.update_game_state(1)
assert character.energy == graph.G.nodes[character]['energy'] == 35
status = controller.get_plan_execution_state(character)
assert status['source'] == 'urgent' and status['phase'] == 'COMPLETE'
receipts = [receipt for receipt in controller.plan_request_receipts if receipt['phase'] == 'CANCELLED_PREEMPTED']
assert len(receipts) == 1
assert receipts[0]['cursor'] == 1 and receipts[0]['remaining_actions'] == ('Deferred legacy step',)
controller.update_game_state(1)
assert tail.calls == 0 and character.tokens == graph.G.nodes[character]['tokens'] == 1
assert [row['action_name'] for row in controller.action_resolver.execution_history[:2]] == ['First', 'Rest']
assert not controller.get_recovery_status()['fatal']
''')

    def test_recovery_delay_survives_preemption(self):
        self.run_world('''
from tiny_strategy_manager import PlanRequest
set_value('job','Baker'); set_value('wealth_money',5); set_value('energy',10)
controller.queue_plan_request(PlanRequest(character.uuid,full_goal('wealth_money',25)))
with patch.object(controller,'_invoke_action_execute',return_value=False):
    controller.update_game_state(1)
assert controller.get_plan_execution_state(character)['phase']=='RECOVERING'
controller.queue_plan_request(PlanRequest(character.uuid,full_goal('energy',25),priority=(9,0),source='urgent'))
controller.update_game_state(1)
assert character.energy == 25
controller.update_game_state(1)
assert character.wealth_money == 5, 'recovery replacement executed during installation'
controller.update_game_state(1)
assert character.wealth_money == 178.08
''')


    def test_frozenset_event_participants_resolve_and_execute(self):
        self.run_world('''
from datetime import datetime
from tiny_event_handler import Event
native = Event('Frozen participants', datetime.now(), 'new_day', 5, 0,
    participants=frozenset({character}), action_system=controller.action_system)
payload = {'type': 'new_day', 'participants': frozenset({str(character.uuid)})}
for event in (native, payload):
    requests = strategy.create_event_requests([event])
    assert len(requests) == 1 and requests[0].actor_uuid == character.uuid
    controller.queue_plan_request(requests[0])
assert controller.game_statistics['actions_executed'] == 0
controller.update_game_state(.5)
assert controller.game_statistics['actions_executed'] == 0
controller.update_game_state(.5)
assert controller.game_statistics['actions_executed'] == 1
assert character.energy == graph.G.nodes[character]['energy'] == 35
assert controller.get_plan_execution_state(character)['source'] == 'event:new_day'
''')


    def test_scheduled_talk_updates_two_villagers_and_the_same_directed_edge(self):
        setup = WORLD_SETUP.replace("'count': 1", "'count': 2").replace(
            "'job': 'unemployed', 'energy': 20}]}",
            "'job': 'unemployed', 'energy': 20}, "
            "{'name': 'Neighbor', 'age': 31, 'job': 'unemployed', 'energy': 20}]}",
        )
        body = '''
from actions import TalkAction
from copy import deepcopy
from math import isclose
from unittest.mock import patch
from uuid import uuid4
a, b = controller.characters.values()
controller.weather_system['current_weather'] = 'clear'
for actor in (a, b):
    actor.set_social_wellbeing(40)
graph.G.remove_edge(a, b, 'character_character')
graph.G.add_edge(a, b, key='unrelated', type='unrelated', marker=7)

def talk(target, *, effects=None):
    action = TalkAction(a, target, effects=effects, graph_manager=graph)
    assert controller.apply_decision(
        {'type': 'character_action', 'character_id': a.uuid, 'action': action}, None)
    controller.update_game_state(1)
    return [row for row in controller.action_resolver.execution_history if row['action_name'] == 'Talk'][-1]

first = talk(b)
assert first['success'], dict(first)
edge = graph.G[a][b]['character_character']
friendship, = a.get_friendship_grid()
assert friendship['character_id'] is b
assert a.define_descriptors()['friendship_count'] == 1
from tiny_prompt_builder import ActionOptions
assert 'social_visit' in ActionOptions().prioritize_actions(a, include_economic=False)
assert 0 <= graph.social_model.analyze_relationship_health(a, b)['health_score'] <= 1
first_log = dict(edge['interaction_log'])
assert len(first_log) == edge['interaction_count'] == 1
assert talk(b)['success']
assert graph.G[a][b]['character_character'] is edge
assert len(edge['interaction_log']) == edge['interaction_count'] == 2
assert first_log.items() <= edge['interaction_log'].items()
assert isclose(a.social_wellbeing, 41) and isclose(b.social_wellbeing, 42.2)
assert graph.G.nodes[a]['social_wellbeing'] == a.social_wellbeing
assert graph.G.nodes[b]['social_wellbeing'] == b.social_wellbeing
assert graph.G[a][b]['unrelated']['marker'] == 7

before = (a.social_wellbeing, b.social_wellbeing, dict(edge['interaction_log']))
assert not talk(uuid4())['success']
assert (a.social_wellbeing, b.social_wellbeing, edge['interaction_log']) == before

write = graph.update_node_attribute
def fail_recipient(node, field, value):
    if node is b and field == 'social_wellbeing':
        raise ValueError('recipient write failed')
    return write(node, field, value)
with patch.object(graph, 'update_node_attribute', side_effect=fail_recipient):
    assert not talk(b)['success']
assert (a.social_wellbeing, b.social_wellbeing, edge['interaction_log']) == before
with patch.object(graph, 'update_character_character_edge', side_effect=ValueError('edge write failed')):
    assert not talk(b)['success']
assert (a.social_wellbeing, b.social_wellbeing, edge['interaction_log']) == before

update_edge = graph.update_character_character_edge
prior = []
def fail_after_edge_write(*args, **kwargs):
    prior.append(deepcopy(edge))
    assert update_edge(*args, **kwargs)
    assert edge['interaction_count'] == prior[-1]['interaction_count'] + 1
    raise ValueError('relationship verification failed after write')

run_action = controller._run_selected_action
settled_edges = []
def observe_settlement(action, actor, **kwargs):
    success = run_action(action, actor, **kwargs)
    if actor is a and isinstance(action, TalkAction):
        settled_edges.append(deepcopy(edge))
    return success

with (
    patch.object(graph, 'update_character_character_edge', side_effect=fail_after_edge_write),
    patch.object(controller, '_run_selected_action', side_effect=observe_settlement),
):
    assert not talk(b)['success']
assert len(prior) == 1 and settled_edges == prior
assert isclose(edge['strength'], prior[0]['strength'] - .1)
assert (a.social_wellbeing, b.social_wellbeing, edge['interaction_log']) == before
assert graph.G.nodes[a]['social_wellbeing'] == a.social_wellbeing
assert graph.G.nodes[b]['social_wellbeing'] == b.social_wellbeing
assert talk(b, effects=[
    {'targets': ['target'], 'attribute': 'social_wellbeing', 'change_value': 2},
])['success']
assert a.social_wellbeing == before[0]
assert isclose(b.social_wellbeing, before[1] + 2.1)
assert graph.G.nodes[b]['social_wellbeing'] == b.social_wellbeing
assert len(edge['interaction_log']) == 3
'''
        self.run_python(setup + '\ntry:\n' + textwrap.indent(body, '    ')
                        + '\nfinally:\n    controller.close()\n')

    def test_live_relationship_decay_and_views_read_the_keyed_graph(self):
        setup = WORLD_SETUP.replace("'count': 1", "'count': 2").replace(
            "'job': 'unemployed', 'energy': 20}]}",
            "'job': 'unemployed', 'energy': 20}, "
            "{'name': 'Neighbor', 'age': 31, 'job': 'unemployed', 'energy': 20}]}",
        )
        body = '''
from math import isclose
a, b = controller.characters.values()
graph.add_character_character_edge(b, a, strength=40, trust=.3)
graph.G.add_edge(a, b, key='other', type='other', strength=19)
forward = graph.G[a][b]['character_character']
reverse = graph.G[b][a]['character_character']
forward.update(strength=60, emotional=.6, interaction_frequency=1.5)
reverse.update(emotional=-.6, interaction_frequency=1.5)
assert controller.get_social_networks()['relationships'] == {a.uuid: {b.uuid: 60}, b.uuid: {a.uuid: 40}}
controller.update_game_state(.5)
assert isclose(forward['strength'], 59.95) and isclose(reverse['strength'], 40.05)
assert isclose(forward['emotional'], .55) and isclose(reverse['emotional'], -.55)
assert isclose(forward['interaction_frequency'], 1.475)
assert graph.get_character_relationships(a.uuid)[b.uuid]['strength'] == forward['strength']
assert controller.get_social_networks()['relationships'][b.uuid][a.uuid] == reverse['strength']
assert graph.G[a][b]['other']['strength'] == 19

from effect_dispatcher import EffectDispatcher
from effect_schema import EffectV2, EffectType
from types import SimpleNamespace
graph.G.remove_edge(a, b, 'character_character')
graph.G.add_edge(a, b, key='legacy', type='family', relationship_type='family',
                 strength=.6, trust=.4, historical=80, interaction_count=27)
legacy = graph.G[a][b]['legacy']
graph.initialize_character_relationships([a, b])
assert set(graph.G[a][b]) == {'legacy', 'other'}
assert graph.get_social_networks()['relationships'][a.uuid][b.uuid] == 60
assert a.get_friendship_grid()[0]['relationship_strength'] == 60
controller.update_game_state(.1)
assert not controller._runtime_halted() and isclose(legacy['strength'], .5999)
dispatcher = EffectDispatcher(graph)
event = SimpleNamespace(participants=[a, b])
before = legacy['strength']
def apply(attribute, change):
    return dispatcher.apply_effect(
        EffectV2(EffectType.RELATIONSHIP_CHANGE, ['participants'], attribute, change),
        event, require_complete=True,
    )
assert apply('relationship_strength', 3)
assert isclose(legacy['strength'], before + .03)
trust_after_gathering = legacy['trust']
assert apply('tension', 15)
assert isclose(legacy['strength'], before - .12)
assert legacy['trust'] < trust_after_gathering
assert apply('relationship_depth', 20)
assert isclose(legacy['strength'], before + .08)
assert graph.G[a][b]['legacy'] is legacy
assert legacy['historical'] == 80 and legacy['interaction_count'] == 30
assert graph.update_character_character_edge(b, a, 1, 0, strength=1)
assert graph.get_social_networks()['relationships'][b.uuid][a.uuid] == 1
assert graph.update_character_character_edge(b, a, 1, 0, strength=0)
assert graph.get_social_networks()['relationships'][b.uuid][a.uuid] == 0
assert graph.G[a][b]['other']['strength'] == 19
'''
        self.run_python(setup + '\ntry:\n' + textwrap.indent(body, '    ')
                        + '\nfinally:\n    controller.close()\n')

    def test_quest_completion_awards_an_explicit_reward_once(self):
        self.run_world('''
from actions import Action, Condition, WorkAction
from math import isclose
from tiny_gameplay_controller import _ticks_ms

set_value('energy', 60)
set_value('wealth_money', 20)
set_value('current_satisfaction', 10)
set_value('job', 'Baker')
quest = {'id': 'practice', 'name': 'Baker practice', 'type': 'skill', 'progress': 95,
         'target': 100, 'assigned_time': _ticks_ms(),
         'reward': {'credits': 12.25, 'satisfaction': 15}}
controller.quest_system['active_quests'][character.uuid] = [quest]
failed = Action('Work blocked', [Condition('impossible', 'energy', None, 101)], [], graph_manager=graph)
idle = Action('Workshop tour', [], [], graph_manager=graph)
work = WorkAction.for_actor(character, graph)
wages = next(effect['change_value'] for effect in work.effects if effect['attribute'] == 'wealth_money')

def execute(action):
    assert controller.apply_decision(
        {'type': 'character_action', 'character_id': character.uuid, 'action': action}, None)
    controller.update_game_state(1)

execute(failed)
execute(idle)
execute(Action('Work', [], [], graph_manager=graph))
assert quest['progress'] == 95 and character.wealth_money == 20
execute(work)
assert quest['progress'] == 100
assert quest not in controller.quest_system['active_quests'][character.uuid]
assert controller.quest_system['completed_quests'][character.uuid] == [quest]
balance = 20 + wages + 12.25
assert isclose(character.wealth_money, balance)
assert character.wealth_money == graph.G.nodes[character]['wealth_money']
assert character.current_satisfaction == graph.G.nodes[character]['current_satisfaction'] == 25
execute(work)
assert isclose(character.wealth_money, balance)
assert controller.quest_system['completed_quests'][character.uuid] == [quest]
''')

    def test_default_scheduler_completes_an_assigned_social_quest(self):
        self.run_world("""
set_value('energy', 80)
set_value('current_satisfaction', 80)
set_value('wealth_money', 10)
assert not character.use_llm_decisions
with patch('tiny_gameplay_controller.random.random', return_value=0), patch(
    'tiny_gameplay_controller.random.choice',
    side_effect=lambda rows: next(row for row in rows if row['type'] == 'social'),
):
    controller._update_quest_timers(0)
quest, = controller.quest_system['active_quests'][character.uuid]
assert quest['type'] == 'social' and quest['progress'] == 0
partner = next(actor for actor in controller.characters.values() if actor is not character)
key = graph._relationship_key(character, partner)
relationship = dict(graph.G[character][partner][key])
graph.G.remove_edge(character, partner, key)
with patch('tiny_gameplay_controller.random.random', return_value=1):
    controller.update_game_state(1)
    assert quest['progress'] == 0
    assert not [row for row in controller.action_resolver.execution_history
                if row['character_id'] == character.uuid]
    graph.G.add_edge(character, partner, key=key, **relationship)
    for _ in range(7):
        controller.update_game_state(1)
rows = [row for row in controller.action_resolver.execution_history
        if row['character_id'] == character.uuid]
assert [(row['action_name'], row['source'], row['success']) for row in rows] == [
    ('Talk', 'quest:social', True),
] * 7
assert controller.quest_system['active_quests'][character.uuid] == []
assert controller.quest_system['completed_quests'][character.uuid] == [quest]
assert quest['progress'] == quest['target'] == 100
assert character.wealth_money == graph.G.nodes[character]['wealth_money'] == 30
assert character.current_satisfaction == graph.G.nodes[character]['current_satisfaction'] == 95
""", with_neighbor=True)

    def test_partial_checkpoint_cannot_replay_quest_reward(self):
        self.run_world('''
from pathlib import Path
from tempfile import TemporaryDirectory
from actions import TalkAction
from tiny_gameplay_controller import _ticks_ms

neighbor = next(actor for actor in controller.characters.values() if actor is not character)
set_value('wealth_money', .1)
set_value('current_satisfaction', 10)
credit = Action('Transfer test credit', [], [
    {'targets': ['initiator'], 'attribute': 'wealth_money', 'change_value': .2},
], graph_manager=graph)
assert controller._execute_single_action(character, credit)
assert character.wealth_money == .1 + .2
quest = {'id': 'conversation', 'name': 'Talk to a neighbor', 'type': 'social',
         'progress': 90, 'target': 100, 'assigned_time': _ticks_ms(),
         'reward': {'credits': 20, 'satisfaction': 15}}
controller.quest_system['active_quests'][character.uuid] = [quest]
def execute(action):
    assert controller.apply_decision(
        {'type': 'character_action', 'character_id': character.uuid, 'action': action}, None)
    controller.update_game_state(1)
    row = [row for row in controller.action_resolver.execution_history
           if row['character_id'] == character.uuid][-1]
    assert row['success']

execute(Action('Talk', [], [
    {'targets': ['initiator'], 'attribute': 'social_wellbeing', 'change_value': 1},
], target=neighbor, graph_manager=graph))
assert quest['progress'] == 90
with TemporaryDirectory() as temp:
    path = str(Path(temp) / 'before.json')
    assert controller.save_game_state(path)
    for actor, partner in ((character, neighbor), (neighbor, character)):
        offered = controller.action_resolver.resolve_action('Talk', actor)
        assert isinstance(offered, TalkAction) and offered.target is partner
    execute({'name': 'Talk', 'target': str(neighbor.uuid)})
    assert character.wealth_money == graph.G.nodes[character]['wealth_money'] == 20.3
    assert character.current_satisfaction == 25
    assert controller.load_game_state(path)
    assert controller.quest_system['active_quests'][character.uuid] == []
    assert controller.quest_system['completed_quests'][character.uuid] == [quest]
    execute({'name': 'Talk', 'target': str(neighbor.uuid)})
    assert character.wealth_money == graph.G.nodes[character]['wealth_money'] == 20.3
    assert character.current_satisfaction == 25
''', with_neighbor=True)

    def test_quest_payout_faults_isolate_invalid_data_and_halt_on_lost_integrity(self):
        self.run_world('''
from actions import TalkAction
from runtime_recovery import WorldIntegrityError
from tiny_gameplay_controller import _ticks_ms

neighbor = next(actor for actor in controller.characters.values() if actor is not character)
set_value('wealth_money', 20.125)
set_value('current_satisfaction', 10)
common = {'type': 'social', 'progress': 90, 'target': 100, 'assigned_time': _ticks_ms()}
invalid = {**common, 'id': 'bad', 'name': 'Invalid', 'reward': False}
valid = {**common, 'id': 'good', 'name': 'Valid', 'reward': {'satisfaction': 5}}
active = controller.quest_system['active_quests'][character.uuid] = [invalid, valid]
def execute_talk():
    assert controller.apply_decision({'type': 'character_action', 'character_id': character.uuid,
        'action': TalkAction(character, neighbor, graph_manager=graph)}, None)
    controller.update_game_state(1)

execute_talk()
assert active == [invalid] and invalid['progress'] == 90
assert character.wealth_money == 20.125 and character.current_satisfaction == 15
assert controller.quest_system['completed_quests'][character.uuid] == [valid]
set_value('wealth_money', 1e16)
imprecise = {**common, 'id': 'imprecise', 'name': 'Inexact award',
             'reward': {'credits': 1.01, 'satisfaction': 5}}
active.append(imprecise)
execute_talk()
assert character.wealth_money == graph.G.nodes[character]['wealth_money'] == 1e16
assert character.current_satisfaction == 15
assert imprecise in active and imprecise['progress'] == 90
assert controller.quest_system['completed_quests'][character.uuid] == [valid]
active.remove(imprecise)
set_value('wealth_money', 20.125)
bad_write = {**common, 'id': 'fault', 'name': 'Payout fault', 'reward': {'credits': 5}}
active.append(bad_write)
with patch.object(Action, 'execute_atomic_for_actor', side_effect=WorldIntegrityError('uncertain payout')):
    execute_talk()
row = [row for row in controller.action_resolver.execution_history
       if row['character_id'] == character.uuid][-1]
assert row['success'] and 'quest' in row['sink_errors']
assert bad_write['progress'] == 90
assert controller.get_recovery_status()['fatal']['phase'] == 'quest'
''', with_neighbor=True)

    def test_legacy_completed_quest_reconciles_without_collection_reassignment(self):
        self.run_world('''
from pathlib import Path
from tempfile import TemporaryDirectory
from tiny_gameplay_controller import _ticks_ms

set_value('wealth_money', 20.125)
set_value('current_satisfaction', 10)
old = {'name': 'Earlier collection', 'type': 'collection', 'progress': 100,
       'target': 100, 'assigned_time': _ticks_ms()}
pending = {**old, 'name': 'Pending collection', 'progress': 90}
controller.quest_system['active_quests'][character.uuid] = [old, pending]
collection = {'name': 'Gather Resources', 'description': 'Gathering', 'type': 'collection'}
supported = next(row for row in controller.quest_system['quest_templates'] if row['type'] == 'skill')
controller.quest_system['quest_templates'] = [collection, supported]
with TemporaryDirectory() as temp:
    path = str(Path(temp) / 'legacy.json')
    assert controller.save_game_state(path)
    assert controller.load_game_state(path)
    assert controller._execute_single_action(character, Action('Observe', [], [], graph_manager=graph))
assert controller.quest_system['active_quests'][character.uuid] == [pending]
assert controller.quest_system['completed_quests'][character.uuid] == [old]
assert character.wealth_money == 20.125 and character.current_satisfaction == 10
with patch('tiny_gameplay_controller.random.random', return_value=0), patch(
    'tiny_gameplay_controller.random.choice', side_effect=lambda rows: rows[0],
):
    controller._update_quest_timers(0)
retained, assigned = controller.quest_system['active_quests'][character.uuid]
assert retained == pending and retained['progress'] == 90
assert assigned['type'] == supported['type'] != 'collection'
''')

    def test_important_activity_memory_breaks_live_daily_plan_ties(self):
        for text, importance, action, satisfaction in (
            ('Rest was a success', 9, 'Rest', 80),
            ('Leisure Activity was a success', 9, 'Leisure Activity', 84),
            ('Leisure Activity was a success', 7, 'Rest', 80),
            ('Work was a success', 9, 'Rest', 80),
            ('The rest of the harvest was a success', 9, 'Rest', 80),
        ):
            with self.subTest(text=text, importance=importance):
                self.run_world(f'''
set_value('energy', 80)
set_value('current_satisfaction', 72)
character.create_memory({text!r}, None, {importance})
controller.update_game_state(1)
rows = controller.action_resolver.execution_history
assert [(row['action_name'], row['source'], row['success']) for row in rows] == [({action!r}, 'daily', True)]
assert character.current_satisfaction == graph.G.nodes[character]['current_satisfaction'] == {satisfaction}
assert controller.get_plan_execution_state(character)['phase'] == 'COMPLETE'
''')


    def test_activity_memory_does_not_make_a_blocked_action_eligible(self):
        self.run_world('''
set_value('energy', 80)
set_value('current_satisfaction', 72)
character.create_memory('Leisure Activity was a success', None, 9)
request = strategy.create_daily_request(character)
candidates = [a for a in strategy.request_candidates(request) if a.name in ('Rest', 'Leisure Activity')]
leisure = next(a for a in candidates if a.name == 'Leisure Activity')
leisure.preconditions = [Condition('Closed today', 'energy', None, 101)]
candidates.append(Action(leisure.name, [], list(leisure.effects), cost=leisure.cost, graph_manager=graph))
assert controller.queue_plan_request(request)
with patch.object(strategy, 'request_candidates', return_value=candidates):
    controller.update_game_state(1)
assert [(r['action_name'], r['success']) for r in controller.action_resolver.execution_history] == [('Rest', True)]
assert graph.G.nodes[character]['current_satisfaction'] == 80
''')

    def test_daily_preference_reaches_direct_and_new_day_entry_points(self):
        self.run_world('''
set_value('energy', 80)
set_value('current_satisfaction', 72)
character.create_memory('Leisure Activity was a success', None, 9)
character.create_memory('The rest of the harvest was a success', None, 9)
assert strategy.plan_daily_activities(character)[0].name == 'Leisure Activity'

def interrupted_recall():
    yield None
    raise RuntimeError('deque mutated during iteration')

with patch.object(character, 'recall_recent_memories', side_effect=interrupted_recall):
    assert strategy.plan_daily_activities(character)[0].name == 'Rest'
request, = strategy.create_event_requests([{'type': 'new_day', 'participants': [character]}])
assert controller.queue_plan_request(request)
controller.update_game_state(1)
row, = controller.action_resolver.execution_history
assert (row['source'], row['action_name'], row['success']) == ('event:new_day', 'Leisure Activity', True)
assert graph.G.nodes[character]['current_satisfaction'] == 84
with patch.object(strategy, '_get_planning_actions', side_effect=AssertionError('satisfied goal')):
    assert strategy.plan_daily_activities(character) == []
''')

    def test_memory_integrity_failure_halts_scheduled_daily_planning(self):
        self.run_world("""
from runtime_recovery import WorldIntegrityError

set_value('energy', 80)
set_value('current_satisfaction', 72)

def broken_recall():
    yield None
    raise WorldIntegrityError('untrusted memory binding')

with patch.object(character, 'recall_recent_memories', side_effect=broken_recall), patch.object(
    strategy, '_remembered_daily_activity', wraps=strategy._remembered_daily_activity,
) as preference:
    controller.update_game_state(1)
    preference.assert_called_once_with(character)
fatal = controller.get_recovery_status()['fatal']
assert fatal['phase'] == 'actor_update'
assert 'untrusted memory binding' in fatal['reason']
assert not controller.action_resolver.execution_history
""")

    def test_preferred_non_goal_cannot_displace_goal_at_expansion_limit(self):
        self.run_world('''
set_value('energy', 50)
goal = full_goal('energy', 60)
goal_action = Action('Complete', [], [
    {'targets': ['initiator'], 'attribute': 'energy', 'change_value': 10},
], cost=1, graph_manager=graph)
preferred = Action('Preferred', [], [
    {'targets': ['initiator'], 'attribute': 'energy', 'change_value': 1},
], cost=1, graph_manager=graph)
planner = strategy.goap_planner
with patch.object(planner, 'MAX_PLANNING_EXPANSIONS', 2), patch.object(planner, '_calculate_action_cost', return_value=1):
    assert planner.plan_actions(character, goal, actions=[goal_action, preferred],
                                preferred_first_action=preferred) == [goal_action]
''')

    def test_memory_prefers_a_same_state_tie_and_keeps_a_cheaper_goal(self):
        self.run_world('''
set_value('energy', 50)
goal = full_goal('energy', 60)
effect = {'targets': ['initiator'], 'attribute': 'energy', 'change_value': 10}
neutral = Action('Neutral', [], [effect], cost=1, graph_manager=graph)
preferred = Action('Preferred', [], [effect.copy()], cost=1, graph_manager=graph)
planner = strategy.goap_planner

def plan(preferred_cost):
    with patch.object(planner, '_calculate_action_cost',
                      side_effect=lambda action, *args: preferred_cost if action is preferred else 1):
        return planner.plan_actions(character, goal, actions=[neutral, preferred],
                                    preferred_first_action=preferred)
assert plan(1) == [preferred]
assert plan(2) == [neutral]
''')

    def test_new_memory_does_not_replace_a_running_daily_plan(self):
        self.run_world('''
set_value('current_satisfaction', 0)
controller.update_game_state(1)
before = controller.get_plan_execution_state(character)
assert before['phase'] == 'RUNNING' and before['cursor'] == 1
character.create_memory('Leisure Activity was a success', None, 9)
controller.update_game_state(1)
after = controller.get_plan_execution_state(character)
assert after['cursor'] == 2
first, second = controller.action_resolver.execution_history
assert first['plan']['revision'] == second['plan']['revision']
assert first['plan']['request_id'] == second['plan']['request_id']
assert first['action_name'] == second['action_name'] == 'Rest'

for _ in range(6):
    controller.update_game_state(1)
assert controller.get_plan_execution_state(character)['phase'] == 'COMPLETE'
set_value('energy', 80)
set_value('current_satisfaction', 72)
controller.update_game_state(1)
next_choice = controller.action_resolver.execution_history[-1]
assert next_choice['action_name'] == 'Leisure Activity' and next_choice['success']
assert graph.G.nodes[character]['current_satisfaction'] == 84
''')


class TestVisualPlanExecution(FreshPythonTestCase):
    def test_dummy_sdl_map_movement_invalidates_old_drop_offer(self):
        self.run_python(WORLD_SETUP.replace("'headless': True", "'headless': False") + '''
try:
 from actions import DropItemAction
 from tiny_locations import Location
 character = next(iter(controller.characters.values()))
 point = tuple(character.position)
 assert point == graph.G.nodes[character]['coordinates_location']
 old = next(a for a in controller.economic_simulation.decision_view(character).offers
            if isinstance(a, DropItemAction))
 x, y = point
 room = Location('New square', x+8, y-1, 4, 3, character.action_system)
 graph.add_location_node(room)
 character.path = [(x+9, y)]
 controller.map_controller.update_character_position(character.uuid, 100.)
 assert tuple(character.position) == graph.G.nodes[character]['coordinates_location'] == (x+9, y)
 assert not controller._execute_single_action(character, old)
 fresh = next(a for a in controller.economic_simulation.decision_view(character).offers
              if isinstance(a, DropItemAction))
 assert controller._execute_single_action(character, fresh)
 dropped, = graph.objects.values()
 assert dropped.coordinates_location == (x+9, y) and graph.G.has_edge(room, dropped)
finally: controller.close()
''')

    def test_dummy_sdl_uses_same_interval_and_single_speed_scaling(self):
        self.run_python(WORLD_SETUP.replace("'headless': True", "'headless': False") + '''
try:
 character = next(iter(controller.characters.values()))
 controller.time_scale_factor = 2.
 controller.update_game_state(.5)
 assert controller.game_statistics['actions_executed'] == 0
 controller.update_game_state(.5)
 assert controller.game_statistics['actions_executed'] == 1
 assert character.energy == graph.G.nodes[character]['energy'] == 35
 assert controller.get_plan_execution_state(character)['cursor'] == 1
 controller.render()
finally: controller.close()
''')

    def run_visual_shelter(self, source):
        self.run_python(WORLD_SETUP.replace("'headless': True", "'headless': False") + '\ntry:\n'
                        + textwrap.indent(textwrap.dedent('''
            from actions import apply_attribute_change
            from unittest.mock import patch
            from tiny_locations import LocationManager
            character = next(iter(controller.characters.values()))
            controller.map_controller.location_manager = LocationManager()
            controller.weather_system['current_weather'] = 'clear'
            for name, value in (('energy', 60), ('safety', 75), ('satisfaction', 80)):
                apply_attribute_change(character, graph, name, lambda _, v=value: v)
            controller.events.append({'name':'Visual storm', 'type':'weather', 'impact':-5,
                                      'participants':[character]})
            panel = controller.ui_panels['event_notifications']
            message = f'{character.name} completed: Take Shelter'
            history = controller.action_resolver.execution_history
            def action_memories():
                return [m.description for m in character.recall_recent_memories()
                        if m.description.startswith('Performed action: ')]
            ''') + textwrap.dedent(source), '    ') + '\nfinally:\n    controller.close()\n')

    def test_dummy_sdl_event_outcome_feedback_once(self):
        self.run_visual_shelter('''
controller.update_game_state(1)
controller.update_game_state(.25)
matches = [(item['message'], item['priority']) for item in panel.notification_queue
           if item['message'] == message]
assert matches == [(message, 'normal')]
row, = history
assert row['success'] and row.get('event_origin', {}).get('name') == 'Visual storm'
assert character.energy == graph.G.nodes[character]['energy'] == 70
assert controller.game_statistics['actions_executed'] == 1
assert action_memories() == ['Performed action: Take Shelter']
print({'visible_message': matches[0], 'attempt': row['attempt_id']})
''')

    def test_dummy_sdl_feedback_sink_failure_keeps_settled_action(self):
        self.run_visual_shelter('''
with patch.object(panel, 'add_notification', side_effect=RuntimeError('panel sink failed')) as toast:
    controller.update_game_state(1)
    controller.update_game_state(.25)
    toast.assert_called_once_with(message, 'normal')
row, = history
assert row['success'] and 'feedback' in row.get('sink_errors', {})
assert controller.game_statistics['actions_executed'] == 1
assert controller.game_statistics['actions_failed'] == 0
assert action_memories() == ['Performed action: Take Shelter']
assert character.energy == graph.G.nodes[character]['energy'] == 70
''')

    def test_dummy_sdl_panel_false_return_is_not_reported_as_delivered(self):
        self.run_visual_shelter('''
with patch.object(panel, 'add_notification', return_value=False) as toast:
    controller.update_game_state(1)
    toast.assert_called_once_with(message, 'normal')
assert not any(item['message'] == message for item in panel.notification_queue)
row, = history
assert row['success'] and 'feedback' in row['sink_errors']
assert controller.game_statistics['actions_executed'] == 1
assert action_memories() == ['Performed action: Take Shelter']
''')
