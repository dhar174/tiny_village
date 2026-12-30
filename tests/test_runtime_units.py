"""Closure checks for #740 using real graph-backed runtime objects."""

from tests import test_goap_graph_contracts
from tests.test_graph_initialization import FreshPythonTestCase


class TestRuntimeUnits(FreshPythonTestCase):
    run_world = test_goap_graph_contracts.TestSupportedPlannerPrimitives.run_world

    def test_native_dictionary_and_object_snapshots_agree(self):
        self.run_world('''
from tiny_strategy_manager import StrategyManager
manager = StrategyManager(graph_manager=graph)
node = graph.G.nodes[character]
node.update(energy=77, hunger_level=60, wealth_money=100)
snapshot = manager.get_character_state_dict(character)
dictionary = manager.get_character_state_dict(dict(node))
for key in ('energy', 'hunger', 'money'):
    assert snapshot[key] == dictionary[key], (key, snapshot, dictionary)
assert dictionary['energy'] == .77 and dictionary['hunger'] == .6
assert dictionary['money'] == 100
print({'dictionary_energy': dictionary['energy'], 'money': dictionary['money']})
''')

    def test_real_goap_utility_uses_native_state_boundary(self):
        self.run_world('''
from tiny_strategy_manager import StrategyManager
from tiny_goap_system import GOAPPlanner
graph.G.nodes[character]['energy'] = 20
character.energy = 90  # the graph remains authoritative
manager = StrategyManager(graph_manager=graph)
rest = next(a for a in manager.get_daily_actions(character) if a.name == 'Rest')
idle = Action('Idle', [], [], graph_manager=graph)
planner = GOAPPlanner(graph)
score = planner.calculate_utility(rest, character)
assert math.isclose(score, .8), score
assert planner.evaluate_utility([idle, rest], character) is rest
print({'real_planner_rest_utility': score})
''')

    def test_interpreter_and_building_satisfaction_share_canonical_field(self):
        self.run_world('''
from tiny_output_interpreter import OutputInterpreter
from tiny_strategy_manager import StrategyManager
node = graph.G.nodes[character]
node.update(current_satisfaction=0, energy=20)
character.current_satisfaction = 0
manager = StrategyManager(graph_manager=graph)
generic = OutputInterpreter(graph)._create_generic_action('Learn')(
    initiator_id=character, graph_manager=graph)
assert generic.execute(character=character)
assert node['current_satisfaction'] == character.current_satisfaction == 1
rest = next(a for a in manager.get_daily_actions(character) if a.name == 'Rest')
assert rest.execute(character=character)
building = Action('BuildingService', [], [
    {'targets': ['initiator'], 'attribute': 'current_satisfaction', 'change_value': 5}],
    graph_manager=graph)
assert building.execute(character=character)
assert node['current_satisfaction'] == character.current_satisfaction == 14
assert node['satisfaction'] == character.satisfaction == 14
assert manager.get_character_state_dict(character)['satisfaction'] == .14
print({'satisfaction': [0, 1, 9, 14], 'snapshot': .14})
''')

    def test_catalog_happiness_is_fractional_and_bounded(self):
        self.run_world('''
from actions import PursueHobbyAction, _AttributeEffect
node = graph.G.nodes[character]
node['happiness'] = character.happiness = .5
hobby = PursueHobbyAction(initiator_id=character, graph_manager=graph)
assert hobby.execute(character=character)
assert math.isclose(node['happiness'], .7), node['happiness']
assert node['happiness'] == character.happiness
for field in ('energy', 'hunger_level', 'health_status', 'mental_health',
              'social_wellbeing', 'job_performance', 'current_satisfaction'):
    assert _AttributeEffect({'attribute': field, 'change_value': 200}).scalar_result(95) == 100
assert _AttributeEffect({'attribute': 'happiness', 'change_value': .2}).scalar_result(.95) == 1
print({'hobby_happiness': character.happiness, 'need_cap': 100, 'fraction_cap': 1})
''')

    def test_canonical_need_effects_and_goals_share_utility_keys(self):
        self.run_world('''
from tiny_utility_functions import calculate_native_action_utility, calculate_native_plan_utility
from tiny_utility_functions import Goal, is_goal_achieved
native = {'hunger_level': 80, 'energy': 20, 'current_satisfaction': 20, 'wealth_money': 100}
before = native.copy()
eat = Action('Eat', [], [{'attribute': 'hunger_level', 'change_value': -20}],
             cost=.1, graph_manager=graph)
score = calculate_native_action_utility(native, eat)
assert math.isclose(score, 2.2), score
plan_score = calculate_native_plan_utility(native, [eat, eat])
assert math.isclose(plan_score, 3.6), plan_score
aliased = {'hunger': 80, 'energy': 20, 'satisfaction': 20, 'money': 100}
aliased_before = aliased.copy()
alias_eat = Action('EatAlias', [], [{'attribute': 'hunger', 'change_value': -20}],
                   cost=.1, graph_manager=graph)
for initial in (native, aliased):
    for meal in (eat, alias_eat):
        assert math.isclose(calculate_native_action_utility(initial, meal), score)
        actual = calculate_native_plan_utility(initial, [meal, meal])
        assert math.isclose(actual, plan_score), (initial, meal.effects, actual)
assert aliased == aliased_before
empty = Action('NoEffects', [], None, graph_manager=graph)
assert calculate_native_plan_utility(native, [empty]) == 0
assert native == before
goal = Goal(name='satisfied', target_effects={'satisfaction': 20, 'money': 100}, priority=1)
assert is_goal_achieved(goal, State(native))
assert GOAPPlanner(graph)._goal_satisfied(goal, State(native))
print({'eat_utility': score, 'two_meal_utility': plan_score, 'state_preserved': True})
''')

    def test_prompt_examples_compare_normalized_states(self):
        self.run_world('''
from tiny_prompt_builder import PromptBuilder
from tiny_utility_functions import build_utility_action_view
builder = PromptBuilder(character, graph_manager=graph)
node = graph.G.nodes[character]
node.update(current_satisfaction=80, satisfaction=10, wealth_money=100)
character.current_satisfaction = 20
native = builder._get_native_effect_state()
assert native['satisfaction'] == native['current_satisfaction'] == 80
cut = Action('Set', [], [{'attribute': 'satisfaction', 'change_value': 'set:25'}], graph_manager=graph)
view = build_utility_action_view(cut, native)
assert view.effects[0]['attribute'] == 'satisfaction'
assert view.effects[0]['change_value'] == -.55
examples = builder.few_shot_manager.get_relevant_examples(
    {'energy': .7, 'social_wellbeing': .3, 'mental_health': .5}, max_examples=1)
assert examples[0].decision_made == 'social_visit', examples
print({'prompt_satisfaction_delta': -.55, 'matching_example': 'social_visit'})
''')

    def test_event_need_writes_use_shared_native_bounds(self):
        self.run_world('''
from effect_dispatcher import EffectDispatcher
from effect_schema import OperatorType
dispatcher = EffectDispatcher(graph)
node = graph.G.nodes[character]
for field in ('mental_health', 'social_wellbeing', 'job_performance', 'current_satisfaction'):
    node[field] = 70
    setattr(character, field, 10)
    assert dispatcher._modify_entity_attribute(character, field, 10, OperatorType.ADD)
    assert node[field] == getattr(character, field) == 80
    assert dispatcher._modify_entity_attribute(character, field, 200, OperatorType.ADD)
    assert node[field] == getattr(character, field) == 100
print({'event_need_trace': [70, 80, 100]})
''')


class TestVisualRuntimeUnits(FreshPythonTestCase):
    run_world = test_goap_graph_contracts.TestSupportedPlannerPrimitives.run_world

    def test_selected_panel_names_each_earned_badge_in_order(self):
        self.run_world('''
import pygame
from types import SimpleNamespace
from tiny_gameplay_controller import SelectedCharacterPanel
controller.headless = False
controller._initialize_rendering()
pygame.font.init()
controller._runtime_map = controller.map_controller
controller.map_controller.selected_character = character
character.achievements = {'wealthy', 'hard_worker', 'first_work', 'social_butterfly', 'diligent_worker'}
labels = []
class RecordingFont:
    def __init__(self):
        self.font = pygame.font.Font(None, 18)
    def render(self, text, *args):
        labels.append(text)
        return self.font.render(text, *args)
font = RecordingFont()
panel = SelectedCharacterPanel('Selected', position=(0, 0))
panel._render_content(pygame.Surface((500, 700)), controller, {'small': font, 'tiny': font})
assert [label for label in labels if any(name in label for name in (
    'First Work', 'Diligent Worker', 'Social Butterfly', 'Hard Worker', 'Wealthy'
))] == ['Achievements: First Work, Diligent Worker', '  Social Butterfly, Hard Worker', '  Wealthy'], labels
character.achievements = {'hard_worker'}
labels.clear()
panel._render_content(pygame.Surface((500, 700)), controller, {'small': font, 'tiny': font})
assert 'Achievements: Hard Worker' in labels and not any('First Work' in label for label in labels)
character.achievements = {'wealthy', 'hard_worker', 'first_work', 'social_butterfly', 'diligent_worker'}
controller.screen = pygame.Surface((800, 600))
controller._init_ui_system()
controller.weather_system['current_weather'] = 'rainy'
controller._record_performance_sample(16, {}, 60)
controller.storytelling_system = SimpleNamespace(get_current_stories=lambda: {
    'active_stories': [{'title': 'Orchard story'}, {'title': 'Market story'}]})
for label in ('First notice', 'Second notice', 'Third notice'):
    controller.ui_panels['event_notifications'].add_notification(label + ' long' * 100)
assert len(controller.ui_panels['village_overview']._get_active_events(controller)) >= 3
controller._render_modular_ui()
selected = controller.ui_panels['selected_character']
name_height = controller.ui_fonts['small'].render('Selected', True, (255, 255, 255)).get_height() + 2
badge_height = controller.ui_fonts['tiny'].render('First Work', True, (255, 255, 255)).get_height() + 1
notification_font = controller.ui_fonts['small']
notice_bottom = (10 + 12 + 7 * (notification_font.get_height() + 2))
assert selected.position[0] == 400 and selected.position[1] >= notice_bottom
assert selected.position[1] + name_height + 3 * badge_height <= controller.ui_panels['instructions'].position[1], (
    selected.position, name_height, badge_height, controller.ui_panels['instructions'].position)
for label in ('Achievements: First Work, Diligent Worker', '  Social Butterfly, Hard Worker', '  Wealthy'):
    assert selected.position[0] + controller.ui_fonts['tiny'].size(label)[0] <= 800
character.achievements = {'diligent_worker', 'social_butterfly'}
old_width = controller.ui_fonts['tiny'].size('Achievements: First Work, Diligent Worker')[0]
actual_width = controller.ui_fonts['tiny'].size('Achievements: Diligent Worker, Social Butterfly')[0]
assert actual_width > old_width
controller.screen = pygame.Surface((2 * (old_width + 10), 600))
controller._render_modular_ui()
assert selected.position[0] == 10  # The actual wider row cannot fit in the right lane.
controller.screen = pygame.Surface((800, 600))
character.achievements = {'wealthy', 'hard_worker', 'first_work', 'social_butterfly', 'diligent_worker'}
controller.weather_system['current_weather'] = 'clear'
controller.performance_metrics['frames_observed'] = 0
controller.storytelling_system.get_current_stories = lambda: {'active_stories': []}
controller.ui_panels['event_notifications'].notification_queue.clear()
controller._render_modular_ui()
assert selected.position[0] == 10
assert selected.position[1] + name_height + 3 * badge_height <= controller.ui_panels['instructions'].position[1]
''')

    def test_panel_displays_authoritative_hunger(self):
        self.run_world('''
import pygame
from types import SimpleNamespace
from tiny_gameplay_controller import SelectedCharacterPanel
controller.headless = False
controller._initialize_rendering()
pygame.font.init()
node = graph.G.nodes[character]
node.update(energy=77, hunger_level=60, health_status=90)
character.energy = 5
character.hunger_level = 2
controller.map_controller = SimpleNamespace(selected_character=character)
labels = []
class RecordingFont:
    def __init__(self):
        self.font = pygame.font.Font(None, 18)
    def render(self, text, *args):
        labels.append(text)
        return self.font.render(text, *args)
font = RecordingFont()
panel = SelectedCharacterPanel('Needs', position=(0, 0))
panel._render_content(pygame.Surface((500, 700)), controller,
                      {'small': font, 'tiny': font})
assert '  Energy: 77/100' in labels, labels
assert '  Hunger: 60/100' in labels, labels
assert '  Health: 90/100' in labels, labels
print({'panel_labels': [s for s in labels if '/100' in s]})
''')
