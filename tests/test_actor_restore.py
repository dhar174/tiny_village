"""Round-trip real villagers and their in-progress execution on an isolated world."""
from tests.test_runtime_recovery import RecoveryWorld


FIXTURE = '''
from copy import deepcopy
from tiny_actor_restore import restore_actors
from tiny_snapshot import SnapshotFormatError, decode_snapshot, encode_snapshot
from tests.test_world_restore import saved_village
from tiny_locations import Location
from tiny_time_manager import GameCalendar, GameTimeManager
from tiny_world_restore import runtime_uuid

config = {'headless': controller.headless, 'checkpoint': {'auto_enabled': False}}

def stage_input(*villagers):
    document = saved_village()
    site = Location('Orchard', 0, 0, 60, 60, controller.action_system,
                    location_id=runtime_uuid('locations', 'location-home'))
    graph.add_location_node(site)
    document['actors'] = []
    document['plans'] = []
    document['economy']['accounts'] = []
    document['events']['pending'] = []
    document['memory'] = []
    document['relationships'] = []
    first = str(villagers[0].uuid)
    document['world']['buildings'][0]['state']['owner_id'] = first
    for index, villager in enumerate(villagers):
        villager.site = villager.home = site
        point = (8 + 4 * index, 15)
        villager.set_coordinates_location(point)
        graph.update_location(villager, point)
        villager.position = point
    if len(villagers) > 1:
        document['relationships'] = [{'id': 'old-friends', 'kind': 'social',
                                     'source_id': first, 'target_id': str(villagers[1].uuid),
                                     'state': {'trust': .25, 'interactions': ['planting']}}]
    return document

def persisted(template):
    return decode_snapshot(encode_snapshot(controller.capture_actor_snapshot(template)))

def restored_clock():
    return GameTimeManager(GameCalendar(start_year=2027))
'''


class TestRestoreActors(RecoveryWorld):
    def test_profile_goals_and_stock_keep_villagers_distinct(self):
        self.run_world(FIXTURE + '''
from actions import JobSkill
from tiny_characters import CharacterSkills, PersonalityTraits, motive_to_goals
from tiny_items import FoodItem, ItemInventory, ItemObject, Stock, ToolItem
from tiny_jobs import JobManager

other = second_actor()
passive = Character('Passive villager', 28, graph_manager=graph, memory_mode='basic',
                    personality_traits=PersonalityTraits(), gametime_manager=controller.gametime_manager)
template = stage_input(actor, other, passive)
controller.characters = {other.uuid: other, actor.uuid: actor}
jobs = JobManager()
for villager in (actor, other):
    for key, value in (('hunger_level', 35), ('energy', 30), ('health_status', 88),
                       ('mental_health', 77), ('social_wellbeing', 66), ('wealth_money', 40)):
        assert apply_attribute_change(villager, graph, key, lambda _, value=value: value)
actor.motives.get_hunger_motive().set_score(9)
actor.motives.get_wealth_motive().set_score(2)
other.motives.get_hunger_motive().set_score(1)
actor.motives.get_family_motive().set_score(3.75)
actor.motives.get_social_wellbeing_motive().set_score(4.25)
other.motives.get_wealth_motive().set_score(8)
other.motives.get_family_motive().set_score(1.75)
other.motives.get_social_wellbeing_motive().set_score(1.25)
actor.personality_traits.set_openness(4.123)
actor.romanceable, actor.base_libido, actor.monogamy = False, 17, 82.5
other.romanceable, other.base_libido, other.monogamy = True, 61, 12.5
actor.physical_appearance, actor.physical_beauty, actor.beauty = 'Paint-stained apron', 83, 2
other.physical_appearance, other.physical_beauty = 'Green scarf', 26
actor.recent_event, actor.long_term_goal = 'Recovered an heirloom', 'Open a kitchen'
other.recent_event, other.long_term_goal = 'Sold a wheelbarrow', 'Fund the orchard'
actor.career_goals, actor.short_term_goals = ['Learn baking'], ['Find flour']
other.career_goals, other.short_term_goals = ['Become a farmer'], ['Get a job']
a_food = FoodItem('Soup', 'soup', 2, False, 1, 1, controller.action_system, calories=90, cooked=True)
b_food = FoodItem('Soup', 'soup', 2, False, 1, 1, controller.action_system, calories=90, cooked=True)
tool = ToolItem('Trowel', 'garden tool', 5, 1, 1, controller.action_system,
                tool_type='trowel', durability=72, efficiency=1)
fiber = ItemObject('Flax', 'raw fiber', 2, 1, 3, item_type='materials', action_system=controller.action_system)
bag = ItemInventory(food_items=[a_food, b_food], tools_items=[tool], resources_items=[fiber])
assert apply_attribute_change(actor, graph, 'inventory', lambda _: bag)
assert apply_attribute_change(actor, graph, 'equipped_tool_id', lambda _: tool.uuid)
assert apply_attribute_change(actor, graph, 'skills', lambda _: CharacterSkills([JobSkill('Gardening', 2, 'Gardener')]))
assert apply_attribute_change(actor, graph, 'job', lambda _: jobs.get_job_role_details('Gardener'))
assert apply_attribute_change(actor, graph, 'job_experience_hours', lambda _: {'Gardener': 52})
passive.job = graph.G.nodes[passive]['job'] = None
actor.investment_portfolio.add_stock(Stock('Orchard shares', 9, 2, 'Seed capital'))
for villager in (actor, other):
    villager.goals = [
        (priority, goal)
        for motive, priority in ((villager.motives.get_hunger_motive(), 3), (villager.motives.get_wealth_motive(), 5))
        for _, goal in motive_to_goals(motive, villager, graph, villager.goap_planner, villager.prompt_builder)
    ]
other.goals[-1][1].target = actor
actor.goals[0][1].target = graph.locations['Orchard']
# The palette and equipment remain independent of profile and economy.
actor.color = (10, 20, 30)

def observations(villager):
    context = villager.prompt_builder.context_manager
    profile = villager.define_descriptors()
    prompt = context.gather_character_context()
    goals = context.gather_goal_context()
    eligibility = jobs.apply_for_job(villager, 'Farmer', auto_accept=False)
    return {
        'ranking': [(score, goal.name) for score, goal in villager.evaluate_goals()],
        'conditions': [(goal.name, goal.check_completion()) for _, goal in villager.goals],
        'profile': {key: profile[key] for key in ('personality_summary', 'physical_appearance',
                     'physical_beauty', 'beauty', 'recent_event', 'long_term_goal',
                     'career_goals', 'short_term_goals')},
        'prompt': (prompt['motivations'], prompt['motives'], prompt['inventory'],
                   [(score, goal.name) for score, goal in goals['active_goals']], goals['needs_priorities']),
        'social': (villager.romanceable, villager.base_libido, villager.monogamy,
                   villager.motives.get_family_motive().score,
                   villager.motives.get_social_wellbeing_motive().score),
        'eligibility': eligibility,
    }

def relationship_score(left, right):
    social = left.graph_manager.social_model
    compatibility = social.calculate_romance_compatibility(left, right, .4)
    return social.calculate_romance_interest(left, right, compatibility, .5, 'friend', .6, .4, .25, .5, .3)

expected = [observations(villager) for villager in (actor, other)]
assert [expected[index]['ranking'][0][1] for index in range(2)] == ['Find Food', 'Earn Money'], expected
assert dict(expected[0]['conditions'])['Cook']
assert not dict(expected[1]['conditions'])['Cook']
assert dict(expected[0]['conditions'])['Invest']
assert not dict(expected[1]['conditions'])['Invest']
social_before = relationship_score(actor, other)
document = persisted(template)
before_rng = random.getstate()
clock = restored_clock()
candidate = GameplayController.from_actor_snapshot(document, time_manager=clock, config=config)
try:
    recollected = [candidate.graph_manager.resolve_node(villager.uuid, 'character') for villager in (actor, other)]
    first, second = recollected
    assert [observations(villager) for villager in recollected] == expected
    assert candidate.paused and list(candidate.characters) == [other.uuid, actor.uuid]
    assert passive.uuid not in candidate.characters
    assert candidate.graph_manager.resolve_node(passive.uuid, 'character').job is None
    assert relationship_score(first, second) == social_before
    assert second.goals[-1][1].target is first
    assert first.goals[0][1].target is first.site
    assert [priority for priority, _ in first.goals] == [priority for priority, _ in actor.goals]
    assert first.memory_manager is not second.memory_manager and first.gametime_manager is clock
    assert first.memory_manager is not actor.memory_manager
    old_stacks = actor.inventory.get_all_items()
    new_stacks = first.inventory.get_all_items()
    assert [item.uuid for item in new_stacks] == [item.uuid for item in old_stacks]
    assert all(new is not old for new, old in zip(new_stacks, old_stacks))
    assert new_stacks[0] is not new_stacks[1] and new_stacks[0].quantity == new_stacks[1].quantity == 1
    assert candidate.graph_manager.resolve_node(tool.uuid) is new_stacks[2]
    assert type(new_stacks[3]) is ItemObject and new_stacks[3].item_type == 'materials'
    assert first.equipped_tool_id == tool.uuid and first.has_investment()
    assert jobs.career_checkpoint(first) == jobs.career_checkpoint(actor)
    assert candidate._restored_world.buildings['workshop'].owner is first
    assert candidate._restored_relationships == document['relationships']
    assert candidate._restored_economy == document['economy']
    assert random.getstate() == before_rng
    assert persisted(template)['actors'] == document['actors']
    assert candidate.capture_actor_snapshot(document)['actors'] == document['actors']
    assert first.get_friendship_grid() == []
    candidate.graph_manager.G.add_edge(first, second, key='character_character',
                                       type='character_character', trust=.25, strength=.6)
    friendship, = first.get_friendship_grid()
    assert friendship['trust_level'] == .25 and friendship['character_id'] is second
    assert first.define_descriptors()['friendship_count'] == 1
    print({'actor_goal_order': [[name for _, name in profile['ranking']] for profile in expected],
           'completion': [profile['conditions'] for profile in expected],
           'owned_stacks': len(new_stacks), 'passive_actor_ticked': False})
finally:
    candidate.close()
''')

    def test_daily_plan_resumes_at_saved_cursor_and_interval_fraction(self):
        self.run_world(FIXTURE + '''
from tiny_utility_functions import UtilityGoal

template = stage_input(actor)
request = controller.strategy_manager.create_daily_request(actor)
assert controller.queue_plan_request(request)
assert apply_attribute_change(actor, graph, 'current_satisfaction', lambda _: 0) == 0
for _ in range(4):
    controller.update_game_state(1)
assert [row['action_name'] for row in controller.action_resolver.execution_history] == ['Rest'] * 4
controller.update_game_state(.375)
for identifier, energy in (('queued-one', 95), ('queued-two', 96)):
    pending = PlanRequest(actor.uuid, UtilityGoal(identifier, {'energy': energy}), priority=(-1, 0),
                          request_id=identifier)
    assert controller.queue_plan_request(pending)
document = persisted(template)
assert document['plans'][0]['state']['interval_fraction'] == .375
assert apply_attribute_change(actor, graph, 'energy', lambda _: 33)
candidate = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
assert apply_attribute_change(actor, graph, 'energy', lambda _: 80)
try:
    villager = next(iter(candidate.characters.values()))
    status = candidate.get_plan_execution_state(villager)
    record = candidate._plan_records[villager.uuid]
    assert status['cursor'] == 4 and status['next_action'].name == 'Leisure Activity'
    assert [entry['request'].request_id for entry in record['pending']] == ['queued-one', 'queued-two']
    assert candidate._request_counter == max(entry['arrival'] for entry in record['pending'])
    assert candidate.paused and candidate.graph_manager is not graph and villager.energy == 80
    before = (status['accumulator'], candidate._planning_time, villager.current_satisfaction)
    candidate.update_game_state(30)
    after = (record['accumulator'], candidate._planning_time, villager.current_satisfaction)
    assert before == after and not candidate.action_resolver.execution_history
    candidate.paused = False
    for simulation in (controller, candidate):
        simulation.update_game_state(.5)
        simulation.update_game_state(.125)
    uninterrupted = controller.action_resolver.execution_history[-1]
    resumed, = candidate.action_resolver.execution_history
    assert resumed['action_name'] == uninterrupted['action_name'] == 'Leisure Activity'
    for key in ('cursor', 'revision', 'request_id'):
        assert resumed['plan'][key] == uninterrupted['plan'][key]
    assert resumed['plan']['request_id'] == request.request_id and resumed['plan']['cursor'] == 4
    assert candidate.get_plan_execution_state(villager)['cursor'] == 5
    assert (villager.energy, villager.current_satisfaction) == (80, 44)
    assert (villager.energy, villager.current_satisfaction, villager.happiness) == (
        actor.energy, actor.current_satisfaction, actor.happiness)
    assert candidate._planning_time == controller._planning_time
    print({'before_pause': before, 'resumed': resumed['action_name'], 'attempt_cursor': resumed['plan']['cursor'],
           'after_cursor': 5, 'energy': villager.energy, 'satisfaction': villager.current_satisfaction})
finally:
    candidate.close()
''')

    def test_incomplete_legacy_records_and_dangling_references_are_rejected(self):
        self.run_world(FIXTURE + '''
try:
    restore_actors(saved_village(), time_manager=restored_clock())
except SnapshotFormatError as error:
    assert 'actor-emma' in str(error) and '.state.wealth_money' in str(error), str(error)
else:
    raise AssertionError('Incomplete fixture was accepted for actor restoration')
template = stage_input(actor)
document = persisted(template)
controller.queue_plan_request(controller.strategy_manager.create_daily_request(actor))
plan_document = persisted(template)
for name, edit in (
    ('home', lambda save: save['actors'][0]['state'].__setitem__('home', {'kind': 'locations', 'id': 'missing'})),
    ('motives', lambda save: save['actors'][0]['state']['motives'].pop('family')),
    ('energy', lambda save: save['actors'][0]['state'].__setitem__('energy', True)),
    ('career', lambda save: save['actors'][0]['state']['career'].__setitem__('role', 'Unknown')),
    ('wealth_money', lambda save: save['actors'][0]['state'].__setitem__('wealth_money', 9999)),
    ('effects', lambda save: save['plans'][0]['state']['pending'][0]['request']['goal']['effects'].__setitem__('energy', 'bad')),
    ('actions', lambda save: save['plans'][0]['state']['pending'][0].__setitem__('actions', ['unknown'])),
):
    malformed = deepcopy(plan_document if name in ('actions', 'effects') else document)
    edit(malformed)
    try:
        restore_actors(malformed, time_manager=restored_clock())
    except SnapshotFormatError as error:
        assert str(actor.uuid) in str(error) and name in str(error), str(error)
    else:
        raise AssertionError(f'Malformed {name} was accepted')
''')

    def test_cold_restore_leaves_default_graph_and_rng_untouched(self):
        self.run_python('''
import random
import sys
from tiny_actor_restore import restore_actors
from tiny_globals import has_global_graph_manager
from tiny_graph_manager import GraphManager
from tiny_time_manager import GameCalendar, GameTimeManager
from tests.test_world_restore import saved_village
from tiny_snapshot import SnapshotFormatError
before = random.getstate()
try:
    restore_actors(saved_village(), time_manager=GameTimeManager(GameCalendar()))
except SnapshotFormatError:
    pass
else:
    raise AssertionError('old codec fixture must fail actor validation')
assert not has_global_graph_manager() and GraphManager._instance is None
assert 'pygame' not in sys.modules and random.getstate() == before
''')


class TestRestoredActorMap(RecoveryWorld):
    visual = True

    def test_move_one_actor_preserves_shared_site_home_and_other_route(self):
        self.run_world(FIXTURE + '''
other = second_actor()
template = stage_input(actor, other)
actor.path = [(9, 15), (10, 15)]
actor.destination = (10, 15)
actor.current_activity = 'Walking to the orchard'
actor.speed = 2
other.path = [(13, 15)]
other.destination = (13, 15)
document = persisted(template)
candidate = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    restored_map = candidate.map_controller
    first, second = restored_map.characters.values()
    site = candidate._restored_world.locations['location-home']
    bounds = site.get_bounding_box()
    assert first.home is second.home is first.site is second.site is site
    assert first.location is not second.location and first.location is not site
    restored_map.update_character_position(first.uuid, .5)
    assert tuple(first.position) == first.get_coordinates_location() == (9, 15)
    assert candidate.graph_manager.get_character_state(first)['coordinates_location'] == (9, 15)
    assert first.path == [(10, 15)] and first.destination == (10, 15)
    assert first.current_activity == 'Walking to the orchard'
    assert tuple(second.position) == second.get_coordinates_location() == (12, 15)
    assert second.path == [(13, 15)] and site.get_bounding_box() == bounds
    print({'first': tuple(first.position), 'second': tuple(second.position),
           'remaining_path': first.path, 'site': bounds})
finally:
    candidate.close()
''')

    def test_late_actor_registration_failure_keeps_running_controller_intact(self):
        self.run_world(FIXTURE + '''
other = second_actor()
template = stage_input(actor, other)
controller.queue_plan_request(controller.strategy_manager.create_daily_request(actor))
document = persisted(template)
plan = controller.get_plan_execution_state(actor)
world_before = graph.G.copy()
clock = controller.gametime_manager
incoming_clock = restored_clock()
def clock_state(manager):
    calendar = manager.get_calendar()
    return (calendar.game_start_time, calendar.real_time_begin, calendar.accumulated_timer,
            tuple(manager.get_scheduled_behaviors()))
time_before = (controller._planning_time, clock_state(clock), clock_state(incoming_clock))
map_before, actor_before, rng_before = controller.map_controller, dict(controller.characters), random.getstate()
original = GraphManager.add_character_node

def register_then_fail(candidate, villager):
    original(candidate, villager)
    if candidate is not graph and villager.name == other.name:
        raise RuntimeError('late actor registration failed')

with patch.object(GraphManager, 'add_character_node', register_then_fail):
    try:
        GameplayController.from_actor_snapshot(document, time_manager=incoming_clock, config=config)
    except SnapshotFormatError as error:
        assert str(other.uuid) in str(error) and 'late actor registration' in str(error)
    else:
        raise AssertionError('late actor registration unexpectedly succeeded')
assert controller.graph_manager is graph and graph.G.nodes == world_before.nodes
assert list(graph.G.edges(data=True)) == list(world_before.edges(data=True))
assert controller.map_controller is map_before and controller.gametime_manager is clock
assert list(controller.characters) == list(actor_before) and all(
    controller.characters[key] is saved for key, saved in actor_before.items())
assert controller.get_plan_execution_state(actor) == plan
assert time_before == (controller._planning_time, clock_state(clock), clock_state(incoming_clock))
assert random.getstate() == rng_before
''')
