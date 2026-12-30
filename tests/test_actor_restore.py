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
        # Give the source actor a movement anchor without shifting its registered home region.
        villager.location = Location(villager.location.name, *point, 0, 0, controller.action_system)
        graph.update_location(villager, point)
        villager.position = point
    if len(villagers) > 1:
        state = {'trust': .25, 'interactions': ['planting']}
        graph.G.add_edge(villagers[0], villagers[1], key='character_character',
                         type='character_character', **deepcopy(state))
        document['relationships'] = [{'id': 'old-friends', 'kind': 'social',
                                     'source_id': first, 'target_id': str(villagers[1].uuid),
                                     'state': state}]
    return document

def persisted(template):
    return decode_snapshot(encode_snapshot(controller.capture_actor_snapshot(template)))

def restored_clock():
    return GameTimeManager(GameCalendar(start_year=2027))
'''


class TestRestoreActors(RecoveryWorld):
    def test_settled_economy_survives_disk_round_trip_and_resumes_on_the_same_tick(self):
        self.run_python('''
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
from actions import BuyFoodAction, EatAction, WorkAction, apply_attribute_change
from tests.test_world_restore import saved_village
from tiny_actor_restore import restore_economy
from tiny_gameplay_controller import GameplayController
from tiny_snapshot import SnapshotFormatError, decode_snapshot, encode_snapshot, write_snapshot
from tiny_time_manager import GameCalendar, GameTimeManager
from tiny_world_restore import runtime_uuid
from village_economy_scenario import HOME, MARKET, WORKSHOP, VillageEconomyEpisode

config = {'headless': True, 'checkpoint': {'auto_enabled': False}}
episode = VillageEconomyEpisode(market_meals=4, employer_credits=40, bob_credits=20)
try:
    source, graph = episode.controller, episode.graph
    worker, payer, buyer, seller, diner = (episode.accounts[key] for key in (
        'villager_emma', 'employer', 'villager_bob', 'market', 'villager_casey'))
    identities = tuple(resident.uuid for resident in (worker, payer, buyer, seller, diner))
    for resident in episode.accounts.values():
        resident.home = episode.locations[HOME]
    for resident, point in ((worker, WORKSHOP), (buyer, MARKET)):
        graph.update_location(resident, point)
        resident.position = point
    apply_attribute_change(worker, graph, 'wealth_money', lambda _: 10)
    apply_attribute_change(worker, graph, 'energy', lambda _: 95)
    apply_attribute_change(diner, graph, 'hunger_level', lambda _: 100)
    diner.inventory.get_food_items()[0].set_quantity(2)
    market_stack = seller.inventory.get_food_items()[0].uuid
    terms = episode.terms

    template = saved_village()
    template['actors'] = template['relationships'] = template['plans'] = template['memory'] = []
    template['economy']['accounts'] = []
    template['events']['pending'] = []
    template['world']['items'] = []
    template['world']['locations'] = [
        {'id': str(location.uuid), 'kind': 'outdoor',
         'state': {'name': location.name, 'position': list(point), 'size': [1, 1]}}
        for point, location in episode.locations.items()
    ]
    workshop = template['world']['buildings'][0]
    workshop['location_id'] = str(episode.locations[WORKSHOP].uuid)
    workshop['state']['owner_id'] = str(payer.uuid)
    workshop['state']['resources']['materials'] = 16
    seed = source.capture_actor_snapshot(template)
finally:
    episode.close()

building_id = str(runtime_uuid('buildings', 'workshop'))
def restore(document):
    return GameplayController.from_actor_snapshot(
        document, time_manager=GameTimeManager(GameCalendar(start_year=2027)), config=config)

def villagers(game):
    return tuple(game.graph_manager.resolve_node(identifier, 'character') for identifier in identities)

def observe(game):
    economy = game.economic_simulation
    residents = villagers(game)
    worker, payer, customer, merchant, diner = residents
    states = [game.graph_manager.get_character_state(resident) for resident in residents]
    for resident, state in zip(residents, states):
        assert resident.inventory is state['inventory']
        for field in ('wealth_money', 'work_shifts_completed', 'work_wages_received',
                      'last_work_slot', 'meals_consumed', 'last_meal_slot', 'last_village_purchase_slot'):
            assert getattr(resident, field) == state[field]
    pool = game.building_manager.building_resources[building_id]
    return {
        'balances': [state['wealth_money'] for state in states],
        'inventories': [[(item.name, item.quantity) for item in resident.inventory.get_all_items()]
                        for resident in (customer, merchant, diner)],
        'available': economy.item_availability(),
        'job': economy.jobs.career_checkpoint(worker),
        'work': (worker.work_shifts_completed, states[0].get('work_wages_received'), worker.last_work_slot),
        'purchase': states[2].get('last_village_purchase_slot'),
        'meal': (diner.meals_consumed, diner.last_meal_slot, diner.hunger_level, diner.energy),
        'production': (pool.materials, pool.tools, pool.goods,
                       game.building_manager.last_production_tick.get(building_id)),
        'slots': (economy.work_slot, economy.meal_slot),
        'clocks': (game._planning_time, economy.elapsed),
    }

def execute_shift(game, slot):
    worker = villagers(game)[0]
    action = WorkAction('Farmer', occurrence=slot, graph_manager=game.graph_manager)
    return game._execute_single_action(worker, action)

def execute_purchase(game, slot):
    customer, merchant = villagers(game)[2:4]
    action = BuyFoodAction(market_stack, customer.uuid, seller_id=merchant.uuid, unit_price=5,
                           graph_manager=game.graph_manager)
    action.require_list_price = True
    action.purchase_slot = slot
    return game._execute_single_action(customer, action)

def execute_meal(game, slot):
    diner = villagers(game)[4]
    action, = diner.inventory.get_food_items()[0].get_possible_interactions()
    assert isinstance(action, EatAction) and action.energy_gain == terms.meal_energy_gain
    action.offered_slot = slot
    return game._execute_single_action(diner, action)

def stacks(game):
    return [[(item.uuid, item.quantity) for item in resident.inventory.get_all_items()]
            for resident in villagers(game)]

continuous = restore(seed)
try:
    continuous.paused = False
    continuous.weather_system['current_weather'] = 'clear'
    continuous.update_game_state(12.5)
    assert execute_shift(continuous, 1)
    assert execute_purchase(continuous, 12)
    assert execute_meal(continuous, 12)
    continuous.economic_simulation.advance(12.75)
    settled = observe(continuous)
    assert settled['balances'] == [20, 30, 15, 5, 0] and settled['work'] == (1, 10, 1), settled
    assert settled['inventories'] == [[('Village Meal', 1)], [('Village Meal', 3)], [('Village Meal', 1)]], settled
    assert settled['available'] == {'Village Meal': 5} and settled['purchase'] == 12, settled
    assert settled['meal'][:3] == (1, 12, 40), settled
    assert settled['production'] == (12, 5, 6, 12.5), settled

    with TemporaryDirectory() as directory:
        path = Path(directory) / 'economy.json'
        write_snapshot(path, continuous.capture_actor_snapshot(seed))
        saved = decode_snapshot(path.read_bytes())

    source_graph = continuous.graph_manager
    def source_state():
        return (tuple(source_graph.G.nodes), tuple(source_graph.G.edges(keys=True)),
                [resident.inventory for resident in villagers(continuous)], stacks(continuous),
                deepcopy(continuous.building_manager.last_production_tick), observe(continuous))

    source_before = source_state()
    for target, field, value, message in (
        ('economy', 'elapsed_seconds', False, 'elapsed_seconds'),
        ('economy', 'legacy_receipts', 'yes', 'legacy_receipts'),
        ('account', 'balance_cents', 9999, 'disagrees'),
        ('actor', 'last_work_slot', 2, 'last_work_slot'),
        ('receipt', 'last_meal_slot', 12.5, 'last_meal_slot'),
        ('receipt', 'last_village_purchase_slot', 13, 'last_village_purchase_slot'),
        ('receipt', 'meals_consumed', -1, 'meals_consumed'),
        ('receipt', 'work_wages_received', .123, 'whole cents'),
        ('receipt', 'work_goods', {'food': True}, 'work_goods'),
        ('receipt', 'work_services', [], 'work_services'),
        ('terms', 'market_id', 'absent-market', 'unknown actor'),
        ('terms', 'workshop', [1, 'x'], 'workshop'),
        ('terms', 'meal_price', 0, 'meal_price'),
        ('production', 'last_production_tick', 12.75, 'later than the saved controller tick'),
        ('production', 'last_production_tick', True, 'last_production_tick'),
        ('production', 'registered', False, 'unregistered building has a production receipt'),
        ('production', 'registered', 'false', 'registered'),
    ):
        broken = deepcopy(saved)
        payload = broken['economy']
        account = next(row for row in payload['accounts'] if row['actor_id'] == str(identities[0]))
        worker_row = next(row for row in broken['actors'] if row['id'] == account['actor_id'])
        record = {'economy': payload, 'account': account, 'receipt': account['state'],
                  'terms': payload['village_terms'], 'production': payload['production'][0]['state'],
                  'actor': worker_row['state']}[target]
        record[field] = value
        with patch.object(GameplayController, '__init__', side_effect=AssertionError('published a candidate')):
            try:
                restore(broken)
            except SnapshotFormatError as error:
                assert message in str(error), str(error)
            else:
                raise AssertionError((target, field, value))
        assert source_state() == source_before

    def fail_after_install(payload, world, actors, clock):
        assert world.graph is not source_graph
        restore_economy(payload, world, actors, clock)
        assert world.graph.economic_simulation.village_terms == terms
        raise RuntimeError('injected late staging failure')

    with (patch('tiny_actor_restore.restore_economy', side_effect=fail_after_install),
          patch.object(GameplayController, '__init__', side_effect=AssertionError('published a candidate'))):
        try:
            restore(saved)
        except RuntimeError as error:
            assert str(error) == 'injected late staging failure'
        else:
            raise AssertionError('expected injected staging failure')
    assert source_state() == source_before

    legacy = deepcopy(saved)
    del legacy['economy']['elapsed_seconds']
    del legacy['economy']['village_terms']
    for account in legacy['economy']['accounts']:
        account['state'] = {'last_work_slot': 0}
    old = restore(legacy)
    try:
        previous_worker, _, previous_buyer, _, previous_diner = villagers(old)
        assert old.economic_simulation.elapsed == legacy['clock']['elapsed_seconds']
        assert previous_worker.last_work_slot == 1 and previous_worker.work_wages_received == 0
        assert previous_buyer.last_village_purchase_slot == previous_diner.last_meal_slot == -1
        assert previous_diner.meals_consumed == 0
    finally:
        old.close()

    historical = deepcopy(legacy)
    historical['clock']['elapsed_seconds'] = 4
    historical['economy']['production'] = deepcopy(saved['economy']['production'])
    historical['economy']['village_terms'] = saved['economy']['village_terms']
    for account in historical['economy']['accounts']:
        if account['actor_id'] == str(identities[2]):
            account['state']['last_village_purchase_slot'] = 12
        elif account['actor_id'] == str(identities[4]):
            account['state']['last_meal_slot'] = 12
    old = restore(historical)
    try:
        assert old.economic_simulation.meal_slot == 4
        assert villagers(old)[0].last_work_slot == 1
        assert not any(isinstance(action, BuyFoodAction)
                       for action in old.economic_simulation.decision_view(villagers(old)[2]).offers)
        assert not any(isinstance(action, EatAction)
                       for action in old.economic_simulation.decision_view(villagers(old)[4]).offers)
        recaptured = old.capture_actor_snapshot(historical)
        assert 'elapsed_seconds' not in recaptured['economy']
        legacy_reload = restore(recaptured)
        try:
            production = observe(legacy_reload)['production']
            assert production == settled['production']
            legacy_reload.paused = False
            legacy_reload.update_game_state(8.25)
            assert observe(legacy_reload)['production'] == production
            assert not execute_shift(legacy_reload, 1)
            assert not execute_purchase(legacy_reload, 12)
            assert not execute_meal(legacy_reload, 12)
            assert 'elapsed_seconds' not in legacy_reload.capture_actor_snapshot(recaptured)['economy']
            legacy_reload.update_game_state(.25)
            assert observe(legacy_reload)['production'] == production
            assert legacy_reload.capture_actor_snapshot(recaptured)['economy']['elapsed_seconds'] == 12.5
        finally:
            legacy_reload.close()
        old.economic_simulation.advance(4.25)
        offset_save = decode_snapshot(encode_snapshot(old.capture_actor_snapshot(historical)))
        assert offset_save['clock']['elapsed_seconds'] == 4
        assert offset_save['economy']['elapsed_seconds'] == 4.25
        assert offset_save['economy']['legacy_receipts'] is True
        offset_reload = restore(offset_save)
        try:
            assert observe(offset_reload)['clocks'] == (4, 4.25)
            offset_reload.paused = False
            offset_reload.update_game_state(8.25)
            assert observe(offset_reload)['production'] == production
            assert not execute_shift(offset_reload, 1)
            assert not execute_purchase(offset_reload, 12)
            assert not execute_meal(offset_reload, 12)
            assert offset_reload.capture_actor_snapshot(offset_save)['economy']['legacy_receipts'] is True
            offset_reload.update_game_state(.25)
            current = offset_reload.capture_actor_snapshot(offset_save)
            assert current['clock']['elapsed_seconds'] == 12.5
            assert current['economy']['elapsed_seconds'] == 12.75
            assert 'legacy_receipts' not in current['economy']
        finally:
            offset_reload.close()
    finally:
        old.close()

    recovered = restore(saved)
    try:
        assert recovered.paused and recovered.economic_simulation.village_terms == terms
        recovered.weather_system['current_weather'] = 'clear'
        assert all(resident.uuid not in recovered.characters for resident in villagers(recovered)[1:4:2])
        assert stacks(recovered) == stacks(continuous)
        assert observe(recovered) == settled, observe(recovered)
        recovered.update_game_state(200)
        assert observe(recovered) == settled
        assert not any(isinstance(action, BuyFoodAction)
                       for action in recovered.economic_simulation.decision_view(villagers(recovered)[2]).offers)
        assert not any(isinstance(action, EatAction)
                       for action in recovered.economic_simulation.decision_view(villagers(recovered)[4]).offers)
        recovered.paused = False
        for game in (continuous, recovered):
            assert not execute_shift(game, 1)
            assert not execute_purchase(game, 12)
            assert not execute_meal(game, 12)
            assert not game.building_manager.process_production(building_id, 'workshop', 12.5)
            game.update_game_state(0)  # Revisit the saved tick.
            assert observe(game) == settled
            game.update_game_state(12)  # The next eligible production tick and fresh market/work slots.
            assert execute_shift(game, 3)
            assert execute_purchase(game, 24)
            assert execute_meal(game, 24)
            fresh = observe(game)
            assert not execute_shift(game, 3)
            assert not execute_purchase(game, 24)
            assert not game.building_manager.process_production(building_id, 'workshop', 24.5)
            assert observe(game) == fresh
            assert game.get_recovery_status()['state'] == 'trusted'
        after = observe(recovered)
        assert after == observe(continuous), after
        assert after['balances'] == [30, 20, 10, 10, 0] and after['work'] == (2, 20, 3), after
        assert after['inventories'] == [[('Village Meal', 2)], [('Village Meal', 2)], []], after
        assert after['available'] == {'Village Meal': 4} and after['purchase'] == 24, after
        assert after['meal'][:3] == (2, 24, 0), after
        assert after['production'] == (8, 8, 8, 24.5), after
        print(json.dumps({'settled': settled, 'next_eligible': after}, sort_keys=True))
    finally:
        recovered.close()
finally:
    continuous.close()
''')

    def test_restores_economy_before_validating_saved_goals(self):
        self.run_world(FIXTURE + '''
from tiny_items import FoodItem, ItemInventory
from tiny_utility_functions import UtilityGoal

template = stage_input(actor)
food = FoodItem('Meal', '', 3, True, 1, 2, controller.action_system, calories=100)
apply_attribute_change(actor, graph, 'inventory', lambda _: ItemInventory(food_items=[food]))
apply_attribute_change(actor, graph, 'hunger_level', lambda _: 60)
apply_attribute_change(actor, graph, 'energy', lambda _: 80)
meal, = food.get_possible_interactions()
assert controller._execute_single_action(actor, meal)
assert controller.queue_plan_request(PlanRequest(actor.uuid, UtilityGoal('Already fed', {'meals_consumed': 1})))
document = persisted(template)
request, = document['plans'][0]['state']['pending']
assert request['phase'] == 'READY' and request['request']['extra_actions'] == []
candidate = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    staged = candidate.graph_manager.resolve_node(actor.uuid, 'character')
    assert candidate.paused and staged.meals_consumed == 1
    candidate.paused = False
    for game, villager in ((controller, actor), (candidate, staged)):
        game.update_game_state(1)
        assert game.get_plan_execution_state(villager)['phase'] == 'COMPLETE'
        assert villager.meals_consumed == 1
finally:
    candidate.close()
''')

    def test_capture_keeps_aliased_account_receipts_separate(self):
        self.run_world(FIXTURE + '''
from tiny_items import FoodItem, ItemInventory

other = second_actor()
template = stage_input(actor, other)
shared = {}
template['economy']['accounts'] = [
    {'actor_id': str(villager.uuid), 'balance_cents': 0, 'state': shared} for villager in (actor, other)]
food = FoodItem('Meal', '', 3, True, 1, 2, controller.action_system, calories=100)
apply_attribute_change(actor, graph, 'inventory', lambda _: ItemInventory(food_items=[food]))
apply_attribute_change(actor, graph, 'hunger_level', lambda _: 85)
apply_attribute_change(actor, graph, 'energy', lambda _: 80)
meal, = food.get_possible_interactions()
assert controller._execute_single_action(actor, meal)
document = persisted(template)
accounts = {row['actor_id']: row['state'] for row in document['economy']['accounts']}
assert accounts[str(actor.uuid)]['last_meal_slot'] == 0 and accounts[str(actor.uuid)]['meals_consumed'] == 1
assert accounts[str(other.uuid)]['last_meal_slot'] == -1 and accounts[str(other.uuid)]['meals_consumed'] == 0
assert shared == {}
candidate = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    staged = candidate.graph_manager.resolve_node(actor.uuid, 'character')
    stock, = staged.inventory.get_food_items()
    replay, = stock.get_possible_interactions()
    candidate.paused = False
    assert not candidate._execute_single_action(staged, replay)
    assert stock.quantity == 1 and staged.meals_consumed == 1
finally:
    candidate.close()
''')

    def test_capture_keeps_aliased_production_receipts_separate(self):
        self.run_world(FIXTURE + '''
document = persisted(stage_input(actor))
primary = document['world']['buildings'][0]
primary['state']['resources']['materials'] = 16
inactive = deepcopy(primary)
inactive['id'] = 'inactive-workshop'
inactive['state']['name'] = 'Inactive workshop'
inactive['state']['resources']['materials'] = 0
document['world']['buildings'].append(inactive)
game = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    game.paused = False
    game.update_game_state(12.5)
    first = game._restored_world.buildings[primary['id']]
    assert game.building_manager.last_production_tick[str(first.uuid)] == 12.5
    live_primary = first.get_resource_levels()
    live_inactive = game._restored_world.buildings[inactive['id']].get_resource_levels()
    shared_receipt = {}
    document['economy']['production'] = [
        {'building_id': row['id'], 'state': shared_receipt} for row in (primary, inactive)]
    # A caller can also reuse the same world-state template for multiple buildings.
    inactive['state'] = primary['state']
    saved = decode_snapshot(encode_snapshot(game.capture_actor_snapshot(document)))
    ticks = {row['building_id']: row['state']['last_production_tick']
             for row in saved['economy']['production']}
    assert ticks == {primary['id']: 12.5, inactive['id']: 0} and shared_receipt == {}
    replay = GameplayController.from_actor_snapshot(saved, time_manager=restored_clock(), config=config)
    try:
        replay.paused = False
        replay.update_game_state(0)
        assert replay._restored_world.buildings[primary['id']].get_resource_levels() == live_primary
        assert replay._restored_world.buildings[inactive['id']].get_resource_levels() == live_inactive
    finally:
        replay.close()
finally:
    game.close()
''')

    def test_badges_and_nine_shifts_restore_before_the_next_real_shift(self):
        self.run_world(FIXTURE + '''
from actions import Action, WorkAction
from tiny_economic_simulation import WORK_INTERVAL
from tiny_jobs import JobManager

template = stage_input(actor)
JobManager().assign_character_to_job(actor, 'Farmer')
for field, value in (('wealth_money', 10), ('social_wellbeing', 20), ('job_performance', 20)):
    apply_attribute_change(actor, graph, field, lambda _, value=value: value)
for slot in range(9):
    controller.economic_simulation.advance(slot * WORK_INTERVAL)
    for field, value in (('energy', 80), ('hunger_level', 0)):
        apply_attribute_change(actor, graph, field, lambda _, value=value: value)
    assert controller._execute_single_action(actor, WorkAction('Farmer', graph_manager=graph))
assert actor.work_shifts_completed == graph.G.nodes[actor]['work_shifts_completed'] == 9
assert 'first_work' in actor.achievements and 'diligent_worker' not in actor.achievements
document = persisted(template)
state = next(row['state'] for row in document['actors'] if row['id'] == str(actor.uuid))
assert state['achievement_ids'] == sorted(actor.achievements)
assert state['work_shifts_completed'] == 9
assert type(state['last_work_slot']) is int and state['last_work_slot'] == 8
before = (dict(graph.G.nodes[actor]), set(actor.achievements), actor.job)
for field, invalid in (('achievement_ids', None), ('achievement_ids', ['unknown']),
                       ('achievement_ids', ['first_work', 'first_work']),
                       ('achievement_ids', [1]), ('work_shifts_completed', -1),
                       ('work_shifts_completed', True), ('work_shifts_completed', 9.0),
                       ('work_shifts_completed', None), ('last_work_slot', 8.5),
                       ('last_work_slot', True)):
    broken = deepcopy(document)
    target = next(row['state'] for row in broken['actors'] if row['id'] == str(actor.uuid))
    target[field] = invalid
    try:
        GameplayController.from_actor_snapshot(broken, time_manager=restored_clock(), config=config)
        raise AssertionError((field, invalid))
    except SnapshotFormatError:
        pass
    assert (dict(graph.G.nodes[actor]), set(actor.achievements), actor.job) == before

legacy = deepcopy(document)
legacy_state = next(row['state'] for row in legacy['actors'] if row['id'] == str(actor.uuid))
del legacy_state['achievement_ids']
del legacy_state['work_shifts_completed']
legacy_state['last_work_slot'] = 8.0  # Older captures of actual work used an integral float.
old = GameplayController.from_actor_snapshot(legacy, time_manager=restored_clock(), config=config)
try:
    restored = old.graph_manager.resolve_node(actor.uuid, 'character')
    assert old.paused and restored.achievements == set()
    assert restored.work_shifts_completed == old.graph_manager.G.nodes[restored]['work_shifts_completed'] == 0
    assert type(restored.last_work_slot) is int and restored.last_work_slot == 8
finally:
    old.close()

candidate = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    restored = candidate.graph_manager.resolve_node(actor.uuid, 'character')
    restored_node = candidate.graph_manager.G.nodes[restored]
    assert candidate.paused and restored.achievements == actor.achievements
    assert restored.work_shifts_completed == restored_node['work_shifts_completed'] == 9
    assert candidate.capture_actor_snapshot(document)['actors'] == document['actors']
    restored.achievements.discard('first_work')
    candidate.paused = False
    assert candidate._execute_single_action(restored, Action('Workshop tour', [], [], graph_manager=candidate.graph_manager))
    assert 'first_work' not in restored.achievements and 'diligent_worker' not in restored.achievements
    candidate.economic_simulation.advance(9 * WORK_INTERVAL)
    for field, value in (('energy', 80), ('hunger_level', 0)):
        apply_attribute_change(restored, candidate.graph_manager, field, lambda _, value=value: value)
    work = WorkAction('Farmer', graph_manager=candidate.graph_manager)
    assert candidate._execute_single_action(restored, work)
    assert restored.work_shifts_completed == restored_node['work_shifts_completed'] == 10
    assert {'first_work', 'diligent_worker'} <= restored.achievements
    assert not candidate._execute_single_action(restored, work)
    assert restored.work_shifts_completed == restored_node['work_shifts_completed'] == 10
finally:
    candidate.close()
''')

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
bond = template['relationships'][0]['state']
bond['strength'] = .6
graph.G.add_edge(actor, other, key='character_character', type='character_character', **deepcopy(bond))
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
actor.goals[1][1].target = tool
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
captured = controller.capture_actor_snapshot(template)
career = next(row for row in captured['actors'] if row['id'] == str(actor.uuid))['state']['career']
live_hours = graph.get_character_state(actor)['job_experience_hours']
career['job_experience_hours']['Gardener'] = 200
assert live_hours['Gardener'] == 52
live_hours['Gardener'] = 53
assert career['job_experience_hours']['Gardener'] == 200
live_hours['Gardener'] = 52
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
    assert first.goals[1][1].target is new_stacks[2]
    assert not candidate.graph_manager.world_state.has_node(tool.uuid)
    assert type(new_stacks[3]) is ItemObject and new_stacks[3].item_type == 'materials'
    assert first.equipped_tool_id == tool.uuid and first.has_investment()
    assert jobs.career_checkpoint(first) == jobs.career_checkpoint(actor)
    assert candidate._restored_world.buildings['workshop'].owner is first
    assert candidate._restored_economy == document['economy']
    assert random.getstate() == before_rng
    assert persisted(template)['actors'] == document['actors']
    assert candidate.capture_actor_snapshot(document)['actors'] == document['actors']
    original_talk = next(action for action in actor.character_actions if action.name == 'Talk')
    restored_talk = next(action for action in first.character_actions if action.name == 'Talk')
    original_effects = deepcopy(original_talk.effects)
    restored_talk.effects[0]['targets'].append('target')
    restored_talk.add_effect({'targets': ['initiator'], 'attribute': 'energy', 'change_value': 1})
    assert original_talk.effects == original_effects
    friendship, = first.get_friendship_grid()
    assert friendship['trust_level'] == .25 and friendship['character_id'] is second
    assert first.define_descriptors()['friendship_count'] == 1
    candidate.paused = False
    with patch.object(candidate, '_update_character', wraps=candidate._update_character) as update_actor:
        candidate.update_game_state(.1)
    updated = [call.args[0].uuid for call in update_actor.call_args_list]
    assert updated == [second.uuid, first.uuid] and passive.uuid not in updated
    assert not candidate._runtime_halted()
    relationship = candidate.graph_manager.G[first][second]['character_character']
    assert .59 < relationship['strength'] < .6
    assert first.get_friendship_grid()[0]['character_id'] is second
    print({'actor_goal_order': [[name for _, name in profile['ranking']] for profile in expected],
           'completion': [profile['conditions'] for profile in expected],
           'owned_stacks': len(new_stacks), 'actors_ticked': len(updated)})
finally:
    candidate.close()
''')

    def test_restored_relationships_drive_talk_and_decay(self):
        self.run_world(FIXTURE + '''
from actions import TalkAction
from math import isclose

other = second_actor()
template = stage_input(actor, other)
forward_row = template['relationships'][0]
forward_row['state'].update(
    relationship_type='friend', strength=.65, strength_scale=1, emotional=.4,
    historical=99, interaction_count=1, interaction_frequency=.3,
    interaction_log={'1700000000.25': [1, .1, .4, 1700000001.25]},
)
template['relationships'].append({
    'id': 'reverse-bond', 'kind': 'social',
    'source_id': str(other.uuid), 'target_id': str(actor.uuid),
    'state': {
        'relationship_type': 'acquaintance', 'strength': 29., 'strength_scale': 100,
        'trust': .7, 'emotional': -.3, 'historical': 15,
        'interaction_count': 1, 'interaction_frequency': .2,
        'interaction_log': {'1700000002.5': [2, -.1, -.3, 1700000004.5]},
    },
})
# Seed the same native history that an uninterrupted run would carry.
for left, right, row in ((actor, other, forward_row), (other, actor, template['relationships'][1])):
    native = deepcopy(row['state'])
    native['interaction_log'] = {float(stamp): tuple(entry) for stamp, entry in native['interaction_log'].items()}
    graph.G.add_edge(left, right, key='character_character', type='character_character', **native)
document = persisted(template)
original_document = deepcopy(document)
candidate = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    assert candidate.paused
    restored = candidate.graph_manager
    a, b = (restored.resolve_node(villager.uuid, 'character') for villager in (actor, other))
    assert a is not actor and b is not other
    assert list(restored.G.get_edge_data(a, b, default={})) == ['character_character']
    assert list(restored.G.get_edge_data(b, a, default={})) == ['character_character']
    forward, reverse = (restored.G[left][right]['character_character']
                        for left, right in ((a, b), (b, a)))
    for left, edge in ((a, forward), (b, reverse)):
        row = next(row for row in document['relationships'] if row['source_id'] == str(left.uuid))
        for key, value in row['state'].items():
            if key == 'interaction_log':
                assert edge[key] == {float(time): tuple(entry) for time, entry in value.items()}
            else:
                assert edge[key] == value
    assert candidate.get_social_networks()['relationships'] == {a.uuid: {b.uuid: 65}, b.uuid: {a.uuid: 29}}
    for left, right, strength, trust in ((a, b, 65, .25), (b, a, 29, .7)):
        view, = left.get_friendship_grid()
        assert view['character_id'] is right and view['relationship_strength'] == strength
        assert view['trust_level'] == trust
        assert restored.get_character_relationships(left)[right.uuid]['strength'] == strength
    assert restored.analyze_character_relationships(a)['relationship_types'] == {'friend': 1}
    assert restored.analyze_character_relationships(b)['relationship_types'] == {'acquaintance': 1}
    assert candidate.action_resolver.resolve_action('Talk', a).target is b
    assert candidate.action_resolver.resolve_action('Talk', b).target is a
    before_forward, before_reverse = (dict(edge['interaction_log']) for edge in (forward, reverse))

    candidate.weather_system['current_weather'] = 'clear'
    candidate.paused = False
    talk = TalkAction(a, b, graph_manager=restored)
    assert candidate.apply_decision({'type': 'character_action', 'character_id': a.uuid, 'action': talk}, None)
    candidate.update_game_state(1)
    talks = [row for row in candidate.action_resolver.execution_history if row['action_name'] == 'Talk']
    assert len(talks) == 1 and talks[0]['success'], talks
    assert restored.G[a][b]['character_character'] is forward
    assert forward['interaction_count'] == len(forward['interaction_log']) == 2
    assert before_forward.items() <= forward['interaction_log'].items()
    interaction, = forward['interaction_log'].keys() - before_forward.keys()
    _, emotion_before, emotion_after, _ = forward['interaction_log'][interaction]
    assert emotion_after > emotion_before
    assert reverse['interaction_count'] == 1 and reverse['interaction_log'] == before_reverse
    strengths = forward['strength'], reverse['strength']
    histories = dict(forward['interaction_log']), dict(reverse['interaction_log'])

    candidate.update_game_state(.5)
    assert isclose(forward['strength'], strengths[0] - .0005)
    assert isclose(reverse['strength'], strengths[1] + .05)
    assert (forward['interaction_log'], reverse['interaction_log']) == histories
    trust = forward['trust']
    assert restored.update_character_character_edge(a, b, impact_factor=1, impact_value=-.1)
    assert forward['trust'] < trust
    # The completed manual Talk request is outside the portable plan contract.
    candidate._clear_plan_execution()
    empty_template = deepcopy(document)
    empty_template['relationships'] = []
    recaptured = decode_snapshot(encode_snapshot(candidate.capture_actor_snapshot(empty_template)))
    by_id = {row['id']: row['state'] for row in recaptured['relationships']}
    assert set(by_id) == {'old-friends', 'reverse-bond'}
    assert by_id['old-friends']['trust'] == forward['trust']
    assert by_id['old-friends']['interaction_count'] == len(forward['interaction_log']) == 3
    assert by_id['reverse-bond']['interaction_count'] == 1
    continued = GameplayController.from_actor_snapshot(recaptured, time_manager=restored_clock(), config=config)
    try:
        new_graph = continued.graph_manager
        new_a, new_b = (new_graph.resolve_node(villager.uuid, 'character') for villager in (a, b))
        new_edge = new_graph.G[new_a][new_b]['character_character']
        assert continued.paused and new_edge['interaction_log'] == forward['interaction_log']
        continued.paused = False
        assert continued._execute_single_action(new_a, TalkAction(new_a, new_b, graph_manager=new_graph))
        assert new_edge['interaction_count'] == 4 and forward['interaction_count'] == 3
        assert forward['interaction_log'].items() <= new_edge['interaction_log'].items()
    finally:
        continued.close()
    assert document == original_document
    assert not candidate._runtime_halted()
finally:
    candidate.close()
''')

    def test_sparse_restored_relationship_reads_neutral_before_talk(self):
        self.run_world(FIXTURE + '''
from math import isclose

other = second_actor()
template = stage_input(actor, other)
template['relationships'].append({
    'id': 'deferred-mentorship', 'kind': 'mentorship',
    'source_id': str(actor.uuid), 'target_id': str(other.uuid), 'state': {'tags': ['family']},
})
document = persisted(template)
candidate = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    restored = candidate.graph_manager
    a, b = (restored.resolve_node(villager.uuid, 'character') for villager in (actor, other))
    assert list(restored.G[a][b]) == ['character_character']
    deferred, = candidate._restored_relationships
    saved_mentorship = next(row for row in document['relationships'] if row['kind'] == 'mentorship')
    assert deferred == saved_mentorship and deferred is not saved_mentorship
    deferred['state']['tags'].append('candidate-only')
    assert saved_mentorship['state']['tags'] == ['family']
    edge = restored.G[a][b]['character_character']
    assert edge['interactions'] == ['planting'] and 'interaction_log' not in edge
    assert a.get_friendship_grid()[0]['relationship_strength'] == 50

    candidate.weather_system['current_weather'] = 'clear'
    candidate.paused = False
    decision = {'type': 'character_action', 'character_id': a.uuid,
                'action': {'name': 'Talk', 'target': str(b.uuid)}}
    assert candidate.apply_decision(decision, None)
    candidate.update_game_state(1)
    assert edge['interaction_count'] == len(edge['interaction_log']) == 1
    assert isclose(a.get_friendship_grid()[0]['relationship_strength'], 50.9)
finally:
    candidate.close()
''')

    def test_invalid_relationships_leave_the_source_controller_untouched(self):
        self.run_world(FIXTURE + '''
from tiny_globals import get_global_graph_manager

other = second_actor()
document = persisted(stage_input(actor, other))
source_global = get_global_graph_manager()
source_edges = [(left, right, key, deepcopy(state))
                for left, right, key, state in graph.G.edges(keys=True, data=True)]
for field, change in (
    ('target_id', lambda rows: rows[0].update(target_id='missing-villager')),
    ('interaction_log', lambda rows: rows[0]['state'].update(interaction_log={'bad-timestamp': [1, 0, 0, 0]})),
    ('interaction_frequency', lambda rows: rows[0]['state'].update(interaction_frequency=10**400)),
    ('interaction_log', lambda rows: rows[0]['state'].update(interaction_log={'0': [1, 0, 0, 10**400]})),
    ('interaction_log', lambda rows: rows[0]['state'].update(interaction_log={'-1e308': [1, 0, 0, 1e308]})),
    ('historical', lambda rows: rows[0]['state'].update(historical=200)),
    ('relationship_type', lambda rows: rows[0]['state'].update(relationship_type=[])),
    ('strength_scale', lambda rows: rows[0]['state'].update(strength_scale=2)),
    ('directed', lambda rows: rows.append(dict(rows[0], id='duplicate-direction'))),
):
    invalid = deepcopy(document)
    change(invalid['relationships'])
    try:
        unexpected = GameplayController.from_actor_snapshot(invalid, time_manager=restored_clock(), config=config)
    except SnapshotFormatError as error:
        assert 'relationships' in str(error) and field in str(error), str(error)
    else:
        unexpected.close()
        raise AssertionError(f'Invalid relationship {field} was published')
    assert get_global_graph_manager() is source_global
    assert controller.graph_manager is graph
    assert list(graph.G.edges(keys=True, data=True)) == source_edges
    assert not controller._runtime_halted()
''')

    def test_partners_are_canonical_and_recapture_tracks_graph_changes(self):
        self.run_world(FIXTURE + '''
from social_model import SocialModel
from tiny_characters import PersonalityTraits

other = second_actor()
passive = Character('Passive partner', 28, graph_manager=graph, memory_mode='basic',
                    personality_traits=PersonalityTraits(), gametime_manager=controller.gametime_manager)
template = stage_input(actor, other, passive)
controller.characters = {actor.uuid: actor, other.uuid: other}
graph.set_character_partner(actor, passive, state={'exclusive': True, 'tags': ['shared garden'],
                                                  'relationship_type': 'household'})
graph.set_character_partner(actor, other, state={'tags': ['family']})
graph.set_character_partner(other, actor)
first = persisted(template)
assert first['relationships'] == persisted(template)['relationships']
first_rows = {(row['kind'], row['source_id'], row['target_id']): row for row in first['relationships']}
exclusive_row = first_rows['partner', str(actor.uuid), str(passive.uuid)]
assert exclusive_row['state']['exclusive'] is True

candidate = GameplayController.from_actor_snapshot(first, time_manager=restored_clock(), config=config)
try:
    restored = candidate.graph_manager
    a, b, c = (restored.resolve_node(villager.uuid, 'character') for villager in (actor, other, passive))
    assert candidate.paused and c.uuid not in candidate.characters and c is not passive
    assert a.exclusive_relationship is c and b.exclusive_relationship is None
    assert set(a.romantic_relationships) == {b, c} and b.romantic_relationships == [a]
    assert c.get_partners() == {}
    a.get_partners()[c]['tags'].append('view mutation')
    assert restored.get_character_partners(a)[c]['tags'] == ['shared garden']
    descriptors = a.define_descriptors()
    assert descriptors['exclusive_partner'] == c.name and descriptors['relationship_status'] == 'in_relationship'
    assert b.define_descriptors()['relationship_status'] == 'in_relationship'
    assert c.name in str(a) and b.name in repr(a)
    assert set(restored.get_character_relationships(a)) == {b.uuid}
    assert restored.retrieve_characters_relationships(b) == {}
    assert restored.analyze_character_relationships(a)['total_relationships'] == 1
    assert restored._relationship_key(a, c) is None
    assert a.get_friendship_grid()[0]['character_id'] is b and len(a.get_friendship_grid()) == 1
    offers = restored.get_possible_actions(a)
    assert any(offer['action'].target is b for offer in offers if offer['name'] == 'Talk')
    assert not any(offer['action'].target is c for offer in offers if offer['name'] == 'Talk')
    assert any(offer['action'].target is a for offer in restored.get_possible_actions(b) if offer['name'] == 'Talk')
    partner_before = a.get_partners()
    raw_partner = deepcopy(restored.G[a][c]['partner'])
    direct_model = SocialModel(restored.world_state)
    assert set(direct_model.retrieve_characters_relationships(a)) == {b}
    restored.update_relationship_status(a, c, {'trust': .2})
    direct_model.update_relationship_status(a, c, {'trust': .2})
    restored.update_relationship_status(a, b, {'trust': .125})
    direct_model.update_relationship_status(a, b, {'trust': .125})
    restored.update_social_relationships(1)
    assert a.get_partners() == partner_before
    assert restored.G[a][b]['character_character']['trust'] == .5
    assert restored.G[a][c]['partner'] == raw_partner

    restored.remove_character_partner(a, b)
    restored.set_character_partner(a, c, state={'exclusive': True, 'tags': ['orchard']})
    second = decode_snapshot(encode_snapshot(candidate.capture_actor_snapshot(first)))
    rows = {(row['kind'], row['source_id'], row['target_id']): row for row in second['relationships']}
    assert ('partner', str(a.uuid), str(b.uuid)) not in rows
    assert rows['partner', str(a.uuid), str(c.uuid)] == dict(exclusive_row, state={'exclusive': True, 'tags': ['orchard']})
    assert rows['social', str(a.uuid), str(b.uuid)]['state']['trust'] == .5
    assert first_rows['partner', str(actor.uuid), str(passive.uuid)]['state']['tags'] == ['shared garden']
    final = GameplayController.from_actor_snapshot(second, time_manager=restored_clock(), config=config)
    try:
        final_a, final_b, final_c = (final.graph_manager.resolve_node(villager.uuid, 'character') for villager in (a, b, c))
        assert final_a.romantic_relationships == [final_c] and final_a.exclusive_relationship is final_c
        assert final_b.romantic_relationships == [final_a]
        final.graph_manager.remove_character_partner(final_a, final_c)
        assert final_a.define_descriptors()['relationship_status'] == 'single'
    finally:
        final.close()
finally:
    candidate.close()
''')

    def test_targetless_talk_selects_the_same_actor_after_restore(self):
        self.run_world(FIXTURE + '''
from actions import TalkAction
from tiny_characters import PersonalityTraits

other = second_actor()
third = Character('Other Talk target', 28, graph_manager=graph, memory_mode='basic',
                  personality_traits=PersonalityTraits(), gametime_manager=controller.gametime_manager)
template = stage_input(actor, other, third)
graph.G.remove_edge(actor, other, key='character_character')
preferred, alternate = sorted((other, third), key=lambda villager: villager.uuid)
for recipient in (alternate, preferred):
    graph.G.add_edge(actor, recipient, key='character_character', type='character_character',
                     strength=40, trust=.4)
assert list(graph.G.successors(actor))[-2:] == [alternate, preferred]
before = controller.action_resolver.resolve_action('Talk', actor)
assert before.target is preferred

candidate = GameplayController.from_actor_snapshot(persisted(template), time_manager=restored_clock(), config=config)
try:
    restored = candidate.graph_manager
    a, b, c = (restored.resolve_node(villager.uuid, 'character') for villager in (actor, preferred, alternate))
    assert list(restored.G.successors(a))[-2:] == [b, c]
    after = candidate.action_resolver.resolve_action('Talk', a)
    assert after.target is b and after.target.uuid == before.target.uuid
    explicit = candidate.action_resolver.resolve_action({'name': 'Talk', 'target': str(c.uuid)}, a)
    assert explicit.target is c
    alternate_edge = deepcopy(restored.G[a][c]['character_character'])
    candidate.paused = False
    # Like the social quest hook, use the selected villager with the native Talk action.
    assert candidate._execute_single_action(a, TalkAction(a, after.target, graph_manager=restored))
    selected_edge = restored.G[a][b]['character_character']
    assert selected_edge.get('interaction_count') == 1, selected_edge
    assert restored.G[a][c]['character_character'] == alternate_edge
finally:
    candidate.close()
''')

    def test_rejected_partner_edges_do_not_publish_a_partial_graph(self):
        self.run_world(FIXTURE + '''
import random
from tiny_characters import PersonalityTraits
from tiny_globals import get_global_graph_manager

other = second_actor()
third = Character('Third partner', 28, graph_manager=graph, memory_mode='basic',
                  personality_traits=PersonalityTraits(), gametime_manager=controller.gametime_manager)
template = stage_input(actor, other, third)
graph.set_character_partner(actor, other, state={'exclusive': True})
document = persisted(template)
baseline = (get_global_graph_manager(), random.getstate(), controller.gametime_manager,
            dict(controller.characters), actor.get_partners(), deepcopy(document))
for target, state, expected in (
    ('missing-actor', {}, 'target_id'),
    (str(actor.uuid), {}, 'distinct'),
    (str(other.uuid), {}, 'directed'),
    (str(third.uuid), {'exclusive': 'yes'}, 'exclusive'),
    (str(third.uuid), {'exclusive': True}, 'only one outgoing exclusive partner'),
):
    invalid = deepcopy(document)
    invalid['relationships'].append({'id': 'bad-partner', 'kind': 'partner', 'source_id': str(actor.uuid),
                                     'target_id': target, 'state': state})
    incoming_clock = restored_clock()
    calendar = incoming_clock.get_calendar()
    clock_before = (calendar.real_time_begin, calendar.accumulated_timer)
    try:
        unexpected = GameplayController.from_actor_snapshot(invalid, time_manager=incoming_clock, config=config)
    except SnapshotFormatError as error:
        assert 'bad-partner' in str(error) and expected in str(error), str(error)
    else:
        unexpected.close()
        raise AssertionError((target, state))
    assert controller.graph_manager is graph
    assert (get_global_graph_manager(), random.getstate(), controller.gametime_manager,
            dict(controller.characters), actor.get_partners(), document) == baseline
    assert (calendar.real_time_begin, calendar.accumulated_timer) == clock_before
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

    def test_pending_event_plan_keeps_the_occurrence_and_request(self):
        self.run_world(FIXTURE + '''
from tiny_event_handler import Event

template = stage_input(actor)
apply_attribute_change(actor, graph, 'safety', lambda _: 75)
apply_attribute_change(actor, graph, 'energy', lambda _: 60)
event = Event('Cold front', controller.event_handler._now(), 'weather', 5, -5, participants=[actor],
              action_system=controller.action_system)
controller.events.append(event)
controller.update_game_state(.25)
queued, = controller._plan_records[actor.uuid]['pending']
origin = queued['event_origin']
assert origin.occurrence_id == controller.event_handler.last_successful_occurrences[id(event)]
detached = controller.capture_actor_snapshot(template)
detached['plans'][0]['state']['pending'][0]['event_origin']['name'] = 'Edited copy'
assert origin.name == 'Cold front'
document = persisted(template)
candidate = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    rebound, = candidate._plan_records[actor.uuid]['pending']
    assert rebound['event_origin'] == origin
    assert rebound['request'].request_id == queued['request'].request_id
    candidate.paused = False
    for simulation in (controller, candidate):
        simulation.update_game_state(.75)
    old, = controller.action_resolver.execution_history
    new, = candidate.action_resolver.execution_history
    assert new['action_name'] == old['action_name'] == 'Take Shelter'
    assert new['plan'] == old['plan'] and new['event_origin'] == old['event_origin']
finally:
    candidate.close()
''')

    def test_owned_stock_can_be_dropped_after_a_partial_drop_and_restore(self):
        self.run_world(FIXTURE + '''
from tiny_items import FoodItem, ItemInventory, ItemObject

template = stage_input(actor)
stock = FoodItem('Plum', 'Ripe plum', 2, False, 1, 3, controller.action_system, calories=100)
assert apply_attribute_change(actor, graph, 'inventory', lambda _: ItemInventory(food_items=[stock]))
economy = controller.economic_simulation
assert any(action.choice_kind == 'drop_item' for action in economy.decision_view(actor).offers)
owned = next(row for row in persisted(template)['world']['items'] if row['id'] == str(stock.uuid))
assert economy.drop_item(actor, stock.uuid, 1)
ground = graph.get_item('Plum')
assert ground.quantity == 1 and stock.quantity == 2
ground_record = {**deepcopy(owned), 'id': str(ground.uuid), 'quantity': 1, 'location_id': 'location-home'}
ground_record['state']['position'] = list(ground.coordinates_location)
template['world']['items'].append(ground_record)
document = persisted(template)
candidate = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    restored = candidate.characters[actor.uuid]
    economy = candidate.economic_simulation
    assert candidate.graph_manager.get_item('Plum') is candidate._restored_world.ground_items[str(ground.uuid)]
    assert {action.target for action in economy.decision_view(restored).offers
            if action.choice_kind == 'drop_item'} == {stock.uuid}
    assert economy.drop_item(restored, stock.uuid, 2)
    assert not restored.inventory.get_food_items()
    assert stock.quantity == 2 and graph.get_item('Plum') is ground
finally:
    candidate.close()

for field in ('usability', 'stack_type'):
    bad = deepcopy(document)
    item = next(row for row in bad['world']['items'] if row['id'] == str(stock.uuid))
    if field == 'usability':
        del item['state'][field]
    else:
        item['state'][field] = 'unrecognized'
    try:
        restore_actors(bad, time_manager=restored_clock())
    except SnapshotFormatError as error:
        assert field in str(error) and str(stock.uuid) in str(error), str(error)
    else:
        raise AssertionError(f'Invalid owned {field} accepted')

generic = ItemObject('Scraps', 'An unsorted stack', 1, 1, 1, item_type='miscellaneous',
                     action_system=controller.action_system)
actor.inventory.add_item(generic)
generic_document = persisted(template)
restored = restore_actors(generic_document, time_manager=restored_clock()).actors[str(actor.uuid)]
assert restored.inventory.check_has_item_by_attribute_value('item_type', 'miscellaneous', '==')
generic_record = next(row for row in generic_document['world']['items'] if row['id'] == str(generic.uuid))
del generic_record['state']['stack_type']
try:
    restore_actors(generic_document, time_manager=restored_clock())
except SnapshotFormatError as error:
    assert str(generic.uuid) in str(error) and '.stack_type' in str(error), str(error)
else:
    raise AssertionError('Generic stack with a missing discriminator was accepted')
''')

    def test_native_condition_targets_and_safety_survive_the_first_tick(self):
        self.run_world(FIXTURE + '''
from tiny_utility_functions import UtilityGoal

template = stage_input(actor)
actor.site = None
actor.location = Location('North Road', 8, 15, 0, 0, controller.action_system)
assert apply_attribute_change(actor, graph, 'safety', lambda _: 90) == 90
condition_targets = (actor.name, actor.uuid)
goal = Goal('Stay safe', actor, actor.name, 1, 'Safe',
            {False: [Condition('safe', 'safety', target, 80) for target in condition_targets]},
            actor.goap_planner.evaluate_goal_importance, None, None, None, None, None, [],
            graph, 'basic', {'safety': 80})
actor.goals = [(1, goal)]
assert goal.check_completion()
assert controller.queue_plan_request(PlanRequest(actor.uuid, UtilityGoal('Safe', {'safety': 80})))
document = persisted(template)
candidate = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    restored = candidate.characters[actor.uuid]
    assert restored.site is None and restored.define_descriptors()['current_location'] == 'North Road'
    assert restored.safety == candidate.graph_manager.G.nodes[restored]['safety'] == 90
    restored_goal = restored.goals[0][1]
    assert restored_goal.target is restored and restored_goal.check_completion()
    assert all(condition.target is restored for condition in restored_goal.iter_completion_conditions())
    candidate.paused = False
    controller.update_game_state(1)
    candidate.update_game_state(1)
    assert candidate.get_plan_execution_state(restored)['phase'] == controller.get_plan_execution_state(actor)['phase'] == 'COMPLETE'
finally:
    candidate.close()

invalid = deepcopy(document)
invalid['actors'][0]['goals'][0]['goal']['conditions'][0]['conditions'][0]['value'] = []
try:
    restore_actors(invalid, time_manager=restored_clock())
except SnapshotFormatError as error:
    assert str(actor.uuid) in str(error) and '.value' in str(error), str(error)
else:
    raise AssertionError('Invalid numeric condition operand was accepted')

missing = deepcopy(document)
missing['plans'] = []
del missing['actors'][0]['state']['safety']
try:
    restore_actors(missing, time_manager=restored_clock())
except SnapshotFormatError as error:
    assert str(actor.uuid) in str(error) and '.target.safety' in str(error), str(error)
else:
    raise AssertionError('Full goal with a missing safety input was accepted')
''')

    def test_discarded_requests_do_not_reset_the_arrival_counter(self):
        self.run_world(FIXTURE + '''
from tiny_utility_functions import UtilityGoal

template = stage_input(actor)
daily = controller.strategy_manager.create_daily_request(actor)
assert controller.queue_plan_request(daily)
controller.update_game_state(1)
assert controller.get_plan_execution_state(actor)['phase'] == 'RUNNING'
extra = PlanRequest(actor.uuid, UtilityGoal('Satisfied', {'energy': 1}), priority=(9, 0))
assert controller.queue_plan_request(extra)
controller.update_game_state(1)
assert controller.get_plan_execution_state(actor)['phase'] == 'COMPLETE'
controller.update_game_state(1)
record = controller._plan_records[actor.uuid]
assert record['active']['arrival'] == 1 and record['pending'] == [] and controller._request_counter == 2
document = persisted(template)
candidate = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    restored = candidate.characters[actor.uuid]
    next_request = PlanRequest(actor.uuid, UtilityGoal('Another goal', {'energy': 99}), priority=(9, 0))
    for engine in (controller, candidate):
        assert engine.queue_plan_request(next_request)
        arrived, = engine._plan_records[actor.uuid]['pending']
        assert arrived['arrival'] == 3
finally:
    candidate.close()

for phase in ('RUNNING', 'COMPLETE'):
    bad = deepcopy(document)
    active = bad['plans'][0]['state']['active']
    active['phase'], active['request'] = phase, None
    try:
        restore_actors(bad, time_manager=restored_clock())
    except SnapshotFormatError as error:
        assert str(actor.uuid) in str(error) and '.request' in str(error), str(error)
    else:
        raise AssertionError(f'Requestless {phase} daily plan was accepted')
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

    def test_capture_tracks_live_workshop_added_to_restored_map(self):
        self.run_world(FIXTURE + '''
from tiny_buildings import Building

document = persisted(stage_input(actor))
visual = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    lot_id = 'north-lot'
    building_id = 'north-workshop'
    lot = Location('North lot', 310, 240, 16, 16, visual.action_system,
                   location_id=runtime_uuid('locations', lot_id))
    visual.graph_manager.add_location_node(lot)
    visual.map_controller.add_location(lot)
    mill = Building('North mill', 310, 240, 16, 16, 16, action_system=visual.action_system,
                    building_type='workshop', location=lot, building_manager=visual.building_manager,
                    building_id=runtime_uuid('buildings', building_id))
    visual.map_controller.add_building(mill)
    document['world']['locations'].append(
        {'id': lot_id, 'kind': 'building', 'state': {'name': lot.name, 'position': [310, 240], 'size': [16, 16]}})
    document['world']['buildings'].append(
        {'id': building_id, 'kind': 'workshop', 'location_id': lot_id,
         'state': {'name': mill.name, 'condition': 100, 'resources': mill.get_resource_levels()}})
    east_key = str(runtime_uuid('buildings', 'east-workshop')).upper()
    legacy_buildings = (
        ('east-workshop', east_key, {'uuid': east_key, 'type': 'workshop', 'name': 'East mill'}),
        ('west-workshop', 'West mill', {'type': 'workshop', 'name': 'West mill'}),
        ('central-workshop', 'Central mill', {'uuid': None, 'type': 'workshop', 'name': 'Central mill'}),
        ('river-workshop', 'River mill', {'uuid': '', 'type': 'workshop', 'name': 'River mill'}),
    )
    for legacy_id, legacy_key, data in legacy_buildings:
        visual.map_controller.buildings.append(data)
        visual.building_manager.register_building(legacy_key, 'workshop')
        document['world']['buildings'].append(
            {'id': legacy_id, 'kind': 'workshop', 'location_id': lot_id,
             'state': {'name': data['name'], 'condition': 100,
                       'resources': visual.building_manager.get_building_resources(legacy_key)}})
    visual.paused = False
    visual.update_game_state(12.5)
    live = mill.get_resource_levels()
    assert (live['materials'], live['tools'], live['goods']) == (46, 13, 2)
    for _, legacy_key, _ in legacy_buildings:
        assert visual.building_manager.get_building_resources(legacy_key) == live
    new_id = 'unregistered-workshop'
    new_key = runtime_uuid('buildings', new_id)
    new_mill = Building('New mill', 310, 240, 16, 16, 16, action_system=visual.action_system,
                        building_type='workshop', location=lot, building_id=new_key)
    visual.map_controller.add_building(new_mill)
    document['world']['buildings'].append(
        {'id': new_id, 'kind': 'workshop', 'location_id': lot_id,
         'state': {'name': new_mill.name, 'condition': 100, 'resources': new_mill.get_resource_levels()}})
    assert visual.building_manager.get_building_resources(str(new_key)) is None
    saved = decode_snapshot(encode_snapshot(visual.capture_actor_snapshot(document)))
    production = {row['building_id']: row['state'] for row in saved['economy']['production']}
    assert production[building_id]['last_production_tick'] == 12.5
    for legacy_id, _, _ in legacy_buildings:
        assert production[legacy_id]['last_production_tick'] == 12.5
    headless = GameplayController.from_actor_snapshot(saved, time_manager=restored_clock(),
                                                        config={**config, 'headless': True})
    try:
        restored = headless._restored_world.buildings[building_id]
        assert headless.building_manager.get_building_resources(str(new_key)) is None
        headless.paused = False
        headless.update_game_state(0)
        visual.update_game_state(0)
        assert restored.get_resource_levels() == live
        for legacy_id, _, _ in legacy_buildings:
            assert headless._restored_world.buildings[legacy_id].get_resource_levels() == live
        for game in (headless, visual):
            pool = game.building_manager.building_resources[str(new_key)]
            assert (pool.materials, pool.tools, pool.goods) == (50, 10, 0)
            assert game.building_manager.last_production_tick[str(new_key)] == 0
            game.update_game_state(.25)
            assert (pool.materials, pool.tools, pool.goods) == (46, 13, 2)
            assert game.building_manager.last_production_tick[str(new_key)] == 12.75
    finally:
        headless.close()
finally:
    visual.close()
''')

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

    def test_shared_site_targets_and_crossing_use_canonical_location(self):
        self.run_world(FIXTURE + '''
from tiny_storytelling_engine import CharacterActionTrigger

other = second_actor()
template = stage_input(actor, other)
template['world']['locations'][0]['state']['name'] = 'Home'
actor.location.name = 'Home'
template['world']['locations'].extend([
    {'id': 'market-square', 'kind': 'outdoor',
     'state': {'name': 'Market', 'position': [60, 0], 'size': [60, 60]}},
    {'id': 'village-region', 'kind': 'outdoor',
     'state': {'name': 'Village', 'position': [0, 0], 'size': [120, 80]}},
])
actor.path = [(61, 15)]
actor.destination = (61, 15)
document = persisted(template)
candidate = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    world = candidate.graph_manager
    first, second = candidate.characters.values()
    same_site = Action('Greet nearby', [], [
        {'targets': ['target_character_in_location'], 'attribute': 'social_wellbeing', 'change_value': 1},
    ], target=second.uuid, graph_manager=world)
    initial = second.social_wellbeing
    assert same_site.execute(first, world)
    assert second.social_wellbeing == initial + 1
    assert any(action.name == 'Sleep' for action in candidate.strategy_manager._build_daily_action_candidates(first))
    handler = candidate.event_handler
    trigger = CharacterActionTrigger({'Greet nearby'}, location_conditions={'location_name': 'Market'})
    handler.add_character_action_monitor('market-greeting', trigger)
    assert not handler._should_trigger_story_event('market-greeting', trigger, first, 'Greet nearby', {})
    candidate.map_controller.update_character_position(first.uuid, 100)
    assert handler._should_trigger_story_event('market-greeting', trigger, first, 'Greet nearby', {})
    assert candidate._restored_world.locations['village-region'].contains_point(*first.coordinates_location)
    assert first.site is candidate._restored_world.locations['market-square']
    assert world.G.nodes[first]['site'] is first.site and first.define_descriptors()['current_location'] == 'Market'
    assert first.home is second.site is candidate._restored_world.locations['location-home']
    assert not any(action.name == 'Sleep' for action in candidate.strategy_manager._build_daily_action_candidates(first))
    same_site.execute(first, world)
    assert second.social_wellbeing == initial + 1
    recaptured = candidate.capture_actor_snapshot(document)
    row = next(row for row in recaptured['actors'] if row['id'] == str(first.uuid))
    assert row['location_id'] == 'market-square' and row['position'] == [61, 15]

    first.path = [(125, 15)]
    candidate.map_controller.update_character_position(first.uuid, 100)
    assert first.site is None and world.G.nodes[first]['site'] is None
    assert first.define_descriptors()['current_location'] == 'Outdoors'
    assert not handler._should_trigger_story_event('market-greeting', trigger, first, 'Greet nearby', {})
    assert not any(action.name == 'Sleep' for action in candidate.strategy_manager._build_daily_action_candidates(first))

    first.set_coordinates_location((61, 15))
    assert world.G.nodes[first]['coordinates_location'] == (125, 15)
    world.update_location(first, first.get_coordinates_location())
    assert first.site is world.G.nodes[first]['site'] is candidate._restored_world.locations['market-square']
    assert handler._should_trigger_story_event('market-greeting', trigger, first, 'Greet nearby', {})
    recaptured = candidate.capture_actor_snapshot(document)
    row = next(row for row in recaptured['actors'] if row['id'] == str(first.uuid))
    assert row['location_id'] == 'market-square' and row['position'] == [61, 15]
finally:
    candidate.close()
''')

    def test_candidate_can_render_after_source_controller_closes(self):
        self.run_world(FIXTURE + '''
import pygame

document = persisted(stage_input(actor))
candidate = GameplayController.from_actor_snapshot(document, time_manager=restored_clock(), config=config)
try:
    assert candidate.screen is controller.screen
    controller.close()
    assert pygame.display.get_surface() is candidate.screen and pygame.font.get_init()
    candidate.map_controller.render(candidate.screen)
    pygame.display.flip()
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
def live_fingerprint():
    actors_and_plans = encode_snapshot(controller.capture_actor_snapshot(template))
    locations = tuple((location.uuid, location.get_bounding_box(),
                       tuple(actor.uuid for actor in location.current_visitors))
                      for location in graph.locations.values())
    return actors_and_plans, locations

fingerprint = live_fingerprint()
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
assert live_fingerprint() == fingerprint
assert random.getstate() == rng_before
''')
