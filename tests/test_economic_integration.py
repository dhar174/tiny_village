"""P6-04 transactions through real actors and the controller executor."""
from tests import test_active_plan_execution
from tests.test_actor_restore import FIXTURE
from tests.test_graph_initialization import FreshPythonTestCase


class TestEconomicIntegration(FreshPythonTestCase):
    run_world = test_active_plan_execution.TestActivePlanExecution.run_world

    def test_scheduled_shift_credits_inventory_and_never_replays(self):
        self.run_world('''
from actions import WorkAction
from tiny_items import ItemInventory
from tiny_jobs import JobManager
from tiny_economic_simulation import EconomicSimulation
from runtime_recovery import WorldIntegrityError
from unittest import TestCase
jobs = JobManager()
jobs.assign_character_to_job(character, 'Farmer')
node = graph.G.nodes[character]
inventory = ItemInventory()
set_value('inventory', inventory); set_value('energy', 80)
set_value('hunger_level', 20); set_value('wealth_money', 10)

def balance():
    assert node['inventory'] is character.inventory is inventory
    assert node['wealth_money'] == character.wealth_money
    return (node['wealth_money'], node['energy'], node['hunger_level'],
            inventory.count_food_items_total(), node.get('work_shifts_completed', 0),
            node.get('work_wages_credited', 0), node.get('work_goods', {}))

assert balance() == (10, 80, 20, 0, 0, 0, {})
with TestCase().assertRaises(WorldIntegrityError):
    EconomicSimulation(graph).work(character)
assert balance() == (10, 80, 20, 0, 0, 0, {})
work = WorkAction('Farmer', graph_manager=graph)
controller._stage_action_sequence(character, (work,))
controller.update_game_state(1)
first = balance()
assert first == (183.08, 60, 40, 6, 1, 173.08, {'food': 6}), first
credits = controller.game_statistics['actions_executed']
assert not jobs.perform_job(character)['success']
assert not controller._execute_single_action(character, work)
for _ in range(5):
    controller.update_game_state(0)
assert balance() == first and controller.game_statistics['actions_executed'] == credits
controller._stage_action_sequence(character, (work,))
controller.update_game_state(8)
assert balance() == first, 'Delayed delivery of the completed occurrence must not pay again'
assert not controller.economic_simulation.work(character, occurrence=work.occurrence)['success']
controller._stage_action_sequence(character, (WorkAction('Farmer', graph_manager=graph),))
controller.update_game_state(1)
second = balance()
assert second == (356.16, 40, 60, 12, 2, 346.16, {'food': 12}), second
print({'work_before': (10, 80, 20, 0), 'after': first, 'replayed': first, 'later': second})
''')

    def test_trade_conserves_and_rolls_back_both_parties(self):
        self.run_world('''
from actions import TradeAction
from tiny_items import FoodItem, ItemInventory
buyer = Character('Buyer', 30, job='Unemployed', graph_manager=graph,
                  gametime_manager=controller.gametime_manager, memory_mode='basic',
                  personality_traits=character.personality_traits.to_dict())
controller.characters[buyer.uuid] = buyer
food = FoodItem('Produce', '', 3, True, 1, 3, character.action_system, calories=100)
source = ItemInventory(food_items=[food]); destination = ItemInventory()
set_value('inventory', source); set_value('wealth_money', 10)
apply_attribute_change(buyer, graph, 'inventory', lambda _: destination)
apply_attribute_change(buyer, graph, 'wealth_money', lambda _: 20)
def state():
    a,b = (graph.G.nodes[who] for who in (character,buyer))
    assert a['inventory'] is character.inventory is source
    assert b['inventory'] is buyer.inventory is destination
    assert a['wealth_money'] == character.wealth_money and b['wealth_money'] == buyer.wealth_money
    return (a['wealth_money'], b['wealth_money'], source.count_food_items_total(),
            destination.count_food_items_total(), a.get('work_shifts_completed', 0),
            b.get('work_shifts_completed', 0))
def trade(quantity, price):
    return controller._execute_single_action(buyer, TradeAction(character.uuid, food.uuid,
                                             quantity=quantity, unit_price=price, graph_manager=graph))
before = state()
assert not trade(4, 1) and state() == before
assert not trade(2, 20) and state() == before
assert not trade(True, 1) and state() == before
assert not trade(1, float('nan')) and not trade(1, -1) and state() == before
shared = FoodItem('Produce', '', 3, True, 1, 1, character.action_system, calories=100)
source.set_food_items([food, shared]); destination.set_food_items([shared])
aliased = state()
assert not trade(1, 3) and state() == aliased, 'An unselected shared stack is still unsafe'
source.set_food_items([food]); destination.set_food_items([])
huge = FoodItem('Produce', '', 3, True, 1, float(2**54), buyer.action_system, calories=100)
destination.set_food_items([huge])
inexact = state()
assert not trade(1, 3) and state() == inexact, 'The receiving quantity must really increase by one'
destination.set_food_items([])
update = graph.update_node_attribute
def fail_late(actor, attribute, value):
    update(actor, attribute, value)
    if actor is buyer and attribute == 'wealth_money':
        assert graph.G.nodes[character]['wealth_money'] == 16 and food.quantity == 1
        raise RuntimeError('final payment write failed')
with patch.object(graph, 'update_node_attribute', side_effect=fail_late):
    assert not trade(2, 3)
assert state() == before and food.quantity == 3 and source.food_items[0] is food
assert trade(2, 3)
after = state()
assert after == (16,14,1,2,0,0), after
assert destination.food_items[0].uuid != food.uuid
received = destination.food_items[0]
eat = received.get_possible_interactions()[0]
assert eat.food_id == received.uuid
assert controller.game_statistics['actions_executed'] == 1
print({'trade_before': before, 'refused_and_rollback': before, 'trade_after': after})
apply_attribute_change(buyer, graph, 'hunger_level', lambda _: 30)
assert controller._execute_single_action(buyer, eat)
assert destination.count_food_items_total() == 1 and buyer.hunger_level == 20
''')

    def test_shift_output_is_sold_and_the_received_unit_is_eaten(self):
        self.run_world(FIXTURE + '''
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from actions import EatAction, TradeAction, WorkAction
from tiny_economic_simulation import credit_cents
from tiny_items import FoodItem, ItemInventory
from tiny_snapshot import write_snapshot

economy = controller.economic_simulation
economy.jobs.assign_character_to_job(character, 'Farmer')
buyer = Character('Produce Buyer', 30, job='Unemployed', graph_manager=graph,
                  gametime_manager=controller.gametime_manager, memory_mode='basic',
                  personality_traits=character.personality_traits.to_dict())
controller.characters[buyer.uuid] = buyer
template = stage_input(character, buyer)
seller_bag, buyer_bag = ItemInventory(), ItemInventory()
set_value('inventory', seller_bag)
set_value('wealth_money', 10)
set_value('energy', 80)
set_value('hunger_level', 20)
for field, value in (('inventory', buyer_bag), ('wealth_money', 20), ('hunger_level', 65), ('energy', 50)):
    apply_attribute_change(buyer, graph, field, lambda _: value)

def snapshot():
    seller_node, buyer_node = (graph.G.nodes[actor] for actor in (character, buyer))
    assert seller_node['inventory'] is character.inventory is seller_bag
    assert buyer_node['inventory'] is buyer.inventory is buyer_bag
    for actor, node in ((character, seller_node), (buyer, buyer_node)):
        for field in ('wealth_money', 'hunger_level', 'energy'):
            assert node[field] == getattr(actor, field)
    return {'credits_cents': [credit_cents(node['wealth_money']) for node in (seller_node, buyer_node)],
            'stock': [bag.count_food_items_total() for bag in (seller_bag, buyer_bag)],
            'meals_consumed': buyer_node.get('meals_consumed', 0),
            'wages_issued_cents': credit_cents(seller_node.get('work_wages_credited', 0)),
            'shifts': seller_node.get('work_shifts_completed', 0),
            'goods_produced': seller_node.get('work_goods', {}),
            'buyer_needs': [buyer_node['hunger_level'], buyer_node['energy']]}

before = snapshot()
assert before['stock'] == [0, 0] and economy.item_availability() == {}
assert not any(isinstance(a, TradeAction) for a in economy.decision_view(buyer).offers)
assert controller._execute_single_action(character, WorkAction('Farmer', graph_manager=graph))
produced, = seller_bag.get_all_items()
assert isinstance(produced, FoodItem) and produced.get_name() == 'Farm Produce'
after_work = snapshot()
assert after_work['stock'] == [6, 0] and after_work['goods_produced'] == {'food': 6}
assert after_work['shifts'] == 1 and after_work['wages_issued_cents'] == 17308
assert sum(after_work['credits_cents']) - sum(before['credits_cents']) == after_work['wages_issued_cents']

sale, = [a for a in economy.decision_view(buyer).offers if isinstance(a, TradeAction)]
assert (sale.target, sale.item_key, sale.quantity, sale.unit_price) == (character.uuid, produced.uuid, 1, 3)
assert controller._execute_single_action(buyer, sale)
received, = buyer_bag.get_all_items()
assert received.uuid != produced.uuid  # The transfer splits the original stack into a buyer-owned stack.
assert isinstance(received, FoodItem) and received.get_name() == produced.get_name()
assert received.get_calories() == produced.get_calories() == 200
assert seller_bag.get_all_items() == [produced]
after_sale = snapshot()
assert after_sale['stock'] == [5, 1] and economy.item_availability() == {'Farm Produce': 6}
assert after_sale['credits_cents'] == [after_work['credits_cents'][0] + 300,
                                      after_work['credits_cents'][1] - 300]

with TemporaryDirectory() as directory:
    path = Path(directory) / 'staffed-shift.json'
    write_snapshot(path, controller.capture_actor_snapshot(template))
    saved = decode_snapshot(path.read_bytes())
candidate = GameplayController.from_actor_snapshot(saved, time_manager=restored_clock(), config=config)
try:
    rebuilt_graph = candidate.graph_manager
    rebuilt_seller, rebuilt_buyer = (rebuilt_graph.resolve_node(actor.uuid, 'character')
                                     for actor in (character, buyer))
    rebuilt_economy = candidate.economic_simulation
    assert candidate.paused and rebuilt_economy.village_terms is None
    assert rebuilt_economy.item_availability() == {'Farm Produce': 6}
    for rebuilt, live, balance in zip((rebuilt_seller, rebuilt_buyer), (character, buyer),
                                      after_sale['credits_cents']):
        assert [(item.uuid, item.quantity) for item in rebuilt.inventory.get_all_items()] == [
            (item.uuid, item.quantity) for item in live.inventory.get_all_items()]
        assert credit_cents(rebuilt.wealth_money) == balance
    assert rebuilt_economy.jobs.career_checkpoint(rebuilt_seller) == economy.jobs.career_checkpoint(character)
    assert rebuilt_seller.work_goods == after_work['goods_produced']
    assert rebuilt_seller.work_shifts_completed == 1
    assert credit_cents(rebuilt_seller.work_wages_credited) == after_work['wages_issued_cents']
    candidate.paused = False
    assert not candidate._execute_single_action(
        rebuilt_seller, WorkAction('Farmer', occurrence=0, graph_manager=rebuilt_graph))
    assert rebuilt_economy.item_availability() == {'Farm Produce': 6}
    assert credit_cents(rebuilt_seller.wealth_money) == after_sale['credits_cents'][0]
    new_sale, = [action for action in rebuilt_economy.decision_view(rebuilt_buyer).offers
                 if isinstance(action, TradeAction)]
    assert new_sale.item_key == produced.uuid and new_sale.purchase_slot is None
    saved_meal, = [action for action in rebuilt_economy.decision_view(rebuilt_buyer).offers
                   if isinstance(action, EatAction)]
    assert saved_meal.food_id == received.uuid and candidate._execute_single_action(rebuilt_buyer, saved_meal)
    assert rebuilt_buyer.meals_consumed == 1 and not rebuilt_buyer.inventory.get_all_items()
    assert rebuilt_economy.item_availability() == {'Farm Produce': 5}
    assert candidate._execute_single_action(rebuilt_buyer, new_sale)
    def restored_sale_state():
        return [(credit_cents(resident.wealth_money), resident.inventory.count_food_items_total())
                for resident in (rebuilt_seller, rebuilt_buyer)]

    settled_sale = restored_sale_state()
    assert settled_sale == [(after_sale['credits_cents'][0] + 300, 4), (after_sale['credits_cents'][1] - 300, 1)]
    for quantity, price in ((5, 3), (1, 1000)):
        unavailable = TradeAction(rebuilt_seller.uuid, produced.uuid, rebuilt_buyer.uuid,
                                  quantity=quantity, unit_price=price, graph_manager=rebuilt_graph)
        assert not candidate._execute_single_action(rebuilt_buyer, unavailable)
        assert restored_sale_state() == settled_sale

    rebuilt_economy.jobs.assign_character_to_job(rebuilt_buyer, 'Teacher')
    assert candidate._execute_single_action(rebuilt_buyer, WorkAction('Teacher', graph_manager=rebuilt_graph))
    assert rebuilt_buyer.work_services == {'education': 4}
    recaptured = candidate.capture_actor_snapshot(saved)
    second = GameplayController.from_actor_snapshot(recaptured, time_manager=restored_clock(), config=config)
    try:
        teacher = second.graph_manager.resolve_node(buyer.uuid, 'character')
        assert teacher.work_services == second.graph_manager.G.nodes[teacher]['work_services'] == {'education': 4}
    finally:
        second.close()
finally:
    candidate.close()

meal, = [a for a in economy.decision_view(buyer).offers if isinstance(a, EatAction)]
assert meal.food_id == received.uuid
assert controller._execute_single_action(buyer, meal)
after_eating = snapshot()
assert after_eating['stock'] == [5, 0] and economy.item_availability() == {'Farm Produce': 5}
assert after_eating['buyer_needs'] == [45, 51] and after_eating['meals_consumed'] == 1
assert after_eating['credits_cents'] == after_sale['credits_cents']
for state in (after_sale, after_eating):
    assert sum(state['stock']) + state['meals_consumed'] == 6
    for field in ('wages_issued_cents', 'shifts', 'goods_produced'):
        assert state[field] == after_work[field]
print(json.dumps({'before': before, 'after_work': after_work, 'after_sale': after_sale,
                  'after_eating': after_eating, 'produced_stack': str(produced.uuid),
                  'sold_from_stack': str(sale.item_key), 'received_stack': str(received.uuid),
                  'eaten_from_stack': str(meal.food_id)}, sort_keys=True))
''')

    def test_work_event_notification_and_farm_pool_do_not_duplicate_production(self):
        self.run_world('''
from datetime import datetime
from actions import WorkAction
from tiny_event_handler import Event
from tiny_items import ItemInventory
from tiny_jobs import JobManager
jobs = JobManager()
jobs.assign_character_to_job(character, 'Farmer')
set_value('inventory', ItemInventory()); set_value('wealth_money', 10)
set_value('energy', 80); set_value('hunger_level', 20)
farm = controller.building_manager
farm.register_building('farm-1', 'farm')
assert controller._execute_single_action(character, WorkAction(graph_manager=graph))
node = graph.G.nodes[character]
due = datetime(2026, 1, 1, 12)
notice = Event('Work Complete', due, 'work', 7, 5, participants=[character])
controller.event_handler.add_event(notice)
with patch.object(controller.event_handler, '_now', return_value=due):
    controller.update_game_state(25)
    controller.update_game_state(0)
assert notice.trigger_count == 1
assert node['work_shifts_completed'] == 1 and node['wealth_money'] == 183.08
assert not farm.process_production('farm-1', 'farm', controller.economic_simulation.elapsed)
assert farm.get_building_resources('farm-1')['food'] == 100
assert controller.economic_simulation.item_availability() == {'Farm Produce': 6}
''')

    def test_updates_inside_meal_cadence_do_not_spend_food_again(self):
        self.run_world('''
from tiny_items import FoodItem, ItemInventory
stack = FoodItem('Farm Produce', '', 3, True, 1, 3, character.action_system, calories=100)
set_value('inventory', ItemInventory(food_items=[stack]))
set_value('hunger_level', 95); set_value('energy', 50)
node = graph.G.nodes[character]
controller._stage_action_sequence(character, (Action('Wait', [], [], graph_manager=graph),))
controller.update_game_state(0)
first = (stack.quantity, node['hunger_level'], node['energy'], node.get('meals_consumed', 0))
assert first == (2, 85, 51, 1), first
for dt in (0, .25, .25, 0):
    controller.update_game_state(dt)
assert (stack.quantity, node['hunger_level'], node['energy'], node['meals_consumed']) == first
controller.update_game_state(.5)
second = (stack.quantity, node['hunger_level'], node['energy'], node['meals_consumed'])
assert second == (1, 75, 52, 2), second
print({'meal_before': (3,95,50,0), 'meal_first': first, 'same_slot': first, 'meal_next': second})
''')

    def test_legacy_building_and_character_economic_shortcuts_are_not_live(self):
        self.run_world('''
from tiny_building_manager import BuildingManager
from tiny_items import ItemInventory
set_value('inventory', ItemInventory()); set_value('wealth_money', 10)
set_value('energy', 80); set_value('hunger_level', 80)
node = graph.G.nodes[character]
market = controller.building_manager
standalone = BuildingManager()
assert not market.get_available_services('market', character)
assert not market.get_building_info('market', 'market')['available_services']
for manager in (market, standalone):
    for place, service in (('market', 'sell_goods'), ('tavern', 'buy_meal'), ('farm', 'buy_food')):
        assert not manager.provide_service(place, place, service, character)[0]
    assert not manager.service_history and not manager.building_resources
disabled = {'Gather', 'Trade', 'Build', 'Give Item', 'Receive Item'}
assert not (disabled & {action.name for action in character.get_possible_interactions()})
for action in character.character_actions:
    if action.name in disabled:
        assert not controller._execute_single_action(character, action), action.name
        assert not action.execute_atomic_for_actor(character, graph), action.name
assert node['wealth_money'] == 10 and node['energy'] == 80 and node['hunger_level'] == 80
assert node['inventory'].get_all_items() == [] and not node.get('meals_consumed')
''')

    def test_stock_restore_integrity_fault_halts_the_tick(self):
        self.run_world('''
from actions import TradeAction
from tiny_items import FoodItem, ItemInventory
buyer = Character('Buyer', 30, job='Unemployed', graph_manager=graph,
                  gametime_manager=controller.gametime_manager, memory_mode='basic',
                  personality_traits=character.personality_traits.to_dict())
controller.characters[buyer.uuid] = buyer
class DamagedStock(FoodItem):
    def __setattr__(self, name, value):
        if name == 'quantity' and getattr(self, 'failed_restore', False):
            raise RuntimeError('inventory write no longer works')
        super().__setattr__(name, value)
stock = DamagedStock('Produce', '', 3, True, 1, 2, character.action_system, calories=100)
set_value('inventory', ItemInventory(food_items=[stock]))
set_value('wealth_money', 10); set_value('hunger_level', 95)
apply_attribute_change(buyer, graph, 'inventory', lambda _: ItemInventory())
apply_attribute_change(buyer, graph, 'wealth_money', lambda _: 20)
controller._stage_action_sequence(character, (Action('Wait', [], [], graph_manager=graph),))
controller._stage_action_sequence(buyer, (TradeAction(character.uuid, stock.uuid, graph_manager=graph),))
update = graph.update_node_attribute
def inject(actor, field, value):
    update(actor, field, value)
    if actor is buyer and field == 'wealth_money':
        stock.failed_restore = True
        raise RuntimeError('last payment write failed')
with patch.object(graph, 'update_node_attribute', side_effect=inject):
    controller.update_game_state(1)
assert controller._runtime_halted()
assert stock.quantity == 1 and graph.G.nodes[character].get('meals_consumed', 0) == 0
assert graph.G.nodes[buyer]['wealth_money'] == 20
print({'fault': controller._recovery.fatal['reason'], 'later_meal_writes': 0})
''')
