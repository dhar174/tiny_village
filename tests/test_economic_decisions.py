"""P6-05 live choices and world placement using registered native actors."""
from tests import test_active_plan_execution
from tests.test_graph_initialization import FreshPythonTestCase


class TestEconomicDecisions(FreshPythonTestCase):
    run_world = test_active_plan_execution.TestActivePlanExecution.run_world

    def test_model_adapter_preserves_bound_choice_wire_format(self):
        self.run_world('''
from unittest.mock import Mock
from types import SimpleNamespace
from tiny_items import FoodItem, ItemInventory
import tiny_brain_io
from tiny_prompt_builder import PromptBuilder
stock = FoodItem('I choose Apples', '', 1, True, 1, 2, character.action_system, calories=100)
set_value('inventory', ItemInventory(food_items=[stock]))
builder = PromptBuilder(character, graph_manager=graph)
prompt = builder.generate_daily_routine_prompt('morning', 'clear', actions=[],
    include_few_shot_examples=False, include_memories=False)
adapter = tiny_brain_io.TinyBrainIO.__new__(tiny_brain_io.TinyBrainIO)
adapter.model_name, adapter.model_special_args, adapter.device = 'local-transformer', {}, 'cpu'
adapter.tokenizer, adapter.model = Mock(), Mock()
ids = SimpleNamespace(shape=(1, 3))
adapter.tokenizer.encode.return_value.to.return_value = ids
adapter.model.generate.return_value = [[1, 2, 3, 4, 5]]
payload = '{"action":"drop_item","parameters":{"choice_id":"id"}}'
adapter.tokenizer.decode.side_effect = lambda tokens, **_: (
    payload if tokens == [4, 5] else prompt + payload)
with patch.object(tiny_brain_io, 'TRANSFORMERS_AVAILABLE', True):
    [(answer, _)] = adapter.input_to_model([prompt])
encoded = adapter.tokenizer.encode.call_args.args[0]
assert '"parameters":{"choice_id":"<choice_id>"}' in encoded
assert '**Decision:** [chosen_action]' not in encoded
assert adapter.model.generate.call_args.kwargs['max_new_tokens'] >= 128
assert answer == payload
''')

    def test_spawned_actor_can_drop_and_graph_movement_invalidates_offer(self):
        self.run_world('''
from actions import DropItemAction
from tiny_locations import Location
node = graph.G.nodes[character]
home = graph.get_location(character.location.uuid)
assert home is character.location, 'controller must register the spawn location'
assert node['coordinates_location'] == tuple(character.position)
offer = next(a for a in strategy.get_daily_actions(character) if isinstance(a, DropItemAction))
x, y = node['coordinates_location']
square = Location('Test square', x+10, y+10, 4, 4, character.action_system)
graph.add_location_node(square)
graph.update_location(character, (x+11, y+11))
assert node['coordinates_location'] == character.coordinates_location == (x+11, y+11)
assert not controller._execute_single_action(character, offer)
fresh = next(a for a in strategy.get_daily_actions(character) if isinstance(a, DropItemAction))
assert controller._execute_single_action(character, fresh)
dropped, = graph.objects.values()
assert graph.get_item(dropped.uuid) is graph.get_item(dropped.name) is dropped
assert graph.node_type_resolver(graph.G.nodes[dropped]) is dropped
assert graph.G[square][dropped]['location_item']['item_at_location']
''')

    def test_live_meals_recheck_ownership_and_exact_stock_unit(self):
        self.run_world('''
from actions import EatAction
from tiny_items import FoodItem, ItemInventory
peer = Character('Shared owner', 30, graph_manager=graph, memory_mode='basic',
                 gametime_manager=controller.gametime_manager,
                 personality_traits=character.personality_traits.to_dict())
food = FoodItem('Pear', '', 2, True, 1, 2, character.action_system, calories=100)
set_value('inventory', ItemInventory(food_items=[food]))
set_value('hunger_level', 80)
offer = next(a for a in strategy.get_daily_actions(character) if isinstance(a, EatAction))
apply_attribute_change(peer, graph, 'inventory', lambda _: ItemInventory(food_items=[food]))
assert not controller._execute_single_action(character, offer)
assert controller.economic_simulation.due_meal(character) is None
assert not any(isinstance(a, EatAction) for a in strategy._get_planning_actions(character))
apply_attribute_change(peer, graph, 'inventory', lambda _: ItemInventory())
food.set_quantity(float(2**54))
assert not any(isinstance(a, EatAction) for a in strategy.get_daily_actions(character))
assert not controller._execute_single_action(character, EatAction.for_item(food, graph_manager=graph))
assert food.quantity == float(2**54) and character.hunger_level == 80
''')

    def test_third_actor_sharing_empty_bag_blocks_trade_and_production(self):
        self.run_world('''
from actions import TradeAction, WorkAction
from tiny_items import FoodItem, ItemInventory
from tiny_jobs import JobManager
def actor(name):
    return Character(name, 30, graph_manager=graph, memory_mode='basic',
                     gametime_manager=controller.gametime_manager,
                     personality_traits=character.personality_traits.to_dict())
seller, peer = actor('Seller'), actor('Bag peer')
stock = FoodItem('Pear', '', 2, True, 1, 2, seller.action_system, calories=100)
bag = ItemInventory()
set_value('inventory', bag); set_value('wealth_money', 20); set_value('energy', 80)
apply_attribute_change(peer, graph, 'inventory', lambda _: bag)
apply_attribute_change(seller, graph, 'inventory', lambda _: ItemInventory(food_items=[stock]))
JobManager().assign_character_to_job(character, 'Farmer')
assert not any(isinstance(a, (TradeAction, WorkAction)) for a in strategy.get_daily_actions(character))
assert not controller._execute_single_action(character, TradeAction(seller.uuid, stock.uuid, graph_manager=graph))
assert not controller._execute_single_action(character, WorkAction(graph_manager=graph))
assert not bag.get_all_items() and stock.quantity == 2 and character.wealth_money == 20
''')

    def test_work_offer_refuses_an_inexact_output_credit(self):
        self.run_world('''
from actions import WorkAction
from tiny_items import FoodItem, ItemInventory
from tiny_jobs import JobManager
stock = FoodItem('Farm Produce', 'Produced by a settled shift', 3, True, 1,
                 float(2**56), character.action_system, calories=200, cooked=False)
set_value('inventory', ItemInventory(food_items=[stock]))
set_value('wealth_money', 20); set_value('energy', 80); set_value('hunger_level', 20)
JobManager().assign_character_to_job(character, 'Farmer')
assert not any(isinstance(a, WorkAction) for a in strategy.get_daily_actions(character))
assert not controller._execute_single_action(character, WorkAction(graph_manager=graph))
assert stock.quantity == float(2**56) and character.wealth_money == 20 and character.energy == 80
''')

    def test_choices_share_authoritative_stock_and_exact_prompt_bindings(self):
        self.run_world('''
import json
from actions import EatAction, NoOpAction, TradeAction
from tiny_items import FoodItem, ItemInventory
from tiny_locations import Location
from tiny_output_interpreter import OutputInterpreter
from tiny_prompt_builder import ContextManager, PromptBuilder
seller = Character('Seller', 30, graph_manager=graph, memory_mode='basic',
                   gametime_manager=controller.gametime_manager,
                   personality_traits=character.personality_traits.to_dict())
controller.characters[seller.uuid] = seller
graph.add_location_node(Location('Square', 0, 0, 5, 5, character.action_system))
affordable = FoodItem('Apple', '', 3, True, 1, 2, seller.action_system, calories=100)
expensive = FoodItem('Apple', '', 12, True, 1, 5, seller.action_system, calories=200)
owned = FoodItem('Owned pear', '', 1, True, 1, 1, character.action_system, calories=100)
apply_attribute_change(seller, graph, 'inventory', lambda _: ItemInventory(food_items=[affordable, expensive]))
set_value('inventory', ItemInventory(food_items=[owned]))
set_value('wealth_money', 5); set_value('hunger_level', 80); set_value('energy', 65)
character.inventory = ItemInventory()
character.wealth_money = 100
snapshot = ContextManager(character).gather_character_context()
view = snapshot['inventory']
assert snapshot['current_state']['wealth_money'] == 5 and view['counts_by_type'] == {'food': 1}, snapshot
assert view['owned_food_units'] == 1 and view['items'][0]['stack_id'] == str(owned.uuid), view
offers = strategy.get_daily_actions(character)
buy, = [action for action in offers if isinstance(action, TradeAction)]
eat, = [action for action in offers if isinstance(action, EatAction)]
assert buy.item_key == affordable.uuid and buy.unit_price == 3
assert eat.food_id == owned.uuid
assert {a.choice_id for a in offers if hasattr(a, 'choice_id')} == {row['choice_id'] for row in view['choices']}
pb = PromptBuilder(character, graph_manager=graph)
prompt = pb.generate_decision_prompt('morning', 'clear', [], include_few_shot_examples=False,
                                     include_memory_integration=False)
routine = pb.generate_daily_routine_prompt('morning', 'clear', include_few_shot_examples=False,
                                           include_memories=False)
assert buy.choice_id in prompt and buy.choice_id in routine and str(expensive.uuid) not in prompt
interpreter = OutputInterpreter()
def choose(action, **params):
    return interpreter.interpret_response(json.dumps({'action': action, 'parameters': params}), character, offers)[0]
assert choose('buy_food', choice_id=buy.choice_id) is buy
for bad in (choose('buy_food'), choose('eat_food', choice_id=buy.choice_id),
            choose('buy_food', choice_id=buy.choice_id, quantity=9),
            choose('trade_goods', choice_id='not-offered')):
    assert isinstance(bad, NoOpAction)
affordable.set_value(4)
assert isinstance(choose('buy_food', choice_id=buy.choice_id), NoOpAction)
assert not controller._execute_single_action(character, buy)
assert graph.G.nodes[character]['wealth_money'] == 5 and affordable.quantity == 2
affordable.set_value(3)
from unittest.mock import Mock
import tiny_strategy_manager
provider = Mock(spec_set=['input_to_model'])
provider.input_to_model.return_value = [json.dumps({'action': 'buy_food',
                                                     'parameters': {'choice_id': buy.choice_id}})]
strategy.use_llm = True
strategy.brain_io, strategy.output_interpreter = provider, interpreter
with patch.object(tiny_strategy_manager, 'PromptBuilder', PromptBuilder):
    selection, = strategy.decide_action_with_llm(character)
assert isinstance(selection, TradeAction) and selection.choice_id == buy.choice_id
assert buy.choice_id in provider.input_to_model.call_args.args[0][0]
assert controller._execute_single_action(character, selection)
assert character.wealth_money == 2 and seller.wealth_money == 13 and affordable.quantity == 1
assert not any(isinstance(action, TradeAction) for action in strategy.get_daily_actions(character))
assert controller._execute_single_action(character, eat)
assert not any(isinstance(action, EatAction) for action in strategy.get_daily_actions(character))
graph.G.nodes[character].pop('inventory')
character.inventory = ItemInventory(food_items=[owned])
assert ContextManager(character).gather_character_context()['inventory']['items'] == []
''')

    def test_drop_places_partial_and_full_stacks_without_name_collision(self):
        self.run_world('''
from actions import DropItemAction
from tiny_items import FoodItem, ItemInventory
from tiny_locations import Location
room = Location('Square', 1, 1, 8, 8, character.action_system)
graph.add_location_node(room)
node = graph.G.nodes[character]
node['coordinates_location'] = (2, 3)
stock = FoodItem('Apple', '', 3, True, 1, 3, character.action_system, calories=100)
set_value('inventory', ItemInventory(food_items=[stock]))
set_value('wealth_money', 5); set_value('hunger_level', 45)
original = graph.world_state.add_object_node
def late_fail(*args, **kwargs):
    original(*args, **kwargs)
    raise RuntimeError('injected failure after registration')
def run(quantity):
    return controller._execute_single_action(character,
        DropItemAction(stock.uuid, quantity=quantity, graph_manager=graph))
with patch.object(graph.world_state, 'add_object_node', side_effect=late_fail):
    assert not run(1)
assert stock.quantity == 3 and graph.objects == {}
node['equipped_tool_id'] = stock.uuid
assert not run(1)
node.pop('equipped_tool_id')
assert not run(True) and not run(0) and not run(4)
assert run(1) and stock.quantity == 2
assert run(2) and not character.inventory.food_items
ground = list(graph.objects.values())
assert len(ground) == 2 and len({item.uuid for item in ground}) == 2
assert all(item.uuid != stock.uuid and item.get_name() == 'Apple' and item.get_calories() == 100
           and item.coordinates_location == (2, 3) and graph.resolve_node(item.uuid, 'object') is item
           and graph.G[room][item]['location_item']['item_at_location'] for item in ground)
assert sorted(item.quantity for item in ground) == [1, 2]
assert graph.get_item('Apple') is None, 'ambiguous display names must not select a world item'
assert all(graph.get_item(item.uuid) is item for item in ground)
assert node['wealth_money'] == 5 and node['hunger_level'] == 45
''')

    def test_unrestorable_drop_halts_before_automatic_meal(self):
        self.run_world('''
from actions import DropItemAction
from tiny_items import FoodItem, ItemInventory
from tiny_locations import Location
room = Location('Square', 0, 0, 5, 5, character.action_system)
graph.add_location_node(room)
stock = FoodItem('Apple', '', 3, True, 1, 3, character.action_system, calories=100)
set_value('inventory', ItemInventory(food_items=[stock]))
set_value('hunger_level', 90); set_value('energy', 65)
node = graph.G.nodes[character]
node['coordinates_location'] = (1, 1)
controller._stage_action_sequence(character, (DropItemAction(stock.uuid, graph_manager=graph),))
def fail_edge(*args, **kwargs):
    raise RuntimeError('injected placement failure')
def fail_removal(*args, **kwargs):
    raise RuntimeError('injected registration restore failure')
with patch.object(graph, 'add_location_item_edge', side_effect=fail_edge), (
    patch.object(graph.world_state, 'remove_node', side_effect=fail_removal)
):
    controller.update_game_state(1)
assert controller._runtime_halted() and stock.quantity == 3
assert node.get('meals_consumed', 0) == 0 and node['hunger_level'] == 90
''')

    def test_stale_materialized_choices_cannot_spend_or_drop_against_new_state(self):
        self.run_world('''
from actions import DropItemAction, EatAction
from tiny_items import FoodItem, ItemInventory
from tiny_locations import Location
import json
from tiny_output_interpreter import OutputInterpreter
graph.add_location_node(Location('Square', 0, 0, 5, 5, character.action_system))
stock = FoodItem('Apple', '', 3, True, 1, 3, character.action_system, calories=100)
inventory = ItemInventory(food_items=[stock])
set_value('inventory', inventory); set_value('hunger_level', 60); set_value('energy', 70)
node = graph.G.nodes[character]
node['coordinates_location'] = (1, 1)
offers = strategy.get_daily_actions(character)
eat, = [action for action in offers if isinstance(action, EatAction)]
drop, = [action for action in offers if isinstance(action, DropItemAction)]
interpreter = OutputInterpreter()
response = json.dumps({'action': 'drop_item', 'parameters': {'choice_id': drop.choice_id}})
selected, = interpreter.interpret_response(response, character, offers)
assert selected is drop
node['coordinates_location'] = (2, 1)
assert not controller._execute_single_action(character, drop)
node.pop('inventory')
assert not controller._execute_single_action(character, eat)
node['inventory'] = inventory
controller._stage_action_sequence(character, (Action('Wait', [], [], graph_manager=graph),))
controller.update_game_state(1)
assert not controller._execute_single_action(character, eat)
assert stock.quantity == 3 and graph.objects == {} and node['hunger_level'] == 60
''')

    def test_duplicate_or_shared_stack_is_not_an_owned_drop_choice(self):
        self.run_world('''
from actions import DropItemAction, EatAction, TradeAction
from copy import copy
from tiny_items import FoodItem, ItemInventory
from tiny_locations import Location
from tiny_prompt_builder import ContextManager
graph.add_location_node(Location('Square', 0, 0, 5, 5, character.action_system))
stock = FoodItem('Apple', '', 3, True, 1, 3, character.action_system, calories=100)
same_id = copy(stock)
inventory = ItemInventory(food_items=[stock, same_id])
set_value('inventory', inventory)
graph.G.nodes[character]['coordinates_location'] = (1, 1)
assert not any(isinstance(action, DropItemAction) for action in strategy.get_daily_actions(character))
assert ContextManager(character).gather_character_context()['inventory']['owned_food_units'] == 0
inventory.set_food_items([stock])
assert any(isinstance(action, DropItemAction) for action in strategy.get_daily_actions(character))
other = Character('Other owner', 30, graph_manager=graph, memory_mode='basic',
                  gametime_manager=controller.gametime_manager,
                  personality_traits=character.personality_traits.to_dict())
pear = FoodItem('Pear', '', 2, True, 1, 2, other.action_system, calories=100)
apply_attribute_change(other, graph, 'inventory', lambda _: ItemInventory(food_items=[stock, pear]))
for actor, food_units, stacks in ((character, 0, []), (other, 2, [str(pear.uuid)])):
    context = ContextManager(actor).gather_character_context()['inventory']
    assert context['owned_food_units'] == food_units and context['total_units'] == food_units
    assert context['counts_by_type'] == ({'food': 2} if stacks else {})
    assert [row['stack_id'] for row in context['items']] == stacks
    assert not context['choices']
    assert not any(isinstance(action, (DropItemAction, EatAction, TradeAction))
                   for action in strategy.get_daily_actions(actor))
assert controller.economic_simulation.item_availability() == {'Pear': 2}
assert not controller._execute_single_action(character, DropItemAction(stock.uuid, graph_manager=graph))
assert stock.quantity == 3 and not graph.objects
''')

    def test_ground_stock_cannot_be_offered_traded_or_eaten_from_an_aliased_bag(self):
        self.run_world('''
from actions import EatAction, TradeAction
from tiny_items import FoodItem, ItemInventory
from tiny_locations import Location
from tiny_prompt_builder import ContextManager
buyer = Character('Buyer', 30, graph_manager=graph, memory_mode='basic',
                  gametime_manager=controller.gametime_manager,
                  personality_traits=character.personality_traits.to_dict())
controller.characters[buyer.uuid] = buyer
room = Location('Ground test square', 150, 150, 5, 5, character.action_system)
graph.add_location_node(room)
stock = FoodItem('Apple', '', 3, True, 1, 3, character.action_system, calories=100)
bag = ItemInventory(food_items=[stock])
set_value('inventory', bag); set_value('wealth_money', 7)
set_value('hunger_level', 90); set_value('energy', 65)
apply_attribute_change(buyer, graph, 'inventory', lambda _: ItemInventory())
apply_attribute_change(buyer, graph, 'wealth_money', lambda _: 20)
graph.add_object_node(stock, registry_key=stock.uuid)
graph.add_location_item_edge(room, stock, 1, 1)
assert not graph.G[room][stock]['location_item']['item_at_location']

# Mere world registration and an inactive relationship do not imply ground placement.
trade, = [a for a in strategy.get_daily_actions(buyer) if isinstance(a, TradeAction)]
eat, = [a for a in strategy.get_daily_actions(character) if isinstance(a, EatAction)]
stock.coordinates_location = (151, 151)
graph.add_location_item_edge(room, stock, 1, 1)
edge = graph.G[room][stock]['location_item']
assert edge['item_at_location']
assert not any(isinstance(a, TradeAction) for a in strategy.get_daily_actions(buyer))
assert not any(isinstance(a, EatAction) for a in strategy.get_daily_actions(character))
assert controller.economic_simulation.due_meal(character) is None
assert ContextManager(character).gather_character_context()['inventory']['owned_food_units'] == 0
assert controller.economic_simulation.item_availability() == {}

# Both already-advertised choices and direct execution must recheck live ownership.
assert not controller._execute_single_action(buyer, trade)
assert not controller._execute_single_action(character, eat)
assert not controller._execute_single_action(buyer, TradeAction(character.uuid, stock.uuid, graph_manager=graph))
assert not controller._execute_single_action(character, EatAction.for_item(stock, graph_manager=graph))
node = graph.G.nodes[character]
assert graph.get_item(stock.uuid) is stock and graph.G[room][stock]['location_item'] is edge
assert stock.quantity == 3 and bag.get_food_items() == [stock] and not buyer.inventory.get_all_items()
assert node['wealth_money'] == character.wealth_money == 7
assert graph.G.nodes[buyer]['wealth_money'] == buyer.wealth_money == 20
assert node['hunger_level'] == character.hunger_level == 90
assert node['energy'] == character.energy == 65 and node.get('meals_consumed', 0) == 0
''')

    def test_work_offer_requires_settleable_authoritative_state(self):
        self.run_world('''
from actions import WorkAction
from tiny_items import ItemInventory
from tiny_jobs import JobManager
JobManager().assign_character_to_job(character, 'Farmer')
set_value('energy', 80)
set_value('wealth_money', 20)
set_value('inventory', ItemInventory())
node = graph.G.nodes[character]
assert any(isinstance(action, WorkAction) for action in strategy.get_daily_actions(character))
native = node.pop('inventory')
assert not any(isinstance(action, WorkAction) for action in strategy.get_daily_actions(character)), 'a goods shift needs native stock'
node['inventory'] = native
node['wealth_money'] = 20.001
assert not any(isinstance(action, WorkAction) for action in strategy.get_daily_actions(character)), 'an inexact balance cannot settle'
''')

    def test_three_actor_stock_alias_cannot_be_offered_or_traded(self):
        self.run_world('''
from actions import TradeAction
from tiny_items import FoodItem, ItemInventory
set_value('inventory', ItemInventory())
set_value('wealth_money', 20)
def register(name):
    peer = Character(name, 30, graph_manager=graph, memory_mode='basic',
                     gametime_manager=controller.gametime_manager,
                     personality_traits=character.personality_traits.to_dict())
    controller.characters[peer.uuid] = peer
    return peer
seller, other = register('Seller'), register('Third actor')
shared = FoodItem('Apple', '', 3, True, 1, 3, seller.action_system, calories=100)
for peer in (seller, other):
    apply_attribute_change(peer, graph, 'inventory', lambda _: ItemInventory(food_items=[shared]))
assert not any(isinstance(action, TradeAction) for action in strategy.get_daily_actions(character)), 'seller stock is aliased'
assert not controller._execute_single_action(character, TradeAction(seller.uuid, shared.uuid, graph_manager=graph))
assert shared.quantity == 3 and graph.G.nodes[character]['wealth_money'] == 20
''')

    def test_choice_revalidation_integrity_fault_halts_without_fallback(self):
        self.run_world('''
import json
from unittest.mock import Mock
from actions import TradeAction
from tiny_items import FoodItem, ItemInventory
from tiny_prompt_builder import PromptBuilder
from tiny_output_interpreter import OutputInterpreter
import tiny_strategy_manager
seller = Character('Seller outside roster', 30, graph_manager=graph, memory_mode='basic',
                   gametime_manager=controller.gametime_manager,
                   personality_traits=character.personality_traits.to_dict())
stock = FoodItem('Apple', '', 3, True, 1, 3, seller.action_system, calories=100)
apply_attribute_change(seller, graph, 'inventory', lambda _: ItemInventory(food_items=[stock]))
set_value('inventory', ItemInventory())
set_value('wealth_money', 20)
set_value('energy', 45)
set_value('hunger_level', 30)
trade, = [action for action in strategy.get_daily_actions(character) if isinstance(action, TradeAction)]
def reply(*args):
    seller.graph_manager = None
    return [json.dumps({'action': 'buy_food', 'parameters': {'choice_id': trade.choice_id}})]
provider = Mock(spec_set=['input_to_model'])
provider.input_to_model.side_effect = reply
strategy.brain_io = provider
strategy.output_interpreter = OutputInterpreter(graph_manager=graph)
strategy.use_llm = character.use_llm_decisions = True
# This case tests real offer revalidation and the actor-update fault lane.
# Keep unrelated scheduled events and optional prompt formatting out of it.
with (
    patch.object(tiny_strategy_manager, 'PromptBuilder', PromptBuilder),
    patch.object(PromptBuilder, 'generate_decision_prompt', return_value='Choose the listed trade'),
    patch.object(controller, '_process_events_and_drive_strategy', return_value=None),
):
    controller.update_game_state(controller._action_interval)
assert provider.input_to_model.call_count == 1, (controller._runtime_halted(),
                                                  controller.get_plan_execution_state(character))
assert controller._runtime_halted(), 'integrity fault was treated as fallback'
assert graph.G.nodes[character]['wealth_money'] == 20 and stock.quantity == 3
assert not controller.action_resolver.execution_history
''')
