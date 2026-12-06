from tests import test_goap_graph_contracts
from tests.test_graph_initialization import FreshPythonTestCase


SETUP = '''
from actions import ActionSystem, EatAction, invoke_action
from tiny_items import ClothingItem, FoodItem, ItemInventory, ItemObject, ResourceItem, ToolItem
system = ActionSystem(graph_manager=graph)
node = graph.G.nodes[character]

def food(quantity=1, calories=20):
    return FoodItem('Bread', '', 1, True, 1, quantity, system, calories=calories)

def own(**items):
    inventory = ItemInventory(**items)
    character.inventory = node['inventory'] = inventory
    return inventory

character.set_hunger_level(14)
character._mutate_scalar('energy', lambda _: 20)
'''


class TestItemInteractions(FreshPythonTestCase):
    def world(self, code):
        test_goap_graph_contracts.TestSupportedPlannerPrimitives.run_world(self, SETUP + code)

    def test_eat_debits_one_owned_stack_and_keeps_registered_identity(self):
        self.world('''
first, selected = food(), food(calories=50)
inventory = own(food_items=[first, selected])
graph.add_object_node(selected)
action = selected.get_possible_interactions()[0]
assert invoke_action(action, character, graph)
assert inventory is character.inventory is node['inventory']
assert inventory.food_items == [first] and first.quantity == 1 and selected.quantity == 0
assert graph.get_node_entity(graph.resolve_node(selected.uuid, 'object')) is selected
assert character.hunger_level == node['hunger_level'] == 9
assert character.energy == node['energy'] == 21
assert not invoke_action(action, character, graph)
assert character.hunger_level == 9 and character.energy == 21
print({'selected_food_units': [1, selected.quantity], 'hunger': [14, node['hunger_level']],
       'energy': [20, node['energy']]})
''')

    def test_named_or_generic_eating_cannot_create_free_meals(self):
        self.world('''
inventory = own(food_items=[food(), food(calories=50)])
assert not EatAction('bReAd', graph_manager=graph).execute(character, graph)
assert inventory.count_food_items_total() == 2 and node['hunger_level'] == 14
assert EatAction('food', graph_manager=graph).execute(character, graph)
assert inventory.count_food_items_total() == 1 and node['hunger_level'] == 12
assert not EatAction('bread', graph_manager=graph).execute(character, graph)
controller._stage_action_sequence(character, (Action('Wait', [], [], graph_manager=graph),))
controller.update_game_state(1)
assert EatAction('bread', graph_manager=graph).execute(character, graph)
assert not EatAction('food', graph_manager=graph).execute(character, graph)
assert inventory.count_food_items_total() == 0 and node['hunger_level'] == 7
''')

    def test_atomic_item_action_entry_point_still_requires_stock(self):
        self.world('''
from unittest import TestCase
inventory = own()
action = EatAction('Bread', graph_manager=graph)
assert not action.execute_atomic_for_actor(character, graph)
assert node['hunger_level'] == 14 and node['energy'] == 20
with TestCase().assertRaisesRegex(ValueError, 'custom atomic'):
    Action.execute_atomic_actor_batch(((character, action),), graph)
assert node['hunger_level'] == 14 and node['energy'] == 20
inventory.add_item(food())
assert action.execute_atomic_for_actor(character, graph)
assert inventory.count_food_items_total() == 0
assert node['hunger_level'] == 12 and node['energy'] == 21
''')

    def test_default_food_interaction_refresh_preserves_custom_and_empty_lists(self):
        self.world('''
from uuid import uuid4
stack = food()
interactions = stack.get_possible_interactions()
original = interactions[0]
custom = Action('Inspect', [], [])
interactions.insert(0, custom)
stack.set_id(uuid4())
assert interactions[1].food_id == stack.uuid
stack.set_calories(50)
assert stack.get_possible_interactions() is interactions
assert interactions[0] is custom and interactions[1] is not original
inventory = own(food_items=[stack])
assert invoke_action(interactions[1], character, graph)
assert inventory.count_food_items_total() == 0 and node['hunger_level'] == 9
interactions[:] = [custom]
stack.set_calories(30)
assert stack.get_possible_interactions() is interactions and interactions == [custom]
interactions.clear()
stack.set_id(uuid4())
stack.set_calories(70)
assert stack.get_possible_interactions() is interactions and not interactions
''')

    def test_equip_and_wear_discovery_never_changes_stock(self):
        self.world('''
tool = ToolItem('Hammer', '', 1, 1, 2, action_system=system)
coat = ItemObject('Coat', '', 1, 1, 1, item_type=' ARMOR ', action_system=system)
foreign = ToolItem('Mallete', '', 1, 1, 1, action_system=system)
hidden = ItemObject('Hidden', '', 1, 1, 1, item_type='tool', possible_interactions=[])
inventory = own(tools_items=[tool], clothing_items=[coat])
assert hidden.get_possible_interactions() == []
assert not invoke_action(foreign.get_possible_interactions()[0], character, graph)
assert invoke_action(tool.get_possible_interactions()[0], character, graph)
assert invoke_action(coat.get_possible_interactions()[0], character, graph)
assert invoke_action(tool.get_possible_interactions()[0], character, graph)
assert character.equipped_tool_id == node['equipped_tool_id'] == tool.uuid
assert character.worn_clothing_id == node['worn_clothing_id'] == coat.uuid
assert inventory.get_total_quantity() == 3
''')

    def test_crafting_spends_two_wood_units_once_and_refuses_missing_input(self):
        self.world('''
first = ResourceItem('Wood', '', 1, 1, 1, action_system=system, resource_type='wood')
second = ResourceItem('Oak', '', 1, 1, 2, action_system=system, resource_type='wood')
stone = ResourceItem('Stone', '', 1, 1, 3, action_system=system, resource_type='stone')
inventory = own(resources_items=[first, second, stone])
assert stone.get_possible_interactions() == []
assert invoke_action(first.get_possible_interactions()[0], character, graph)
assert first.quantity == 0 and second.quantity == 1 and stone.quantity == 3
assert inventory.get_tools_items()[0].name == 'Wooden Tool'
assert inventory.count_tools_items_total() == 1
assert not invoke_action(second.get_possible_interactions()[0], character, graph)
assert inventory.get_resources_items() == [second, stone]
assert inventory.count_tools_items_total() == 1
print({'wood': [3, second.quantity], 'wooden_tools': [0, inventory.count_tools_items_total()]})
''')

    def test_write_failure_restores_original_bucket_and_item_after_debit(self):
        self.world('''
from unittest.mock import patch
stack = food()
inventory = own(food_items=[stack])
bucket = inventory.food_items
action = stack.get_possible_interactions()[0]
update = graph.update_node_attribute
seen = []
def fail(identifier, field, value):
    if field == 'energy':
        seen.append(stack.quantity)
        raise RuntimeError('injected write failure after debit')
    update(identifier, field, value)
with patch.object(graph, 'update_node_attribute', side_effect=fail):
    assert not invoke_action(action, character, graph)
assert seen == [0]
assert inventory.food_items is bucket and bucket[0] is stack and stack.quantity == 1
assert character.inventory is node['inventory'] is inventory
assert character.hunger_level == node['hunger_level'] == 14
assert character.energy == node['energy'] == 20
''')

    def test_goap_cannot_plan_to_spend_one_meal_twice(self):
        self.world('''
stack = food(calories=30)
inventory = own(food_items=[stack])
action = stack.get_possible_interactions()[0]
planner = GOAPPlanner(graph)
def target(hunger):
    return Goal('Eat to target', character, character, 1, 'eat',
                {False: [Condition('hunger', 'hunger_level', character, hunger, '<=')]},
                None, None, None, None, None, None, [], graph, 'basic', {})
state = State(dict(node))
assert planner.plan_actions(character, target(11), state, [action]) == [action]
assert planner.plan_actions(character, target(8), state, [action]) is None
assert stack.quantity == 1 and node['hunger_level'] == 14
inventory.food_items.clear()
assert not invoke_action(action, character, graph)
assert node['hunger_level'] == 14 and node['energy'] == 20
''')

    def test_controller_can_verify_planned_eat_including_the_last_unit(self):
        self.world('''
from tiny_strategy_manager import PlanRequest
stack = food(calories=50)
inventory = own(food_items=[stack])
goal = Goal('Eat to target', character, character, 1, 'eat',
            {False: [Condition('hunger', 'hunger_level', character, 9, '<=')]},
            None, None, None, None, None, None, [], graph, 'basic', {'hunger_level': -9})
assert controller.queue_plan_request(PlanRequest(character.uuid, goal))
controller.update_game_state(1)
status = controller.get_plan_execution_state(character)
assert status['phase'] == 'COMPLETE' and status['cursor'] == 1, status
assert inventory.count_food_items_total() == 0 and node['hunger_level'] == 9
assert controller._last_action_result['verified_success']
''')

    def test_controller_planning_can_select_food_beyond_daily_ranking_limit(self):
        self.world('''
from tiny_strategy_manager import PlanRequest
first, second = food(calories=10), food(calories=10)
third = FoodItem('Roast', '', 1, True, 1, 1, system, calories=100)
inventory = own(food_items=[first, second, third])
goal = Goal('Eat to target', character, character, 1, 'eat',
            {False: [Condition('hunger', 'hunger_level', character, 4, '<=')]},
            None, None, None, None, None, None, [], graph, 'basic', {'hunger_level': -4})
assert controller.queue_plan_request(PlanRequest(character.uuid, goal))
controller.update_game_state(1)
status = controller.get_plan_execution_state(character)
assert status['phase'] == 'COMPLETE' and status['cursor'] == 1, status
assert inventory.count_food_items_total() == 2 and third.quantity == 0
assert first.quantity == second.quantity == 1 and node['hunger_level'] == 4
''')

    def test_interpreter_craft_route_rejects_unknown_recipe_and_crafts_default(self):
        self.world('''
from tiny_output_interpreter import OutputInterpreter
wood = ResourceItem('Wood', '', 1, 1, 2, action_system=system, resource_type='wood')
inventory = own(resources_items=[wood])
interpreter = OutputInterpreter(graph_manager=graph)
def craft(**parameters):
    return interpreter.interpret({'action': 'craft_item', 'parameters': parameters}, character.uuid)
assert not invoke_action(craft(recipe_id='free_gold'), character, graph)
assert wood.quantity == 2 and inventory.count_tools_items_total() == 0
assert invoke_action(craft(), character, graph)
assert wood.quantity == 0 and inventory.count_tools_items_total() == 1
''')

    def test_interpreter_preserves_explicit_food_name_through_execution(self):
        self.world('''
from tiny_output_interpreter import OutputInterpreter
bread = food()
pear = FoodItem('Pear', '', 1, True, 1, 1, system, calories=80)
inventory = own(food_items=[bread, pear])
interpreter = OutputInterpreter(graph_manager=graph)
parsed = interpreter.parse_llm_response({'action': 'Eat', 'parameters': {'item_name': 'Pear'}})
action = interpreter.interpret(parsed, character.uuid)
assert invoke_action(action, character, graph)
assert inventory.food_items == [bread] and pear.quantity == 0
assert node['hunger_level'] == 6
''')

    def test_live_interpreter_never_substitutes_a_different_item_action(self):
        self.world('''
import json
from actions import CraftItemAction, EatAction, NoOpAction
from tiny_output_interpreter import OutputInterpreter
bread = food()
pear = FoodItem('Pear', '', 1, True, 1, 1, system, calories=80)
wood = ResourceItem('Wood', '', 1, 1, 2, action_system=system, resource_type='wood')
inventory = own(food_items=[bread, pear], resources_items=[wood])
interpreter = OutputInterpreter(graph_manager=graph)
choices = [*graph.economic_simulation.decision_view(character).offers, CraftItemAction(graph_manager=graph)]
pear_choice, = [action for action in choices if isinstance(action, EatAction) and action.food_id == pear.uuid]
def choose(action, **parameters):
    planned, = interpreter.interpret_response(json.dumps({'action': action, 'parameters': parameters}),
                                              character, choices)
    return False if isinstance(planned, NoOpAction) else invoke_action(planned, character, graph)
assert choose('Eat', choice_id=pear_choice.choice_id)
assert inventory.food_items == [bread] and node['hunger_level'] == 6
assert not choose('Eat', item_name='missing')
assert not choose('CraftItem', recipe_id='unrecognized')
assert not choose('Craft Wooden Tool', recipe_id='unrecognized')
assert bread.quantity == 1 and wood.quantity == 2 and not inventory.tools_items
duplicate = food(calories=40)
inventory.food_items.append(duplicate)
assert not choose('Eat', item_name='Bread')
choose('Eat')
planned, = interpreter.interpret_response('???', character, choices)
invoke_action(planned, character, graph)
assert bread.quantity == duplicate.quantity == 1 and node['hunger_level'] == 6
assert wood.quantity == 2 and not inventory.tools_items
''')

    def test_bound_wood_recipe_spends_selected_stack_first(self):
        self.world('''
first = ResourceItem('Wood', '', 1, 1, 3, action_system=system, resource_type='wood')
selected = ResourceItem('Oak', '', 1, 1, 1, action_system=system, resource_type='wood')
inventory = own(resources_items=[first, selected])
assert invoke_action(selected.get_possible_interactions()[0], character, graph)
assert selected.quantity == 0 and first.quantity == 2 and inventory.resources_items == [first]
assert inventory.count_tools_items_total() == 1
''')

    def test_live_craft_requires_valid_parameters_and_preserves_exact_binding(self):
        self.world('''
from tiny_output_interpreter import OutputInterpreter
first = ResourceItem('Wood', '', 1, 1, 3, action_system=system, resource_type='wood')
selected = ResourceItem('Oak', '', 1, 1, 1, action_system=system, resource_type='wood')
inventory = own(resources_items=[first, selected])
interpreter = OutputInterpreter(graph_manager=graph)
choices = selected.get_possible_interactions()
def execute(response):
    action, = interpreter.interpret_response(response, character, choices)
    return invoke_action(action, character, graph)
for bad in ('{"action":"craft_item","parameters":"gold"}',
            '{"action":"CraftItem","parameters":null',
            {'parsed': {'action': 'Craft Wooden Tool', 'parameters': []}},
            '{"action":"craft_item"}', 'incomplete craft_item request'):
    execute(bad)
    assert first.quantity == 3 and selected.quantity == 1 and not inventory.tools_items, bad
for label in ('craft_item', 'CraftItem', 'Craft Wooden Tool'):
    for selector in ('recipe_id', 'item_type', 'item', 'object', 'thing', 'product', 'typo'):
        assert not execute({'action': label, 'parameters': {selector: 'gold'}}), (label, selector)
        assert first.quantity == 3 and selected.quantity == 1 and not inventory.tools_items
assert execute('{"action":"Craft Wooden Tool","parameters":{"product":"wooden_tool"}}')
assert selected.quantity == 0 and first.quantity == 2
assert execute('{"action":"craft_item","parameters":{}}')
assert first.quantity == 0 and inventory.count_tools_items_total() == 2
''')

    def test_planner_does_not_allow_other_actions_to_write_projected_food(self):
        self.world('''
from actions import food_stock_key
missing = food(calories=50)
own()
spawn = Action('Invent a meal', [], [{'targets': ['initiator'],
    'attribute': food_stock_key(missing.uuid), 'change_value': 1}], graph_manager=graph)
goal = Goal('Eat to target', character, character, 1, 'eat',
            {False: [Condition('hunger', 'hunger_level', character, 9, '<=')]},
            None, None, None, None, None, None, [], graph, 'basic', {})
assert GOAPPlanner(graph).plan_actions(character, goal, State(dict(node)),
                                      [spawn, missing.get_possible_interactions()[0]]) is None
''')

    def test_craft_rolls_back_inputs_and_merge_into_existing_tool_stack(self):
        self.world('''
from unittest.mock import patch
wood = ResourceItem('Wood', '', 1, 1, 2, action_system=system, resource_type='wood')
tool = ToolItem('Wooden Tool', 'A simple tool made from wood', 1, 1, 1, tool_type='wooden_tool')
inventory = own(resources_items=[wood], tools_items=[tool])
seen = []
def fail_inventory_write(identifier, field, value):
    assert field == 'inventory'
    seen.append((wood.quantity, tool.quantity))
    raise RuntimeError('injected graph inventory write failure')
with patch.object(graph, 'update_node_attribute', side_effect=fail_inventory_write):
    assert not invoke_action(wood.get_possible_interactions()[0], character, graph)
assert seen == [(0, 2)]
assert character.inventory is node['inventory'] is inventory
assert inventory.resources_items[0] is wood and wood.quantity == 2
assert inventory.tools_items[0] is tool and tool.quantity == 1
''')
