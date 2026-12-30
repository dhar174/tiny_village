import unittest


class TestItemTypes(unittest.TestCase):
    def test_constructs_supported_items_with_real_action_system(self):
        from actions import ActionSystem
        from tiny_items import (ClothingItem, FoodItem, ItemInventory, MedicineItem,
                                QuestItem, ResourceItem, ToolItem, WeaponItem)

        actions = ActionSystem()
        cases = [
            (ClothingItem, 'clothing', {'clothing_type': 'coat', 'insulation': 8, 'durability': 90}),
            (ToolItem, 'tools', {'tool_type': 'hammer', 'durability': 85, 'efficiency': 1.5}),
            (ResourceItem, 'resources', {'resource_type': 'wood', 'renewable': True, 'quality': 2}),
            (QuestItem, 'quest', {'quest_name': 'Courier', 'objective': 'Deliver the seal', 'key_item': True}),
            (MedicineItem, 'medicine', {'potency': 6, 'cure_type': 'healing'}),
            (WeaponItem, 'weapons', {'damage': 7, 'weapon_type': 'sword', 'durability': 70}),
        ]
        for cls, category, metadata in cases:
            with self.subTest(category=category):
                item = cls(category, 'description', 2, 1, 3, action_system=actions, **metadata)
                self.assertIs(item.action_system, actions)
                self.assertEqual(item.item_type, category)
                self.assertEqual(item.get_type_specific_attributes(), metadata)
                self.assertEqual(item.get_quantity(), 3)
                serialized = item.to_dict()
                self.assertEqual(serialized['item_type'], category)
                self.assertEqual({key: serialized[key] for key in metadata}, metadata)
        apple = FoodItem('Apple', '', 2, True, 1, 3, actions, calories=4)
        pear = FoodItem('Pear', '', 2, True, 1, 3, actions, calories=7)
        self.assertEqual(apple.item_type, 'food')
        self.assertAlmostEqual(apple.possible_interactions[0].effects[0]['change_value'], -0.4)
        self.assertAlmostEqual(pear.possible_interactions[0].effects[0]['change_value'], -0.7)
        inventory = ItemInventory()
        inventory.set_food_items(food_items=[apple, pear])
        inventory.remove_item(FoodItem('Apple', '', 2, True, 1, 1, actions, calories=4))
        self.assertEqual(inventory.count_food_calories_total(), 29)

    def test_add_remove_and_aggregates_share_one_stack_per_category_and_name(self):
        from tiny_items import ItemInventory, ItemObject, ResourceItem

        def ore(quantity):
            return ResourceItem('Ore', '', 5, 2, quantity, resource_type='metal', quality=3)

        stack = ore(2)
        inventory = ItemInventory(resources_items=[stack])
        inventory.add_item(ore(3))
        self.assertEqual(inventory.count_total_items_by_type([' RESOURCE ', 'materials']), 5)
        self.assertEqual(inventory.get_total_weight(), 10)
        self.assertEqual(inventory.get_total_value(), 25)
        self.assertTrue(inventory.check_has_item_by_attribute_value('quality', 3, '==', 'material'))
        tool = ItemObject('Ore', '', 1, 1, 2, item_type='tool')
        inventory.add_item(tool)
        inventory.remove_item(ore(1))
        self.assertEqual(stack.quantity, 4)
        self.assertEqual(tool.quantity, 2)
        self.assertEqual(inventory.count_total_items_by_name('Ore'), 6)
        self.assertTrue(inventory.check_has_item_by_name('Ore', 6))
        inventory.remove_item(ore(4))
        self.assertEqual(inventory.get_all_items(), [tool])
        self.assertEqual(inventory.to_dict()['resources'], [])
        self.assertEqual(inventory.get_total_quantity(), 2)
        print({'resource_stack_deltas': [2, 5, 4, 0], 'same_name_tool_stack': 2})

    def test_misc_fallback_and_collection_replacement(self):
        from tiny_items import ItemInventory, ItemObject, QuestItem

        inventory = ItemInventory()
        other = ItemInventory()
        unknown = ItemObject('Oddity', '', 2, 1, 2, item_type='unknown')
        inventory.add_item(unknown)
        self.assertEqual(inventory.get_misc_items(), [unknown])
        self.assertTrue(inventory.check_has_item_by_type('miscellaneous', 2))
        self.assertFalse(inventory.check_has_item_by_type('unknown'))
        self.assertEqual(other.get_total_quantity(), 0)
        quest = QuestItem('Seal', '', 0, 1, 1, key_item=True)
        inventory.set_quest_items(quest_items=[quest])
        self.assertIs(inventory.to_dict()['quest'][0], quest)
        self.assertTrue(inventory.check_has_item_by_type('quest_items'))
        inventory.set_quest_items([])
        self.assertFalse(inventory.check_has_item_by_name('Seal'))
        self.assertFalse(inventory.check_has_item_by_type('quest_item'))

    def test_invalid_quantity_attempts_leave_inventory_unchanged(self):
        from tiny_items import ItemInventory, ResourceItem

        inventory = ItemInventory(resources_items=[ResourceItem('Ore', '', 2, 1, 3)])
        for change in (inventory.add_item, inventory.remove_item):
            for name in ('Ore', 'New stack'):
                for amount in (-1, True, float('inf'), float('nan')):
                    with self.subTest(change=change.__name__, name=name, amount=amount):
                        with self.assertRaises(ValueError):
                            change(ResourceItem(name, '', 2, 1, amount))
                        self.assertEqual(inventory.count_total_items_by_name('Ore'), 3)
                        self.assertFalse(inventory.check_has_item_by_name('New stack'))

    def test_remove_drains_compatible_preloaded_stacks_only(self):
        from tiny_items import ItemInventory, ResourceItem, ToolItem

        def ore(quantity):
            return ResourceItem('Ore', '', 5, 2, quantity, resource_type='metal', quality=3)

        first, second = ore(2), ore(3)
        tool = ToolItem('Ore', '', 5, 2, 1)
        inventory = ItemInventory(resources_items=[first, second], tools_items=[tool])
        self.assertTrue(inventory.check_has_item_by_name('Ore', 6))
        inventory.remove_item(ore(4))
        self.assertEqual(inventory.get_resources_items(), [second])
        self.assertEqual(second.get_quantity(), 1)
        self.assertEqual(first.get_quantity(), 0)
        inventory.remove_item(ore(3))
        inventory.remove_item(ore(3))
        self.assertEqual(inventory.get_all_items(), [tool])
        self.assertEqual(tool.get_quantity(), 1)

    def test_same_name_stacks_keep_distinct_gameplay_metadata(self):
        from tiny_items import ItemInventory, ToolItem

        def wrench(quantity, durability):
            return ToolItem('Wrench', '', 10, 2, quantity, durability=durability)

        fresh, worn = wrench(1, 100), wrench(2, 10)
        inventory = ItemInventory()
        inventory.add_item(fresh)
        inventory.add_item(worn)
        inventory.add_item(wrench(1, 10))
        self.assertEqual([(tool.durability, tool.quantity) for tool in inventory.get_tools_items()],
                         [(100, 1), (10, 3)])
        inventory.remove_item(wrench(2, 10))
        self.assertEqual([(tool.durability, tool.quantity) for tool in inventory.get_tools_items()],
                         [(100, 1), (10, 1)])

    def test_zero_and_overflow_leave_inventory_unchanged(self):
        from tiny_items import ItemInventory, ResourceItem

        stack = ResourceItem('Ore', '', 2, 1, 1e308)
        inventory = ItemInventory(resources_items=[stack])
        inventory.add_item(ResourceItem('Ore', '', 2, 1, 0))
        inventory.add_item(ResourceItem('Empty', '', 2, 1, 0))
        inventory.remove_item(ResourceItem('Ore', '', 2, 1, 0))
        with self.assertRaises(ValueError):
            inventory.add_item(ResourceItem('Ore', '', 2, 1, 1e308))
        self.assertEqual(stack.get_quantity(), 1e308)
        self.assertEqual(inventory.get_all_items(), [stack])

    def test_repeated_stack_object_is_rejected_without_writes(self):
        from tiny_items import ItemInventory, ResourceItem

        stack = ResourceItem('Ore', '', 2, 1, 2)
        with self.assertRaisesRegex(ValueError, 'same stack object'):
            ItemInventory(resources_items=[stack, stack])
        inventory = ItemInventory(resources_items=[stack])
        with self.assertRaisesRegex(ValueError, 'same stack object'):
            inventory.set_resources_items([stack, stack])
        with self.assertRaisesRegex(ValueError, 'same stack object'):
            inventory.set_misc_items([stack])
        with self.assertRaisesRegex(ValueError, 'same stack object'):
            inventory.add_item(stack)
        self.assertEqual(stack.get_quantity(), 2)
        self.assertEqual(inventory.get_all_items(), [stack])

        # Category getters expose their actual lists for legacy callers.
        inventory.get_resources_items().append(stack)
        request = ResourceItem('Ore', '', 2, 1, 3)
        for change in (inventory.add_item, inventory.remove_item):
            with self.assertRaisesRegex(ValueError, 'same stack object'):
                change(request)
            self.assertEqual(stack.get_quantity(), 2)
            self.assertEqual(len(inventory.get_resources_items()), 2)

    def test_inventory_equality_detects_typed_metadata_changes(self):
        from copy import copy
        from tiny_items import ItemInventory, ToolItem

        original = ToolItem('Wrench', '', 2, 1, 2, durability=100)
        snapshot = copy(original)
        before = ItemInventory(tools_items=[original])
        after = ItemInventory(tools_items=[snapshot])
        self.assertEqual(before, after)
        self.assertEqual(hash(original), hash(snapshot))
        snapshot.durability = 10
        self.assertEqual(original.uuid, snapshot.uuid)
        self.assertNotEqual(original, snapshot)
        self.assertNotEqual(before, after)
        self.assertEqual(snapshot, snapshot.to_dict())
