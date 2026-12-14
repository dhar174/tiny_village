"""Exercise the P7-02 adapter against the real graph and map."""
from copy import deepcopy
import json
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

from tests.test_graph_initialization import FreshPythonTestCase
from tests.test_runtime_recovery import RecoveryWorld
from tiny_snapshot import SnapshotFormatError, decode_snapshot, encode_snapshot
from tiny_world_restore import restore_world


def saved_village():
    fixtures = Path(__file__).with_name('fixtures')
    document = json.loads((fixtures / 'snapshot-v1.json').read_bytes())
    document['world'] = json.loads((fixtures / 'restorable-world-v1.json').read_bytes())
    return decode_snapshot(encode_snapshot(document))


class TestRestoreWorld(FreshPythonTestCase):
    def test_cold_restore_does_not_create_a_default_graph_or_load_pygame(self):
        self.run_python("""
            import sys
            from tiny_globals import has_global_graph_manager
            from tests.test_world_restore import restore_world, saved_village
            from tiny_graph_manager import GraphManager
            world = restore_world(saved_village())
            assert not has_global_graph_manager() and GraphManager._instance is None
            assert 'pygame' not in sys.modules
            for obj in [*world.locations.values(), *world.buildings.values(), *world.ground_items.values()]:
                actions = obj.get_possible_interactions() if hasattr(obj, 'item_type') else obj.possible_interactions
                assert actions and all(action.graph_manager is world.graph for action in actions)
        """)

    def test_reconstructs_registered_entities_and_handoff_by_identity(self):
        from tiny_items import FoodItem, ToolItem

        document = saved_village()
        before = deepcopy(document)
        staged = restore_world(document)
        self.assertEqual(before, document)
        graph = staged.graph
        home = staged.locations[document['actors'][0]['location_id']]
        self.assertIs(graph.locations['Orchard'], home)
        self.assertIs(graph.resolve_node(home.uuid), home)
        self.assertEqual(home.kind, 'home')
        self.assertEqual(graph.G.nodes[home]['visit_count'], 12)
        self.assertEqual(home.security, 7)
        building = staged.buildings['workshop']
        self.assertIs(building.location, staged.locations[str(building.location.uuid)])
        self.assertEqual(building.location.get_bounding_box(), (220, 260, 272, 296))
        self.assertEqual(building.condition, 37)
        self.assertIs(building.building_manager, staged.building_manager)
        resources = document['world']['buildings'][0]['state']['resources']
        self.assertEqual(building.get_resource_levels(), resources)
        self.assertEqual(set(staged.building_manager.building_resources), {str(building.uuid)})
        self.assertEqual(staged.owner_ids, {'workshop': 'actor-emma'})
        self.assertIsNone(building.owner)
        self.assertFalse(graph.characters)
        self.assertEqual(staged.inventory_items['actor-emma'][0]['id'], 'owned-meal')
        self.assertEqual(len(graph.objects), 2)
        self.assertNotIn('owned-meal', staged.ground_items)
        tool = staged.ground_items['ground-tool']
        self.assertIsInstance(tool, ToolItem)
        self.assertEqual((tool.quantity, tool.durability, tool.tool_type), (2, 43, 'hoe'))
        self.assertEqual(tool.get_coordinate_location(), (6, 11))
        meal_id = document['world']['items'][2]['id']
        meal = staged.ground_items[meal_id]
        self.assertIsInstance(meal, FoodItem)
        self.assertEqual(meal.uuid, UUID(meal_id))
        self.assertEqual(meal.possible_interactions[0].food_id, meal.uuid)
        for item in (tool, meal):
            self.assertIs(graph.objects[item.uuid], item)
            self.assertIs(graph.resolve_node(item.uuid), item)
            self.assertEqual(graph.G.nodes[item]['coordinates_location'], item.coordinates_location)
            self.assertTrue(graph.G[home][item]['location_item']['item_at_location'])
            self.assertEqual(graph.G.in_degree(item), 1)

        second = restore_world(document)
        self.assertIsNot(second.graph, graph)
        self.assertIsNot(second.locations['location-home'], home)
        self.assertEqual(second.locations['location-home'].uuid, home.uuid)
        self.assertEqual(second.buildings['workshop'].uuid, building.uuid)
        self.assertEqual(second.ground_items['ground-tool'].uuid, tool.uuid)
        document['world']['items'][0]['state']['name'] = 'edited after restore'
        self.assertEqual(staged.inventory_items['actor-emma'][0]['state']['name'], 'Meal')

    def test_rejects_incompatible_world_fields_and_ambiguous_references(self):
        document = saved_village()
        for path, value in (
            (('map',), None), (('map', 'width'), True), (('map', 'height'), 0),
            (('map', 'terrain'), [[7, 12, 3], [7, 12, 4]]),
            (('map', 'terrain'), [[480, 12, 2]]),
            (('map', 'terrain'), [[7, 12, 10**400]]),
            (('map', 'terrain'), [[7, 12, 1.7e308]]),
            (('locations', 0, 'kind'), 'unknown'),
            (('locations', 0, 'state', 'security'), 10**400),
            (('locations', 0, 'state', 'popularity'), 10**400),
            (('locations', 0, 'state', 'size'), [0, 10]),
            (('locations', 1, 'state', 'position'), [470, 0]),
            (('locations', 1, 'state', 'name'), 'Orchard'),
            (('locations', 0, 'state', 'name'), document['world']['locations'][1]['id']),
            (('buildings', 0, 'kind'), 'unrecognized'),
            (('buildings', 0, 'location_id'), 'absent'),
            (('buildings', 0, 'state', 'condition'), 101),
            (('buildings', 0, 'state', 'owner_id'), 'missing'),
            (('buildings', 0, 'state', 'resources'), {}),
            (('buildings', 0, 'state', 'resources', 'goods'), -1),
            (('buildings', 0, 'state', 'resources', 'tools'), True),
            (('items', 1, 'kind'), 'unknown'),
            (('items', 1, 'location_id'), 'missing'),
            (('items', 1, 'state', 'position'), [60, 1]),
            (('items', 1, 'state', 'durability'), 'broken'),
            (('items', 1, 'state', 'ownership_history'), ['Emma', 42]),
            (('items', 1, 'id'), document['world']['locations'][1]['id']),
            (('items', 0, 'location_id'), 'location-home'),
        ):
            changed = deepcopy(document)
            current = changed['world']
            for part in path[:-1]:
                current = current[part]
            current[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(SnapshotFormatError):
                restore_world(changed)

    def test_restores_config_and_manager_building_kinds(self):
        document = saved_village()
        record = document['world']['buildings'][0]
        for kind in ('generic', 'market', 'blacksmith'):
            with self.subTest(kind=kind):
                record['kind'] = kind
                world = restore_world(document)
                building = world.buildings[record['id']]
                self.assertEqual(building.building_type, kind)
                self.assertEqual(building.get_resource_levels(), record['state']['resources'])
                self.assertIs(building.location, world.locations[record['location_id']])

    def test_restores_ground_quest_stacks_with_optional_metadata(self):
        from tiny_items import QuestItem

        document = saved_village()
        record = document['world']['items'][1]
        record['kind'] = 'quest'
        for quest_name, objective in ((None, None), ('', ''), ('Town charter', 'Recover the seal')):
            with self.subTest(quest_name=quest_name, objective=objective):
                history = ['unowned', 'Emma', 'Market']
                record['state'] = {'name': 'Seal', 'description': '', 'value': 0, 'weight': 1,
                                   'position': [6, 11], 'quest_name': quest_name,
                                   'objective': objective, 'key_item': True, 'ownership_history': history}
                world = restore_world(document)
                item = world.ground_items[record['id']]
                self.assertIsInstance(item, QuestItem)
                self.assertEqual(item.item_subtype, quest_name or 'Seal')
                self.assertEqual((item.quest_name, item.objective, item.key_item), (quest_name, objective, True))
                location = world.locations[record['location_id']]
                self.assertTrue(world.graph.G[location][item]['location_item']['item_at_location'])
                self.assertEqual(world.graph.item_ownership_history(item), history)
                self.assertIs(world.graph.item_ownership_history(item), item.ownership_history)
                self.assertIsNot(item.ownership_history, history)

    def test_ground_names_may_repeat_but_cannot_shadow_uuid_lookup(self):
        document = saved_village()
        _, tool, meal = document['world']['items']
        tool['state']['name'] = meal['id']
        with self.assertRaisesRegex(SnapshotFormatError, 'ground-tool'):
            restore_world(document)
        tool['state']['name'] = meal['state']['name']
        world = restore_world(document)
        for item in world.ground_items.values():
            self.assertIs(world.graph.resolve_node(str(item.uuid), 'object'), item)

    def test_late_registration_failure_discards_candidate(self):
        from tiny_globals import get_global_graph_manager
        from tiny_graph_manager import GraphManager

        live = get_global_graph_manager()
        before = list(live.G.nodes), list(live.G.edges), dict(live.objects), dict(live.locations)
        real = GraphManager.add_location_item_edge

        def fail_after_write(graph, *args):
            real(graph, *args)
            if len(graph.objects) == 2:
                raise ValueError('injected failure after placing second item')

        document = saved_village()
        with patch.object(GraphManager, 'add_location_item_edge', fail_after_write):
            with self.assertRaisesRegex(SnapshotFormatError, document['world']['items'][2]['id']):
                restore_world(document)
        self.assertIs(get_global_graph_manager(), live)
        self.assertIs(GraphManager(), live)
        self.assertEqual(before, (list(live.G.nodes), list(live.G.edges), live.objects, live.locations))
        self.assertEqual(len(restore_world(document).ground_items), 2)


class TestRestoredMap(RecoveryWorld):
    visual = True

    def test_failed_staging_preserves_running_map_and_graph(self):
        self.run_world("""
from tiny_globals import get_global_graph_manager
from tiny_snapshot import SnapshotFormatError
from tests.test_world_restore import restore_world, saved_village

active = controller.map_controller
hall = active.is_building((110, 160))
assert hall.name == 'Town Hall'
original_nodes = list(graph.G.nodes)
previous = get_global_graph_manager()
document = saved_village()
document['world']['items'][-1]['state']['position'] = [500, 700]
try:
    restore_world(document)
except SnapshotFormatError as error:
    assert document['world']['items'][-1]['id'] in str(error)
else:
    raise AssertionError('restored invalid item position')
assert active is controller.map_controller and active.is_building((110, 160)) is hall
assert controller.graph_manager is graph and list(graph.G.nodes) == original_nodes
assert get_global_graph_manager() is previous and controller._validate_live_world(actors=True)
        """)

    def test_saved_layout_drives_rendering_selection_and_pathfinding(self):
        self.run_python("""
            from tests.test_world_restore import saved_village, restore_world
            from tiny_map_controller import MapController
            import pygame
            world = restore_world(saved_village())
            village = MapController.from_restored_world(world)
            mill = world.buildings['workshop']
            assert village.buildings == [mill]
            assert village.get_building_rect(mill) == pygame.Rect(220, 260, 52, 36)
            assert village.find_location_at_point(220, 260)[0] is mill.location
            assert village.pathfinder.grid[12][7] == 2.5
            assert village.map_image.get_size() == (480, 420)
            frame = pygame.Surface((480, 420))
            village.render(frame)
            assert frame.get_at((245, 275)) != village.map_image.get_at((245, 275))
            for point in ((220, 260), (271, 295)):
                assert not village.pathfinder.is_walkable(point)
                assert village.is_building(point) is mill
            for point in ((272, 296), (100, 150), (400, 350)):
                assert village.pathfinder.is_walkable(point) and village.is_building(point) is None
            village.handle_click((245, 275))
            assert village.selected_building is mill
        """)

    def test_routes_across_a_wide_restored_map(self):
        self.run_python("""
            from tests.test_world_restore import saved_village, restore_world
            from tiny_map_controller import MapController

            document = saved_village()
            document['world']['map']['width'] = 1200
            village = MapController.from_restored_world(restore_world(document))
            start, goal = (0, 0), (1199, 0)
            path = village.pathfinder.find_path(start, goal)
            assert path and path[0] == start and path[-1] == goal, path
        """)
