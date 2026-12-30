"""Build the world portion of a v1 save without installing it in a live session."""
from copy import deepcopy
from dataclasses import dataclass
from sys import float_info
from uuid import UUID, uuid5, NAMESPACE_URL

from actions import ActionSystem
from tiny_building_manager import BuildingManager, ResourcePool, ResourceType
from tiny_buildings import BUILDING_TYPE_INTERACTIONS, Building, House
from tiny_graph_manager import GraphManager
from tiny_items import (ClothingItem, FoodItem, ItemInventory, ItemObject, MedicineItem,
                        QuestItem, ResourceItem, ToolItem, WeaponItem)
from tiny_locations import Location
from tiny_snapshot import (SnapshotFormatError, _array, _fail, _integer, _object,
                           _real, _text, validate_snapshot)


@dataclass
class RestoredWorld:
    """Saved IDs index the real candidate objects. Actor bindings belong to the next stage."""

    graph: GraphManager
    building_manager: BuildingManager
    width: int
    height: int
    terrain: dict[tuple[int, int], float]
    locations: dict[str, Location]
    buildings: dict[str, Building]
    ground_items: dict[str, ItemObject]
    owner_ids: dict[str, str]
    inventory_items: dict[str, list[dict]]


def runtime_uuid(group, identifier):
    """Keep UUIDs from real saves and give opaque IDs repeatable, kind-scoped UUIDs."""
    try:
        return UUID(identifier)
    except ValueError:
        return uuid5(NAMESPACE_URL, f'tiny-village/{group}/{identifier}')


def _positive_int(value, path):
    _integer(value, path)
    if value == 0:
        _fail(path, 'expected positive size')
    return value


def _runtime_real(value, path):
    value = _real(value, path)
    if abs(value) > float_info.max:
        _fail(path, 'number exceeds the runtime float range')
    return value


def _position(value, path):
    if len(_array(value, path)) != 2:
        _fail(path, 'expected two coordinates')
    for axis in value:
        _real(axis, path)
    return tuple(value)


def _map_data(world):
    data = _object(world.get('map'), 'world.map')
    width = _positive_int(data.get('width'), 'world.map.width')
    height = _positive_int(data.get('height'), 'world.map.height')
    # The renderer allocates both a surface and a dense Python pathfinding grid.
    if max(width, height) > 8192 or width * height > 4096 ** 2:
        _fail('world.map', 'map exceeds supported grid dimensions')
    # Bound both diagonal step costs and their sum across the grid.
    maximum_cost = float_info.max / (4 * width * height)
    terrain = {}
    for index, cell in enumerate(_array(data.get('terrain'), 'world.map.terrain')):
        path = f'world.map.terrain[{index}]'
        if len(_array(cell, path)) != 3:
            _fail(path, 'expected [x, y, movement cost]')
        x, y, cost = cell
        _integer(x, path)
        _integer(y, path)
        if x >= width or y >= height or (x, y) in terrain:
            _fail(path, 'invalid or repeated terrain cell')
        if not 0 < _real(cost, path) <= maximum_cost:
            _fail(path, 'terrain cost is outside the supported pathfinding range')
        terrain[x, y] = cost
    return width, height, terrain


def _boolean(value, path):
    if type(value) is not bool:
        _fail(path, 'expected a boolean')
    return value


def _location(record, path, actions, width, height):
    if record['kind'] not in ('home', 'building', 'location', 'outdoor'):
        _fail(path, 'unsupported location kind')
    state = record['state']
    name = _text(state.get('name'), f'{path}.name')
    x, y = _position(state.get('position'), f'{path}.position')
    w, h = _position(state.get('size'), f'{path}.size')
    _integer(x, path)
    _integer(y, path)
    _positive_int(w, path)
    _positive_int(h, path)
    if x + w > width or y + h > height:
        _fail(path, 'location falls outside saved map')
    security = _runtime_real(state.get('security', 0), f'{path}.security')
    threat = _runtime_real(state.get('threat_level', 0), f'{path}.threat_level')
    _runtime_real(max(0, security - threat), f'{path}.safety')
    loc = Location(name, x, y, w, h, actions, location_id=runtime_uuid('locations', record['id']),
                   security=security, threat_level=threat,
                   popularity=_runtime_real(state.get('popularity', 0), f'{path}.popularity'))
    loc.kind = record['kind']
    loc.accessible = _boolean(state.get('accessible', True), f'{path}.accessible')
    loc.visit_count = state.get('visit_count', 0)
    _integer(loc.visit_count, f'{path}.visit_count')
    activities = _array(state.get('activities_available', []), f'{path}.activities_available')
    loc.activities_available = [_text(activity, path) for activity in activities]
    return loc


_BUILDING_KINDS = (BUILDING_TYPE_INTERACTIONS.keys() | BuildingManager.BUILDING_PRODUCTION.keys()
                   | BuildingManager.BUILDING_SERVICES.keys() | {'generic'})


def _building(record, path, actions, lot, manager):
    state = record['state']
    if record['kind'] not in _BUILDING_KINDS:
        _fail(path, 'unsupported building kind')
    condition = _real(state.get('condition'), f'{path}.condition')
    if not 0 <= condition <= 100:
        _fail(path, 'condition must be between 0 and 100')
    resources = _object(state.get('resources'), f'{path}.resources')
    if set(resources) != {resource.value for resource in ResourceType}:
        _fail(path, 'expected a complete building resource pool')
    for key, amount in resources.items():
        _integer(amount, f'{path}.resources.{key}')
    name = _text(state.get('name'), f'{path}.name')
    height = _positive_int(state.get('height', lot.height), f'{path}.height')
    stories = _positive_int(state.get('stories', 1), f'{path}.stories')
    rooms = _positive_int(state.get('num_rooms', 1), f'{path}.num_rooms')
    address = _text(state.get('address', lot.name), f'{path}.address')
    identifier = runtime_uuid('buildings', record['id'])
    if 'house' in state:
        if record['kind'] != 'house':
            _fail(path, 'house profile requires a house building')
        house = _object(state['house'], f'{path}.house')
        bedrooms, bathrooms = house.get('bedrooms'), house.get('bathrooms')
        _integer(bedrooms, f'{path}.house.bedrooms')
        _integer(bathrooms, f'{path}.house.bathrooms')
        beauty = _runtime_real(house.get('beauty_value'), f'{path}.house.beauty_value')
        price = _runtime_real(house.get('price'), f'{path}.house.price')
        shelter = _runtime_real(house.get('shelter_value'), f'{path}.house.shelter_value')
        if bedrooms + bathrooms != rooms or not 1 <= beauty <= 100 or min(price, shelter) < 0:
            _fail(f'{path}.house', 'inconsistent house profile')
        activities = list(lot.activities_available)
        building = House(name, lot.x, lot.y, height, lot.width, lot.height, address, stories=stories,
                         bedrooms=bedrooms, bathrooms=bathrooms, initial_beauty_value=beauty,
                         price_value=price, location=lot, action_system=actions, building_id=identifier)
        lot.activities_available[:] = activities
        building.price, building.shelter_value, building.condition = price, shelter, condition
    else:
        building = Building(name, lot.x, lot.y, height=height, width=lot.width, length=lot.height,
                            location=lot, action_system=actions, building_type=record['kind'],
                            building_id=identifier, condition=condition, stories=stories,
                            num_rooms=rooms, address=address)
    # Normal registration seeds a new game's supplies. A depleted saved pool must stay empty.
    manager.building_resources[str(building.uuid)] = ResourcePool(**resources)
    building.building_manager = manager
    return building


def _optional_text(value, path):
    if value is not None and type(value) is not str:
        _fail(path, 'expected a string or null')
    return value


# Explicit constructor fields keep arbitrary save data out of runtime attributes.
_ITEM_TYPES = {
    'tools': (ToolItem, {'tool_type': _text, 'durability': _runtime_real, 'efficiency': _runtime_real}),
    'food': (FoodItem, {'calories': _runtime_real, 'perishable': _boolean, 'cooked': _boolean}),
    'resources': (ResourceItem, {'resource_type': _text, 'renewable': _boolean, 'quality': _runtime_real}),
    'clothing': (ClothingItem, {'clothing_type': _text, 'insulation': _runtime_real, 'durability': _runtime_real}),
    'medicine': (MedicineItem, {'cure_type': _text, 'potency': _runtime_real}),
    'weapons': (WeaponItem, {'weapon_type': _text, 'damage': _runtime_real, 'durability': _runtime_real}),
    'quest': (QuestItem, {'quest_name': _optional_text, 'objective': _optional_text, 'key_item': _boolean}),
    'misc': (ItemObject, {}),
}


def _restore_stack(record, path, actions, *, location=None):
    state = record['state']
    point = _position(state.get('position'), f'{path}.position')
    if location is not None and not location.contains_point(*point):
        _fail(path, 'item falls outside its saved location')
    category = ItemInventory._category(record['kind'])
    if category not in _ITEM_TYPES or record['kind'].strip().casefold() == 'door':
        _fail(path, 'unsupported item kind')
    constructor, fields = _ITEM_TYPES[category]
    if location is None and 'usability' not in state:
        _fail(f'{path}.usability', 'required field for an owned stack')
    if ('stack_type' in state or 'item_type' in state) and state.get('stack_type') != 'generic':
        _fail(f'{path}.stack_type', 'expected the generic discriminator for this stack')
    if state.get('stack_type') == 'generic':
        item_type = _text(state.get('item_type'), f'{path}.item_type')
        if item_type.strip().casefold() == 'door' or ItemInventory._category(item_type) != category:
            _fail(f'{path}.item_type', 'item type disagrees with its category')
        constructor, metadata = ItemObject, {'item_type': item_type}
    else:
        metadata = {field: check(state.get(field), f'{path}.{field}') for field, check in fields.items()}
    description = state.get('description')
    if not isinstance(description, str):
        _fail(path, 'expected an item description')
    item = constructor(name=_text(state.get('name'), f'{path}.name'), description=description,
                       value=_runtime_real(state.get('value'), f'{path}.value'),
                       weight=_runtime_real(state.get('weight'), f'{path}.weight'),
                       quantity=record['quantity'], coordinates_location=point,
                       action_system=actions, **metadata)
    item.set_id(runtime_uuid('items', record['id']))
    if 'subtype' in state:
        item.item_subtype = _optional_text(state['subtype'], f'{path}.subtype')
    _runtime_real(record['quantity'], f'{path}.quantity')
    item.status = _text(state.get('status', 'new'), f'{path}.status')
    item.usability = _boolean(state.get('usability', True), f'{path}.usability')
    history_path = f'{path}.ownership_history'
    history = _array(state.get('ownership_history', ['unowned']), history_path)
    item.ownership_history = [_text(entry, history_path) for entry in history]
    # Match EconomicSimulation.drop_item: a stack has a point and a containing graph location.
    item.location = Location(item.name, *point, 0, 0, actions)
    return item


def _validate_identities(document):
    """WorldState resolves strings by UUID and by registered display name."""
    world = document['world']
    identities = set()
    for group in ('actors', 'locations', 'buildings', 'items'):
        records = document['actors'] if group == 'actors' else world[group]
        for record in records:
            identity = runtime_uuid(group, record['id'])
            if identity in identities:
                _fail(f"{group}[{record['id']}]", 'duplicate runtime UUID')
            identities.add(identity)
    uuid_names = {str(identity) for identity in identities}
    for group in ('locations', 'items'):
        for row in world[group]:
            if group == 'items' and row['location_id'] is None:
                continue
            path = f"world.{group}[{row['id']}]"
            if _text(row['state'].get('name'), f'{path}.name') in uuid_names:
                _fail(path, 'name shadows a runtime UUID')


def restore_world(document: dict) -> RestoredWorld:
    """Reconstruct an isolated world. Return only after all registrations succeed."""
    validate_snapshot(document)
    world = document['world']
    width, height, terrain = _map_data(world)
    _validate_identities(document)
    actors = {actor['id'] for actor in document['actors']}

    graph = GraphManager.create_isolated()
    actions = ActionSystem(graph_manager=graph)
    manager = BuildingManager(live_economy=True)
    locations, buildings, ground, owners = {}, {}, {}, {}
    items = {item['id']: item for item in world['items']}
    inventory = {actor['id']: [deepcopy(items[key]) for key in actor['inventory']]
                 for actor in document['actors']}
    try:
        for row in world['locations']:
            path = f"world.locations[{row['id']}]"
            loc = _location(row, path, actions, width, height)
            graph.add_location_node(loc)
            if graph.locations.get(loc.name) is not loc or loc not in graph.G:
                _fail(path, 'location registration failed')
            locations[row['id']] = loc

        for row in world['buildings']:
            path = f"world.buildings[{row['id']}]"
            owner = row['state'].get('owner_id')
            if owner is not None:
                if _text(owner, path) not in actors:
                    _fail(path, 'unknown owner_id')
                owners[row['id']] = owner
            lot = locations[row['location_id']]
            buildings[row['id']] = _building(row, path, actions, lot, manager)

        for row in world['items']:
            if row['location_id'] is None:
                continue
            path = f"world.items[{row['id']}]"
            location = locations[row['location_id']]
            item = _restore_stack(row, path, actions, location=location)
            graph.add_object_node(item, registry_key=item.uuid)
            graph.add_location_item_edge(location, item, 1, 1)
            if (graph.objects.get(item.uuid) is not item
                    or graph.G.nodes[item].get('coordinates_location') != item.coordinates_location
                    or not graph.G[location][item]['location_item']['item_at_location']):
                _fail(path, 'ground stack registration failed')
            ground[row['id']] = item
    except SnapshotFormatError:
        raise
    except Exception as error:
        raise SnapshotFormatError(f'{path}: failed to restore entity: {error}') from error

    return RestoredWorld(graph, manager, width, height, terrain, locations, buildings,
                         ground, owners, inventory)
