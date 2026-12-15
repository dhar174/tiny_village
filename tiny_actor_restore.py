"""Capture actor records and stage a detached roster on the restored v1 world."""
from copy import deepcopy
from dataclasses import dataclass
from math import isfinite
from numbers import Real

from actions import ActionSystem
from social_model import relationship_strength_scale
from tiny_achievements import saved_badge_ids, validate_badge_ids, validate_shift_count
from tiny_actor_goals import (EntityReferences, capture_goal, capture_plans, pack_data,
                              restore_goal, restore_plans, unpack_data)
from tiny_buildings import Building
from tiny_characters import Character, Motive, PersonalMotives, PersonalityTraits
from tiny_economic_simulation import credit_cents
from tiny_items import InvestmentPortfolio, ItemInventory, ItemObject, Stock
from tiny_jobs import JobManager
from tiny_locations import Location
from tiny_snapshot import SnapshotFormatError, _array, _fail, _integer, _object, _text, validate_snapshot
from tiny_strategy_manager import StrategyManager
from tiny_time_manager import GameTimeManager
from tiny_world_restore import (RestoredWorld, _boolean, _ITEM_TYPES, _position, _restore_stack,
                                _runtime_real, restore_world, runtime_uuid)


@dataclass
class RestoredActors:
    """Candidate-local objects indexed by saved ID and original active order."""

    world: RestoredWorld
    actors: dict[str, Character]
    active_actors: tuple[Character, ...]
    plans: dict
    time_manager: GameTimeManager
    action_system: ActionSystem
    strategy_manager: StrategyManager
    relationships: list
    economy: dict
    elapsed_seconds: float
    request_counter: int


_NUMBERS = (
    'energy', 'health_status', 'hunger_level', 'wealth_money', 'mental_health',
    'social_wellbeing', 'community', 'beauty', 'material_goods', 'shelter',
    'stability', 'luxury', 'hope', 'success', 'control', 'happiness',
    'stamina', 'current_satisfaction', 'current_mood', 'base_libido',
    'monogamy', 'move_speed', 'speed',
)
_TEXT_FIELDS = ('pronouns', 'physical_appearance', 'recent_event', 'long_term_goal')
_FLAGS = ('romanceable', 'use_llm_decisions')
_TRAITS = ('openness', 'conscientiousness', 'extraversion', 'agreeableness', 'neuroticism')
_MOTIVES = (
    'hunger', 'wealth', 'mental health', 'social wellbeing', 'happiness', 'health',
    'shelter', 'stability', 'luxury', 'hope', 'success', 'control', 'job performance',
    'beauty', 'community', 'material goods', 'family',
)
_EQUIPMENT = {'equipped_tool_id': 'tools', 'worn_clothing_id': 'clothing'}
_RELATIONSHIP_KINDS = ('social', 'partner')
_RELATIONSHIP_ID = '_snapshot_relationship_id'


def _required(record, key, path):
    if key not in record:
        _fail(f'{path}.{key}', 'required field')
    return record[key]


def _string(value, path):
    if type(value) is not str:
        _fail(path, 'expected a string')
    return value


def _point(value, path):
    point = _position(value, path)
    for coordinate in point:
        _runtime_real(coordinate, path)
    return point


def _work_slot(value, path):
    # WorkAction's existing "set:" effect writes an integral float after a shift.
    if (type(value) not in (int, float) or not isfinite(value)
            or value < -1 or value != int(value)):
        _fail(path, 'expected a work slot or -1')
    return int(value)


def _capture_stack(item, identifier, path):
    category = ItemInventory._category(item.item_type)
    if category not in _ITEM_TYPES:
        _fail(path, f'unsupported owned item category {item.item_type!r}')
    constructor, fields = _ITEM_TYPES[category]
    if type(item) is ItemObject:
        state = {'stack_type': 'generic', 'item_type': item.item_type}
    elif type(item) is constructor:
        state = {field: getattr(item, field) for field in fields}
    else:
        _fail(path, f'unsupported owned item {item.name!r}')
    state.update(name=item.name, description=item.description, value=item.value, weight=item.weight,
                 position=list(item.coordinates_location), subtype=item.item_subtype, status=item.status,
                 usability=item.usability, ownership_history=list(item.ownership_history))
    return {'id': identifier, 'kind': category, 'quantity': item.quantity, 'location_id': None, 'state': state}


def _capture_investment(stock):
    return dict(id=str(stock.uuid), name=stock.name, value=stock.value, quantity=stock.quantity,
                description=stock.stock_description, scarcity=stock.scarcity,
                ownership_history=list(stock.ownership_history))


def _restore_portfolio(data, path):
    stocks = []
    identities = set()
    for index, row in enumerate(_array(data, path)):
        where = f'{path}[{index}]'
        row = _object(row, where)
        identity = runtime_uuid('investments', _text(row.get('id'), f'{where}.id'))
        if identity in identities:
            _fail(where, 'duplicate investment ID')
        identities.add(identity)
        description = _required(row, 'description', where)
        if description is not None:
            _string(description, f'{where}.description')
        stock = Stock(_text(row.get('name'), f'{where}.name'),
                      _runtime_real(row.get('value'), f'{where}.value'),
                      _runtime_real(row.get('quantity'), f'{where}.quantity'), description)
        stock.uuid = identity
        stock.scarcity = _required(row, 'scarcity', where)
        if stock.scarcity is not None:
            _runtime_real(stock.scarcity, f'{where}.scarcity')
        stock.ownership_history = [_text(value, f'{where}.ownership_history')
                                   for value in _array(row.get('ownership_history'), f'{where}.ownership_history')]
        stocks.append(stock)
    return InvestmentPortfolio(stocks)


def _restore_traits(data, path):
    data = _object(data, path)
    traits = PersonalityTraits()
    for name in _TRAITS:
        # Constructor inputs use legacy score scaling. Saved values are already normalized.
        setattr(traits, name, _runtime_real(data.get(name), f'{path}.{name}'))
    return traits


def _restore_motives(data, path):
    data = _object(data, path)
    motives = []
    for key in _MOTIVES:
        where = f'{path}.{key}'
        spec = _object(data.get(key), where)
        motives.append(Motive(_text(spec.get('name'), f'{where}.name'),
                              _string(spec.get('description'), f'{where}.description'),
                              _runtime_real(spec.get('score'), f'{where}.score')))
    return PersonalMotives(*motives)


def _capture_actor(actor, identifier, entities, graph, jobs, stack_ids):
    path = f'actors[{identifier!r}]'
    native = graph.get_character_state(actor)
    state = {key: native.get(key, getattr(actor, key)) for key in _NUMBERS + _TEXT_FIELDS}
    state.update({key: getattr(actor, key, False) for key in _FLAGS})
    if 'safety' in native or hasattr(actor, 'safety'):
        state['safety'] = native.get('safety', getattr(actor, 'safety', None))
    state.update(age=native['age'], physical_beauty=actor.physical_beauty,
                 traits=actor.personality_traits.to_dict(),
                 motives={key: motive.to_dict() for key, motive in actor.motives.to_dict().items()},
                 home=entities.capture(actor.home, f'{path}.state.home'),
                 career_goals=pack_data(actor.career_goals, path), short_term_goals=pack_data(actor.short_term_goals, path),
                 current_activity=actor.current_activity, path=[list(point) for point in actor.path],
                 color=list(getattr(actor, 'color', (100, 150, 200))),
                 needed_items=pack_data(actor.needed_items, path),
                 work_action_count=actor.work_action_count,
                 last_work_slot=_work_slot(native['last_work_slot'], f'{path}.state.last_work_slot'),
                 achievement_ids=saved_badge_ids(actor),
                 work_shifts_completed=validate_shift_count(native.get('work_shifts_completed', 0)),
                 investments=[_capture_investment(stock) for stock in actor.investment_portfolio.get_stocks()])
    destination = actor.destination
    state['destination'] = (None if destination is None else
                            {'point': list(destination)} if isinstance(destination, (tuple, list)) else
                            entities.capture(destination, f'{path}.state.destination'))
    career = deepcopy(jobs.career_checkpoint(actor))
    if native['job'] is None:
        career['role'] = None
    career['education_credentials'] = list(career['education_credentials'])
    state['career'] = career
    equipment = {}
    for slot in _EQUIPMENT:
        item_id = native.get(slot, getattr(actor, slot, None))
        if item_id is not None and item_id not in stack_ids:
            _fail(f'{path}.state.equipment.{slot}', 'equipped stack is not owned by this actor')
        equipment[slot] = None if item_id is None else stack_ids[item_id]
    state['equipment'] = equipment
    site = getattr(actor, 'site', None)
    if site is None and entities.ids.get(id(actor.location), (None,))[0] == 'locations':
        site = actor.location
    location = entities.capture(site, f'{path}.location_id')
    state['anchor_name'] = actor.name if actor.location is site else actor.location.name
    return {
        'id': identifier, 'name': actor.name, 'location_id': None if location is None else location['id'],
        'position': list(native['coordinates_location']), 'job': career['role'],
        'inventory': list(stack_ids.values()),
        'goals': [dict(priority=priority, goal=capture_goal(goal, actor, entities, f'{path}.goals[{index}]'))
                  for index, (priority, goal) in enumerate(actor.goals)],
        'state': state,
    }


def capture_actors(document, controller):
    """Return a detached snapshot with live actors, owned stacks, relationships and plans.

    The caller supplies the world and remaining simulation sections. Existing
    opaque IDs are reused when they identify the live entities.
    """
    if not controller._validate_live_world(actors=True):
        _fail('actors', 'controller has no coherent live world')
    result = deepcopy(document)
    graph = controller.graph_manager
    entities = EntityReferences(graph)
    world = result['world']
    restored_world = getattr(controller, '_restored_world', None)
    buildings = (restored_world.buildings.values() if restored_world is not None else
                 getattr(controller.map_controller, 'buildings', ()))
    for kind, live in (('locations', graph.locations.values()),
                       ('buildings', buildings),
                       ('items', graph.objects.values())):
        indexed = {entity.uuid: entity for entity in live if hasattr(entity, 'uuid')}
        for row in world[kind]:
            uid = runtime_uuid(kind, row['id'])
            entity = indexed.get(uid)
            if entity is not None:
                entities.add(kind, row['id'], entity)

    # Home buildings can be authoritative world objects before a map exists.
    for actor in graph.characters.values():
        if isinstance(actor.home, Building):
            for row in world['buildings']:
                if actor.home.uuid == runtime_uuid('buildings', row['id']):
                    entities.add('buildings', row['id'], actor.home)
                    break
    saved_actor_ids = {runtime_uuid('actors', row['id']): row['id'] for row in result['actors']}
    actor_ids = {actor.uuid: saved_actor_ids.get(actor.uuid, str(actor.uuid))
                 for actor in graph.characters.values()}
    owned_ids = {runtime_uuid('items', row['id']): row['id']
                 for row in world['items'] if row['location_id'] is None}
    world['items'] = [row for row in world['items'] if row['location_id'] is not None]
    inventories = {}
    for actor in graph.characters.values():
        entities.add('actors', actor_ids[actor.uuid], actor)
        stacks = inventories[actor.uuid] = {}
        for item in graph.get_character_state(actor)['inventory'].get_all_items():
            identifier = owned_ids.get(item.uuid, str(item.uuid))
            stacks[item.uuid] = identifier
            entities.add('items', identifier, item)
            world['items'].append(_capture_stack(item, identifier, f'world.items[{identifier!r}]'))

    jobs = JobManager()
    result['actors'] = [_capture_actor(actor, actor_ids[actor.uuid], entities, graph, jobs, inventories[actor.uuid])
                        for actor in graph.characters.values()]
    result['active_actor_ids'] = [actor_ids[actor.uuid] for actor in controller.characters.values()]
    result['relationships'] = _capture_relationships(result['relationships'], graph, actor_ids)
    accounts = {row['actor_id']: row for row in result['economy']['accounts']}
    result['economy']['accounts'] = []
    for row in result['actors']:
        identifier = row['id']
        account = accounts.get(identifier, {'actor_id': identifier, 'state': {}})
        account['balance_cents'] = credit_cents(row['state']['wealth_money'])
        result['economy']['accounts'].append(account)
    result['plans'] = capture_plans(controller, actor_ids, entities)
    result['clock']['elapsed_seconds'] = controller._planning_time
    result['clock']['plan_request_counter'] = controller._request_counter
    validate_snapshot(result)
    return result


def _restore_actor(row, world, entities, stacks, actions, clock, jobs, memory_mode):
    identifier = row['id']
    path = f'actors[{identifier!r}].state'
    state = row['state']
    fields = {key: _runtime_real(state.get(key), f'{path}.{key}') for key in _NUMBERS}
    fields.update({key: _string(state.get(key), f'{path}.{key}') for key in _TEXT_FIELDS})
    fields.update({key: _boolean(state.get(key), f'{path}.{key}') for key in _FLAGS})
    if 'safety' in state:
        fields['safety'] = _runtime_real(state['safety'], f'{path}.safety')
    for key in ('speed', 'move_speed'):
        if fields[key] < 0:
            _fail(f'{path}.{key}', 'expected nonnegative speed')
    age = state.get('age')
    _integer(age, f'{path}.age')
    beauty = _required(state, 'physical_beauty', path)
    if beauty is not None:
        _runtime_real(beauty, f'{path}.physical_beauty')
    for key in ('career_goals', 'short_term_goals'):
        fields[key] = unpack_data(_array(state.get(key), f'{path}.{key}'), path)
    activity = _required(state, 'current_activity', path)
    if activity is not None:
        _string(activity, f'{path}.current_activity')
    work_count = state.get('work_action_count')
    _integer(work_count, f'{path}.work_action_count')
    try:
        badge_ids = validate_badge_ids(state.get('achievement_ids', []))
        shifts = validate_shift_count(state.get('work_shifts_completed', 0))
    except ValueError as error:
        _fail(path, str(error))
    last_work = _work_slot(state.get('last_work_slot'), f'{path}.last_work_slot')
    color = _array(state.get('color'), f'{path}.color')
    if len(color) != 3 or any(type(v) is not int or not 0 <= v <= 255 for v in color):
        _fail(f'{path}.color', 'expected an RGB color')
    career = _object(state.get('career'), f'{path}.career')
    if 'role' not in career or career['role'] != row['job']:
        _fail(f'{path}.career.role', 'job and career role disagree')
    try:
        fields.update(jobs.career_state_from_record(career))
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        _fail(f'{path}.career', str(error))

    inventory_buckets = {bucket: [] for bucket in ItemInventory._CATEGORY_FIELDS.values()}
    for item in stacks.values():
        category = ItemInventory._category(item.item_type)
        inventory_buckets[ItemInventory._CATEGORY_FIELDS[category]].append(item)
    inventory = ItemInventory(**inventory_buckets)
    equipment = _object(state.get('equipment'), f'{path}.equipment')
    for slot, category in _EQUIPMENT.items():
        item_id = _required(equipment, slot, f'{path}.equipment')
        if item_id is None:
            continue
        item = stacks.get(_text(item_id, f'{path}.equipment.{slot}'))
        if item is None or ItemInventory._category(item.item_type) != category or not item.quantity:
            _fail(f'{path}.equipment.{slot}', 'expected an owned stack in the equipment category')
        fields[slot] = item.uuid

    home = entities.restore(_required(state, 'home', path), f'{path}.home')
    if home is not None and not isinstance(home, (Location, Building)):
        _fail(f'{path}.home', 'expected a canonical world location or building')
    site = world.locations.get(row['location_id'])
    point = _point(row['position'], f'actors[{identifier!r}].position')
    anchor_name = _string(state.get('anchor_name', row['name']), f'{path}.anchor_name')
    anchor = Location(anchor_name, *point, 0, 0, actions,
                      location_id=runtime_uuid('actor-anchors', identifier))
    destination = _required(state, 'destination', path)
    if isinstance(destination, dict) and set(destination) == {'point'}:
        destination = _point(destination['point'], f'{path}.destination')
    else:
        destination = entities.restore(destination, f'{path}.destination')
        if destination is not None and not isinstance(destination, Location):
            _fail(f'{path}.destination', 'expected a point or canonical location')
    fields.update(location=anchor, _movement_anchor=anchor, _saved_goals_established=True,
                  site=site, home=home, inventory=inventory, _derive_friendship_grid=True,
                  position=point, coordinates_location=point, destination=destination, color=tuple(color),
                  needed_items=unpack_data(_array(state.get('needed_items'), f'{path}.needed_items'), path),
                  path=[_point(value, f'{path}.path[{index}]')
                        for index, value in enumerate(_array(state.get('path'), f'{path}.path'))],
                  personality_traits=_restore_traits(state.get('traits'), f'{path}.traits'),
                  motives=_restore_motives(state.get('motives'), f'{path}.motives'), current_activity=activity,
                  investment_portfolio=_restore_portfolio(state.get('investments'), f'{path}.investments'),
                  work_action_count=work_count, last_work_slot=last_work,
                  achievements=badge_ids, work_shifts_completed=shifts)
    return Character(row['name'], age, physical_appearance=fields['physical_appearance'],
                     physical_beauty=beauty, actor_id=runtime_uuid('actors', identifier),
                     graph_manager=world.graph, action_system=actions, gametime_manager=clock,
                     memory_mode=memory_mode, _restored_fields=fields)


def _restore_interaction_log(saved, path):
    history = {}
    for key, record in _object(saved, path).items():
        entry_path = f'{path}[{key!r}]'
        try:
            stamp = float(key)
        except ValueError:
            _fail(entry_path, 'expected a numeric timestamp key')
        _runtime_real(stamp, entry_path)
        if stamp in history:
            _fail(entry_path, 'duplicate interaction timestamp')
        entry = _array(record, entry_path)
        if len(entry) != 4:
            _fail(entry_path, 'expected weight, before, after, and end timestamp')
        values = tuple(_runtime_real(value, f'{entry_path}[{index}]')
                       for index, value in enumerate(entry))
        if not isfinite(values[3] - stamp):
            _fail(entry_path, 'interaction duration exceeds the runtime float range')
        history[stamp] = values
    return history


def _restore_social_state(saved, path):
    state = deepcopy(saved)
    if 'relationship_type' in state:
        relationship_type = state['relationship_type']
        # The graph writer can retain its numeric default when supplied a log.
        if type(relationship_type) is not int or relationship_type != 0:
            _text(relationship_type, f'{path}.relationship_type')
    if 'strength_scale' in state and (type(state['strength_scale']) is not int
                                      or state['strength_scale'] not in (1, 100)):
        _fail(f'{path}.strength_scale', 'expected 1 or 100')
    if 'strength' not in state:
        state.setdefault('strength_scale', 100)
        state['strength'] = state['strength_scale'] / 2
    strength = _runtime_real(state['strength'], f'{path}.strength')
    if not 0 <= strength <= relationship_strength_scale(state):
        _fail(f'{path}.strength', 'standing is outside its saved scale')
    for field, lower, upper in (('trust', 0, 1), ('emotional', -1, 1),
                                ('historical', 0, 100),
                                ('interaction_frequency', 0, float('inf'))):
        if field in state and not lower <= _runtime_real(state[field], f'{path}.{field}') <= upper:
            _fail(f'{path}.{field}', 'value is outside its supported range')
    if 'interaction_log' in state:
        state['interaction_log'] = _restore_interaction_log(state['interaction_log'], f'{path}.interaction_log')
    if 'interaction_count' in state:
        _integer(state['interaction_count'], f'{path}.interaction_count')
        if state['interaction_count'] < len(state.get('interaction_log', {})):
            _fail(f'{path}.interaction_count', 'count precedes the saved history')
    return state


def _plain_number(value):
    # Social calculations can return NumPy real scalars, which v1 encodes as floats.
    return float(value) if isinstance(value, Real) and type(value) not in (int, float, bool) else value


def _capture_social_state(edge, path):
    state = {name: deepcopy(_plain_number(value)) for name, value in edge.items()
             if name not in ('type', _RELATIONSHIP_ID, 'interaction_log')}
    if 'interaction_log' in edge:
        log_path = f'{path}.interaction_log'
        history = state['interaction_log'] = {}
        for stamp, entry in _object(edge['interaction_log'], log_path).items():
            key = repr(_runtime_real(_plain_number(stamp), log_path))
            if not isinstance(entry, (tuple, list)):
                _fail(f'{log_path}[{key!r}]', 'expected an interaction record')
            history[key] = [_plain_number(value) for value in entry]
    _restore_social_state(state, path)
    return state


def _capture_relationships(template, graph, actor_ids):
    saved_ids = {(row['kind'], row['source_id'], row['target_id']): row['id'] for row in template
                 if row['kind'] in _RELATIONSHIP_KINDS}
    recorded = [row for row in template if row['kind'] not in _RELATIONSHIP_KINDS]
    live = []
    for source in graph.characters.values():
        for kind, edges in (('social', graph._outgoing_relationships(source)),
                            ('partner', graph._outgoing_partner_edges(source))):
            for target, edge in edges:
                source_id, target_id = actor_ids[source.uuid], actor_ids[target.uuid]
                link = (kind, source_id, target_id)
                identifier = edge.get(_RELATIONSHIP_ID) or saved_ids.get(link)
                if identifier is None:
                    identifier = str(runtime_uuid('relationships', repr(link)))
                path = f'relationships[{identifier!r}].state'
                state = (_capture_social_state(edge, path) if kind == 'social'
                         else deepcopy(edge['state']))
                live.append(dict(id=identifier, kind=kind, source_id=source_id, target_id=target_id, state=state))
    return recorded + sorted(live, key=lambda row: (row['source_id'], row['target_id'], row['kind']))


def _restore_relationships(records, actors, graph):
    """Install supported records as directed edges on the candidate world."""
    for row in records:
        kind, identifier = row['kind'], row['id']
        if kind not in _RELATIONSHIP_KINDS:
            continue
        path = f'relationships[{identifier!r}]'
        source, target = actors[row['source_id']], actors[row['target_id']]
        key = 'character_character' if kind == 'social' else graph.PARTNER_EDGE
        if source is target or graph.G.has_edge(source, target, key=key):
            _fail(path, 'expected one relationship per kind and distinct, directed actor pair')
        if kind == 'social':
            state = _restore_social_state(row['state'], f'{path}.state')
            state['type'] = key
            graph.G.add_edge(source, target, key=key)
            graph.G[source][target][key].update(state)
        else:
            try:
                graph.set_character_partner(source, target, state=row['state'])
            except ValueError as error:
                _fail(f'{path}.state.exclusive', str(error))
        graph.G[source][target][key][_RELATIONSHIP_ID] = identifier


def restore_actors(document, *, time_manager, memory_mode='basic') -> RestoredActors:
    """Stage real actors and plan records. No live controller or globals are installed."""
    if not isinstance(time_manager, GameTimeManager) or memory_mode != 'basic':
        raise ValueError('Actor staging requires a candidate GameTimeManager and basic memory')
    world = restore_world(document)
    graph = world.graph
    actions = ActionSystem(graph_manager=graph)
    actions.setup_actions()
    references = EntityReferences(graph)
    for kind, objects in (('locations', world.locations), ('buildings', world.buildings),
                          ('items', world.ground_items)):
        for identifier, entity in objects.items():
            references.add(kind, identifier, entity)
    known_uuids = {str(runtime_uuid(kind, row['id'])) for kind in ('locations', 'buildings', 'items')
                   for row in document['world'][kind]}
    known_uuids.update(str(runtime_uuid('actors', row['id'])) for row in document['actors'])
    actors = {}
    jobs = JobManager()
    balances = {entry['actor_id']: entry['balance_cents'] for entry in document['economy']['accounts']}
    for row in document['actors']:
        identifier = row['id']
        path = f'actors[{identifier!r}]'
        try:
            if row['name'] in known_uuids or row['name'] in graph.characters:
                _fail(f'{path}.name', 'actor name is duplicated or shadows a runtime identity')
            balance = _runtime_real(row['state'].get('wealth_money'), f'{path}.state.wealth_money')
            try:
                matches_account = credit_cents(balance) == balances[identifier]
            except ValueError as error:
                _fail(f'{path}.state.wealth_money', str(error))
            if not matches_account:
                _fail(f'{path}.state.wealth_money', 'balance disagrees with the saved economy account')
            stacks = {}
            for item_record in world.inventory_items[identifier]:
                item_id = item_record['id']
                item = _restore_stack(item_record, f'{path}.inventory[{item_id!r}]', actions)
                if item.name in known_uuids:
                    _fail(f'{path}.inventory[{item_id!r}].name', 'item name shadows a runtime identity')
                # Inventory owns these stacks. Only ground stacks enter the world registry.
                references.add('items', item_id, item)
                stacks[item_id] = item
            actor = _restore_actor(row, world, references, stacks, actions, time_manager, jobs, memory_mode)
            graph.add_character_node(actor)
            if graph.resolve_node(actor.uuid, 'character') is not actor or graph.characters.get(actor.name) is not actor:
                _fail(path, 'actor registration failed')
            node = graph.G.nodes[actor]
            node.update(skills=actor.skills, site=actor.site, home=actor.home,
                        work_shifts_completed=actor.work_shifts_completed)
            if hasattr(actor, 'safety'):
                node['safety'] = actor.safety
            node.update({slot: getattr(actor, slot) for slot in _EQUIPMENT if hasattr(actor, slot)})
            actors[identifier] = actor
            references.add('actors', identifier, actor)
        except SnapshotFormatError:
            raise
        except Exception as error:
            raise SnapshotFormatError(f'{path}: failed to restore actor: {error}') from error

    for row in document['actors']:
        actor = actors[row['id']]
        for index, saved in enumerate(row['goals']):
            path = f"actors[{row['id']!r}].goals[{index}]"
            priority = _runtime_real(saved.get('priority'), f'{path}.priority')
            goal = restore_goal(saved.get('goal'), actor, references, f'{path}.goal')
            if not callable(getattr(goal, 'evaluate_utility_function', None)):
                _fail(f'{path}.goal', 'actor goals require a supported utility evaluator')
            actor.goals.append((priority, goal))
        actor.post_init()
    for building_id, actor_id in world.owner_ids.items():
        world.buildings[building_id].set_owner(actors[actor_id])

    _restore_relationships(document['relationships'], actors, graph)
    active = {identifier: actors[identifier] for identifier in document['active_actor_ids']}
    strategy = StrategyManager(graph_manager=graph, use_llm=False)
    plans = restore_plans(document['plans'], active, strategy, references)
    latest_arrival = max(
        (entry['arrival'] for record in plans.values()
         for entry in (record['active'], *record['pending']) if entry is not None), default=0,
    )
    clock = document['clock']
    request_counter = clock.get('plan_request_counter', latest_arrival)
    _integer(request_counter, 'clock.plan_request_counter')
    if request_counter < latest_arrival:
        _fail('clock.plan_request_counter', 'counter precedes a saved execution')
    deferred = [row for row in document['relationships'] if row['kind'] not in _RELATIONSHIP_KINDS]
    return RestoredActors(world, actors, tuple(active.values()), plans, time_manager, actions, strategy,
                          deepcopy(deferred), deepcopy(document['economy']),
                          _runtime_real(clock['elapsed_seconds'], 'clock.elapsed_seconds'), request_counter)
