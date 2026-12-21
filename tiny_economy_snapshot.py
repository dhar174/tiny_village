"""Capture and install settled economy state using the native graph and building manager."""
from itertools import chain

from tiny_building_manager import ResourcePool
from tiny_economic_simulation import EconomicSimulation, VillageEconomyTerms, credit_cents
from tiny_items import FoodItem
from tiny_snapshot import _fail, _integer, _object, _text
from tiny_world_restore import _boolean, _position, _runtime_real, runtime_uuid


_SLOT_FIELDS = ('last_meal_slot', 'last_village_purchase_slot')
_WAGE_FIELDS = ('work_wages_received', 'work_wages_credited')
_OUTPUT_FIELDS = ('work_goods', 'work_services')
_ACTORS = ('employer_id', 'market_id')
_PLACES = ('workshop', 'market')
_PRICES = ('wage', 'meal_price')
_ENERGY = ('work_energy_minimum', 'meal_energy_gain')


def _elapsed(value, path):
    value = _runtime_real(value, path)
    if value < 0:
        _fail(path, 'expected nonnegative logical time')
    return value


def _count(value, path, *, minimum=0):
    # Existing action effects can write an integral float through a "set:" value.
    value = _runtime_real(value, path)
    if value < minimum or value != int(value):
        _fail(path, f'expected an integer at least {minimum}')
    return int(value)


def _money(value, path):
    try:
        return credit_cents(value)
    except (ValueError, OverflowError) as error:
        _fail(path, str(error))


def _receipts(state, path, meal_slot):
    result = {}
    for field in _SLOT_FIELDS:
        where = f'{path}.{field}'
        slot = _count(state.get(field, -1), where, minimum=-1)
        if meal_slot is not None and slot > meal_slot:
            _fail(where, 'slot is later than the saved economy clock')
        result[field] = slot
    for field in _WAGE_FIELDS:
        value = state.get(field, 0)
        _money(value, f'{path}.{field}')
        result[field] = value
    result['meals_consumed'] = _count(state.get('meals_consumed', 0), f'{path}.meals_consumed')
    for field in _OUTPUT_FIELDS:
        totals = _object(state.get(field, {}), f'{path}.{field}')
        result[field] = {_text(name, f'{path}.{field}'): _count(amount, f'{path}.{field}.{name}')
                         for name, amount in totals.items()}
    return result


def _verify_work_slot(work_slot, economy, actor_id):
    if work_slot > economy.work_slot:
        _fail(f'actors[{actor_id!r}].state.last_work_slot', 'slot is later than the saved economy clock')


def _terms(record, actor_uuids):
    path = 'economy.village_terms'
    record = _object(record, path)
    terms = {}
    for field in _ACTORS:
        identifier = _text(record.get(field), f'{path}.{field}')
        if identifier not in actor_uuids:
            _fail(f'{path}.{field}', 'unknown actor')
        terms[field] = actor_uuids[identifier]
    for field in _PLACES:
        where = f'{path}.{field}'
        terms[field] = tuple(_runtime_real(axis, where) for axis in _position(record.get(field), where))
    for field in _PRICES:
        where = f'{path}.{field}'
        value = record.get(field)
        cents = _money(value, where)
        if field == 'meal_price' and cents == 0:
            _fail(where, 'expected a positive meal price')
        terms[field] = value
    for field in _ENERGY:
        where = f'{path}.{field}'
        value = _runtime_real(record.get(field), where)
        if not 0 <= value <= 100:
            _fail(where, 'expected a value from 0 to 100')
        terms[field] = value
    return VillageEconomyTerms(**terms)


def _has_legacy_receipts(payload):
    marked = _boolean(payload.get('legacy_receipts', False), 'economy.legacy_receipts')
    return marked or 'elapsed_seconds' not in payload


def capture_economy(document, controller, actor_ids, entities):
    """Refresh the economy and live resource pools on a detached v1 document."""
    payload = document['economy']
    economy = controller.economic_simulation
    payload['elapsed_seconds'] = _elapsed(economy.elapsed, 'economy.elapsed_seconds')
    payload.pop('legacy_receipts', None)
    planning_time = document['clock']['elapsed_seconds']
    original = getattr(controller, '_restored_economy', None)
    legacy_receipts = original is not None and _has_legacy_receipts(original)
    future_receipts = False
    meal_slot = None if legacy_receipts else economy.meal_slot
    terms = economy.village_terms
    if terms is None:
        payload.pop('village_terms', None)
    else:
        saved = {}
        for field in _ACTORS:
            identifier = actor_ids.get(getattr(terms, field))
            if identifier is None:
                _fail(f'economy.village_terms.{field}', 'actor is absent from the snapshot')
            saved[field] = identifier
        saved.update({field: list(getattr(terms, field)) for field in _PLACES})
        saved.update({field: getattr(terms, field) for field in (*_PRICES, *_ENERGY)})
        _terms(saved, {saved_id: uid for uid, saved_id in actor_ids.items()})
        payload['village_terms'] = saved

    old_accounts = {row['actor_id']: row for row in payload['accounts']}
    accounts = []
    for actor in controller.graph_manager.characters.values():
        identifier = actor_ids[actor.uuid]
        path = f'economy.accounts[{identifier!r}]'
        native = controller.graph_manager.get_character_state(actor)
        if not legacy_receipts:
            _verify_work_slot(native['last_work_slot'], economy, identifier)
        account = old_accounts.get(identifier, {'actor_id': identifier, 'state': {}})
        account['balance_cents'] = _money(native['wealth_money'], f'{path}.balance_cents')
        state = dict(account['state'])
        # The actor record already owns the work slot, even if the template has a stale copy.
        state.pop('last_work_slot', None)
        receipts = _receipts(native, f'{path}.state', meal_slot)
        if (native['last_work_slot'] > economy.work_slot
                or any(receipts[field] > economy.meal_slot for field in _SLOT_FIELDS)):
            future_receipts = True
        state.update(receipts)
        account['state'] = state
        accounts.append(account)
    payload['accounts'] = accounts

    production_after_clock = _capture_production(document, controller, entities, legacy_receipts)
    if legacy_receipts and (future_receipts or production_after_clock):
        if economy.elapsed == planning_time:
            payload.pop('elapsed_seconds')
        else:
            # Keep the independent clock and carry the legacy guards until both clocks catch up.
            payload['legacy_receipts'] = True


def _capture_production(document, controller, entities, legacy_receipts):
    manager = controller.building_manager
    buildings = controller._production_buildings()
    native_keys = {controller._production_building_id(building) for building in buildings}
    native_keys.update(str(building.uuid) for (kind, _), building in entities.objects.items() if kind == 'buildings')
    live_names = {building['name'] for building in buildings
                  if isinstance(building, dict) and not building.get('uuid') and type(building.get('name')) is str}
    canonical_keys = {runtime_uuid('buildings', key): key for key in native_keys}
    if len(canonical_keys) != len(native_keys):
        _fail('economy.production', 'live production keys collide after UUID normalization')
    matched_keys = set()
    payload = document['economy']
    production = {row['building_id']: row for row in payload['production']}
    for row in document['world']['buildings']:
        identifier = row['id']
        key = canonical_keys.get(runtime_uuid('buildings', identifier))
        name = row['state'].get('name')
        if key is None and type(name) is str and name in live_names:
            key = name
        if key is None:
            continue  # The template may supply a building absent from the live controller.
        if key in matched_keys:
            _fail(f'economy.production[{identifier!r}]', 'saved buildings share a live production key')
        matched_keys.add(key)
        resources = manager.get_building_resources(key)
        entry = production.setdefault(identifier, {'building_id': identifier, 'state': {}})
        record = dict(entry['state'])
        entry['state'] = record
        row['state'] = dict(row['state'])
        if resources is None:
            record['registered'] = False
            # World staging expects a complete pool. The registration marker discards it on restore.
            row['state']['resources'] = ResourcePool().to_dict()
        else:
            for field, amount in resources.items():
                _integer(amount, f'world.buildings[{identifier!r}].state.resources.{field}')
            row['state']['resources'] = resources
            record.pop('registered', None)
        record['last_production_tick'] = manager.last_production_tick.get(key, 0)
    planning_time = document['clock']['elapsed_seconds']
    after_clock = False
    for identifier, record in production.items():
        _, tick = _production_receipt(record['state'], None if legacy_receipts else planning_time, identifier)
        if tick > planning_time:
            after_clock = True
    payload['production'] = list(production.values())
    return after_clock


def _production_receipt(state, planning_time, building_id):
    path = f'economy.production[{building_id!r}].state'
    registered = _boolean(state.get('registered', True), f'{path}.registered')
    tick = _elapsed(state.get('last_production_tick', 0), f'{path}.last_production_tick')
    if not registered and tick:
        _fail(f'{path}.last_production_tick', 'unregistered building has a production receipt')
    if planning_time is not None and tick > planning_time:
        _fail(f'{path}.last_production_tick', 'production is later than the saved controller tick')
    return registered, tick


def restore_economy(payload, world, actors, planning_time):
    """Install validated receipts on the isolated candidate before exposing any offers."""
    graph = world.graph
    economy = EconomicSimulation(graph)
    economy.advance(_elapsed(payload.get('elapsed_seconds', planning_time), 'economy.elapsed_seconds'))
    legacy_receipts = _has_legacy_receipts(payload)
    if 'village_terms' in payload:
        economy.village_terms = _terms(payload['village_terms'], {key: actor.uuid for key, actor in actors.items()})

    for row in payload['accounts']:
        actor = actors[row['actor_id']]
        if not legacy_receipts:
            _verify_work_slot(actor.last_work_slot, economy, row['actor_id'])
        path = f"economy.accounts[{row['actor_id']!r}].state"
        # Older v1 writers could carry receipts over from a template while replacing
        # the controller clock. Preserve their typed guards against duplicate effects.
        receipts = _receipts(row['state'], path, None if legacy_receipts else economy.meal_slot)
        graph.G.nodes[actor].update(receipts)
        for field, value in receipts.items():
            setattr(actor, field, value)

    manager = world.building_manager
    for row in payload['production']:
        identifier = row['building_id']
        building_id = str(world.buildings[identifier].uuid)
        registered, tick = _production_receipt(
            row['state'], None if legacy_receipts else planning_time, identifier)
        if registered:
            manager.last_production_tick[building_id] = tick
        else:
            manager.building_resources.pop(building_id)
    graph.economic_simulation = economy
    if economy.village_terms is not None:
        # Staged stacks built their default Eat action before the market was bound.
        stocks = chain(world.ground_items.values(), *(actor.inventory.get_food_items() for actor in actors.values()))
        for item in stocks:
            if isinstance(item, FoodItem):
                item._refresh_default_eat_interaction()
