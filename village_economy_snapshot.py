"""Portable file boundary for the bounded village economy episode."""
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timedelta
import os
from pathlib import Path
from random import Random
import stat

from tiny_actor_goals import _tile, pack_data, unpack_data
from tiny_actor_restore import _capture_stack
from tiny_building_manager import ResourcePool
from tiny_buildings import House
from tiny_economic_simulation import VILLAGE_PLAN_SOURCE, VILLAGE_START, VillageEconomyTerms
from tiny_event_snapshot import capture_events, restore_events, saved_datetime
from tiny_gameplay_controller import GameplayController
from tiny_memories import Memory
from tiny_snapshot import (
    SNAPSHOT_FORMAT, SNAPSHOT_VERSION, SnapshotFormatError, _array, _fail, _integer,
    _object, _text, decode_snapshot, encode_snapshot, write_snapshot,
)
from tiny_time_manager import GameTimeManager
from tiny_world_restore import _runtime_real
from village_economy_scenario import HOME, MARKET, SCENARIO, SEED, TICKS, VILLAGERS, WORKSHOP, Objective, _stable_id

MAX_PORTABLE_SNAPSHOT_BYTES = 64 * 1024 * 1024
# These limits bound eager Action construction during the village-only restore.
# The fixture's 4-by-4 route catalog has at most 24 edges per request.
MAX_PORTABLE_PENDING_REQUESTS = 64
MAX_PORTABLE_ACTIONS_PER_ENTRY = 64
MAX_PORTABLE_ACTIONS = 2048


class VillageClock(GameTimeManager):
    def __init__(self, elapsed, tick):
        super().__init__(self)
        self.elapsed = elapsed
        self.logical_tick = tick
        self.logical_now()

    def logical_now(self):
        try:
            return VILLAGE_START + timedelta(minutes=5 * self.elapsed())
        except OverflowError:
            _fail('clock.elapsed_seconds', 'logical time is outside the village calendar')

    def to_dict(self):
        return {'calendar': {'game_time': self.logical_now().isoformat()},
                'scheduled_behaviors': [behavior.to_dict() for behavior in self.scheduled_behaviors]}

    def get_game_time(self):
        return self.logical_now()

    def get_game_time_string(self):
        return self.get_game_time().strftime('%Y-%m-%d %H:%M:%S')


def _world(episode):
    controller = episode.controller
    graph = episode.graph
    locations = {str(site.uuid): site for site in graph.locations.values()}
    buildings = {building.uuid: building for building in (*controller._production_buildings(), episode.house)}
    rows = []
    for identifier, site in locations.items():
        state = {key: getattr(site, key) for key in (
            'name', 'security', 'threat_level', 'popularity', 'accessible', 'visit_count', 'activities_available',
        )}
        state.update(position=[site.x, site.y], size=[site.width, site.height])
        rows.append(dict(id=identifier, kind=getattr(site, 'kind', 'location'), state=state))
    lots = []
    for identifier, building in buildings.items():
        location = str(building.location.uuid)
        if locations.get(location) is not building.location:
            _fail(f'world.buildings[{identifier!s}]', 'missing canonical building location')
        state = {key: getattr(building, key) for key in ('name', 'height', 'stories', 'num_rooms', 'address', 'condition')}
        if isinstance(building, House):
            state['house'] = {key: getattr(building, key) for key in (
                'bedrooms', 'bathrooms', 'beauty_value', 'price', 'shelter_value',
            )}
        state['owner_id'] = None if building.owner is None else str(building.owner.uuid)
        state['resources'] = controller.building_manager.get_building_resources(str(identifier)) or ResourcePool().to_dict()
        lots.append(dict(id=str(identifier), kind=building.building_type, location_id=location, state=state))
    ground = []
    for item in graph.objects.values():
        placement = [loc for loc, _, edge in graph.G.in_edges(item, data=True)
                     if edge.get('type') == 'location_item' and edge.get('item_at_location')]
        if not placement:
            continue
        path = f'world.items[{item.uuid!s}]'
        if len(placement) != 1 or str(placement[0].uuid) not in locations:
            _fail(path, 'expected one canonical ground placement')
        record = _capture_stack(item, str(item.uuid), path)
        if not placement[0].contains_point(*item.coordinates_location):
            _fail(path, 'ground stack is outside its site')
        record['location_id'] = str(placement[0].uuid)
        ground.append(record)
    restored = getattr(controller, '_restored_world', None)
    if restored is None:
        grid = dict(width=max(site.x + site.width for site in locations.values()),
                    height=max(site.y + site.height for site in locations.values()), terrain=[])
    else:
        grid = dict(width=restored.width, height=restored.height,
                    terrain=[[x, y, cost] for (x, y), cost in restored.terrain.items()])
    return dict(map=grid, locations=rows, buildings=lots, items=ground), locations


def _memory_rows(episode):
    result = []
    identities = {}
    for actor in episode.accounts.values():
        manager = actor.memory_manager
        if manager.mode != 'basic':
            _fail('memory', 'portable village saves require basic memory')
        flat = manager.flat_access
        for field in ('common_memories', 'repetitive_memories', 'urgent_query_memories', 'specific_memories'):
            if getattr(flat, field):
                _fail(f'memory.{field}', 'this basic-memory store is not supported by portable saves')
        records = {}
        entries = [(memory, 'recent_index', index) for index, memory in enumerate(flat.recent_memories)]
        entries += [(memory, 'importance_index', index)
                    for index, (_, memory) in enumerate(flat.most_importance_memories)]
        for memory, field, index in entries:
            if type(memory) is not Memory:
                _fail('memory', 'expected a plain Memory record')
            identifier = _text(getattr(memory, 'snapshot_id', None), 'memory.id')
            prior = identities.setdefault(identifier, memory)
            if prior is not memory:
                _fail(f'memory[{identifier!r}]', 'distinct memories share an ID')
            if identifier not in records:
                created = memory.creation_time
                accessed = memory.last_access_time
                if not all(isinstance(value, datetime) and value.tzinfo is None
                           for value in (created, accessed)):
                    _fail(f'memory[{identifier!r}]', 'memory timestamps must be local datetimes')
                tick = getattr(memory, 'snapshot_tick', max(0, (created - VILLAGE_START) // timedelta(minutes=5)))
                _integer(tick, f'memory[{identifier!r}].tick')
                if tick > episode.tick:
                    _fail(f'memory[{identifier!r}].tick', 'record is later than the episode tick')
                metadata = dict(creation_time=created.isoformat(), last_access_time=accessed.isoformat(),
                                importance=_runtime_real(memory.importance_score, f'memory[{identifier!r}].importance'))
                if hasattr(memory, 'emotional_impact'):
                    metadata['emotional_impact'] = _runtime_real(memory.emotional_impact,
                                                                  f'memory[{identifier!r}].emotional_impact')
                records[identifier] = dict(id=identifier, actor_id=str(actor.uuid), tick=tick,
                                           text=memory.description, state=metadata)
            metadata = records[identifier]['state']
            if field in metadata:
                _fail(f'memory[{identifier!r}]', 'memory occurs twice in one queue')
            metadata[field] = index
            if field == 'importance_index':
                metadata['rank_weight'] = _runtime_real(flat.most_importance_memories[index][0],
                                                        f'memory[{identifier!r}].rank_weight')
        result.extend(records.values())
    return result


def _restore_memory(rows, actors, tick):
    recent, ranked = defaultdict(dict), defaultdict(dict)
    for row in rows:
        path = f"memory[{row['id']!r}].state"
        if row['tick'] > tick:
            _fail(path, 'record is later than the saved episode tick')
        state = row['state']
        importance = _runtime_real(state.get('importance'), f'{path}.importance')
        memory = Memory(row['text'], saved_datetime(state.get('creation_time'), path), importance)
        memory.snapshot_id = row['id']
        memory.snapshot_tick = row['tick']
        memory.last_access_time = saved_datetime(state.get('last_access_time'), path)
        if 'emotional_impact' in state:
            memory.emotional_impact = _runtime_real(state['emotional_impact'], f'{path}.emotional_impact')
        if not {'recent_index', 'importance_index'} & state.keys():
            _fail(path, 'memory has no recall queue')
        actor_id = row['actor_id']
        for key, entries in (('recent_index', recent[actor_id]), ('importance_index', ranked[actor_id])):
            if key in state:
                index = state[key]
                _integer(index, f'{path}.{key}')
                if index in entries:
                    _fail(f'{path}.{key}', 'duplicate recall position')
                entries[index] = (memory if key == 'recent_index' else
                                  (_runtime_real(state.get('rank_weight'), f'{path}.rank_weight'), memory))
    for actor_id, actor in actors.items():
        flat = actor.memory_manager.flat_access
        for entries, target, limit in ((recent[actor_id], flat.recent_memories, flat.recent_memories.maxlen),
                                       (ranked[actor_id], flat.most_importance_memories, 10)):
            if len(entries) > limit or set(entries) != set(range(len(entries))):
                _fail(f'memory[{actor_id!r}]', 'invalid recall order or capacity')
            if entries is ranked[actor_id]:
                weights = [entries[index][0] for index in range(len(entries))]
                if any(left > right for left, right in zip(weights, weights[1:])):
                    _fail(f'memory[{actor_id!r}]', 'importance ranking is not ordered')
            target.extend(entries[index] for index in range(len(entries)))


def _save_episode(episode, path):
    controller = episode.controller
    if episode._stepping or episode._closed or controller._runtime_halted():
        _fail('scenario', 'save requires an open episode between completed updates')
    if controller.gametime_manager.get_scheduled_behaviors():
        _fail('clock', 'scheduled Python callbacks cannot be saved')
    if episode.snapshot() != episode.turn_state:
        _fail('scenario.state', 'economy is outside a settled turn boundary')
    world, locations = _world(episode)
    version, internal, cached = episode.rng.getstate()
    state = dict(current_weather=_text(controller.weather_system.get('current_weather'), 'scenario.state.current_weather'),
                 weather_temperature=_runtime_real(controller.weather_system.get('temperature'),
                                                   'scenario.state.weather_temperature'),
                 initial=episode.initial, trace=episode.trace, progress=episode.progress,
                 blocked=episode.blocked, turn_actors=episode.turn_actors, rng_initial=episode.rng_initial,
                 startup_event=episode.event.snapshot_id, home_id=str(episode.house.uuid),
                 sites={label: str(episode.locations[point].uuid) for label, point in _SITES.items()},
                 objectives={key: None if goal is None else asdict(goal)
                             for key, goal in episode.objectives.items()},
                 plan_request_receipts=list(controller.plan_request_receipts),
                 game_statistics=controller.game_statistics, game_state=getattr(controller, 'game_state', {}))
    for key, actor in episode.actors.items():
        record = controller._plan_records.get(actor.uuid)
        active = record['active'] if record else None
        if active is not None and active['phase'] in {'READY', 'RUNNING', 'RECOVERING', 'BLOCKED'}:
            state['objectives'][key] = asdict(Objective.from_goal(active['request'].goal))
    planning = dict(action_interval_seconds=controller._action_interval,
                    retry_cooldown_seconds=controller._retry_cooldown,
                    max_recovery_attempts=controller._max_recovery_attempts,
                    max_pending_requests=controller._max_pending_requests)
    document = dict(format=SNAPSHOT_FORMAT, schema_version=SNAPSHOT_VERSION,
                    scenario=dict(id=SCENARIO, finished=episode.finished, config=dict(
                        seed=SEED, inputs=episode.inputs, planning=planning), state=pack_data(state, 'scenario.state')),
                    clock=dict(tick=episode.tick, elapsed_seconds=controller._planning_time),
                    world=world, actors=[], active_actor_ids=[], relationships=[], plans=[],
                    economy=dict(accounts=[], production=[]), events=capture_events(
                        controller, locations, {row['id'] for row in world['items']}),
                    rng={'episode': dict(algorithm='MT19937', state=[version, list(internal), cached])},
                    memory=_memory_rows(episode))
    document = controller.capture_actor_snapshot(document)
    _scenario(document)
    # Exercise the same adapter checks as load before replacing a usable file.
    # The candidate has isolated services and is never published to the caller.
    encoded = encode_snapshot(document)
    if len(encoded) > MAX_PORTABLE_SNAPSHOT_BYTES:
        _fail('snapshot', 'portable save exceeds the supported file size')
    candidate = _load_document(type(episode), decode_snapshot(encoded))
    candidate.close()
    write_snapshot(path, document)


def save_episode(episode, path):
    try:
        _save_episode(episode, path)
    except RecursionError as error:
        raise SnapshotFormatError('Snapshot data is too deeply nested to save') from error


_OBJECTIVE_KINDS = {('coordinates_location', 'eq'), ('energy', 'ge'), ('hunger_level', 'le'),
                    ('wealth_money', 'le'), ('wealth_money', 'ge')}
_SITES = {'home': HOME, 'workshop': WORKSHOP, 'market': MARKET}
_ACTIVE = tuple(key for key, *_ in VILLAGERS)
_ROLES = ('employer', 'market', *_ACTIVE)
_INPUTS = {'market_meals', 'employer_credits', 'bob_credits'}
_PLANNING = {'action_interval_seconds', 'retry_cooldown_seconds', 'max_recovery_attempts', 'max_pending_requests'}


def _objective_target(attribute, value, path):
    if attribute == 'coordinates_location':
        x, y = _tile(value, path)
        if not HOME[0] <= x <= MARKET[0] or not HOME[1] <= y <= WORKSHOP[1]:
            _fail(path, 'target is outside the village')
        return x, y
    target = _runtime_real(value, path)
    if target < 0 or (attribute in ('energy', 'hunger_level') and target > 100):
        _fail(path, 'target is outside the supported range')
    return target


def _scenario(document):
    scenario = document['scenario']
    if scenario['id'] != SCENARIO:
        _fail('scenario.id', f'expected {SCENARIO}')
    tick = document['clock']['tick']
    if tick > TICKS or scenario['finished'] != (tick == TICKS):
        _fail('scenario.finished', 'Finished flag disagrees with episode tick')
    for elapsed, path in ((document['clock']['elapsed_seconds'], 'clock.elapsed_seconds'),
                          (document['economy'].get('elapsed_seconds'), 'economy.elapsed_seconds')):
        if _runtime_real(elapsed, path) < tick:
            _fail(path, 'elapsed time is earlier than the number of completed episode ticks')
    config = scenario['config']
    if type(config.get('seed')) is not int or config['seed'] != SEED:
        _fail('scenario.config.seed', f'expected {SEED}')
    inputs = _object(config.get('inputs'), 'scenario.config.inputs')
    planning = _object(config.get('planning'), 'scenario.config.planning')
    if set(inputs) != _INPUTS or set(planning) != _PLANNING:
        _fail('scenario.config', 'missing or unsupported configuration field')
    for key, value in inputs.items():
        _integer(value, f'scenario.config.inputs.{key}')
    ids = {key: str(_stable_id(key)) for key in _ROLES}
    if ({row['id'] for row in document['actors']} != set(ids.values())
            or document['active_actor_ids'] != [ids[key] for key in _ACTIVE]):
        _fail('active_actor_ids', 'actor IDs or roster disagree with village roles')
    map_data = _object(document['world'].get('map'), 'world.map')
    width, height = map_data.get('width'), map_data.get('height')
    _integer(width, 'world.map.width')
    _integer(height, 'world.map.height')
    for row in document['actors']:
        path = f"actors[{row['id']!r}].position"
        x, y = _tile(row['position'], path)
        if (x >= width or y >= height or not HOME[0] <= x <= MARKET[0]
                or not HOME[1] <= y <= WORKSHOP[1]):
            _fail(path, 'actor position is outside the saved map')
    action_count = 0
    for row in document['plans']:
        path = f"plans[{row['actor_id']!r}]"
        data = row['state']
        pending = _array(data.get('pending'), f'{path}.pending')
        if len(pending) > MAX_PORTABLE_PENDING_REQUESTS:
            _fail(f'{path}.pending', 'portable request queue exceeds its supported capacity')
        for entry in [data.get('active'), *pending]:
            if entry is None:
                continue
            entry = _object(entry, path)
            if entry.get('source') != VILLAGE_PLAN_SOURCE:
                _fail(path, 'expected a village scenario request')
            request = _object(entry.get('request'), f'{path}.request')
            actions = _array(entry.get('actions'), f'{path}.actions')
            extras = _array(request.get('extra_actions'), f'{path}.request.extra_actions')
            failed = entry.get('failed_action')
            if max(len(actions), len(extras)) > MAX_PORTABLE_ACTIONS_PER_ENTRY:
                _fail(path, 'portable action list exceeds its supported capacity')
            action_count += len(actions) + len(extras) + (failed is not None)
            if action_count > MAX_PORTABLE_ACTIONS:
                _fail('plans', 'portable action records exceed their supported capacity')
            if (any(type(action) is not dict for action in (*actions, *extras))
                    or failed is not None and type(failed) is not dict):
                _fail(path, 'expected a typed village action')
            if _runtime_real(entry.get('blocked_at', 0), f'{path}.blocked_at') > document['clock']['elapsed_seconds']:
                _fail(path, 'blocked time is later than the saved clock')
    if set(document['rng']) != {'episode'}:
        _fail('rng', 'expected the episode random stream')
    state = unpack_data(scenario['state'], 'scenario.state')
    return tick, inputs, planning, ids, state


def _bind(episode, document, ids, state):
    controller = episode.controller
    world = controller._restored_world
    actors = {str(actor.uuid): actor for actor in episode.graph.characters.values()}
    episode.accounts = {key: actors[identity] for key, identity in ids.items()}
    episode.actors = {key: episode.accounts[key] for key in _ACTIVE}
    episode.ids = {actor.uuid: key for key, actor in episode.accounts.items()}
    episode.economy = controller.economic_simulation
    episode.terms = episode.economy.village_terms
    if episode.terms != VillageEconomyTerms(episode.accounts['employer'].uuid, episode.accounts['market'].uuid,
                                          WORKSHOP, MARKET):
        _fail('economy.village_terms', 'terms disagree with the approved village')
    sites = _object(state.get('sites'), 'scenario.state.sites')
    episode.locations = {}
    for label, point in _SITES.items():
        site = world.locations.get(_text(sites.get(label), f'scenario.state.sites.{label}'))
        if site is None or site.coordinates_location != point:
            _fail(f'scenario.state.sites.{label}', 'site disagrees with the approved village')
        episode.locations[point] = site
    episode.house = world.buildings.get(_text(state.get('home_id'), 'scenario.state.home_id'))
    if (not isinstance(episode.house, House)
            or episode.house.location is not episode.locations[HOME]
            or any(actor.home is not episode.house for actor in actors.values())):
        _fail('scenario.state.home_id', 'expected the shared village home')
    events = restore_events(document['events'], controller, actors, world.locations, world.ground_items)
    episode.event = events.get(_text(state.get('startup_event'), 'scenario.state.startup_event'))
    handler = controller.event_handler
    sequence = None if episode.event is None else handler._enqueue_order.get(id(episode.event))
    receipt = f'{sequence}:{VILLAGE_START.isoformat()}'
    if (episode.event is None or episode.event.snapshot_id != str(_stable_id('event/scenario_started'))
            or episode.event.type != 'scenario_started' or episode.event.date != VILLAGE_START
            or episode.event.trigger_count != 1 or episode.event.last_triggered != VILLAGE_START
            or episode.event._last_attempted_slot != VILLAGE_START or not handler.occurrence_history.get(receipt)
            or episode.event not in handler.active_events or handler.processed_events.count(episode.event) != 1):
        _fail('scenario.state.startup_event', 'expected one settled scenario start')
    _restore_memory(document['memory'], actors, episode.tick)
    episode.initial = _object(state.get('initial'), 'scenario.state.initial')
    if set(episode.initial) != set(_ROLES):
        _fail('scenario.state.initial', 'initial state disagrees with village roles')
    episode.trace = _array(state.get('trace'), 'scenario.state.trace')
    episode.turn_actors = _array(state.get('turn_actors'), 'scenario.state.turn_actors')
    if episode.turn_actors != [key for key in _ACTIVE if key in episode.turn_actors]:
        _fail('scenario.state.turn_actors', 'invalid turn order')
    episode.progress = _object(state.get('progress'), 'scenario.state.progress')
    if set(episode.progress) != set(_ACTIVE):
        _fail('scenario.state.progress', 'expected one progress tick per active actor')
    for key, tick in episode.progress.items():
        _integer(tick, f'scenario.state.progress.{key}')
        if tick > episode.tick:
            _fail(f'scenario.state.progress.{key}', 'progress is later than the saved episode tick')
    episode.blocked = _object(state.get('blocked'), 'scenario.state.blocked')
    for key, reason in episode.blocked.items():
        if key not in episode.actors:
            _fail('scenario.state.blocked', 'unknown actor')
        _text(reason, f'scenario.state.blocked.{key}')
    episode.objectives = {}
    for key, data in _object(state.get('objectives'), 'scenario.state.objectives').items():
        if key not in episode.actors:
            _fail('scenario.state.objectives', 'unknown actor')
        if data is not None:
            path = f'scenario.state.objectives.{key}'
            data = _object(data, path)
            if set(data) != {'name', 'reason', 'attribute', 'target', 'operator'}:
                _fail(path, 'expected the supported objective fields')
            data = dict(data)
            _text(data.get('name'), f'{path}.name')
            _text(data.get('reason'), f'{path}.reason')
            if (data.get('attribute'), data.get('operator')) not in _OBJECTIVE_KINDS:
                _fail(path, 'unsupported village objective')
            data['target'] = _objective_target(data['attribute'], data.get('target'), f'{path}.target')
        episode.objectives[key] = None if data is None else Objective(**data)
    for key, actor in episode.actors.items():
        record = controller._plan_records.get(actor.uuid)
        if record is None:
            continue
        active = record['active']
        for execution in (active, *record['pending']):
            if execution is None:
                continue
            goal = execution['request'].goal
            path = f'plans[{actor.uuid!s}].request.goal'
            if not callable(getattr(goal, 'iter_completion_conditions', None)):
                _fail(path, 'expected a village completion condition')
            conditions = tuple(goal.iter_completion_conditions())
            if (len(conditions) != 1 or conditions[0].target is not actor or goal.target is not actor
                    or (conditions[0].attribute, conditions[0].operator) not in _OBJECTIVE_KINDS):
                _fail(path, 'expected one supported village completion condition for this actor')
            _objective_target(conditions[0].attribute, conditions[0].satisfy_value, f'{path}.target')
        if (active is not None and active['phase'] in {'READY', 'RUNNING', 'RECOVERING', 'BLOCKED'}
                and episode.objectives.get(key) != Objective.from_goal(active['request'].goal)):
            _fail(f'scenario.state.objectives.{key}', 'active village plan requires its matching objective')
    episode.rng_initial = _text(state.get('rng_initial'), 'scenario.state.rng_initial')
    version, internal, cached = document['rng']['episode']['state']
    episode.rng = Random(0)
    episode.rng.setstate((version, tuple(internal), cached))
    episode.turn_state = episode.snapshot()
    episode.totals = episode._totals(episode.initial)
    if episode.totals != episode._totals(episode.turn_state):
        _fail('scenario.state.initial', 'village economy totals disagree with the restored world')
    receipts = _array(state.get('plan_request_receipts'), 'scenario.state.plan_request_receipts')
    if len(receipts) > controller.plan_request_receipts.maxlen:
        _fail('scenario.state.plan_request_receipts', 'receipt history exceeds its supported capacity')
    for entry in receipts:
        _object(entry, 'scenario.state.plan_request_receipts')
    controller.plan_request_receipts.extend(receipts)
    statistics = _object(state.get('game_statistics'), 'scenario.state.game_statistics')
    counters = ('actions_executed', 'actions_failed', 'characters_created', 'errors_recovered')
    for name in counters:
        _integer(statistics.get(name), f'scenario.state.game_statistics.{name}')
    for name, value in statistics.items():
        if name.startswith('events_'):
            _integer(value, f'scenario.state.game_statistics.{name}')
    controller.game_statistics = statistics
    controller.game_state = _object(state.get('game_state'), 'scenario.state.game_state')
    controller.weather_system['current_weather'] = _text(state.get('current_weather', 'clear'),
                                                        'scenario.state.current_weather')
    controller.weather_system['temperature'] = _runtime_real(state.get('weather_temperature', 20),
                                                              'scenario.state.weather_temperature')
    controller.event_handler.weather_provider = lambda: controller.weather_system['current_weather']
    controller._village_action_observer = episode._observe


def _load_document(episode_type, document):
    tick, inputs, planning, ids, state = _scenario(document)
    episode = episode_type.__new__(episode_type)
    episode.tick, episode.inputs = tick, inputs
    episode._stepping = episode._closed = False
    elapsed = document['clock']['elapsed_seconds']
    clock = VillageClock(lambda: getattr(getattr(episode, 'controller', None), '_planning_time', elapsed),
                         lambda: episode.tick)
    try:
        controller = GameplayController.from_actor_snapshot(
            document, time_manager=clock, config=episode_type.controller_config(planning=planning),
        )
    except SnapshotFormatError:
        raise
    except (ValueError, TypeError, OverflowError) as error:
        raise SnapshotFormatError(f'Cannot stage portable episode: {error}') from error
    episode.controller, episode.graph = controller, controller.graph_manager
    try:
        _bind(episode, document, ids, state)
        controller._assert_live_world(actors=True)
    except BaseException as error:
        try:
            episode.close()
        except BaseException as cleanup_error:
            error.add_note(f'Could not close the staged episode: {cleanup_error}')
        if isinstance(error, SnapshotFormatError) or not isinstance(error, Exception):
            raise
        raise SnapshotFormatError(f'scenario.state: failed to bind portable episode: {error}') from error
    return episode


def load_episode(episode_type, path):
    try:
        # Open non-blocking so a named pipe cannot stall the loader before the
        # file-type check. Symlinks to ordinary files retain their normal use.
        fd = os.open(Path(path), os.O_RDONLY | getattr(os, 'O_NONBLOCK', 0))
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode):
                _fail('snapshot', 'expected a regular file')
            if info.st_size > MAX_PORTABLE_SNAPSHOT_BYTES:
                _fail('snapshot', 'portable save exceeds the supported file size')
            with os.fdopen(fd, 'rb') as stream:
                fd = None
                data = stream.read(MAX_PORTABLE_SNAPSHOT_BYTES + 1)
        finally:
            if fd is not None:
                os.close(fd)
        if len(data) > MAX_PORTABLE_SNAPSHOT_BYTES:
            _fail('snapshot', 'portable save exceeds the supported file size')
        document = decode_snapshot(data)
        return _load_document(episode_type, document)
    except RecursionError as error:
        raise SnapshotFormatError('Snapshot data is too deeply nested to restore') from error
