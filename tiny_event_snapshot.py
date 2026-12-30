"""Declarative event schedules and occurrence receipts for portable village saves."""
from datetime import datetime, timedelta
from math import ceil

from tiny_actor_goals import pack_data, unpack_data
from tiny_economic_simulation import VILLAGE_START
from tiny_event_handler import Event, EventHandler, _event_datetime, _scalar
from tiny_snapshot import _array, _fail, _integer, _json_data, _object, _text
from tiny_world_restore import _boolean, _runtime_real


def saved_datetime(value, path):
    try:
        date = datetime.fromisoformat(_text(value, path))
        return _event_datetime(date)
    except (ValueError, OverflowError) as error:
        _fail(path, str(error))


def _date(value, path):
    try:
        return _event_datetime(value).isoformat() if value is not None else None
    except ValueError as error:
        _fail(path, str(error))


def _optional_date(value, path):
    return None if value is None else saved_datetime(value, path)


def _tick(date):
    return max(0, ceil((date - VILLAGE_START).total_seconds() / 300))


def _actor_ids(participants, graph, path):
    ids = {}
    if participants is None:
        return []
    if not isinstance(participants, (tuple, list, set, frozenset)):
        _fail(path, 'expected an event participant collection')
    for subject in participants:
        try:
            actor = graph.resolve_node(subject, 'character')
        except (KeyError, TypeError, ValueError):
            _fail(path, 'participant is not a registered actor')
        ids[str(actor.uuid)] = None
    return list(ids)


def _preconditions(rows, path, convert):
    result = []
    if not isinstance(rows, (tuple, list)):
        _fail(path, 'expected an array of event preconditions')
    for raw in rows:
        condition = dict(_object(raw, path))
        if condition.get('type') not in {'attribute_check', 'time_check', 'weather_check', 'location_check'}:
            _fail(path, 'unsupported event precondition')
        if condition['type'] == 'time_check':
            for key in ('start_time', 'end_time'):
                if key in condition:
                    condition[key] = convert(condition[key], f'{path}.{key}')
        if condition['type'] == 'weather_check':
            _text(condition.get('weather'), f'{path}.weather')
        if condition['type'] == 'location_check':
            _text(condition.get('location'), f'{path}.location')
        if condition['type'] == 'attribute_check':
            attribute = _text(condition.get('attribute'), f'{path}.attribute')
            if attribute.startswith('_') or '.' in attribute:
                _fail(path, 'expected a public participant attribute')
            if (condition.get('target') != 'participants'
                    or condition.get('operator', '>=') not in {'>=', '>', '<=', '<', '==', '!='}):
                _fail(path, 'expected a supported participant comparison')
            threshold = condition.get('threshold', 0)
            if type(threshold) in (int, float):
                _runtime_real(threshold, f'{path}.threshold')
            elif not (type(threshold) is str or
                      condition.get('operator', '>=') in {'==', '!='} and
                      (threshold is None or type(threshold) is bool)):
                _fail(f'{path}.threshold', 'expected a scalar comparison value')
        result.append(condition)
    return result


def _event_point(value, path):
    if type(value) not in (tuple, list) or len(value) != 2:
        _fail(path, 'expected two event coordinates')
    return tuple(_runtime_real(axis, path) for axis in value)


_CASCADE_FIELDS = {'name', 'type', 'delay', 'location', 'coordinates_location', 'importance',
                   'impact', 'participants', 'required_items', 'effects', 'preconditions', 'max_participants'}


def _cascade_fields(raw, path):
    child = dict(_object(raw, path))
    if child.keys() - _CASCADE_FIELDS:
        _fail(path, 'unsupported cascade definition field')
    for field in ('name', 'type'):
        if field in child:
            _text(child[field], f'{path}.{field}')
    for field in ('importance', 'impact', 'delay'):
        if field in child:
            try:
                child[field] = _scalar(child[field], 5 if field == 'importance' else 0)
            except (ValueError, TypeError, OverflowError) as error:
                _fail(f'{path}.{field}', str(error))
    if 'delay' in child:
        try:
            if child['delay'] < 0:
                _fail(f'{path}.delay', 'negative cascade delay')
            VILLAGE_START + timedelta(hours=child['delay'])
        except OverflowError:
            _fail(f'{path}.delay', 'cascade delay is out of range')
    if 'coordinates_location' in child:
        child['coordinates_location'] = _event_point(child['coordinates_location'], f'{path}.coordinates_location')
    if child.get('max_participants') is not None:
        _integer(child['max_participants'], f'{path}.max_participants')
    if 'effects' in child:
        child['effects'] = _effects(child, f'{path}.effects')
    return child


def _event_data(event, graph, locations, ground, path):
    recurrence = event.recurrence_pattern
    if recurrence is not None:
        try:
            event._recurrence()
        except (ValueError, TypeError, OverflowError) as error:
            _fail(f'{path}.recurrence', str(error))
        recurrence = {**recurrence, 'end_date': _date(recurrence.get('end_date'), path)}
    cascades = []
    if not isinstance(event.cascading_events, (tuple, list)):
        _fail(f'{path}.cascades', 'expected an array of cascade definitions')
    for definition in event.cascading_events:
        child = _cascade_fields(definition, f'{path}.cascades')
        if child.get('location') is not None:
            child['location'] = _location_id(child['location'], locations, path)
        if 'participants' in child:
            child['participants'] = _actor_ids(child['participants'], graph, path)
        if 'preconditions' in child:
            child['preconditions'] = _preconditions(child['preconditions'], path, _date)
        if 'required_items' in child:
            child['required_items'] = _required_items(child['required_items'], ground, path)
        cascades.append(child)
    maximum = event.max_participants
    if maximum is not None:
        _integer(maximum, f'{path}.max_participants')
    _boolean(event.is_active, f'{path}.is_active')
    _integer(event.trigger_count, f'{path}.trigger_count')
    try:
        importance = _scalar(event.importance, 5)
        impact = _scalar(event.impact, 0)
    except (ValueError, TypeError, OverflowError) as error:
        _fail(path, str(error))
    return pack_data(dict(name=_text(event.name, f'{path}.name'), date=_date(event.date, path),
                          importance=importance, impact=impact,
                          coordinates_location=_event_point(event.coordinates_location, f'{path}.coordinates_location'),
                          required_items=_required_items(event.required_items, ground, path), recurrence=recurrence,
                          effects=_effects(event, path), preconditions=_preconditions(event.preconditions, path, _date),
                          cascades=cascades, max_participants=event.max_participants,
                          is_active=event.is_active, trigger_count=event.trigger_count,
                          last_attempted=_date(event._last_attempted_slot, path),
                          last_triggered=_date(event.last_triggered, path),
                          created_at=_date(event.created_at, path)), path)


def _effects(event, path):
    try:
        effects = EventHandler._prepare_effects(event)
        for effect in effects:
            names = [effect.attribute, *effect.chain, *(condition.attribute for condition in effect.conditions)]
            if any(name.startswith('_') or '.' in name for name in names):
                _fail(f'{path}.effects', 'expected public effect attributes')
            if effect.operator.value in {'add', 'subtract', 'multiply'} and type(effect.change_value) is bool:
                _fail(f'{path}.effects', 'numeric effects require a non-boolean change value')
            for condition in effect.conditions:
                threshold = condition.threshold
                if type(threshold) in (int, float):
                    _runtime_real(threshold, f'{path}.effects.threshold')
                elif not (type(threshold) is str or condition.operator in {'==', '!='}
                          and (threshold is None or type(threshold) is bool)):
                    _fail(f'{path}.effects.threshold', 'expected a scalar comparison value')
        return [effect.to_dict() for effect in effects]
    except (ValueError, TypeError, KeyError, OverflowError) as error:
        _fail(f'{path}.effects', str(error))


def _required_items(items, ground, path):
    if items is None:
        return []
    if not isinstance(items, (list, tuple, set, frozenset)):
        _fail(path, 'required items must be a collection')
    result = []
    for item in items:
        if type(item) is str:
            result.append(item)
        else:
            identity = str(getattr(item, 'uuid', ''))
            if ground.get(identity) is not item or not identity:
                _fail(path, 'required item is not a placed world stack')
            result.append({'id': identity})
    return sorted(result, key=repr) if isinstance(items, (set, frozenset)) else result


def _restore_required_items(items, ground, path):
    result = []
    for item in _array(items, path):
        if type(item) is str:
            result.append(item)
            continue
        identity = _text(_object(item, path).get('id'), path)
        if identity not in ground:
            _fail(path, 'unknown required world stack')
        result.append(ground[identity])
    return result


def _location_id(location, locations, path):
    identifier = str(getattr(location, 'uuid', ''))
    if locations.get(identifier) is not location or location is None:
        _fail(path, 'expected a canonical location')
    return identifier


def _check_unforwarded(event, active, processed, path):
    if (event.trigger_count or event.is_active or event._last_attempted_slot is not None
            or event.last_triggered is not None or event.snapshot_id in active or event.snapshot_id in processed):
        _fail(path, 'unforwarded event has already been processed')


def capture_events(controller, locations, ground_ids):
    graph, handler = controller.graph_manager, controller.event_handler
    ground = {str(item.uuid): item for item in graph.objects.values() if str(item.uuid) in ground_ids}
    if handler.event_triggers:
        _fail('events', 'custom event callbacks cannot be saved')
    rows = {}
    if any(type(event) is not Event for event in (*handler.active_events, *handler.processed_events)):
        _fail('events', 'expected a native declarative Event')
    active = [event.snapshot_id for event in handler.active_events]
    processed = [event.snapshot_id for event in handler.processed_events]
    queue = [('root', None, event) for event in handler.events]
    queue += [('controller', None, event) for event in controller.events]
    queue += [('cascade', due, event) for due, event in handler.cascading_event_queue]
    queued_objects = {id(event) for _, _, event in queue}
    for event in (*handler.processed_events, *handler.active_events):
        if id(event) not in queued_objects:
            queue.append(('archive', None, event))
            queued_objects.add(id(event))
    for event, state in graph.G.nodes(data=True):
        if state.get('type') == 'event' and id(event) not in queued_objects:
            queue.append(('archive', None, event))
            queued_objects.add(id(event))
    for route, due, event in queue:
        if type(event) is not Event:
            _fail('events', 'expected a native declarative Event')
        identifier = event.snapshot_id
        path = f'events[{identifier!r}]'
        if identifier in rows:
            _fail(path, 'event appears in multiple queues')
        if route == 'controller':
            _check_unforwarded(event, active, processed, path)
        edges = []
        if event in graph.G:
            if graph.G.out_degree(event):
                _fail(path, 'outgoing event relationships are not supported by portable saves')
            for subject, _, key, attrs in graph.G.in_edges(event, keys=True, data=True):
                if key not in ('character_event', 'location_event'):
                    _fail(path, 'unsupported event relationship')
                source_id = str(getattr(subject, 'uuid', ''))
                if key == 'character_event':
                    if graph.resolve_node(source_id, 'character') is not subject:
                        _fail(path, 'event participant is not registered')
                elif locations.get(source_id) is not subject:
                    _fail(path, 'event location is not registered')
                values = dict(attrs)
                _json_data(values, f'{path}.graph_edges')
                if values.get('type') != key:
                    _fail(path, 'event relationship type disagrees with its edge key')
                edges.append(dict(kind=key, source_id=source_id, state=values))
        data = _event_data(event, graph, locations, ground, path)
        data.update(graph_registered=event in graph.G, graph_edges=edges)
        data.update(queue=route, sequence=handler._enqueue_order.get(id(event)),
                    cascade_due=_date(due, path))
        rows[identifier] = dict(
            id=identifier, kind=event.type, due_tick=_tick(_event_datetime(due or event.date)),
            participant_ids=_actor_ids(event.participants, graph, path),
            location_id=None if event.location is None else _location_id(event.location, locations, path),
            state=data,
        )
    registry = {}
    for name, event in graph.events.items():
        if not any(event is candidate for _, _, candidate in queue):
            _fail('events.registry', 'registered event is absent from the saved queues')
        if name != event.name or event not in graph.G:
            _fail('events.registry', 'event name registry disagrees with the graph')
        registry[name] = event.snapshot_id
    registered_names = {event.name for _, _, event in queue if event in graph.G}
    if set(registry) != registered_names:
        _fail('events.registry', 'event name registry is incomplete')
    history = handler.occurrence_history
    if history is None:
        _fail('events.occurrence_history', 'event occurrence tracking is unavailable')
    if type(history) is not dict or any(type(value) is not bool for value in history.values()):
        _fail('events.occurrence_history', 'expected occurrence IDs and boolean receipts')
    return dict(pending=list(rows.values()), next_sequence=handler._next_sequence,
                attempted_occurrence_ids=list(history),
                committed_occurrence_ids=[key for key in history if history[key]],
                active=active, processed=processed, registry=registry)


def _participants(ids, actors, path):
    result = []
    for identity in _array(ids, path):
        if _text(identity, path) not in actors:
            _fail(path, 'unknown event participant')
        result.append(actors[identity])
    return result


def _restore_event(row, controller, actors, locations, ground, path):
    state = unpack_data(row['state'], path)
    recurrence = state.get('recurrence')
    if recurrence is not None:
        recurrence = dict(_object(recurrence, path))
        recurrence['end_date'] = _optional_date(recurrence.get('end_date'), path)
    cascades = []
    for raw in _array(state.get('cascades'), f'{path}.cascades'):
        child = _cascade_fields(raw, f'{path}.cascades')
        if child.get('location') is not None:
            location = locations.get(_text(child['location'], path))
            if location is None:
                _fail(path, 'unknown cascade location')
            child['location'] = location
        if 'participants' in child:
            child['participants'] = _participants(child['participants'], actors, path)
        if 'preconditions' in child:
            child['preconditions'] = _preconditions(child['preconditions'], path, _optional_date)
        if 'required_items' in child:
            child['required_items'] = _restore_required_items(child['required_items'], ground, path)
        cascades.append(child)
    maximum = state.get('max_participants')
    if maximum is not None:
        _integer(maximum, f'{path}.max_participants')
    event = Event(
        _text(state.get('name'), f'{path}.name'), saved_datetime(state.get('date'), f'{path}.date'),
        row['kind'], _runtime_real(state.get('importance'), f'{path}.importance'),
        _runtime_real(state.get('impact'), f'{path}.impact'),
        required_items=_restore_required_items(state.get('required_items'), ground, f'{path}.required_items'),
        coordinates_location=_event_point(state.get('coordinates_location'), f'{path}.coordinates_location'),
        location=locations.get(row['location_id']), action_system=controller.action_system,
        recurrence_pattern=recurrence, effects=_array(state.get('effects'), f'{path}.effects'),
        preconditions=_preconditions(_array(state.get('preconditions'), path), path, _optional_date),
        cascading_events=cascades, participants=_participants(row['participant_ids'], actors, path),
        max_participants=maximum,
    )
    event.snapshot_id = row['id']
    event.is_active = _boolean(state.get('is_active'), f'{path}.is_active')
    event.trigger_count = state.get('trigger_count')
    _integer(event.trigger_count, f'{path}.trigger_count')
    event.last_triggered = _optional_date(state.get('last_triggered'), path)
    event._last_attempted_slot = _optional_date(state.get('last_attempted'), path)
    event.created_at = saved_datetime(state.get('created_at'), path)
    try:
        if recurrence is not None:
            event._recurrence()
    except (TypeError, ValueError, OverflowError) as error:
        _fail(path, str(error))
    _effects(event, path)
    return event


def route_default(row):
    return row['state'].get('queue') == 'root'


def restore_events(payload, controller, actors, locations, ground):
    handler = controller.event_handler
    handler.time_manager = controller.gametime_manager
    next_sequence = payload.get('next_sequence')
    _integer(next_sequence, 'events.next_sequence')
    committed = set(payload['committed_occurrence_ids'])
    history = {}
    for identity in payload['attempted_occurrence_ids']:
        seq, sep, stamp = identity.partition(':')
        if (not sep or not seq.isascii() or not seq.isdecimal() or len(seq) > 20
                or str(int(seq)) != seq or int(seq) >= next_sequence):
            _fail('events.attempted_occurrence_ids', 'invalid occurrence sequence')
        if saved_datetime(stamp, 'events.attempted_occurrence_ids').isoformat() != stamp:
            _fail('events.attempted_occurrence_ids', 'expected a canonical occurrence timestamp')
        history[identity] = identity in committed
    events, sequences = {}, {}
    graph_edges = []
    for row in payload['pending']:
        path = f"events[{row['id']!r}]"
        event = _restore_event(row, controller, actors, locations, ground, path)
        events[row['id']] = event
        state = row['state']
        registered = _boolean(state.get('graph_registered', route_default(row)), f'{path}.graph_registered')
        edges = _array(state.get('graph_edges', []), f'{path}.graph_edges')
        if edges and not registered:
            _fail(path, 'event edges require a registered event')
        graph_edges.append((event, edges, path))
        route = state.get('queue')
        if registered and route != 'root':
            controller.graph_manager.add_event_node(event)
        if route == 'root' and not registered:
            _fail(path, 'queued root must be graph registered')
        due = _optional_date(state.get('cascade_due'), f'{path}.cascade_due')
        if (route == 'cascade') != (due is not None) or row['due_tick'] != _tick(due or event.date):
            _fail(path, 'event due tick disagrees with its schedule')
        sequence = state.get('sequence')
        if route in ('root', 'cascade'):
            _integer(sequence, f'{path}.sequence')
            if sequence >= next_sequence or sequence in sequences.values():
                _fail(path, 'invalid or repeated event sequence')
            sequences[id(event)] = sequence
            if route == 'root':
                # Register the graph node without forwarding a second story notification.
                EventHandler.add_event(handler, event)
            else:
                handler.cascading_event_queue.append((due, event))
            if event._last_attempted_slot is not None:
                identity = f'{sequence}:{event._last_attempted_slot.isoformat()}'
                if identity not in history:
                    _fail(path, 'missing receipt for last attempted slot')
            settled = sum(key.startswith(f'{sequence}:') for key in committed)
            if (settled != event.trigger_count
                    or settled and (event._last_attempted_slot is None or event.last_triggered is None)):
                _fail(path, 'trigger count disagrees with committed occurrences')
        elif sequence is not None or route not in ('archive', 'controller'):
            _fail(path, 'invalid event queue')
        elif route == 'controller':
            _check_unforwarded(event, payload['active'], payload['processed'], path)
            controller.events.append(event)
    for event, edges, path in graph_edges:
        seen = set()
        for row in edges:
            row = _object(row, f'{path}.graph_edges')
            kind = _text(row.get('kind'), f'{path}.graph_edges.kind')
            identifier = _text(row.get('source_id'), f'{path}.graph_edges.source_id')
            source = actors.get(identifier) if kind == 'character_event' else locations.get(identifier)
            if kind not in ('character_event', 'location_event') or source is None or (kind, identifier) in seen:
                _fail(f'{path}.graph_edges', 'invalid or repeated event relationship')
            state = _object(row.get('state'), f'{path}.graph_edges.state')
            if state.get('type') != kind:
                _fail(f'{path}.graph_edges.state', 'relationship type disagrees with edge kind')
            seen.add((kind, identifier))
            controller.graph_manager.G.add_edge(source, event, key=kind)
            controller.graph_manager.G[source][event][kind].update(state)
    if 'registry' in payload:
        registry = _object(payload['registry'], 'events.registry')
        rebound = {}
        for name, identifier in registry.items():
            _text(name, 'events.registry')
            identifier = _text(identifier, f'events.registry.{name}')
            if identifier not in events or events[identifier] not in controller.graph_manager.G:
                _fail(f'events.registry.{name}', 'expected a graph registered event')
            if events[identifier].name != name:
                _fail(f'events.registry.{name}', 'registry key disagrees with event name')
            rebound[name] = events[identifier]
        registered_names = {event.name for event in events.values() if event in controller.graph_manager.G}
        if set(rebound) != registered_names:
            _fail('events.registry', 'event name registry is incomplete')
        controller.graph_manager.events.clear()
        controller.graph_manager.events.update(rebound)
    handler._enqueue_order = sequences
    handler._next_sequence = next_sequence
    handler.occurrence_history = history
    for field, target in (('active', handler.active_events), ('processed', handler.processed_events)):
        for identifier in _array(payload.get(field), f'events.{field}'):
            identifier = _text(identifier, f'events.{field}')
            if identifier not in events:
                _fail(f'events.{field}', 'unknown event ID')
            target.append(events[identifier])
    return events
