"""Detached v1 snapshot validation and the shared JSON save-file commit."""
from __future__ import annotations

import json
from math import isfinite
import os
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile


SNAPSHOT_FORMAT = 'tiny-village-snapshot'
SNAPSHOT_VERSION = 1


class SnapshotFormatError(ValueError):
    """A save is not a supported JSON document or has invalid snapshot data."""


class SnapshotVersionError(SnapshotFormatError):
    """A portable snapshot uses a missing or unsupported schema version."""


def _fail(path, reason):
    raise SnapshotFormatError(f'{path}: {reason}')


def _unique_members(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _fail('JSON', f'duplicate object member {key!r}')
        result[key] = value
    return result


def _parse_float(text):
    value = float(text)
    if not isfinite(value):
        _fail('JSON', 'non-finite number')
    return value


def decode_save_document(source: str | bytes) -> dict:
    """Read a JSON save object without interpreting it or touching live state."""
    try:
        if isinstance(source, bytes):
            source = source.decode('utf-8')
        document = json.loads(source, object_pairs_hook=_unique_members,
                              parse_float=_parse_float, parse_constant=_parse_float)
        _object(document, 'save')
        _json_data(document, 'save')
    except SnapshotFormatError:
        raise
    except (ValueError, TypeError, RecursionError) as error:
        raise SnapshotFormatError(f'Invalid UTF-8 JSON save: {error}') from error
    return document


def has_snapshot_marker(document: dict) -> bool:
    """Either marker identifies a versioned attempt, even if malformed."""
    return 'format' in document or 'schema_version' in document


def _object(value, path):
    if type(value) is not dict:
        _fail(path, 'expected an object')
    return value


def _array(value, path):
    if type(value) is not list:
        _fail(path, 'expected an array')
    return value


def _text(value, path):
    if type(value) is not str or not value.strip():
        _fail(path, 'expected a non-empty string')
    return value


def _integer(value, path):
    if type(value) is not int or value < 0:
        _fail(path, 'expected a non-negative integer')


def _real(value, path):
    if type(value) not in (int, float) or type(value) is float and not isfinite(value):
        _fail(path, 'expected a finite number')
    return value


def _json_data(value, path):
    """Reject Python-only values instead of coercing them through json.dumps."""
    # Keep path components linked until an error occurs. This avoids building
    # every growing path for a deeply nested document with long object keys.
    def location(node):
        components = []
        while node is not None:
            node, component = node
            components.append(component)
        return path + ''.join(reversed(components))

    frames = []
    ancestors = set()
    current, node = value, None
    while True:
        if current is None or type(current) in (int, bool):
            pass
        elif type(current) is str:
            try:
                current.encode('utf-8')
            except UnicodeEncodeError:
                _fail(location(node), 'expected Unicode scalar values')
        elif type(current) is float:
            if not isfinite(current):
                _fail(location(node), 'expected a finite number')
        elif type(current) not in (list, dict):
            _fail(location(node), 'expected plain JSON data')
        else:
            if id(current) in ancestors:
                _fail(location(node), 'expected acyclic JSON data')
            ancestors.add(id(current))
            entries = enumerate(current) if type(current) is list else iter(current.items())
            frames.append((current, node, iter(entries)))

        while frames:
            container, parent, entries = frames[-1]
            try:
                key, current = next(entries)
            except StopIteration:
                ancestors.remove(id(container))
                frames.pop()
                continue
            if type(container) is list:
                component = f'[{key}]'
            else:
                if type(key) is not str:
                    _fail(location(parent), 'object keys must be strings')
                try:
                    key.encode('utf-8')
                except UnicodeEncodeError:
                    _fail(location(parent) + ' object key', 'expected Unicode scalar values')
                component = '.' + key
            node = (parent, component)
            break
        else:
            return


def _records(value, path, key='id'):
    """Index each typed collection by its stable identifier while validating shape."""
    result = {}
    for index, record in enumerate(_array(value, path)):
        where = f'{path}[{index}]'
        _object(record, where)
        identifier = _text(record.get(key), f'{where}.{key}')
        if identifier in result:
            _fail(where, f'duplicate {key} {identifier!r}')
        _object(record.get('state'), f'{where}.state')
        result[identifier] = record
    return result


def _ref(value, records, path, *, nullable=False):
    if value is None and nullable:
        return
    identifier = _text(value, path)
    if identifier not in records:
        _fail(path, f'unknown reference {identifier!r}')


def _ids(value, path):
    result = set()
    for position, entry in enumerate(_array(value, path)):
        identifier = _text(entry, f'{path}[{position}]')
        if identifier in result:
            _fail(path, f'duplicate identifier {identifier!r}')
        result.add(identifier)
    return result


def _nullable_ref(record, key, records, path):
    if key not in record:
        _fail(f'{path}.{key}', 'required reference; use null when absent')
    _ref(record[key], records, f'{path}.{key}', nullable=True)


def _validate_rng(value):
    for stream, state in _object(value, 'rng').items():
        path = f'rng.{_text(stream, "rng stream")}'
        _object(state, path)
        if state.get('algorithm') != 'MT19937':
            _fail(path, 'unsupported random algorithm')
        parts = _array(state.get('state'), f'{path}.state')
        if (len(parts) != 3 or type(parts[0]) is not int or parts[0] != Random.VERSION
                or type(parts[1]) is not list or any(type(number) is not int for number in parts[1])
                or (parts[2] is not None and type(parts[2]) not in (int, float))):
            _fail(path, 'invalid random state')
        candidate = (parts[0], tuple(parts[1]), parts[2])
        generator = Random(0)
        try:
            generator.setstate(candidate)
        except (ValueError, TypeError, OverflowError) as error:
            raise SnapshotFormatError(f'{path}: invalid random state') from error
        if generator.getstate() != candidate:
            _fail(path, 'random state changes when restored')


def validate_snapshot(document: dict) -> None:
    """Validate v1 shape and cross-references, independent of any runtime world."""
    _object(document, 'snapshot')
    if document.get('format') != SNAPSHOT_FORMAT:
        _fail('format', f'expected {SNAPSHOT_FORMAT!r}')
    version = document.get('schema_version')
    if type(version) is not int or version != SNAPSHOT_VERSION:
        raise SnapshotVersionError(
            f'Unsupported snapshot schema version {version!r}; supported version is {SNAPSHOT_VERSION}')
    try:
        _json_data(document, 'snapshot')
    except RecursionError as error:
        raise SnapshotFormatError('Snapshot data must be an acyclic JSON document') from error

    scenario = _object(document.get('scenario'), 'scenario')
    _text(scenario.get('id'), 'scenario.id')
    _object(scenario.get('config'), 'scenario.config')
    _object(scenario.get('state'), 'scenario.state')
    if type(scenario.get('finished')) is not bool:
        _fail('scenario.finished', 'expected a boolean')
    clock = _object(document.get('clock'), 'clock')
    _integer(clock.get('tick'), 'clock.tick')
    if _real(clock.get('elapsed_seconds'), 'clock.elapsed_seconds') < 0:
        _fail('clock.elapsed_seconds', 'expected non-negative logical time')

    world = _object(document.get('world'), 'world')
    locations = _records(world.get('locations'), 'world.locations')
    buildings = _records(world.get('buildings'), 'world.buildings')
    items = _records(world.get('items'), 'world.items')
    actors = _records(document.get('actors'), 'actors')
    for actor_id in sorted(_ids(document.get('active_actor_ids'), 'active_actor_ids')):
        _ref(actor_id, actors, 'active_actor_ids')
    for location in locations.values():
        _text(location.get('kind'), 'world.locations.kind')
    for building in buildings.values():
        _text(building.get('kind'), 'world.buildings.kind')
        _ref(building.get('location_id'), locations, 'world.buildings.location_id')
    for item in items.values():
        _text(item.get('kind'), 'world.items.kind')
        if _real(item.get('quantity'), 'world.items.quantity') < 0:
            _fail('world.items.quantity', 'expected non-negative stock')
        _nullable_ref(item, 'location_id', locations, 'world.items')

    owned = set()
    for actor_id, actor in actors.items():
        path = f'actors[{actor_id!r}]'
        _text(actor.get('name'), f'{path}.name')
        _nullable_ref(actor, 'location_id', locations, path)
        if 'job' not in actor:
            _fail(f'{path}.job', 'expected a role identifier or null')
        if actor['job'] is not None:
            _text(actor['job'], f'{path}.job')
        position = _array(actor.get('position'), f'{path}.position')
        if len(position) != 2:
            _fail(f'{path}.position', 'expected two coordinates')
        for value in position:
            _real(value, f'{path}.position')
        for goal in _array(actor.get('goals'), f'{path}.goals'):
            _object(goal, f'{path}.goals')
        for item_id in sorted(_ids(actor.get('inventory'), f'{path}.inventory')):
            _ref(item_id, items, f'{path}.inventory')
            if item_id in owned or items[item_id]['location_id'] is not None:
                _fail(f'{path}.inventory', f'stack {item_id!r} has more than one placement')
            owned.add(item_id)
    for item_id, item in items.items():
        if item['location_id'] is None and item_id not in owned:
            _fail('world.items', f'stack {item_id!r} has no owner or location')

    for edge in _records(document.get('relationships'), 'relationships').values():
        path = f"relationships[{edge['id']!r}]"
        _text(edge.get('kind'), f'{path}.kind')
        _ref(edge.get('source_id'), actors, f'{path}.source_id')
        _ref(edge.get('target_id'), actors, f'{path}.target_id')
    economy = _object(document.get('economy'), 'economy')
    accounts = _records(economy.get('accounts'), 'economy.accounts', key='actor_id')
    if accounts.keys() != actors.keys():
        _fail('economy.accounts', 'expected one account per registered actor')
    for account in accounts.values():
        _integer(account.get('balance_cents'), 'economy.accounts.balance_cents')
    for building_id in _records(economy.get('production'), 'economy.production', key='building_id'):
        _ref(building_id, buildings, 'economy.production.building_id')

    events = _object(document.get('events'), 'events')
    for event in _records(events.get('pending'), 'events.pending').values():
        _text(event.get('kind'), 'events.pending.kind')
        _integer(event.get('due_tick'), 'events.pending.due_tick')
        _nullable_ref(event, 'location_id', locations, 'events.pending')
        for actor_id in sorted(_ids(event.get('participant_ids'), 'events.pending.participant_ids')):
            _ref(actor_id, actors, 'events.pending.participant_ids')
    attempted = _ids(events.get('attempted_occurrence_ids'), 'events.attempted_occurrence_ids')
    committed = _ids(events.get('committed_occurrence_ids'), 'events.committed_occurrence_ids')
    if not committed <= attempted:
        _fail('events.committed_occurrence_ids', 'expected only attempted occurrences')

    for actor_id in _records(document.get('plans'), 'plans', key='actor_id'):
        _ref(actor_id, actors, 'plans.actor_id')
    for memory in _records(document.get('memory'), 'memory').values():
        _ref(memory.get('actor_id'), actors, 'memory.actor_id')
        _integer(memory.get('tick'), 'memory.tick')
        _text(memory.get('text'), 'memory.text')
    _validate_rng(document.get('rng'))


def decode_snapshot(source: str | bytes) -> dict:
    """Return a detached v1 JSON snapshot, or raise before any installation."""
    document = decode_save_document(source)
    validate_snapshot(document)
    return document


def _json_bytes(document) -> bytes:
    try:
        return (json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False) + '\n').encode('utf-8')
    except RecursionError as error:
        raise SnapshotFormatError('Snapshot data is too deeply nested to encode') from error


def encode_snapshot(document: dict) -> bytes:
    validate_snapshot(document)
    return _json_bytes(document)


def _atomic_replace(path: str | Path, data: bytes) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with NamedTemporaryFile(mode='wb', dir=target.parent, prefix=f'.{target.name}.',
                                suffix='.tmp', delete=False) as stream:
            staged = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(staged, target)
    except BaseException as error:
        if staged is not None:
            try:
                staged.unlink(missing_ok=True)
            except OSError as cleanup_error:
                error.add_note(f'Could not remove temporary save {staged}: {cleanup_error}')
        raise


def write_json_atomically(path: str | Path, document: dict) -> None:
    """Serialize first, then commit a JSON file by replacing it with a synced sibling."""
    _atomic_replace(path, _json_bytes(document))


def write_snapshot(path: str | Path, document: dict) -> None:
    """Validate a detached v1 snapshot and write it atomically."""
    _atomic_replace(path, encode_snapshot(document))
