"""Portable records for supported native goals and scheduled actor actions."""
import ast
import json
from copy import deepcopy
from uuid import UUID

from action_outcomes import EventOrigin
from actions import (Action, BuyFoodAction, Condition, EatAction, WorkAction,
                     _ATTRIBUTE_ALIASES, _canonical_attribute, _resolve_action_entity)
from tiny_economic_simulation import VILLAGE_PLAN_SOURCE
from tiny_characters import Goal
from tiny_items import ItemInventory
from tiny_snapshot import _array, _fail, _integer, _json_data, _object, _text
from tiny_strategy_manager import PlanRequest
from tiny_utility_functions import UtilityGoal
from tiny_world_restore import _boolean, _runtime_real


class EntityReferences:
    """Translate between typed saved IDs and the exact objects in one world."""

    def __init__(self, graph):
        self.graph = graph
        self.objects = {}
        self.ids = {}

    def add(self, kind, identifier, entity):
        self.objects[kind, identifier] = entity
        self.ids[id(entity)] = (kind, identifier)

    def capture(self, entity, path, *, markers=()):
        if entity is None or type(entity) is str and entity in markers:
            return entity
        try:
            if isinstance(entity, (str, UUID)):
                entity, _ = _resolve_action_entity(self.graph, entity)
            kind, identifier = self.ids[id(entity)]
        except (KeyError, ValueError):
            _fail(path, 'entity is absent from the snapshot')
        return {'kind': kind, 'id': identifier}

    def restore(self, reference, path, *, markers=()):
        if reference is None or type(reference) is str and reference in markers:
            return reference
        record = _object(reference, path)
        kind = _text(record.get('kind'), f'{path}.kind')
        identifier = _text(record.get('id'), f'{path}.id')
        try:
            return self.objects[kind, identifier]
        except KeyError:
            _fail(path, f'unknown {kind} reference {identifier!r}')


def pack_data(value, path):
    """Detach JSON-compatible gameplay data, retaining tuples used by goal criteria."""
    def pack(item):
        if type(item) is tuple:
            return {'tuple': [pack(entry) for entry in item]}
        if type(item) is list:
            return [pack(entry) for entry in item]
        if type(item) is dict:
            if set(item) == {'tuple'}:
                _fail(path, 'reserved tuple marker')
            _json_data(dict.fromkeys(item), path)
            return {key: pack(entry) for key, entry in item.items()}
        _json_data(item, path)
        return item

    try:
        return pack(value)
    except RecursionError:
        _fail(path, 'data is too deeply nested')


def unpack_data(value, path):
    def unpack(item):
        if type(item) is dict:
            if set(item) == {'tuple'}:
                return tuple(unpack(entry) for entry in _array(item['tuple'], path))
            return {key: unpack(entry) for key, entry in item.items()}
        if type(item) is list:
            return [unpack(entry) for entry in item]
        return item

    try:
        return unpack(value)
    except RecursionError:
        _fail(path, 'data is too deeply nested')


_SCALAR_CONDITIONS = frozenset(_ATTRIBUTE_ALIASES) | {
    'age', 'beauty', 'community', 'coordinates_location', 'control', 'current_mood', 'current_satisfaction',
    'energy', 'happiness', 'has_investment', 'has_job', 'health_status', 'hope', 'hunger_level',
    'job_performance', 'luxury', 'material_goods', 'mental_health', 'romanceable', 'safety',
    'shelter', 'social_wellbeing', 'stability', 'stamina', 'success', 'wealth_money',
    'personality_traits.openness', 'personality_traits.conscientiousness',
    'personality_traits.agreeableness', 'personality_traits.extraversion',
    'personality_traits.neuroticism',
}
_INVENTORY_PREDICATES = {
    'check_has_item_by_type', 'check_has_item_by_name', 'check_has_item_by_attribute_value',
}
_BOOLEAN_CONDITIONS = {'has_investment', 'has_job', 'romanceable'}
_OPERATORS = {'eq', 'ne', 'lt', 'le', 'gt', 'ge'}
_MARKERS = ('initiator', 'target')
_OPERATOR_SYMBOLS = {'==', '!=', '<', '<=', '>', '>='}


def _inventory_arguments(name, arguments, path):
    lookup = name.removeprefix('check_has_item_by_')
    if lookup == 'attribute_value':
        if not 2 <= len(arguments) <= 4:
            _fail(path, 'expected an item field, value and optional operator and category')
        field = _text(arguments[0], path)
        if field.startswith('_') or '.' in field:
            _fail(path, 'expected a public item field')
        value = arguments[1]
        if value is not None and type(value) not in (bool, int, float, str):
            _fail(path, 'expected a scalar item value')
        if len(arguments) == 4 and arguments[3] is not None:
            _inventory_categories(arguments[3], path)
    else:
        if not 1 <= len(arguments) <= 3:
            _fail(path, 'expected a name or category and optional amount and operator')
        if lookup == 'name':
            _text(arguments[0], path)
        else:
            _inventory_categories(arguments[0], path)
        if len(arguments) >= 2 and _runtime_real(arguments[1], path) < 0:
            _fail(path, 'expected a nonnegative quantity')
    if len(arguments) >= 3:
        op = _text(arguments[2], path)
        if op not in _OPERATORS | _OPERATOR_SYMBOLS:
            _fail(path, 'unsupported inventory operator')


def _inventory_categories(value, path):
    values = value if type(value) in (tuple, list) else (value,)
    if not values or any(ItemInventory._category(category) is None for category in values):
        _fail(path, 'unsupported inventory category')


def _condition_attribute(attribute, path):
    base, call, literal = _text(attribute, path).partition('(')
    if not call and base in _SCALAR_CONDITIONS:
        return {'kind': 'attribute', 'name': base}
    if call and base.startswith('inventory.') and base[10:] in _INVENTORY_PREDICATES and literal.endswith(')'):
        try:
            arguments = ast.literal_eval(literal[:-1])
        except (ValueError, SyntaxError, RecursionError):
            _fail(path, 'invalid inventory arguments')
        if isinstance(arguments, (list, tuple)):
            _inventory_arguments(base[10:], arguments, path)
            return {'kind': 'inventory', 'name': base[10:], 'arguments': pack_data(list(arguments), path)}
    _fail(path, f'unsupported condition attribute {attribute!r}')


def _condition_value(attribute, value, operator, path):
    if operator not in _OPERATORS:
        _fail(path, 'unsupported condition operator')
    if attribute == 'coordinates_location':
        return _tile(value, path) if operator == 'eq' else _fail(path, 'expected tile equality')
    if attribute.startswith('inventory.') or attribute in _BOOLEAN_CONDITIONS:
        if operator not in {'eq', 'ne'}:
            _fail(path, 'boolean condition requires an equality operator')
        return _boolean(value, path)
    return _runtime_real(value, path)


def _capture_condition(condition, entities, path):
    attribute = _condition_attribute(condition.attribute, f'{path}.attribute')
    if condition.attribute == 'coordinates_location' and type(condition.satisfy_value) is not tuple:
        _fail(f'{path}.value', 'live coordinate conditions require a tuple')
    value = _condition_value(condition.attribute, condition.satisfy_value, condition.operator, f'{path}.value')
    return {
        'name': _text(condition.name, f'{path}.name'),
        'attribute': attribute,
        'target': entities.capture(condition.target, f'{path}.target', markers=_MARKERS),
        'value': list(value) if condition.attribute == 'coordinates_location' else value,
        'operator': condition.operator,
        'weight': _runtime_real(condition.weight, f'{path}.weight'),
    }


def _restore_condition(record, entities, path, *, actor, goal_target):
    record = _object(record, path)
    attribute_path = f'{path}.attribute'
    typed = _object(record.get('attribute'), attribute_path)
    attribute = _text(typed.get('name'), attribute_path)
    kind = typed.get('kind')
    if kind == 'inventory' and attribute in _INVENTORY_PREDICATES:
        arguments = unpack_data(_array(typed.get('arguments'), attribute_path), attribute_path)
        _inventory_arguments(attribute, arguments, attribute_path)
        attribute = f'inventory.{attribute}({arguments!r})'
    elif kind != 'attribute' or attribute not in _SCALAR_CONDITIONS:
        _fail(attribute_path, 'unsupported condition attribute')
    op = _text(record.get('operator'), f'{path}.operator')
    if op not in _OPERATORS or 'value' not in record or 'target' not in record:
        _fail(path, 'expected supported operator, value and target')
    target = entities.restore(record['target'], f'{path}.target', markers=_MARKERS)
    if type(record['target']) is dict and record['target']['kind'] == 'buildings':
        _fail(f'{path}.target', 'building conditions are outside the graph condition contract')
    value = _condition_value(attribute, record['value'], op, f'{path}.value')
    if attribute == 'safety':
        subject = target
        if subject is None or type(subject) is str and subject == 'initiator':
            subject = actor
        elif type(subject) is str and subject == 'target':
            subject = goal_target
        try:
            subject, node = _resolve_action_entity(entities.graph, subject)
        except (KeyError, ValueError) as error:
            _fail(f'{path}.target', str(error))
        live = entities.graph.G.nodes[node]
        _runtime_real(live.get('safety', getattr(subject, 'safety', None)), f'{path}.target.safety')
    return Condition(_text(record.get('name'), f'{path}.name'), attribute, target,
                     value, op, _runtime_real(record.get('weight'), f'{path}.weight'))


def _goal_callbacks(actor):
    return {
        'evaluate_utility_function': actor.goap_planner.evaluate_goal_importance,
        'difficulty': actor.graph_manager.calculate_goal_difficulty,
        'completion_reward': actor.graph_manager.calculate_reward,
        'failure_penalty': actor.graph_manager.calculate_penalty,
        'completion_message': actor.prompt_builder.generate_completion_message,
        'failure_message': actor.prompt_builder.generate_failure_message,
    }


def _effects(data, path):
    return {_text(key, path): _runtime_real(value, f'{path}.{key}')
            for key, value in _object(data, path).items()}


def capture_goal(goal, actor, entities, path):
    if type(goal) not in (Goal, UtilityGoal):
        _fail(path, 'unsupported goal type')
    result = {
        'name': _text(goal.name, f'{path}.name'),
        'description': goal.description,
        'score': _runtime_real(goal.score, f'{path}.score'),
        'effects': _effects(goal.target_effects, f'{path}.effects'),
    }
    if type(goal) is UtilityGoal:
        return dict(result, kind='utility', priority=goal.priority, urgency=goal.urgency,
                    deadline=pack_data(goal.deadline, f'{path}.deadline'),
                    attributes=pack_data(goal.attributes, f'{path}.attributes'))
    if goal.character is not actor or goal.environment is not actor.graph_manager:
        _fail(path, 'unsupported goal or foreign actor binding')
    callbacks = {}
    for name, callback in _goal_callbacks(actor).items():
        supplied = getattr(goal, name)
        if supplied is not None and supplied != callback:
            _fail(f'{path}.{name}', 'unsupported goal callback')
        callbacks[name] = name if supplied is not None else None
    return dict(result, kind='character', goal_type=goal.goal_type,
                target=entities.capture(goal.target, f'{path}.target'),
                conditions=[
                    {'status': status, 'conditions': [
                        _capture_condition(condition, entities, f'{path}.conditions[{index}]')
                        for index, condition in enumerate(conditions)]}
                    for status, conditions in goal.completion_conditions.items()],
                callbacks=callbacks, criteria=pack_data(goal.criteria, f'{path}.criteria'),
                required_items=pack_data(goal.required_items, f'{path}.required_items'))


def restore_goal(record, actor, entities, path):
    record = _object(record, path)
    name = _text(record.get('name'), f'{path}.name')
    description = record.get('description')
    if type(description) is not str:
        _fail(f'{path}.description', 'expected a string')
    score = _runtime_real(record.get('score'), f'{path}.score')
    effects = _effects(record.get('effects'), f'{path}.effects')
    if record.get('kind') == 'utility':
        return UtilityGoal(name, effects, _runtime_real(record.get('priority'), f'{path}.priority'),
                           score, urgency=_runtime_real(record.get('urgency'), f'{path}.urgency'),
                           description=description, deadline=unpack_data(record.get('deadline'), path),
                           attributes=unpack_data(_object(record.get('attributes'), f'{path}.attributes'), path))
    if record.get('kind') != 'character' or 'target' not in record:
        _fail(path, 'expected a supported goal kind and target')
    callbacks = _object(record.get('callbacks'), f'{path}.callbacks')
    bound = _goal_callbacks(actor)
    if callbacks.keys() != bound.keys():
        _fail(f'{path}.callbacks', 'expected the supported goal callback slots')
    for slot, identifier in callbacks.items():
        if identifier is None:
            bound[slot] = None
        elif identifier != slot:
            _fail(f'{path}.callbacks.{slot}', 'unknown callback')
    target = entities.restore(record['target'], f'{path}.target')
    conditions = {}
    for index, bucket in enumerate(_array(record.get('conditions'), f'{path}.conditions')):
        where = f'{path}.conditions[{index}]'
        bucket = _object(bucket, where)
        status = _boolean(bucket.get('status'), f'{where}.status')
        if status in conditions:
            _fail(where, 'duplicate condition bucket')
        conditions[status] = [
            _restore_condition(condition, entities, f'{where}[{position}]', actor=actor, goal_target=target)
            for position, condition in enumerate(_array(bucket.get('conditions'), where))
        ]
    criteria = unpack_data(_array(record.get('criteria'), f'{path}.criteria'), path)
    for criterion in criteria:
        _object(criterion, f'{path}.criteria')
    try:
        goal = Goal(description=description, character=actor, name=name, score=score,
                    target=target,
                    completion_conditions=conditions, criteria=criteria, graph_manager=actor.graph_manager,
                    goal_type=_text(record.get('goal_type'), f'{path}.goal_type'), target_effects=effects,
                    **bound)
    except (TypeError, ValueError, AttributeError) as error:
        _fail(path, f'invalid goal contract: {error}')
    goal.required_items = restore_requirements(record.get('required_items'), f'{path}.required_items')
    return goal


def restore_requirements(data, path):
    requirements = unpack_data(_array(data, path), path)
    for entry in requirements:
        if type(entry) is dict:
            continue
        if type(entry) is tuple and len(entry) == 2 and type(entry[0]) is dict:
            amount = entry[1]
            if type(amount) is bool or _runtime_real(amount, path) >= 0:
                continue
        _fail(path, 'invalid item requirement')
    return requirements


# The daily catalog is shared with live planning. Contextual offers (e.g. a quote
# or work occurrence) need the economic/scheduler handoff to survive a restart.
_ACTION_NAMES = {
    'noop': 'NoOp', 'wander': 'Wander', 'rest': 'Rest',
    'leisure': 'Leisure Activity', 'exercise': 'Exercise',
}
_PHASES = {'READY', 'RUNNING', 'COMPLETE', 'BLOCKED', 'RECOVERING', 'ERROR'}


def _tile(value, path):
    if type(value) not in (tuple, list) or len(value) != 2:
        _fail(path, 'expected a tile coordinate')
    for coordinate in value:
        _integer(coordinate, path)
    return tuple(value)


def _capture_scheduler_key(value, path):
    def capture(item):
        if isinstance(item, UUID):
            return {'uuid': str(item)}
        if type(item) is tuple:
            return {'tuple': [capture(entry) for entry in item]}
        if type(item) in (set, frozenset):
            values = [capture(entry) for entry in item]
            return {'set': sorted(values, key=lambda entry: json.dumps(entry, sort_keys=True,
                                                                      separators=(',', ':')))}
        if type(item) in (dict, list):
            _fail(path, 'expected a typed scheduler key')
        _json_data(item, path)
        return item

    try:
        return capture(value)
    except RecursionError:
        _fail(path, 'scheduler key is too deeply nested')


def _restore_scheduler_key(value, path):
    def restore(item):
        if type(item) is dict:
            if set(item) == {'uuid'}:
                return _uuid(item['uuid'], path)
            if set(item) == {'tuple'}:
                return tuple(restore(entry) for entry in _array(item['tuple'], path))
            if set(item) == {'set'}:
                items = [restore(entry) for entry in _array(item['set'], path)]
                try:
                    result = frozenset(items)
                except TypeError:
                    _fail(path, 'scheduler set contains an unhashable item')
                if len(result) != len(items):
                    _fail(path, 'scheduler set contains duplicate items')
                return result
            _fail(path, 'invalid scheduler key')
        if type(item) is list:
            _fail(path, 'expected a typed scheduler key')
        _json_data(item, path)
        return item

    try:
        return restore(value)
    except RecursionError:
        _fail(path, 'scheduler key is too deeply nested')


def _uuid(value, path):
    try:
        return UUID(_text(value, path))
    except ValueError:
        _fail(path, 'expected a UUID')


def _village_action(data, actor, path):
    from village_economy_scenario import HOME, MARKET, WORKSHOP, home_rest_action, move_action

    graph = actor.graph_manager
    economy = getattr(graph, 'economic_simulation', None)
    terms = getattr(economy, 'village_terms', None)
    if terms is None:
        _fail(path, 'village action requires village terms')
    kind = data.get('kind')
    if kind == 'move':
        start = _tile(data.get('from'), f'{path}.from')
        end = _tile(data.get('to'), f'{path}.to')
        if (sum(abs(a - b) for a, b in zip(start, end)) != 1
                or any(not HOME[i] <= point[i] <= max(MARKET[i], WORKSHOP[i])
                       for point in (start, end) for i in range(2))):
            _fail(path, 'expected adjacent village tiles')
        return move_action(graph, start, end)
    if kind == 'home_rest':
        return home_rest_action(graph)
    slot = data.get('slot')
    _integer(slot, f'{path}.slot')
    if kind in {'work', 'buy_food', 'eat'}:
        current_slot = economy.work_slot if kind == 'work' else economy.meal_slot
        if slot > current_slot:
            _fail(f'{path}.slot', 'action slot is later than the saved economy clock')
    if kind == 'work':
        action = WorkAction.for_actor(actor, graph, occurrence=slot)
        if action is None or action.job_type != data.get('role'):
            _fail(path, 'shift binding disagrees with the saved role')
        return action
    identity = _uuid(data.get('item_id'), f'{path}.item_id')
    if kind == 'buy_food':
        seller = _uuid(data.get('seller_id'), f'{path}.seller_id')
        price = _runtime_real(data.get('price'), f'{path}.price')
        if seller != terms.market_id or price != terms.meal_price:
            _fail(path, 'purchase binding disagrees with village market terms')
        return BuyFoodAction.for_village_binding(identity, actor.uuid, seller, price, slot, graph)
    if kind == 'eat':
        name = _text(data.get('item_name'), f'{path}.item_name')
        delta = _runtime_real(data.get('hunger_delta'), f'{path}.hunger_delta')
        if not -100 <= delta < 0:
            _fail(path, 'invalid nutrition binding')
        action = EatAction(name, name=f'Eat {name}', graph_manager=graph, cost=.05)
        action.food_id, action.offered_slot, action.expected_hunger_delta = identity, slot, delta
        action.effects = action._need_effects(delta, action.energy_gain)
        return action
    _fail(path, 'unknown village action')


def _village_action_data(action, path):
    if type(action) is Action and action.name == 'Move':
        try:
            return {'kind': 'move', 'from': list(action.preconditions[0].satisfy_value),
                    'to': list(action.effects[0]['change_value'])}
        except (AttributeError, IndexError, KeyError, TypeError):
            _fail(path, 'unsupported malformed village move')
    if type(action) is Action and action.name == 'Rest at home':
        return {'kind': 'home_rest'}
    if type(action) is WorkAction and action.planning_shift:
        return {'kind': 'work', 'role': action.job_type, 'slot': action.occurrence}
    if type(action) is BuyFoodAction:
        return dict(kind='buy_food', item_id=str(action.item_key), seller_id=str(action.target),
                    price=action.unit_price, slot=action.purchase_slot)
    if type(action) is EatAction and action.food_id is not None:
        return dict(kind='eat', item_id=str(action.food_id), item_name=action.item_name,
                    slot=action.offered_slot, hunger_delta=action.expected_hunger_delta)
    return None



def _action_catalog(strategy, actor):
    by_name = {action.name: action for action in strategy._build_daily_action_candidates(actor)}
    return {key: by_name[name] for key, name in _ACTION_NAMES.items()}


def _capture_execution(execution, actor, strategy, entities, path):
    if execution is None:
        return None
    if execution['phase'] not in _PHASES:
        _fail(path, 'unsupported execution phase')
    request = execution['request']
    source = execution['source']
    _validate_source(source, path)
    catalog = _action_catalog(strategy, actor)
    if source.startswith('event:') and request is not None:
        catalog.update({f'event:{index}': action for index, action in enumerate(
            strategy._event_planning_actions(source[6:], request.goal))})

    def capture_action(action):
        for key, candidate in catalog.items():
            if _same_action(action, candidate, strategy, actor):
                return key
        if source == VILLAGE_PLAN_SOURCE:
            data = _village_action_data(action, path)
            if data is not None and _same_action(action, _village_action(data, actor, path), strategy, actor):
                return data
        _fail(path, f'unsupported scheduled action {action.name!r}')

    def capture_actions(actions):
        return [capture_action(action) for action in actions]

    saved_request = None if request is None else {
        'id': request.request_id, 'source': request.source, 'priority': list(request.priority),
        'goal': capture_goal(request.goal, actor, entities, f'{path}.request.goal'),
        'extra_actions': capture_actions(request.extra_actions),
    }
    return dict(request=saved_request, actions=capture_actions(execution['actions']),
                cursor=execution['cursor'], phase=execution['phase'], reason=execution['reason'],
                arrival=execution['arrival'], revision=execution['revision'],
                priority=list(execution['priority']), source=source,
                event_origin=dict(vars(execution['event_origin'])) if execution['event_origin'] is not None else None,
                blocked_at=execution['blocked_at'], recoveries=execution['recoveries'],
                recovery_pending=(execution.get('recovery_incident') is not None
                                  or execution.get('recovery_pending', False)),
                excluded=_capture_scheduler_key(execution['excluded'], path),
                fingerprint=_capture_scheduler_key(execution['fingerprint'], path),
                failed_action=(capture_action(execution['failed_action'])
                               if execution['failed_action'] is not None else None))


def capture_plans(controller, actor_ids, entities):
    plans = []
    for record in controller._plan_records.values():
        actor = record['actor']
        actor_id = actor_ids[actor.uuid]
        path = f'plans[{actor_id!r}]'
        if record.get('autonomous_failure'):
            _fail(path, 'autonomous failure context requires full scheduler restoration')
        plans.append({'actor_id': actor_id, 'state': {
            'interval_fraction': record['accumulator'] / controller._action_interval,
            'active': _capture_execution(record['active'], actor, controller.strategy_manager, entities, path),
            'pending': [_capture_execution(entry, actor, controller.strategy_manager, entities, path)
                        for entry in record['pending']],
        }})
    return plans


def _priority(value, path):
    values = _array(value, path)
    if len(values) != 2:
        _fail(path, 'expected two priority values')
    return tuple(_runtime_real(item, path) for item in values)


def _same_action(action, candidate, strategy, actor):
    return (type(action) is type(candidate) and action.name == candidate.name
            and action.graph_manager is actor.graph_manager and action.cost == candidate.cost
            and strategy.action_key(action, actor) == strategy.action_key(candidate, actor))


def _validate_source(source, path):
    if _text(source, f'{path}.source').startswith('scenario:') and source != VILLAGE_PLAN_SOURCE:
        _fail(f'{path}.source', 'unsupported scenario request')


def _restore_execution(data, actor, catalog, strategy, entities, state, path):
    data = _object(data, path)
    source = data.get('source')
    _validate_source(source, path)
    catalog = dict(catalog)
    spec = data.get('request')
    goal = None
    if spec is not None:
        spec = _object(spec, f'{path}.request')
        goal = restore_goal(spec.get('goal'), actor, entities, f'{path}.request.goal')
        if source.startswith('event:'):
            catalog.update({f'event:{index}': action for index, action in enumerate(
                strategy._event_planning_actions(source[6:], goal))})

    def restore_action(value, where):
        if type(value) is dict and source == VILLAGE_PLAN_SOURCE:
            return _village_action(value, actor, where)
        key = _text(value, where)
        if key not in catalog:
            _fail(where, f'unknown scheduled action {key!r}')
        return deepcopy(catalog[key], {id(actor.graph_manager): actor.graph_manager})

    def restore_actions(values, where):
        return tuple(restore_action(value, where) for value in _array(values, where))

    actions = restore_actions(data.get('actions'), f'{path}.actions')
    phase = _text(data.get('phase'), f'{path}.phase')
    cursor, arrival, revision = (data.get(key) for key in ('cursor', 'arrival', 'revision'))
    for key, value in (('cursor', cursor), ('arrival', arrival), ('revision', revision)):
        _integer(value, f'{path}.{key}')
    if phase not in _PHASES or cursor > len(actions) or not arrival:
        _fail(path, 'invalid execution phase, cursor or arrival')
    if phase == 'RUNNING' and (cursor >= len(actions) or not revision):
        _fail(f'{path}.cursor', 'running execution needs a next action and revision')
    if phase == 'READY' and cursor:
        _fail(f'{path}.cursor', 'ready execution must be at its first action')
    if 'request' not in data:
        _fail(f'{path}.request', 'required field')
    priority = _priority(data.get('priority'), f'{path}.priority')
    reason = data.get('reason')
    if type(reason) is not str:
        _fail(f'{path}.reason', 'expected a string')
    request = None
    if data['request'] is None:
        if source != 'sequence' or not actions or revision != 1 or phase in {'BLOCKED', 'RECOVERING'}:
            _fail(f'{path}.request', 'only a valid action sequence can omit its request')
        if phase == 'COMPLETE' and cursor != len(actions):
            _fail(f'{path}.cursor', 'a completed action sequence must have consumed its actions')
    else:
        if spec.get('source') != source:
            _fail(f'{path}.request.source', 'inconsistent request source')
        if phase == 'READY' and actions:
            _fail(f'{path}.actions', 'a ready goal request cannot have an installed plan')
        if isinstance(goal, UtilityGoal):
            for attribute in goal.target_effects:
                where = f'{path}.request.goal.effects.{attribute}'
                _runtime_real(state.get(_canonical_attribute(attribute), state.get(attribute)), where)
        request = PlanRequest(actor.uuid, goal, source, _priority(spec.get('priority'), f'{path}.request.priority'),
                              restore_actions(spec.get('extra_actions'), f'{path}.request.extra_actions'),
                              request_id=_text(spec.get('id'), f'{path}.request.id'))
    origin = data.get('event_origin')
    if origin is not None:
        origin = _object(origin, f'{path}.event_origin')
        origin = EventOrigin(*(_text(origin.get(key), f'{path}.event_origin.{key}')
                               for key in ('occurrence_id', 'name', 'event_type', 'route')))
        if request is None or source != f'event:{origin.event_type}':
            _fail(f'{path}.event_origin', 'origin disagrees with the request source')
    excluded = _restore_scheduler_key(data.get('excluded', {'set': []}), f'{path}.excluded')
    if (not isinstance(excluded, frozenset)
            or any(not isinstance(key, tuple) or len(key) != 7 for key in excluded)):
        _fail(f'{path}.excluded', 'expected a set of action keys')
    fingerprint = _restore_scheduler_key(data.get('fingerprint'), f'{path}.fingerprint')
    blocked = _runtime_real(data.get('blocked_at', 0), f'{path}.blocked_at')
    if (blocked < 0 or (fingerprint is not None and
                        (not isinstance(fingerprint, tuple) or len(fingerprint) != 6
                         or any(not isinstance(part, tuple) for part in fingerprint[:3])
                         or not isinstance(fingerprint[3], frozenset)
                         or any(type(part) is not int for part in fingerprint[4:])))
            or (phase == 'BLOCKED' and fingerprint is None)):
        _fail(path, 'invalid blocked execution')
    recoveries = data.get('recoveries', 0)
    _integer(recoveries, f'{path}.recoveries')
    recovery_pending = _boolean(data.get('recovery_pending', False), f'{path}.recovery_pending')
    if recovery_pending and request is None:
        _fail(f'{path}.recovery_pending', 'recovery requires a goal request')
    failed = data.get('failed_action')
    return dict(request=request, actions=actions, cursor=cursor, phase=phase, reason=reason,
                arrival=arrival, revision=revision, priority=priority, source=source, event_origin=origin,
                excluded=set(excluded), recoveries=recoveries, recovery_pending=recovery_pending,
                failed_action=None if failed is None else restore_action(failed, f'{path}.failed_action'),
                blocked_at=blocked, fingerprint=fingerprint)


def restore_plans(records, active, strategy, entities):
    result = {}
    arrivals, request_ids = set(), set()
    for row in records:
        identifier = row['actor_id']
        path = f'plans[{identifier!r}]'
        if identifier not in active:
            _fail(path, 'execution actor is missing from the active roster')
        actor = active[identifier]
        data = row['state']
        fraction = _runtime_real(data.get('interval_fraction'), f'{path}.interval_fraction')
        if not 0 <= fraction < 1:
            _fail(f'{path}.interval_fraction', 'expected a fraction in [0, 1)')
        catalog = _action_catalog(strategy, actor)
        state = strategy.goap_planner._planning_snapshot(strategy.get_character_planning_state(actor))
        if 'active' not in data:
            _fail(f'{path}.active', 'required field')
        current = (None if data['active'] is None else
                   _restore_execution(data['active'], actor, catalog, strategy, entities, state, f'{path}.active'))
        pending = [_restore_execution(entry, actor, catalog, strategy, entities, state, f'{path}.pending[{index}]')
                   for index, entry in enumerate(_array(data.get('pending'), f'{path}.pending'))]
        for entry in pending if current is None else [current, *pending]:
            request = entry['request']
            if entry['arrival'] in arrivals or (request is not None and request.request_id in request_ids):
                _fail(path, 'duplicate request ID or arrival')
            arrivals.add(entry['arrival'])
            if request is not None:
                request_ids.add(request.request_id)
        result[actor.uuid] = dict(actor=actor, interval_fraction=fraction, active=current, pending=pending)
    return result
