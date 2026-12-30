"""Dynamic and Extensible Actions
Action Templates:
Design actions as templates that can be instantiated with specific parameters. This allows new actions to be defined or modified without hard-coding every possibility.
Actions should include not just conditions and effects but also metadata that defines how they integrate with the graph (e.g., which nodes or edges they affect).

Dynamic Action Generation:
Implement a system where actions can be generated or modified based on game events, player inputs, or character development.
For instance, if a new technology is discovered in the game, related actions (like "Study Technology") can be dynamically added to the characters' possible actions.

"""

import ast
import importlib
import inspect
import math
from collections.abc import Mapping
from contextvars import ContextVar

import json
from uuid import UUID
import logging
import operator

from pyparsing import Char
# Removed unused torch import that was causing import errors


# from tiny_characters import Character


# from tiny_types import GraphManager as self.graph_manager
from tiny_types import Character, Location, ItemObject, Event
from tiny_util_funcs import is_numeric
from runtime_recovery import WorldIntegrityError, note_attempt_failure

# from tiny_graph_manager import GraphManager

# self.graph_manager = GraphManager()

logger = logging.getLogger(__name__)


_ATTRIBUTE_ALIASES = {
    "health": "health_status",
    "hunger": "hunger_level",
    "money": "wealth_money",
    "wealth": "wealth_money",
    "satisfaction": "current_satisfaction",
}
_NUMERIC_ATTRIBUTES = {
    "energy", "health_status", "hunger_level", "wealth_money",
    "job_performance", "happiness", "social_wellbeing", "mental_health",
    "current_satisfaction",
}
# Core needs use native 0-100 units (#740); scalar effects on them are clamped
# so deltas, `add:`, and numeric `set:` cannot push them outside the scale.
_NEEDS_SCALAR_CLAMP_ATTRIBUTES = {
    "energy", "hunger_level", "health_status", "mental_health",
    "social_wellbeing", "job_performance", "current_satisfaction",
}
_EFFECT_TARGETS = {"initiator", "target", "target_character_in_location"}
_MISSING = object()
_ATTRIBUTE_WRITES = ContextVar('attribute_writes', default=())


def _canonical_attribute(attribute):
    if not isinstance(attribute, str) or not attribute.strip():
        raise ValueError(f"Invalid action attribute: {attribute!r}")
    return _ATTRIBUTE_ALIASES.get(attribute, attribute)


def fixture_units_to_native(value):
    """Convert a village-economy-v1 fixture need unit to native runtime units.

    The versioned fixture (docs/superpowers/specs/2026-10-20-issue-724-mvp-contract.md,
    section 3) specifies 0-10 energy/hunger values, thresholds, and deltas.
    Runtime needs are native 0-100 (#740). This is a documented boundary:
    ordinary runtime inputs are native at every magnitude and must never pass
    through this conversion.
    """
    return float(value) * 10.0


def native_units_to_fixture(value):
    """Convert a native 0-100 need value to village-economy-v1 fixture units for reporting."""
    return float(value) / 10.0


def clamp_need_value(attribute, value):
    """Bound a finite need result: 0-100 points, or 0-1 happiness (#740)."""
    if (
        (attribute in _NEEDS_SCALAR_CLAMP_ATTRIBUTES or attribute == "happiness")
        and isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
    ):
        return max(0.0, min(1.0 if attribute == "happiness" else 100.0, value))
    return value


def _resolve_action_entity(manager, identifier, node_type=None):
    # Legacy adapters only provide update_node_attribute.
    resolve = getattr(type(manager), "resolve_node", None)
    node = resolve(manager, identifier, node_type) if resolve is not None else None
    entity = manager.get_node_entity(node) if node is not None else identifier
    if entity is None or isinstance(entity, (str, UUID)):
        raise ValueError(f"No entity for action identifier {identifier!r}")
    return entity, node


def resolve_registered_actor(manager, identifier):
    """Resolve a live Character by identity, UUID, name or a unique casefold alias."""
    from world_state import UnknownNodeError

    try:
        actor, _ = _resolve_action_entity(manager, identifier, "character")
    except UnknownNodeError:
        if not isinstance(identifier, str):
            raise
        matches = [
            actor for actor in manager.characters.values()
            if actor.name.strip().casefold() == identifier.strip().casefold()
        ]
        if len(matches) != 1:
            raise ValueError(f"Unknown or ambiguous actor: {identifier!r}")
        actor, _ = _resolve_action_entity(manager, matches[0], "character")
    if hasattr(identifier, "uuid") and actor is not identifier:
        raise ValueError("Actor object has been replaced")
    return actor


def _read_effect_value(target, node, manager, attribute, *, default=0):
    if node is not None and attribute in manager.G.nodes[node]:
        return manager.G.nodes[node][attribute]
    return getattr(target, attribute, default)


def _write_synchronized_attribute(target, node, manager, attribute, calculate):
    """Commit one attribute, restoring its prior presence and values on failure."""
    key = (id(manager), type(target), getattr(target, 'uuid', id(target)), attribute)
    active = next((scope for scope in _ATTRIBUTE_WRITES.get() if scope['key'] == key), None)
    old_object = getattr(target, attribute, _MISSING)

    def restore_object():
        if getattr(target, attribute, _MISSING) is not old_object:
            if old_object is _MISSING:
                delattr(target, attribute)
            else:
                setattr(target, attribute, old_object)

    if active is not None:
        if active['committing']:
            raise RuntimeError('Cannot mutate an attribute during its graph commit')
        # A legacy method can call synchronized setters for its declared field.
        # It sees staged values, while its enclosing effect owns the graph write.
        try:
            value = calculate(getattr(target, attribute, 0))
            if value is None:
                restore_object()
            else:
                setattr(target, attribute, value)
            return value
        except Exception:
            restore_object()
            raise

    live_graph = manager.G if node is not None else None
    world_state = getattr(manager, 'world_state', None) if live_graph is not None else None

    def check_binding():
        if live_graph is not None and (manager.G is not live_graph
                or (world_state is not None and (
                    manager.world_state is not world_state or world_state.graph is not live_graph))):
            raise WorldIntegrityError(f'Authoritative graph changed during {attribute} write')

    check_binding()
    graph_data = live_graph.nodes[node] if live_graph is not None else None
    old_graph = graph_data.get(attribute, _MISSING) if graph_data is not None else _MISSING
    old_aliases = {alias: graph_data[alias] for alias, canonical in _ATTRIBUTE_ALIASES.items()
                   if canonical == attribute and graph_data is not None and alias in graph_data}

    def matches(actual, expected):
        return actual is expected or (type(actual) is type(expected)
                                      and type(actual) in (bool, int, float, str)
                                      and actual == expected)

    def check_stores(object_value, graph_value, aliases):
        check_binding()
        if not matches(getattr(target, attribute, _MISSING), object_value):
            raise RuntimeError(f'Object readback disagrees for {attribute}')
        if graph_data is not None:
            current_data = manager.G.nodes[node]
            if (current_data is not graph_data
                    or not matches(current_data.get(attribute, _MISSING), graph_value)
                    or any(not matches(current_data.get(key, _MISSING), value)
                           for key, value in aliases.items())):
                raise RuntimeError(f'Graph readback disagrees for {attribute}')

    scope = {'key': key, 'committing': False}
    token = _ATTRIBUTE_WRITES.set((*_ATTRIBUTE_WRITES.get(), scope))
    try:
        current = _read_effect_value(target, node, manager, attribute)
        if graph_data is not None and attribute in graph_data:
            setattr(target, attribute, current)
        value = calculate(current)
        if value is None:
            restore_object()
            return None
        check_binding()
        setattr(target, attribute, value)
        identifier = node if node is not None else (
            getattr(target, "uuid", None) or getattr(target, "name", None)
        )
        if manager is not None and identifier is not None:
            scope['committing'] = True
            check_binding()
            manager.update_node_attribute(identifier, attribute, value)
            for alias in old_aliases:
                graph_data[alias] = value
            if graph_data is not None:
                check_stores(value, value, dict.fromkeys(old_aliases, value))
    except Exception as error:
        try:
            if graph_data is not None:
                graph_data.update(old_aliases)
                if old_graph is _MISSING:
                    graph_data.pop(attribute, None)
                else:
                    graph_data[attribute] = old_graph
            restore_object()
            check_stores(old_object, old_graph, old_aliases)
        except Exception as restoration_error:
            raise WorldIntegrityError(
                f'Cannot verify restoration of {attribute}', restoration_error=restoration_error,
            ) from error
        raise
    finally:
        _ATTRIBUTE_WRITES.reset(token)
    return value


def _validate_numeric_change(attribute, current, value):
    """Preserve nonnumeric state assignments while rejecting invalid numbers."""
    if value is None:
        return None
    numeric_field = (attribute in _NUMERIC_ATTRIBUTES
                     or isinstance(current, (int, float)) and not isinstance(current, bool)
                     or isinstance(value, (int, float)) and not isinstance(value, bool))
    if numeric_field and (not isinstance(value, (int, float))
                          or isinstance(value, bool) or not math.isfinite(value)):
        raise ValueError(f'Invalid numeric value for {attribute!r}: {value!r}')
    return value


def apply_attribute_change(target, graph_manager, attribute, calculate, *, node_type="character"):
    """Apply a state change, validating numeric fields in native units."""
    if graph_manager is None and getattr(type(target), '_mutate_scalar', None) is not None:
        raise ValueError('Native Character updates require a GraphManager')
    attribute = _canonical_attribute(attribute)
    target, node = _resolve_action_entity(graph_manager, target, node_type)
    has_current_value = _read_effect_value(
        target, node, graph_manager, attribute, default=_MISSING) is not _MISSING

    def calculate_scalar(current):
        # Zero remains the arithmetic default for an absent field, without
        # imposing a numeric type on its first explicit assignment.
        value = _validate_numeric_change(
            attribute, current if has_current_value else _MISSING, calculate(current))
        return clamp_need_value(attribute, value)

    return _write_synchronized_attribute(target, node, graph_manager, attribute, calculate_scalar)


def invoke_action(action, character=None, graph_manager=None, *, legacy_target=None):
    """Select the execution signature before calling the action exactly once."""
    execute = action.execute
    if character is None:
        character = getattr(action, "initiator", None)
    try:
        parameters = inspect.signature(execute).parameters
    except (TypeError, ValueError):
        parameters = {}
    if isinstance(action, Action) and character is not None:
        manager = action.graph_manager if graph_manager is None else graph_manager
        character, _ = _resolve_action_entity(manager, character, "character")
    keyword_parameters = {
        name for name, p in parameters.items()
        if p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    }
    modern = {"character": character, "graph_manager": graph_manager}
    legacy = {"initiator": character, "target": legacy_target}
    has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    if keyword_parameters.intersection(modern) or (
        has_kwargs and not keyword_parameters.intersection(legacy)
    ):
        arguments = modern
    else:
        arguments = legacy
    return execute(**{name: value for name, value in arguments.items()
                      if has_kwargs or name in keyword_parameters})


class _AttributeEffect:
    """A validated declared effect. Legacy callbacks execute only at write time."""

    def __init__(self, descriptor):
        if not isinstance(descriptor, Mapping):
            raise ValueError(f"Expected an effect descriptor, got {descriptor!r}")
        self.targets = descriptor.get("targets", ())
        if not isinstance(self.targets, (list, tuple)) or any(
            token not in _EFFECT_TARGETS for token in self.targets
        ):
            raise ValueError(f"Invalid effect targets: {self.targets!r}")
        self.attribute = _canonical_attribute(descriptor["attribute"])
        if self.attribute in {"name", "uuid"} or self.attribute.startswith("_"):
            raise ValueError(f"Cannot write protected field {self.attribute!r}")
        self.change = descriptor["change_value"]
        self.operation = "set"
        if isinstance(self.change, (int, float)) and not isinstance(self.change, bool):
            self.operation = "add"
        elif isinstance(self.change, str):
            if self.change.startswith("add:"):
                self.operation = "add"
                self.change = float(self.change[4:])
            elif self.change.startswith("set:"):
                value = self.change[4:]
                self.change = float(value) if is_numeric(value) else value
            else:
                self.operation = "legacy-string"
        if isinstance(self.change, float) and not math.isfinite(self.change):
            raise ValueError(f"Non-finite effect for {self.attribute!r}")

    def is_dynamic(self, target):
        return callable(self.change) or (
            self.operation == "legacy-string" and callable(getattr(target, self.change, None))
        )

    def scalar_result(self, current):
        if self.operation == "add":
            if not isinstance(current, (int, float)):
                raise ValueError(f"Cannot add to non-numeric {self.attribute!r}")
            value = current + self.change
        else:
            value = self.change
        value = clamp_need_value(self.attribute, value)
        return self._validate_value(value)

    def _validate_value(self, value):
        if value is None:
            return None
        if self.attribute in _NUMERIC_ATTRIBUTES and (
            isinstance(value, bool) or not isinstance(value, (int, float))
            or isinstance(value, float) and not math.isfinite(value)
        ):
            raise ValueError(f"Expected a finite numeric value for {self.attribute!r}")
        if self.attribute in {"location", "inventory"} and isinstance(value, (str, int, float)):
            raise ValueError(f"Expected a domain object for {self.attribute!r}")
        return clamp_need_value(self.attribute, value)

    def apply(self, target, node, manager):
        def calculate(current):
            if callable(self.change):
                return self._validate_value(self.change(current))
            if self.is_dynamic(target):
                # Legacy methods read the object directly. Seed only their
                # declared field, inside its existing rollback scope.
                if node is not None and self.attribute in manager.G.nodes[node]:
                    if getattr(target, self.attribute, _MISSING) != current:
                        setattr(target, self.attribute, current)
                getattr(target, self.change)()
                return self._validate_value(getattr(target, self.attribute, current))
            return self.scalar_result(current)

        _write_synchronized_attribute(target, node, manager, self.attribute, calculate)


class State:
    """State class to represent the current state of the character/object/etc. It stores attributes and their values. All game objects have a state, and actions can change these states."""

    def __init__(self, dict_or_obj):
        self.dict_or_obj = dict_or_obj
        self.ops = {
            "gt": operator.gt,
            "lt": operator.lt,
            "eq": operator.eq,
            "ge": operator.ge,
            "le": operator.le,
            "ne": operator.ne,
        }
        self.symb_map = {
            ">": "gt",
            "<": "lt",
            "==": "eq",
            ">=": "ge",
            "<=": "le",
            "!=": "ne",
        }

    def __getitem__(self, key):
        return self._read(key, default=0)

    def _read(self, key, *, default):
        if "(" in key and key.endswith(")"):
            key, arg_str = key[:-1].split("(", 1)
            try:
                args = json.loads(arg_str)
            except json.JSONDecodeError:
                args = ast.literal_eval(arg_str)
            if not isinstance(args, (list, tuple)):
                raise ValueError("Condition call arguments must be a literal list or tuple")
        else:
            args = []

        keys = key.split(".")
        val = self.dict_or_obj  # Start with the underlying data, not the State object itself
        for k in keys:
            if isinstance(val, Mapping):
                val = val.get(k, _MISSING)
            else:
                val = getattr(val, k, _MISSING)
            if val is _MISSING:
                return default

        if callable(val):
            return val(*args)
        else:
            return val

    def get(self, key, default=None):
        keys = key.split(".")
        val = self.dict_or_obj
        for k in keys:
            if isinstance(val, dict):
                val = val.get(k)
            else:
                val = getattr(val, k, None)
            if val is None:
                return default
        return val

    def __setitem__(self, key, value):
        self.dict_or_obj[key] = value

    def __str__(self):
        if self.dict_or_obj is None:
            return "State object with no data"
        if isinstance(self.dict_or_obj, dict):
            return ", ".join([f"{key}: {val}" for key, val in self.dict_or_obj.items()])
        elif type(self.dict_or_obj).__name__ == "Character":
            Character = importlib.import_module("tiny_characters").Character

            return f"State object of Character object {self.dict_or_obj.name}"
        elif type(self.dict_or_obj).__name__ == "Location":
            Location = importlib.import_module("tiny_locations").Location

            return f"State object of Location object {self.dict_or_obj.name} with coordinates ({self.dict_or_obj.x}, {self.dict_or_obj.y})"
        elif type(self.dict_or_obj).__name__ == "ItemObject":
            ItemObject = importlib.import_module("tiny_items").ItemObject

            return f"State object of Item object {self.dict_or_obj.name} with type {self.dict_or_obj.item_type} and value {self.dict_or_obj.value}, and weight {self.dict_or_obj.weight}, and quantity {self.dict_or_obj.quantity}"
        elif type(self.dict_or_obj).__name__ == "Event":
            Event = importlib.import_module("tiny_events").Event

            return f"State object of Event object {self.dict_or_obj.name} with date {self.dict_or_obj.date} and type {self.dict_or_obj.event_type} and importance {self.dict_or_obj.importance} and impact {self.dict_or_obj.impact} at coordinates {self.dict_or_obj.coordinates_location}"
        elif type(self.dict_or_obj).__name__ == "Goal":
            Goal = importlib.import_module("tiny_characters").Goal

            return f"State object of Goal object {self.dict_or_obj.name} with priority {self.dict_or_obj.priority} and deadline {self.dict_or_obj.deadline} and description {self.dict_or_obj.description}"
        elif type(self.dict_or_obj).__name__ == "Plan":
            Plan = importlib.import_module("tiny_characters").Plan

            return f"State object of Plan object {self.dict_or_obj.name} with actions {self.dict_or_obj.actions} and goal {self.dict_or_obj.goal}"
        elif type(self.dict_or_obj).__name__ == "Building":
            Building = importlib.import_module("tiny_buildings").Building

            return f"State object of Building object {self.dict_or_obj.name} with type {self.dict_or_obj.building_type} and coordinates {self.dict_or_obj.x}, {self.dict_or_obj.y} and size {self.dict_or_obj.area()} and value {self.dict_or_obj.price_value}. It has {self.dict_or_obj.num_rooms} rooms and {self.dict_or_obj.stories} floors and is owned by {self.dict_or_obj.owner}"
        elif isinstance(self.dict_or_obj, str):
            return self.dict_or_obj
        elif isinstance(self.dict_or_obj, list):
            return ", ".join([str(item) for item in self.dict_or_obj])
        elif isinstance(self.dict_or_obj, set):
            return ", ".join([str(item) for item in self.dict_or_obj])
        elif isinstance(self.dict_or_obj, tuple):
            return ", ".join([str(item) for item in self.dict_or_obj])

    def compare_to_condition(self, condition, *, attribute=None):
        # Live action conditions supply the canonical field and require it to exist.
        value = (self[condition.attribute] if attribute is None
                 else self._read(attribute, default=_MISSING))
        if value is _MISSING:
            raise ValueError(f"Missing condition attribute {attribute!r}")
        op = self.symb_map.get(condition.operator, condition.operator)
        return self.ops[op](value, condition.satisfy_value)

    def __eq__(self, other):
        if not isinstance(other, State):
            if isinstance(other, dict):
                return self.dict_or_obj == other
            if isinstance(other, list):
                return self.dict_or_obj == other
            if isinstance(other, set):
                return self.dict_or_obj == other
            if isinstance(other, tuple):
                return self.dict_or_obj == other
            if isinstance(other, str):
                return self.dict_or_obj == other
            if isinstance(other, int):
                return self.dict_or_obj == other
            if isinstance(other, float):
                return self.dict_or_obj == other
            if isinstance(other, bool):
                return self.dict_or_obj == other
            if type(self.dict_or_obj).__name__ == "Character":
                Character = importlib.import_module("tiny_characters").Character

                return self.dict_or_obj == other
            if type(self.dict_or_obj).__name__ == "Location":
                Location = importlib.import_module("tiny_locations").Location

                return self.dict_or_obj == other
            if type(self.dict_or_obj).__name__ == "ItemObject":
                ItemObject = importlib.import_module("tiny_items").ItemObject

                return self.dict_or_obj == other
            if type(self.dict_or_obj).__name__ == "Event":
                Event = importlib.import_module("tiny_events").Event

                return self.dict_or_obj == other
            if type(self.dict_or_obj).__name__ == "Goal":
                Goal = importlib.import_module("tiny_characters").Goal

                return self.dict_or_obj == other
            if type(self.dict_or_obj).__name__ == "Plan":
                Plan = importlib.import_module("tiny_characters").Plan

                return self.dict_or_obj == other
            if type(self.dict_or_obj).__name__ == "Building":
                Building = importlib.import_module("tiny_buildings").Building

                return self.dict_or_obj == other
            return False

        return self.dict_or_obj == other.dict_or_obj

    def __hash__(self):
        def make_hashable(obj):
            if isinstance(obj, dict):
                return tuple(sorted((k, make_hashable(v)) for k, v in obj.items()))
            elif isinstance(obj, list):
                return tuple(make_hashable(e) for e in obj)
            elif isinstance(obj, set):
                return frozenset(make_hashable(e) for e in obj)
            elif isinstance(obj, tuple):
                return tuple(make_hashable(e) for e in obj)
            elif type(self.dict_or_obj).__name__ == "Character":
                Character = importlib.import_module("tiny_characters").Character

                return tuple(
                    sorted((k, make_hashable(v)) for k, v in obj.to_dict().items())
                )
            elif type(self.dict_or_obj).__name__ == "Location":
                Location = importlib.import_module("tiny_locations").Location

                return tuple(
                    sorted((k, make_hashable(v)) for k, v in obj.to_dict().items())
                )

            return obj

        return hash(make_hashable(self.dict_or_obj))


class Condition:
    def __init__(self, name, attribute, target, satisfy_value, op=">=", weight=1):
        self.ops = {
            "gt": operator.gt,
            "lt": operator.lt,
            "eq": operator.eq,
            "ge": operator.ge,
            "le": operator.le,
            "ne": operator.ne,
        }
        self.symb_map = {
            ">": "gt",
            "<": "lt",
            "==": "eq",
            ">=": "ge",
            "<=": "le",
            "!=": "ne",
        }
        # Check validitiy of operator
        if op not in self.ops:
            op = self.symb_map[op]
        if op not in self.ops:
            raise ValueError(f"Invalid operator: {op}")
            # Check type of satisfy_value and ensure correct operator is used
        if isinstance(satisfy_value, str) and op not in ["eq", "ne"]:
            raise ValueError(f"Invalid operator: {op} for string type satisfy_value")
        elif isinstance(satisfy_value, bool) and op not in ["eq", "ne"]:
            raise ValueError(f"Invalid operator: {op} for boolean type satisfy_value")

        self.name = name
        self.satisfy_value = satisfy_value
        self.attribute = attribute
        self.operator = op
        self.target = target
        self.target_id = target.uuid if hasattr(target, "uuid") else id(target)
        self.weight = weight

    def __str__(self):
        return f"{self.name}: {self.attribute} {self.operator} {self.satisfy_value}"

    def check_condition(self, state: State = None, *, attribute=None):
        if state is None:
            state = self.target.get_state()
        if attribute is None:
            return state.compare_to_condition(self)
        return state.compare_to_condition(self, attribute=attribute)

    def __call__(self, state: State = None):
        if state is None:
            state = self.target.get_state()
        return self.check_condition(state)

    def __hash__(self):
        return hash(
            tuple(
                [
                    self.name,
                    self.attribute,
                    self.target_id,
                    self.satisfy_value,
                    self.operator,
                    self.weight,
                ]
            )
        )

    def __eq__(self, other):
        if not isinstance(other, Condition):
            return False
        return (
            self.name == other.name
            and self.attribute == other.attribute
            and self.target_id == other.target_id
            and self.satisfy_value == other.satisfy_value
            and self.operator == other.operator
            and self.weight == other.weight
        )


class Action:
    def __init__(
        self,
        name,
        preconditions,
        effects,
        cost=0,
        target=None,
        initiator=None,
        related_skills=[],
        # change_value=None,
        default_target_is_initiator=False,
        impact_rating_on_target=None,  # number representing the weight of the impact on the target ranging from 0 to 3, with 0 being no impact and 3 being a high impact
        impact_rating_on_initiator=None,  # number representing the weight of the impact on the initiator ranging from 0 to 3
        impact_rating_on_other=None,  # Dict with keys like "proximity" and "relationship" and values ranging from 0 to 3 representing the weight of the impact on other characters as defined by the keys
        action_id=None, # Added for consistency with new actions
        created_at=None, # Added
        expires_at=None, # Added
        completed_at=None, # Added
        priority=None, # Added
        related_goal=None, # Added
        graph_manager=None
    ):
        # Warning: Name MUST be unique! Check for duplicates before setting.
        self.impact_rating_on_target = impact_rating_on_target
        self.impact_rating_on_initiator = impact_rating_on_initiator
        self.impact_rating_on_other = impact_rating_on_other
        self.action_id = action_id if action_id else id(self)  # Use unique ID
        self.created_at = created_at
        self.expires_at = expires_at
        self.completed_at = completed_at
        self.priority = priority
        self.related_goal = related_goal
        self.name = name
        self.preconditions = (
            preconditions  # Dict of conditions needed to perform the action
        )
        self.effects = self._copy_effects(effects)
        # calculate an emotional impact value per target based on the effects in self.effects

        self.cost = float(cost)  # Cost to perform the action, for planning optimality
        self.target = target  # Target of the action, if applicable
        self.initiator = initiator  # Initiator of the action, if applicable
        # self.change_value = change_value
        self.default_target_is_initiator = default_target_is_initiator
        self._implicit_target = default_target_is_initiator and target is None
        if self._implicit_target:
            self.target = initiator
        self.change_value = 0
        self.target_id = target.uuid if hasattr(target, "uuid") else id(target)
        if graph_manager is not None:
            self.graph_manager = graph_manager
        else:
            # Use the global GraphManager instance from tiny_globals
            try:
                from tiny_globals import get_global_graph_manager
                self.graph_manager = get_global_graph_manager()
            except ImportError:
                # Graph manager is optional for core Action functionality
                self.graph_manager = None
        self.related_skills = related_skills

    @staticmethod
    def _copy_effects(effects):
        """Copy action descriptors while retaining references used as effect values."""
        if not isinstance(effects, (list, tuple)):
            return effects
        copied = []
        for effect in effects:
            if isinstance(effect, dict):
                effect = effect.copy()
                for key in ('targets', 'method_args'):
                    if isinstance(effect.get(key), list):
                        effect[key] = effect[key].copy()
            copied.append(effect)
        return tuple(copied) if isinstance(effects, tuple) else copied

    def to_dict(self):
        return {
            "name": self.name,
            "preconditions": self.preconditions,
            "effects": self.effects,
            "cost": self.cost,
        }

    def preconditions_met(self, state=None):
        """Evaluate concrete conditions, optionally against a supplied simulation state."""
        conditions = self.preconditions
        if isinstance(conditions, Mapping):
            conditions = conditions.values()
        elif not isinstance(conditions, (list, tuple)):
            logger.warning("Invalid preconditions for %s: %r", self.name, conditions)
            return False

        manager = self.graph_manager
        try:
            for condition in conditions:
                if not isinstance(condition, Condition):
                    raise ValueError(f"Expected a Condition, got {condition!r}")
                attribute = _canonical_attribute(condition.attribute)
                # A supplied simulation state models the actor only (#818 review):
                # conditions bound to the actor object itself are actor-local too
                # (identity resolution); genuine partners keep live resolution.
                actor_local = (
                    condition.target is None
                    or condition.target == "initiator"
                    or (self.initiator is not None and condition.target is self.initiator)
                )
                if state is None or not actor_local:
                    target = condition.target
                    if target is None or target == "initiator":
                        target = self.initiator
                    elif target == "target":
                        target = self.target
                    target, node = _resolve_action_entity(manager, target)
                    condition_state = (
                        State(manager.G.nodes[node]) if node is not None else target.get_state()
                    )
                else:
                    condition_state = state
                if not isinstance(condition_state, State):
                    condition_state = State(condition_state)
                if not condition.check_condition(condition_state, attribute=attribute):
                    return False
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            logger.warning("Cannot evaluate preconditions for %s: %s", self.name, error)
            return False
        return True

    def apply_single_effect(self, effect, state: State, change_value=None):
        if change_value is None:
            change_value = effect["change_value"]
        if (
            isinstance(effect["change_value"], str)
            and "(" in effect["change_value"]
            and effect["change_value"].endswith(")")
        ):
            state[effect["attribute"]] = state[effect["change_value"]]
        elif effect["change_value"] and is_numeric(effect["change_value"]):
            state[effect["attribute"]] = (
                state.get(effect["attribute"], 0) + effect["change_value"]
            )
        elif callable(change_value):
            state[effect["attribute"]] = change_value(state.get(effect["attribute"], 0))
        elif change_value:
            state[effect["attribute"]] = (
                state.get(effect["attribute"], 0) + change_value
            )
        else:
            raise ValueError(
                "Effect must have a change_value attribute or a change_value parameter must be provided."
            )
        return state

    def apply_effects(self, state: State):
        State = importlib.import_module("tiny_types").State
        try:

            for effect in self.effects:
                change_value = effect["change_value"]
                if (
                    isinstance(effect["change_value"], str)
                    and "(" in effect["change_value"]
                    and effect["change_value"].endswith(")")
                ):
                    state[effect["attribute"]] = state[effect["change_value"]]
                elif effect["change_value"] and is_numeric(effect["change_value"]):
                    state[effect["attribute"]] = (
                        state.get(effect["attribute"], 0) + effect["change_value"]
                    )
                elif callable(change_value):
                    state[effect["attribute"]] = change_value(
                        state.get(effect["attribute"], 0)
                    )
                elif change_value:
                    state[effect["attribute"]] = (
                        state.get(effect["attribute"], 0) + change_value
                    )
                else:
                    raise ValueError(
                        "Effect must have a change_value attribute or a change_value parameter must be provided."
                    )
                return state
        except:
            return self.force_apply_effects(state, change_value)

    def force_apply_effects(self, obj, change_value=None):
        if change_value:
            self.change_value = change_value
        if hasattr(obj, self.attribute):
            setattr(
                obj, self.attribute, getattr(obj, self.attribute) + self.change_value
            )
        elif "." in self.attribute:  # Handle nested attributes
            attrs = self.attribute.split(".")
            value = getattr(obj, attrs[0])
            for attr in attrs[1:-1]:
                value = getattr(value, attr)
            setattr(value, attrs[-1], getattr(value, attrs[-1]) + self.change_value)

    def invoke_method(self, obj, method, method_args=[]):
        if hasattr(obj, self.method):
            method = getattr(obj, method)
            method(*method_args)

    # def execute(self, target=None, initiator=None, extra_targets=[], change_value=None):
    #     Character = importlib.import_module("tiny_characters").Character
    #     if initiator is not None and self.initiator is None:
    #         self.initiator = initiator
    #     else:
    #         raise ValueError("Initiator must be provided to execute action.")
    #     if target is not None and self.target is None:
    #         self.target = target
    #     elif self.target is None:
    #         self.target = self.initiator if self.default_target_is_initiator else None
    #     else:
    #         raise ValueError("Target must be provided to execute action.")
    #     if self.preconditions_met():
    #         for d in self.effects:
    #             targets = d["targets"]
    #             if extra_targets:
    #                 targets.extend(extra_targets)
    #             for tgt in targets:
    #                 if tgt != "initiator":
    #                     if d["attribute"] in [
    #                         "social_wellbeing",
    #                         "happiness",
    #                         "wealth_money",
    #                         "luxury",
    #                         "health_status",
    #                         "mental_health",
    #                         "hunger_level",
    #                         "energy",
    #                         "hope",
    #                         "stability",
    #                         "control",
    #                         "success",
    #                         "shelter",
    #                         "current_mood",
    #                         "stamina",
    #                         "current_satisfaction",
    #                     ]:
    #                         emotional_impact_value = 0
    #                         change_count = 0
    #                         for d["attribute"] in [
    #                             "social_wellbeing",
    #                             "happiness",
    #                             "wealth_money",
    #                             "luxury",
    #                             "health_status",
    #                             "mental_health",
    #                             "hunger_level",
    #                             "energy",
    #                             "hope",
    #                             "stability",
    #                             "control",
    #                             "success",
    #                             "shelter",
    #                             "current_mood",
    #                             "stamina",
    #                             "current_satisfaction",
    #                         ]:
    #                             change_count += 1
    #                             if d["change_value"] > 0:
    #                                 emotional_impact_value += d["change_value"]
    #                             elif d["change_value"] < 0:
    #                                 emotional_impact_value -= d["change_value"]
    #                         emotional_impact_value = (
    #                             emotional_impact_value / change_count
    #                         )
    #                         emotional_impact_value *= 0.01

    #                         if self.graph_manager.get_character(tgt) or (
    #                             self.graph_manager.get_node(tgt)
    #                             and isinstance(
    #                                 self.graph_manager.get_node(tgt), Character
    #                             )
    #                         ):
    #                             if self.graph_manager.G.has_edge(self.initiator, tgt):
    #                                 self.graph_manager.update_character_character_edge(
    #                                     self.initiator,
    #                                     tgt,
    #                                     (
    #                                         self.impact_rating_on_target
    #                                         if tgt == "target"
    #                                         else self.impact_rating_on_other
    #                                     ),
    #                                     emotional_impact_value,
    #                                 )
    #                             self.graph_manager.add_character_character_edge(
    #                                 self.initiator,
    #                                 tgt,
    #                                 d["attribute"],
    #                                 d["change_value"],
    #                             )
    #                         self.graph_manager.add_character_character_edge(
    #                             self.initiator, tgt, d["attribute"], d["change_value"]
    #                         )

    #                 if tgt == "initiator":

    #                     self.apply_effects(self.initiator.get_state(), change_value)
    #                     if d["method"]:
    #                         self.invoke_method(
    #                             self.initiator, d["method"], d["method_args"]
    #                         )
    #                 elif tgt == "target":
    #                     self.apply_effects(self.target.get_state(), change_value)
    #                     if d["method"]:
    #                         self.invoke_method(
    #                             self.target, d["method"], d["method_args"]
    #                         )
    #                 # Next determine if tgt is has a class function get_state
    #                 elif hasattr(tgt, "get_state"):
    #                     self.apply_effects(tgt.get_state(), change_value)
    #                     if d["method"]:
    #                         self.invoke_method(tgt, d["method"], d["method_args"])
    #                 else:
    #                     if isinstance(tgt, str):
    #                         if self.graph_manager.get_node(tgt):
    #                             node = self.graph_manager.get_node(tgt)
    #                             if (
    #                                 tgt
    #                                 in self.graph_manager.type_to_dict_map[
    #                                     node.type
    #                                 ].keys()
    #                             ):
    #                                 self.apply_effects(
    #                                     self.graph_manager.type_to_dict_map[node.type][
    #                                         tgt
    #                                     ].get_state(),
    #                                     change_value,
    #                                 )
    #                             if d["method"]:
    #                                 self.invoke_method(
    #                                     self.graph_manager.type_to_dict_map[node.type][
    #                                         tgt
    #                                     ],
    #                                     d["method"],
    #                                     d["method_args"],
    #                                 )
    #                     else:
    #                         Character = importlib.import_module(
    #                             "tiny_characters"
    #                         ).Character
    #                         Location = importlib.import_module(
    #                             "tiny_locations"
    #                         ).Location
    #                         ItemObject = importlib.import_module(
    #                             "tiny_items"
    #                         ).ItemObject

    #                         try:
    #                             classes_list = [
    #                                 "Character",
    #                                 "Location",
    #                                 "Item",
    #                                 "Event",
    #                             ]
    #                             if tgt.__class__.__name__ in classes_list:
    #                                 self.apply_effects(tgt.get_state(), change_value)
    #                                 if d["method"]:
    #                                     self.invoke_method(
    #                                         tgt, d["method"], d["method_args"]
    #                                     )
    #                         except:
    #                             try:
    #                                 self.force_apply_effects(tgt, change_value)
    #                                 if d["method"]:
    #                                     self.invoke_method(
    #                                         tgt, d["method"], d["method_args"]
    #                                     )
    #                             except AttributeError:
    #                                 raise ValueError(
    #                                     "Target must have a get_state method or attribute to apply effects."
    #                                 )

    #         return True
    #     return False
    def _same_location(self, left, right):
        if left is None or right is None:
            return False
        return left is right or (
            type(left) is type(right)
            and getattr(left, "uuid", None) is not None
            and left.uuid == getattr(right, "uuid", None)
        )

    def _matches_requested_target(self, candidate):
        requested = self.target
        if requested is None or candidate is requested:
            return True
        candidate_id = getattr(candidate, "uuid", None)
        if isinstance(requested, str):
            return requested == getattr(candidate, "name", None) or (
                candidate_id is not None and requested == str(candidate_id)
            )
        if getattr(requested, 'uuid', None) is not None and type(candidate) is not type(requested):
            return False
        requested_id = getattr(requested, "uuid", requested)
        return candidate_id is not None and candidate_id == requested_id

    def _iter_characters_in_initiator_location(self, actor=None, graph_manager=None):
        actor = self.initiator if actor is None else actor
        manager = self.graph_manager if graph_manager is None else graph_manager
        def current_location(character):
            return getattr(character, 'site', None) or getattr(character, 'location', None)

        initiator_location = current_location(actor)
        if initiator_location is None:
            return

        seen_candidates = set()
        # Start from the location's own visitor tracking if available.
        visitors = list(getattr(initiator_location, "current_visitors", []) or [])

        # The restored roster includes passive villagers outside the map's visitor updates.
        if not visitors or getattr(actor, '_movement_anchor', None) is not None:
            registered_characters = getattr(manager, "characters", None)
            if isinstance(registered_characters, dict):
                visitors = list(registered_characters.values())

        native_resolution = getattr(type(manager), 'resolve_node', None) is not None
        if native_resolution:
            from world_state import UnknownNodeError

        for candidate in visitors:
            if candidate is None:
                continue
            if native_resolution:
                try:
                    candidate, _ = _resolve_action_entity(manager, candidate, 'character')
                except UnknownNodeError:
                    # Preserve optional discovery for irrelevant stale entries;
                    # an eligible requested entity must resolve before any write.
                    if (not self._same_location(current_location(candidate), initiator_location)
                            or not self._matches_requested_target(candidate)):
                        continue
                    raise
            if candidate is actor or (
                type(candidate) is type(actor) and getattr(candidate, 'uuid', None) is not None
                and candidate.uuid == getattr(actor, 'uuid', None)
            ):
                continue

            candidate_key = (type(candidate), getattr(candidate, "uuid", None) or id(candidate))
            if candidate_key in seen_candidates:
                continue

            if not self._same_location(current_location(candidate), initiator_location):
                continue

            seen_candidates.add(candidate_key)
            yield candidate

    def _resolve_named_targets(self, effect, *, actor=None, graph_manager=None):
        if "target_character_in_location" not in effect.get("targets", []):
            return []
        matches = (
            candidate for candidate in self._iter_characters_in_initiator_location(actor, graph_manager)
            if self._matches_requested_target(candidate)
        )
        target = next(matches, None)
        if target is None:
            return []
        if self.target is not None and next(matches, None) is not None:
            raise ValueError(f"Ambiguous nearby target: {self.target!r}")
        return [target]

    def _resolve_effect_targets(self, descriptor, actor, actor_node, manager):
        """Resolve one descriptor without rebinding or writing any entity.

        The explicit context lets planning use exactly execution's target rules,
        including implicit self-targets and per-descriptor deduplication.
        """
        effect = _AttributeEffect(descriptor)
        targets = []
        if "initiator" in effect.targets:
            if actor is None:
                raise ValueError("Missing required action initiator")
            targets.append((actor, actor_node))
        if "target" in effect.targets:
            target = self.target
            if self._implicit_target and target is self.initiator:
                target = actor
            if target is None and self.default_target_is_initiator:
                target = actor
            if target is None:
                raise ValueError("Missing required action target")
            targets.append((actor, actor_node) if target is actor else
                           _resolve_action_entity(manager, target))
        targets.extend(_resolve_action_entity(manager, target, 'character')
                       for target in self._resolve_named_targets(
                           descriptor, actor=actor, graph_manager=manager))
        result, seen = [], set()
        for target, node in targets:
            key = (type(target), getattr(target, "uuid", None) or id(target))
            if key not in seen:
                seen.add(key)
                result.append((target, node))
        return effect, result

    def _bind_live_actor(self, character, graph_manager):
        actor = self.initiator if character is None else character
        if graph_manager is not None:
            self.graph_manager = graph_manager
        actor_node = None
        if actor is not None:
            actor, actor_node = _resolve_action_entity(self.graph_manager, actor, "character")
        if self._implicit_target and self.target is self.initiator:
            self.target = actor
        self.initiator = actor
        return actor, actor_node

    def _live_preconditions_met(self, character, graph_manager):
        """Check readiness with execution's bindings without retaining them."""
        original = self.initiator, self.target, self.graph_manager
        try:
            self._bind_live_actor(character, graph_manager)
            return self.preconditions_met()
        finally:
            self.initiator, self.target, self.graph_manager = original

    def execute(self, character=None, graph_manager=None):
        """Validate then apply declared attribute effects to the object and graph."""
        try:
            actor, actor_node = self._bind_live_actor(character, graph_manager)
            prepared = self._prepare_attribute_effects(actor, actor_node)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            note_attempt_failure(error)
            logger.warning("Cannot prepare action %s: %s", self.name, error)
            return False

        if not self.preconditions_met():
            return False
        for effect, target, node in prepared:
            try:
                effect.apply(target, node, self.graph_manager)
            except WorldIntegrityError:
                raise
            except Exception as error:
                note_attempt_failure(error)
                logger.warning("Action %s could not synchronize %s: %s",
                               self.name, effect.attribute, error)
                return False
        return True

    def execute_atomic_for_actor(self, character, graph_manager):
        """Commit a batch of declarative initiator effects or restore its fields.

        This opt-in path does not support callbacks or effects on other targets.
        Ordinary actions retain their existing failure and recovery semantics.
        """
        actor, rollback = Action._capture_atomic_actor_effects(self, character, graph_manager)
        return Action._execute_prepared_actor_batch(((self, actor, rollback),), graph_manager)

    def _capture_atomic_actor_effects(self, character, graph_manager):
        actor = resolve_registered_actor(graph_manager, character)
        node = graph_manager.resolve_node(actor, 'character')
        graph = graph_manager.G
        world = graph_manager.world_state
        data = graph.nodes[node]
        fields = set()
        for descriptor in self.effects:
            effect = _AttributeEffect(descriptor)
            if list(effect.targets) != ['initiator'] or effect.is_dynamic(actor):
                raise ValueError('Atomic actor effects must be declarative initiator effects')
            fields.add(effect.attribute)
        aliases = {alias for alias, field in _ATTRIBUTE_ALIASES.items() if field in fields}
        prior_object = {field: vars(actor).get(field, _MISSING) for field in fields}
        prior_graph = {field: data.get(field, _MISSING) for field in fields | aliases}

        def restore():
            if (graph_manager.G is not graph or graph_manager.world_state is not world
                    or world.graph is not graph or graph.nodes[node] is not data):
                raise WorldIntegrityError('Atomic actor effect lost its graph binding')
            for store, before in ((vars(actor), prior_object), (data, prior_graph)):
                for field, value in before.items():
                    if value is _MISSING:
                        store.pop(field, None)
                    else:
                        store[field] = value
                if any(store.get(field, _MISSING) is not value for field, value in before.items()):
                    raise WorldIntegrityError('Cannot verify atomic actor effect restoration')

        return actor, restore

    @staticmethod
    def execute_atomic_actor_batch(attempts, graph_manager, *, finalize=None):
        """Apply declarative actor effects, then the caller's atomic final write."""
        prepared = []
        for actor, action in attempts:
            if type(action).execute_atomic_for_actor is not Action.execute_atomic_for_actor:
                raise ValueError('Actor batch cannot bypass a custom atomic action')
            prepared.append((action, *Action._capture_atomic_actor_effects(action, actor, graph_manager)))
        return Action._execute_prepared_actor_batch(prepared, graph_manager, finalize=finalize)

    @staticmethod
    def _execute_prepared_actor_batch(prepared, graph_manager, *, finalize=None):
        def restore():
            for _, _, rollback in reversed(prepared):
                rollback()

        try:
            for action, actor, _ in prepared:
                if not Action.execute(action, character=actor, graph_manager=graph_manager):
                    break
            else:
                if finalize is not None:
                    finalize()
                return True
        except Exception as error:
            try:
                restore()
            except Exception as restore_error:
                raise WorldIntegrityError('Atomic actor effect restoration failed',
                                          restoration_error=restore_error) from error
            raise
        try:
            restore()
        except Exception as error:
            raise WorldIntegrityError('Atomic actor effect restoration failed',
                                      restoration_error=error) from error
        return False

    def _prepare_attribute_effects(self, actor, actor_node):
        prepared = []
        projected = {}
        for descriptor in self.effects:
            effect, targets = self._resolve_effect_targets(
                descriptor, actor, actor_node, self.graph_manager)
            for target, node in targets:
                key = (type(target), getattr(target, "uuid", None) or id(target))
                field = (key, effect.attribute)
                if not effect.is_dynamic(target):
                    current = projected[field] if field in projected else _read_effect_value(
                        target, node, self.graph_manager, effect.attribute
                    )
                    result = effect.scalar_result(current)
                    projected[field] = current if result is None else result
                prepared.append((effect, target, node))
        return prepared

    def __str__(self):
        preconditions_str = (
            str(self.preconditions) if self.preconditions else "[]"
        )  # Changed from {}
        effects_str = str(self.effects) if self.effects else "[]"
        return f"{self.name}: Preconditions: {preconditions_str} -> Effects: {effects_str}, Cost: {self.cost}"

    def add_effect(self, effect):
        self.effects.append(effect)

    def add_precondition(self, precondition):
        self.preconditions.append(precondition)

    # def __hash__(self):
    #     def make_hashable(obj):
    #         if isinstance(obj, dict):
    #             return tuple(sorted((k, make_hashable(v)) for k, v in obj.items()))
    #         elif isinstance(obj, list):
    #             return tuple(make_hashable(e) for e in obj)
    #         elif isinstance(obj, set):
    #             return frozenset(make_hashable(e) for e in obj)
    #         elif isinstance(obj, tuple):
    #             return tuple(make_hashable(e) for e in obj)
    #         elif type(obj).__name__ == "Character":
    #             Character = importlib.import_module("tiny_characters").Character

    #             return tuple(
    #                 sorted((k, make_hashable(v)) for k, v in obj.to_dict().items())
    #             )
    #         elif type(obj).__name__ == "Location":
    #             Location = importlib.import_module("tiny_locations").Location

    #             return tuple(
    #                 sorted((k, make_hashable(v)) for k, v in obj.to_dict().items())
    #             )

    #         return obj

    #     return hash(
    #         tuple(
    #             [
    #                 self.name,
    #                 make_hashable(self.preconditions),
    #                 make_hashable(self.effects),
    #                 self.target_id,
    #                 self.cost,
    #                 self.default_target_is_initiator,
    #                 self.impact_rating_on_target,
    #                 self.impact_rating_on_initiator,
    #                 self.impact_rating_on_other,
    #                 self.change_value,
    #                 make_hashable(self.related_skills),
    #             ]
    #         )
    #     )
    def __hash__(self):
        # Simplified hash for workaround compatibility
        return hash(
            (
                self.name,
                self.cost,
                tuple(
                    sorted(self.effects.items())
                    if isinstance(self.effects, dict)
                    else tuple(self.effects)
                ),
            )
        )

    def __eq__(self, other):
        if not isinstance(other, Action):
            return False
        return (
            # self.name == other.name
            # and self.preconditions == other.preconditions
            # and self.effects == other.effects
            # and self.cost == other.cost
            # and self.default_target_is_initiator == other.default_target_is_initiator
            # and self.impact_rating_on_target == other.impact_rating_on_target
            # and self.impact_rating_on_initiator == other.impact_rating_on_initiator
            # and self.impact_rating_on_other == other.impact_rating_on_other
            # and self.change_value == other.change_value
            self.name == other.name
            and self.cost == other.cost
            and self.effects == other.effects  # Simplistic comparison
            and self.preconditions == other.preconditions  # Simplistic comparison
        )


class SocialAction(Action):
    """Base class for social actions that interact with the social graph"""
    
    def __init__(self, name, preconditions, effects, cost, target=None, initiator=None, **kwargs):
        super().__init__(name, preconditions, effects, cost, target=target, initiator=initiator, **kwargs)
    
    def execute(self, character=None, graph_manager=None):
        """Execute the social action with graph updates"""
        base_execution_successful = super().execute(character=character, graph_manager=graph_manager)
        
        if base_execution_successful and self.initiator and self.target:
            # Handle social graph updates
            self._handle_social_interaction()
            return True
        return False
    
    def _handle_social_interaction(self):
        """Handle social graph updates for the interaction"""
        if not self.graph_manager:
            return
            
        # Get character objects
        initiator_char = self.initiator
        target_char = self.target
        
        # If we have strings instead of character objects, try to resolve them
        if isinstance(initiator_char, str) and hasattr(self.graph_manager, 'characters'):
            initiator_char = self.graph_manager.characters.get(initiator_char)
        if isinstance(target_char, str) and hasattr(self.graph_manager, 'characters'):
            target_char = self.graph_manager.characters.get(target_char)
            
        if initiator_char and target_char:
            # Update or create character-character relationship edge
            if hasattr(self.graph_manager, 'add_character_character_edge'):
                # Get impact value based on action type
                impact_value = self._get_social_impact()
                self.graph_manager.add_character_character_edge(
                    initiator_char, 
                    target_char,
                    impact_factor=1.0,
                    impact_value=impact_value
                )
    
    def _get_social_impact(self):
        """Get the social impact value for this action type"""
        # Default impact for social actions
        return 0.1


class TalkAction(SocialAction):
    def __init__(
        self,
        initiator,
        target,
        name="Talk",
        preconditions=None,
        effects=None,
        cost=0.1,
        **kwargs,
    ):
        _preconditions = preconditions if preconditions is not None else []
        _effects = effects if effects is not None else [
            {"targets": ["initiator"], "attribute": "social_wellbeing", "change_value": 0.5},
            {"targets": ["target"], "attribute": "social_wellbeing", "change_value": 1.0},
        ]

        # Filter kwargs to only include parameters that Action.__init__ accepts
        # Also ensure graph_manager is passed to super constructor if available in kwargs
        base_action_params = {
            "related_skills",
            "default_target_is_initiator",
            "impact_rating_on_target",
            "impact_rating_on_initiator",
            "impact_rating_on_other",
            "action_id",
            "created_at",
            "expires_at",
            "completed_at",
            "priority",
            "related_goal",
            "graph_manager",  # Add graph_manager to allowed parameters
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in base_action_params}

        super().__init__(
            name,
            _preconditions,
            _effects,
            cost,
            target=target,
            initiator=initiator,
            **filtered_kwargs, # This should already pass graph_manager if it was in original kwargs
        )

    def execute(self, character=None, graph_manager=None):
        try:
            actor, actor_node = self._bind_live_actor(character, graph_manager)
            manager = self.graph_manager
            actor = resolve_registered_actor(manager, actor)
            target = resolve_registered_actor(manager, self.target)
            if actor is target or not self.preconditions_met():
                return False
            self.target = target
            response = target.respond_to_talk(actor, adjust_wellbeing=False)
            response_gain = target.talk_response_wellbeing(actor)
            self._prepare_attribute_effects(actor, actor_node)
            attempts = []
            for descriptor in self.effects:
                effect, recipients = self._resolve_effect_targets(descriptor, actor, actor_node, manager)
                for recipient, _ in recipients:
                    if (recipient is not actor and recipient is not target) or effect.is_dynamic(recipient):
                        raise ValueError("Talk requires declarative effects on its participants")
                    attempts.append((recipient, Action(
                        self.name, [], [{**descriptor, "targets": ["initiator"]}],
                        graph_manager=manager,
                    )))
            attempts.append((target, Action(self.name, [], [
                {"targets": ["initiator"], "attribute": "social_wellbeing", "change_value": response_gain},
            ], graph_manager=manager)))
            if not Action.execute_atomic_actor_batch(
                attempts, manager, finalize=lambda: self._record_interaction(manager, actor, target)
            ):
                return False
        except WorldIntegrityError:
            raise
        except Exception as error:
            note_attempt_failure(error)
            logger.warning("Talk could not settle: %s", error)
            return False

        self._record_conversation(response)
        return True

    def _record_interaction(self, manager, actor, target):
        impact = self._get_social_impact()
        graph, world = manager.G, manager.world_state
        key = manager._relationship_key(actor, target)
        edge_key = "character_character" if key is None else key
        previous = graph.get_edge_data(actor, target, edge_key)
        snapshot = dict(previous) if previous is not None else None
        if snapshot is not None and "interaction_log" in snapshot:
            snapshot["interaction_log"] = dict(snapshot["interaction_log"])

        try:
            if key is None:
                result = manager.add_character_character_edge(
                    actor, target, strength=50 + 10 * impact, impact_value=impact,
                )
            else:
                result = manager.update_character_character_edge(
                    actor, target, impact_factor=1, impact_value=impact,
                )
            if result is False:
                raise ValueError("Relationship write did not settle")
        except Exception as error:
            try:
                if (manager.G is not graph or manager.world_state is not world or world.graph is not graph
                        or actor not in graph or target not in graph):
                    raise ValueError("Talk lost its authoritative graph binding")
                current = graph.get_edge_data(actor, target, edge_key)
                if snapshot is None:
                    if current is not None:
                        graph.remove_edge(actor, target, edge_key)
                else:
                    if current is None:
                        graph.add_edge(actor, target, key=edge_key)
                        current = graph[actor][target][edge_key]
                    current.clear()
                    current.update(snapshot)
                if graph.get_edge_data(actor, target, edge_key) != snapshot:
                    raise ValueError("Cannot verify Talk relationship restoration")
            except Exception as restore_error:
                raise WorldIntegrityError("Talk relationship restoration failed",
                                          restoration_error=restore_error) from error
            raise

    def _get_social_impact(self):
        """Talk has a small positive social impact"""
        return 0.1

    def _record_conversation(self, response=None):
        """Record the conversation in the memory system"""
        if not self.graph_manager or not hasattr(self.graph_manager, 'flat_access'):
            return
            
        try:
            # Create memory of the conversation
            initiator_name = getattr(self.initiator, "name", str(self.initiator))
            target_name = getattr(self.target, "name", str(self.target))
            
            conversation_description = f"{initiator_name} talked with {target_name}"
            if response:
                conversation_description += f". {response}"
                
            # Add to memory manager if available
            memory_manager = getattr(self.graph_manager, 'memory_manager', None)
            if memory_manager and hasattr(memory_manager, 'add_memory'):
                memory_manager.add_memory(conversation_description, importance_score=3)
                
        except Exception as e:
            # Don't fail the action if memory recording fails
            print(f"Warning: Could not record conversation memory: {e}")


class ExploreAction(Action):
    def __init__(self, initiator, target, name="Explore", preconditions=None, effects=None, cost=0.2, **kwargs):
        _preconditions = preconditions if preconditions is not None else []
        # Define effects if 'discover' method is expected to change specific attributes
        _effects = effects if effects is not None else [
            # Example effects (uncomment and adjust if needed):
            # {"targets": ["initiator"], "attribute": "energy", "change_value": -5},
            # {"targets": ["target"], "attribute": "is_explored", "change_value": "set:True"}, # Example for setting a flag
        ]
        # Ensure graph_manager is passed to super()__init__
        # Base Action.__init__ handles assigning self.graph_manager
        super().__init__(name, _preconditions, _effects, cost, target=target, initiator=initiator, **kwargs)

    def execute(self, character=None, graph_manager=None):
        # Call base execute first to handle preconditions and generic effects
        if not super().execute(character=character, graph_manager=graph_manager):
            return False # Preconditions not met or base effects application failed

        # Specific logic for ExploreAction after generic effects (if any) are applied
        # self.initiator and self.target should be set by the base class logic
        if self.initiator and self.target and hasattr(self.target, "discover"):
            initiator_name = getattr(self.initiator, "name", "Unknown Initiator")
            target_display_name = getattr(self.target, 'name', str(self.target)) # Use name for display

            print(f"{initiator_name} is exploring {target_display_name}")
            # The discover method might perform its own state changes and potentially graph updates
            # if it has access to a graph_manager instance or if its changes are captured by effects.
            self.target.discover(self.initiator)

            # If self.target.discover() changes attributes that are NOT covered by self.effects
            # and need to be reflected in the graph, manual updates would be needed here.
            # Example:
            # if self.graph_manager and hasattr(self.target, 'some_attribute_changed_by_discover'):
            #    target_node_id = getattr(self.target, 'uuid', getattr(self.target, 'name', None))
            #    if target_node_id:
            #        self.graph_manager.update_node_attribute(
            #            target_node_id,
            #            'some_attribute_changed_by_discover',
            #            self.target.some_attribute_changed_by_discover
            #        )
            return True
        else:
            missing = []
            if not self.initiator: missing.append("initiator")
            if not self.target: missing.append("target")
            if self.target and not hasattr(self.target, "discover"): missing.append("'discover' method on target")

            action_name = getattr(self, "name", "Unnamed ExploreAction")
            print(f"Warning: ExploreAction '{action_name}' did not execute fully due to missing parts: {', '.join(missing)}.")
            return False


class ActionTemplate:
    def __init__(self, name, preconditions, effects, cost, related_skills=[]):
        self.name = name
        self.preconditions = preconditions
        self.effects = effects
        self.cost = cost
        self.related_skills = related_skills

    def instantiate(self, parameters):
        if "initiator" not in parameters or "target" not in parameters:
            raise ValueError(
                "Initiator and target must be provided to instantiate action."
            )
        return Action(
            self.name,
            self.preconditions,
            self.effects,
            self.cost,
            parameters["target"],
            parameters["initiator"],
            graph_manager=parameters.get("graph_manager") # Pass graph_manager
        )

    def add_skill(self, skill):
        self.related_skills.append(skill)

    def create_action(self, action_type, initiator, target, graph_manager=None):
        if action_type == "talk":
            return TalkAction(initiator, target, graph_manager=graph_manager)
        elif action_type == "explore":
            return ExploreAction(initiator, target, graph_manager=graph_manager)
        else:
            raise ValueError("Unknown action type")


# In game loop or handler
""" action = character.talk_to(another_character)
action.execute()

action = character.explore(location)
action.execute() """


class CompositeAction(Action):
    def __init__(self):
        super().__init__(name="CompositeAction", preconditions=[], effects=[])

        self.actions = []

    def add_action(self, action):
        self.actions.append(action)

    def execute(self, character=None, graph_manager=None):  # Added parameters
        for action in self.actions:
            action.execute(character, graph_manager)  # Pass parameters



# # Example usage
# composite_action = CompositeAction()
# composite_action.add_action(character.talk_to(another_character))
# composite_action.add_action(character.explore(location))
# composite_action.execute()


class ActionGenerator:
    def __init__(self, graph_manager=None):
        self.templates = []
        if graph_manager is not None:
            self.graph_manager = graph_manager
        else:
            # Use global GraphManager instance
            try:
                from tiny_globals import get_global_graph_manager
                self.graph_manager = get_global_graph_manager()
            except ImportError:
                self.graph_manager = None

    def add_template(self, template):
        self.templates.append(template)

    def generate_actions(self, parameters):
        # Ensure graph_manager is in parameters for template.instantiate
        if "graph_manager" not in parameters and self.graph_manager is not None:
            parameters["graph_manager"] = self.graph_manager
        return [template.instantiate(parameters) for template in self.templates]


class Skill:
    def __init__(self, name, level):
        self.name = name
        self.level = level

    def __str__(self):
        return f"{self.name} (Level {self.level})"

    def __hash__(self):
        return hash((self.name, self.level))

    def __eq__(self, other):
        if not isinstance(other, Skill):
            return False
        return self.name == other.name and self.level == other.level


class JobSkill(Skill):
    def __init__(self, name, level, job):
        super().__init__(name, level)
        self.job = job

    def __str__(self):
        return f"{self.name} (Level {self.level}) - {self.job}"


class ActionSkill(Skill):
    def __init__(self, name, level, action):
        super().__init__(name, level)
        self.action = action

    def __str__(self):
        return f"{self.name} (Level {self.level}) - {self.action}"


class ActionSystem:
    def __init__(self, graph_manager=None):
        self.action_generator = ActionGenerator(graph_manager=graph_manager)

    def setup_actions(self):
        # Define action templates
        # study_template = ActionTemplate(
        #     "Study",
        #     self.create_precondition("knowledge", "lt", 10),
        #     {"knowledge": 5, "energy": -10},
        #     1,
        # )
        # work_template = ActionTemplate(
        #     "Work",
        #     self.create_precondition("energy", "gt", 20),
        #     {"money": 50, "energy": -20},
        #     2,
        # )
        # socialize_template = ActionTemplate(
        #     "Socialize",
        #     self.instantiate_conditions(
        #         [
        #             {
        #                 "name": "Socialize Energy",
        #                 "attribute": "social",
        #                 "satisfy_value": 20,
        #                 "operator": ">=",
        #             },
        #             {
        #                 "name": "Socialize Happiness",
        #                 "attribute": "happiness",
        #                 "satisfy_value": 10,
        #                 "operator": ">=",
        #             },
        #         ]
        #     ),
        #     {"happiness": 10, "energy": -10},
        #     1,
        # )
        study_template = ActionTemplate(
            "Study",
            [{"type": "knowledge_lt_10"}],
            [
                {"attribute": "knowledge", "change": 5},
                {"attribute": "energy", "change": -10},
            ],
            1,
        )
        work_template = ActionTemplate(
            "Work",
            [{"type": "energy_gt_20"}],
            [
                {"attribute": "money", "change": 50},
                {"attribute": "energy", "change": -20},
            ],
            2,
        )
        socialize_template = ActionTemplate(
            "Socialize",
            [{"type": "social_gt_20"}, {"type": "happiness_gt_10"}],
            [
                {"attribute": "happiness", "change": 10},
                {"attribute": "energy", "change": -10},
            ],
            1,
        )
        # Add templates to the action generator
        self.action_generator.add_template(study_template)
        self.action_generator.add_template(work_template)
        self.action_generator.add_template(socialize_template)

    def generate_actions(self, initiator, target=None):
        if initiator is not isinstance(initiator, str):
            # Get name attribute of the initiator
            try:
                initiator = initiator.name
            except AttributeError:
                try:
                    initiator = initiator["name"]
                except KeyError:
                    try:
                        # use python system methods to get the name attribute of the class instance
                        initiator = initiator.__name__
                    except AttributeError:
                        raise ValueError("Initiator must have a name attribute")

        # Generate actions based on character attributes
        if initiator is not None:
            return self.action_generator.generate_actions(
                {"initiator": initiator, "target": None}
            )
        # Generate generic actions
        return self.action_generator.generate_actions(
            {"initiator": None, "target": None}
        )

    def execute_action(self, action, state: State):
        if action.preconditions_met(state):
            state = action.apply_effects(state)
            state["energy"] -= action.cost
            return True
        return False

    def create_precondition(self, attribute, op, value):
        ops = {
            "gt": operator.gt,
            "lt": operator.lt,
            "eq": operator.eq,
            "ge": operator.ge,
            "le": operator.le,
            "ne": operator.ne,
        }
        if op not in ops:
            raise ValueError(f"Invalid operator: {op}")

        def precondition(state):
            return ops[op](state.get(attribute, 0), value)

        print(f"Precondition: {precondition}")

        return {f"{attribute}": precondition}

    def instantiate_condition(self, condition_dict):
        return Condition(
            condition_dict["name"],
            condition_dict["attribute"],
            condition_dict["target"],
            condition_dict["satisfy_value"],
            condition_dict["operator"],
        )

    def instantiate_conditions(self, conditions_list):
        # check if is not a list
        if not isinstance(conditions_list, list):
            if isinstance(conditions_list, Condition):
                return [conditions_list]
        # check the type of the entries in conditions_list
        if type(conditions_list[0]) == dict:
            return {
                cond["attribute"]: self.instantiate_condition(cond)
                for cond in conditions_list
            }
        elif type(conditions_list[0]) == Condition:
            return {cond.attribute: cond for cond in conditions_list}


class _ItemUnavailable(ValueError):
    pass


def _usable_stock(item):
    quantity = item.get_quantity()
    return (item.usability and type(quantity) in (int, float)
            and 1 <= quantity < float('inf'))


def _food_hunger_delta(item):
    calories = item.get_calories()
    if type(calories) not in (int, float) or not 0 <= calories < float('inf'):
        return None
    return -0.1 * calories


def _eligible_food(inventory):
    from tiny_items import FoodItem, ItemInventory

    if not isinstance(inventory, ItemInventory):
        return []
    return [item for item in inventory.get_food_items()
            if isinstance(item, FoodItem) and _usable_stock(item)
            and ItemInventory.exact_stock_delta(item.get_quantity(), -1)
            and _food_hunger_delta(item) is not None]


FOOD_STOCK_PREFIX = 'owned_food_units_'


def food_stock_key(item_id):
    return f'{FOOD_STOCK_PREFIX}{item_id.hex}'


def owned_food_balances(inventory):
    """Project live stock to data-only planner fields, excluding ambiguous IDs."""
    from tiny_items import FoodItem, ItemInventory

    if not isinstance(inventory, ItemInventory):
        return {}
    balances, ambiguous = {}, set()
    for item in inventory.get_food_items():
        if not isinstance(item, FoodItem) or not isinstance(item.uuid, UUID):
            continue
        quantity = item.get_quantity()
        if (not item.usability or _food_hunger_delta(item) is None
                or type(quantity) not in (int, float) or not 0 <= quantity < float('inf')):
            continue
        key = food_stock_key(item.uuid)
        if key in balances:
            ambiguous.add(key)
        balances[key] = quantity
    return {key: quantity for key, quantity in balances.items() if key not in ambiguous}


def owned_eat_actions(inventory, graph_manager, *, cost=0.05, actor=None):
    economy = getattr(graph_manager, 'economic_simulation', None)
    if actor is not None and economy is not None and not economy.inventory_is_exclusive(actor, inventory):
        return []
    balances = owned_food_balances(inventory)
    return [EatAction.for_item(item, graph_manager=graph_manager, cost=cost)
            for item in _eligible_food(inventory)
            if isinstance(item.uuid, UUID) and food_stock_key(item.uuid) in balances]


def is_wood_resource(item):
    from tiny_items import ResourceItem

    return (isinstance(item, ResourceItem) and isinstance(item.resource_type, str)
            and item.resource_type.strip().casefold() == 'wood')


class _OwnedInventoryAction(Action):
    """Live item actions stage a stock change and commit actor effects once."""

    def execute_atomic_for_actor(self, character, graph_manager):
        return self.execute(character, graph_manager)

    def execute(self, character=None, graph_manager=None):
        from tiny_items import ItemInventory

        identifier = self.initiator if character is None else character
        manager = graph_manager if graph_manager is not None else (
            getattr(identifier, 'graph_manager', None) or self.graph_manager)
        try:
            actor = resolve_registered_actor(manager, identifier)
            if getattr(actor, 'graph_manager', None) is not manager:
                return False
            state = manager.G.nodes[manager.resolve_node(actor, 'character')]
            inventory = (state.get('inventory') if getattr(manager, 'economic_simulation', None) is not None
                         else state.get('inventory', getattr(actor, 'inventory', None)))
            if not isinstance(inventory, ItemInventory) or not self.preconditions_met(State(state)):
                return False
            economy = getattr(manager, 'economic_simulation', None)
            if economy is not None and not economy.inventory_is_exclusive(actor, inventory):
                return False
            debits, output, effects = self._prepare_item_use(inventory, state)
            effects = [*effects, *self._usage_effects(state, manager)]
            if (not debits and output is None and state.get('inventory') is inventory
                    and actor.inventory is inventory
                    and all(getattr(actor, effect['attribute'], None) == effect['change_value']
                            and state.get(effect['attribute']) == effect['change_value']
                            for effect in effects)):
                return True
            self._commit_item_use(actor, manager, inventory, debits, output, effects)
        except _ItemUnavailable:
            return False
        except WorldIntegrityError:
            raise
        except Exception as error:
            note_attempt_failure(error)
            logger.warning('Cannot execute item action %s: %s', self.name, error)
            return False
        return True

    def _usage_effects(self, state, manager):
        return ()

    def _commit_item_use(self, actor, manager, inventory, debits, output, effects):
        transaction = Action(
            self.name, [], [
                {'targets': ['initiator'], 'attribute': 'inventory', 'change_value': inventory},
                *effects,
            ], cost=self.cost, initiator=actor, graph_manager=manager,
        )
        with inventory._item_action_change(debits, output):
            if not transaction.execute_atomic_for_actor(actor, manager):
                raise _ItemUnavailable('Item effects did not settle')


class EatAction(_OwnedInventoryAction):
    def __init__(self, item_name, initiator_id=None, *, food_item=None, **kwargs):
        base_action_params = {
            'related_skills', 'default_target_is_initiator', 'impact_rating_on_target',
            'impact_rating_on_initiator', 'impact_rating_on_other', 'action_id',
            'created_at', 'expires_at', 'completed_at', 'priority', 'related_goal',
            'graph_manager',
        }
        self.item_name = item_name
        self.food_id = food_item.uuid if food_item is not None else None
        self.offered_slot = None
        economy = getattr(kwargs.get('graph_manager'), 'economic_simulation', None)
        self.energy_gain = getattr(getattr(economy, 'village_terms', None), 'meal_energy_gain', 1)
        self.expected_hunger_delta = (
            _food_hunger_delta(food_item) if food_item is not None else None)
        super().__init__(
            name=kwargs.get('name', 'Eat'), initiator=initiator_id, target=item_name,
            cost=kwargs.get('cost', 0.1),
            preconditions=kwargs.get('preconditions', [
                Condition('NeedsFood', 'hunger_level', None, 1),
                Condition('HasEnergyToEat', 'energy', None, 1),
            ]),
            effects=self._need_effects(
                self.expected_hunger_delta if self.expected_hunger_delta is not None else -2, self.energy_gain),
            **{key: value for key, value in kwargs.items() if key in base_action_params},
        )

    @classmethod
    def for_item(cls, item, *, graph_manager=None, cost=0.1, name=None):
        return cls(item.name, food_item=item, graph_manager=graph_manager,
                   cost=cost, name=name or f'Eat {item.name}')

    @staticmethod
    def _need_effects(hunger_delta, energy_gain=1):
        return [
            {'targets': ['initiator'], 'attribute': 'hunger_level', 'change_value': hunger_delta},
            {'targets': ['initiator'], 'attribute': 'energy', 'change_value': energy_gain},
        ]

    def _usage_effects(self, state, manager):
        changes = {'meals_consumed': 1}
        economy = getattr(manager, 'economic_simulation', None)
        if economy is not None:
            if self.energy_gain != getattr(getattr(economy, 'village_terms', None), 'meal_energy_gain', 1):
                raise _ItemUnavailable('Meal terms changed after selection')
            slot = economy.meal_slot
            if (state.get('last_meal_slot', -1) >= slot
                    or self.offered_slot is not None and self.offered_slot != slot):
                raise _ItemUnavailable('The meal interval is stale or already settled')
            changes['last_meal_slot'] = f'set:{slot}'
        return [{'targets': ['initiator'], 'attribute': name, 'change_value': value}
                for name, value in changes.items()]

    def _prepare_item_use(self, inventory, state):
        eligible = _eligible_food(inventory)
        if self.food_id is not None:
            matches = [item for item in eligible if item.uuid == self.food_id]
        elif isinstance(self.item_name, UUID):
            matches = [item for item in eligible if item.uuid == self.item_name]
        elif isinstance(self.item_name, str):
            name = self.item_name.strip().casefold()
            matches = (eligible[:1] if name == 'food' else
                       [item for item in eligible if item.name.casefold() == name])
        else:
            matches = []
        if len(matches) != 1:
            raise _ItemUnavailable('Food is missing or ambiguous')
        item = matches[0]
        delta = _food_hunger_delta(item)
        if self.food_id is not None and delta != self.expected_hunger_delta:
            raise _ItemUnavailable('Food nutrition changed after selection')
        return ((item, 1),), None, self._need_effects(delta, self.energy_gain)


class _EquipItemAction(_OwnedInventoryAction):
    def __init__(self, item_id, *, initiator_id=None, graph_manager=None):
        self.item_id = item_id
        super().__init__(self.label, [], [], cost=1, initiator=initiator_id,
                         target=item_id, graph_manager=graph_manager)

    def _prepare_item_use(self, inventory, state):
        matches = [item for item in getattr(inventory, self.bucket)
                   if item.uuid == self.item_id and inventory._category(item.item_type) == self.category
                   and _usable_stock(item)]
        if len(matches) != 1:
            raise _ItemUnavailable('Equipment is missing, unusable, or ambiguous')
        effects = [{'targets': ['initiator'], 'attribute': self.slot, 'change_value': self.item_id}]
        return (), None, effects


class EquipToolAction(_EquipItemAction):
    label, category, bucket, slot = 'Equip Tool', 'tools', 'tools_items', 'equipped_tool_id'


class WearClothingAction(_EquipItemAction):
    label, category, bucket, slot = 'Wear Clothing', 'clothing', 'clothing_items', 'worn_clothing_id'


class CraftItemAction(_OwnedInventoryAction):
    def __init__(self, recipe_id='wooden_tool', *, resource_id=None, initiator_id=None,
                 graph_manager=None):
        super().__init__('Craft Wooden Tool', [], [], cost=0.5, initiator=initiator_id,
                         target=resource_id, graph_manager=graph_manager)
        self.recipe_id = recipe_id
        self.resource_id = resource_id

    def _prepare_item_use(self, inventory, state):
        from tiny_items import ToolItem

        if (not isinstance(self.recipe_id, str)
                or self.recipe_id.strip().casefold().replace(' ', '_') != 'wooden_tool'):
            raise _ItemUnavailable('Unknown crafting recipe')
        woods = [item for item in inventory.get_resources_items()
                 if is_wood_resource(item) and _usable_stock(item)]
        if self.resource_id is not None:
            selected = [item for item in woods if item.uuid == self.resource_id]
            if len(selected) != 1:
                raise _ItemUnavailable('Selected wood stack is not available')
            woods = selected + [item for item in woods if item is not selected[0]]
        remaining, debits = 2, []
        for item in woods:
            amount = min(remaining, item.get_quantity())
            debits.append((item, amount))
            remaining -= amount
            if not remaining:
                break
        if remaining:
            raise _ItemUnavailable('Crafting requires two wood units')
        return tuple(debits), ToolItem('Wooden Tool', 'A simple tool made from wood',
                                       1, 1, 1, tool_type='wooden_tool'), []


class GoToLocationAction(Action):
    def __init__(self, location_name, initiator_id=None, **kwargs):
        # Filter kwargs to only include parameters that Action.__init__ accepts
        base_action_params = {
            "related_skills",
            "default_target_is_initiator",
            "impact_rating_on_target",
            "impact_rating_on_initiator",
            "impact_rating_on_other",
            "action_id",
            "created_at",
            "expires_at",
            "completed_at",
            "priority",
            "related_goal",
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in base_action_params}

        super().__init__(
            name="GoToLocation",
            initiator=initiator_id,
            target=location_name,
            cost=kwargs.get("cost", 0.2),
            preconditions=kwargs.get("preconditions", []),
            effects=kwargs.get(
                "effects",
                [
                    {
                        "attribute": "location",
                        "attribute": "location",
                        "change_value": f"set:{location_name}", # Use "set:" for direct assignment
                        "targets": ["initiator"],
                    }
                ],
            ),
            **filtered_kwargs,
        )
        self.location_name = location_name
    # No execute override needed


class NoOpAction(Action):
    def __init__(self, initiator_id=None, **kwargs):
        # Filter kwargs to only include parameters that Action.__init__ accepts
        base_action_params = {
            "related_skills",
            "default_target_is_initiator",
            "impact_rating_on_target",
            "impact_rating_on_initiator",
            "impact_rating_on_other",
            "action_id",
            "created_at",
            "expires_at",
            "completed_at",
            "priority",
            "related_goal",
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in base_action_params}

        super().__init__(
            name="NoOp",
            initiator=initiator_id,
            cost=kwargs.get("cost", 0),
            preconditions=kwargs.get("preconditions", []),
            effects=kwargs.get("effects", []),
            **filtered_kwargs,
        )


class LegacyEconomicAction(Action):
    """Standalone descriptor that cannot mutate a live economy."""

    def execute_atomic_for_actor(self, character, graph_manager):
        return self.execute(character, graph_manager)

    def execute(self, character=None, graph_manager=None):
        manager = graph_manager or getattr(character, 'graph_manager', None) or self.graph_manager
        if getattr(manager, 'economic_simulation', None) is not None:
            return False
        return super().execute(character, manager)


def economic_action_kind(name):
    """Normalize only supported economic labels, not arbitrary fuzzy matches."""
    label = ' '.join(str(name).strip().casefold().replace('_', ' ').split())
    compact = label.replace(' ', '')
    if compact in {'eat', 'eatfood'} or label.startswith('eat '):
        return 'eat_food'
    if compact == 'buyfood':
        return 'buy_food'
    if compact in {'trade', 'tradegoods'}:
        return 'trade_goods'
    if compact in {'drop', 'dropitem'}:
        return 'drop_item'
    if compact in {'work', 'gotowork', 'workcurrentjob'} or label.startswith('work as '):
        return 'work'
    return None


class TradeAction(Action):
    """An explicit buyer, seller, and owned stack. No fallback mint or purchase."""

    def __init__(self, seller_id, item_key, initiator_id=None, *, quantity=1,
                 unit_price=None, require_list_price=False, graph_manager=None):
        super().__init__('Trade', [], [], cost=0.3, initiator=initiator_id,
                         target=seller_id, graph_manager=graph_manager)
        self.item_key = item_key
        self.quantity = quantity
        self.unit_price = unit_price
        self.require_list_price = require_list_price
        self.food_only = False
        self.purchase_slot = None

    def execute_atomic_for_actor(self, character, graph_manager):
        return self.execute(character, graph_manager)

    def execute(self, character=None, graph_manager=None):
        identifier = self.initiator if character is None else character
        manager = graph_manager or self.graph_manager or getattr(identifier, 'graph_manager', None)
        economy = getattr(manager, 'economic_simulation', None)
        if economy is None or self.target is None:
            return False
        if self.require_list_price:
            try:
                if resolve_registered_actor(manager, identifier).uuid != self.initiator:
                    return False
            except (KeyError, TypeError, ValueError):
                return False
        return economy.trade_item(self.target, identifier, self.item_key,
                                  quantity=self.quantity, unit_price=self.unit_price, food_only=self.food_only,
                                  require_list_price=self.require_list_price, purchase_slot=self.purchase_slot)


class BuyFoodAction(TradeAction):
    def __init__(self, food_type='food', initiator_id=None, *, seller_id=None,
                 quantity=1, unit_price=None, graph_manager=None, **kwargs):
        super().__init__(seller_id, food_type, initiator_id, quantity=quantity,
                         unit_price=unit_price, graph_manager=graph_manager)
        self.name, self.food_type, self.food_only = 'BuyFood', food_type, True

    @classmethod
    def for_village_offer(cls, quote, graph_manager):
        return cls.for_village_binding(quote.item.uuid, quote.buyer.uuid, quote.seller.uuid,
                                       quote.unit_price, quote.purchase_slot, graph_manager)

    @classmethod
    def for_village_binding(cls, item_id, buyer_id, seller_id, unit_price, purchase_slot, graph_manager):
        if type(unit_price) not in (int, float) or not 0 < unit_price <= float('inf'):
            raise ValueError('Village meal price must be a positive finite number')
        try:
            unit_price = float(unit_price)
        except OverflowError as error:
            raise ValueError('Village meal price must be a positive finite number') from error
        if not math.isfinite(unit_price):
            raise ValueError('Village meal price must be a positive finite number')
        if purchase_slot is not None and (type(purchase_slot) is not int or purchase_slot < 0):
            raise ValueError('Village purchase slot must be a nonnegative integer or None')
        action = cls(item_id, buyer_id, seller_id=seller_id,
                     unit_price=unit_price, graph_manager=graph_manager)
        action.require_list_price = True
        action.purchase_slot = purchase_slot
        action.preconditions = [Condition('Can afford meal', 'wealth_money', None, unit_price)]
        # GOAP predicts buyer cash only; execution also transfers actual stock and seller cash.
        action.effects = [{'targets': ['initiator'], 'attribute': 'wealth_money',
                           'change_value': -unit_price}]
        return action


class DropItemAction(Action):
    """Move exact owned stock to a real location in the graph."""

    def __init__(self, item_id, initiator_id=None, *, quantity=1, placement=None, graph_manager=None):
        super().__init__('Drop Item', [], [], cost=0.3, initiator=initiator_id,
                         target=item_id, graph_manager=graph_manager)
        self.quantity = quantity
        self.placement = placement

    def execute_atomic_for_actor(self, character, graph_manager):
        return self.execute(character, graph_manager)

    def execute(self, character=None, graph_manager=None):
        identifier = self.initiator if character is None else character
        manager = graph_manager or self.graph_manager or getattr(identifier, 'graph_manager', None)
        economy = getattr(manager, 'economic_simulation', None)
        if economy is None:
            return False
        return economy.drop_item(identifier, self.target, self.quantity, placement=self.placement)


class WorkAction(Action):
    """Select a real shift; the job manager owns its settlement and receipt."""

    def __init__(self, job_type='current_job', initiator_id=None, *, occurrence=None,
                 graph_manager=None, **kwargs):
        super().__init__('Work', [], [], cost=0.4, initiator=initiator_id,
                         graph_manager=graph_manager)
        self.job_type = job_type
        self.occurrence = occurrence
        self.planning_shift = False

    @classmethod
    def for_actor(cls, character, graph_manager, *, occurrence=None):
        if occurrence is not None and (type(occurrence) is not int or occurrence < 0):
            raise ValueError('Work occurrence must be a nonnegative integer or None')
        economy = getattr(graph_manager, 'economic_simulation', None)
        if economy is None:
            return None
        try:
            role, shift, wages = economy.jobs.shift_offer(character)
        except ValueError:
            return None
        action = cls(role.job_name, occurrence=economy.work_slot if occurrence is None else occurrence,
                     graph_manager=graph_manager)
        action.name = f'Work as {role.job_name}'
        action.planning_shift = True
        minimum = getattr(getattr(economy, 'village_terms', None), 'work_energy_minimum', shift.energy_cost)
        action.preconditions = [Condition('Enough energy', 'energy', None, minimum),
                                Condition('New work slot', 'last_work_slot', None, action.occurrence, 'lt')]
        action.effects = [{'targets': ['initiator'], 'attribute': field, 'change_value': value}
                          for field, value in (('wealth_money', wages), ('energy', -shift.energy_cost),
                                               ('hunger_level', shift.hunger_cost),
                                               ('job_performance', shift.performance_gain),
                                               ('last_work_slot', f'set:{action.occurrence}'))]
        return action

    def execute_atomic_for_actor(self, character, graph_manager):
        return self.execute(character, graph_manager)

    def execute(self, character=None, graph_manager=None):
        from tiny_jobs import JobManager

        identifier = self.initiator if character is None else character
        manager = graph_manager or self.graph_manager or getattr(identifier, 'graph_manager', None)
        try:
            actor = resolve_registered_actor(manager, identifier)
        except (AttributeError, KeyError, TypeError, ValueError):
            return False
        if getattr(actor, 'graph_manager', None) is not manager:
            raise WorldIntegrityError('Work actor lost its authoritative graph binding')
        economy = getattr(manager, 'economic_simulation', None)
        if economy is not None and self.occurrence is None:
            self.occurrence = economy.work_slot
        jobs = economy.jobs if economy is not None else JobManager()
        job = None if self.job_type == 'current_job' else self.job_type
        return jobs.perform_job(actor, job=job, occurrence=self.occurrence)['success']


class SleepAction(Action):
    def __init__(self, duration=8, initiator_id=None, **kwargs):
        # Filter kwargs to only include parameters that Action.__init__ accepts
        base_action_params = {
            "related_skills",
            "default_target_is_initiator",
            "impact_rating_on_target",
            "impact_rating_on_initiator",
            "impact_rating_on_other",
            "action_id",
            "created_at",
            "expires_at",
            "completed_at",
            "priority",
            "related_goal",
            "graph_manager",
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in base_action_params}

        super().__init__(
            name="Sleep",
            initiator=initiator_id,
            cost=kwargs.get("cost", 0.0),
            preconditions=kwargs.get("preconditions", []),
            effects=kwargs.get(
                "effects",
                [
                    {"targets": ["initiator"], "attribute": "energy", "change_value": 5},
                    {"targets": ["initiator"], "attribute": "health_status", "change_value": 1},
                ],
            ),
            **filtered_kwargs,
        )
        self.duration = duration
    # No execute override needed


class SocialVisitAction(Action):
    def __init__(self, target_person, initiator_id=None, **kwargs):
        # Filter kwargs to only include parameters that Action.__init__ accepts
        base_action_params = {
            "related_skills",
            "default_target_is_initiator",
            "impact_rating_on_target",
            "impact_rating_on_initiator",
            "impact_rating_on_other",
            "action_id",
            "created_at",
            "expires_at",
            "completed_at",
            "priority",
            "related_goal",
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in base_action_params}

        super().__init__(
            name="SocialVisit",
            initiator=initiator_id,
            target=target_person,
            cost=kwargs.get("cost", 0.3),
            preconditions=kwargs.get("preconditions", []),
            effects=kwargs.get(
                "effects",
                [
                    {
                        "targets": ["initiator"],
                        "attribute": "social_wellbeing",
                        "change_value": 2,
                    },
                    {
                        "targets": ["initiator"],
                        "attribute": "happiness",
                        "change_value": 0.1,
                    },
                    {
                        "targets": ["target"], # self.target will be target_person object
                        "attribute": "friendship", # Assuming target Character object has 'friendship'
                        "change_value": 1,
                    },
                ],
            ),
            **filtered_kwargs,
        )
        self.target_person = target_person # Actual object is passed as target to super()__init__
    # No execute override needed


class ImproveJobPerformanceAction(Action):
    def __init__(self, method="study", initiator_id=None, **kwargs):
        # Filter kwargs to only include parameters that Action.__init__ accepts
        base_action_params = {
            "related_skills",
            "default_target_is_initiator",
            "impact_rating_on_target",
            "impact_rating_on_initiator",
            "impact_rating_on_other",
            "action_id",
            "created_at",
            "expires_at",
            "completed_at",
            "priority",
            "related_goal",
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in base_action_params}

        super().__init__(
            name="ImproveJobPerformance",
            initiator=initiator_id,
            cost=kwargs.get("cost", 0.5),
            preconditions=kwargs.get("preconditions", []),
            effects=kwargs.get(
                "effects",
                [
                    {
                        "targets": ["initiator"],
                        "attribute": "job_performance",
                        "change_value": 3,
                    },
                    {"targets": ["initiator"], "attribute": "energy", "change_value": -1},
                ],
            ),
            **filtered_kwargs,
        )
        self.method = method
    # No execute override needed


class PursueHobbyAction(Action):
    def __init__(self, hobby_type="reading", initiator_id=None, **kwargs):
        # Filter kwargs to only include parameters that Action.__init__ accepts
        base_action_params = {
            "related_skills",
            "default_target_is_initiator",
            "impact_rating_on_target",
            "impact_rating_on_initiator",
            "impact_rating_on_other",
            "action_id",
            "created_at",
            "expires_at",
            "completed_at",
            "priority",
            "related_goal",
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in base_action_params}

        super().__init__(
            name="PursueHobby",
            initiator=initiator_id,
            target=hobby_type,
            cost=kwargs.get("cost", 0.2),
            preconditions=kwargs.get("preconditions", []),
            effects=kwargs.get(
                "effects",
                [
                    {
                        "targets": ["initiator"],
                        "attribute": "happiness",
                        "change_value": 0.2,
                    },
                    {
                        "targets": ["initiator"],
                        "attribute": "mental_health",
                        "change_value": 1,
                    },
                ],
            ),
            **filtered_kwargs,
        )
        self.hobby_type = hobby_type
    # No execute override needed


class VisitDoctorAction(Action):
    def __init__(self, reason="checkup", initiator_id=None, **kwargs):
        # Filter kwargs to only include parameters that Action.__init__ accepts
        base_action_params = {
            "related_skills",
            "default_target_is_initiator",
            "impact_rating_on_target",
            "impact_rating_on_initiator",
            "impact_rating_on_other",
            "action_id",
            "created_at",
            "expires_at",
            "completed_at",
            "priority",
            "related_goal",
            "graph_manager",
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in base_action_params}

        super().__init__(
            name="VisitDoctor",
            initiator=initiator_id,
            cost=kwargs.get("cost", 0.6),
            preconditions=kwargs.get("preconditions", [Condition("CanAffordDoctor", "wealth_money", None, 10)]),
            effects=kwargs.get(
                "effects",
                [
                    {"targets": ["initiator"], "attribute": "health_status", "change_value": 3},
                    {"targets": ["initiator"], "attribute": "wealth_money", "change_value": -10},
                ],
            ),
            **filtered_kwargs,
        )
        self.reason = reason
    # No execute override needed


class GreetAction(SocialAction):
    def __init__(self, initiator, target, **kwargs):
        # Filter kwargs to only include parameters that Action.__init__ accepts
        base_action_params = {
            "related_skills",
            "default_target_is_initiator",
            "impact_rating_on_target",
            "impact_rating_on_initiator",
            "impact_rating_on_other",
            "action_id",
            "created_at",
            "expires_at",
            "completed_at",
            "priority",
            "related_goal",
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in base_action_params}

        _preconditions = kwargs.get("preconditions", [])
        _effects = kwargs.get(
            "effects",
            [
                {
                    "targets": ["target"],
                    "attribute": "social_wellbeing",
                    "change_value": 0.5,
                }
            ],
        )
        if "graph_manager" not in filtered_kwargs and "graph_manager" in kwargs: # Pass graph_manager if available
            filtered_kwargs["graph_manager"] = kwargs["graph_manager"]

        super().__init__(
            "Greet",
            _preconditions,
            _effects,
            kwargs.get("cost", 0.05),
            target=target,
            initiator=initiator,
            **filtered_kwargs,
        )
    
    def _get_social_impact(self):
        """Greeting has a small positive social impact"""
        return 0.05

    def execute(self, character=None, graph_manager=None):
        """Execute greeting with special response"""
        success = super().execute(character=character, graph_manager=graph_manager)
        
        if success and self.initiator and self.target:
            initiator_name = getattr(self.initiator, "name", str(self.initiator))
            target_name = getattr(self.target, "name", str(self.target))
            print(f"{initiator_name} greets {target_name}")
            
            # Greeting-specific response if target has the method
            if hasattr(self.target, "respond_to_greeting"):
                self.target.respond_to_greeting(self.initiator)
            elif hasattr(self.target, "respond_to_talk"):
                # Fallback to general talk response
                self.target.respond_to_talk(self.initiator)
        
        return success


class ShareNewsAction(SocialAction):
    def __init__(self, initiator, target, news_item, **kwargs):
        # Filter kwargs to only include parameters that Action.__init__ accepts
        base_action_params = {
            "related_skills",
            "default_target_is_initiator",
            "impact_rating_on_target",
            "impact_rating_on_initiator",
            "impact_rating_on_other",
            "action_id",
            "created_at",
            "expires_at",
            "completed_at",
            "priority",
            "related_goal",
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in base_action_params}

        _preconditions = kwargs.get("preconditions", [])
        _effects = kwargs.get(
            "effects",
            [
                {
                    "targets": ["target"],
                    "attribute": "social_wellbeing",
                    "change_value": 1,
                },
                {
                    "targets": ["target"],
                    "attribute": "knowledge",
                    "change_value": f"set:{news_item}", # Assuming news_item is a value to be set
                },
            ],
        )
        if "graph_manager" not in filtered_kwargs and "graph_manager" in kwargs: # Pass graph_manager if available
            filtered_kwargs["graph_manager"] = kwargs["graph_manager"]

        super().__init__(
            "ShareNews",
            _preconditions,
            _effects,
            kwargs.get("cost", 0.1),
            target=target,
            initiator=initiator,
            **filtered_kwargs,
        )
        self.news_item = news_item
    
    def _get_social_impact(self):
        """Sharing news has a moderate positive social impact"""
        return 0.15

    def execute(self, character=None, graph_manager=None):
        """Execute news sharing with memory recording"""
        success = super().execute(character=character, graph_manager=graph_manager)
        
        if success and self.initiator and self.target:
            initiator_name = getattr(self.initiator, "name", str(self.initiator))
            target_name = getattr(self.target, "name", str(self.target))
            print(f"{initiator_name} shares news with {target_name}: {self.news_item}")
            
            # Record news sharing in memory if available
            self._record_news_sharing()
        
        return success
    
    def _record_news_sharing(self):
        """Record the news sharing in memory"""
        if not self.graph_manager:
            return
            
        try:
            initiator_name = getattr(self.initiator, "name", str(self.initiator))
            target_name = getattr(self.target, "name", str(self.target))
            
            memory_description = f"{initiator_name} shared news with {target_name}: {self.news_item}"
            
            # Add to memory manager if available
            memory_manager = getattr(self.graph_manager, 'memory_manager', None)
            if memory_manager and hasattr(memory_manager, 'add_memory'):
                memory_manager.add_memory(memory_description, importance_score=4)
                
        except Exception as e:
            print(f"Warning: Could not record news sharing memory: {e}")


class OfferComplimentAction(SocialAction):
    def __init__(self, initiator, target, compliment_topic, **kwargs):
        # Filter kwargs to only include parameters that Action.__init__ accepts
        base_action_params = {
            "related_skills",
            "default_target_is_initiator",
            "impact_rating_on_target",
            "impact_rating_on_initiator",
            "impact_rating_on_other",
            "action_id",
            "created_at",
            "expires_at",
            "completed_at",
            "priority",
            "related_goal",
        }
        filtered_kwargs = {k: v for k, v in kwargs.items() if k in base_action_params}

        _preconditions = kwargs.get("preconditions", [])
        _effects = kwargs.get(
            "effects",
            [
                {
                    "targets": ["target"],
                    "attribute": "social_wellbeing",
                    "change_value": 1.5,
                },
                {
                    "targets": ["target"],
                    "attribute": "relationship_strength",
                    "change_value": 1,
                },
            ],
        )
        if "graph_manager" not in filtered_kwargs and "graph_manager" in kwargs: # Pass graph_manager if available
            filtered_kwargs["graph_manager"] = kwargs["graph_manager"]

        super().__init__(
            "OfferCompliment",
            _preconditions,
            _effects,
            kwargs.get("cost", 0.1),
            target=target,
            initiator=initiator,
            **filtered_kwargs,
        )
        self.compliment_topic = compliment_topic

    def _get_social_impact(self):
        """Compliments have a strong positive social impact"""
        return 0.2

    def execute(self, character=None, graph_manager=None):
        """Execute compliment with special response handling"""
        success = super().execute(character=character, graph_manager=graph_manager)
        
        if success and self.initiator and self.target:
            initiator_name = getattr(self.initiator, "name", str(self.initiator))
            target_name = getattr(self.target, "name", str(self.target))
            print(f"{initiator_name} compliments {target_name} about {self.compliment_topic}")
            
            # Compliment-specific response if target has the method
            if hasattr(self.target, "respond_to_compliment"):
                self.target.respond_to_compliment(self.initiator, self.compliment_topic)
            elif hasattr(self.target, "respond_to_talk"):
                # Fallback to general talk response
                response = self.target.respond_to_talk(self.initiator)
                if response:
                    print(f"Response: {response}")
        
        return success
