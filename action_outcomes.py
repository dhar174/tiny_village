"""Value-only context for live action attempts."""

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, TypedDict
from uuid import UUID

from actions import FOOD_STOCK_PREFIX, _ATTRIBUTE_ALIASES, owned_food_balances


def optional_label(value) -> str | None:
    """Optional names are metadata, never prerequisites for execution."""
    try:
        name = getattr(value, 'name', None)
        return str(name) if name else None
    except Exception:
        return None


def action_label(action) -> str:
    name = optional_label(action)
    if name is not None:
        return name
    try:
        return str(action)
    except Exception:
        return type(action).__name__


def actor_identity(actor) -> tuple[UUID | str | None, str | None]:
    """Capture optional actor metadata without letting it interrupt settlement."""
    try:
        identifier = getattr(actor, 'uuid', None)
        if not isinstance(identifier, (UUID, str)):
            identifier = None
    except Exception:
        identifier = None
    return identifier, optional_label(actor)


@dataclass(frozen=True)
class VerificationMismatch:
    diagnostic: str

    def __bool__(self) -> bool:
        return False


@dataclass(frozen=True)
class EventOrigin:
    occurrence_id: str
    name: str
    event_type: str
    route: str


@dataclass(frozen=True)
class ActionAttemptContext:
    source: str
    event_origin: EventOrigin | None = None
    request_id: str | None = None
    goal_name: str | None = None
    execution_id: str | None = None
    revision: int | None = None
    actions: tuple[str, ...] = ()
    cursor: int | None = None

    def plan_record(self) -> dict | None:
        if self.execution_id is None:
            return None
        return {
            'request_id': self.request_id, 'goal_name': self.goal_name,
            'execution_id': self.execution_id, 'revision': self.revision,
            'actions': self.actions, 'cursor': self.cursor,
        }

    def event_record(self) -> dict | None:
        return asdict(self.event_origin) if self.event_origin is not None else None


class ActionOutcome(TypedDict):
    timestamp: int
    action_name: str
    character_id: UUID | str | None
    character_name: str | None
    success: bool
    character_energy_before: int | float | None
    character_energy_after: int | float | None
    attempt_id: str
    source: str
    event_origin: dict | None
    plan: dict | None
    returned_success: bool | None
    verification: str
    failure_kind: str | None
    diagnostic: str | None
    modeled_effects: tuple[dict, ...]
    observed_fields: dict
    observation_status: str
    sink_errors: dict[str, str]


def _observe_value(read, *args) -> dict[str, Any]:
    try:
        value = read(*args)
        if type(value) in (type(None), bool, int, str) or type(value) is float and isfinite(value):
            return {'status': 'present', 'value': value}
    except (AttributeError, KeyError):
        return {'status': 'missing'}
    except Exception:
        pass  # Diagnostics must not affect execution or report guessed values.
    return {'status': 'unavailable'}


def observe_actor_fields(actor, manager, fields) -> dict:
    """Read only the specified actor fields, keeping the stores distinct."""
    try:
        node = manager.G.nodes[actor]
    except Exception:
        node = None
    observed = {}
    for field in fields:
        if field.startswith(FOOD_STOCK_PREFIX):
            observed[field] = {
                'graph': (_observe_value(lambda: owned_food_balances(node['inventory']).get(field, 0))
                          if node is not None else {'status': 'unavailable'}),
                'object': (_observe_value(lambda: owned_food_balances(actor.inventory).get(field, 0))
                           if actor is not None else {'status': 'unavailable'}),
                'graph_aliases': {},
            }
            continue
        aliases = {}
        if node is not None:
            for alias, canonical in _ATTRIBUTE_ALIASES.items():
                if canonical == field:
                    value = _observe_value(lambda key: node[key], alias)
                    if value['status'] != 'missing':
                        aliases[alias] = value
        observed[field] = {
            'graph': _observe_value(lambda key: node[key], field) if node is not None else {'status': 'unavailable'},
            'object': _observe_value(getattr, actor, field) if actor is not None else {'status': 'unavailable'},
            'graph_aliases': aliases,
        }
    return observed


def pair_observations(fields, before, after) -> dict:
    unavailable = {'status': 'unavailable'}
    observations = {}
    for field in fields:
        pre, post = before.get(field, {}), after.get(field, {})
        pre_aliases, post_aliases = pre.get('graph_aliases', {}), post.get('graph_aliases', {})
        result = {store: {'before': pre.get(store, unavailable), 'after': post.get(store, unavailable)}
                  for store in ('graph', 'object')}
        result['graph_aliases'] = {
            alias: {
                'before': pre_aliases.get(alias, _absent_alias(pre)),
                'after': post_aliases.get(alias, _absent_alias(post)),
            }
            for alias in sorted(pre_aliases.keys() | post_aliases.keys())
        }
        observations[field] = result
    return observations


def _absent_alias(snapshot) -> dict:
    return {'status': 'missing' if snapshot.get('graph', {}).get('status') in ('present', 'missing')
            else 'unavailable'}


def observation_status(observations, modeled_effects) -> str:
    statuses = {
        value['status'] for field in observations.values()
        for pair in (field['graph'], field['object'], *field['graph_aliases'].values())
        for value in pair.values()
    }
    if statuses == {'unavailable'}:
        return 'unavailable'
    if 'unavailable' in statuses:
        return 'partial'
    return 'captured' if modeled_effects else 'not_modeled'
