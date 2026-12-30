# tiny_event_handler.py
"""4. Event Handler (event_handler.py)
This module will be responsible for detecting and handling game events, triggering strategic updates.
"""
from calendar import monthrange
from copy import copy
from dataclasses import dataclass
from datetime import datetime, timedelta
from heapq import heappop, heappush
from itertools import chain
import importlib
import logging
import math
import random
from typing import List, Dict, Any, Optional, Callable
from uuid import uuid4

# from tiny_graph_manager import GraphManager as graph_manager
from actions import Action, ActionSystem, resolve_registered_actor
from tiny_locations import Location
import tiny_time_manager as time_manager
from tiny_types import GraphManager

# Import Effect Schema v2 components
from effect_schema import EffectV2
from effect_dispatcher import EffectDispatcher, resolve_event_venue
from character_attribute_mapper import AttributeMapper
from runtime_recovery import WorldIntegrityError, capture_attempt_failure


DEFAULT_EVENT_TYPE = "general"
EVENT_GRACE = timedelta(hours=1)
MAX_EVENT_ATTEMPTS = 32
MAX_CHILDREN_PER_EVENT = 8
MAX_PENDING_CASCADE_CHILDREN = 64


def _read_event(event, key, default=None):
    return event.get(key, default) if isinstance(event, dict) else getattr(event, key, default)


def _participant_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, (tuple, set, frozenset)):
        return list(value)
    return [value]


def _scalar(value, default):
    if value is None:
        return default
    if isinstance(value, str):
        value = int(value)
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"Expected a finite event number, got {value!r}")
    return value


def normalize_event(event):
    """Give timing, consequences and strategy the same canonical metadata."""
    kind = _read_event(event, "type")
    if kind is None or isinstance(kind, str) and not kind.strip():
        kind = _read_event(event, "event_type")
    if kind is not None and not isinstance(kind, str):
        raise ValueError("Event type must be a string")
    kind = (kind or "").strip().lower() or DEFAULT_EVENT_TYPE
    importance = max(0, int(_scalar(_read_event(event, "importance"), 5)))
    impact = _scalar(_read_event(event, "impact"), 0)
    fields = dict(
        importance=importance, impact=impact, _normalized_event_type=kind,
        _normalized_importance=importance, _normalized_impact=int(impact),
    )
    return {**event, **fields} if isinstance(event, dict) else _EventAttributeView(event, **fields)


def event_priority_key(event):
    """Use #699's integer-normalized priorities, excluding enqueue ties."""
    return (-_read_event(event, "_normalized_importance"),
            -abs(_read_event(event, "_normalized_impact")),
            _read_event(event, "_normalized_event_type"),
            str(_read_event(event, "name", "event")))


def _event_datetime(value):
    if isinstance(value, str):
        value = datetime.strptime(value, "%Y-%m-%d")
    if not isinstance(value, datetime) or value.utcoffset() is not None:
        raise ValueError("Event dates must use the local event clock")
    return value


class _EventAttributeView:
    """Add derived fields without mutating an attribute-based event payload."""

    def __init__(self, event, **fields):
        self._event = event
        vars(self).update(fields)

    def __getattr__(self, name):
        if isinstance(self._event, dict):
            try:
                return self._event[name]
            except KeyError:
                raise AttributeError(name) from None
        return getattr(self._event, name)


@dataclass
class _ReadyOccurrence:
    event: Any
    sequence: int
    slot: Optional[datetime]
    cascade: bool
    context: Any = None
    problem: Optional[str] = None

    def sort_key(self):
        if self.problem is not None:
            return (math.inf, math.inf, "", "", self.sequence)
        return (*event_priority_key(self.context), self.sequence)


class Event:
    def __init__(
        self,
        name,
        date,
        event_type,
        importance,
        impact,
        required_items=None,
        coordinates_location=None,
        location: Location = None,
        action_system=None,
        recurrence_pattern=None,
        effects=None,
        preconditions=None,
        cascading_events=None,
        participants=None,
        max_participants=None,
    ):
        ActionSystem = importlib.import_module("actions").ActionSystem
        self.snapshot_id = str(uuid4())
        self.name = name
        self.date = date
        self.type = event_type
        self.importance = importance
        self.impact = impact
        self.required_items = required_items if required_items else []
        self.coordinates_location = (
            coordinates_location if coordinates_location else (0, 0)
        )
        self.location = location
        self.action_system = action_system if action_system is not None else ActionSystem()

        # Enhanced event properties
        self.recurrence_pattern = recurrence_pattern  # Dict: {"type": "daily/weekly/monthly/yearly", "interval": 1, "end_date": None}
        self.effects = (
            effects if effects else []
        )  # List of effect dicts that modify game state
        self.preconditions = (
            preconditions if preconditions else []
        )  # Conditions that must be met for event to trigger
        self.cascading_events = (
            cascading_events if cascading_events else []
        )  # Events triggered by this event
        self.participants = _participant_list(participants)
        self.max_participants = max_participants  # Maximum number of participants

        # Event state tracking
        self.is_active = False
        self.last_triggered = None
        self.trigger_count = 0
        self._last_attempted_slot = None
        self.created_at = datetime.now()

    def is_recurring(self) -> bool:
        """Check if this event has a recurrence pattern."""
        return self.recurrence_pattern is not None

    def get_next_occurrence(self, from_date: datetime = None) -> Optional[datetime]:
        """Find the first recurring slot strictly after the supplied time."""
        if not self.is_recurring():
            return None
        now = _event_datetime(datetime.now() if from_date is None else from_date)
        anchor, kind, interval, end = self._recurrence()
        index = self._slot_index(anchor, kind, interval, now)
        slot = self._slot_at(anchor, kind, interval, index)
        if slot <= now:
            slot = self._slot_at(anchor, kind, interval, index + 1)
        return slot if end is None or slot <= end else None

    def _recurrence(self):
        pattern = self.recurrence_pattern
        if not isinstance(pattern, dict):
            raise ValueError("Recurrence must be a mapping")
        kind, interval = pattern.get("type", "daily"), pattern.get("interval", 1)
        if kind not in ("daily", "weekly", "monthly", "yearly"):
            raise ValueError(f"Unsupported recurrence type {kind!r}")
        if type(interval) is not int or interval < 1:
            raise ValueError("Recurrence interval must be a positive integer")
        end = pattern.get("end_date")
        return _event_datetime(self.date), kind, interval, _event_datetime(end) if end is not None else None

    @staticmethod
    def _slot_at(anchor, kind, interval, index):
        step = index * interval
        if kind in ("daily", "weekly"):
            return anchor + timedelta(days=step * (7 if kind == "weekly" else 1))
        if kind == "monthly":
            year, month = divmod(anchor.year * 12 + anchor.month - 1 + step, 12)
            month += 1
        else:
            year, month = anchor.year + step, anchor.month
        return anchor.replace(year=year, month=month, day=min(anchor.day, monthrange(year, month)[1]))

    @classmethod
    def _slot_index(cls, anchor, kind, interval, now):
        """Index near now, adjusted at most one slot for calendar boundaries."""
        if kind in ("daily", "weekly"):
            period = interval * (7 if kind == "weekly" else 1)
            return max(0, (now - anchor).days // period)
        units = now.year - anchor.year
        if kind == "monthly":
            units = units * 12 + now.month - anchor.month
        index = max(0, units // interval)
        if index and cls._slot_at(anchor, kind, interval, index) > now:
            index -= 1
        return index

    def _due_slot(self, now, scheduled_for=None):
        """Return the current unattempted slot, never an early or stale one."""
        if scheduled_for is not None or not self.is_recurring():
            slot = _event_datetime(self.date if scheduled_for is None else scheduled_for)
            if self._last_attempted_slot is not None:
                return None
        else:
            anchor, kind, interval, end = self._recurrence()
            limit = min(now, end) if end is not None else now
            if limit < anchor:
                return None
            slot = self._slot_at(anchor, kind, interval, self._slot_index(anchor, kind, interval, limit))
            if self._last_attempted_slot is not None and slot <= self._last_attempted_slot:
                return None
        return slot if timedelta(0) <= now - slot < EVENT_GRACE else None

    def should_trigger(self, current_time: datetime) -> bool:
        """Read eligibility without advancing the schedule."""
        return self._due_slot(_event_datetime(current_time)) is not None and self.check_preconditions(
            current_time=current_time,
        )

    def check_preconditions(self, *, current_time=None, participants=None, location=None, current_weather=None) -> bool:
        """Check if all preconditions for the event are met."""
        for condition in self.preconditions:
            condition_type = condition.get("type")

            if condition_type == "attribute_check":
                target = condition.get("target")
                attribute = condition.get("attribute")
                operator = condition.get("operator", ">=")
                threshold = condition.get("threshold", 0)

                # Check participant attributes
                if target == "participants":
                    for participant in self.participants if participants is None else participants:
                        if hasattr(participant, attribute):
                            value = getattr(participant, attribute)
                            if not self._evaluate_condition(value, operator, threshold):
                                return False

            elif condition_type == "time_check":
                current_time = datetime.now() if current_time is None else current_time
                start_time = condition.get("start_time")
                end_time = condition.get("end_time")

                if start_time and current_time < start_time:
                    return False
                if end_time and current_time > end_time:
                    return False

            elif condition_type == "weather_check":
                required_weather = condition.get("weather")
                if current_weather is not None and current_weather != required_weather:
                    return False

            elif condition_type == "location_check":
                required_location = condition.get("location")
                venue = self.location if location is None else location
                if venue is not None and venue.name != required_location:
                    return False

        return True

    def _evaluate_condition(self, value, operator: str, threshold) -> bool:
        """Evaluate a condition based on operator."""
        if operator == ">=":
            return value >= threshold
        elif operator == ">":
            return value > threshold
        elif operator == "<=":
            return value <= threshold
        elif operator == "<":
            return value < threshold
        elif operator == "==":
            return value == threshold
        elif operator == "!=":
            return value != threshold
        return True

    def check_required_items(self, available_items: List[Any]) -> bool:
        """Check if all required items are available."""
        if not self.required_items:
            return True

        for required_item in self.required_items:
            if required_item not in available_items:
                return False
        return True

    def add_participant(self, character) -> bool:
        """Add a character as participant if space available."""
        if self.max_participants and len(self.participants) >= self.max_participants:
            return False
        if character not in self.participants:
            self.participants.append(character)
        return True

    def remove_participant(self, character) -> bool:
        """Remove a character from participants."""
        if character in self.participants:
            self.participants.remove(character)
            return True
        return False

    def to_dict(self):
        return {
            "name": self.name,
            "date": self.date,
            "type": self.type,
            "importance": self.importance,
            "impact": self.impact,
            "required_items": self.required_items,
            "coordinates_location": self.coordinates_location,
            "recurrence_pattern": self.recurrence_pattern,
            "effects": self.effects,
            "preconditions": self.preconditions,
            "cascading_events": self.cascading_events,
            "participants": [
                p.name if hasattr(p, "name") else str(p) for p in self.participants
            ],
            "max_participants": self.max_participants,
            "is_active": self.is_active,
            "last_triggered": (
                self.last_triggered.isoformat() if self.last_triggered else None
            ),
            "trigger_count": self.trigger_count,
            "created_at": self.created_at.isoformat(),
        }

    def __str__(self):
        recurrence_info = ""
        if self.is_recurring():
            pattern = self.recurrence_pattern
            recurrence_info = (
                f" (Recurring: {pattern['type']} every {pattern.get('interval', 1)})"
            )
        return f"{self.name} - {self.date} - {self.type} - {self.importance} - {self.impact}{recurrence_info} - Participants: {len(self.participants)}"

    def __repr__(self):
        return self.__str__()

    # Events are graph nodes. Their mutable descriptive fields must not change
    # their hash or make two independently scheduled occurrences coalesce.
    __eq__ = object.__eq__
    __hash__ = object.__hash__


class EventHandler:
    def __init__(self, graph_manager=None, time_manager=None):
        # Use the global GraphManager instance if none provided
        if graph_manager is None:
            try:
                from tiny_globals import get_global_graph_manager
                self.graph_manager = get_global_graph_manager()
            except ImportError:
                print("Warning: Could not import global GraphManager, using None")
                self.graph_manager = None
        else:
            self.graph_manager = graph_manager

        self.events = []
        self._enqueue_order = {}
        self._next_sequence = 0
        self.active_events = []
        self.processed_events = []
        self.time_manager = time_manager
        self.event_triggers = {}  # Dict to store custom event triggers
        self.cascading_event_queue = []  # Queue for cascading events
        
        # Initialize Effect Schema v2 dispatcher
        self.effect_dispatcher = EffectDispatcher(self.graph_manager)
        self.last_dispatch_failures = []
        self.last_successful_occurrences = {}
        self.occurrence_history = None
        self.weather_provider = None

    def add_event(self, event):
        """Add an event or event-like payload to the handler and register it in the graph."""
        if any(queued is event for queued in self.events):
            return

        event_name = self._event_name(event)
        if self.graph_manager and isinstance(event, Event):
            self.graph_manager.add_event_node(event)
        self.events.append(event)
        self._sequence_for(event)
        logging.info(f"Added event: {event_name}")

    def remove_event(self, event_name: str) -> bool:
        """Remove an event by name."""
        for event in self.events:
            if self._event_name(event) == event_name:
                self._discard_event_reference(self.events, event)
                self._discard_event_reference(self.active_events, event)
                self._enqueue_order.pop(id(event), None)
                logging.info(f"Removed event: {event_name}")
                return True
        return False

    def update_event(self, event_name: str, **kwargs) -> bool:
        """Update an existing event with new properties."""
        for event in self.events:
            if self._event_name(event) == event_name:
                if isinstance(event, dict):
                    event.update(kwargs)
                else:
                    for key, value in kwargs.items():
                        if hasattr(event, key):
                            setattr(event, key, value)
                    if isinstance(event, Event) and self.graph_manager and event in self.graph_manager.G:
                        registry = self.graph_manager.events
                        if event.name != event_name:
                            if registry.get(event_name) is event:
                                del registry[event_name]
                                for other in reversed(list(self.graph_manager.G)):
                                    if (other is not event and isinstance(other, Event)
                                            and other.name == event_name):
                                        registry[event_name] = other
                                        break
                            registry[event.name] = event
                        self.graph_manager.G.nodes[event].update(
                            name=event.name, event_type=event.type, date=event.date,
                            importance=event.importance, impact=event.impact,
                            required_items=event.required_items, coordinates_location=event.coordinates_location,
                        )
                logging.info(f"Updated event: {event_name}")
                return True
        return False

    def get_event(self, event_name: str) -> Optional["Event"]:
        """Get an event by name."""
        for event in self.events:
            if self._event_name(event) == event_name:
                return event
        return None

    def check_events(self, current_time: datetime = None) -> List[Any]:
        """Inspect due roots without consuming them."""
        now = _event_datetime(self._now() if current_time is None else current_time)
        return [ready.event for ready in self._ready_occurrences(now, self.events)
                if ready.problem is None]

    @staticmethod
    def _now():
        return datetime.now()

    def _sequence_for(self, event):
        key = id(event)
        if key not in self._enqueue_order:
            self._enqueue_order[key] = self._next_sequence
            self._next_sequence += 1
        return self._enqueue_order[key]

    def _prepare_occurrence(self, event, now, sequence, *, scheduled_for=None):
        slot = None
        cascade = scheduled_for is not None
        try:
            if isinstance(event, Event):
                slot = event._due_slot(now, scheduled_for)
                if slot is None:
                    return None
            elif not (isinstance(event, dict) or hasattr(event, "type") or hasattr(event, "event_type")):
                raise ValueError("Unsupported event payload")
            context = self._event_context(normalize_event(event))
            participants = self._resolve_participants(context)
            venue = resolve_event_venue(self.graph_manager, context.location)
            context = _EventAttributeView(context, participants=participants, location=venue)
            if isinstance(event, Event):
                if not event.check_preconditions(
                    current_time=now, participants=participants, location=venue,
                    current_weather=self.weather_provider() if self.weather_provider else None,
                ) or not self._check_event_requirements(context):
                    return None
            return _ReadyOccurrence(event, sequence, slot, cascade, context=context)
        except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as error:
            return _ReadyOccurrence(event, sequence, slot, cascade, problem=str(error))

    def _ready_occurrences(self, now, roots, cascades=()):
        seen = set()
        for scheduled_for, event in chain(((None, e) for e in roots), cascades):
            identity = id(event)
            if identity in seen:
                continue
            seen.add(identity)
            ready = self._prepare_occurrence(
                event, now, self._enqueue_order.get(identity, self._next_sequence + len(seen)),
                scheduled_for=scheduled_for,
            )
            if ready is not None:
                yield ready

    def process_events(self, current_time: datetime = None) -> Dict[str, Any]:
        """Process all triggered events and their effects."""
        results, _ = self.process_events_with_receipts(current_time)
        return results

    def process_events_with_receipts(
        self, current_time: Optional[datetime] = None, *, verify_world=None,
    ) -> tuple[Dict[str, Any], tuple[Any, ...]]:
        """Return the legacy summary and original successful events in effect order."""
        now = _event_datetime(self._now() if current_time is None else current_time)
        return self._dispatch_due(now, include_roots=True, verify_world=verify_world)

    def _dispatch_due(self, now, *, include_roots, verify_world=None):
        results = {
            "processed_events": [],
            "failed_events": [],
            "cascading_events": [],
            "state_changes": {},
        }
        successful_events = []
        settled_events = []
        self.last_dispatch_failures.clear()
        self.last_successful_occurrences.clear()
        pending = []
        for due, event in self.cascading_event_queue:
            try:
                if now - _event_datetime(due) >= EVENT_GRACE:
                    continue
            except ValueError:
                pass  # The ordinary occurrence validator will reject it.
            pending.append((due, event))
        self.cascading_event_queue = pending
        queue = []
        roots = self.events if include_roots else ()
        for event in chain(roots, (event for _, event in pending)):
            self._sequence_for(event)
        for ready in self._ready_occurrences(now, roots, self.cascading_event_queue):
            heappush(queue, (ready.sort_key(), ready))

        for _ in range(MAX_EVENT_ATTEMPTS):
            if not queue:
                break
            _, ready = heappop(queue)
            event = ready.event
            event_name = self._event_name(event)
            occurrence_id = f'{ready.sequence}:{(ready.slot or now).isoformat()}'
            history = self.occurrence_history
            if history is not None and occurrence_id in history:
                self._consume(ready, invalid=ready.problem is not None)
                continue
            try:
                if verify_world is not None:
                    verify_world()
                if history is not None:
                    history[occurrence_id] = False
                if ready.problem is not None:
                    self._consume(ready, invalid=True)
                    raise ValueError(ready.problem)
                self._consume(ready)
                effects = self._prepare_effects(ready.context)
                if ready.cascade:
                    self.add_event(event)
                for effect in effects:
                    with capture_attempt_failure() as captured:
                        applied = self.effect_dispatcher.apply_effect(
                            effect, ready.context, require_complete=True,
                        )
                    if verify_world is not None:
                        verify_world()
                    if not applied:
                        raise ValueError(f"Effect {effect.attribute!r} did not apply") from (
                            captured[0] if captured else None
                        )
                if isinstance(event, Event):
                    self._update_event_relationships(event, ready.context)
                    if verify_world is not None:
                        verify_world()
                    event.is_active = True
                    event.last_triggered = now
                    event.trigger_count += 1
                    if not any(active is event for active in self.active_events):
                        self.active_events.append(event)
                    self.processed_events.append(event)
            except WorldIntegrityError as error:
                error.event_id, error.event_name = occurrence_id, event_name
                error.settled_events = tuple(settled_events)
                raise
            except Exception as error:
                logging.warning("Event %s failed: %s", event_name, error)
                results["failed_events"].append(event_name)
                self.last_dispatch_failures.append((occurrence_id, event_name, error))
                continue

            results["processed_events"].append(event_name)
            successful_events.append(event)
            self.last_successful_occurrences[id(event)] = occurrence_id
            if history is not None:
                history[occurrence_id] = True
            settled_events.append({'event_id': occurrence_id, 'name': event_name})
            if ready.cascade:
                results["cascading_events"].append(event_name)
            elif isinstance(event, Event):
                for child in self._queue_cascades(event, ready.context, now):
                    heappush(queue, (child.sort_key(), child))

        live_ids = {id(event) for event in self.events}
        live_ids.update(id(event) for _, event in self.cascading_event_queue)
        self._enqueue_order = {key: seq for key, seq in self._enqueue_order.items() if key in live_ids}
        return results, tuple(successful_events)

    def _consume(self, ready, *, invalid=False):
        event = ready.event
        if invalid or not isinstance(event, Event):
            self.events[:] = [queued for queued in self.events if queued is not event]
        else:
            event._last_attempted_slot = ready.slot
        if ready.cascade:
            self.cascading_event_queue[:] = [
                entry for entry in self.cascading_event_queue if entry[1] is not event
            ]

    @staticmethod
    def _prepare_effects(event):
        raw_effects = _read_event(event, "effects")
        if raw_effects is None:
            return ()
        if not isinstance(raw_effects, (list, tuple)):
            raise ValueError("Event effects must be a sequence")
        effects = []
        for raw in raw_effects:
            if isinstance(raw, dict):
                effect = EffectV2.from_dict(raw)
            elif isinstance(raw, EffectV2):
                effect = copy(raw)
                effect.validate()
            else:
                raise ValueError("Unsupported event effect descriptor")
            if not isinstance(effect.chain, list):
                raise ValueError("Event effect chain must be a list of attribute names")
            names = chain((effect.attribute,), effect.targets, effect.chain,
                          (condition.attribute for condition in effect.conditions))
            if any(not isinstance(name, str) or not name.strip() for name in names):
                raise ValueError("Event effect attributes and targets must be nonempty strings")
            if type(effect.change_value) in (int, float) and not math.isfinite(effect.change_value):
                raise ValueError("Event effect change_value must be finite")
            effects.append(effect)
        return tuple(effects)

    def _event_name(self, event: Any) -> str:
        """Resolve a human-readable event name from Event or event-like payloads."""
        if isinstance(event, Event):
            return event.name

        event_type = _read_event(event, "_normalized_event_type", self._event_type(event))
        if isinstance(event, dict):
            return str(event.get("name") or event_type or "unnamed_event")
        return str(getattr(event, "name", None) or event_type or "unnamed_event")

    def _event_type(self, event: Any) -> Optional[str]:
        """Resolve the canonical event type for Event and event-like payloads."""
        if isinstance(event, Event):
            return event.type
        if isinstance(event, dict):
            return event.get("type") or event.get("event_type")
        return getattr(event, "type", None) or getattr(event, "event_type", None)

    def _event_context(self, event: Any) -> Any:
        """Provide object-style access for event-like payloads used by the effect dispatcher."""
        if isinstance(event, Event):
            return event
        read = event.get if isinstance(event, dict) else lambda key, default=None: getattr(event, key, default)
        participants = list(_participant_list(read("participants")))
        event_type = self._event_type(event)
        fields = dict(
            name=self._event_name(event),
            type=event_type,
            event_type=event_type,
            importance=read("importance", 0),
            impact=read("impact", 0),
            participants=participants,
            location=read("location"),
        )
        return _EventAttributeView(event, **fields)

    def _resolve_participants(self, event):
        participants, seen = [], set()
        for ref in event.participants:
            try:
                actor = resolve_registered_actor(self.graph_manager, ref)
            except (KeyError, TypeError, ValueError) as error:
                logging.warning("Event %s ignored participant %r: %s", event.name, ref, error)
                continue
            key = getattr(actor, "uuid", id(actor))
            if key not in seen:
                seen.add(key)
                participants.append(actor)
        return participants

    def _iter_events(self) -> List["Event"]:
        """Return only canonical Event instances from the mixed event queue."""
        return [event for event in self.events if isinstance(event, Event)]

    def _discard_event_reference(self, events: List[Any], target: Any) -> bool:
        """Remove a queued event by identity instead of equality semantics."""
        for index, event in enumerate(events):
            if event is target:
                del events[index]
                return True
        return False

    def _check_event_requirements(self, event: "Event") -> bool:
        """Check if all event requirements are met."""
        if not event.required_items:
            return True
        if not isinstance(event.required_items, (list, tuple, set, frozenset)):
            raise ValueError("Event required_items must be a collection")

        # Get available items from the graph
        available_items = []
        if event.location:
            # Check items at the event location
            for node in self.graph_manager.G.nodes():
                if hasattr(
                    node, "coordinates_location"
                ) and event.location.contains_point(*node.coordinates_location):
                    if hasattr(node, "item_type"):  # It's an item
                        available_items.append(node)

        return event.check_required_items(available_items)

    def _apply_single_effect(self, event: "Event", effect: Dict[str, Any]):
        """
        Legacy method for applying single effects (deprecated in v2.0).
        
        This method is kept for backward compatibility but delegates to the new
        effect dispatcher system. It will be removed in v3.0.
        
        Use the event batch to apply validated effects in lifecycle order.
        """
        import warnings
        warnings.warn(
            "_apply_single_effect is deprecated as of v2.0 and will be removed in v3.0. "
            "Use process_events instead.",
            DeprecationWarning,
            stacklevel=2
        )
        
        try:
            effect_v2 = EffectV2.from_dict(effect)
            return self.effect_dispatcher.apply_effect(effect_v2, event)
        except Exception as e:
            logging.error(f"Error in legacy effect application: {e}")
            return False

    def _modify_entity_attribute(self, entity, attribute: str, change_value):
        """Modify an attribute of an entity."""
        if getattr(type(entity), '_mutate_scalar', None) is not None:
            from actions import apply_attribute_change
            actual_attr, _, _, _ = AttributeMapper.map_attribute(attribute)
            return apply_attribute_change(entity, self.graph_manager, actual_attr,
                                          lambda current: current + change_value)
        if hasattr(entity, "get_state"):
            state = entity.get_state()
            current_value = state.get(attribute, 0)
            if isinstance(current_value, (int, float)):
                new_value = current_value + change_value
                state[attribute] = new_value
                logging.debug(
                    f"Modified {entity} {attribute}: {current_value} -> {new_value}"
                )
        elif hasattr(entity, attribute):
            current_value = getattr(entity, attribute)
            if isinstance(current_value, (int, float)):
                new_value = current_value + change_value
                setattr(entity, attribute, new_value)
                logging.debug(
                    f"Modified {entity} {attribute}: {current_value} -> {new_value}"
                )

    def _update_event_relationships(self, event, context):
        """Link the same actors and venue used for direct dispatch."""
        venue = context.location
        for participant in context.participants:
            if not self.graph_manager.G.has_edge(participant, event):
                self.graph_manager.add_character_event_edge(
                    participant,
                    event,
                    participation_status=True,
                    role="participant",
                    impact_on_character=context.impact,
                    emotional_outcome=max(1, context.importance),
                    venue=venue,
                )
        if venue is not None and not self.graph_manager.G.has_edge(venue, event):
            self.graph_manager.add_location_event_edge(
                venue,
                event,
                event_occurrence={"frequency": 1, "predictability": 3},
                location_role="venue",
                capacity=event.max_participants or 100,
                preparation_level=5,
            )

    def _queue_cascades(self, parent, context, now):
        """Admit only direct children, sharing the poll timestamp and ready queue."""
        definitions = parent.cascading_events
        if not isinstance(definitions, (list, tuple)):
            logging.warning("Event %s cascade definitions must be a sequence", parent.name)
            return
        if len(definitions) > MAX_CHILDREN_PER_EVENT:
            logging.warning("Event %s cascade fan-out limit %d; skipped %d excess definitions",
                            parent.name, MAX_CHILDREN_PER_EVENT, len(definitions) - MAX_CHILDREN_PER_EVENT)
        for index, definition in enumerate(definitions[:MAX_CHILDREN_PER_EVENT], 1):
            try:
                if not isinstance(definition, dict):
                    raise ValueError("Cascade definition must be a mapping")
                if definition.get("cascading_events"):
                    raise ValueError("Nested cascade definitions are not supported")
                if len(self.cascading_event_queue) >= MAX_PENDING_CASCADE_CHILDREN:
                    logging.warning("Event %s cascade queue limit %d; remaining children rejected",
                                    parent.name, MAX_PENDING_CASCADE_CHILDREN)
                    break
                delay = _scalar(definition.get("delay"), 0)
                if delay < 0:
                    raise ValueError("Cascade delay cannot be negative")
                due = now + timedelta(hours=delay)
                venue = definition.get("location", context.location)
                coords = parent.coordinates_location if "location" not in definition else getattr(
                    venue, "coordinates_location", None,
                )
                child = Event(
                    name=definition.get("name", f"{parent.name}_cascade_{index}"),
                    date=due, event_type=definition.get("type", self._event_type(context)),
                    importance=definition.get("importance", max(1, context.importance - 1)),
                    impact=definition.get("impact", context.impact),
                    location=venue, coordinates_location=definition.get("coordinates_location", coords),
                    action_system=parent.action_system,
                    participants=definition.get("participants", list(context.participants)),
                    required_items=definition.get("required_items"),
                    effects=definition.get("effects"), preconditions=definition.get("preconditions"),
                    max_participants=definition.get("max_participants"),
                )
                sequence = self._sequence_for(child)
                self.cascading_event_queue.append((due, child))
                if due == now:
                    occurrence = self._prepare_occurrence(child, now, sequence, scheduled_for=due)
                    if occurrence is not None:
                        yield occurrence
            except (AttributeError, KeyError, TypeError, ValueError, OverflowError) as error:
                logging.warning("Event %s rejected cascade child %d: %s", parent.name, index, error)

    def process_cascading_queue(self, current_time: datetime = None) -> List[str]:
        """Legacy names-only adapter for the bounded cascade dispatcher."""
        now = _event_datetime(self._now() if current_time is None else current_time)
        summary, _ = self._dispatch_due(now, include_roots=False)
        return summary["cascading_events"]

    def check_daily_events(self, current_time: datetime = None) -> Dict[str, Any]:
        """Enhanced daily event detection with recurring event scheduling."""
        current_time = _event_datetime(self._now() if current_time is None else current_time)
        recurring = [event.name for event in self.check_events(current_time)
                     if isinstance(event, Event) and event.is_recurring()]

        # Process any scheduled cascading events
        cascading_processed = self.process_cascading_queue(current_time)

        # Check for special date-based events
        special_events = self._check_special_date_events(current_time)

        return {
            "event": "daily_check",
            "date": current_time.strftime("%Y-%m-%d"),
            "recurring_events": recurring,
            "cascading_events": cascading_processed,
            "special_events": [e.name for e in special_events],
            "total_events": len(recurring) + len(cascading_processed) + len(special_events),
        }

    def _check_special_date_events(self, current_time: datetime) -> List["Event"]:
        """Check for special date-based events (holidays, seasons, etc.)."""
        special_events = []

        # Check for seasonal events
        month = current_time.month
        day = current_time.day

        # Example seasonal events
        if month == 12 and day == 25:  # Christmas
            special_events.append(self.create_holiday_event("Christmas", current_time))
        elif month == 1 and day == 1:  # New Year
            special_events.append(self.create_holiday_event("New Year", current_time))
        elif month == 10 and day == 31:  # Halloween
            special_events.append(self.create_holiday_event("Halloween", current_time))

        # Check for market days (every 7 days)
        if current_time.weekday() == 6:  # Sunday
            special_events.append(self.create_market_event(current_time))

        return [e for e in special_events if e is not None]

    # Event Creation Helper Methods
    def create_holiday_event(
        self, holiday_name: str, date: datetime, location=None
    ) -> "Event":
        """Create a holiday event with predefined effects."""
        effects = [
            {
                "type": "attribute_change",
                "targets": ["participants"],
                "attribute": "happiness",
                "change_value": 10,
            },
            {
                "type": "relationship_change",
                "targets": ["participants"],
                "attribute": "relationship_strength",
                "change_value": 5,
            },
        ]

        return Event(
            name=f"{holiday_name} Celebration",
            date=date,
            event_type="holiday",
            importance=8,
            impact=5,
            location=location,
            effects=effects,
            max_participants=50,
        )

    def create_market_event(self, date: datetime, location=None) -> "Event":
        """Create a market day event."""
        effects = [
            {
                "type": "attribute_change",
                "targets": ["location"],
                "attribute": "economic_activity",
                "change_value": 20,
            }
        ]

        return Event(
            name="Market Day",
            date=date,
            event_type="economic",
            importance=5,
            impact=3,
            location=location,
            effects=effects,
            recurrence_pattern={"type": "weekly", "interval": 1},
            max_participants=100,
        )

    def create_weather_event(
        self, weather_type: str, date: datetime, severity: int = 5
    ) -> "Event":
        """Create a weather-based event."""
        effects = []

        if weather_type == "storm":
            effects = [
                {
                    "type": "attribute_change",
                    "targets": ["participants"],
                    "attribute": "safety",
                    "change_value": -severity,
                }
            ]
        elif weather_type == "drought":
            effects = [
                {
                    "type": "attribute_change",
                    "targets": ["location"],
                    "attribute": "water_level",
                    "change_value": -severity * 2,
                }
            ]

        return Event(
            name=f"{weather_type.title()} Event",
            date=date,
            event_type="weather",
            importance=severity,
            impact=severity,
            effects=effects,
        )

    def create_social_event(
        self, event_name: str, date: datetime, participants=None, location=None
    ) -> "Event":
        """Create a social gathering event."""
        effects = [
            {
                "type": "attribute_change",
                "targets": ["participants"],
                "attribute": "social_satisfaction",
                "change_value": 8,
            },
            {
                "type": "relationship_change",
                "targets": ["participants"],
                "attribute": "relationship_strength",
                "change_value": 3,
            },
        ]

        return Event(
            name=event_name,
            date=date,
            event_type="social",
            importance=6,
            impact=4,
            location=location,
            participants=participants or [],
            effects=effects,
            max_participants=20,
        )

    def create_work_event(
        self, task_name: str, date: datetime, required_items=None, location=None
    ) -> "Event":
        """Create a work or task-based event."""
        effects = [
            {
                "type": "attribute_change",
                "targets": ["participants"],
                "attribute": "productivity",
                "change_value": 5,
            },
            {
                "type": "attribute_change",
                "targets": ["location"],
                "attribute": "development_level",
                "change_value": 2,
            },
        ]

        return Event(
            name=task_name,
            date=date,
            event_type="work",
            importance=4,
            impact=3,
            location=location,
            required_items=required_items or [],
            effects=effects,
            max_participants=10,
        )

    # Event Template System
    def get_event_templates(self) -> Dict[str, Dict[str, Any]]:
        """Get predefined event templates for easy event creation."""
        return {
            "village_festival": {
                "type": "social",
                "importance": 9,
                "impact": 6,
                "effects": [
                    {
                        "type": "attribute_change",
                        "targets": ["participants"],
                        "attribute": "happiness",
                        "change_value": 15,
                    },
                    {
                        "type": "relationship_change",
                        "targets": ["participants"],
                        "attribute": "community_bond",
                        "change_value": 10,
                    },
                ],
                "max_participants": 100,
                "required_items": ["decorations", "food", "music"],
            },
            "harvest_season": {
                "type": "economic",
                "importance": 8,
                "impact": 7,
                "effects": [
                    {
                        "type": "attribute_change",
                        "targets": ["location"],
                        "attribute": "food_supply",
                        "change_value": 50,
                    },
                    {
                        "type": "attribute_change",
                        "targets": ["participants"],
                        "attribute": "wealth",
                        "change_value": 20,
                    },
                ],
                "recurrence_pattern": {"type": "yearly", "interval": 1},
                "max_participants": 30,
            },
            "merchant_arrival": {
                "type": "economic",
                "importance": 6,
                "impact": 4,
                "effects": [
                    {
                        "type": "attribute_change",
                        "targets": ["location"],
                        "attribute": "trade_activity",
                        "change_value": 25,
                    }
                ],
                "cascading_events": [
                    {
                        "name": "market_expansion",
                        "type": "economic",
                        "delay": 24,  # 24 hours later
                        "effects": [
                            {
                                "type": "attribute_change",
                                "targets": ["location"],
                                "attribute": "economic_development",
                                "change_value": 10,
                            }
                        ],
                    }
                ],
                "max_participants": 15,
            },
            "natural_disaster": {
                "type": "crisis",
                "importance": 10,
                "impact": -8,
                "effects": [
                    {
                        "type": "attribute_change",
                        "targets": ["participants"],
                        "attribute": "safety",
                        "change_value": -20,
                    },
                    {
                        "type": "attribute_change",
                        "targets": ["location"],
                        "attribute": "infrastructure",
                        "change_value": -30,
                    },
                ],
                "cascading_events": [
                    {
                        "name": "rebuilding_effort",
                        "type": "work",
                        "delay": 72,  # 3 days later
                        "effects": [
                            {
                                "type": "attribute_change",
                                "targets": ["location"],
                                "attribute": "infrastructure",
                                "change_value": 15,
                            }
                        ],
                    }
                ],
            },
            # Enhanced templates for emergent storytelling
            "mysterious_stranger": {
                "type": "social",
                "importance": 7,
                "impact": 4,
                "effects": [
                    {
                        "type": "attribute_change",
                        "targets": ["participants"],
                        "attribute": "curiosity",
                        "change_value": 15,
                    },
                    {
                        "type": "attribute_change",
                        "targets": ["location"],
                        "attribute": "mystery_level",
                        "change_value": 20,
                    },
                ],
                "cascading_events": [
                    {
                        "name": "stranger_reveals_quest",
                        "type": "quest",
                        "delay": 48,  # 2 days later
                        "effects": [
                            {
                                "type": "attribute_change",
                                "targets": ["participants"],
                                "attribute": "adventure_opportunity",
                                "change_value": 25,
                            }
                        ],
                    }
                ],
                "max_participants": 5,
            },
            "community_project": {
                "type": "work",
                "importance": 8,
                "impact": 6,
                "effects": [
                    {
                        "type": "attribute_change",
                        "targets": ["participants"],
                        "attribute": "community_pride",
                        "change_value": 20,
                    },
                    {
                        "type": "attribute_change",
                        "targets": ["location"],
                        "attribute": "infrastructure",
                        "change_value": 30,
                    },
                ],
                "preconditions": [
                    {
                        "type": "attribute_check",
                        "target": "participants",
                        "attribute": "energy",
                        "operator": ">=",
                        "threshold": 40,
                    }
                ],
                "cascading_events": [
                    {
                        "name": "project_celebration",
                        "type": "social",
                        "delay": 24,
                        "effects": [
                            {
                                "type": "attribute_change",
                                "targets": ["participants"],
                                "attribute": "satisfaction",
                                "change_value": 15,
                            }
                        ],
                    }
                ],
                "max_participants": 20,
                "required_items": ["tools", "materials"],
            },
            "lost_traveler": {
                "type": "social",
                "importance": 6,
                "impact": 3,
                "effects": [
                    {
                        "type": "attribute_change",
                        "targets": ["participants"],
                        "attribute": "helpfulness",
                        "change_value": 10,
                    },
                    {
                        "type": "relationship_change",
                        "targets": ["participants"],
                        "attribute": "reputation",
                        "change_value": 8,
                    },
                ],
                "cascading_events": [
                    {
                        "name": "traveler_reward",
                        "type": "economic",
                        "delay": 12,
                        "effects": [
                            {
                                "type": "attribute_change",
                                "targets": ["participants"],
                                "attribute": "wealth",
                                "change_value": 15,
                            }
                        ],
                    }
                ],
                "max_participants": 3,
            },
            "rival_village_challenge": {
                "type": "competition",
                "importance": 9,
                "impact": 5,
                "effects": [
                    {
                        "type": "attribute_change",
                        "targets": ["participants"],
                        "attribute": "competitive_spirit",
                        "change_value": 20,
                    },
                    {
                        "type": "attribute_change",
                        "targets": ["location"],
                        "attribute": "prestige",
                        "change_value": 15,
                    },
                ],
                "preconditions": [
                    {
                        "type": "attribute_check",
                        "target": "participants",
                        "attribute": "skill_level",
                        "operator": ">=",
                        "threshold": 50,
                    }
                ],
                "cascading_events": [
                    {
                        "name": "victory_celebration",
                        "type": "social",
                        "delay": 6,
                        "effects": [
                            {
                                "type": "attribute_change",
                                "targets": ["participants"],
                                "attribute": "confidence",
                                "change_value": 25,
                            }
                        ],
                    },
                    {
                        "name": "improved_relations",
                        "type": "diplomatic",
                        "delay": 72,
                        "effects": [
                            {
                                "type": "attribute_change",
                                "targets": ["location"],
                                "attribute": "diplomatic_standing",
                                "change_value": 20,
                            }
                        ],
                    }
                ],
                "max_participants": 15,
            },
            "ancient_discovery": {
                "type": "mystery",
                "importance": 10,
                "impact": 8,
                "effects": [
                    {
                        "type": "attribute_change",
                        "targets": ["participants"],
                        "attribute": "knowledge",
                        "change_value": 30,
                    },
                    {
                        "type": "attribute_change",
                        "targets": ["location"],
                        "attribute": "historical_significance",
                        "change_value": 50,
                    },
                ],
                "cascading_events": [
                    {
                        "name": "research_expedition",
                        "type": "quest",
                        "delay": 48,
                        "effects": [
                            {
                                "type": "attribute_change",
                                "targets": ["participants"],
                                "attribute": "expertise",
                                "change_value": 20,
                            }
                        ],
                    },
                    {
                        "name": "scholarly_visitors",
                        "type": "social",
                        "delay": 168,  # 1 week
                        "effects": [
                            {
                                "type": "attribute_change",
                                "targets": ["location"],
                                "attribute": "intellectual_activity",
                                "change_value": 25,
                            }
                        ],
                    }
                ],
                "max_participants": 8,
                "required_items": ["research_tools", "expertise"],
            },
            "seasonal_illness": {
                "type": "crisis",
                "importance": 8,
                "impact": -6,
                "effects": [
                    {
                        "type": "attribute_change",
                        "targets": ["participants"],
                        "attribute": "health",
                        "change_value": -15,
                    },
                    {
                        "type": "attribute_change",
                        "targets": ["location"],
                        "attribute": "medical_demand",
                        "change_value": 30,
                    },
                ],
                "cascading_events": [
                    {
                        "name": "community_care",
                        "type": "social",
                        "delay": 12,
                        "effects": [
                            {
                                "type": "relationship_change",
                                "targets": ["participants"],
                                "attribute": "mutual_support",
                                "change_value": 20,
                            }
                        ],
                    },
                    {
                        "name": "health_recovery",
                        "type": "healing",
                        "delay": 72,
                        "effects": [
                            {
                                "type": "attribute_change",
                                "targets": ["participants"],
                                "attribute": "health",
                                "change_value": 20,
                            }
                        ],
                    }
                ],
                "max_participants": 50,
            },
            "master_craftsman_visit": {
                "type": "educational",
                "importance": 7,
                "impact": 5,
                "effects": [
                    {
                        "type": "attribute_change",
                        "targets": ["participants"],
                        "attribute": "skill_improvement",
                        "change_value": 25,
                    },
                    {
                        "type": "attribute_change",
                        "targets": ["location"],
                        "attribute": "crafting_knowledge",
                        "change_value": 20,
                    },
                ],
                "cascading_events": [
                    {
                        "name": "advanced_workshop",
                        "type": "educational",
                        "delay": 24,
                        "effects": [
                            {
                                "type": "attribute_change",
                                "targets": ["participants"],
                                "attribute": "expertise",
                                "change_value": 15,
                            }
                        ],
                    },
                    {
                        "name": "apprenticeship_opportunity",
                        "type": "career",
                        "delay": 48,
                        "effects": [
                            {
                                "type": "attribute_change",
                                "targets": ["participants"],
                                "attribute": "career_prospects",
                                "change_value": 30,
                            }
                        ],
                    }
                ],
                "max_participants": 10,
                "required_items": ["workshop_space", "tools"],
            },
        }

    def create_event_from_template(
        self, template_name: str, event_name: str, date: datetime, **overrides
    ) -> Optional["Event"]:
        """Create an event from a predefined template with optional overrides."""
        templates = self.get_event_templates()

        if template_name not in templates:
            logging.error(f"Template '{template_name}' not found")
            return None

        template = templates[template_name].copy()

        # Apply any overrides
        template.update(overrides)

        return Event(
            name=event_name,
            date=date,
            event_type=template.get("type", "general"),
            importance=template.get("importance", 5),
            impact=template.get("impact", 3),
            required_items=template.get("required_items", []),
            location=template.get("location"),
            recurrence_pattern=template.get("recurrence_pattern"),
            effects=template.get("effects", []),
            preconditions=template.get("preconditions", []),
            cascading_events=template.get("cascading_events", []),
            max_participants=template.get("max_participants"),
        )

    # Integration and Utility Methods
    def schedule_recurring_events(self, time_span_days: int = 365):
        """Schedule recurring events for the specified time span."""
        current_time = datetime.now()
        end_time = current_time + timedelta(days=time_span_days)

        scheduled_count = 0

        for event in self._iter_events():
            if event.is_recurring():
                next_occurrence = event.get_next_occurrence(current_time)

                while next_occurrence and next_occurrence <= end_time:
                    # Create new instance for this occurrence
                    occurrence_event = Event(
                        name=f"{event.name}_{next_occurrence.strftime('%Y%m%d')}",
                        date=next_occurrence,
                        event_type=event.type,
                        importance=event.importance,
                        impact=event.impact,
                        required_items=event.required_items.copy(),
                        location=event.location,
                        effects=event.effects.copy(),
                        preconditions=event.preconditions.copy(),
                        cascading_events=event.cascading_events.copy(),
                        max_participants=event.max_participants,
                    )

                    self.add_event(occurrence_event)
                    scheduled_count += 1

                    # Get next occurrence
                    next_occurrence = event.get_next_occurrence(next_occurrence)

        logging.info(f"Scheduled {scheduled_count} recurring event occurrences")
        return scheduled_count

    def get_events_by_type(self, event_type: str) -> List["Event"]:
        """Get all events of a specific type."""
        return [event for event in self._iter_events() if event.type == event_type]

    def get_events_by_location(self, location) -> List["Event"]:
        """Get all events at a specific location."""
        return [event for event in self._iter_events() if event.location == location]

    def get_events_in_timeframe(
        self, start_time: datetime, end_time: datetime
    ) -> List["Event"]:
        """Get all events within a specific timeframe."""
        events_in_timeframe = []

        for event in self._iter_events():
            event_date = (
                datetime.strptime(event.date, "%Y-%m-%d")
                if isinstance(event.date, str)
                else event.date
            )

            if start_time <= event_date <= end_time:
                events_in_timeframe.append(event)

            # Check recurring events
            elif event.is_recurring():
                next_occurrence = event.get_next_occurrence(start_time)
                while next_occurrence and next_occurrence <= end_time:
                    events_in_timeframe.append(event)
                    break  # Only add once per recurring event

        return events_in_timeframe

    def get_event_statistics(self) -> Dict[str, Any]:
        """Get statistics about events in the handler."""
        stats = {
            "total_events": len(self.events),
            "active_events": len(self.active_events),
            "processed_events": len(self.processed_events),
            "recurring_events": len([e for e in self._iter_events() if e.is_recurring()]),
            "events_by_type": {},
            "events_by_importance": {},
            "average_importance": 0,
            "scheduled_cascading": len(self.cascading_event_queue),
        }

        # Count by type
        event_objects = self._iter_events()
        for event in event_objects:
            stats["events_by_type"][event.type] = (
                stats["events_by_type"].get(event.type, 0) + 1
            )
            stats["events_by_importance"][event.importance] = (
                stats["events_by_importance"].get(event.importance, 0) + 1
            )

        # Calculate average importance
        if event_objects:
            stats["average_importance"] = sum(e.importance for e in event_objects) / len(
                event_objects
            )

        return stats

    def cleanup_old_events(self, days_old: int = 30):
        """Remove old processed events to keep memory usage manageable."""
        cutoff_date = datetime.now() - timedelta(days=days_old)

        initial_count = len(self.processed_events)
        self.processed_events = [
            event
            for event in self.processed_events
            if event.last_triggered and event.last_triggered > cutoff_date
        ]

        removed_count = initial_count - len(self.processed_events)
        logging.info(f"Cleaned up {removed_count} old processed events")
        return removed_count

    def initialize_world_events(self, characters=None, locations=None):
        """Initialize a variety of world events for emergent storytelling."""
        try:
            current_time = datetime.now()
            
            # Create initial recurring events
            self._create_recurring_world_events(current_time)
            
            # Create character-specific events if characters provided
            if characters:
                self._create_character_driven_events(characters, current_time)
                
            # Create location-specific events if locations provided
            if locations:
                self._create_location_driven_events(locations, current_time)
                
            # Create some mystery/discovery events for emergent stories
            self._create_mystery_events(current_time)
            
            # Trigger lazy creation of recurring events
            self._lazy_create_recurring_events(current_time)
            logging.info(f"Initialized {len(self.events)} world events for emergent storytelling")
            
        except Exception as e:
            logging.error(f"Error initializing world events: {e}")

    def _create_recurring_world_events(self, current_time):
        """Schedule recurring events for lazy creation."""
        self.recurring_event_templates = [
            {
                "template_id": "merchant_arrival",
                "name": "Weekly Market Day",
                "timing_offset": random.randint(1, 7),
                "recurrence_pattern": {"type": "weekly", "interval": 1},
            },
            {
                "template_id": "community_project",
                "name": "Village Improvement Project",
                "timing_offset": random.randint(10, 30),
                "recurrence_pattern": {"type": "monthly", "interval": 1},
            },
            {
                "template_id": "village_festival",
                "name": "Seasonal Celebration",
                "timing_offset": random.randint(30, 90),
                "recurrence_pattern": {"type": "yearly", "interval": 1},
            },
        ]
        logging.info("Recurring event templates scheduled for lazy creation.")
    
    def _lazy_create_recurring_events(self, current_time):
        """Create recurring events lazily based on templates."""
        if not hasattr(self, 'recurring_event_templates'):
            return
            
        for template in self.recurring_event_templates:
            event = self.create_event_from_template(
                template["template_id"],
                template["name"],
                current_time + timedelta(days=template["timing_offset"]),
                recurrence_pattern=template["recurrence_pattern"],
            )
            if event:
                self.add_event(event)
        logging.info("Lazy creation of recurring events completed.")
    def _create_character_driven_events(self, characters, current_time):
        """Create events based on character interactions and stories."""
        if not characters or len(characters) < 2:
            return
            
        # Create potential relationship events
        for i, char1 in enumerate(characters):
            for char2 in characters[i+1:]:
                if random.random() < 0.1:  # 10% chance for relationship event
                    event_time = current_time + timedelta(days=random.randint(1, 14))
                    
                    # Choose random social event type
                    event_types = ["mysterious_stranger", "lost_traveler", "master_craftsman_visit"]
                    event_template = random.choice(event_types)
                    
                    relationship_event = self.create_event_from_template(
                        event_template,
                        f"Encounter between {char1.name if hasattr(char1, 'name') else 'Character'} and {char2.name if hasattr(char2, 'name') else 'Character'}",
                        event_time,
                        participants=[char1, char2]
                    )
                    if relationship_event:
                        self.add_event(relationship_event)

    def _create_location_driven_events(self, locations, current_time):
        """Create events based on locations and their characteristics."""
        for location in locations:
            if random.random() < 0.2:  # 20% chance for location event
                event_time = current_time + timedelta(days=random.randint(1, 21))
                
                # Choose appropriate event based on location type
                location_type = getattr(location, 'type', 'generic')
                
                if location_type in ['market', 'commercial']:
                    event = self.create_event_from_template(
                        "merchant_arrival",
                        f"Trade Activity at {location.name if hasattr(location, 'name') else 'Location'}",
                        event_time,
                        location=location
                    )
                elif location_type in ['civic', 'community']:
                    event = self.create_event_from_template(
                        "community_project",
                        f"Community Gathering at {location.name if hasattr(location, 'name') else 'Location'}",
                        event_time,
                        location=location
                    )
                else:
                    event = self.create_event_from_template(
                        "ancient_discovery",
                        f"Discovery at {location.name if hasattr(location, 'name') else 'Location'}",
                        event_time,
                        location=location
                    )
                    
                if event:
                    self.add_event(event)

    def _create_mystery_events(self, current_time):
        """Create mystery and discovery events for emergent storytelling."""
        # Ancient discovery event
        discovery_time = current_time + timedelta(days=random.randint(5, 30))
        discovery_event = self.create_event_from_template(
            "ancient_discovery",
            "Ancient Ruins Discovered",
            discovery_time
        )
        if discovery_event:
            self.add_event(discovery_event)
            
        # Mysterious stranger event
        stranger_time = current_time + timedelta(days=random.randint(3, 14))
        stranger_event = self.create_event_from_template(
            "mysterious_stranger",
            "Mysterious Traveler Arrives",
            stranger_time
        )
        if stranger_event:
            self.add_event(stranger_event)
            
        # Rival village challenge
        challenge_time = current_time + timedelta(days=random.randint(21, 60))
        challenge_event = self.create_event_from_template(
            "rival_village_challenge",
            "Challenge from Neighboring Village",
            challenge_time
        )
        if challenge_event:
            self.add_event(challenge_event)

    def generate_dynamic_events(self, world_state, characters=None):
        """Generate events dynamically based on current world state."""
        try:
            current_time = datetime.now()
            generated_events = []
            
            # Analyze world state to determine appropriate events
            if isinstance(world_state, dict):
                # Economic events based on wealth levels
                avg_wealth = world_state.get('average_wealth', 50)
                if avg_wealth < 30:
                    # Economic crisis - create aid events
                    aid_event = self.create_event_from_template(
                        "merchant_arrival",
                        "Emergency Trade Caravan",
                        current_time + timedelta(hours=random.randint(6, 24)),
                        importance=8,
                        impact=5
                    )
                    if aid_event:
                        generated_events.append(aid_event)
                        
                elif avg_wealth > 80:
                    # Prosperity - create celebration events
                    prosperity_event = self.create_event_from_template(
                        "village_festival",
                        "Prosperity Celebration",
                        current_time + timedelta(days=random.randint(1, 7)),
                        importance=7,
                        impact=4
                    )
                    if prosperity_event:
                        generated_events.append(prosperity_event)
                
                # Social events based on relationship levels
                avg_relationships = world_state.get('average_relationships', 50)
                if avg_relationships < 30:
                    # Social tensions - create community building events
                    unity_event = self.create_event_from_template(
                        "community_project",
                        "Community Unity Project",
                        current_time + timedelta(days=random.randint(1, 5)),
                        importance=8,
                        impact=6
                    )
                    if unity_event:
                        generated_events.append(unity_event)
                        
                # Health events based on overall health
                avg_health = world_state.get('average_health', 75)
                if avg_health < 50:
                    # Health crisis
                    health_event = self.create_event_from_template(
                        "seasonal_illness",
                        "Village Health Crisis",
                        current_time + timedelta(hours=random.randint(1, 12)),
                        importance=9,
                        impact=-5
                    )
                    if health_event:
                        generated_events.append(health_event)
            
            # Add generated events to the handler
            for event in generated_events:
                self.add_event(event)
                
            if generated_events:
                logging.info(f"Generated {len(generated_events)} dynamic events based on world state")
                
            return generated_events
            
        except Exception as e:
            logging.error(f"Error generating dynamic events: {e}")
            return []

    def get_story_summary(self):
        """Get a summary of recent events for story generation."""
        try:
            recent_events = [e for e in self.processed_events if e.last_triggered and 
                           (datetime.now() - e.last_triggered).days <= 7]
            
            story_elements = {
                "major_events": [],
                "character_interactions": [],
                "world_changes": [],
                "ongoing_mysteries": []
            }
            
            for event in recent_events:
                if event.importance >= 8:
                    story_elements["major_events"].append(event.name)
                    
                if event.participants:
                    story_elements["character_interactions"].append({
                        "event": event.name,
                        "participants": [p.name if hasattr(p, 'name') else str(p) for p in event.participants]
                    })
                    
                if hasattr(event, 'effects') and event.effects:
                    for effect in event.effects:
                        if effect.get('targets') == ['location']:
                            story_elements["world_changes"].append({
                                "event": event.name,
                                "change": f"{effect.get('attribute', 'unknown')} changed by {effect.get('change_value', 0)}"
                            })
                            
                if "mystery" in event.type or "ancient" in event.name.lower():
                    story_elements["ongoing_mysteries"].append(event.name)
            
            return story_elements
            
        except Exception as e:
            logging.error(f"Error generating story summary: {e}")
            return {"error": str(e)}
