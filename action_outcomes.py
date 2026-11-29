"""Value-only context for live action attempts."""

from dataclasses import dataclass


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
