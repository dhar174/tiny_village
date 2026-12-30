"""Runtime failure signals and a value-only recovery journal."""

from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from math import isclose


class WorldIntegrityError(RuntimeError):
    """A world write or binding can no longer be verified safely."""

    def __init__(self, reason, *, restoration_error=None):
        super().__init__(reason)
        self.restoration_error = restoration_error
        self.event_name = None
        self.event_id = None
        self.settled_events = ()


_attempt_failure = ContextVar("runtime_attempt_failure", default=None)


@contextmanager
def capture_attempt_failure():
    """Keep the original cause of a native boolean failure at its caller."""
    captured = []
    token = _attempt_failure.set(captured)
    try:
        yield captured
    finally:
        _attempt_failure.reset(token)


def note_attempt_failure(error):
    captured = _attempt_failure.get()
    if captured is not None and not captured:
        captured.append(error)


def observation_conflict(observations, *, required=()):
    """Compare authoritative mirrors, not actual state against a prediction."""
    def equal(left, right):
        if type(left) in (int, float) and type(right) in (int, float):
            return isclose(left, right, rel_tol=1e-9, abs_tol=1e-9)
        return type(left) is type(right) and left == right

    for field, stores in observations.items():
        graph = stores['graph']['after']
        actor = stores['object']['after']
        if graph['status'] != 'present' or actor['status'] != 'present':
            both_missing = graph['status'] == actor['status'] == 'missing'
            previously_present = any(stores[key]['before']['status'] == 'present'
                                     for key in ('graph', 'object'))
            if field in required and (not both_missing or previously_present):
                return f'Cannot verify the authoritative stores for {field}'
            if (graph['status'] == 'present' and actor['status'] == 'missing'
                    or actor['status'] == 'present' and graph['status'] == 'missing'):
                return f'Graph and Character disagree about the presence of {field}'
            continue
        if not equal(graph['value'], actor['value']):
            return f'Graph and Character disagree on {field}'
        for alias, states in stores['graph_aliases'].items():
            value = states['after']
            if value['status'] != 'present' or not equal(graph['value'], value['value']):
                return f'Graph alias {alias} disagrees with {field}'
    return None


def diagnostic_cause(error):
    """Capture bounded causal details without retaining traceback frames."""
    chain = []
    pending, seen = deque([error]), set()
    while pending and len(chain) < 4:
        error = pending.popleft()
        if error is None or id(error) in seen:
            continue
        seen.add(id(error))
        try:
            detail = str(error)[:512]
        except Exception:
            detail = 'Exception detail unavailable'
        chain.append({'type': type(error).__name__, 'detail': detail})
        pending.extend((error.__cause__, getattr(error, 'restoration_error', None)))
    return tuple(chain)


class RecoveryJournal:
    def __init__(self):
        self.history = deque(maxlen=100)
        self.fatal = None
        self.render_incident = None
        self.actor_incident = None
        self.sequence = 0

    def record(self, phase, scope, reason, time, *, cause=None, actor_id=None,
               attempt_id=None, event_id=None, event_name=None, settled_events=(),
               disposition='isolated', incident_id=None, retry=0):
        if incident_id is None:
            self.sequence += 1
            incident_id = f'R{self.sequence:06d}'
        record = {
            'incident_id': incident_id, 'phase': phase, 'scope': scope,
            'reason': reason, 'time': time, 'actor_id': actor_id, 'attempt_id': attempt_id,
            'event_id': event_id, 'event_name': event_name, 'settled_events': tuple(settled_events),
            'cause': diagnostic_cause(cause), 'disposition': disposition, 'retry': retry,
        }
        self.history.append(record)
        if scope == 'world' and self.fatal is None:
            self.fatal = record
        if scope == 'actor' and phase in ('action', 'planning'):
            self.actor_incident = record
        return record
