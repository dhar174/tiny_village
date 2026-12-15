"""Personal badges awarded from settled, graph-backed villager state."""

BADGES = (
    ('first_work', 'First Work'),
    ('diligent_worker', 'Diligent Worker'),
    ('social_butterfly', 'Social Butterfly'),
    ('hard_worker', 'Hard Worker'),
    ('wealthy', 'Wealthy'),
)
BADGE_IDS = frozenset(identifier for identifier, _ in BADGES)


def validate_badge_ids(value):
    """Read an optional saved list without accepting duplicates or unknown IDs."""
    if (not isinstance(value, list) or any(type(item) is not str or item not in BADGE_IDS for item in value)
            or len(value) != len(set(value))):
        raise ValueError('expected an array of unique known achievement IDs')
    return set(value)


def validate_shift_count(value):
    if type(value) is not int or value < 0:
        raise ValueError('expected a non-negative integer work shift count')
    return value


def saved_badge_ids(character):
    """Serialize known badges while retaining any unrelated live achievements."""
    return sorted(BADGE_IDS.intersection(getattr(character, 'achievements', ())))


def award_settled_badges(character, graph_manager, *, settled_shift=False):
    """Evaluate only after an action succeeds and its other effects have settled."""
    state = graph_manager.get_character_state(character)
    shifts = validate_shift_count(state.get('work_shifts_completed', 0))
    eligible = {
        identifier for identifier, condition in (
            ('first_work', settled_shift and shifts >= 1),
            ('diligent_worker', settled_shift and shifts >= 10),
            ('social_butterfly', state.get('social_wellbeing', 0) > 80),
            ('hard_worker', state.get('job_performance', 0) > 90),
            ('wealthy', state.get('wealth_money', 0) > 500),
        ) if condition
    }
    character.achievements = set(getattr(character, 'achievements', ())) | eligible
