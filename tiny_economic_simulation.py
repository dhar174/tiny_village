"""Connect the live clock and actors to existing inventory and shift transactions."""
from copy import copy
from decimal import Decimal
from fractions import Fraction
from math import floor, isfinite
from uuid import UUID, uuid4

from actions import Action, owned_eat_actions, resolve_registered_actor
from runtime_recovery import WorldIntegrityError, note_attempt_failure
from tiny_items import FoodItem, ItemInventory, ItemObject
from tiny_jobs import JobManager


WORK_INTERVAL = 8  # Logical simulation seconds, not wall time or job experience hours.
MEAL_INTERVAL = 1
AUTO_MEAL_HUNGER = 70  # Native needs scale.


def credit_cents(value):
    """Convert a native balance/price without rounding away any credits."""
    if type(value) not in (int, float) or not 0 <= value < float('inf'):
        raise ValueError('Credits must be finite and nonnegative')
    numerator, denominator = Decimal(str(value)).as_integer_ratio()
    cents, remainder = divmod(numerator * 100, denominator)
    if remainder:
        raise ValueError('Credits must use whole cents')
    return cents


def credits(cents):
    value = cents / 100
    if credit_cents(value) != cents:
        raise ValueError('Credit amount cannot be represented exactly in the graph')
    return value


def _exact_stock_delta(value, change):
    value = ItemInventory._checked_quantity(value)
    after = ItemInventory._checked_quantity(value + change)
    return Fraction(str(after)) - Fraction(str(value)) == change


class EconomicSimulation:
    """No balances or stock here. The graph and native inventories own both."""

    def __init__(self, graph_manager):
        self.graph_manager = graph_manager
        self.jobs = JobManager()
        self.elapsed = 0.

    def advance(self, elapsed):
        if not isfinite(elapsed) or elapsed < self.elapsed:
            raise WorldIntegrityError('Economic clock moved backward or is not finite')
        self.elapsed = elapsed

    @property
    def work_slot(self):
        return floor((self.elapsed + 1e-9) / WORK_INTERVAL)

    @property
    def meal_slot(self):
        return floor((self.elapsed + 1e-9) / MEAL_INTERVAL)

    def _actor_state(self, identifier):
        graph = self.graph_manager
        if getattr(graph, 'economic_simulation', None) is not self:
            raise WorldIntegrityError('The economy is not bound to the authoritative graph')
        actor = resolve_registered_actor(graph, identifier)
        if getattr(actor, 'graph_manager', None) is not graph:
            raise WorldIntegrityError('Economic actor lost its authoritative graph binding')
        return actor, graph.G.nodes[graph.resolve_node(actor, 'character')]

    def work(self, identifier, **shift):
        actor, _ = self._actor_state(identifier)
        return self.jobs.perform_job(actor, **shift)

    def due_meal(self, identifier):
        _, state = self._actor_state(identifier)
        if state['hunger_level'] < AUTO_MEAL_HUNGER or state.get('last_meal_slot', -1) >= self.meal_slot:
            return None
        actions = owned_eat_actions(state.get('inventory'), self.graph_manager)
        return actions[0] if actions else None

    def item_availability(self):
        """Read usable item stock by name without caching a second balance."""
        totals = {}
        for actor in self.graph_manager.characters.values():
            _, state = self._actor_state(actor)
            inventory = state.get('inventory')
            if isinstance(inventory, ItemInventory):
                for item in inventory.get_all_items():
                    if item.usability:
                        name = item.get_name()
                        totals[name] = totals.get(name, 0) + item.get_quantity()
        return totals

    def trade_item(self, seller_id, buyer_id, item_key, *, quantity=1, unit_price=None, food_only=False):
        """Commit a new explicit trade, or restore both original stocks and balances."""
        graph = self.graph_manager
        try:
            seller, seller_state = self._actor_state(seller_id)
            buyer, buyer_state = self._actor_state(buyer_id)
            if seller is buyer or type(quantity) is not int or quantity <= 0:
                return False
            source, destination = seller_state.get('inventory'), buyer_state.get('inventory')
            if (not isinstance(source, ItemInventory) or not isinstance(destination, ItemInventory)
                    or source is destination):
                return False
            source_ids = {item.uuid for item in source.get_all_items()}
            if any(item.uuid in source_ids for item in destination.get_all_items()):
                return False
            items = source.get_food_items() if food_only else source.get_all_items()
            item_class = FoodItem if food_only else ItemObject
            matches = [item for item in items if isinstance(item, item_class) and (
                isinstance(item_key, UUID) and item.uuid == item_key
                or isinstance(item_key, str) and item.get_name().casefold() == item_key.strip().casefold())]
            if len(matches) != 1:
                return False
            item = matches[0]
            if (not item.usability or ItemInventory._checked_quantity(item.get_quantity()) < quantity
                    or item.uuid in (seller_state.get('equipped_tool_id'), seller_state.get('worn_clothing_id'))
                    or not _exact_stock_delta(item.get_quantity(), -quantity)):
                return False
            category = ItemInventory._category(item.item_type) or 'misc'
            bucket = getattr(destination, ItemInventory._CATEGORY_FIELDS[category])
            signature = ItemInventory._stack_signature(item)
            matching = next((stock for stock in bucket if ItemInventory._stack_signature(stock) == signature), None)
            if matching is not None and not _exact_stock_delta(matching.get_quantity(), quantity):
                return False
            cost = credit_cents(item.get_value() if unit_price is None else unit_price) * quantity
            seller_balance = credit_cents(seller_state['wealth_money'])
            buyer_balance = credit_cents(buyer_state['wealth_money'])
            if cost <= 0 or buyer_balance < cost:
                return False

            # Native stacks carry their type, nutrition and affordances. A
            # split is a new identity and must not share a mutable action list.
            transferred = copy(item)
            transferred.possible_interactions = list(item.possible_interactions)
            transferred.set_id(uuid4())
            transferred.set_quantity(quantity)

            def settlement(inventory, balance):
                return Action('Transfer Stock and Credits', [], [
                    {'targets': ['initiator'], 'attribute': 'inventory', 'change_value': inventory},
                    {'targets': ['initiator'], 'attribute': 'wealth_money', 'change_value': f'set:{credits(balance)}'},
                ], graph_manager=graph)

            batch = ((seller, settlement(source, seller_balance + cost)),
                     (buyer, settlement(destination, buyer_balance - cost)))
            with source._item_action_change(((item, quantity),), None):
                with destination._item_action_change((), transferred):
                    if not Action.execute_atomic_actor_batch(batch, graph):
                        raise ValueError('Trade actor writes did not settle')
        except WorldIntegrityError:
            raise
        except Exception as error:
            note_attempt_failure(error)
            return False
        return True
