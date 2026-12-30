"""Connect the live clock and actors to existing inventory and shift transactions."""
from copy import copy
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from math import floor, isfinite
from uuid import UUID, uuid4

from actions import (Action, BuyFoodAction, DropItemAction, State, TradeAction, WorkAction,
                     owned_eat_actions, resolve_registered_actor)
from runtime_recovery import WorldIntegrityError, note_attempt_failure
from tiny_items import FoodItem, ItemInventory, ItemObject
from tiny_jobs import JobManager


WORK_INTERVAL = 8  # Logical simulation seconds, not wall time or job experience hours.
MEAL_INTERVAL = 1
AUTO_MEAL_HUNGER = 70  # Native needs scale.
VILLAGE_START = datetime(2023, 1, 1, 8)
VILLAGE_PLAN_SOURCE = 'scenario:village-economy-v1'


@dataclass(frozen=True)
class VillageEconomyTerms:
    """Opt-in workplace and counterparty terms for the bounded village episode."""

    employer_id: UUID
    market_id: UUID
    workshop: tuple[int, int]
    market: tuple[int, int]
    wage: int = 10
    meal_price: int = 5
    work_energy_minimum: int = 30
    meal_energy_gain: int = 10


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


def _split_stack(item, quantity):
    transferred = copy(item)
    transferred.possible_interactions = list(item.possible_interactions)
    transferred.ownership_history = list(item.ownership_history)
    transferred.set_id(uuid4())
    transferred.set_quantity(quantity)
    return transferred


@dataclass(frozen=True)
class _TradeQuote:
    seller: object
    buyer: object
    source: ItemInventory
    destination: ItemInventory
    item: ItemObject
    unit_price: float
    seller_after: float
    buyer_after: float
    purchase_slot: int | None


@dataclass(frozen=True)
class EconomicView:
    """One read of owned stock and bound choices for a registered actor."""
    state: dict
    counts_by_type: dict
    items: tuple
    offers: tuple

    def inventory_context(self):
        return {'counts_by_type': self.counts_by_type,
                'total_units': sum(self.counts_by_type.values()),
                'owned_food_units': self.counts_by_type.get('food', 0),
                'items': list(self.items),
                'choices': [{'choice_id': action.choice_id, 'kind': action.choice_kind,
                             'label': action.choice_label} for action in self.offers]}


class EconomicSimulation:
    """No balances or stock here. The graph and native inventories own both."""

    def __init__(self, graph_manager):
        self.graph_manager = graph_manager
        self.jobs = JobManager()
        self.elapsed = 0.
        self.village_terms = None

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
        if self.village_terms is not None:
            return None  # The episode chooses meals through its one-action turn.
        _, state = self._actor_state(identifier)
        if state['hunger_level'] < AUTO_MEAL_HUNGER or state.get('last_meal_slot', -1) >= self.meal_slot:
            return None
        actions = owned_eat_actions(state.get('inventory'), self.graph_manager, actor=identifier)
        return actions[0] if actions else None

    def item_availability(self):
        """Read usable item stock by name without caching a second balance."""
        totals = {}
        for actor in self.graph_manager.characters.values():
            _, state = self._actor_state(actor)
            inventory = state.get('inventory')
            if isinstance(inventory, ItemInventory):
                items = inventory.get_all_items()
                shared, disputed = self._inventory_disputes(actor, inventory, items)
                if shared:
                    continue
                for item in items:
                    if item.usability and item.uuid not in disputed:
                        name = item.get_name()
                        totals[name] = totals.get(name, 0) + item.get_quantity()
        return totals

    @staticmethod
    def _movable(item, state, quantity):
        return (type(quantity) is int and quantity > 0 and item.usability
                and ItemInventory._checked_quantity(item.get_quantity()) >= quantity
                and item.uuid not in (state.get('equipped_tool_id'), state.get('worn_clothing_id'))
                and ItemInventory.exact_stock_delta(item.get_quantity(), -quantity))

    def _quote_trade(self, seller_id, buyer_id, item_key, quantity=1, unit_price=None,
                     food_only=False, require_list_price=False, purchase_slot=None):
        """Share validation between a read-only offer and the actual transfer."""
        seller, seller_state = self._actor_state(seller_id)
        buyer, buyer_state = self._actor_state(buyer_id)
        if seller is buyer or type(quantity) is not int or quantity <= 0:
            return None
        if self.village_terms is not None:
            terms = self.village_terms
            if purchase_slot is None:
                purchase_slot = self.meal_slot
            if (seller.uuid != terms.market_id or buyer.uuid == terms.employer_id or quantity != 1
                    or seller_state.get('coordinates_location') != terms.market
                    or buyer_state.get('coordinates_location') != terms.market
                    or type(purchase_slot) is not int or purchase_slot != self.meal_slot
                    or buyer_state.get('last_village_purchase_slot', -1) >= purchase_slot):
                return None
            if unit_price is not None and credit_cents(unit_price) != credit_cents(terms.meal_price):
                return None
            unit_price, food_only, require_list_price = terms.meal_price, True, True
        elif purchase_slot is not None:
            return None  # An episode-bound choice cannot be replayed in the default market.
        source, destination = seller_state.get('inventory'), buyer_state.get('inventory')
        if (not isinstance(source, ItemInventory) or not isinstance(destination, ItemInventory)
                or source is destination):
            return None
        source_items = source.get_all_items()
        if not self.inventory_is_exclusive(seller, source) or not self.inventory_is_exclusive(buyer, destination):
            return None
        items = source.get_food_items() if food_only else source_items
        item_class = FoodItem if food_only else ItemObject
        matches = [item for item in items if isinstance(item, item_class) and (
            isinstance(item_key, UUID) and item.uuid == item_key
            or isinstance(item_key, str) and item.get_name().casefold() == item_key.strip().casefold())]
        if len(matches) != 1 or not self._movable(matches[0], seller_state, quantity):
            return None
        item = matches[0]
        category = ItemInventory._category(item.item_type) or 'misc'
        bucket = getattr(destination, ItemInventory._CATEGORY_FIELDS[category])
        signature = ItemInventory._stack_signature(item)
        matching = next((stock for stock in bucket if ItemInventory._stack_signature(stock) == signature), None)
        if matching is not None and not ItemInventory.exact_stock_delta(matching.get_quantity(), quantity):
            return None
        price = credit_cents(item.get_value() if unit_price is None else unit_price)
        if require_list_price and price != credit_cents(item.get_value()):
            return None
        cost = price * quantity
        seller_balance = credit_cents(seller_state['wealth_money'])
        buyer_balance = credit_cents(buyer_state['wealth_money'])
        if cost <= 0 or buyer_balance < cost:
            return None
        return _TradeQuote(seller, buyer, source, destination, item, credits(price),
                           credits(seller_balance + cost), credits(buyer_balance - cost), purchase_slot)

    def trade_item(self, seller_id, buyer_id, item_key, *, quantity=1, unit_price=None, food_only=False,
                   require_list_price=False, purchase_slot=None):
        """Commit a new explicit trade, or restore both original stocks and balances."""
        graph = self.graph_manager
        try:
            quote = self._quote_trade(seller_id, buyer_id, item_key, quantity, unit_price,
                                      food_only, require_list_price, purchase_slot)
            if quote is None:
                return False
            transferred = _split_stack(quote.item, quantity)

            def settlement(inventory, balance, slot=None):
                effects = [
                    {'targets': ['initiator'], 'attribute': 'inventory', 'change_value': inventory},
                    {'targets': ['initiator'], 'attribute': 'wealth_money', 'change_value': f'set:{balance}'},
                ]
                if slot is not None:
                    effects.append({'targets': ['initiator'], 'attribute': 'last_village_purchase_slot',
                                    'change_value': f'set:{slot}'})
                return Action('Transfer Stock and Credits', [], effects, graph_manager=graph)

            batch = ((quote.seller, settlement(quote.source, quote.seller_after)),
                     (quote.buyer, settlement(quote.destination, quote.buyer_after, quote.purchase_slot)))
            with quote.source._item_action_change(((quote.item, quantity),), None):
                with quote.destination._item_action_change((), transferred):
                    if not Action.execute_atomic_actor_batch(batch, graph):
                        raise ValueError('Trade actor writes did not settle')
        except WorldIntegrityError:
            raise
        except Exception as error:
            note_attempt_failure(error)
            return False
        return True

    def _ground_placement(self, state):
        point = state.get('coordinates_location')
        if (not isinstance(point, (tuple, list)) or len(point) != 2
                or any(type(value) not in (int, float) or not isfinite(value) for value in point)):
            return None
        locations = [location for location in self.graph_manager.locations.values()
                     if location in self.graph_manager.G and location.contains_point(*point)]
        return (locations[0], tuple(point)) if len(locations) == 1 else None

    def inventory_is_exclusive(self, identifier, inventory):
        actor, state = self._actor_state(identifier)
        if not isinstance(inventory, ItemInventory) or state.get('inventory') is not inventory:
            return False
        shared, disputed = self._inventory_disputes(actor, inventory, inventory.get_all_items())
        return not shared and not disputed

    def _inventory_disputes(self, actor, inventory, items):
        """Find shared bags and stack IDs that cannot be reported or spent as owned stock."""
        graph = self.graph_manager
        ids, disputed = set(), set()
        for item in items:
            if item.uuid in ids:
                disputed.add(item.uuid)
            ids.add(item.uuid)
        for other in graph.characters.values():
            if other is actor:
                continue
            _, other_state = self._actor_state(other)
            theirs = other_state.get('inventory')
            if theirs is inventory:
                return True, ids
            if ids and isinstance(theirs, ItemInventory):
                disputed.update(item.uuid for item in theirs.get_all_items() if item.uuid in ids)
        # Mere object registration is not placement. The live location edge is.
        undisputed = ids - disputed
        if undisputed:
            for _, node, edge in graph.G.edges(data=True):
                if edge.get('type') == 'location_item' and edge.get('item_at_location'):
                    item_id = getattr(graph.get_node_entity(node), 'uuid', None)
                    if item_id in undisputed:
                        disputed.add(item_id)
        return False, disputed

    def drop_item(self, identifier, item_id, quantity, *, placement=None):
        """Move exact owned units into the authoritative graph or restore both sides."""
        from tiny_locations import Location

        graph = self.graph_manager
        try:
            actor, state = self._actor_state(identifier)
            inventory = state.get('inventory')
            destination = self._ground_placement(state)
            if (not isinstance(inventory, ItemInventory) or not isinstance(item_id, UUID)
                    or destination is None or placement is not None and destination != placement):
                return False
            items = [item for item in inventory.get_all_items() if item.uuid == item_id]
            if len(items) != 1 or not self._movable(items[0], state, quantity):
                return False
            item = items[0]
            if not self.inventory_is_exclusive(actor, inventory) or graph.world_state.has_node(item_id):
                return False
            location, point = destination
            dropped = _split_stack(item, quantity)
            dropped.coordinates_location = point
            dropped.location = Location(dropped.name, *point, 0, 0, dropped.action_system)
            position = {'targets': ['initiator'], 'attribute': 'inventory', 'change_value': inventory}
            transaction = Action('Drop Item', [], [position], graph_manager=graph)
            world = graph.world_state
            if dropped.uuid in graph.objects or world.has_node(dropped.uuid):
                raise WorldIntegrityError('New ground stack identity is already registered')
            with inventory._item_action_change(((item, quantity),), None):
                try:
                    graph.add_object_node(dropped, registry_key=dropped.uuid)
                    graph.add_location_item_edge(location, dropped, 1, 1)
                    if (graph.objects.get(dropped.uuid) is not dropped
                            or graph.G.nodes[dropped].get('coordinates_location') != point
                            or not graph.G[location][dropped]['location_item']['item_at_location']):
                        raise ValueError('Ground placement did not settle')
                    if not transaction.execute_atomic_for_actor(actor, graph):
                        raise ValueError('Drop actor inventory did not settle')
                except Exception as error:
                    try:
                        if dropped in graph.G:
                            graph.remove_object_node(dropped)
                        if (graph.world_state is not world or graph.G is not world.graph
                                or dropped in graph.G or dropped.uuid in graph.objects):
                            raise RuntimeError('Ground registration could not be restored')
                    except Exception as restore_error:
                        raise WorldIntegrityError('Drop could not restore its ground placement',
                                                  restoration_error=restore_error) from error
                    raise
        except WorldIntegrityError:
            raise
        except Exception as error:
            note_attempt_failure(error)
            return False
        return True

    def decision_view(self, identifier):
        actor, state = self._actor_state(identifier)
        graph = self.graph_manager
        inventory = state.get('inventory')
        counts, rows, offers = {}, [], {}

        def offer(action, kind, label, *parts):
            key = ':'.join(map(str, (kind, actor.uuid, *parts)))
            action.choice_id, action.choice_kind, action.choice_label = key, kind, label
            offers.setdefault(key, action)

        work = WorkAction.for_actor(actor, graph)
        if work is not None and self.jobs.can_settle_shift(actor, job=work.job_type, occurrence=work.occurrence):
            offer(work, 'work', work.name, work.occurrence, work.job_type)
        if isinstance(inventory, ItemInventory):
            placement = self._ground_placement(state)
            items = inventory.get_all_items()
            shared, disputed = self._inventory_disputes(actor, inventory, items)
            unique = not shared and not disputed
            for item in sorted(items, key=lambda stack: (stack.get_name(), str(stack.uuid))):
                if item.uuid in disputed:
                    continue
                try:
                    quantity = ItemInventory._checked_quantity(item.get_quantity())
                    if not quantity:
                        continue
                    category = ItemInventory._category(item.item_type) or 'misc'
                    rows.append({'stack_id': str(item.uuid), 'name': item.name,
                                 'category': category, 'quantity': quantity})
                    counts[category] = counts.get(category, 0) + quantity
                    if (unique and placement is not None
                            and self._movable(item, state, 1)
                            and not graph.world_state.has_node(item.uuid)):
                        offer(DropItemAction(item.uuid, actor.uuid, placement=placement, graph_manager=graph),
                              'drop_item', f'Drop 1 {item.name}', item.uuid, placement[0].uuid, *placement[1])
                except (TypeError, ValueError, OverflowError):
                    continue
            if unique and state.get('last_meal_slot', -1) < self.meal_slot:
                for eat in owned_eat_actions(inventory, graph):
                    if eat.preconditions_met(State(state)):
                        eat.offered_slot = self.meal_slot
                        offer(eat, 'eat_food', eat.name, eat.food_id, self.meal_slot)
            if unique:
                for seller in sorted(graph.characters.values(), key=lambda entity: str(entity.uuid)):
                    if seller is actor:
                        continue
                    _, seller_state = self._actor_state(seller)
                    stock = seller_state.get('inventory')
                    if not isinstance(stock, ItemInventory):
                        continue
                    for item in stock.get_all_items():
                        try:
                            quote = self._quote_trade(seller, actor, item.uuid)
                        except (KeyError, TypeError, ValueError, OverflowError):
                            continue
                        if quote is not None:
                            if self.village_terms is not None:
                                action = BuyFoodAction.for_village_offer(quote, graph)
                            else:
                                action = TradeAction(seller.uuid, item.uuid, actor.uuid, unit_price=quote.unit_price,
                                                     require_list_price=True, graph_manager=graph)
                            offer(action, 'buy_food' if isinstance(item, FoodItem) else 'trade_goods',
                                  f'Buy 1 {item.name} from {seller.name} for {quote.unit_price:g} credits',
                                  seller.uuid, item.uuid, credit_cents(quote.unit_price),
                                  *((quote.purchase_slot,) if quote.purchase_slot is not None else ()))
        return EconomicView(dict(state), counts, tuple(rows), tuple(offers[key] for key in sorted(offers)))
