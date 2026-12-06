from contextlib import contextmanager
from fractions import Fraction
from enum import unique
import importlib
import logging
import operator
from re import T
import uuid
from typing import List


# from actions import Action, ActionSystem
from tiny_locations import Location

from tiny_types import Action, ActionSystem, GraphManager


class Stock:
    def __init__(self, name, value, quantity, stock_description=None):
        self.name = name
        self.value = value
        self.quantity = quantity
        self.stock_description = stock_description
        self.uuid = uuid.uuid4()
        self.scarcity = None
        self.ownership_history = ["unowned"]

    def __repr__(self):
        return f"Stock({self.name}, {self.value}, {self.quantity})"

    def __eq__(self, other):
        if not isinstance(other, Stock):
            return False
        return (
            self.name == other.name
            and self.value == other.value
            and self.quantity == other.quantity
        )

    def __hash__(self):
        return hash(tuple([self.name, self.value, self.quantity]))

    def get_name(self):
        return self.name

    def set_name(self, name):
        self.name = name
        return self.name

    def get_value(self):
        return self.value

    def set_value(self, value):
        self.value = value
        return self.value

    def get_quantity(self):
        return self.quantity

    def set_quantity(self, quantity):
        self.quantity = quantity
        return self.quantity

    def increase_quantity(self, quantity):
        self.quantity += quantity
        return self.quantity

    def decrease_quantity(self, quantity):
        self.quantity -= quantity
        return self.quantity

    def increase_value(self, value):
        self.value += value
        return self.value

    def decrease_value(self, value):
        self.value -= value
        return self.value

    def to_dict(self):
        return {"name": self.name, "value": self.value, "quantity": self.quantity}


class InvestmentPortfolio:
    def __init__(self, stocks: List[Stock]):
        self.stocks = stocks

    def __repr__(self):
        return f"InvestmentPortfolio({self.stocks})"

    def __eq__(self, other):
        return self.stocks == other.stocks

    def __hash__(self):
        return hash(tuple(self.stocks))

    def get_stocks(self):
        return self.stocks

    def set_stocks(self, stocks):
        self.stocks = stocks
        return self.stocks

    def add_stock(self, stock):
        self.stocks.append(stock)
        return self.stocks

    def remove_stock(self, stock):
        self.stocks.remove(stock)
        return self.stocks

    def update_stock(self, stock):
        if stock in self.stocks:
            self.stocks.remove(stock)
            self.stocks.append(stock)
        return self.stocks

    def get_stock_by_name(self, name):
        for stock in self.stocks:
            if stock.name == name:
                return stock
        return None

    def sell_stock(self, stock):
        if stock in self.stocks:
            self.stocks.remove(stock)
            return stock
        return None

    def buy_stock(self, stock):
        self.stocks.append(stock)
        return self.stocks

    def get_portfolio_value(self):
        total_value = 0
        for stock in self.stocks:
            total_value += stock.value
        return total_value


class ItemObject:

    def __init__(
        self,
        name,
        description,
        value,
        weight,
        quantity,
        item_type="misc",
        item_subtype=None,
        status="new",
        possible_interactions: List[Action] = None,
        action_system: ActionSystem = None,
        coordinates_location=(0, 0),
    ):
        ActionSystem = importlib.import_module("actions").ActionSystem
        self.name = name
        self.description = description
        self.value = value
        self.weight = weight
        self.quantity = quantity
        self.uuid = uuid.uuid4()
        self.item_type = item_type
        self.item_subtype = item_subtype
        self.action_system = action_system if action_system is not None else ActionSystem()
        self.location = Location(name, 0, 0, 0, 0, self.action_system)
        self.coordinates_location = coordinates_location
        self._use_default_interactions = possible_interactions is None
        self.possible_interactions = list(possible_interactions or ())
        self.usability = True
        self.ownership_history = ["unowned"]
        self.status = status
        self.type_specific_attributes = False

    def __repr__(self):
        return f"Item({self.name}, {self.description}, {self.value}, {self.weight}, {self.quantity})"

    def __str__(self):
        return f"Item named {self.name} with description {self.description} and value {self.value}."

    def __eq__(self, other):
        if not isinstance(other, ItemObject):
            if isinstance(other, dict):
                return self.to_dict() == other
            return False
        return (
            self.name == other.name
            and self.description == other.description
            and self.value == other.value
            and self.weight == other.weight
            and self.quantity == other.quantity
            and self.uuid == other.uuid
            and self.coordinates_location == other.coordinates_location
            and self.item_type == other.item_type
            and self.item_subtype == other.item_subtype
            and self.status == other.status
            and self.type_specific_attributes == other.type_specific_attributes
            and self.usability == other.usability
            and self.ownership_history == other.ownership_history
            and self.location == other.location
        )

    def __hash__(self):
        # Stack quantities and metadata can change while the item is in the graph.
        return hash(self.uuid)

    def get_name(self):
        return self.name

    def set_name(self, name):
        # Warning: Name MUST be unique! Check for duplicates before setting.
        self.name = name
        return self.name

    def get_description(self):
        return self.description

    def set_description(self, description):
        self.description = description
        return self.description

    def get_value(self):
        return self.value

    def set_value(self, value):
        self.value = value
        return self.value

    def get_weight(self):
        return self.weight

    def set_weight(self, weight):
        self.weight = weight
        return self.weight

    def get_quantity(self):
        return self.quantity

    def set_quantity(self, quantity):
        self.quantity = quantity
        return self.quantity

    def get_id(self):
        return self.uuid

    def set_id(self, id):
        self.uuid = id
        return self.uuid

        self.location = Location(0, 0)
        self.coordinates_location = self.location.get_coordinates()

    def get_location(self):
        return self.location

    def set_location(self, *location):
        if len(location) == 1:
            if isinstance(location[0], Location):
                self.location = location[0]
            elif isinstance(location[0], tuple):
                self.location = Location(location[0][0], location[0][1])
        elif len(location) == 2:
            self.location = Location(location[0], location[1])

        return self.location

    def get_coordinate_location(self):
        return self.location.get_coordinates()

    def set_coordinate_location(self, *coordinates):
        if len(coordinates) == 1:
            if isinstance(coordinates[0], tuple):
                self.location.set_coordinates(coordinates[0])
        elif len(coordinates) == 2:
            self.location.set_coordinates(coordinates)

        return self.location.coordinates_location

    def _interaction_graph(self):
        return (getattr(self.action_system, 'graph_manager', None)
                or getattr(getattr(self.action_system, 'action_generator', None),
                           'graph_manager', None))

    def get_possible_interactions(self):
        if self.possible_interactions or not self._use_default_interactions:
            return self.possible_interactions
        from actions import CraftItemAction, EquipToolAction, WearClothingAction, is_wood_resource

        category = ItemInventory._category(self.item_type)
        manager = self._interaction_graph()
        if category == 'tools':
            return [EquipToolAction(self.uuid, graph_manager=manager)]
        if category == 'clothing':
            return [WearClothingAction(self.uuid, graph_manager=manager)]
        if category == 'resources' and is_wood_resource(self):
            return [CraftItemAction(resource_id=self.uuid, graph_manager=manager)]
        return []

    def to_dict(self):
        return {
            "name": self.name,
            "description": self.description,
            "value": self.value,
            "weight": self.weight,
            "quantity": self.quantity,
            "uuid": self.uuid,
            "coordinates_location": self.coordinates_location,
        }


effect_dict = {}  # Door's missing Open effects remain out of scope (#775).

preconditions_dict = {
    "Open": [
        {
            "name": "energy",
            "attribute": "energy",
            "satisfy_value": 10,
            "target": "initiator",
            "operator": "gt",
        }
    ],
}


class FoodItem(ItemObject):

    def __init__(
        self,
        name,
        description,
        value,
        perishable,
        weight,
        quantity,
        action_system: ActionSystem,
        calories=0,
        cooked=False,
        coordinates_location=(0, 0),
    ):
        super().__init__(
            name,
            description,
            value,
            weight,
            quantity,
            item_type="food",
            item_subtype=name,
            coordinates_location=coordinates_location,
            action_system=action_system,
        )
        self.calories = calories
        self.perishable = perishable
        self.cooked = cooked
        self.type_specific_attributes = True
        self._default_eat_interaction = self._eat_interaction()
        self.possible_interactions = [self._default_eat_interaction]

    def __repr__(self):
        return f"FoodItem({self.name}, {self.description}, {self.value}, {self.weight}, {self.quantity}, {self.calories})"

    def __str__(self):
        return f"FoodItem named {self.name} with description {self.description} and value {self.value}."

    def __eq__(self, other):
        if not isinstance(other, FoodItem):
            if isinstance(other, dict):
                return self.to_dict() == other
            if isinstance(other, ItemObject):
                return (
                    self.name == other.name
                    and self.description == other.description
                    and self.value == other.value
                    and self.weight == other.weight
                    and self.quantity == other.quantity
                    and self.calories == other.calories
                    and self.perishable == other.perishable
                    and self.cooked == other.cooked
                    and self.type_specific_attributes == other.type_specific_attributes
                    and self.item_type == other.item_type
                    and self.status == other.status
                    and self.usability == other.usability
                    and self.ownership_history == other.ownership_history
                    and self.location == other.location
                    and self.coordinates_location == other.coordinates_location
                )
        return (
            self.name == other.name
            and self.description == other.description
            and self.value == other.value
            and self.weight == other.weight
            and self.quantity == other.quantity
            and self.calories == other.calories
            and self.perishable == other.perishable
            and self.cooked == other.cooked
            and self.type_specific_attributes == other.type_specific_attributes
            and self.item_type == other.item_type
            and self.status == other.status
            and self.usability == other.usability
            and self.ownership_history == other.ownership_history
            and self.location == other.location
            and self.coordinates_location == other.coordinates_location
        )

    def __hash__(self):
        # Stack quantities and metadata can change while the item is in the graph.
        return hash(self.uuid)

    def _eat_interaction(self):
        from actions import EatAction

        return EatAction.for_item(self, graph_manager=self._interaction_graph(),
                                  name='Eat Food', cost=1)

    def get_possible_interactions(self):
        return self.possible_interactions

    def get_calories(self):
        return self.calories

    def _refresh_default_eat_interaction(self):
        previous = self._default_eat_interaction
        slots = [index for index, action in enumerate(self.possible_interactions)
                 if action is previous]
        if slots:
            self._default_eat_interaction = self._eat_interaction()
            for index in slots:
                self.possible_interactions[index] = self._default_eat_interaction

    def set_id(self, id):
        super().set_id(id)
        self._refresh_default_eat_interaction()
        return self.uuid

    def set_calories(self, calories):
        self.calories = calories
        self._refresh_default_eat_interaction()
        return self.calories

    def get_type_specific_attributes(self):
        return {
            "perishable": self.perishable,
            "cooked": self.cooked,
            "calories": self.calories,
        }

    def to_dict(self):
        return {
            "name": self.name,
            "description": self.description,
            "value": self.value,
            "weight": self.weight,
            "quantity": self.quantity,
            "id": self.uuid,
            "coordinates_location": self.coordinates_location,
            "calories": self.calories,
            "perishable": self.perishable,
            "cooked": self.cooked,
            "type_specific_attributes": self.type_specific_attributes,
        }


class Door(ItemObject):
    def __init__(
        self,
        name,
        description,
        value,
        weight,
        quantity,
        action_system: ActionSystem,
    ):
        ActionSystem = importlib.import_module("actions").ActionSystem
        Action = importlib.import_module("actions").Action
        effect = effect_dict["Open"]
        possible_interactions = [
            Action(
                "Open Door",
                action_system.instantiate_conditions(preconditions_dict["Open"]),
                effects=effect_dict["Open"],
                cost=1,
                graph_manager=(
                    getattr(action_system, "graph_manager", None)
                    or getattr(
                        getattr(action_system, "action_generator", None),
                        "graph_manager",
                        None,
                    )
                ),
            ),
        ]
        super().__init__(
            name,
            description,
            value,
            weight,
            quantity,
            item_type="door",
            possible_interactions=possible_interactions,
            action_system=action_system,
        )
        self.item_type = "door"
        self.possible_interactions = possible_interactions

    def __repr__(self):
        return f"Door({self.name}, {self.description}, {self.value}, {self.weight}, {self.quantity})"

    def __str__(self):
        return f"Door named {self.name} with description {self.description} and value {self.value}."

    def __eq__(self, other):
        if not isinstance(other, Door):
            if isinstance(other, dict):
                return self.to_dict() == other
            if isinstance(other, ItemObject):
                return (
                    self.name == other.name
                    and self.description == other.description
                    and self.value == other.value
                    and self.weight == other.weight
                    and self.quantity == other.quantity
                    and self.type_specific_attributes == other.type_specific_attributes
                    and self.item_type == other.item_type
                    and self.status == other.status
                    and self.usability == other.usability
                    and self.ownership_history == other.ownership_history
                    and self.location == other.location
                )
        return (
            self.name == other.name
            and self.description == other.description
            and self.value == other.value
            and self.weight == other.weight
            and self.quantity == other.quantity
            and self.type_specific_attributes == other.type_specific_attributes
            and self.item_type == other.item_type
            and self.status == other.status
            and self.usability == other.usability
            and self.ownership_history == other.ownership_history
            and self.location == other.location
        )

    def __hash__(self):
        return hash(
            tuple(
                [
                    self.name,
                    self.description,
                    self.value,
                    self.weight,
                    self.quantity,
                    self.uuid,
                    self.coordinates_location,
                    self.item_type,
                    self.status,
                    tuple(self.type_specific_attributes),
                    self.usability,
                    tuple(self.ownership_history),
                    self.location,
                ]
            )
        )

    def get_possible_interactions(self):
        return self.possible_interactions

    def to_dict(self):
        return {
            "name": self.name,
            "description": self.description,
            "value": self.value,
            "weight": self.weight,
            "quantity": self.quantity,
            "id": self.uuid,
            "coordinates_location": self.coordinates_location,
        }


class _TypedItem(ItemObject):
    """Specialized item data. Executable use interactions are defined separately."""

    def __init__(self, name, description, value, weight, quantity, *,
                 item_type, subtype, action_system, coordinates_location, **metadata):
        super().__init__(name, description, value, weight, quantity,
                         item_type=item_type, item_subtype=subtype,
                         action_system=action_system, coordinates_location=coordinates_location)
        self._metadata_fields = tuple(metadata)
        for field, setting in metadata.items():
            setattr(self, field, setting)
        self.type_specific_attributes = True

    def __eq__(self, other):
        if isinstance(other, dict):
            return self.to_dict() == other
        return (type(self) is type(other) and super().__eq__(other)
                and self.get_type_specific_attributes() == other.get_type_specific_attributes())

    # Keep the existing hash stable when only mutable typed metadata changes.
    __hash__ = ItemObject.__hash__

    def get_type_specific_attributes(self):
        return {field: getattr(self, field) for field in self._metadata_fields}

    def to_dict(self):
        return {**super().to_dict(), "item_type": self.item_type,
                "item_subtype": self.item_subtype, **self.get_type_specific_attributes()}


class ClothingItem(_TypedItem):
    def __init__(self, name, description, value, weight, quantity, action_system=None,
                 clothing_type="general", insulation=0, durability=100,
                 coordinates_location=(0, 0)):
        super().__init__(name, description, value, weight, quantity,
                         item_type="clothing", subtype=clothing_type, action_system=action_system,
                         coordinates_location=coordinates_location,
                         clothing_type=clothing_type, insulation=insulation, durability=durability)


class ToolItem(_TypedItem):
    def __init__(self, name, description, value, weight, quantity, action_system=None,
                 tool_type="general", durability=100, efficiency=1.0,
                 coordinates_location=(0, 0)):
        super().__init__(name, description, value, weight, quantity,
                         item_type="tools", subtype=tool_type, action_system=action_system,
                         coordinates_location=coordinates_location,
                         tool_type=tool_type, durability=durability, efficiency=efficiency)


class ResourceItem(_TypedItem):
    def __init__(self, name, description, value, weight, quantity, action_system=None,
                 resource_type="material", renewable=False, quality=1,
                 coordinates_location=(0, 0)):
        super().__init__(name, description, value, weight, quantity,
                         item_type="resources", subtype=resource_type, action_system=action_system,
                         coordinates_location=coordinates_location,
                         resource_type=resource_type, renewable=renewable, quality=quality)


class MedicineItem(_TypedItem):
    def __init__(self, name, description, value, weight, quantity, action_system=None,
                 potency=0, cure_type="general",
                 coordinates_location=(0, 0)):
        super().__init__(name, description, value, weight, quantity,
                         item_type="medicine", subtype=cure_type, action_system=action_system,
                         coordinates_location=coordinates_location,
                         potency=potency, cure_type=cure_type)


class WeaponItem(_TypedItem):
    def __init__(self, name, description, value, weight, quantity, action_system=None,
                 damage=0, weapon_type="general", durability=100,
                 coordinates_location=(0, 0)):
        super().__init__(name, description, value, weight, quantity,
                         item_type="weapons", subtype=weapon_type, action_system=action_system,
                         coordinates_location=coordinates_location,
                         damage=damage, weapon_type=weapon_type, durability=durability)


class QuestItem(_TypedItem):
    def __init__(self, name, description, value, weight, quantity, action_system=None,
                 quest_name=None, objective=None, key_item=False,
                 coordinates_location=(0, 0)):
        super().__init__(name, description, value, weight, quantity,
                         item_type="quest", subtype=quest_name or name, action_system=action_system,
                         coordinates_location=coordinates_location,
                         quest_name=quest_name, objective=objective, key_item=key_item)


class ItemInventory:
    @classmethod
    def exact_stock_delta(cls, value, change):
        value = cls._checked_quantity(value)
        after = cls._checked_quantity(value + change)
        return Fraction(str(after)) - Fraction(str(value)) == Fraction(str(change))

    _CATEGORY_FIELDS = {
        "food": "food_items",
        "clothing": "clothing_items",
        "tools": "tools_items",
        "weapons": "weapons_items",
        "medicine": "medicine_items",
        "misc": "misc_items",
        "resources": "resources_items",
        "quest": "quest_items",
    }
    ITEM_TYPE_ALIASES = {
        "clothes": "clothing", "armor": "clothing", "tool": "tools",
        "weapon": "weapons", "medical": "medicine", "resource": "resources",
        "material": "resources", "materials": "resources", "quest_item": "quest",
        "quest_items": "quest", "miscellaneous": "misc", "door": "misc",
    }

    def __init__(
        self,
        food_items: List[FoodItem] = None,
        clothing_items: List[ItemObject] = None,
        tools_items: List[ItemObject] = None,
        weapons_items: List[ItemObject] = None,
        medicine_items: List[ItemObject] = None,
        misc_items: List[ItemObject] = None,
        resources_items: List[ItemObject] = None,
        quest_items: List[ItemObject] = None,
    ):
        self.food_items = list(food_items or ())
        self.clothing_items = list(clothing_items or ())
        self.tools_items = list(tools_items or ())
        self.weapons_items = list(weapons_items or ())
        self.medicine_items = list(medicine_items or ())
        self.misc_items = list(misc_items or ())
        self.resources_items = list(resources_items or ())
        self.quest_items = list(quest_items or ())
        self._distinct_stack_ids(self.all_items)
        self.ops = {
            "gt": operator.gt, "lt": operator.lt, "eq": operator.eq,
            "ge": operator.ge, "le": operator.le, "ne": operator.ne,
        }
        self.symb_map = {">": "gt", "<": "lt", "==": "eq", ">=": "ge", "<=": "le", "!=": "ne"}

    @classmethod
    def _category(cls, item_type):
        if not isinstance(item_type, str):
            return None
        key = item_type.strip().casefold()
        return cls.ITEM_TYPE_ALIASES.get(key, key if key in cls._CATEGORY_FIELDS else None)

    def _collections_for_query(self, item_type):
        requested = item_type if isinstance(item_type, (list, tuple, set)) else (item_type,)
        categories = dict.fromkeys(self._category(item) for item in requested)
        if not categories or None in categories:
            return None
        return [getattr(self, self._CATEGORY_FIELDS[key]) for key in categories]

    @property
    def all_items(self):
        """Flatten the authoritative category lists without storing a second index."""
        return [item for field in self._CATEGORY_FIELDS.values() for item in getattr(self, field)]

    def get_all_items(self):
        return self.all_items

    def report_inventory(self):
        return {item: item.get_quantity() for item in self.all_items}

    def __repr__(self):
        return f"ItemInventory({self.to_dict()!r})"

    def __str__(self):
        return f"ItemInventory with {self.to_dict()}."

    def __eq__(self, other):
        return isinstance(other, ItemInventory) and self.to_dict() == other.to_dict()

    def __hash__(self):
        return hash(tuple(tuple(items) for items in self.to_dict().values()))

    @staticmethod
    def _checked_quantity(amount):
        if (isinstance(amount, bool) or not isinstance(amount, (int, float))
                or not 0 <= amount < float('inf')):
            raise ValueError('Inventory quantity must be finite and non-negative')
        return amount

    @staticmethod
    def _distinct_stack_ids(stacks):
        """A quantity belongs to its stack object, which can occupy only one slot."""
        identities = set()
        for stack in stacks:
            identity = id(stack)
            if identity in identities:
                raise ValueError('The same stack object cannot occupy multiple inventory slots')
            identities.add(identity)
        return identities

    def _replace_bucket(self, field, items):
        replacement = list(items)
        other_items = [stack for other in self._CATEGORY_FIELDS.values() if other != field
                       for stack in getattr(self, other)]
        self._distinct_stack_ids(replacement + other_items)
        setattr(self, field, replacement)
        return replacement

    @classmethod
    def _stack_signature(cls, item):
        """Match interchangeable units, without merging distinct gameplay data."""
        attributes = (item.get_type_specific_attributes()
                      if isinstance(item, (FoodItem, _TypedItem)) else {})
        return (type(item), item.get_name(), cls._category(item.item_type) or item.item_type,
                item.item_subtype, item.get_description(), item.get_value(), item.get_weight(),
                item.status, item.usability, attributes)

    def _prepare_output_credit(self, output):
        bucket = getattr(self, self._CATEGORY_FIELDS[self._category(output.item_type) or 'misc'])
        match = next((item for item in bucket
                      if self._stack_signature(item) == self._stack_signature(output)), None)
        amount = self._checked_quantity(output.get_quantity())
        if match is not None and not self.exact_stock_delta(match.get_quantity(), amount):
            raise ValueError('Item credit cannot be represented exactly')
        return bucket, match, amount + (match.get_quantity() if match is not None else 0)

    @contextmanager
    def _item_action_change(self, debits, output):
        """Stage exact identity-based changes and roll back on actor write failure."""
        from runtime_recovery import WorldIntegrityError

        if not debits and output is None:
            yield
            return
        buckets = [(field, getattr(self, field), tuple(getattr(self, field)))
                   for field in self._CATEGORY_FIELDS.values()]
        stacks = [item for _, _, snapshot in buckets for item in snapshot]
        self._distinct_stack_ids(stacks)
        self._distinct_stack_ids(item for item, _ in debits)
        sources = {id(item): bucket for _, bucket, snapshot in buckets for item in snapshot}
        updates = []
        for item, amount in debits:
            quantity = self._checked_quantity(item.get_quantity())
            if id(item) not in sources or not 0 < self._checked_quantity(amount) <= quantity:
                raise ValueError('Item action requires the full owned quantity')
            if not self.exact_stock_delta(quantity, -amount):
                raise ValueError('Item debit cannot be represented exactly')
            updates.append((item, quantity - amount))
        quantities = [(item, item.get_quantity()) for item in stacks]
        try:
            for item, remaining in updates:
                item.set_quantity(remaining)
                if item.get_quantity() != remaining:
                    raise RuntimeError('Inventory debit was not applied')
                if remaining == 0:
                    bucket = sources[id(item)]
                    del bucket[next(i for i, current in enumerate(bucket) if current is item)]
            if output is not None:
                bucket, match, expected = self._prepare_output_credit(output)
                credited = match if match is not None else output
                self.add_item(output)
                if not any(item is credited for item in bucket) or credited.get_quantity() != expected:
                    raise RuntimeError('Inventory credit was not applied')
            yield
        except Exception as error:
            try:
                for item, quantity in quantities:
                    item.quantity = quantity
                for field, bucket, snapshot in buckets:
                    bucket[:] = snapshot
                    if getattr(self, field) is not bucket:
                        setattr(self, field, bucket)
                if (any(item.get_quantity() is not quantity for item, quantity in quantities)
                        or any(getattr(self, field) is not bucket
                               or tuple(map(id, bucket)) != tuple(map(id, snapshot))
                               for field, bucket, snapshot in buckets)):
                    raise RuntimeError('Original inventory state could not be restored')
            except Exception as restoration_error:
                raise WorldIntegrityError('Item action could not restore its inventory',
                                          restoration_error=restoration_error) from error
            raise

    def add_item(self, item: ItemObject):
        amount = self._checked_quantity(item.get_quantity())
        if not amount:
            return item
        if id(item) in self._distinct_stack_ids(self.all_items):
            raise ValueError('The same stack object is already in this inventory')
        collection = getattr(self, self._CATEGORY_FIELDS[self._category(item.item_type) or "misc"])
        signature = self._stack_signature(item)
        for stack in collection:
            if self._stack_signature(stack) == signature:
                current = self._checked_quantity(stack.get_quantity())
                stack.set_quantity(self._checked_quantity(current + amount))
                break
        else:
            collection.append(item)
        return item

    def remove_item(self, item: ItemObject):
        """Drain up to the requested amount from compatible stacks in the item's category."""
        amount = self._checked_quantity(item.get_quantity())
        if not amount:
            return item
        self._distinct_stack_ids(self.all_items)
        collection = getattr(self, self._CATEGORY_FIELDS[self._category(item.item_type) or "misc"])
        signature = self._stack_signature(item)
        updates = []
        for index, stack in enumerate(collection):
            if self._stack_signature(stack) != signature:
                continue
            current = self._checked_quantity(stack.get_quantity())
            taken = min(current, amount)
            updates.append((index, current - taken))
            amount -= taken
            if not amount:
                break
        for index, remaining in reversed(updates):
            collection[index].set_quantity(remaining)
            if not remaining:
                del collection[index]
        return item

    def get_food_items(self):
        return self.food_items

    def set_food_items(self, food_items: List[FoodItem]):
        return self._replace_bucket('food_items', food_items)

    def count_food_items_total(self):
        return sum(item.get_quantity() for item in self.food_items)

    def get_clothing_items(self):
        return self.clothing_items

    def set_clothing_items(self, clothing_items: List[ItemObject]):
        return self._replace_bucket('clothing_items', clothing_items)

    def count_clothing_items_total(self):
        return sum(item.get_quantity() for item in self.clothing_items)

    def get_tools_items(self):
        return self.tools_items

    def set_tools_items(self, tools_items: List[ItemObject]):
        return self._replace_bucket('tools_items', tools_items)

    def count_tools_items_total(self):
        return sum(item.get_quantity() for item in self.tools_items)

    def get_weapons_items(self):
        return self.weapons_items

    def set_weapons_items(self, weapons_items: List[ItemObject]):
        return self._replace_bucket('weapons_items', weapons_items)

    def count_weapons_items_total(self):
        return sum(item.get_quantity() for item in self.weapons_items)

    def get_medicine_items(self):
        return self.medicine_items

    def set_medicine_items(self, medicine_items: List[ItemObject]):
        return self._replace_bucket('medicine_items', medicine_items)

    def count_medicine_items_total(self):
        return sum(item.get_quantity() for item in self.medicine_items)

    def get_misc_items(self):
        return self.misc_items

    def set_misc_items(self, misc_items: List[ItemObject]):
        return self._replace_bucket('misc_items', misc_items)

    def count_misc_items_total(self):
        return sum(item.get_quantity() for item in self.misc_items)

    def get_resources_items(self):
        return self.resources_items

    def set_resources_items(self, resources_items: List[ItemObject]):
        return self._replace_bucket('resources_items', resources_items)

    def count_resources_items_total(self):
        return sum(item.get_quantity() for item in self.resources_items)

    def get_quest_items(self):
        return self.quest_items

    def set_quest_items(self, quest_items: List[ItemObject]):
        return self._replace_bucket('quest_items', quest_items)

    def count_quest_items_total(self):
        return sum(item.get_quantity() for item in self.quest_items)

    def count_food_items_by_name(self, name):
        return sum(item.get_quantity() for item in self.food_items if item.get_name() == name)

    def count_food_calories_total(self):
        return sum(item.get_calories() * item.get_quantity() for item in self.food_items)

    def get_total_value(self):
        return sum(item.get_value() * item.get_quantity() for item in self.all_items)

    def get_total_weight(self):
        return sum(item.get_weight() * item.get_quantity() for item in self.all_items)

    def get_total_quantity(self):
        return sum(item.get_quantity() for item in self.all_items)

    def count_total_items(self):
        return self.get_total_quantity()

    def count_total_items_by_type(self, item_type):
        groups = self._collections_for_query(item_type)
        return sum(item.get_quantity() for group in groups or () for item in group)

    def count_total_items_by_name(self, name):
        return sum(item.get_quantity() for item in self.all_items if item.get_name() == name)

    def check_has_item(self, item, amount=1, oper="ge"):
        return self.ops[oper](item.get_quantity(), amount)

    def check_has_item_by_name(self, name, amount=1, oper="ge"):
        """Query the total by name across variants and categories, not removal eligibility."""
        matches = [item.get_quantity() for item in self.all_items if item.get_name() == name]
        return bool(matches) and self.ops[self.symb_map.get(oper, oper)](sum(matches), amount)

    def check_has_item_by_type(self, item_type, amount=1, oper="ge"):
        op = self.ops[self.symb_map.get(oper, oper)]
        groups = self._collections_for_query(item_type)
        return groups is not None and op(
            sum(item.get_quantity() for group in groups for item in group), amount)

    def check_has_item_by_attribute_value(self, attribute, value, oper="ge", item_type=None):
        """Match public item data on any owned, positive-quantity item."""
        if not isinstance(attribute, str):
            raise TypeError("Item attribute must be a string")
        if not attribute or attribute.startswith("_") or "." in attribute:
            raise ValueError("Expected a public item data attribute")
        op = self.ops[self.symb_map.get(oper, oper)]
        if item_type is None:
            items = self.all_items
        else:
            items = (item for group in self._collections_for_query(item_type) or () for item in group)
        for item in items:
            data = vars(item)
            if item.get_quantity() <= 0 or attribute not in data:
                continue
            current = data[attribute]
            if callable(current):
                raise ValueError("Callable item attributes are not queryable")
            if op(current, value):
                return True
        return False

    def to_dict(self):
        return {category: getattr(self, field) for category, field in self._CATEGORY_FIELDS.items()}
