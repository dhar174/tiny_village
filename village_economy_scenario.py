"""Bounded P6-07 episode. The graph is the only source of holdings and needs."""

from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
from itertools import product
import json
from random import Random
from uuid import NAMESPACE_URL, uuid5

from actions import Action, Condition, fixture_units_to_native, native_units_to_fixture
from runtime_recovery import WorldIntegrityError
from tiny_buildings import House
from tiny_characters import Character, Goal, Motive, PersonalMotives, PersonalityTraits
from tiny_economic_simulation import (
    VillageEconomyTerms, VILLAGE_PLAN_SOURCE, VILLAGE_START, credit_cents,
)
from tiny_event_handler import Event
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
from tiny_items import FoodItem, ItemInventory
from tiny_locations import Location
from tiny_strategy_manager import PlanRequest

SCENARIO = 'village-economy-v1'
SEED = 724
TICKS = 120
HOME, WORKSHOP, MARKET = (1, 1), (1, 4), (4, 1)
VILLAGERS = (
    ('villager_bob', 'Bob', 7, 2, 5, 0),
    ('villager_casey', 'Casey', 7, 6, 0, 1),
    ('villager_emma', 'Emma', 7, 6, 0, 0),
)
MOTIVES = ('hunger wealth mental_health social_wellbeing happiness health shelter stability luxury '
           'hope success control job_performance beauty community material_goods family').split()


def _stable_id(key):
    return uuid5(NAMESPACE_URL, f'tiny-village/{SCENARIO}/{key}')


def _need(value):
    return fixture_units_to_native(value)


def _require(condition, message):
    if not condition:
        raise WorldIntegrityError(message)


def _effect(attribute, change):
    return {'targets': ['initiator'], 'attribute': attribute, 'change_value': change}


def move_action(graph, origin, destination):
    return Action('Move', [Condition('Bound tile', 'coordinates_location', None, origin, 'eq')],
                  [_effect('coordinates_location', destination)], cost=1, graph_manager=graph)


def home_rest_action(graph):
    return Action('Rest at home', [Condition('At home', 'coordinates_location', None, HOME, 'eq')],
                  [_effect('energy', _need(3))], cost=1, graph_manager=graph)


@dataclass(frozen=True)
class Objective:
    name: str
    reason: str
    attribute: str
    target: object
    operator: str

    @classmethod
    def from_goal(cls, goal):
        condition, = goal.iter_completion_conditions()
        return cls(goal.description, goal.name, condition.attribute, condition.satisfy_value, condition.operator)


class VillageEconomyEpisode:
    """Drive one accepted fixture through the actual controller and Action contracts."""

    @staticmethod
    def controller_config(*, planning=None):
        return {
            'headless': True, 'memory': {'mode': 'basic'},
            'characters': {'count': 0, 'use_llm': False},
            'checkpoint': {'auto_enabled': False}, 'planning': planning or {},
        }

    def __init__(self, *, market_meals=6, employer_credits=100, bob_credits=5):
        from village_economy_snapshot import VillageClock

        self.inputs = dict(market_meals=market_meals, employer_credits=employer_credits, bob_credits=bob_credits)
        for value in self.inputs.values():
            if type(value) is not int or value < 0:
                raise ValueError('Episode inputs must be nonnegative integers')
        self.tick = 0
        self._stepping = self._closed = False
        self.graph = GraphManager.create_isolated()
        self.controller = GameplayController(self.graph, self.controller_config())
        clock = VillageClock(lambda: self.controller._planning_time, lambda: self.tick)
        self.controller.gametime_manager = self.controller._runtime_time_manager = clock
        self.controller.event_handler.time_manager = clock
        self.controller.event_handler.occurrence_history = {}
        self.controller.event_handler.weather_provider = lambda: self.controller.weather_system['current_weather']
        try:
            self._setup(market_meals, employer_credits, bob_credits)
        except BaseException:
            self.controller.close()
            raise

    def _setup(self, market_meals, employer_credits, bob_credits):
        controller = self.controller
        self.rng = Random(SEED)
        self.rng_initial = self._rng_digest()
        self.locations = {}
        for label, point in (('Home', HOME), ('Workshop', WORKSHOP), ('Market', MARKET)):
            self.locations[point] = Location(label, *point, 1, 1, controller.action_system,
                                             location_id=_stable_id(f'site/{label}'))
            self.graph.add_location_node(self.locations[point])
        self.house = House('Village Home', *HOME, 3, 1, 1, 'Village square',
                           location=self.locations[HOME], action_system=controller.action_system,
                           building_id=_stable_id('house'))
        self.house.building_manager = controller.building_manager
        self.house.building_manager.register_building(str(self.house.uuid), 'house')
        self.actors = {
            key: self._actor(key, name, HOME, hunger, energy,
                             bob_credits if key == 'villager_bob' else credits, meals)
            for key, name, hunger, energy, credits, meals in VILLAGERS
        }
        controller.characters.update((actor.uuid, actor) for actor in self.actors.values())
        employer = self._actor('employer', 'Workshop Account', WORKSHOP, 0, 10, employer_credits, 0)
        market = self._actor('market', 'Market Account', MARKET, 0, 10, 0, market_meals)
        self.accounts = {'employer': employer, 'market': market, **self.actors}
        self.ids = {actor.uuid: key for key, actor in self.accounts.items()}
        self.terms = VillageEconomyTerms(employer.uuid, market.uuid, WORKSHOP, MARKET)
        self.economy = controller.economic_simulation
        self.economy.village_terms = self.terms
        self.economy.jobs.assign_character_to_job(self.actors['villager_emma'], 'Farmer')
        controller.weather_system['current_weather'] = 'clear'
        self.event = Event('scenario_started', VILLAGE_START, 'scenario_started', 1, 0,
                           action_system=controller.action_system)
        self.event.snapshot_id = str(_stable_id('event/scenario_started'))
        self.event.created_at = VILLAGE_START
        self.initial = self.snapshot()
        self.totals = self._totals(self.initial)
        # Settle the fixed event at tick zero before any villager picks an objective.
        controller.events.append(self.event)
        controller.update_game_state(0)
        _require(self.event.trigger_count == 1 and self.snapshot() == self.initial,
                 'Scenario start must settle exactly once without granting resources')
        self.trace = []
        self.blocked = {}
        self.progress = dict.fromkeys(self.actors, 0)
        self.objectives = {}
        self.turn_state = self.initial
        self.turn_actors = []
        controller._village_action_observer = self._observe

    def _rng_digest(self):
        return sha256(repr(self.rng.getstate()).encode()).hexdigest()

    def _actor(self, key, name, point, hunger, energy, credits, meals):
        controller = self.controller
        stocks = []
        if meals:
            meal = FoodItem('Village Meal', 'A prepared village meal', 5, True, 1, meals,
                            controller.action_system, calories=600, cooked=True)
            meal.set_id(_stable_id(f'{key}/meal'))
            stocks.append(meal)
        anchor = Location(name, *point, 0, 0, controller.action_system)
        actor = Character(name, 30, job='unemployed', hunger_level=_need(hunger),
                         energy=_need(energy), wealth_money=credits,
                         home=self.house,
                         inventory=ItemInventory(food_items=stocks),
                         motives=PersonalMotives(**{f'{name}_motive': Motive(name, 'Fixed fixture motive', 5)
                                                    for name in MOTIVES}),
                         personality_traits=PersonalityTraits(50, 50, 50, 50, 50),
                         physical_beauty=self.rng.randrange(45, 56), romanceable=False,
                         graph_manager=self.graph, action_system=controller.action_system,
                         gametime_manager=controller.gametime_manager, location=anchor,
                         memory_mode='basic', actor_id=_stable_id(key), rng=self.rng)
        actor._movement_anchor = anchor
        self._update_site(actor)
        return actor

    def _update_site(self, actor):
        actor.location.set_coordinates(*actor.coordinates_location)
        actor.site = self.locations.get(actor.coordinates_location)
        self.graph.G.nodes[actor]['site'] = actor.site

    def snapshot(self):
        result = {}
        seen = set()
        for key, actor in self.accounts.items():
            node = self.graph.G.nodes[actor]
            stock = node['inventory']
            _require(stock is actor.inventory, f'{key}: graph and Character inventories disagree')
            for name in ('wealth_money', 'hunger_level', 'energy', 'coordinates_location'):
                _require(node[name] == getattr(actor, name), f'{key}: graph and Character {name} disagree')
            counters = ('meals_consumed', 'work_shifts_completed', 'work_wages_received',
                        'work_wages_credited', 'last_work_slot', 'last_meal_slot',
                        'last_village_purchase_slot')
            totals = {}
            for field in counters:
                value = node.get(field, -1 if field.startswith('last_') else 0)
                _require(value == getattr(actor, field, value), f'{key}: receipt mismatch for {field}')
                totals[field] = int(value) if field.startswith('last_') else value
            meals = 0
            for item in stock.get_all_items():
                quantity = item.get_quantity()
                _require(isinstance(item, FoodItem) and type(quantity) is int and quantity > 0,
                         f'{key}: invalid meal stock')
                _require(item.uuid not in seen, 'A meal stack has two owners')
                seen.add(item.uuid)
                meals += quantity
            cash = credit_cents(node['wealth_money'])
            _require(cash % 100 == 0, 'Episode credits must remain whole')
            result[key] = {'position': node['coordinates_location'], 'credits': cash // 100,
                           'hunger': native_units_to_fixture(node['hunger_level']),
                           'energy': native_units_to_fixture(node['energy']), 'meals': meals, **totals}
        return result

    @staticmethod
    def _totals(state):
        return {'credits': sum(row['credits'] for row in state.values()),
                'meals': sum(row['meals'] + row['meals_consumed'] for row in state.values())}

    def objective(self, key, row):
        if row['energy'] < 3:
            objective = Objective('Recover first', 'Energy below 3', 'energy', _need(row['energy'] + 3), 'ge')
            destination = HOME
        elif row['hunger'] > 2:
            if row['meals']:
                return Objective('Eat owned meal', 'Hungry with food already owned',
                                 'hunger_level', _need(max(0, row['hunger'] - 6)), 'le')
            if row['credits'] >= self.terms.meal_price:
                objective = Objective('Buy meal', 'Hungry with buying power and no owned food',
                                      'wealth_money', row['credits'] - self.terms.meal_price, 'le')
                destination = MARKET
            else:
                actor = self.actors[key]
                # Do not walk to a workshop where there is no role to perform.
                has_job = self.economy.jobs.get_character_job(actor) is not None
                objective = Objective('Earn meal money', 'Hungry without food or enough credits',
                                      'wealth_money', self.terms.meal_price, 'ge')
                destination = WORKSHOP if has_job else row['position']
        elif row['energy'] < 6:
            objective = Objective('Recover after eating', 'Fed but energy below 6', 'energy', _need(6), 'ge')
            destination = HOME
        else:
            return None
        if row['position'] != destination:
            return Objective(f'Travel to {self.locations[destination].name}', objective.reason,
                             'coordinates_location', destination, 'eq')
        return objective

    def _request(self, actor, objective):
        graph = self.graph
        actions = []
        if objective.attribute == 'coordinates_location':
            target = objective.target
            x0, y0 = graph.G.nodes[actor]['coordinates_location']
            for x, y in product(range(min(x0, target[0]), max(x0, target[0]) + 1),
                                range(min(y0, target[1]), max(y0, target[1]) + 1)):
                for axis, origin in enumerate((x, y)):  # Horizontal edges enter the search first.
                    if origin == target[axis]:
                        continue
                    step = 1 if target[axis] > origin else -1
                    destination = (x + step, y) if axis == 0 else (x, y + step)
                    actions.append(move_action(graph, (x, y), destination))
        elif objective.attribute == 'energy':
            actions.append(home_rest_action(graph))
        condition = Condition(objective.name, objective.attribute, actor, objective.target, objective.operator)
        goal = Goal(objective.name, actor, actor, 1, objective.reason, {False: [condition]},
                    None, None, None, None, None, None, [], graph, 'Basic Needs', {})
        next_arrival = self.controller._request_counter + 1
        return PlanRequest(actor.uuid, goal, source=VILLAGE_PLAN_SOURCE, extra_actions=tuple(actions),
                           request_id=str(_stable_id(f'request/{self.tick}/{actor.uuid}/{next_arrival}')))

    def _block_reason(self, key, objective):
        if objective is None:
            return ''
        if objective.name == 'Buy meal' and not self.turn_state['market']['meals']:
            return 'Market has no meals'
        if objective.name == 'Earn meal money':
            if self.economy.jobs.get_character_job(self.actors[key]) is None:
                return 'Insufficient buying power and no assigned job'
            if self.turn_state['employer']['credits'] < self.terms.wage:
                return 'Employer has insufficient funds'
        return 'No progress toward the goal'

    def _observe(self, receipt):
        key = self.ids.get(receipt['character_id'])
        _require(key in self.actors and receipt['source'] == VILLAGE_PLAN_SOURCE,
                 'An action bypassed the episode decision path')
        expected_order = tuple(self.actors)
        _require(not self.turn_actors or expected_order.index(self.turn_actors[-1]) < expected_order.index(key),
                 'An actor acted twice or out of fixture order')
        self.turn_actors.append(key)
        self._update_site(self.actors[key])
        after = self.snapshot()
        _require(self._totals(after) == self.totals, 'Action violated village credit or meal conservation')
        if receipt['success']:
            _require(receipt['verification'] == 'passed', 'Committed action was not verified by the controller')
            _require(after != self.turn_state, 'Action succeeded without progressing the episode')
            self.progress[key] = self.tick
        else:
            _require(after == self.turn_state, 'A failed action changed authoritative episode state')
        record = self.controller._plan_records[receipt['character_id']]
        objective = Objective.from_goal(record['active']['request'].goal)
        self.objectives[key] = objective
        self.trace.append({'id': f'{self.tick}:{key}', 'tick': self.tick, 'actor': key, 'goal': objective.name,
                           'reason': objective.reason, 'action': receipt['action_name'],
                           'outcome': 'committed' if receipt['success'] else 'failed',
                           'before': self.turn_state, 'after': after})
        self.turn_state = after

    @property
    def finished(self):
        return self.tick >= TICKS

    def resume(self):
        if self._closed or self.finished or self.controller._runtime_halted():
            return False
        self.controller.paused = False
        return True

    def save_snapshot(self, path):
        from village_economy_snapshot import save_episode

        save_episode(self, path)

    @classmethod
    def load_snapshot(cls, path):
        from village_economy_snapshot import load_episode

        return load_episode(cls, path)

    def step(self):
        if self._closed or self.controller._runtime_halted():
            return False
        if self.finished or self.controller.paused:
            return True
        if self._stepping:
            raise RuntimeError('Village update is already in progress')
        self._stepping = True
        try:
            return self._step()
        finally:
            self._stepping = False

    def _step(self):
        self.tick += 1
        self.turn_actors = []
        for key, actor in self.actors.items():
            active = self.controller.get_plan_execution_state(actor)
            if (active['phase'] in ('IDLE', 'COMPLETE', 'ERROR') and not active['pending']
                    and key not in self.blocked):
                objective = self.objective(key, self.turn_state[key])
                self.objectives[key] = objective
                if objective is not None:
                    _require(self.controller.queue_plan_request(self._request(actor, objective)),
                             f'Could not queue {key} objective')
        self.controller.update_game_state(1)
        if self.controller._runtime_halted():
            return False
        _require(self.snapshot() == self.turn_state, 'A tick mutated economic state outside a verified action')
        for key in self.actors:
            objective = self.objective(key, self.turn_state[key])
            if objective is not None and self.tick - self.progress[key] >= 30 and key not in self.blocked:
                reason = self._block_reason(key, objective)
                self.blocked[key] = reason
                self.trace.append({'id': f'{self.tick}:{key}:blocked', 'tick': self.tick, 'actor': key,
                                   'goal': objective.name, 'outcome': 'blocked', 'reason': reason})
        return True

    def run(self):
        while not self.finished:
            if self.controller.paused:
                raise ValueError('Resume the village episode before running to completion')
            if not self.step():
                break
        final = self.snapshot()
        outcomes = {key: ('blocked' if key in self.blocked else 'unfinished' if self.objective(key, final[key])
                          else 'complete') for key in self.actors}
        result = {'scenario': SCENARIO, 'seed': SEED, 'ticks': self.tick,
                  'start': VILLAGE_START.isoformat(),
                  'end': (VILLAGE_START + timedelta(minutes=5 * self.tick)).isoformat(),
                  'rng': {'algorithm': 'MT19937', 'initial': self.rng_initial, 'final': self._rng_digest()},
                  'event': {'id': '0:scenario_started', 'count': self.event.trigger_count},
                  'initial': self.initial, 'final': final, 'totals': self.totals, 'actors': outcomes,
                  'outcome': ('failed' if self.controller._runtime_halted() else
                              'complete' if set(outcomes.values()) == {'complete'} else 'blocked'),
                  'trace': self.trace}
        if self.controller._runtime_halted():
            result['failure'] = self.controller._recovery.fatal['reason']
        result['digest'] = sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
        return result

    def close(self):
        self._closed = True
        self.controller.close()


def run_village_economy(**inputs):
    episode = VillageEconomyEpisode(**inputs)
    try:
        return episode.run()
    finally:
        episode.close()
