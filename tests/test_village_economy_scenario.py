"""The approved P6-07 scenario through live strategy, GOAP and controller ticks."""

import json

from tests.test_graph_initialization import FreshPythonTestCase


class TestVillageEconomyScenario(FreshPythonTestCase):
    def test_repeated_episodes_do_not_replace_or_mutate_default_world(self):
        self.run_python("""
from tiny_economic_simulation import EconomicSimulation
from tiny_globals import get_global_graph_manager
from village_economy_scenario import VillageEconomyEpisode
import random
default = get_global_graph_manager()
ordinary = default.economic_simulation = EconomicSimulation(default)
before = (tuple(default.G.nodes), tuple(default.G.edges), dict(default.characters), dict(default.locations))
ambient_rng = random.getstate()
def run():
    episode = VillageEconomyEpisode()
    try:
        fields = [(c.uuid, c.base_libido, c.monogamy, c.home.shelter_value) for c in episode.accounts.values()]
        return episode.run(), fields
    finally:
        episode.close()
first, first_fields = run()
second, second_fields = run()
assert first == second and first['outcome'] == 'complete'
assert first_fields == second_fields and random.getstate() == ambient_rng
assert get_global_graph_manager() is default and default.economic_simulation is ordinary
assert ordinary.village_terms is None and ordinary.elapsed == 0
assert before == (tuple(default.G.nodes), tuple(default.G.edges), dict(default.characters), dict(default.locations))
print({'digest': first['digest'], 'default_unchanged': True})
""")

    def test_approved_nominal_outcome_and_repeatable_trace(self):
        source = """
from village_economy_scenario import HOME, MARKET, WORKSHOP, run_village_economy
import json
d = run_village_economy()
assert d['outcome'] == 'complete' and d['ticks'] == 120
assert d['event'] == {'id': '0:scenario_started', 'count': 1}
assert d['totals'] == {'credits': 105, 'meals': 7}
assert set(d['actors'].values()) == {'complete'}
f = d['final']
assert (f['employer']['credits'], f['market']['credits'], f['market']['meals']) == (90, 10, 4)
assert [(f['villager_' + a]['hunger'], f['villager_' + a]['energy'],
         f['villager_' + a]['credits'], f['villager_' + a]['meals'])
        for a in ('emma', 'bob', 'casey')] == [(1, 8, 5, 0), (1, 6, 0, 0), (1, 7, 0, 0)]
assert sum(row['meals_consumed'] for row in f.values()) == 3
assert f['villager_emma']['work_shifts_completed'] == 1
assert f['villager_emma']['work_wages_received'] == 10 and not f['villager_emma']['work_wages_credited']
paths = {}
for row in d['trace']:
    assert row['outcome'] == 'committed', row
    assert ':' in row['id'] and row['goal'] and row['reason']
    before, after = row['before'], row['after']
    actor, action = row['actor'], row['action']
    old, new = before[actor], after[actor]
    assert sum(a['credits'] for a in after.values()) == 105
    assert sum(a['meals'] + a['meals_consumed'] for a in after.values()) == 7
    if action == 'Move':
        assert sum(abs(a-b) for a,b in zip(old['position'], new['position'])) == 1
        assert {k:v for k,v in old.items() if k != 'position'} == {k:v for k,v in new.items() if k != 'position'}
        continue
    paths.setdefault(actor, []).append(action)
    if action == 'BuyFood':
        assert old['position'] == MARKET == new['position']
        assert (new['credits'] - old['credits'], new['meals'] - old['meals']) == (-5, 1)
        assert after['market']['credits'] - before['market']['credits'] == 5
        assert after['market']['meals'] - before['market']['meals'] == -1
    elif action.startswith('Work'):
        assert old['position'] == WORKSHOP == new['position']
        assert (new['credits'] - old['credits'], new['meals'] - old['meals']) == (10, 0)
        assert new['energy'] == old['energy'] - 2 and new['hunger'] == old['hunger']
        assert after['employer']['credits'] == before['employer']['credits'] - 10
    elif action.startswith('Eat'):
        assert new['meals'] == old['meals'] - 1 and new['hunger'] == old['hunger'] - 6
        assert new['energy'] == old['energy'] + 1 and new['credits'] == old['credits']
    else:
        assert action == 'Rest at home' and old['position'] == HOME == new['position']
        assert new['energy'] == old['energy'] + 3 and new['hunger'] == old['hunger']
assert paths == {'villager_bob': ['Rest at home', 'BuyFood', 'Eat Village Meal'],
                 'villager_casey': ['Eat Village Meal'],
                 'villager_emma': ['Work as Farmer', 'BuyFood', 'Eat Village Meal', 'Rest at home']}
emmas_market_walk = [row['after']['villager_emma']['position'] for row in d['trace']
                     if row['actor'] == 'villager_emma' and row['goal'] == 'Travel to Market']
assert emmas_market_walk == [(2, 4), (3, 4), (4, 4), (4, 3), (4, 2), (4, 1)]
assert d['trace'][-1]['after'] == d['final'] and d['trace'][-1]['tick'] == 16
print(json.dumps(d, sort_keys=True))
"""
        first = json.loads(self.run_python(source).stdout.splitlines()[-1])
        second = json.loads(self.run_python(source).stdout.splitlines()[-1])
        self.assertEqual(first, second)
        paused = source.replace('d = run_village_economy()', '''
from village_economy_scenario import VillageEconomyEpisode
from unittest import TestCase
episode = VillageEconomyEpisode()
try:
    for _ in range(3):
        assert episode.step()
    controller = episode.controller
    before = (episode.tick, episode.economy.elapsed, episode.snapshot(), len(episode.trace),
              list(controller.plan_request_receipts))
    controller.paused = True
    for _ in range(31):
        assert episode.step()
    assert before == (episode.tick, episode.economy.elapsed, episode.snapshot(), len(episode.trace),
                      list(controller.plan_request_receipts))
    with TestCase().assertRaisesRegex(ValueError, 'Resume'):
        episode.run()
    controller.paused = False
    d = episode.run()
finally:
    episode.close()
''')
        self.assertEqual(first, json.loads(self.run_python(paused).stdout.splitlines()[-1]))

    def test_resource_variants_block_without_phantom_settlement(self):
        for inputs, actor, reason, totals in (
            ({'market_meals': 0}, 'villager_bob', 'Market has no meals', {'credits': 105, 'meals': 1}),
            ({'employer_credits': 0}, 'villager_emma', 'Employer has insufficient funds',
             {'credits': 5, 'meals': 7}),
            ({'bob_credits': 0}, 'villager_bob', 'Insufficient buying power and no assigned job',
             {'credits': 100, 'meals': 7}),
        ):
            with self.subTest(inputs=inputs):
                self.run_python(f"""
from village_economy_scenario import run_village_economy
d = run_village_economy(**{inputs!r})
assert d['outcome'] == 'blocked' and d['ticks'] == 120
assert d['totals'] == {totals!r}
actor = {actor!r}
assert d['actors'][actor] == 'blocked'
rows = [r for r in d['trace'] if r['actor'] == actor]
assert rows[-1]['outcome'] == 'blocked' and rows[-1]['reason'] == {reason!r}, rows
assert rows[-1]['tick'] - max((r['tick'] for r in rows[:-1]), default=0) == 30
assert not any(r.get('action', '').startswith(('Work', 'BuyFood', 'Eat')) for r in rows)
assert d['final'][actor]['credits'] == d['initial'][actor]['credits']
assert d['final'][actor]['meals_consumed'] == 0
print({{'actor': actor, 'blocked': rows[-1], 'totals': d['totals']}})
""")

    def test_funded_work_rollback_and_replay(self):
        self.run_python("""
from actions import WorkAction
from unittest.mock import patch
from village_economy_scenario import VillageEconomyEpisode
episode = VillageEconomyEpisode()
try:
    for _ in range(3):
        assert episode.step()
    graph, controller = episode.graph, episode.controller
    employer, worker = episode.accounts['employer'], episode.actors['villager_emma']
    action = WorkAction.for_actor(worker, graph)
    before = episode.snapshot()
    update = graph.update_node_attribute
    observed = []
    def late(actor, attribute, value):
        update(actor, attribute, value)
        if actor is worker and attribute == 'wealth_money':
            observed.append(graph.G.nodes[employer]['wealth_money'])
            raise RuntimeError('funded work final payment rejected')
    # This is an isolated settlement probe, not part of the nominal goal-selected trace.
    controller._village_action_observer = None
    with patch.object(graph, 'update_node_attribute', side_effect=late):
        assert not controller._execute_single_action(worker, action)
    assert observed == [90]
    assert episode.snapshot() == before and not controller._runtime_halted()
    assert controller._execute_single_action(worker, action)
    settled = episode.snapshot()
    assert settled['employer']['credits'] == 90 and settled['villager_emma']['credits'] == 10
    assert not controller._execute_single_action(worker, action)
    episode.economy.advance(8)
    assert not controller._execute_single_action(worker, action)
    assert episode.snapshot() == settled
    fresh = WorkAction.for_actor(worker, graph)
    assert controller._execute_single_action(worker, fresh)
    later = episode.snapshot()
    assert later['employer']['credits'] == 80 and later['villager_emma']['credits'] == 20
    assert later['villager_emma']['work_shifts_completed'] == 2
    print({'failed': before, 'settled_and_replayed': settled, 'later': later})
finally:
    episode.close()
""")

    def test_market_stale_location_and_late_purchase_rollback(self):
        self.run_python("""
from actions import BuyFoodAction
from unittest.mock import patch
from village_economy_scenario import HOME, MARKET, VillageEconomyEpisode
episode = VillageEconomyEpisode(bob_credits=10)
try:
    for _ in range(4):
        assert episode.step()
    graph, controller = episode.graph, episode.controller
    buyer, seller = episode.actors['villager_bob'], episode.accounts['market']
    source = seller.inventory.get_food_items()[0]
    purchase, = [a for a in episode.economy.decision_view(buyer).offers if isinstance(a, BuyFoodAction)]
    controller._village_action_observer = None
    graph.update_location(buyer, HOME)
    before = episode.snapshot()
    assert not any(isinstance(a, BuyFoodAction) for a in episode.economy.decision_view(buyer).offers)
    assert not controller._execute_single_action(buyer, purchase) and episode.snapshot() == before
    graph.update_location(buyer, MARKET)
    before = episode.snapshot()
    update = graph.update_node_attribute
    observed = []
    def late(actor, attribute, value):
        update(actor, attribute, value)
        if actor is buyer and attribute == 'wealth_money':
            observed.append((source.quantity, seller.wealth_money))
            raise RuntimeError('market final payment rejected')
    with patch.object(graph, 'update_node_attribute', side_effect=late):
        assert not controller._execute_single_action(buyer, purchase)
    assert observed == [(5, 5)]
    assert episode.snapshot() == before and seller.inventory.get_food_items()[0] is source
    assert not buyer.inventory.get_all_items() and not controller._runtime_halted()
    assert controller._execute_single_action(buyer, purchase)
    after = episode.snapshot()
    assert (buyer.wealth_money, seller.wealth_money, source.quantity) == (5, 5, 5)
    assert after['villager_bob']['last_village_purchase_slot'] == purchase.purchase_slot
    assert not any(isinstance(a, BuyFoodAction) for a in episode.economy.decision_view(buyer).offers)
    assert not controller._execute_single_action(buyer, purchase) and episode.snapshot() == after
    episode.economy.advance(5)
    assert not controller._execute_single_action(buyer, purchase) and episode.snapshot() == after
    new, = [a for a in episode.economy.decision_view(buyer).offers if isinstance(a, BuyFoodAction)]
    assert controller._execute_single_action(buyer, new)
    assert (buyer.wealth_money, seller.wealth_money, source.quantity) == (0, 10, 4)
    print({'before': before, 'refused_and_rolled_back': before, 'after': after, 'later': episode.snapshot()})
finally:
    episode.close()
""")

    def test_market_integrity_fault_stops_next_villagers_turn(self):
        self.run_python("""
from actions import apply_attribute_change
from tiny_items import FoodItem, ItemInventory
from unittest.mock import patch
from village_economy_scenario import VillageEconomyEpisode
episode = VillageEconomyEpisode()
try:
    for _ in range(4):
        assert episode.step()
    graph, controller = episode.graph, episode.controller
    buyer, seller = episode.actors['villager_bob'], episode.accounts['market']
    worker = episode.actors['villager_emma']
    class DamagedMeal(FoodItem):
        def __setattr__(self, name, value):
            if name == 'quantity' and getattr(self, 'restore_fails', False):
                raise RuntimeError('market stack restore rejected')
            super().__setattr__(name, value)
    meal = DamagedMeal('Village Meal', '', 5, True, 1, 6, seller.action_system, calories=600)
    apply_attribute_change(seller, graph, 'inventory', lambda _: ItemInventory(food_items=[meal]))
    worker_before = episode.snapshot()['villager_emma']
    update = graph.update_node_attribute
    def invalidate(actor, attribute, value):
        update(actor, attribute, value)
        if actor is buyer and attribute == 'wealth_money':
            meal.restore_fails = True
            raise RuntimeError('market final payment rejected')
    with patch.object(graph, 'update_node_attribute', side_effect=invalidate):
        assert not episode.step()
    assert controller._runtime_halted()
    assert meal.restore_fails and 'restor' in controller._recovery.fatal['reason'].lower()
    assert episode.snapshot()['villager_emma'] == worker_before
    assert not any(r['actor'] == 'villager_emma' and r['tick'] == episode.tick for r in episode.trace)
    assert buyer.wealth_money == 5 and seller.wealth_money == 0
    print({'halt': controller._recovery.fatal['reason'], 'worker_unchanged': worker_before})
finally:
    episode.close()
""")
