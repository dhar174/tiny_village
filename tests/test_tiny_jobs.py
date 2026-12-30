"""Phase 6 work against the real Character, catalog, and action executor."""
from tests import test_goap_graph_contracts
from tests.test_graph_initialization import FreshPythonTestCase


class TestJobSettlement(FreshPythonTestCase):
    run_world = test_goap_graph_contracts.TestSupportedPlannerPrimitives.run_world

    def test_personal_badge_thresholds_failure_and_sink_fault(self):
        self.run_world('''
from actions import Action, Condition, apply_attribute_change
from runtime_recovery import WorldIntegrityError
from unittest.mock import patch

def set_value(field, value):
    assert apply_attribute_change(character, graph, field, lambda _: value) is not None

for field, value in (('social_wellbeing', 80), ('job_performance', 90), ('wealth_money', 500),
                     ('work_shifts_completed', 9)):
    set_value(field, value)
# A stale object must not override the graph, and a work-like name is not a shift.
character.social_wellbeing = 100
character.job_performance = 100
character.wealth_money = 999
assert controller._execute_single_action(character, Action('Work', [], [], graph_manager=graph))
assert character.achievements == set()
for field, value in (('social_wellbeing', 80.01), ('job_performance', 90.01), ('wealth_money', 500.01)):
    set_value(field, value)
blocked = Action('Blocked', [Condition('impossible', 'energy', None, 101)], [], graph_manager=graph)
assert not controller._execute_single_action(character, blocked)
assert character.achievements == set()
assert controller._execute_single_action(character, Action('Chat', [], [], graph_manager=graph))
assert character.achievements == {'social_butterfly', 'hard_worker', 'wealthy'}
for field in ('social_wellbeing', 'job_performance', 'wealth_money'):
    set_value(field, 1)
assert controller._execute_single_action(character, Action('Wait', [], [], graph_manager=graph))
assert character.achievements == {'social_butterfly', 'hard_worker', 'wealthy'}
balance = graph.G.nodes[character]['wealth_money']
with patch('tiny_gameplay_controller.award_settled_badges', side_effect=RuntimeError('badge unavailable')):
    assert controller._execute_single_action(character, Action('Wait', [], [], graph_manager=graph))
receipt = controller.action_resolver.execution_history[-1]
assert receipt['success'] and 'badge unavailable' in receipt['sink_errors']['achievements']
assert graph.G.nodes[character]['wealth_money'] == balance
character.achievements.clear()
set_value('wealth_money', 501)
with patch.object(controller, '_update_quest_progress', side_effect=WorldIntegrityError('quest failure')), \
        patch('tiny_gameplay_controller.award_settled_badges') as award:
    assert controller._execute_single_action(character, Action('Wait', [], [], graph_manager=graph))
    award.assert_not_called()
assert controller._runtime_halted() and character.achievements == set()
''')

    def test_nine_real_shifts_checkpoint_and_tenth_shift(self):
        self.run_world('''
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from actions import Action, WorkAction, apply_attribute_change
from tiny_economic_simulation import WORK_INTERVAL
from tiny_gameplay_controller import _ticks_ms
from tiny_jobs import JobManager

jobs = JobManager()
jobs.assign_character_to_job(character, 'Farmer')
node = graph.G.nodes[character]
def set_value(field, value):
    assert apply_attribute_change(character, graph, field, lambda _: value) is not None
for field, value in (('energy', 80), ('hunger_level', 0), ('wealth_money', 320),
                     ('social_wellbeing', 30), ('job_performance', 10)):
    set_value(field, value)
quest = {'id': 'badge-quest', 'name': 'Practice', 'type': 'skill', 'progress': 95,
         'target': 100, 'assigned_time': _ticks_ms(), 'reward': {'credits': 20, 'satisfaction': 0}}
controller.quest_system['active_quests'][character.uuid] = [quest]
for slot in range(9):
    controller.economic_simulation.advance(slot * WORK_INTERVAL)
    set_value('energy', 80)
    set_value('hunger_level', 0)
    work = WorkAction('Farmer', graph_manager=graph)
    assert controller._execute_single_action(character, work)
    assert node['work_shifts_completed'] == character.work_shifts_completed == slot + 1
    if slot == 0:
        assert node['wealth_money'] == 513.08 and quest['reward_paid']
        assert {'first_work', 'wealthy'} <= character.achievements
    assert 'diligent_worker' not in character.achievements
    assert not controller._execute_single_action(character, work)
    assert node['work_shifts_completed'] == slot + 1
assert character.work_action_count == 0
with TemporaryDirectory() as directory:
    path = Path(directory) / 'badges.json'
    assert controller.save_game_state(str(path))
    saved = json.loads(path.read_text())
    record = saved['characters'][str(character.uuid)]
    assert record['achievement_ids'] == sorted(character.achievements)
    assert record['work_shifts_completed'] == 9
    set_value('work_shifts_completed', 0)
    character.achievements = {'social_butterfly'}
    assert controller.load_game_state(str(path))
    assert node['work_shifts_completed'] == character.work_shifts_completed == 9
    assert {'first_work', 'wealthy', 'social_butterfly'} <= character.achievements
    character.achievements.discard('first_work')
    assert controller._execute_single_action(character, Action('Work at home', [], [], graph_manager=graph))
    assert 'first_work' not in character.achievements and 'diligent_worker' not in character.achievements
    controller.economic_simulation.advance(9 * WORK_INTERVAL)
    set_value('energy', 80)
    set_value('hunger_level', 0)
    tenth = WorkAction('Farmer', graph_manager=graph)
    assert controller._execute_single_action(character, tenth)
    assert node['work_shifts_completed'] == character.work_shifts_completed == 10
    assert {'first_work', 'diligent_worker'} <= character.achievements
    earned = set(character.achievements)
    assert not controller._execute_single_action(character, tenth)
    assert character.achievements == earned and node['work_shifts_completed'] == 10
    assert controller.load_game_state(str(path))
    assert node['work_shifts_completed'] == character.work_shifts_completed == 10
    assert character.achievements == earned
''')

    def test_catalog_loads_outside_checkout_and_rejects_unknown_roles(self):
        self.run_python('''
import os
import tempfile
import unittest
from tiny_jobs import JobManager
with tempfile.TemporaryDirectory() as outside:
    os.chdir(outside)
    manager = JobManager()
    assert manager.get_job_role_details(' farmer ').get_job_salary() == '$45,000'
    assert not manager.get_job_role('farm')
    with unittest.TestCase().assertRaisesRegex(ValueError, 'role'):
        manager.get_job_role_details('nonexistent job')
''')

    def test_application_assignment_and_leaving_use_graph_backed_job(self):
        self.run_world('''
from actions import JobSkill
from tiny_jobs import JobManager
manager = JobManager()
node = graph.G.nodes[character]
manager.leave_job(character)
unemployed = character.job
assert unemployed.get_job_name() == 'Unemployed' and node['job'] is unemployed
assert manager.get_character_job(character) is None
assert not manager.apply_for_job(character, 'not a role')['accepted']
unqualified = manager.apply_for_job(character, 'Farmer')
assert not unqualified['accepted'] and 'Crop management' in unqualified['missing_skills']
assert character.job is unemployed and node['job'] is unemployed
character.skills.add_skill(JobSkill('Crop management', 1, 'Farmer'))
character._mutate_scalar('education_credentials', lambda _: ('High school diploma',))
character._mutate_scalar('job_experience_hours', lambda _: {'Farmer': 2080})
preview = manager.apply_for_job(character, 'Farmer', auto_accept=False)
assert preview['qualified'] and not preview['accepted'] and node['job'] is unemployed
application = manager.apply_for_job(character, 'Farmer')
assigned = application['job']
assert application['accepted'] and assigned.get_job_name() == 'Farmer'
assert character.job is node['job'] is assigned
assert manager.assign_character_to_job(character, 'farmer') is assigned
assert manager.leave_job(character) is assigned
assert manager.leave_job(character) is None
assert manager.get_character_job(character) is None and node['job'] is character.job
''')

    def test_successful_shift_settles_each_effect_once(self):
        self.run_world('''
from actions import JobSkill
from tiny_jobs import JobManager
from unittest.mock import patch
manager = JobManager()
character.skills.add_skill(JobSkill('Crop management', 1, 'Farmer'))
manager.assign_character_to_job(character, 'Farmer')
character.set_wealth_money(10)
character.set_hunger_level(25)
character.set_job_performance(40)
character._mutate_scalar('energy', lambda _: 60)
node = graph.G.nodes[character]
with patch.object(graph, 'update_node_attribute', wraps=graph.update_node_attribute) as writes:
    outcome = manager.perform_job(character, action_name='WorkAtFarm')
assert outcome['success'], outcome
assert outcome['income'] == 173.08 and outcome['resource_output'] == {'food': 6}
assert outcome['hours_worked'] == 8 and outcome['energy_spent'] == 20
for field, value in dict(wealth_money=183.08, energy=40, hunger_level=45,
                         job_performance=44, work_goods={'food': 6},
                         job_experience_hours={'Farmer': 8}).items():
    assert getattr(character, field) == node[field] == value, field
    assert sum(call.args[1] == field for call in writes.call_args_list) == 1, field
assert character.skills is node['skills'] and character.skills.get('Crop management') == 2
assert node['work_shifts_completed'] == character.work_shifts_completed == 1
print({'job': 'Farmer', 'wages': 173.08, 'energy': [60, 40], 'hunger': [25, 45],
       'goods': {'food': 6}, 'shifts': 1})
''')

    def test_rejected_work_never_changes_job_or_settlement_fields(self):
        self.run_world('''
from actions import JobSkill
from tiny_jobs import JobManager
from unittest.mock import patch
manager = JobManager()
manager.leave_job(character)
node = graph.G.nodes[character]
with patch.object(graph, 'update_node_attribute', wraps=graph.update_node_attribute) as writes:
    assert not manager.perform_job(character, job='Farmer')['success']
    writes.assert_not_called()
character.skills.add_skill(JobSkill('Crop management', 1, 'Farmer'))
manager.assign_character_to_job(character, 'Farmer')
character._mutate_scalar('energy', lambda _: 60)
before = dict(node)
with patch.object(graph, 'update_node_attribute', wraps=graph.update_node_attribute) as writes:
    for kwargs in ({'job': 'Chef'}, {'action_name': 'unknown'}, {'hours_worked': 0},
                   {'hours_worked': True}, {'hours_worked': float('nan')}, {'hours_worked': 9}):
        assert not manager.perform_job(character, **kwargs)['success'], kwargs
    character.job.available = False
    assert 'unavailable' in manager.perform_job(character)['reason']
    assert 'unavailable' in manager.apply_for_job(character, character.job)['reason']
    character.job.available = True
    writes.assert_not_called()
assert node == before and character.skills.get('Crop management') == 1
character._mutate_scalar('energy', lambda _: 19)
with patch.object(graph, 'update_node_attribute', wraps=graph.update_node_attribute) as writes:
    outcome = manager.perform_job(character)
    assert not outcome['success'] and 'energy' in outcome['reason']
    writes.assert_not_called()
assert manager.perform_job(character, hours_worked=8)['success'] is False
''')

    def test_application_reads_the_authoritative_graph_skills(self):
        self.run_world('''
from actions import JobSkill
from tiny_characters import CharacterSkills
from tiny_jobs import JobManager
manager = JobManager()
manager.leave_job(character)
character.skills = CharacterSkills([])
skills = CharacterSkills([JobSkill('Crop management', 9, 'Farmer')])
graph.update_node_attribute(character, 'skills', skills)
character._mutate_scalar('education_credentials', lambda _: ('High school diploma',))
character._mutate_scalar('job_experience_hours', lambda _: {'Farmer': 2080})
outcome = manager.apply_for_job(character, 'Farmer', auto_accept=False)
assert outcome['qualified'] and outcome['matching_skills'] == ['Crop management'], outcome
assert manager.get_character_job(character) is None
assert graph.G.nodes[character]['skills'] is skills
''')

    def test_application_requires_both_credentials_and_relevant_experience(self):
        self.run_world('''
from actions import JobSkill
from tiny_jobs import JobManager
manager = JobManager()
manager.leave_job(character)
node = graph.G.nodes[character]
character.skills.add_skill(JobSkill('Crop management', 1, 'Farmer'))
character.education_credentials = ('High school diploma',)
character.job_experience_hours = {'Farmer': 2080}
graph.update_node_attribute(character, 'education_credentials', ())
graph.update_node_attribute(character, 'job_experience_hours', {'Baker': 10000})
denied = manager.apply_for_job(character, 'Farmer')
assert not denied['accepted'] and not denied['qualified'], denied
assert denied['missing_education'] and denied['missing_experience'], denied
assert manager.get_character_job(character) is None
graph.update_node_attribute(character, 'education_credentials', ('High school diploma',))
graph.update_node_attribute(character, 'job_experience_hours', {'Farmer': 2079, 'Baker': 10000})
denied = manager.apply_for_job(character, 'Farmer')
assert not denied['qualified'] and not denied['missing_education'] and denied['missing_experience'], denied
graph.update_node_attribute(character, 'job_experience_hours', {'Farmer': 2080})
accepted = manager.apply_for_job(character, 'Farmer')
assert accepted['accepted'] and node['job'] is character.job is accepted['job']
''')

    def test_catalog_prerequisites_honor_alternatives_and_combined_credentials(self):
        self.run_world('''
from actions import JobSkill
from tiny_jobs import JobManager
manager = JobManager()
def trial(role):
    skill = manager.get_job_role_details(role).job_skills[0]
    character.skills.add_skill(JobSkill(skill, 1, role))
    return manager.apply_for_job(character, role, auto_accept=False)
character._mutate_scalar('education_credentials', lambda _: ('High school diploma',))
character._mutate_scalar('job_experience_hours', lambda _: {'Pilot': 10400, 'Chef': 4160})
assert not trial('Pilot')['qualified'], 'A diploma alone cannot qualify a pilot'
character._mutate_scalar('education_credentials', lambda _: ('High school diploma', 'Commercial pilot license'))
assert trial('Pilot')['qualified']
assert trial('Chef')['qualified'], 'Relevant experience can substitute for a culinary degree'
character._mutate_scalar('education_credentials', lambda _: ('Bachelor’s degree in Marketing',))
character._mutate_scalar('job_experience_hours', lambda _: {'Baker': 10000, 'sales': 6239})
denied = trial('Account Manager')
assert not denied['qualified'] and not denied['missing_education'] and denied['missing_experience'], denied
character._mutate_scalar('job_experience_hours', lambda _: {'sales': 6240})
assert trial('Account Manager')['qualified']
''')

    def test_configured_prior_hours_remain_credited_after_a_shift(self):
        self.run_python('''
from actions import JobSkill
from tiny_gameplay_controller import GameplayController
from tiny_graph_manager import GraphManager
from tiny_jobs import JobManager
graph = GraphManager()
controller = GameplayController(graph, {
    'headless': True, 'memory': {'mode': 'basic'}, 'checkpoint': {'auto_enabled': False},
    'characters': {'count': 1, 'use_llm': False, 'use_custom': True,
        'character_data': [{'name': 'SeededWorker', 'job': 'Unemployed', 'energy': 60,
                            'education_credentials': ['High school diploma'],
                            'job_experience_hours': {' gardener ': 2072}}]},
})
try:
    character = next(iter(controller.characters.values()))
    character.skills.add_skill(JobSkill('Plant knowledge', 1, 'Gardener'))
    node = graph.G.nodes[character]
    assert node['education_credentials'] == ('High school diploma',), node['education_credentials']
    assert node['job_experience_hours'] == {' gardener ': 2072}, node['job_experience_hours']
    manager = JobManager()
    assert not manager.apply_for_job(character, 'Gardener')['qualified']
    manager.assign_character_to_job(character, 'Gardener')
    outcome = manager.perform_job(character)
    assert outcome['success'], outcome
    assert node['job_experience_hours'] == {'Gardener': 2080}, node['job_experience_hours']
    assert manager.apply_for_job(character, 'Gardener', auto_accept=False)['qualified']
finally:
    controller.close()
''')

    def test_gardener_shift_unlocks_and_persists_farmer_promotion(self):
        self.run_world('''
from actions import JobSkill
from tiny_jobs import JobManager
manager = JobManager()
manager.assign_character_to_job(character, 'Gardener')
character.skills.add_skill(JobSkill('Plant knowledge', 1, 'Gardener'))
character.skills.add_skill(JobSkill('Crop management', 1, 'Farmer'))
character._mutate_scalar('education_credentials', lambda _: ('High school diploma',))
character._mutate_scalar('job_experience_hours', lambda _: {'Gardener': 2072})
character._mutate_scalar('energy', lambda _: 60)
character.set_job_performance(66)
assert hasattr(manager, 'progress_career'), 'No career promotion entry point'
assert not manager.progress_career(character)['promoted']
shift = manager.perform_job(character)
assert shift['success'] and shift['income'] == 153.85, shift
node = graph.G.nodes[character]
before = dict(node)
preview = manager.progress_career(character, auto_promote=False)
assert not preview['promoted'] and preview['next_role'] == 'Farmer', preview
assert node == before and character.job is before['job']
graph.update_node_attribute(character, 'education_credentials', ())
assert not manager.progress_career(character)['promoted']
assert character.job is before['job']
graph.update_node_attribute(character, 'education_credentials', ('High school diploma',))
outcome = manager.progress_career(character)
assert outcome['promoted'] and outcome['salary_increase'] == 5000, outcome
assert JobManager().get_character_job(character) is node['job'] is character.job
assert character.job.get_job_name() == 'Farmer'
assert all(node[field] == before[field] for field in ('wealth_money', 'energy', 'job_experience_hours', 'work_goods'))
assert not manager.progress_career(character)['promoted']
assert not manager.perform_job(character)['success'], 'Promotion does not open another slot'
controller._stage_action_sequence(character, (Action('Wait', [], [], graph_manager=graph),))
controller.update_game_state(8)
shift = manager.perform_job(character)
assert shift['income'] == 173.08 and node['job_experience_hours'] == {'Gardener': 2080, 'Farmer': 8}
''')

    def test_career_checkpoint_restores_role_and_eligibility_state(self):
        self.run_world('''
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
from actions import JobSkill
from tiny_characters import CharacterSkills
from tiny_jobs import JobManager
manager = JobManager()
manager.assign_character_to_job(character, 'Farmer')
character._mutate_scalar('education_credentials', lambda _: ('High school diploma',))
character._mutate_scalar('job_experience_hours', lambda _: {'Gardener': 2080})
character._mutate_scalar('skills', lambda _: CharacterSkills([JobSkill('Crop management', 1, 'Farmer')]))
character.set_job_performance(70)
character.set_wealth_money(10)
character.set_hunger_level(25)
character._mutate_scalar('energy', lambda _: 60)
assert manager.perform_job(character)['success']
with TemporaryDirectory() as directory:
    path = Path(directory) / 'career.json'
    assert controller.save_game_state(str(path)), 'The real actor career did not serialize'
    saved = json.loads(path.read_text())
    assert saved['characters'][str(character.uuid)]['job'] == 'Farmer'
    assert str(character.uuid) in saved['quest_system']['active_quests']
    saved['characters'][str(uuid4())] = {'name': character.name, 'career': {'role': 'unknown role'}}
    path.write_text(json.dumps(saved))
    manager.leave_job(character)
    character._mutate_scalar('education_credentials', lambda _: ())
    character._mutate_scalar('job_experience_hours', lambda _: {})
    character._mutate_scalar('skills', lambda _: CharacterSkills([]))
    character.set_job_performance(20)
    character.set_wealth_money(0)
    character._mutate_scalar('work_goods', lambda _: {})
    assert controller.load_game_state(str(path)) and controller.load_game_state(str(path))
    assert character.uuid in controller.quest_system['active_quests']
    assert len(controller.characters) == 1 and controller.characters[character.uuid] is character
    saved['characters'][str(character.uuid)]['career']['role'] = 'unknown role'
    path.write_text(json.dumps(saved))
    assert not controller.load_game_state(str(path))
    saved['characters'][str(character.uuid)]['career']['role'] = 'Gardener'
    saved['statistics'] = 1
    path.write_text(json.dumps(saved))
    assert not controller.load_game_state(str(path))
node = graph.G.nodes[character]
assert node['job'] is character.job and character.job.get_job_name() == 'Farmer'
assert node['job_experience_hours'] == character.job_experience_hours == {'Gardener': 2080, 'Farmer': 8}
assert node['education_credentials'] == character.education_credentials == ('High school diploma',)
assert node['skills'] is character.skills and character.skills.get('Crop management') == 2
assert node['job_performance'] == character.job_performance == 74
assert node['wealth_money'] == character.wealth_money == 0
assert node['work_goods'] == character.work_goods == {}
assert node['work_shifts_completed'] == character.work_shifts_completed == 1
''')

    def test_failed_second_actor_career_restore_rolls_back_both_actors(self):
        self.run_world('''
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from tiny_jobs import JobManager
manager = JobManager()
other = Character('OtherWorker', 30, job='Unemployed', graph_manager=graph,
                  gametime_manager=controller.gametime_manager, memory_mode='basic',
                  personality_traits=character.personality_traits.to_dict())
controller.characters[other.uuid] = other
actors = (character, other)
for actor in actors:
    manager.assign_character_to_job(actor, 'Farmer')
with TemporaryDirectory() as directory:
    path = str(Path(directory) / 'careers.json')
    assert controller.save_game_state(path)
    for actor in actors:
        manager.leave_job(actor)
    before = [(dict(graph.G.nodes[actor]), dict(vars(actor))) for actor in actors]
    update = graph.update_node_attribute
    written = []
    def fail_on_second_actor(identifier, attribute, value):
        written.append((identifier, attribute))
        update(identifier, attribute, value)
        if identifier is other and attribute == 'skills':
            raise RuntimeError('storage failed for second actor')
    with patch.object(graph, 'update_node_attribute', side_effect=fail_on_second_actor):
        assert not controller.load_game_state(path)
    assert (character, 'job') in written and (other, 'skills') in written, written
    for actor, (node_before, actor_before) in zip(actors, before):
        assert graph.G.nodes[actor] == node_before and vars(actor) == actor_before, actor.name
        assert actor.job is node_before['job']
''')

    def test_work_advances_graph_skills_without_overwriting_progress(self):
        self.run_world('''
from actions import JobSkill
from tiny_characters import CharacterSkills
from tiny_jobs import JobManager
manager = JobManager()
manager.assign_character_to_job(character, 'Farmer')
character._mutate_scalar('energy', lambda _: 60)
character.skills = CharacterSkills([JobSkill('Crop management', 1, 'Farmer')])
prior = CharacterSkills([JobSkill('Crop management', 9, 'Farmer')])
graph.update_node_attribute(character, 'skills', prior)
outcome = manager.perform_job(character)
assert outcome['success'], outcome
assert prior.get('Crop management') == 9
assert character.skills is graph.G.nodes[character]['skills']
assert character.skills.get('Crop management') == 10, character.skills.items()
''')

    def test_write_failure_rolls_back_the_whole_work_attempt(self):
        self.run_world('''
from actions import JobSkill
from tiny_jobs import JobManager
from unittest.mock import patch
manager = JobManager()
character.skills.add_skill(JobSkill('Crop management', 1, 'Farmer'))
manager.assign_character_to_job(character, 'Farmer')
character._mutate_scalar('energy', lambda _: 60)
node = graph.G.nodes[character]
before_node, before_character = dict(node), dict(vars(character))
update = graph.update_node_attribute
attempts = []
def interrupted(identifier, field, value):
    attempts.append(field)
    update(identifier, field, value)
    if field == 'work_goods':
        raise RuntimeError('storage error during goods commit')
with patch.object(graph, 'update_node_attribute', side_effect=interrupted):
    outcome = manager.perform_job(character)
assert not outcome['success'], outcome
assert 'wealth_money' in attempts and 'work_goods' in attempts, attempts
assert node == before_node and vars(character) == before_character
assert not any(stack.name == 'Farm Produce' for stack in character.inventory.food_items)
assert node['last_work_slot'] == -1
assert manager.perform_job(character)['success']
assert node['work_shifts_completed'] == 1 and node['work_goods'] == {'food': 6}
assert not manager.perform_job(character)['success']
controller._stage_action_sequence(character, (Action('Wait', [], [], graph_manager=graph),))
controller.update_game_state(8)
assert manager.perform_job(character)['success']
assert node['work_shifts_completed'] == 2 and node['work_goods'] == {'food': 12}
''')
