"""Phase 6 work against the real Character, catalog, and action executor."""
from tests import test_goap_graph_contracts
from tests.test_graph_initialization import FreshPythonTestCase


class TestJobSettlement(FreshPythonTestCase):
    run_world = test_goap_graph_contracts.TestSupportedPlannerPrimitives.run_world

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
outcome = manager.apply_for_job(character, 'Farmer', auto_accept=False)
assert outcome['qualified'] and outcome['matching_skills'] == ['Crop management'], outcome
assert manager.get_character_job(character) is None
assert graph.G.nodes[character]['skills'] is skills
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
assert manager.perform_job(character)['success']
assert node['work_shifts_completed'] == 1 and node['work_goods'] == {'food': 6}
assert manager.perform_job(character)['success']
assert node['work_shifts_completed'] == 2 and node['work_goods'] == {'food': 12}
''')
