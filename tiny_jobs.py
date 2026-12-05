import json
import logging
import math
import re
from copy import copy
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path


JOB_ROLE_CATALOG = Path(__file__).resolve().with_name('job_roles.json')


@dataclass(frozen=True)
class JobShift:
    name: str
    goods: tuple[tuple[str, int], ...] = ()
    services: tuple[tuple[str, int], ...] = ()
    hours: int = 8
    energy_cost: int = 20  # Native need units (0–100).
    hunger_cost: int = 20
    performance_gain: int = 4


_FARM_SHIFT = JobShift('WorkAtFarm', goods=(('food', 6),))
_MEAL_SHIFT = JobShift('PrepareMeals', goods=(('food', 4),), services=(('hospitality', 2),))
_WORK_SHIFTS = {
    'Farmer': _FARM_SHIFT,
    'Gardener': _FARM_SHIFT,
    'Chef': _MEAL_SHIFT,
    'Baker': _MEAL_SHIFT,
    'Teacher': JobShift('TeachVillagers', services=(('education', 4),)),
}


class JobRoles:
    def __init__(
        self,
        job_name,
        job_title,
        job_description,
        job_salary,
        job_skills,
        job_education,
        req_job_experience,
        job_motives,
        location=None,
    ):
        self.job_name = self.set_job_name(job_name)
        self.job_title = job_title
        self.job_description = self.set_job_description(job_description)
        self.job_salary = self.set_job_salary(job_salary)
        self.job_skills = self.set_job_skills(job_skills)
        self.job_education = self.set_job_education(job_education)
        self.req_job_experience = self.set_job_experience(req_job_experience)
        self.job_motives = self.set_job_motives(job_motives)
        self.location = location

    def __repr__(self):
        return f"JobRoles({self.job_name}, {self.job_description}, {self.job_salary}, {self.job_skills}, {self.job_education}, {self.req_job_experience}, {self.job_motives})"

    def __str__(self):
        return f"JobRoles with name {self.job_name}, description {self.job_description}, salary {self.job_salary}, skills {self.job_skills}, education {self.job_education}, experience {self.req_job_experience}, motives {self.job_motives}."

    def __eq__(self, other):
        if not isinstance(other, JobRoles):
            return False
        return (
            self.job_name == other.job_name
            and self.job_description == other.job_description
            and self.job_salary == other.job_salary
            and self.job_skills == other.job_skills
            and self.job_education == other.job_education
            and self.req_job_experience == other.req_job_experience
            and self.job_motives == other.job_motives
        )

    def hash_nested_list(self, obj):
        try:
            if isinstance(obj, list):
                return tuple(self.hash_nested_list(item) for item in obj)
            elif isinstance(obj, dict):
                return tuple(
                    (key, self.hash_nested_list(value)) for key, value in obj.items()
                )
            elif isinstance(obj, set):
                return frozenset(self.hash_nested_list(item) for item in obj)
            elif isinstance(obj, tuple):
                return tuple(self.hash_nested_list(item) for item in obj)
            elif hasattr(obj, "__hash__") and callable(getattr(obj, "__hash__")):
                # Test if the object can be hashed without raising an error
                try:
                    hash(obj)
                    return obj
                except TypeError:
                    if hasattr(obj, "__dict__"):
                        return tuple(
                            (key, self.hash_nested_list(value))
                            for key, value in obj.__dict__.items()
                        )
                    else:
                        # If the object is not hashable and has no __dict__, return its id or a string representation
                        return id(obj)
            elif hasattr(obj, "__dict__"):  # For custom objects without __hash__ method
                return tuple(
                    (key, self.hash_nested_list(value))
                    for key, value in obj.__dict__.items()
                )
            else:
                return obj
        except Exception as e:
            logging.error(f"Error hashing object: {e}")
            return None

    def __hash__(self):
        return hash(
            tuple(
                [
                    self.job_name,
                    self.job_description,
                    self.job_salary,
                    tuple(self.job_skills),
                    self.job_education,
                    self.req_job_experience,
                    tuple(self.job_motives),
                ]
            )
        )

    def get_job_name(self):
        return self.job_name

    def set_job_name(self, job_name):
        # Warning: Name MUST be unique! Check for duplicates before setting.

        self.job_name = job_name
        return self.job_name

    def get_job_description(self):
        return self.job_description

    def set_job_description(self, job_description):
        self.job_description = job_description
        return self.job_description

    def get_job_salary(self):
        return self.job_salary

    def set_job_salary(self, job_salary):
        self.job_salary = job_salary
        return self.job_salary

    def get_job_skills(self):
        return self.job_skills

    def set_job_skills(self, job_skills):
        self.job_skills = job_skills
        return self.job_skills

    def get_job_education(self):
        return self.job_education

    def set_job_education(self, job_education):
        self.job_education = job_education
        return self.job_education

    def get_job_experience(self):
        return self.req_job_experience

    def set_job_experience(self, req_job_experience):
        self.req_job_experience = req_job_experience
        return self.req_job_experience

    def get_job_motives(self):
        return self.job_motives

    def set_job_motives(self, job_motives):
        self.job_motives = job_motives
        return self.job_motives

    def to_dict(self):
        return {
            "name": self.job_name,
            "description": self.job_description,
            "salary": self.job_salary,
            "skills": self.job_skills,
            "education": self.job_education,
            "experience": self.req_job_experience,
            "motives": self.job_motives,
        }


class JobRules:
    def __init__(self):
        with JOB_ROLE_CATALOG.open(encoding='utf-8') as source:
            job_roles = json.load(source)
        # Use exactly the parser's accepted matches for diagnostics, too.
        # E.g. Customer Service legitimately contains Customer Service Representative.
        entries = [
            (role, key, data)
            for role, contents in job_roles["jobs"].items()
            for key, data in contents.items()
            if isinstance(data, dict)
            and (role.lower() in key.lower() or key.lower() in role.lower())
        ]
        self.ValidJobRoles = [
            JobRoles(key, data['title'], data['description'], data['salary'], data['skills'],
                     data['education'], data['experience'], data['associated character motives'])
            for _, key, data in entries
        ]
        job_count = len(job_roles["jobs"])
        if job_count != len(entries):
            logging.error(
                "Not all job roles parsed correctly, counted %s but parsed %s",
                job_count, len(entries),
            )
            missing = [role for role in job_roles["jobs"]
                       if not any(candidate == role for candidate, _, _ in entries)]
            if missing:
                logging.error("Missing job roles: %s", missing)
        logging.debug("Valid job roles: %s", self.ValidJobRoles)

    def __repr__(self):
        return f"JobRules({self.ValidJobRoles})"

    def __str__(self):
        return f"JobRules with valid job roles {self.ValidJobRoles}."

    def __eq__(self, other):
        if not isinstance(other, JobRules):
            if isinstance(other, list):
                return self.ValidJobRoles == other
            else:
                return False
        return self.ValidJobRoles == other.ValidJobRoles

    def check_job_role_validity(self, job_role: JobRoles):
        if job_role in self.ValidJobRoles:
            return True
        else:
            return False

    def check_job_name_validity(self, job_name: str):
        for job_role in self.ValidJobRoles:
            if (
                job_role.get_job_name() == job_name
                or job_name in job_role.get_job_name()
                or job_role.get_job_name() in job_name
                or job_name.lower() == job_role.job_title.lower()
                or job_role.job_title.lower() in job_name.lower()
                or job_name.lower() in job_role.job_title.lower()
            ):

                return True
        return False


# Job class is a subclass of JobRoles and inherits from it
class Job(JobRoles):
    def __init__(
        self,
        job_name,
        job_description,
        job_salary,
        job_skills,
        job_education,
        req_job_experience,
        job_motives,
        job_title="",
        location=None,
    ):
        super().__init__(
            job_name,
            job_title,
            job_description,
            job_salary,
            job_skills,
            job_education,
            req_job_experience,
            job_motives,
            location,
        )
        # Warning: Name MUST be unique! Check for duplicates before setting.

        self.job_name = job_name
        self.job_description = job_description
        self.job_salary = job_salary
        self.job_skills = job_skills
        self.job_education = job_education
        self.req_job_experience = req_job_experience
        self.job_motives = job_motives
        self.available = True
        self.job_title = job_title
        self.location = location

    def __repr__(self):
        return f"Job({self.job_name}, {self.job_description}, {self.job_salary}, {self.job_skills}, {self.job_education}, {self.req_job_experience}, {self.job_motives})"

    def __str__(self):
        return f"Job with name {self.job_name}, description {self.job_description}, salary {self.job_salary}, skills {self.job_skills}, education {self.job_education}, experience {self.req_job_experience}, motives {self.job_motives}."

    def __eq__(self, other):
        if not isinstance(other, Job) or not isinstance(other, JobRoles):
            return False
        return (
            self.job_name == other.job_name
            and self.job_description == other.job_description
            and self.job_salary == other.job_salary
            and self.job_skills == other.job_skills
            and self.job_education == other.job_education
            and self.req_job_experience == other.req_job_experience
            and self.job_motives == other.job_motives
            and self.available == other.available
            and self.job_title == other.job_title
            and self.location == other.location
        )

    def hash_nested_list(self, obj):
        try:
            if isinstance(obj, list):
                return tuple(self.hash_nested_list(item) for item in obj)
            elif isinstance(obj, dict):
                return tuple(
                    (key, self.hash_nested_list(value)) for key, value in obj.items()
                )
            elif isinstance(obj, set):
                return frozenset(self.hash_nested_list(item) for item in obj)
            elif isinstance(obj, tuple):
                return tuple(self.hash_nested_list(item) for item in obj)
            elif hasattr(obj, "__hash__") and callable(getattr(obj, "__hash__")):
                # Test if the object can be hashed without raising an error
                try:
                    hash(obj)
                    return obj
                except TypeError:
                    if hasattr(obj, "__dict__"):
                        return tuple(
                            (key, self.hash_nested_list(value))
                            for key, value in obj.__dict__.items()
                        )
                    else:
                        # If the object is not hashable and has no __dict__, return its id or a string representation
                        return id(obj)
            elif hasattr(obj, "__dict__"):  # For custom objects without __hash__ method
                return tuple(
                    (key, self.hash_nested_list(value))
                    for key, value in obj.__dict__.items()
                )
            else:
                return obj
        except Exception as e:
            logging.error(f"Error hashing object: {e}")
            return None

    def __hash__(self):
        def make_hashable(obj):
            if isinstance(obj, dict):
                return tuple(sorted((k, make_hashable(v)) for k, v in obj.items()))
            elif isinstance(obj, list):
                return tuple(make_hashable(e) for e in obj)
            elif isinstance(obj, set):
                return frozenset(make_hashable(e) for e in obj)
            return obj

        return hash(
            tuple(
                [
                    self.job_name,
                    self.job_description,
                    self.job_salary,
                    make_hashable(self.job_skills),
                    self.job_education,
                    self.req_job_experience,
                    make_hashable(self.job_motives),
                    self.available,
                    self.job_title,
                    make_hashable(self.location),
                ]
            )
        )

    def get_job_name(self):
        return self.job_name

    def set_job_name(self, job_name):
        # Warning: Name MUST be unique! Check for duplicates before setting.

        self.job_name = job_name
        return self.job_name

    def get_job_description(self):
        return self.job_description

    def set_job_description(self, job_description):
        self.job_description = job_description
        return self.job_description

    def get_job_salary(self):
        return self.job_salary

    def set_job_salary(self, job_salary):
        self.job_salary = job_salary
        return self.job_salary

    def get_job_skills(self):
        return self.job_skills

    def set_job_skills(self, job_skills):
        self.job_skills = job_skills
        return self.job_skills

    def get_job_education(self):
        return self.job_education

    def set_job_education(self, job_education):
        self.job_education = job_education
        return self.job_education

    def to_dict(self):
        return {
            "name": self.job_name,
            "description": self.job_description,
            "salary": self.job_salary,
            "skills": self.job_skills,
            "education": self.job_education,
            "experience": self.req_job_experience,
            "motives": self.job_motives,
        }


class JobManager:
    def __init__(self):
        self.job_rules = JobRules()

    def __repr__(self):
        return f"JobManager({self.job_rules})"

    def __str__(self):
        return f"JobManager with job rules {self.job_rules}."

    def __eq__(self, other):
        if not isinstance(other, JobManager):
            return False
        return self.job_rules == other.job_rules

    def get_job_rules(self):
        return self.job_rules

    def set_job_rules(self, job_rules):
        self.job_rules = job_rules
        return self.job_rules

    def get_job_role(self, job_name: str):
        try:
            self.get_job_role_details(job_name)
        except ValueError:
            return False
        return True

    def get_job_role_details(self, job_name: str):
        if not isinstance(job_name, str) or not (key := job_name.strip().casefold()):
            raise ValueError(f'Invalid job role: {job_name!r}')
        roles = self.job_rules.ValidJobRoles
        matches = [role for role in roles if role.get_job_name().casefold() == key]
        if not matches:
            matches = [role for role in roles if role.job_title.casefold() == key]
        if len(matches) != 1:
            raise ValueError(f'Unknown or ambiguous job role: {job_name!r}')
        return matches[0]

    @staticmethod
    def _actor_state(character):
        from actions import resolve_registered_actor

        manager = character.graph_manager
        resolve_registered_actor(manager, character)
        return manager.G.nodes[manager.resolve_node(character, 'character')]

    def get_character_job(self, character):
        job = self._actor_state(character)['job']
        if isinstance(job, JobRoles) and job.get_job_name() != 'Unemployed':
            return job
        return None

    def _work_role(self, job):
        if isinstance(job, Job) and not job.available:
            raise ValueError(f'Job role is unavailable: {job.get_job_name()}')
        role = self.get_job_role_details(job.get_job_name() if isinstance(job, JobRoles) else job)
        if role.get_job_name() == 'Unemployed':
            raise ValueError('Unemployed is not an assignable job role')
        return role

    @staticmethod
    def _matching_skills(skills, role):
        actual = {name.casefold() for name, level in skills.items() if level > 0}
        return [name for name in role.job_skills if name.casefold() in actual]

    def apply_for_job(self, character, job, *, auto_accept=True):
        state = self._actor_state(character)
        try:
            role = self._work_role(job)
        except ValueError as error:
            return {'accepted': False, 'qualified': False, 'job': None, 'reason': str(error)}
        # Freshly registered characters may not yet have a graph skills field.
        matching = self._matching_skills(state.get('skills', character.skills), role)
        # The catalog expresses education and prior experience as free text.
        # The starter can evaluate known skills without inventing credentials.
        qualified = not role.job_skills or bool(matching)
        assigned = self.assign_character_to_job(character, role) if qualified and auto_accept else None
        return {'accepted': assigned is not None, 'qualified': qualified, 'job': assigned,
                'matching_skills': matching,
                'missing_skills': [name for name in role.job_skills if name not in matching]}

    def assign_character_to_job(self, character, job):
        """Assign a catalog role explicitly, bypassing application screening."""
        role = self._work_role(job)
        current = self.get_character_job(character)
        if isinstance(current, Job) and current.available and current.job_name == role.job_name:
            return current
        assigned = Job(role.job_name, role.job_description, role.job_salary, list(role.job_skills),
                       role.job_education, role.req_job_experience, list(role.job_motives),
                       job_title=role.job_title, location=role.location)
        return character.set_job(assigned)

    def leave_job(self, character):
        current = self.get_character_job(character)
        if current is not None:
            character.set_job(self.get_job_role_details('Unemployed'))
        return current

    @staticmethod
    def _shift_wages(role, hours):
        # The catalog uses annual salaries, including a labeled unpaid role.
        salary = re.fullmatch(r'\$([\d,]+)(?: \(unpaid position\))?', str(role.job_salary))
        if not salary:
            raise ValueError(f'Invalid salary for job role {role.job_name}')
        annual = Decimal(salary[1].replace(',', ''))
        return float(round(annual * hours / (8 * 260), 2))

    def perform_job(self, character, job=None, action_name=None, hours_worked=None):
        """Execute one supported shift without routing through legacy Work effects."""
        from actions import Action, Condition
        from tiny_characters import CharacterSkills

        state = self._actor_state(character)
        active_job = self.get_character_job(character)
        if active_job is None:
            return {'success': False, 'reason': 'Character has no assigned job'}
        try:
            role = self._work_role(active_job)
            if job is not None and self._work_role(job).job_name != role.job_name:
                raise ValueError('Requested job role does not match the assignment')
            shift = _WORK_SHIFTS.get(role.job_name)
            if shift is None or (action_name is not None and action_name != shift.name):
                raise ValueError('Requested work action is unavailable for this role')
            if hours_worked is not None and (
                type(hours_worked) not in (int, float) or hours_worked != shift.hours
            ):
                raise ValueError(f'{shift.name} requires a {shift.hours}-hour shift')
            if not math.isfinite(state['energy']) or state['energy'] < shift.energy_cost:
                raise ValueError('Not enough energy for this work shift')
            wages = self._shift_wages(role, shift.hours)
        except (TypeError, ValueError) as error:
            return {'success': False, 'reason': str(error)}

        def increments(field, entries):
            totals = dict(state.get(field, {}))
            for name, quantity in entries:
                totals[name] = totals.get(name, 0) + quantity
            return totals

        changes = {
            'wealth_money': f"set:{round(state['wealth_money'] + wages, 2)}",
            'energy': -shift.energy_cost,
            'hunger_level': shift.hunger_cost,
            'job_performance': shift.performance_gain,
            'job_experience_hours': increments('job_experience_hours', ((role.job_name, shift.hours),)),
            'work_shifts_completed': 1,
        }
        if shift.goods:
            changes['work_goods'] = increments('work_goods', shift.goods)
        if shift.services:
            changes['work_services'] = increments('work_services', shift.services)
        current_skills = state.get('skills', character.skills)
        matching = {name.casefold() for name in self._matching_skills(current_skills, role)}
        if matching:
            skills = [copy(skill) for skill in current_skills.get_skills()]
            for skill in skills:
                if skill.name.casefold() in matching:
                    skill.level += 1
            changes['skills'] = CharacterSkills(skills)
        action = Action(shift.name, [Condition('Enough energy', 'energy', character,
                                                shift.energy_cost, 'ge')],
                        [{'targets': ['initiator'], 'attribute': field, 'change_value': value}
                         for field, value in changes.items()], cost=shift.hours,
                        initiator=character, graph_manager=character.graph_manager)
        if not action.execute_atomic_for_actor(character, character.graph_manager):
            return {'success': False, 'reason': 'Work effects did not settle'}
        return {'success': True, 'job_name': role.job_name, 'action': shift.name,
                'income': wages, 'hours_worked': shift.hours, 'energy_spent': shift.energy_cost,
                'resource_output': dict(shift.goods), 'service_output': dict(shift.services)}

    def get_job_role_skills(self, job_name: str):
        job_role = self.get_job_role_details(job_name)
        return job_role.get_job_skills()

    def get_job_role_education(self, job_name: str):
        job_role = self.get_job_role_details(job_name)
        return job_role.get_job_education()

    def get_job_role_experience(self, job_name: str):
        job_role = self.get_job_role_details(job_name)
        return job_role.get_job_experience()

    def get_job_role_motives(self, job_name: str):
        job_role = self.get_job_role_details(job_name)
        return job_role.get_job_motives()

    def get_job_role_salary(self, job_name: str):
        job_role = self.get_job_role_details(job_name)
        return job_role.get_job_salary()

    def get_job_role_description(self, job_name: str):
        job_role = self.get_job_role_details(job_name)
        return job_role.get_job_description()

    def get_all_job_roles(self):
        return self.job_rules.ValidJobRoles

    def get_all_job_role_names(self):
        job_role_names = []
        for job_role in self.job_rules.ValidJobRoles:
            job_role_names.append(job_role.get_job_name())
        return job_role_names

    def get_all_job_role_skills(self):
        job_role_skills = {}
        for job_role in self.job_rules.ValidJobRoles:
            job_role_skills[job_role.get_job_name()] = job_role.get_job_skills()
