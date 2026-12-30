import json
import logging
import math
import re
from collections.abc import Mapping
from contextlib import nullcontext
from copy import copy
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path


JOB_ROLE_CATALOG = Path(__file__).resolve().with_name('job_roles.json')
WORK_HOURS_PER_YEAR = 8 * 260

# Directed catalog career paths, not a search for arbitrary higher salaries.
_PROMOTION_TARGETS = {'Gardener': 'Farmer', 'Tutor': 'Teacher'}
_PROMOTION_PERFORMANCE = 70
_PROMOTION_ROLE_HOURS = 40


def _credential_key(value):
    value = re.sub(r"['’\".]", '', value.casefold())
    value = re.sub(r'\b(bachelor|master|associate)s\b', r'\1', value)
    return ' '.join(re.sub(r'[^a-z0-9]+', ' ', value).split())


# Simple catalog requirements match a credential by name. These compound
# requirements use explicit alternatives rather than guessing equivalency.
_EDUCATION_OPTIONS = {
    'high school diploma or equivalent': (('high school diploma',), ('ged',)),
    'high school diploma or culinary degree': (('high school diploma',), ('culinary degree',)),
    'culinary degree or equivalent experience': (('culinary degree',),),
    'high school diploma and commercial pilot license': (('high school diploma', 'commercial pilot license'),),
    'high school diploma or associate degree': (('high school diploma',), ('associate degree',)),
    'associate degree or apprenticeship': (('associate degree',), ('apprenticeship',)),
    'apprenticeship or vocational training': (('apprenticeship',), ('vocational training',)),
    'vocational training or apprenticeship': (('vocational training',), ('apprenticeship',)),
    'master degree or phd': (('master degree',), ('phd',)),
    'professional degree in architecture barch or march': (('barch',), ('march',), ('professional degree in architecture',)),
    'medical degree md or doctor of osteopathic medicine do': (('md',), ('do',), ('medical degree',), ('doctor of osteopathic medicine',)),
    'juris doctor jd degree': (('jd',), ('juris doctor',)),
    'bachelor of science in nursing bsn': (('bsn',), ('bachelor of science in nursing',)),
    'bachelor degree in business marketing': (('bachelor degree in business',), ('bachelor degree in marketing',)),
    'bachelor degree in journalism or communications': (('bachelor degree in journalism',), ('bachelor degree in communications',)),
    'bachelor degree in english journalism or communications': tuple(
        (f'bachelor degree in {field}',) for field in ('english', 'journalism', 'communications')),
}


def normalize_education_credentials(credentials):
    if not isinstance(credentials, (list, tuple)) or any(
            not isinstance(item, str) or not _credential_key(item) for item in credentials):
        raise ValueError('Education credentials must be a list of non-empty credential names')
    return tuple(credentials)


def normalize_job_experience_hours(experience):
    if not isinstance(experience, Mapping) or any(
            not isinstance(key, str) or not key.strip() or type(hours) not in (int, float)
            or not 0 <= hours < math.inf for key, hours in experience.items()):
        raise ValueError('Job experience must map role or work-area names to finite non-negative hours')
    return dict(experience)


def _experience_requirement(role):
    """Use the lower bound of the catalog range, in the same hours as shifts."""
    requirement = role.req_job_experience.strip().casefold()
    if requirement.startswith(('varies', 'variable')):
        return 0, ()
    match = re.fullmatch(r'(\d+)(?:\s*-\s*\d+|\+)?\s+years?(?:\s+(?:in|of)\s+(.+))?', requirement)
    if not match:
        return None, ()
    context = re.sub(r'\s+or equivalent$', '', match[2] or '')
    areas = tuple(re.sub(r'\s+experience$', '', area) for area in context.split(' or ') if area)
    return int(match[1]) * WORK_HOURS_PER_YEAR, areas


def _experience_for(experience, keys):
    by_key = {}
    for name, hours in experience.items():
        key = _credential_key(name)
        by_key[key] = max(hours, by_key.get(key, 0))
    return sum(by_key.get(key, 0) for key in {_credential_key(name) for name in keys})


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
        job = self._actor_state(character).get('job')
        if isinstance(job, str):
            job = self.get_job_role_details(job)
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

    def _job_fit(self, character, state, role):
        matching = self._matching_skills(state.get('skills', character.skills), role)
        minimum, areas = _experience_requirement(role)
        transfer = (source for source, target in _PROMOTION_TARGETS.items() if target == role.job_name)
        try:
            experience = normalize_job_experience_hours(state.get('job_experience_hours', {}))
            relevant_hours = _experience_for(experience, (role.job_name, *areas, *transfer))
            enough_experience = minimum is not None and relevant_hours >= minimum
        except ValueError:
            relevant_hours, enough_experience = 0, False

        education = _credential_key(role.job_education)
        minimum_education = education.removesuffix(' or related field')
        options = _EDUCATION_OPTIONS.get(minimum_education, ((minimum_education,),))
        try:
            credentials = {_credential_key(item) for item in
                           normalize_education_credentials(state.get('education_credentials', ()))}
            enough_education = (education == 'varies' or any(credentials.issuperset(option) for option in options)
                                or (education == 'culinary degree or equivalent experience' and enough_experience))
        except ValueError:
            enough_education = False
        return {
            'qualified': (not role.job_skills or bool(matching)) and enough_education and enough_experience,
            'matching_skills': matching,
            'missing_skills': [name for name in role.job_skills if name not in matching],
            'missing_education': None if enough_education else role.job_education,
            'missing_experience': None if enough_experience else role.req_job_experience,
            'relevant_experience_hours': relevant_hours,
            'minimum_experience_hours': minimum,
        }

    def apply_for_job(self, character, job, *, auto_accept=True):
        state = self._actor_state(character)
        try:
            role = self._work_role(job)
        except ValueError as error:
            return {'accepted': False, 'qualified': False, 'job': None, 'reason': str(error)}
        fit = self._job_fit(character, state, role)
        assigned = self.assign_character_to_job(character, role) if fit['qualified'] and auto_accept else None
        return {'accepted': assigned is not None, 'job': assigned, **fit}

    def assign_character_to_job(self, character, job):
        """Assign a catalog role explicitly, bypassing application screening."""
        role = self._work_role(job)
        current = self.get_character_job(character)
        if isinstance(current, Job) and current.available and current.job_name == role.job_name:
            return current
        return character.set_job(self._job_instance(role))

    @staticmethod
    def _job_instance(role):
        return Job(role.job_name, role.job_description, role.job_salary, list(role.job_skills),
                   role.job_education, role.req_job_experience, list(role.job_motives),
                   job_title=role.job_title, location=role.location)

    def leave_job(self, character):
        current = self.get_character_job(character)
        if current is not None:
            character.set_job(self.get_job_role_details('Unemployed'))
        return current

    def progress_career(self, character, *, auto_promote=True):
        """Preview or accept a catalog promotion without settling another shift."""
        state = self._actor_state(character)
        current = self.get_character_job(character)
        if current is None:
            return {'promoted': False, 'reason': 'Character has no assigned job'}
        try:
            source = self._work_role(current)
            target_name = _PROMOTION_TARGETS.get(source.job_name)
            if target_name is None:
                return {'promoted': False, 'reason': 'No promotion path for this role'}
            target = self._work_role(target_name)
            history = normalize_job_experience_hours(state.get('job_experience_hours', {}))
            salary_increase = self._annual_salary(target) - self._annual_salary(source)
        except ValueError as error:
            return {'promoted': False, 'reason': str(error)}
        performance = state['job_performance']
        if (type(performance) not in (int, float) or not _PROMOTION_PERFORMANCE <= performance <= 100
                or _experience_for(history, (source.job_name,)) < _PROMOTION_ROLE_HOURS
                or salary_increase <= 0):
            return {'promoted': False, 'reason': 'Promotion requires stronger performance, role experience, and higher pay'}
        fit = self._job_fit(character, state, target)
        if not fit['qualified']:
            return {'promoted': False, 'reason': 'Promotion requirements not met', **fit}
        job = self.assign_character_to_job(character, target) if auto_promote else None
        return {'promoted': job is not None, 'previous_job': source.job_name,
                'next_role': target.job_name, 'job': job, 'salary_increase': float(salary_increase)}

    def career_checkpoint(self, character):
        from actions import ActionSkill, JobSkill

        state = self._actor_state(character)
        job = self.get_character_job(character)
        skills = []
        for skill in state.get('skills', character.skills).get_skills():
            record = {'name': skill.name, 'level': skill.level}
            if isinstance(skill, JobSkill):
                record['job'] = skill.job.get_job_name() if isinstance(skill.job, JobRoles) else skill.job
            elif isinstance(skill, ActionSkill):
                record['action'] = getattr(skill.action, 'name', skill.action)
            skills.append(record)
        return {'version': 1, 'role': job.job_name if job else 'Unemployed',
                'available': getattr(job, 'available', True), 'skills': skills,
                'education_credentials': state.get('education_credentials', ()),
                'job_experience_hours': state.get('job_experience_hours', {}),
                'job_performance': state['job_performance']}

    def career_state_from_record(self, record):
        """Validate a v1 career record and build independent runtime values."""
        from actions import ActionSkill, JobSkill, Skill
        from tiny_characters import CharacterSkills

        if not isinstance(record, dict) or type(record.get('version')) is not int or record['version'] != 1:
            raise ValueError('Unsupported career checkpoint')
        role = None if record['role'] is None else self.get_job_role_details(record['role'])
        if type(record['available']) is not bool:
            raise ValueError('Invalid career availability flag')
        job = role if role is None or role.job_name == 'Unemployed' else self._job_instance(role)
        if isinstance(job, Job):
            job.available = record['available']
        performance = record['job_performance']
        if type(performance) not in (int, float) or not 0 <= performance <= 100:
            raise ValueError('Invalid checkpoint job performance')
        changes = {
            'job': job, 'job_performance': performance,
            'education_credentials': normalize_education_credentials(record['education_credentials']),
            'job_experience_hours': normalize_job_experience_hours(record['job_experience_hours']),
        }
        if not isinstance(record['skills'], list):
            raise ValueError('Invalid checkpoint skills')
        skills = []
        for skill in record['skills']:
            name, level = skill['name'], skill['level']
            if (not isinstance(name, str) or not name.strip() or type(level) not in (int, float)
                    or not 0 <= level < math.inf):
                raise ValueError('Invalid checkpoint skill')
            contexts = [key for key in ('job', 'action') if key in skill]
            if len(contexts) > 1 or any(not isinstance(skill[key], str) for key in contexts):
                raise ValueError('Invalid checkpoint skill context')
            if 'job' in contexts:
                skills.append(JobSkill(name, level, skill['job']))
            elif 'action' in contexts:
                skills.append(ActionSkill(name, level, skill['action']))
            else:
                skills.append(Skill(name, level))
        changes['skills'] = CharacterSkills(skills)
        return changes

    def prepare_career_restore(self, character, record):
        """Validate a checkpoint and prepare an atomic replacement for this actor."""
        from actions import Action

        if isinstance(record, dict) and 'role' in record and record['role'] is None:
            raise ValueError('Invalid job role: None')
        changes = self.career_state_from_record(record)
        changes['job_performance'] = f"set:{changes['job_performance']}"
        return Action('Restore Career', [], [
            {'targets': ['initiator'], 'attribute': field, 'change_value': value}
            for field, value in changes.items()
        ], initiator=character, graph_manager=character.graph_manager)

    @staticmethod
    def _annual_salary(role):
        # The catalog uses annual salaries, including a labeled unpaid role.
        salary = re.fullmatch(r'\$([\d,]+)(?: \(unpaid position\))?', str(role.job_salary))
        if not salary:
            raise ValueError(f'Invalid salary for job role {role.job_name}')
        return Decimal(salary[1].replace(',', ''))

    @classmethod
    def _shift_wages(cls, role, hours):
        return float(round(cls._annual_salary(role) * hours / WORK_HOURS_PER_YEAR, 2))

    def shift_offer(self, character):
        active = self.get_character_job(character)
        if active is None:
            raise ValueError('Character has no assigned job')
        role = self._work_role(active)
        shift = _WORK_SHIFTS.get(role.job_name)
        if shift is None:
            raise ValueError('Requested work action is unavailable for this role')
        economy = getattr(character.graph_manager, 'economic_simulation', None)
        terms = getattr(economy, 'village_terms', None)
        if terms is not None:
            return role, replace(shift, name='Work at workshop', goods=(), services=(), hunger_cost=0), terms.wage
        return role, shift, self._shift_wages(role, shift.hours)

    def _shift_preflight(self, character, job, action_name, hours_worked, occurrence):
        """Check the full settlement prerequisites without writing actor state."""
        from tiny_economic_simulation import credit_cents, credits
        from tiny_items import FoodItem, ItemInventory

        state = self._actor_state(character)
        economy = getattr(character.graph_manager, 'economic_simulation', None)
        if economy is not None:
            slot = economy.work_slot
            if occurrence is None:
                occurrence = slot
            if occurrence != slot:
                raise ValueError('Work occurrence is not in the current slot')
        if occurrence is not None and (type(occurrence) is not int or occurrence < 0
                                       or state.get('last_work_slot', -1) >= occurrence):
            raise ValueError('Work occurrence has already settled or is invalid')
        role, shift, wages = self.shift_offer(character)
        if job is not None and self._work_role(job).job_name != role.job_name:
            raise ValueError('Requested job role does not match the assignment')
        if action_name is not None and action_name != shift.name:
            raise ValueError('Requested work action is unavailable for this role')
        if hours_worked is not None and (
            type(hours_worked) not in (int, float) or hours_worked != shift.hours
        ):
            raise ValueError(f'{shift.name} requires a {shift.hours}-hour shift')
        terms = getattr(economy, 'village_terms', None)
        minimum = shift.energy_cost if terms is None else terms.work_energy_minimum
        if not math.isfinite(state['energy']) or state['energy'] < minimum:
            raise ValueError('Not enough energy for this work shift')
        payer, payer_balance = None, None
        if terms is not None:
            if state.get('coordinates_location') != terms.workshop:
                raise ValueError('Worker is not at the workshop')
            payer, payer_state = economy._actor_state(terms.employer_id)
            available = credit_cents(payer_state['wealth_money'])
            if (payer is character or payer_state.get('coordinates_location') != terms.workshop
                    or available < credit_cents(wages)):
                raise ValueError('Workshop cannot fund this shift')
            payer_balance = credits(available - credit_cents(wages))
        experience = normalize_job_experience_hours(state.get('job_experience_hours', {}))
        balance = credits(credit_cents(state['wealth_money']) + credit_cents(wages))
        wage_counter = 'work_wages_credited' if payer is None else 'work_wages_received'
        wage_total = credits(credit_cents(state.get(wage_counter, 0)) + credit_cents(wages))
        inventory = state.get('inventory')
        if shift.goods and (not isinstance(inventory, ItemInventory)
                            or any(name != 'food' for name, _ in shift.goods)
                            or economy is not None and not economy.inventory_is_exclusive(character, inventory)):
            raise ValueError('Work cannot deposit its goods in a native inventory')
        output = None
        if shift.goods:
            name = 'Farm Produce' if shift is _FARM_SHIFT else 'Prepared Meal'
            output = FoodItem(name, 'Produced by a settled shift', 3, True, 1,
                              dict(shift.goods)['food'], character.action_system, calories=200,
                              cooked=shift is _MEAL_SHIFT)
            inventory._prepare_output_credit(output)
        return (state, role, shift, wages, occurrence, experience, balance, wage_counter, wage_total,
                inventory, output, payer, payer_balance)

    def can_settle_shift(self, character, *, job=None, occurrence=None):
        try:
            self._shift_preflight(character, job, None, None, occurrence)
        except (KeyError, TypeError, ValueError, OverflowError):
            return False
        return True

    def perform_job(self, character, job=None, action_name=None, hours_worked=None, *, occurrence=None):
        """Settle the actor's work slot and inventory, or leave the slot retryable."""
        from actions import Action, Condition
        from runtime_recovery import WorldIntegrityError, note_attempt_failure
        from tiny_characters import CharacterSkills

        try:
            (state, role, shift, wages, occurrence, experience, balance, wage_counter, wage_total,
             inventory, output, payer, payer_balance) = self._shift_preflight(
                character, job, action_name, hours_worked, occurrence)
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            return {'success': False, 'reason': str(error)}

        def increments(field, entries):
            totals = dict(state.get(field, {}))
            for name, quantity in entries:
                totals[name] = totals.get(name, 0) + quantity
            return totals

        role_key = _credential_key(role.job_name)
        experience_after = {name: hours for name, hours in experience.items() if _credential_key(name) != role_key}
        experience_after[role.job_name] = _experience_for(experience, (role.job_name,)) + shift.hours
        changes = {'last_work_slot': f'set:{occurrence}'} if occurrence is not None else {}
        changes.update({
            'wealth_money': f'set:{balance}',
            wage_counter: f'set:{wage_total}',
            'energy': -shift.energy_cost,
            'hunger_level': shift.hunger_cost,
            'job_performance': shift.performance_gain,
            'job_experience_hours': experience_after,
            'work_shifts_completed': 1,
        })
        inventory_change = nullcontext()
        if shift.goods:
            changes['work_goods'] = increments('work_goods', shift.goods)
            changes['inventory'] = inventory
            inventory_change = inventory._item_action_change((), output)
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
        try:
            with inventory_change:
                graph = character.graph_manager
                if payer is None:
                    settled = action.execute_atomic_for_actor(character, graph)
                else:
                    debit = Action('Fund Workshop Shift', [], [
                        {'targets': ['initiator'], 'attribute': 'wealth_money',
                         'change_value': f'set:{payer_balance}'},
                    ], graph_manager=graph)
                    settled = Action.execute_atomic_actor_batch(((payer, debit), (character, action)), graph)
                if not settled:
                    raise ValueError('Work effects did not settle')
        except WorldIntegrityError:
            raise
        except Exception as error:
            note_attempt_failure(error)
            return {'success': False, 'reason': str(error)}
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
