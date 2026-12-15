"""GOAP System Structure
Define Goals:
Goals are end states that the character aims to achieve. These could range from personal (e.g., improve a relationship, learn a skill) to professional (e.g., get a promotion, change careers).
Define Actions:
Each action available to the character should have conditions (requirements to be able to perform the action) and effects (results of performing the action). Actions are the building blocks of the plans that GOAP will create.
Planning Algorithm:
The planner takes the current state of the world (including the character's state) and a goal, and it generates a plan that outlines the sequence of actions needed to achieve that goal.
This involves searching through the space of possible actions to find a sequence that transitions the character from their current state to the goal state with minimal cost.
Integrating Graph Analysis
The graph analysis provides a dynamic view of the character’s world, including relationships, interests, and historical interactions, which are crucial for setting realistic goals and conditions for actions.

Example Steps for Integration:
Graph-Based Condition Setting:
Use the output from the graph analysis to set conditions for actions. For example, if the goal is to improve a relationship, the condition might be that the relationship strength is below a certain threshold.
Graph-Based Effect Prediction:
Predict the potential effects of actions on the character’s network by simulating changes in the graph. For instance, attending social events might strengthen certain relationships.
Feedback Loop:
Post-action, update the graph based on the outcomes, which then informs future GOAP planning.

Further Development
Action Definitions: Further detail actions with specific conditions and effects based on the character’s attributes and the graph analysis.
Cost Functions: Integrate a cost function to select the optimal path among several possibilities.
Real-Time Adjustments: Allow the GOAP system to adjust plans in real-time based on new information or changes in the game state, using continuous feedback from the graph analysis.

3. GOAP System and Graph Analysis
Where it happens: goap_system.py and graph_manager.py
What happens: The GOAP planner uses the graph to analyze relationships and preferences, and formulates a plan consisting of a sequence of actions that maximize the character’s utility for the day.
"""

from tiny_types import Goal, Character, GraphManager
from actions import (Action, BuyFoodAction, Condition, EatAction, TradeAction, WorkAction,
                     FOOD_STOCK_PREFIX, State, food_stock_key, invoke_action,
                     owned_eat_actions, owned_food_balances, _ATTRIBUTE_ALIASES, _canonical_attribute,
                     _AttributeEffect, _resolve_action_entity)
from uuid import UUID

# from tiny_graph_manager import GraphManager

from heapq import heappush, heappop

import tiny_utility_functions as util_funcs

import logging
import importlib
import inspect
import math
from collections.abc import Mapping

logging.basicConfig(level=logging.DEBUG)

# Constants for utility calculations
UTILITY_SCALING_FACTOR = 0.1
UTILITY_INFLUENCE_FACTOR = 0.05
HEURISTIC_SCALING_FACTOR = 0.1


class UnsupportedPlanningAction(ValueError):
    """An executable action has no faithful scalar planning model."""


def _copy_planning_value(value):
    """Copy data only; never traverse, copy, hash, or invoke a domain object."""
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValueError("Non-finite planning value")
        return value
    if type(value) is dict:
        if any(type(key) is not str for key in value):
            raise TypeError("Planning mappings require string keys")
        return {key: _copy_planning_value(item) for key, item in value.items()}
    if type(value) in (list, tuple, set, frozenset):
        return type(value)(_copy_planning_value(item) for item in value)
    raise TypeError(f"Unsupported planning value type: {type(value).__name__}")


def _freeze_planning_value(value):
    if type(value) is dict:
        return ('dict', tuple((key, _freeze_planning_value(item))
                              for key, item in sorted(value.items())))
    if type(value) in (set, frozenset):
        return (type(value).__name__, frozenset(_freeze_planning_value(item) for item in value))
    if type(value) in (list, tuple):
        return (type(value).__name__, tuple(_freeze_planning_value(item) for item in value))
    return (type(value).__name__, value)


def _preconditions_met_accepts_state(func):
    """Whether a preconditions_met callable accepts a `state` argument (#818 review).

    Zero-arg wrappers (e.g. ActionWrapper) keep their own precondition contract
    and are never handed the simulated state.
    """
    if func is None:
        return False
    try:
        parameters = inspect.signature(func).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        parameter.name == "state" or parameter.kind is parameter.VAR_KEYWORD
        for parameter in parameters
    )


class ActionWrapper:
    """Wrapper class to convert dictionary action data to Action-like objects."""
    def __init__(self, name, cost=1.0, effects=None, preconditions=None, utility=0.0):
        self.name = name
        self.cost = cost
        self.effects = effects if effects is not None else []
        self.preconditions = preconditions if preconditions is not None else {}
        self.utility = utility
        
    def preconditions_met(self):
        """Simple precondition check - can be enhanced based on actual requirements."""
        return True
        
    def execute(self, target=None, initiator=None):
        """Simple execution - returns True for basic compatibility."""
        return True


def action_from_graph_record(record):
    """Keep executable actions; adapt explicitly supplied legacy descriptors."""
    if not isinstance(record, dict):
        return record
    if "action" in record:
        return record["action"]
    return ActionWrapper(
        name=record.get("name", "Unknown"), cost=record.get("cost", 1.0),
        effects=record.get("effects", []), preconditions=record.get("preconditions", {}),
        utility=record.get("utility", 0.0),
    )


class Plan:
    """
    Represents a plan for a character in the game.

    Attributes:
        name (str): The name of the plan.
        goals (list): A list of goals that are part of the plan.
        actions (list): A list of actions that are part of the plan.
        current_goal_index (int): Index of the current goal being evaluated.
        current_action_index (int): Index of the current action being evaluated.
        completed_actions (set): Set of completed actions.
    """
    
    # Constants for utility calculations
    UTILITY_INFLUENCE_FACTOR = 0.05

    def __init__(self, name, goals=None, actions=None, graph_manager=None):
        self.name = name
        self.goals = goals if goals is not None else []
        self.action_queue = []
        self.graph_manager = graph_manager
        self.current_goal_index = 0
        self.completed_actions = set()
        self.current_action_index = 0
        self._action_counter = 0
        self._failure_count = {}
        self._max_retries = 3
        self._replan_count = 0
        self._max_replans = 5
        self._retained_actions = []
        self._retained_dependencies = {}
        self._completed_occurrences = {}
        self._excluded_action_keys = set()

        if actions is not None:
            for action in actions:
                self.add_action(
                    action["action"], action["priority"], action["dependencies"]
                )

    def add_goal(self, goal):
        self.goals.append(goal)

    def add_action(self, action, priority=0, dependencies=None):
        if dependencies is None:
            dependencies = []

        if not any(candidate is action for candidate in self._retained_actions):
            self._retained_actions.append(action)
        self._retained_dependencies.setdefault(id(action), []).append(tuple(dependencies))
        # Add counter to ensure unique ordering when priorities are equal
        counter = getattr(self, '_action_counter', 0)
        self._action_counter = counter + 1
        heappush(self.action_queue, (priority, counter, action, dependencies))
 

    def evaluate(self):
        """
        Evaluates the plan by checking the completion status of goals and actions.
        """
        for goal in self.goals:
            if not goal.check_completion():
                return False
        return True

    def _replacement_actions(self, failed_action=None):
        """Plan from real state; retained manual Actions remain available candidates."""
        from tiny_strategy_manager import StrategyManager
        for index, goal in enumerate(self.goals):
            if not goal.check_completion():
                self.current_goal_index = index
                break
        else:
            self.current_goal_index = len(self.goals)
            return []
        environment = getattr(goal, 'environment', None)
        graph = self.graph_manager if self.graph_manager is not None else environment
        if graph is None or getattr(goal, 'character', None) is None:
            return None
        if environment is not None and environment is not graph:
            raise ValueError('Plan graph differs from Goal environment')
        strategy = StrategyManager(graph_manager=graph)
        actor = strategy.resolve_actor(goal.character)
        if failed_action is not None:
            self._excluded_action_keys.add(strategy.action_key(failed_action, actor))
        candidates = strategy._get_planning_actions(actor, self._retained_actions)
        eligible = []
        for action in candidates:
            try:
                key = strategy.action_key(action, actor)
            except (UnsupportedPlanningAction, KeyError, TypeError, ValueError):
                continue
            if key not in self._excluded_action_keys:
                eligible.append(action)
        return (strategy.handle_plan_execution_failure(actor, goal, failed_action, actions=eligible)
                if failed_action is not None else strategy.plan_for_goal(actor, goal, actions=eligible))

    def _install_replacement(self, actions):
        self.action_queue.clear()
        self._action_counter = 0
        if actions is None:
            return False
        completed = set(self.completed_actions)
        entries = []
        occurrences = dict(self._completed_occurrences)
        for index, action in enumerate(actions):
            contracts = self._retained_dependencies.get(id(action), [()])
            occurrence = occurrences.get(id(action), 0)
            dependencies = contracts[min(occurrence, len(contracts) - 1)]
            occurrences[id(action)] = occurrence + 1
            if not all(dependency in completed for dependency in dependencies):
                return False
            entries.append((index, action, dependencies))
            completed.add(action.name)
        for index, action, dependencies in entries:
            heappush(self.action_queue, (index, self._action_counter, action, list(dependencies)))
            self._action_counter += 1
        return True

    def replan(self):
        """Install a complete validated replacement; report satisfaction/no-plan explicitly."""
        self._replan_count += 1
        if self._replan_count > self._max_replans:
            self.action_queue.clear()
            return False
        try:
            return self._install_replacement(self._replacement_actions())
        except Exception:
            self.action_queue.clear()
            raise

    def _calculate_action_priority(self, action, old_priority):
        """
        Calculate action priority using cost and utility functions.
        Lower priority number = higher actual priority in heapq.
        
        Args:
            action: Action to prioritize
            old_priority: Previous priority value
            
        Returns:
            float: New priority value (lower is better)
        """
        try:
            # Import utility functions
            import tiny_utility_functions as util_funcs
            
            # Get character state if available
            character_state = {}
            current_goal = None
            
            if self.goals and self.current_goal_index < len(self.goals):
                current_goal = self.goals[self.current_goal_index]
                
            # Use utility evaluation to determine priority
            if hasattr(action, 'cost'):
                base_cost = action.cost
            else:
                base_cost = 1.0
                
            # Calculate utility for this action
            utility = 0.0
            if character_state:  # Only if we have state information
                utility = util_funcs.calculate_action_utility(character_state, action, current_goal)
            
            # Convert to priority (lower utility = higher priority cost)
            # Combine base cost with utility consideration
            priority = base_cost - (utility * self.UTILITY_INFLUENCE_FACTOR)  # Small utility influence
            
            # Adjust priority based on action urgency and current goal progress
            if hasattr(action, "urgency"):
                priority = priority / max(action.urgency, 0.1)
                
            return max(0.1, priority)  # Ensure positive priority
            
        except Exception as e:
            print(f"Warning: Error calculating action priority: {e}")
            # Fallback to basic cost-based priority
            if hasattr(action, "cost") and hasattr(action, "urgency"):
 
                return action.cost / max(action.urgency, 0.1)
            else:
                return old_priority

    def execute(self):
        """
        Execute each selected action once, stopping on an execution failure.
        """
        
        while self.current_goal_index < len(self.goals):
            current_goal = self.goals[self.current_goal_index]
 
            if not current_goal.check_completion():
                while self.action_queue:
                    priority, action_id, current_action, dependencies = heappop(self.action_queue)
                    if all(dep in self.completed_actions for dep in dependencies):
                        success = self._attempt_queued_action(current_action, current_goal)
                        if success is None:
                            continue
                        if not success:
                            return False
                        self.completed_actions.add(current_action.name)
                        break

            
            # Check if goal is already completed
            if current_goal.check_completion():
                print(f"Goal {current_goal.name if hasattr(current_goal, 'name') else 'unnamed'} already completed")
 
                self.current_goal_index += 1
                continue
            
            # Only replan if we have no actions or after failures
            if not self.action_queue:
                replan_success = self.replan()
                if not replan_success:
                    print(f"Failed to replan for goal {current_goal.name if hasattr(current_goal, 'name') else 'unnamed'}")
                    return False
            
            # Try to execute actions for current goal
            goal_achieved = False
            actions_attempted = 0
            max_actions_per_goal = 10
            
            while self.action_queue and not goal_achieved and actions_attempted < max_actions_per_goal:
                priority, counter, current_action, dependencies = heappop(self.action_queue)
                actions_attempted += 1
                
                # Check dependencies
                if not all(dep in self.completed_actions for dep in dependencies):
                    print(f"Action {current_action.name} dependencies not met: {dependencies}")
                    continue
                
                # Check preconditions
                success = self._attempt_queued_action(current_action, current_goal)
                if success is None:
                    print(f"Action {current_action.name} preconditions not met")
                    continue
                
                if success:
                    self.completed_actions.add(current_action.name)
                    print(f"Action {current_action.name} completed successfully")
                    
                    # Check if goal is now completed
                    if current_goal.check_completion():
                        goal_achieved = True
                        print(f"Goal achieved after completing action {current_action.name}")
                        break
                else:
                    return False
            
            if goal_achieved or current_goal.check_completion():
                self.current_goal_index += 1
                self._replan_count = 0  # Reset replan count for next goal
            else:
                print(f"Could not achieve goal {current_goal.name if hasattr(current_goal, 'name') else 'unnamed'}")
                return False
                
        self.handle_success()
        return True
        
    def _attempt_queued_action(self, action, goal):
        """Return None for a skipped entry, otherwise its execution success."""
        native_action = isinstance(action, Action)
        if not native_action and not action.preconditions_met():
            return None
        actor = getattr(action, "initiator", None)
        if actor is None:
            actor = getattr(goal, "character", None)
        try:
            if native_action and not action._live_preconditions_met(actor, self.graph_manager):
                return None
            if invoke_action(action, actor, self.graph_manager,
                             legacy_target=getattr(action, "target", None)):
                self._failure_count.pop(action.name, None)
                self._completed_occurrences[id(action)] = self._completed_occurrences.get(id(action), 0) + 1
                return True
        except Exception as error:
            logging.getLogger(__name__).warning("Action %s raised: %s", action.name, error)
        self._failure_count[action.name] = self._failure_count.get(action.name, 0) + 1
        return False

    def _handle_action_failure(self, action):
        if self._replan_count >= self._max_replans:
            self.action_queue.clear()
            return False
        self._replan_count += 1
        try:
            alternative = self.find_alternative_action(action)
            return self._install_replacement(alternative['actions'] if alternative is not None else None)
        except Exception:
            self.action_queue.clear()
            raise

    def handle_failure(self, action):
        """
        Handles the failure of an action within the plan.
        This method is now mainly used for backward compatibility.
        The main failure handling is done in _handle_action_failure.
        """
        print(f"Action {action.name} failed. Re-evaluating plan.")
        return self._handle_action_failure(action)

    def handle_success(self):
        """
        Handles the successful completion of the plan.
        """
        print(f"Plan {self.name} successfully completed.")
        print(f"Total completed actions: {len(self.completed_actions)}")
        print(f"Total replanning attempts: {self._replan_count}")

    def find_alternative_action(self, failed_action):
        """Describe a real complete replacement without installing or executing it."""
        actions = self._replacement_actions(failed_action)
        if actions is None:
            return None
        return {'action': actions[0] if actions else None, 'actions': tuple(actions),
                'priority': 0, 'dependencies': []}

    def __str__(self):
        return f"Plan: {self.name} - Goals: {self.goals} - Actions: {self.action_queue} - Completed Actions: {self.completed_actions} - Current Goal Index: {self.current_goal_index} - Current Action Index: {self.current_action_index}"

    def __repr__(self):
        return f"Plan: {self.name} - Goals: {self.goals} - Actions: {self.action_queue} - Completed Actions: {self.completed_actions} - Current Goal Index: {self.current_goal_index} - Current Action Index: {self.current_action_index}"

    def __eq__(self, other):
        return (
            self.name == other.name
            and self.goals == other.goals
            and self.action_queue == other.action_queue
            and self.completed_actions == other.completed_actions
            and self.current_goal_index == other.current_goal_index
            and self.current_action_index == other.current_action_index
        )

    __hash__ = None


# # Example of using the Plan class with Goal and Action classes
# goal1 = Goal(
#     description="Find food",
#     character=character,
#     target=food_location,
#     score=10,
#     name="find_food",
#     completion_conditions=[...],
#     evaluate_utility=...,
#     difficulty=...,
#     completion_reward=...,
#     failure_penalty=...,
#     completion_message=...,
#     failure_message=...,
#     criteria=[...],
# )

# action1 = Action(
#     name="search_for_food",
#     preconditions={...},
#     effects={...},
#     cost=5,
#     target=food_location,
#     initiator=character,
# )

# action2 = Action(
#     name="hunt_for_animals",
#     preconditions={...},
#     effects={...},
#     cost=8,
#     target=forest_location,
#     initiator=character,
# )

# plan = Plan(name="Survival Plan")
# plan.add_goal(goal1)
# plan.add_action(action1, priority=2)
# plan.add_action(action2, priority=1, dependencies=["search_for_food"])

# plan.execute()


class GOAPPlanner:
    # Maximum length of plans to prevent overly complex planning
    MAX_PLAN_LENGTH = 10
    MAX_PLANNING_EXPANSIONS = 1000
    NON_PROGRESS_COST = 1.0
    
    def __init__(self, graph_manager: "GraphManager"):
        try:
            GraphManager = importlib.import_module("tiny_graph_manager").GraphManager
        except ImportError:
            # Graph manager is optional for core GOAP functionality
            GraphManager = None
            
        self.graph_manager = graph_manager
        self.plans = {}

    def get_current_world_state(self, character):
        """Read the configured graph, or the character in graph-free use."""
        if self.graph_manager is not None:
            state = self.graph_manager.get_character_state(character)
            return state if isinstance(state, State) else State(state)
        try:
            return character.get_state() if hasattr(character, "get_state") else State({})
        except Exception as error:
            logging.warning("Error getting current world state: %s", error)
            return State({"character": character})

    def get_available_actions(self, character):
        if self.graph_manager is not None:
            records = self.graph_manager.get_possible_actions(character)
            return [action_from_graph_record(record) for record in records]

        Action = importlib.import_module("actions").Action
        return [
            Action(name="Rest", preconditions={},
                   effects=[{"targets": ["initiator"], "attribute": "energy", "change_value": 10}], cost=0),
            Action(name="Idle", preconditions={}, effects=[], cost=1),
        ]

    def plan_actions(self, character, goal, current_state=None, actions=None, *,
                     preferred_first_action=None) -> list[Action] | None:
        """Return a validated ordered plan, [] if satisfied, or None within bounds.

        Uniform-cost search keeps path cost separate from ordering and includes
        depth in dominance: a cheaper long route must not erase a short route
        that alone can finish within MAX_PLAN_LENGTH. No result cache is used.
        """
        actor, actor_node = self._planning_actor(character, goal)
        initial = self._planning_snapshot(
            self.get_current_world_state(character) if current_state is None else current_state)
        if self._goal_satisfied(goal, initial):
            return []
        candidates = self.get_available_actions(actor) if actions is None else actions
        if actions is None and self.graph_manager is not None:
            inventory = self.get_current_world_state(actor).get('inventory')
            candidates = ([action for action in candidates if not isinstance(action, EatAction)]
                          + owned_eat_actions(inventory, self.graph_manager, actor=actor))
        models = []
        for action in candidates:
            try:
                models.append((action, self._model_action(action, actor, actor_node)))
            except (UnsupportedPlanningAction, KeyError, TypeError, ValueError) as error:
                logging.warning("GOAP excludes action %s: %s", getattr(action, 'name', type(action).__name__), error)
        initial_key = self._hash_state(initial)
        # Preserve uniform-cost discovery and its FIFO expansion budget.
        # An equal-cost preference may replace a path without moving its state.
        best_paths = {(initial_key, 0): (0.0, False, [])}
        open_list = [(0.0, 0, initial, (initial_key, 0))]
        counter, expanded = 1, 0
        best_goal = None
        while open_list and expanded < self.MAX_PLANNING_EXPANSIONS:
            cost, _, state, state_depth = heappop(open_list)
            if best_goal is not None and cost > best_goal[0]:
                break
            best_cost, preferred, plan = best_paths[state_depth]
            state_key = state_depth[0]
            if cost != best_cost:
                continue
            expanded += 1
            if self._goal_satisfied(goal, state):
                if preferred_first_action is None or preferred:
                    best_goal = (cost, plan)
                    break
                if best_goal is None:
                    best_goal = (cost, plan)
                continue
            if len(plan) >= self.MAX_PLAN_LENGTH:
                continue
            for action, model in models:
                conditions, effects = model
                if not self._model_applicable(conditions, state):
                    continue
                try:
                    successor = self._project_effects(effects, state)
                except (TypeError, ValueError) as error:
                    logging.debug("GOAP cannot project action %s in this state: %s", action.name, error)
                    continue
                successor_key = self._hash_state(successor)
                if successor_key == state_key:
                    continue
                step_cost = float(self._calculate_action_cost(action, state, actor, goal))
                if not math.isfinite(step_cost):
                    raise ValueError(f"Non-finite planning cost for {action.name!r}")
                step_cost = max(0.1, step_cost)
                if isinstance(goal, util_funcs.UtilityGoal):
                    # Immediate utility rewards unrelated food/work too. Without
                    # an explicit effort cost those branches exhaust the fixed
                    # budget before even default daily recovery can finish.
                    # Prerequisites remain eligible; this is cost, not pruning.
                    before = self._remaining_target_distance(state, goal)
                    if self._remaining_target_distance(successor, goal) >= before - 1e-12:
                        step_cost += self.NON_PROGRESS_COST
                new_cost = cost + step_cost
                key = (successor_key, len(plan) + 1)
                previous_cost, previous_preference, _ = best_paths.get(key, (math.inf, False, None))
                preferred_path = preferred if plan else action is preferred_first_action
                if new_cost < previous_cost:
                    best_paths[key] = (new_cost, preferred_path, plan + [action])
                    heappush(open_list, (new_cost, counter, successor, key))
                    counter += 1
                elif new_cost == previous_cost and preferred_path and not previous_preference:
                    best_paths[key] = (new_cost, True, plan + [action])

        if best_goal is not None:
            plan = best_goal[1]
            if not self.validate_plan(actor, goal, plan, initial):
                raise ValueError("GOAP produced a plan that failed replay validation")
            return list(plan)
        logging.info("GOAP found no plan within bounds for %s (%s expansions)",
                     getattr(actor, 'name', actor), expanded)
        return None

    @staticmethod
    def _remaining_target_distance(state, goal):
        distance = 0.0
        for attribute, target in goal.target_effects.items():
            canonical = _canonical_attribute(attribute)
            current = state.get(canonical, state.get(attribute))
            # _goal_satisfied validates required targets/state before search;
            # no missing values are manufactured for the progress calculation.
            gap = max(0.0, current - abs(target)) if target < 0 else max(0.0, target - current)
            distance += util_funcs.normalize_effect_delta(canonical, gap)
        return distance

    @staticmethod
    def _planning_snapshot(state):
        data = state.dict_or_obj if isinstance(state, State) else state
        if isinstance(state, State) and hasattr(data, '__dict__'):
            data = util_funcs.native_character_state(data)
        if not isinstance(data, Mapping):
            raise TypeError("Planning state must be a State containing a mapping, or a mapping")
        result = {}
        for key, value in util_funcs.native_character_state(dict(data)).items():
            if type(key) is not str:
                raise TypeError("Planning state keys must be strings")
            if key == 'job':
                try:
                    value = util_funcs.normalize_job_name(value)
                except TypeError:
                    pass  # Preserve data-only handling for unrelated goals.
            try:
                result[key] = _copy_planning_value(value)
            except TypeError:
                # Native snapshots include domain references. They are not a
                # simulated inventory/location; required reads fail explicitly.
                continue
        if 'inventory' in data:
            result = {key: value for key, value in result.items()
                      if not key.startswith(FOOD_STOCK_PREFIX)}
            result.update(owned_food_balances(data['inventory']))
        return State(result)

    def _planning_actor(self, character, goal):
        actor, node = _resolve_action_entity(self.graph_manager, character, 'character')
        if callable(getattr(goal, 'iter_completion_conditions', None)):
            owner, _ = _resolve_action_entity(self.graph_manager, goal.character, 'character')
            if owner is not actor:
                raise ValueError('Planning Goal actor does not match requested actor')
            if self.graph_manager is not None and goal.environment is not self.graph_manager:
                raise ValueError('Planning Goal environment does not match planner graph')
        return actor, node

    def _model_action(self, action, actor, actor_node):
        if not isinstance(action, Action):
            raise UnsupportedPlanningAction("A real Action is required")
        eating = type(action) is EatAction
        working = type(action) is WorkAction and action.planning_shift
        terms = getattr(getattr(self.graph_manager, 'economic_simulation', None), 'village_terms', None)
        purchasing = (type(action) is BuyFoodAction and terms is not None and action.require_list_price
                      and action.target == terms.market_id and action.initiator == actor.uuid
                      and action.unit_price == terms.meal_price and action.quantity == 1
                      and type(action.purchase_slot) is int and isinstance(action.item_key, UUID))
        if eating and (not isinstance(action.food_id, UUID) or action.expected_hunger_delta is None):
            raise UnsupportedPlanningAction('Planned eating requires a bound food stack')
        for method in ('execute', 'preconditions_met', '_prepare_attribute_effects',
                       '_resolve_effect_targets', '_resolve_named_targets',
                       '_iter_characters_in_initiator_location'):
            expected = getattr(Action, method)
            if method == 'execute':
                expected = EatAction.execute if eating else WorkAction.execute if working else expected
                if purchasing:
                    expected = TradeAction.execute
            if getattr(getattr(action, method), '__func__', None) is not expected:
                raise UnsupportedPlanningAction(f"Unmodelled {method} override")
        conditions = action.preconditions
        if isinstance(conditions, Mapping):
            conditions = conditions.values()
        elif not isinstance(conditions, (list, tuple)):
            raise UnsupportedPlanningAction("Invalid preconditions")
        model_conditions = []
        for condition in conditions:
            if (not isinstance(condition, Condition) or
                    getattr(condition.check_condition, '__func__', None) is not Condition.check_condition):
                raise UnsupportedPlanningAction("Unmodelled condition")
            attribute = _canonical_attribute(condition.attribute)
            if attribute.startswith(FOOD_STOCK_PREFIX):
                raise UnsupportedPlanningAction('Food projection fields are internal to the planner')
            if '(' in attribute or attribute.startswith('_'):
                raise UnsupportedPlanningAction(f"Unmodelled condition read {attribute!r}")
            target = condition.target
            if target is None or (isinstance(target, str) and target == 'initiator'):
                target = actor
            elif isinstance(target, str) and target == 'target':
                target = actor if action._implicit_target and action.target is action.initiator else action.target
            target, _ = _resolve_action_entity(self.graph_manager, target)
            if target is not actor:
                raise UnsupportedPlanningAction("Only actor-local preconditions are modelled")
            _copy_planning_value(condition.satisfy_value)
            model_conditions.append((condition, attribute))
        effects = []
        for descriptor in action.effects:
            parsed = _AttributeEffect(descriptor)
            if parsed.attribute.startswith(FOOD_STOCK_PREFIX):
                raise UnsupportedPlanningAction('Only eating may change a projected food balance')
            if parsed.attribute == 'last_work_slot' and not working:
                raise UnsupportedPlanningAction('Only a modeled shift may advance the work slot')
            if 'target_character_in_location' in parsed.targets:
                raise UnsupportedPlanningAction("Named multi-entity effects are not modelled")
            effect, targets = action._resolve_effect_targets(
                descriptor, actor, actor_node, self.graph_manager)
            if callable(effect.change) or effect.operation == 'legacy-string':
                raise UnsupportedPlanningAction(f"Unmodelled effect on {effect.attribute!r}")
            point = (terms is not None and type(action) is Action
                     and effect.attribute == 'coordinates_location' and effect.operation == 'set'
                     and type(effect.change) is tuple and len(effect.change) == 2
                     and all(type(axis) is int for axis in effect.change))
            if point:
                origins = [c.satisfy_value for c, attribute in model_conditions
                           if attribute == 'coordinates_location' and c.operator == 'eq']
                if (len(origins) != 1 or type(origins[0]) is not tuple or len(origins[0]) != 2
                        or any(type(axis) is not int for axis in origins[0])
                        or sum(abs(a - b) for a, b in zip(origins[0], effect.change)) != 1):
                    raise UnsupportedPlanningAction('Movement must advance one tile from its bound origin')
            if not point and (type(effect.change) not in (int, float) or not math.isfinite(effect.change)):
                raise UnsupportedPlanningAction("Only finite scalar numeric effects are modelled")
            # Shared validation rejects numeric writes to inventory/location
            # during admission rather than aborting an unrelated valid search.
            effect.scalar_result(0)
            if any(target is not actor for target, _ in targets):
                raise UnsupportedPlanningAction("Multi-entity effects are not modelled")
            member = inspect.getattr_static(type(actor), effect.attribute, None)
            if isinstance(member, property):
                raise UnsupportedPlanningAction(f"Unmodelled property write {effect.attribute!r}")
            if targets:
                effects.append(effect)
        if eating:
            stock = food_stock_key(action.food_id)
            model_conditions.append((Condition('Own a meal', stock, None, 1), stock))
            effects.append(_AttributeEffect({'targets': ['initiator'], 'attribute': stock,
                                             'change_value': -1}))
        if purchasing and [(e.attribute, e.operation, e.change) for e in effects] != [
            ('wealth_money', 'add', -terms.meal_price)
        ]:
            raise UnsupportedPlanningAction('Market projection must match the quoted buyer debit')
        return model_conditions, effects

    @staticmethod
    def _model_applicable(conditions, state):
        # A caller may supply an intentionally partial state for another goal.
        # Such a snapshot cannot establish the readiness of an owned-food action.
        if (any(attribute.startswith(FOOD_STOCK_PREFIX) for _, attribute in conditions)
                and any(attribute not in state.dict_or_obj for _, attribute in conditions)):
            return False
        return all(condition.check_condition(state, attribute=attribute)
                   for condition, attribute in conditions)

    def _project_effects(self, effects, state):
        result = State(_copy_planning_value(state.dict_or_obj))
        for effect in effects:
            value = effect.scalar_result(result.get(effect.attribute, 0))
            if value is not None:
                result[effect.attribute] = value
                for alias, canonical in _ATTRIBUTE_ALIASES.items():
                    if canonical == effect.attribute:
                        result[alias] = value
        return result

    def validate_plan(self, character, goal, plan, current_state=None) -> bool:
        """Replay privately, checking each step and the actual terminal predicate."""
        if plan is None:
            return False
        if not isinstance(plan, (list, tuple)):
            raise TypeError("A plan must be an ordered action sequence")
        actor, node = self._planning_actor(character, goal)
        state = self._planning_snapshot(
            self.get_current_world_state(character) if current_state is None else current_state)
        if len(plan) > self.MAX_PLAN_LENGTH:
            return False
        for action in plan:
            try:
                conditions, effects = self._model_action(action, actor, node)
            except (UnsupportedPlanningAction, KeyError, TypeError, ValueError):
                return False
            if not self._model_applicable(conditions, state):
                return False
            try:
                state = self._project_effects(effects, state)
            except (TypeError, ValueError):
                return False
        return self._goal_satisfied(goal, state)

    def _goal_satisfied(self, goal, state):
        return util_funcs.is_goal_achieved(goal, state)

    def _action_applicable(self, action, state):
        """Check if an action's preconditions are met in the given state."""
        try:
            if hasattr(action, 'preconditions_met'):
                # #740 planner parity: evaluate concrete actor conditions against
                # the simulated state; live graph/Character resolution stays for
                # state=None callers (execution keeps its existing behavior).
                # #818 review: only callables that accept `state` receive it —
                # zero-arg wrappers (e.g. ActionWrapper) keep their own contract.
                accepts_state = _preconditions_met_accepts_state(
                    getattr(type(action), 'preconditions_met', None)
                    or action.preconditions_met
                )
                if accepts_state:
                    return action.preconditions_met(state=state)
                return bool(action.preconditions_met())
            elif hasattr(action, 'preconditions'):
                # Handle different precondition formats
                preconditions = action.preconditions
                if isinstance(preconditions, list):
                    return all(
                        precond.check_condition(state) if hasattr(precond, 'check_condition')
                        else True for precond in preconditions
                    )
                elif isinstance(preconditions, dict):
                    return all(state.get(k, 0) >= v for k, v in preconditions.items())
            return True  # No preconditions means always applicable
        except Exception as e:
            print(f"Warning: Error checking action preconditions for {action.name}: {e}")
            return False

    def _apply_action_effects(self, action, state, character=None):
        """Project scalar effects; unbound private callers model initiator only."""
        actor = action.initiator if character is None else character
        if actor is not None:
            actor, node = _resolve_action_entity(self.graph_manager, actor, 'character')
            _, effects = self._model_action(action, actor, node)
        else:
            if getattr(action.execute, '__func__', None) is not Action.execute:
                raise UnsupportedPlanningAction("Unmodelled execute override")
            effects = []
            for descriptor in action.effects:
                effect = _AttributeEffect(descriptor)
                if (any(token != 'initiator' for token in effect.targets) or
                        effect.operation == 'legacy-string' or type(effect.change) not in (int, float)):
                    raise UnsupportedPlanningAction("Unbound projection requires numeric initiator effects")
                if effect.targets:
                    effects.append(effect)
        return self._project_effects(effects, state)

    def _calculate_action_cost(self, action, state, character, goal):
        """
        Calculate the cost of an action using utility functions from tiny_utility_functions.
        Lower utility = higher cost (inverse relationship).
        
        Args:
            action: Action to evaluate
            state: Current state
            character: Character performing the action
            goal: Current goal (optional)
            
        Returns:
            float: Action cost (higher is worse)
        """
        try:
            # Import utility functions
            import tiny_utility_functions as util_funcs
            
            # Convert state to dictionary format if needed
            if hasattr(state, 'dict_or_obj'):
                state_dict = state.dict_or_obj if isinstance(state.dict_or_obj, dict) else {}
            elif hasattr(state, '__dict__'):
                state_dict = state.__dict__
            else:
                state_dict = {}
                
            # Create a goal object compatible with utility functions
            goal_obj = None
            if goal:
                if hasattr(goal, 'target_effects'):
                    goal_obj = goal
                else:
                    # Create a minimal goal object
                    goal_obj = util_funcs.Goal(
                        name=getattr(goal, 'name', 'UnknownGoal'),
                        target_effects=getattr(goal, 'target_effects', {}),
                        priority=getattr(goal, 'priority', 0.5)
                    )
            
            # Calculate utility using existing function.
            # #740 boundary: native state needs divide by 100, action deltas
            # normalize, and absolute targets become normalized signed remaining
            # changes; happiness and credits pass through.
            utility = util_funcs.calculate_action_utility(
                util_funcs.normalize_state_for_utility(state_dict),
                util_funcs.build_utility_action_view(action, state_dict),
                util_funcs.build_signed_remaining_goal(goal_obj, util_funcs.normalize_state_for_utility(state_dict)),
            )
            
            # Convert utility to cost (inverse relationship)
            # Add base cost to prevent negative costs
            base_cost = getattr(action, 'cost', 1.0)
            cost = base_cost - (utility * UTILITY_SCALING_FACTOR)  # Scale utility impact
            
            return max(0.1, cost)  # Ensure positive cost
            
        except Exception as e:
            # Fallback to simple cost if utility calculation fails
            return getattr(action, 'cost', 1.0)
    
    def _estimate_cost_to_goal(self, state, goal, character):
        """
        Estimate remaining cost to reach goal (heuristic for A* search).
        
        Args:
            state: Current state
            goal: Target goal
            character: Character
            
        Returns:
            float: Estimated cost to goal
        """
        try:
            if not goal or not hasattr(goal, 'target_effects') or not goal.target_effects:
                return 0.0
                
            # Convert state to dictionary format
            if hasattr(state, 'dict_or_obj'):
                state_dict = state.dict_or_obj if isinstance(state.dict_or_obj, dict) else {}
            elif hasattr(state, '__dict__'):
                state_dict = state.__dict__
            else:
                state_dict = {}
            
            # Calculate remaining distance in the satisfying direction (#740):
            # positive target = minimum (distance = target − current); negative
            # target = maximum (distance = current − |target|).
            total_distance = 0.0
            for attribute, target_value in goal.target_effects.items():
                current_value = state_dict.get(_canonical_attribute(attribute), state_dict.get(attribute, 0.0))
                if isinstance(target_value, (int, float)) and target_value < 0:
                    distance = max(0.0, current_value - abs(target_value))
                else:
                    distance = max(0.0, float(target_value) - current_value)
                total_distance += distance
                
            # Simple heuristic: assume average action cost * rough number of actions needed
            if total_distance <= 10:  # Very close to goal (native tolerance, #740)
                return 0.0
                
            estimated_actions = max(1.0, total_distance / 10)  # Assume actions change ~10 points per attribute (native, #740)
            average_action_cost = 1.0  # Conservative estimate
            
            return estimated_actions * average_action_cost
            
        except Exception:
            return 0.0  # Conservative fallback

    def _hash_state(self, state):
        """Structural key: equality compares data rather than hash collisions."""
        return _freeze_planning_value(self._planning_snapshot(state).dict_or_obj)

    def plan_for_character(self, character, goal):
        """
        Convenience method that automatically retrieves current world state and available actions
        for a character and generates a plan to achieve the specified goal.
        
        Args:
            character: The character for whom the plan is being generated.
            goal (Goal): The goal object with completion conditions.
            
        Returns:
            list: A list of Action objects that form a plan to achieve the goal, or None if no plan found.
        """
        return self.plan_actions(character, goal)

    @staticmethod
    def goap_planner(character, goal: Goal, char_state: State, actions: list):
        """
        Static method that delegates to instance method for backwards compatibility.
        
        Args:
            character: The character for whom the plan is being generated.
            goal (Goal): The goal object with completion conditions.
            char_state (State): The current state of the character.
            actions (list): A list of Action objects.

        Returns:
            list: A list of Action objects that form a plan to achieve the goal.
        """
        # Create a temporary planner instance with None graph_manager
        planner = GOAPPlanner(None)
        return planner.plan_actions(character, goal, char_state, actions)

    def calculate_goal_difficulty(self, character, goal: Goal):
        """
        Calculates the difficulty of achieving a given goal for a character.

        Args:
            character: The character for whom the goal difficulty is being calculated.
            goal (Goal): The goal for which the difficulty is being calculated.

        Returns:
            Dict: {
            "difficulty": difficulty,
            "calc_path_cost": calc_path_cost,
            "calc_goal_cost": calc_goal_cost,
            "action_viability_cost": action_viability_cost,
            "viable_paths": viable_paths,
            "shortest_path": shortest_path,
            "lowest_goal_cost_path": lowest_goal_cost_path,
            "shortest_path_goal_cost": shortest_path_goal_cost,
            "lowest_goal_cost_path_cost": lowest_goal_cost_path_cost,
        }
        """
        Character = importlib.import_module("tiny_characters").Character
        Goal = importlib.import_module("tiny_characters").Goal
        return self.graph_manager.calculate_goal_difficulty(goal, character)

    def evaluate_goal_importance(
        self, character: Character, goal: Goal, graph_manager: GraphManager, **kwargs
    ) -> float:
        """
        Evaluates the importance of a goal to a character based on the current game state, character's stats, and personal motives.

        :param character: Character object containing all attributes and current state.
        :param goal: Goal object containing the details of the goal.
        :param graph_manager: GraphManager object to access the game graph.
        :return: A float value representing the importance of the goal.
        """
        Character = importlib.import_module("tiny_characters").Character
        Goal = importlib.import_module("tiny_characters").Goal
        GraphManager = importlib.import_module("tiny_graph_manager").GraphManager
        logging.info(
            f"Evaluating importance of goal {goal.name} for character {character.name}"
        )
        # logging.debug(f"Character:\n {character}\n")
        # logging.debug(f"Goal:\n {goal}\n")
        for arg in kwargs:
            logging.debug(
                f"\nAdditional argument:\n {arg} \nof type {type(kwargs[arg])}"
            )
        # TODO: We need Machine Learning here
        # For now, implement a comprehensive heuristic-based approach

        # Fetch character attributes
        health = character.health_status
        hunger = character.hunger_level
        social_needs = character.social_wellbeing
        current_activity = (
            character.current_activity
        )  # Action class object of the current activity
        financial_status = character.wealth_money

        # Fetch goal attributes
        goal_benefit = goal.completion_reward
        goal_consequence = goal.failure_penalty
        goal_type = goal.goal_type  # Added to differentiate goal types

        # Fetch personal motives
        motives = character.motives
        social_factor = 0
        event_participation_factor = 0

        # Analyze character relationships if the character has been fully initialized
        if character._initialized:
            relationships = graph_manager.analyze_character_relationships(character)
            social_factor = sum(
                graph_manager.evaluate_relationship_strength(character, rel)
                for rel in relationships.keys()
            )

            # Implement the relationship analysis
            try:
                for rel_name, rel_data in relationships.items():
                    # Calculate how this goal impacts each relationship
                    if hasattr(graph_manager, "calculate_how_goal_impacts_character"):
                        impact = graph_manager.calculate_how_goal_impacts_character(
                            character, rel_name, goal
                        )

                        # Weight the impact by relationship strength
                        rel_strength = graph_manager.evaluate_relationship_strength(
                            character, rel_name
                        )
                        weighted_impact = impact * rel_strength

                        # Add to social factor (positive or negative)
                        social_factor += weighted_impact

                    # Consider relationship type and goals
                    if hasattr(rel_data, "relationship_type"):
                        rel_type = rel_data.relationship_type
                        if rel_type in ["family", "romantic"]:
                            # Family and romantic relationships have higher impact
                            social_factor *= 1.5
                        elif rel_type in ["friend", "colleague"]:
                            social_factor *= 1.2
                        elif rel_type in ["enemy", "rival"]:
                            # Negative relationships might actually motivate certain goals
                            if goal_type in ["competitive", "achievement"]:
                                social_factor += 10  # Boost competitive goals
            except Exception as e:
                logging.warning(
                    f"Error in relationship analysis for goal evaluation: {e}"
                )
                # Continue with basic social factor calculation
            #         goal, character
            #     )

            # Analyze location relevance and safety
            # location = graph_manager.G.nodes[character.name].get(
            #     "coordinates_location", None
            # )
            # location_factor = 0
            # safety_factor = 0
            # if location and goal.target_location:
            #     path = graph_manager.find_shortest_path(location, goal.target_location)
            #     location_factor = (
            #         1 / (len(path) + 1) if path else 0
            #     )  # Simplified proximity impact
            #     safety_factor = (
            #         1
            #         if graph_manager.check_safety_of_locations(goal.target_location)
            #         else 0
            #     )

            # Analyze event impact and participation
            current_events = [
                event for event in graph_manager.events.values() if event.is_active()
            ]
            event_participation_factor = sum(
                event.importance
                for event in current_events
                if self.graph_manager.G[character.name][event.name][
                    "participation_status"
                ]
                == True
            )

        # # Check if the path will achieve the goal
        # path_achieves_goal = graph_manager.will_path_achieve_goal(character.name, goal)

        # Add specific criteria based on goal type and personal motives
        goal_importance = 0
        if goal_type in ("basic", "economic"):
            # The catalog stores motive scores on a 0–10 scale and needs in native units.
            goal_importance = max(0., min(1., goal.score / 10))
            health, hunger, social_needs = health / 100, hunger / 100, social_needs / 100
        elif goal_type == "Basic Needs":
            goal_importance = self.calculate_basic_needs_importance(
                health, hunger, motives
            )
        elif goal_type == "Social":
            goal_importance = self.calculate_social_goal_importance(
                social_needs, social_factor, motives
            )
        elif goal_type == "Career":
            goal_importance = self.calculate_career_goal_importance(
                character, goal, graph_manager, motives
            )
        elif goal_type == "Personal Development":
            goal_importance = self.calculate_personal_development_importance(
                character, goal, graph_manager, motives
            )
        elif goal_type == "Economic":
            goal_importance = self.calculate_economic_goal_importance(
                financial_status, goal, graph_manager, motives
            )
        elif goal_type == "Health":
            goal_importance = self.calculate_health_goal_importance(
                health, goal, graph_manager, motives
            )
        elif goal_type == "Safety":
            goal_importance = self.calculate_safety_goal_importance(goal, motives)
        elif goal_type == "Long-term Aspiration":
            goal_importance = self.calculate_long_term_goal_importance(
                character, goal, graph_manager, motives
            )

        # Combine general and specific criteria
        importance_score = util_funcs.calculate_importance(
            health=health,
            hunger=hunger,
            social_needs=social_needs,
            current_activity=current_activity,
            social_factor=social_factor,
            event_participation_factor=event_participation_factor,
            goal_importance=goal_importance,  # Specific to the goal type
        )

        return importance_score

    def calculate_basic_needs_importance(self, health, hunger, motives):
        # Calculate the importance of basic needs goals
        return (
            0.3 * health
            + 0.4 * hunger
            + 0.2 * motives.hunger_motive.value
            + 0.1 * motives.health_motive.value
        )

    def calculate_social_goal_importance(self, social_needs, social_factor, motives):
        # Calculate the importance of social goals
        return (
            0.5 * social_needs
            + 0.3 * social_factor
            + 0.2 * motives.social_wellbeing_motive.value
        )

    def calculate_career_goal_importance(self, character, goal, graph_manager, motives):
        # Calculate the importance of career goals
        job_opportunities = graph_manager.explore_career_opportunities(character.name)
        career_impact = graph_manager.analyze_career_impact(character.name, goal)
        return (
            0.4 * character.skills
            + 0.4 * job_opportunities
            + 0.2 * motives.job_performance_motive.value
        )

    def calculate_personal_development_importance(
        self, character, goal, graph_manager, motives
    ):
        # Calculate the importance of personal development goals
        current_skill_level = character.skills.get(goal.skill, 0)
        potential_benefits = graph_manager.calculate_potential_utility_of_plan(
            character.name, goal
        )
        return 0.5 * current_skill_level + 0.5 * motives.happiness_motive.value

    def calculate_economic_goal_importance(
        self, financial_status, goal, graph_manager, motives
    ):
        # Calculate the importance of economic goals
        trade_opportunities = graph_manager.evaluate_trade_opportunities_for_item(
            goal.required_resource
        )
        return 0.5 * financial_status + 0.5 * motives.wealth_motive.value

    def calculate_health_goal_importance(self, health, goal, graph_manager, motives):
        # Calculate the importance of health goals
        nearest_health_facility = graph_manager.get_nearest_resource(
            goal.target_location, "health"
        )
        return 0.7 * health + 0.3 * motives.health_motive.value

    def calculate_safety_goal_importance(self, goal, motives):
        # Calculate the importance of safety goals
        return safety_factor * goal.urgency + motives.stability_motive.value

    def calculate_long_term_goal_importance(
        self, character, goal, graph_manager, motives
    ):
        # Calculate the importance of long-term goals
        progress = graph_manager.calculate_goal_progress(character.name, goal)
        return progress * goal.urgency + motives.hope_motive.value

    def calculate_utility(self, action, character):
 
        """Calculate action utility based on multiple factors using integrated utility functions"""
        try:
            # Import utility functions
            import tiny_utility_functions as util_funcs
            
            character_state = util_funcs.native_character_state(character, self.graph_manager)
            
            # Get current goal if available - GOAPPlanner doesn't manage goals directly
            current_goal = None
            # Goals should be passed in as parameters, not stored in planner
                
            # Use the comprehensive utility calculation
            if character_state and not (hasattr(action, 'satisfaction') and not getattr(action, 'effects', None)):
                utility = util_funcs.calculate_native_action_utility(character_state, action, current_goal)
                return utility
            
        except Exception as e:
            print(f"Warning: Error in utility calculation, falling back to basic method: {e}")
        
        # Fallback to basic utility calculation

        if isinstance(action, dict):
            # Handle dictionary format
            satisfaction = action.get("satisfaction", 0)
            energy_cost = action.get("energy_cost", 0)
            urgency = action.get("urgency", 1)
            base_utility = satisfaction - energy_cost
        else:
            # Handle Action object format
            satisfaction = getattr(action, "satisfaction", 0)
            energy_cost = getattr(action, "cost", 0)
            urgency = getattr(action, "urgency", 1)
            base_utility = satisfaction - energy_cost

        # Get character state properly instead of using empty dictionary
        character_state = {}
        if hasattr(character, "get_state"):

          
            try:
                char_state = character.get_state()
                # Adjust utility based on character's current needs
                if hasattr(char_state, 'dict_or_obj') and isinstance(char_state.dict_or_obj, dict):
                    state_dict = char_state.dict_or_obj
                    if "energy" in state_dict and energy_cost > 0:
                        energy_factor = state_dict["energy"] / 100.0  # Normalize to 0-1
                        base_utility *= energy_factor
            except Exception:
                pass  # Continue with base utility if state access fails

            char_state_obj = character.get_state()
            if hasattr(char_state_obj, 'dict_or_obj'):
                character_state = char_state_obj.dict_or_obj if isinstance(char_state_obj.dict_or_obj, dict) else {}
            elif hasattr(char_state_obj, '__getitem__'):
                # Handle State object with dictionary-like access
                try:
                    character_state = {"energy": char_state_obj.get("energy", 100)}
                except:
                    character_state = {}
        
        # Adjust utility based on character's current needs using the populated character_state
        if character_state and energy_cost > 0:
            energy = character_state.get("energy", 100)
            if energy > 0:
                energy_factor = energy / 100.0  # Normalize to 0-1
                base_utility *= energy_factor
            
            # Consider other character state factors
            health = character_state.get("health", 100)
            if health < 50:  # Low health reduces utility for high-cost actions
                health_factor = health / 100.0
                base_utility *= health_factor
 


        # Apply urgency multiplier
        final_utility = base_utility * urgency

        return final_utility

    def evaluate_utility(self, plan, character):

        """
        Evaluate the utility of a plan by finding the action with highest utility.
        Fixed to properly use character state instead of empty dictionary.
        """
 
        if not plan:
            return None

        # Get character state properly instead of using empty dictionary
        character_state = {}
        if hasattr(character, "get_state"):
            char_state_obj = character.get_state()
            if hasattr(char_state_obj, 'dict_or_obj'):
                character_state = char_state_obj.dict_or_obj if isinstance(char_state_obj.dict_or_obj, dict) else {}

        try:
 
            # Import utility functions
            import tiny_utility_functions as util_funcs
            
            character_state = util_funcs.native_character_state(character, self.graph_manager)
                
            # Get current goal if available - should be passed as parameter
            current_goal = None
            # Goals should be passed in as parameters, not stored in planner
            
            # Use comprehensive plan utility calculation if we have character state
            if character_state:
                plan_utility = util_funcs.calculate_native_plan_utility(character_state, plan, current_goal)
                
                # Return the action with highest individual utility within the plan
                best_action = None
                best_utility = float('-inf')
                
                for action in plan:
                    action_utility = self.calculate_utility(action, character)
                    if action_utility > best_utility:
                        best_utility = action_utility
                        best_action = action
                        
                return best_action if best_action else plan[0]
                
        except Exception as e:
            print(f"Warning: Error in plan utility evaluation, falling back to basic method: {e}")

        # Fallback to basic utility evaluation
        try:

            return max(plan, key=lambda x: self.calculate_utility(x, character))
        except (TypeError, ValueError) as e:
            print(f"Error evaluating plan utility: {e}")
            return plan[0] if plan else None

    def evaluate_feasibility_of_goal(self, goal, state, *, actions=None):
        """Production Goals are feasible when reachable within existing search bounds.

        False means no plan was found within 1000 iterations / MAX_PLAN_LENGTH,
        not a proof of global impossibility. Legacy goal formats retain their
        existing predicate behavior. This operation never executes actions.
        """
        if callable(getattr(goal, "iter_completion_conditions", None)):
            from actions import _resolve_action_entity
            try:
                actor, _ = _resolve_action_entity(
                    self.graph_manager or goal.environment, goal.character, 'character')
            except (AttributeError, KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Goal {goal.name!r}, actor: {error}") from error
            if goal.check_completion(state):
                return True
            return self.plan_actions(actor, goal, state, actions) is not None
        if not goal or not state:
            return False

        # Handle different goal formats
        if hasattr(goal, "completion_conditions"):
            # Goal object with completion conditions
            conditions = goal.completion_conditions
            if isinstance(conditions, dict):
                return all(state.get(k, 0) >= v for k, v in conditions.items())
            elif isinstance(conditions, list):
                # Assume conditions are callable functions
                return all(
                    condition(state) if callable(condition) else True
                    for condition in conditions
                )
        elif isinstance(goal, dict):
            # Dictionary format goal
            return all(
                state.get(k, 0) >= v
                for k, v in goal.items()
                if isinstance(v, (int, float))
            )

        # Default to feasible if we can't determine otherwise
        return True



    def _calculate_action_priority(self, action, character):
        """
        Calculate action priority based on cost and utility.
        Replaces magic number 0.05 with UTILITY_INFLUENCE_FACTOR constant.
        Uses character state properly instead of empty dictionary.
        """
        # Get character state instead of using empty dictionary
        character_state = {}
        if hasattr(character, 'get_state'):
            char_state_obj = character.get_state()
            if hasattr(char_state_obj, 'dict_or_obj'):
                character_state = char_state_obj.dict_or_obj if isinstance(char_state_obj.dict_or_obj, dict) else {}
        
        cost = self._calculate_action_cost(action, character)
        utility = self.calculate_utility(action, character)
        
        # Calculate priority with utility influence
        # Lower priority number means higher priority
        base_priority = cost
        utility_adjustment = utility * self.UTILITY_INFLUENCE_FACTOR
        
        # Higher utility should result in lower priority number (higher actual priority)
        priority = base_priority - utility_adjustment
        
        return max(priority, 0.1)  # Ensure priority is not negative


