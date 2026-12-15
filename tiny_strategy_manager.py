"""
Depending on the type of planning (e.g., career, daily activities, relationship management), different nodes and edges are highlighted or prioritized during the analysis.
GOAP (Goal-Oriented Action Planning)
Purpose: To create a series of actions that lead to achieving a specific goal.
Implementation Strategy:
Design a GOAP system that operates on a set of possible actions, each with conditions and effects that are defined generically enough to apply to various goals.
Implement action selection based on the current state of the world and the desired end state, using a cost function that might include time, resource expenditure, emotional cost, etc., which can adapt to the type of goal.
Utility Evaluation
Purpose: To assess and rank possible actions based on their expected utility.
Implementation Strategy:
Define a utility function that inputs various factors like character preferences, potential rewards, risks, and long-term impacts.
This function should dynamically weigh these factors according to the current planning focus—whether it's deciding on a daily activity or a life-changing decision like a job change.

This module integrates the GOAP system and the graph manager to formulate comprehensive strategies based on events.
"""

from tiny_goap_system import (GOAPPlanner, UnsupportedPlanningAction,
                              _copy_planning_value, _freeze_planning_value)
from tiny_utility_functions import (
    calculate_action_utility,
    build_utility_action_view,
    build_signed_remaining_goal,
    normalize_state_for_utility,
    native_character_state,
    GoalEvaluationError,
    normalize_job_name,
    Goal,
)  # evaluate_utility seems to be for plans
from actions import (Action, BuyFoodAction, DropItemAction, EatAction as OwnedEatAction, TradeAction,
                     WorkAction as ShiftAction,
                     State, Condition, owned_eat_actions,
                     _resolve_action_entity, resolve_registered_actor)
import logging
import time
import random
import re
import math
from copy import copy
from dataclasses import dataclass, field, replace
from uuid import UUID, uuid4
from actions import _canonical_attribute
from runtime_recovery import WorldIntegrityError

# AI providers are imported only when an enabled decision requests them.
PromptBuilder = TinyBrainIO = OutputInterpreter = None

logger = logging.getLogger(__name__)

# Constants for goal targets (native 0-100 need scale, #740)
SATISFACTION_TARGET = 80  # 80 points of satisfaction
ENERGY_TARGET = 65  # 65 points of energy

# LLM decision thresholds (compared against the normalized consumer snapshot,
# where 0-1 values come from dividing native 0-100 needs by 100)
CRISIS_THRESHOLD = 0.3  # Below 30% on critical stats
VARIETY_PROBABILITY = 0.2  # 20% chance for variety

# Constants for strategic LLM invocation criteria
# These thresholds determine when to use LLM vs utility-based planning
CRISIS_THRESHOLD = 0.3          # Below 30% on critical stats triggers LLM use
SOCIAL_COMPLEXITY_THRESHOLD = 0.7  # Above 70% social complexity triggers LLM
NOVELTY_THRESHOLD = 0.6         # Above 60% novelty score triggers LLM
GOAL_COMPLEXITY_THRESHOLD = 0.7 # Above 70% goal complexity triggers LLM
VARIETY_PROBABILITY = 0.2       # 20% chance to use LLM for emergent behavior


# Define placeholder/simplified Action classes for use within StrategyManager if not using complex ones from actions.py
# These are structured to be compatible with calculate_action_utility


def _copy_request_condition(condition):
    frozen = copy(condition)
    frozen.satisfy_value = _copy_planning_value(condition.satisfy_value)
    return frozen


@dataclass(frozen=True, eq=False)
class PlanRequest:
    """A fixed goal contract; entities and Actions retain their registered identity."""
    actor_uuid: UUID
    goal: object
    source: str = 'explicit'
    priority: tuple = (1, 0)
    extra_actions: tuple = ()
    request_id: str = field(default_factory=lambda: str(uuid4()))

    def __post_init__(self):
        if not isinstance(self.actor_uuid, UUID):
            object.__setattr__(self, 'actor_uuid', UUID(self.actor_uuid))
        goal = copy(self.goal)
        if hasattr(goal, 'target_effects'):
            goal.target_effects = _copy_planning_value(goal.target_effects)
        if hasattr(goal, 'completion_conditions'):
            goal.completion_conditions = {
                bucket: tuple(_copy_request_condition(condition) for condition in conditions)
                for bucket, conditions in goal.completion_conditions.items()}
        object.__setattr__(self, 'goal', goal)
        object.__setattr__(self, 'extra_actions', tuple(self.extra_actions))
        priority = tuple(self.priority)
        if len(priority) != 2 or any(type(v) not in (int, float) or not math.isfinite(v) for v in priority):
            raise ValueError('Request priority must contain two finite numbers')
        object.__setattr__(self, 'priority', priority)


@dataclass(frozen=True, eq=False)
class PlanProposal:
    request: PlanRequest
    outcome: str
    actions: tuple = ()
    reason: str = ''


class EatAction(OwnedEatAction):
    """Compatibility constructor for callers of the old strategy helper."""

    def __init__(self, name="Eat", cost=0.1, effects=None, item_name="food", graph_manager=None):
        super().__init__(item_name, name=f'{name} {item_name}', cost=cost,
                         graph_manager=graph_manager)


class SleepAction(Action):
    def __init__(
        self, name="Sleep", cost=0.0, effects=None, graph_manager=None, preconditions=None
    ):  # Sleeping might have time cost, but 0 for this model
        super().__init__(
            name=name, preconditions=preconditions if preconditions is not None else {},
            effects=effects if effects else [], cost=cost, graph_manager=graph_manager
        )


class WorkAction(Action):
    def __init__(self, name="Work", cost=0.3, effects=None, preconditions=None, graph_manager=None):
        super().__init__(
            name=name,
            preconditions=preconditions if preconditions is not None else {},
            effects=effects if effects else [],
            cost=cost,
            graph_manager=graph_manager,
        )


class NoOpAction(Action):
    def __init__(self, name="NoOp", cost=0.0, effects=None, graph_manager=None):
        super().__init__(
            name=name, preconditions={}, effects=effects if effects else [], cost=cost, graph_manager=graph_manager
        )


class WanderAction(Action):  # Example generic action
    def __init__(self, name="Wander", cost=0.1, effects=None, graph_manager=None):
        super().__init__(
            name=name, preconditions={}, effects=effects if effects else [], cost=cost, graph_manager=graph_manager
        )


class StrategyManager:
    """
    The StrategyManager class is responsible for managing the strategies used in goal-oriented action planning and utility evaluation.
    """

    CRISIS_THRESHOLD = CRISIS_THRESHOLD
    VARIETY_PROBABILITY = VARIETY_PROBABILITY

    def __init__(self, use_llm=False, model_name=None, graph_manager=None):
        if graph_manager is not None:
            self.graph_manager = graph_manager
        else:
            try:
                from tiny_globals import get_global_graph_manager
                self.graph_manager = get_global_graph_manager()
            except ImportError:
                self.graph_manager = None
            
        # Initialize GOAP planner with graph manager
        try:
            self.goap_planner = GOAPPlanner(self.graph_manager)
        except Exception as e:
            self.goap_planner = None
            logging.error(f"Failed to initialize GOAPPlanner: {e}")
 
        self.use_llm = use_llm

        self.model_name = model_name or "alexredna/TinyLlama-1.1B-Chat-v1.0-reasoning-v2"
        self.brain_io = None
        self.output_interpreter = None
        self.llm_status = "not_initialized" if self.use_llm else "disabled"
        self.llm_load_error = None

        # Track characters using LLM for strategy decisions
        self._characters_using_llm = set()

    def _ensure_llm(self):
        """Initialize an explicitly enabled AI decision provider once on demand."""
        global TinyBrainIO, PromptBuilder, OutputInterpreter
        if not self.use_llm:
            return False
        if self.llm_status == "unavailable":
            return False
        if self.brain_io is not None and self.output_interpreter is not None:
            self.llm_status = "ready"
            return True
        try:
            if TinyBrainIO is None:
                from tiny_brain_io import TinyBrainIO
            if PromptBuilder is None:
                from tiny_prompt_builder import PromptBuilder
            if OutputInterpreter is None:
                from tiny_output_interpreter import OutputInterpreter
            provider = TinyBrainIO(self.model_name)
            if provider.model is None:
                cause = provider.load_error
                raise RuntimeError(f"LLM model unavailable: {cause or self.model_name}") from cause
            self.brain_io = provider
            self.output_interpreter = OutputInterpreter(graph_manager=self.graph_manager)
            self.llm_status = "ready"
            return True
        except (ImportError, OSError, RuntimeError) as error:
            self.llm_load_error = error
            self.llm_status = "unavailable"
            logger.warning("Requested LLM capability unavailable: %s", error)
            return False

    def enable_llm_for_character(self, character):
        """Enable LLM decision-making for a specific character."""
        if hasattr(character, 'name'):
            char_id = character.name
        else:
            char_id = str(character)
            
        if hasattr(character, 'use_llm_decisions'):
            character.use_llm_decisions = True
            
        self._characters_using_llm.add(char_id)
        logger.info(f"Enabled LLM decisions for character: {char_id}")

    def disable_llm_for_character(self, character):
        """Disable LLM decision-making for a specific character."""
        if hasattr(character, 'name'):
            char_id = character.name
        else:
            char_id = str(character)
            
        if hasattr(character, 'use_llm_decisions'):
            character.use_llm_decisions = False
            
        self._characters_using_llm.discard(char_id)
        logger.info(f"Disabled LLM decisions for character: {char_id}")

    def enable_llm_for_characters(self, characters, character_names=None):
        """Enable LLM decision-making for multiple characters.
        
        Args:
            characters: List of character objects
            character_names: Optional list of character names to enable (enables all if None)
        """
        for character in characters:
            if character_names is None or character.name in character_names:
                self.enable_llm_for_character(character)

    def should_use_llm_for_decision(self, character, situation_context: dict = None) -> bool:
        """
        Strategic decision logic for when to invoke LLM vs utility-based planning.
        
        This method implements the core strategy for determining when LLM-based decisions
        provide value over utility-based planning. The decision is made through a series
        of criteria checks, each representing a different scenario where LLM excels.
        
        ## LLM is beneficial for:
        
        1. **Complex Social Situations**: Nuanced social interactions require understanding
           of relationship dynamics, emotional states, and social context that LLMs handle well.
           Threshold: social_complexity > SOCIAL_COMPLEXITY_THRESHOLD (0.7)
           
        2. **Novel Scenarios**: Situations outside routine patterns where pre-defined utility
           functions may not capture the full decision space.
           Threshold: novelty_score > NOVELTY_THRESHOLD (0.6)
           
        3. **Crisis Situations**: High-stakes decisions where character survival is at risk
           require creative problem-solving beyond simple optimization.
           Threshold: Any critical stat < CRISIS_THRESHOLD (0.3)
           
        4. **Complex Goals**: Multi-step or ambiguous goals that benefit from natural language
           reasoning and long-term planning.
           Threshold: goal.complexity > GOAL_COMPLEXITY_THRESHOLD (0.7)
           
        5. **Emergent Behavior**: Periodic use of LLM for variety and unpredictability,
           creating more engaging and less deterministic behavior.
           Probability: VARIETY_PROBABILITY (0.2 = 20% chance)
        
        ## Decision Flow:
        
        The method evaluates criteria in order of importance:
        - LLM availability check (components must be initialized)
        - Explicit override (force_llm flag)
        - Crisis detection (prioritized for survival)
        - Social complexity check
        - Novelty assessment
        - Goal complexity evaluation
        - Random variety injection
        
        Each positive match logs the reason for LLM invocation for debugging and analysis.
        
        ## Fallback Strategy:
        
        If LLM components are unavailable or LLM call fails, the system automatically
        falls back to utility-based planning (see get_enhanced_daily_actions).
        
        Args:
            character: The character making the decision. Used to assess current state.
            situation_context: Optional dict with contextual information:
                - 'force_llm' (bool): Override to force LLM use
                - 'social_complexity' (float 0-1): Complexity of social situation
                - 'novelty_score' (float 0-1): How unusual/novel the situation is
                - 'event_type' (str): Type of event triggering decision
                
        Returns:
            bool: True if LLM should be used, False for utility-based planning
            
        Example:
            ```python
            context = {
                'social_complexity': 0.8,
                'novelty_score': 0.5,
                'event_type': 'social_gathering'
            }
            use_llm = strategy_manager.should_use_llm_for_decision(character, context)
            ```
            
        See Also:
            - get_enhanced_daily_actions(): Implements the strategic routing
            - decide_action_with_llm(): Handles LLM-based decision making
            - get_daily_actions(): Handles utility-based decision making
        """
        char_name = getattr(character, 'name', 'Unknown')
        
        # Track decision metadata for logging
        decision_metadata = {
            'character': char_name,
            'timestamp': time.time(),
            'criteria_checks': []
        }
        
        # Check 0: LLM availability
        if not self.use_llm or not self._ensure_llm():
            logger.debug(f"LLM components unavailable for {char_name}, using utility-based planning")
            decision_metadata['reason'] = 'llm_unavailable'
            self._log_decision(decision_metadata, False)
            return False
        
        # Check 1: Explicit LLM override
        if situation_context and situation_context.get('force_llm', False):
            reason = situation_context.get('force_llm_reason', 'explicit_override')
            logger.info(
                f"LLM Decision: {char_name} - FORCED via explicit override "
                f"(reason: {reason})"
            )
            decision_metadata['reason'] = 'forced_override'
            decision_metadata['override_reason'] = reason
            self._log_decision(decision_metadata, True)
            return True
        
        # Check 2: Crisis situation (low critical stats) - prioritized for survival
        character_state = self.get_character_state_dict(character)
        critical_stats = ['health', 'mental_health', 'energy']
        crisis_stats = []
        
        for stat in critical_stats:
            stat_value = character_state.get(stat, 1.0)
            if stat_value < CRISIS_THRESHOLD:
                crisis_stats.append((stat, stat_value))
        
        if crisis_stats:
            crisis_details = ', '.join([f"{stat}={val:.2f}" for stat, val in crisis_stats])
            logger.info(
                f"LLM Decision: {char_name} - CRISIS DETECTED "
                f"({crisis_details} < {CRISIS_THRESHOLD})"
            )
            decision_metadata['reason'] = 'crisis'
            decision_metadata['crisis_stats'] = crisis_stats
            decision_metadata['threshold'] = CRISIS_THRESHOLD
            self._log_decision(decision_metadata, True)
            return True
        
        # Check 3: Complex social interactions
        social_complexity = situation_context.get('social_complexity', 0) if situation_context else 0
        if social_complexity > SOCIAL_COMPLEXITY_THRESHOLD:
            logger.info(
                f"LLM Decision: {char_name} - HIGH SOCIAL COMPLEXITY "
                f"({social_complexity:.2f} > {SOCIAL_COMPLEXITY_THRESHOLD})"
            )
            decision_metadata['reason'] = 'social_complexity'
            decision_metadata['social_complexity'] = social_complexity
            decision_metadata['threshold'] = SOCIAL_COMPLEXITY_THRESHOLD
            self._log_decision(decision_metadata, True)
            return True
        
        # Check 4: Novel/unusual situations
        novelty_score = situation_context.get('novelty_score', 0) if situation_context else 0
        if novelty_score > NOVELTY_THRESHOLD:
            logger.info(
                f"LLM Decision: {char_name} - NOVEL SITUATION "
                f"({novelty_score:.2f} > {NOVELTY_THRESHOLD})"
            )
            decision_metadata['reason'] = 'novelty'
            decision_metadata['novelty_score'] = novelty_score
            decision_metadata['threshold'] = NOVELTY_THRESHOLD
            self._log_decision(decision_metadata, True)
            
        # Use LLM periodically for variety and emergent behavior (1 in 5 decisions)
        import random
        if random.random() < self.VARIETY_PROBABILITY:  # 20% chance for variety
            logger.info(f"Using LLM for variety in decision-making for {getattr(character, 'name', 'character')}")
            return True
        
        # Check 5: Complex goals requiring sophisticated planning
        if hasattr(character, 'get_current_goal'):
            current_goal = character.get_current_goal()
            if current_goal:
                goal_complexity = getattr(current_goal, 'complexity', 0)
                goal_name = getattr(current_goal, 'name', 'unknown')
                
                if goal_complexity > GOAL_COMPLEXITY_THRESHOLD:
                    logger.info(
                        f"LLM Decision: {char_name} - COMPLEX GOAL "
                        f"('{goal_name}' complexity={goal_complexity:.2f} > {GOAL_COMPLEXITY_THRESHOLD})"
                    )
                    decision_metadata['reason'] = 'goal_complexity'
                    decision_metadata['goal_name'] = goal_name
                    decision_metadata['goal_complexity'] = goal_complexity
                    decision_metadata['threshold'] = GOAL_COMPLEXITY_THRESHOLD
                    self._log_decision(decision_metadata, True)
                    return True
        
        # Check 6: Variety and emergent behavior
        variety_roll = random.random()
        if variety_roll < VARIETY_PROBABILITY:
            logger.info(
                f"LLM Decision: {char_name} - VARIETY/EMERGENT BEHAVIOR "
                f"(roll={variety_roll:.3f} < {VARIETY_PROBABILITY})"
            )
            decision_metadata['reason'] = 'variety'
            decision_metadata['variety_roll'] = variety_roll
            decision_metadata['probability'] = VARIETY_PROBABILITY
            self._log_decision(decision_metadata, True)
            return True
        
        # Default: Use utility-based planning for routine decisions
        logger.debug(
            f"LLM Decision: {char_name} - ROUTINE SITUATION, using utility-based planning"
        )
        decision_metadata['reason'] = 'routine'
        self._log_decision(decision_metadata, False)
        return False
    
    def _log_decision(self, metadata: dict, use_llm: bool):
        """
        Log LLM decision metadata for analysis and debugging.
        
        This method creates a structured log entry for each decision made about
        whether to use LLM or utility-based planning. These logs can be aggregated
        to analyze decision patterns and optimize thresholds.
        
        Args:
            metadata: Dictionary containing decision context and criteria
            use_llm: Whether LLM was chosen (True) or utility-based planning (False)
        """
        # Track decision history if not already initialized
        if not hasattr(self, '_decision_history'):
            self._decision_history = []
        
        # Add decision outcome
        metadata['use_llm'] = use_llm
        metadata['decision_type'] = 'llm' if use_llm else 'utility'
        
        # Store in history (keep last 1000 decisions)
        self._decision_history.append(metadata)
        if len(self._decision_history) > 1000:
            self._decision_history = self._decision_history[-1000:]
        
        # Log structured decision for external analysis tools
        logger.debug(
            f"Decision Log: character={metadata['character']}, "
            f"decision={metadata['decision_type']}, "
            f"reason={metadata.get('reason', 'unknown')}"
        )

    def get_enhanced_daily_actions(self, character, time="morning", weather="clear", 
                                 situation_context: dict = None) -> list[Action]:
        """
        Enhanced daily action planning that strategically chooses between LLM and utility-based approaches.
        
        This method implements the strategic invocation logic to determine the best approach
        for each decision-making scenario. It integrates the full decision pipeline with
        proper fallback mechanisms and instrumentation.
        
        ## Decision Pipeline:
        
        1. **Strategic Routing**: Calls should_use_llm_for_decision() to determine approach
        2. **LLM Path**: If selected, uses decide_action_with_llm() for natural language reasoning
        3. **Fallback Path**: On LLM failure or routine situations, uses get_daily_actions()
        4. **Instrumentation**: All decisions are logged with context for analysis
        
        Args:
            character: Character making the decision
            time: Time of day context (e.g., "morning", "afternoon", "evening")
            weather: Weather conditions affecting decisions (e.g., "clear", "rainy", "stormy")
            situation_context: Optional context dict for strategic routing (see should_use_llm_for_decision)
            
        Returns:
            list[Action]: Prioritized list of actions for the character to execute
            
        See Also:
            - should_use_llm_for_decision(): Strategic routing logic
            - decide_action_with_llm(): LLM-based decision making
            - get_daily_actions(): Utility-based decision making
        """
        char_name = getattr(character, 'name', 'Unknown')
        
        # Log the decision request with context
        logger.debug(
            f"Action Planning Request: character={char_name}, time={time}, "
            f"weather={weather}, context={situation_context}"
        )
        
        # Determine whether to use LLM based on strategic considerations
        should_use_llm = self.should_use_llm_for_decision(character, situation_context)
        
        if should_use_llm:
            logger.info(
                f"Strategic Routing: {char_name} → LLM-based decision making "
                f"(time={time}, weather={weather})"
            )
            try:
                actions = self.decide_action_with_llm(character, time, weather)
                
                if actions and len(actions) > 0:
                    action_names = [getattr(a, 'name', str(a)) for a in actions]
                    logger.info(
                        f"LLM Decision Success: {char_name} selected {len(actions)} actions: "
                        f"{', '.join(action_names[:3])}{'...' if len(actions) > 3 else ''}"
                    )
                    return actions
                else:
                    logger.warning(
                        f"LLM Decision Returned Empty: {char_name} - falling back to utility-based"
                    )
                    
            except Exception as e:
                logger.error(
                    f"LLM Decision Failed: {char_name} - {type(e).__name__}: {str(e)} "
                    f"- falling back to utility-based"
                )
                # Track LLM failures for monitoring
                if not hasattr(self, '_llm_failure_count'):
                    self._llm_failure_count = 0
                self._llm_failure_count += 1
        else:
            logger.debug(
                f"Strategic Routing: {char_name} → Utility-based planning "
                f"(routine situation)"
            )
        
        # Use utility-based planning as default or fallback
        actions = self.get_daily_actions(character)
        
        if actions and len(actions) > 0:
            action_names = [getattr(a, 'name', str(a)) for a in actions]
            logger.debug(
                f"Utility Decision: {char_name} generated {len(actions)} actions: "
                f"{', '.join(action_names[:3])}{'...' if len(actions) > 3 else ''}"
            )
        else:
            logger.warning(f"Utility Decision Returned Empty: {char_name}")
        
        return actions
    
    def get_decision_analytics(self) -> dict:
        """
        Get analytics about LLM vs utility-based decision patterns.
        
        Analyzes the decision history to provide insights into:
        - Distribution of LLM vs utility-based decisions
        - Reasons for LLM invocation
        - Success/failure rates
        - Common patterns
        
        This information is valuable for:
        - Tuning decision thresholds
        - Understanding character behavior patterns
        - Debugging decision-making issues
        - Optimizing LLM usage costs
        
        Returns:
            dict: Analytics summary with the following keys:
                - 'total_decisions': Total number of recorded decisions
                - 'llm_decisions': Number of LLM-based decisions
                - 'utility_decisions': Number of utility-based decisions
                - 'llm_percentage': Percentage using LLM
                - 'reasons_breakdown': Count of each invocation reason
                - 'llm_failures': Number of LLM call failures (if tracked)
                
        Example:
            ```python
            analytics = strategy_manager.get_decision_analytics()
            print(f"LLM usage: {analytics['llm_percentage']:.1f}%")
            print(f"Top reason: {analytics['top_reason']}")
            ```
        """
        if not hasattr(self, '_decision_history'):
            return {
                'total_decisions': 0,
                'llm_decisions': 0,
                'utility_decisions': 0,
                'llm_percentage': 0.0,
                'reasons_breakdown': {},
                'message': 'No decision history available'
            }
        
        total = len(self._decision_history)
        llm_count = sum(1 for d in self._decision_history if d.get('use_llm', False))
        utility_count = total - llm_count
        
        # Count reasons for LLM invocation
        reasons = {}
        for decision in self._decision_history:
            if decision.get('use_llm', False):
                reason = decision.get('reason', 'unknown')
                reasons[reason] = reasons.get(reason, 0) + 1
        
        # Find most common reason
        top_reason = max(reasons.items(), key=lambda x: x[1])[0] if reasons else None
        
        analytics = {
            'total_decisions': total,
            'llm_decisions': llm_count,
            'utility_decisions': utility_count,
            'llm_percentage': (llm_count / total * 100) if total > 0 else 0.0,
            'reasons_breakdown': reasons,
            'top_reason': top_reason,
            'llm_failures': getattr(self, '_llm_failure_count', 0)
        }
        
        return analytics

    def _build_situation_context(self, event):
        """Create a situation context dict from an event for LLM decision heuristics."""
        context = {}
        if event is None:
            return context

        if hasattr(event, "type"):
            context["event_type"] = event.type
        if isinstance(event, dict):
            context["event_type"] = event.get("type", context.get("event_type"))

        importance = getattr(event, "importance", None)
        impact = getattr(event, "impact", None)
        if isinstance(event, dict):
            importance = event.get("importance", importance)
            impact = event.get("impact", impact)

        if importance is not None:
            context["event_importance"] = importance
        if impact is not None:
            context["event_impact"] = impact

        if context.get("event_type") in ["social", "celebration", "festival"]:
            context["social_complexity"] = 0.8
        if importance is not None and importance >= 8:
            context["force_llm"] = True

        return context

    def _coerce_goal(self, goal):
        """Ensure we return a Goal-like object with target_effects for GOAP."""
        if goal is None:
            return None
        if isinstance(goal, Goal):
            return goal
        if isinstance(goal, dict):
            return Goal(
                name=goal.get("name", "custom_goal"),
                target_effects=goal.get("target_effects", goal),
                priority=goal.get("priority", 0.5),
            )
        return goal

    def _gather_character_goals(self, character):
        goals = []
        if hasattr(character, "evaluate_goals"):
            try:
                evaluated = character.evaluate_goals()
                for entry in evaluated:
                    if isinstance(entry, (list, tuple)) and len(entry) == 2:
                        goals.append(entry[1])
                    else:
                        goals.append(entry)
            except GoalEvaluationError:
                raise
            except Exception as e:
                logger.debug(f"Failed to evaluate goals for {getattr(character, 'name', character)}: {e}")
        if hasattr(character, "goals"):
            try:
                for entry in character.goals or []:
                    if isinstance(entry, (list, tuple)) and len(entry) == 2:
                        goals.append(entry[1])
                    else:
                        goals.append(entry)
            except GoalEvaluationError:
                raise
            except Exception as e:
                logger.debug(f"Failed to read goals for {getattr(character, 'name', character)}: {e}")
        return goals

    def _normalize_event_importance(self, situation_context, default_importance):
        """Normalize event importance from 0-10 input scale to bounded 0-1 priority."""
        if not situation_context:
            return default_importance
        raw_importance = situation_context.get(
            "event_importance", situation_context.get("importance", default_importance * 10)
        )
        return min(max(raw_importance / 10.0, 0.0), 1.0)

    def _select_goal_for_event(self, character, event_type):
        """Select the most relevant goal based on event type and goal importance."""
        candidate_goals = self._gather_character_goals(character)
        event_type_goal = None
        if event_type:
            event_type_goal = self._goal_for_event_type(event_type)
            if event_type_goal is not None:
                candidate_goals.append(event_type_goal)

        candidate_goals = [self._coerce_goal(goal) for goal in candidate_goals if goal]
        if not candidate_goals:
            # Reuse the previously computed event_type_goal if available
            return event_type_goal

        if self.goap_planner and self.graph_manager and hasattr(self.goap_planner, "evaluate_goal_importance"):
            scored_goals = []
            for goal in candidate_goals:
                try:
                    # Verify goal has required structure before evaluation
                    if not isinstance(goal, Goal) and not (hasattr(goal, 'name') and hasattr(goal, 'target_effects')):
                        logger.warning(f"Goal {goal} lacks required structure for evaluation, using priority fallback")
                        scored_goals.append((getattr(goal, "priority", 0.5), goal))
                        continue
                    
                    score = (goal.evaluate_utility() if callable(getattr(goal, "iter_completion_conditions", None))
                             else goal.priority)
                    scored_goals.append((score, goal))
                except GoalEvaluationError:
                    raise
                except Exception as e:
                    logger.warning(f"Goal importance evaluation failed for {goal}: {e}")
                    scored_goals.append((getattr(goal, "priority", 0.5), goal))

            scored_goals.sort(key=lambda x: x[0], reverse=True)
            return scored_goals[0][1]

        candidate_goals.sort(key=lambda g: getattr(g, "priority", 0.5), reverse=True)
        return candidate_goals[0]

    def get_character_state_dict(self, character) -> dict:
        """
        Extracts a simplified dictionary representation of the character's state
        relevant for utility calculations.
        
        Args:
            character: Character object or dictionary with character state
        """
        state = {}
        
        # Handle different character input types
        if isinstance(character, dict):
            # Preserve existing values while aliasing wealth_money for GOAP/actions that use money.
            state = normalize_state_for_utility(character)
            if "money" not in state and "wealth_money" in state:
                try:
                    state["money"] = float(state.get("wealth_money", 0.0))
                except (TypeError, ValueError):
                    state["money"] = 0.0
            return state
        elif hasattr(character, '__dict__'):
            # If character is an object, extract attributes
            # Basic needs - assuming direct attribute access or simple getters
            # Normalize hunger/energy to 0-1 range if they aren't already.
            # For utility function: higher hunger = more need; lower energy = more need.
            def _normalize(value, divisor, default=0.5):
                try:
                    return float(value) / divisor
                except (TypeError, ValueError):
                    return default

            try:
                # #740: graph-first reads — registered node values win over the
                # object attributes for every need the node carries.
                graph_values = self._graph_values_for_character(character)
                state["hunger"] = _normalize(
                    graph_values.get("hunger_level", getattr(character, "hunger_level", None)), 100.0
                )  # Native 0-100 need (#740)
                state["energy"] = _normalize(
                    graph_values.get("energy", getattr(character, "energy", None)), 100.0
                )  # Native 0-100 need (#740)
                try:
                    state["money"] = float(
                        graph_values.get("wealth_money", getattr(character, "wealth_money", 0.0))
                    )
                except (TypeError, ValueError):
                    state["money"] = 0.0

                # Other 0-100 needs also normalize by 100 (#740); happiness is a
                # 0-1 fraction and passes through, and satisfaction is derived
                # from current_satisfaction for the consumer snapshot.
                state["social_wellbeing"] = _normalize(
                    graph_values.get("social_wellbeing", getattr(character, "social_wellbeing", None)), 100.0
                )
                state["mental_health"] = _normalize(
                    graph_values.get("mental_health", getattr(character, "mental_health", None)), 100.0
                )
                state["health"] = _normalize(
                    graph_values.get("health_status", getattr(character, "health_status", None)), 100.0
                )
                # Reads follow writes (#818 review): producers write
                # `satisfaction`, so prefer it over the current_satisfaction field.
                state["satisfaction"] = _normalize(
                    graph_values.get(
                        "satisfaction",
                        graph_values.get(
                            "current_satisfaction",
                            getattr(
                                character,
                                "satisfaction",
                                getattr(character, "current_satisfaction", None),
                            ),
                        ),
                    ),
                    100.0,
                )
                if hasattr(character, "happiness"):
                    try:
                        state["happiness"] = float(
                            graph_values.get("happiness", getattr(character, "happiness", 0.0))
                        )
                    except (TypeError, ValueError):
                        # Unusable happiness falls back to the 0.5 default rather
                        # than the satisfaction value (pinned contract).
                        state["happiness"] = 0.5
                else:
                    state["happiness"] = state["satisfaction"]
                state["job_performance"] = _normalize(
                    graph_values.get("job_performance", getattr(character, "job_performance", None)), 100.0
                )
            except (AttributeError, TypeError, ValueError) as e:
                logger.warning(f"Error extracting character state: {e}, using defaults")
                # Fallback to default values
                state = {
                    "hunger": 0.5,
                    "health": 0.5,
                    "energy": 0.5,
                    "money": 0.0,
                    "social_wellbeing": 0.5,
                    "mental_health": 0.5,
                    "health": 0.5,
                    "satisfaction": 0.5,
                    "happiness": 0.5,
                    "job_performance": 0.5,
                }
        else:
            # Fallback for simple character representation
            state = {
                "hunger": 0.5,
                "health": 0.5,
                "energy": 0.5,
                "money": 0.0,
                "social_wellbeing": 0.5,
                "mental_health": 0.5,
                "health": 0.5,
                "satisfaction": 0.5,
                "happiness": 0.5,
                "job_performance": 0.5,
            }

        return state

    def _graph_values_for_character(self, character):
        """Return the registered character node's values (graph-first reads, #740)."""
        graph_manager = getattr(self, "graph_manager", None)
        if graph_manager is None or isinstance(character, (str, dict)):
            return {}
        identifier = getattr(character, "name", None)
        if not identifier:
            return {}
        try:
            node_state = graph_manager.get_character_state(identifier)
        except Exception:
            return {}
        return native_character_state(node_state) if isinstance(node_state, dict) else {}

    def get_character_planning_state(self, character) -> dict:
        """Native-scale planning state for GOAP search and gates (#740).

        Graph-first when the character is registered with a graph manager and
        its node resolves, with the standalone Character-attribute fallback for
        graph-free callers. Canonical need keys let GOAP conditions and goal
        targets evaluate against the same snapshot.
        """
        state = self._standalone_planning_state(character)
        state.update(native_character_state(character))
        if self.graph_manager is not None:
            identifier = character.get('name') if isinstance(character, dict) else character
            try:
                registered = self.graph_manager.get_character_state(identifier)
            except (KeyError, ValueError, TypeError, AttributeError):
                registered = None
            if isinstance(registered, dict):
                state.update(native_character_state(registered))
                if 'job' not in registered:
                    state.pop('job', None)
                if 'inventory' not in registered and getattr(self.graph_manager, 'economic_simulation', None) is not None:
                    state.pop('inventory', None)
        return native_character_state(state)

    def _standalone_planning_state(self, character) -> dict:
        """Standalone native planning state from Character attributes (graph-free path)."""
        def _to_float(value, default):
            try:
                return float(value)
            except (TypeError, ValueError):
                return default

        if isinstance(character, dict):
            return dict(character)
        return {
            "energy": _to_float(getattr(character, "energy", 50.0), 50.0),
            "hunger_level": _to_float(getattr(character, "hunger_level", 30.0), 30.0),
            "health_status": _to_float(getattr(character, "health_status", 100.0), 100.0),
            "mental_health": _to_float(getattr(character, "mental_health", 50.0), 50.0),
            "social_wellbeing": _to_float(getattr(character, "social_wellbeing", 50.0), 50.0),
            "job_performance": _to_float(getattr(character, "job_performance", 20.0), 20.0),
            "satisfaction": _to_float(
                getattr(character, "satisfaction", getattr(character, "current_satisfaction", 0.0)), 0.0
            ),  # reads follow writes (#818 review)
            "happiness": _to_float(getattr(character, "happiness", 0.0), 0.0),
            "wealth_money": _to_float(getattr(character, "wealth_money", 0.0), 0.0),
            "money": _to_float(getattr(character, "wealth_money", 0.0), 0.0),
        }

    def _build_daily_action_candidates(self, character) -> list[Action]:
        """Construct candidates without discarding future-applicable actions."""
        potential_actions = []

        # --- Action Generation ---
        # 1. Generic Actions
        potential_actions.append(NoOpAction(graph_manager=self.graph_manager))
        potential_actions.append(
            WanderAction(effects=[{"targets": ["initiator"], "attribute": "energy", "change_value": -5}], graph_manager=self.graph_manager)
        )  # Wandering costs a little energy (native 0-100 scale, #740)

        # 2. Contextual Actions
        # Location and job determine which concrete candidates exist; current
        # energy is a precondition, not a reason to remove a future action.
        char_location_name = "Unknown"  # Default value

        if hasattr(character, 'location'):
            location = getattr(character, 'site', None) or character.location
            char_location_name = getattr(location, "name", "Unknown")
        elif isinstance(character, dict):
            char_location_name = character.get("location", "Unknown")
            
        LOW_ENERGY_THRESHOLD = 30  # Native 0-100 energy (0-1 constants × 100, #740)

        # Add actions that can improve satisfaction and energy to match common goals (native 0-100, #740)
        rest_action = Action(
            name="Rest",
            preconditions=[],
            effects=[
                {"targets": ["initiator"], "attribute": "energy", "change_value": 15},
                {"targets": ["initiator"], "attribute": "satisfaction", "change_value": 8}
            ],
            cost=0.1,
            graph_manager=self.graph_manager,
        )
        rest_action._daily_memory_activity = "rest"
        potential_actions.append(rest_action)
        
        # Leisure activity to improve satisfaction
        leisure_action = Action(
            name="Leisure Activity", 
            preconditions=[],
            effects=[
                {"targets": ["initiator"], "attribute": "satisfaction", "change_value": 12},
                {"targets": ["initiator"], "attribute": "happiness", "change_value": 0.08}
            ],
            cost=0.2,
            graph_manager=self.graph_manager,
        )
        leisure_action._daily_memory_activity = "leisure activity"
        potential_actions.append(leisure_action)
        
        # Exercise to improve energy and satisfaction
        exercise_action = Action(
            name="Exercise",
            preconditions=[],
            effects=[
                {"targets": ["initiator"], "attribute": "energy", "change_value": 10},
                {"targets": ["initiator"], "attribute": "satisfaction", "change_value": 6}
            ],
            cost=0.3,
            graph_manager=self.graph_manager,
        )
        potential_actions.append(exercise_action)

        inventory = self.get_character_planning_state(character).get('inventory')
        potential_actions.extend(owned_eat_actions(inventory, self.graph_manager, actor=character)[:2])

        # Sleep Action
        if char_location_name == "Home":
            sleep_effects = [
                {"targets": ["initiator"], "attribute": "energy", "change_value": 70}
            ]  # Restore 70 points of energy (native, #740)
            potential_actions.append(
                SleepAction(effects=sleep_effects, cost=0, graph_manager=self.graph_manager,
                            preconditions=[Condition("LowEnergyToSleep", "energy", None,
                                                     LOW_ENERGY_THRESHOLD, '<')])
            )  # Sleep itself has no direct cost other than time

        work = ShiftAction.for_actor(character, self.graph_manager)
        if work is not None:
            potential_actions.append(work)


        return potential_actions

    def get_daily_actions(self, character, current_goal=None, *, economic_view=None) -> list[Action]:
        """Return applicable immediate choices, ranked by utility, not a plan."""
        potential_actions = self._build_daily_action_candidates(character)
        economy = getattr(self.graph_manager, 'economic_simulation', None)
        if economy is not None:
            economic_view = economic_view if economic_view is not None else economy.decision_view(character)
            potential_actions = [action for action in potential_actions
                                 if not isinstance(action, (OwnedEatAction, ShiftAction))]
            potential_actions.extend(economic_view.offers)
        action_utilities = []
        character_state_dict = self.get_character_state_dict(character)
        if not character_state_dict:  # Basic error handling
            # Return some default if state can't be determined, or raise error
            return sorted(
                potential_actions, key=lambda x: x.name
            )  # Sort by name as fallback

        # #818 review: blocked actions are excluded from daily selection using
        # the same native planning snapshot GOAP search evaluates, so the
        # controller's first-action pick cannot select an impossible Work.
        native_planning_state = (economic_view.state if economic_view is not None else
                                 self.get_character_planning_state(character))
        planning_snapshot = State(native_planning_state)
        for action in potential_actions:
            if not action.preconditions_met(planning_snapshot):
                continue
            # #740 boundary: need deltas divide by 100 and absolute targets are
            # supplied as normalized signed remaining changes to the normalized
            # utility scoring; happiness and credits pass through. Deltas clamp
            # to the realizable change against the native snapshot (#818 review).
            utility = calculate_action_utility(
                character_state_dict,
                build_utility_action_view(action, native_planning_state),
                build_signed_remaining_goal(current_goal, character_state_dict),
            )
            action_utilities.append((action, utility))

        # Sort actions by utility in descending order
        sorted_actions = sorted(action_utilities, key=lambda x: (isinstance(x[0], DropItemAction), -x[1]))

        return [action_tuple[0] for action_tuple in sorted_actions]

    def decide_action_with_llm(
        self,
        character,
        time="morning",
        weather="clear",
        potential_actions=None,
        situation_context: dict = None,
    ) -> list[Action]:
        """
        Use LLM to make an intelligent decision about character actions.
        This integrates the full decision-making pipeline:
        Character Context → PromptBuilder → BrainIO → OutputInterpreter → Actions
        """
        if not self.use_llm or not self._ensure_llm():
            logger.warning(
                "LLM decision-making not available, falling back to utility-based actions"
            )
            return self.get_daily_actions(character)

        try:
            # Step 1: Generate potential actions using utility-based system
            economy = getattr(self.graph_manager, 'economic_simulation', None)
            economic_view = economy.decision_view(character) if economy is not None else None
            if potential_actions is None:
                potential_actions = (self.get_daily_actions(character, economic_view=economic_view)
                                     if economic_view is not None else self.get_daily_actions(character))
            elif economic_view is not None:
                live = {action.choice_id: action for action in economic_view.offers}
                potential_actions = [
                    action for action in potential_actions
                    if (getattr(action, 'choice_id', None) in live
                        or not isinstance(action, (OwnedEatAction, ShiftAction, TradeAction, DropItemAction)))
                ]
            if not potential_actions:
                return []
            if economic_view is not None:
                # The prompt and interpreter must see the identical selectable set.
                ordinary = [action for action in potential_actions if not hasattr(action, 'choice_id')][:5]
                visible = {id(action) for action in ordinary}
                potential_actions = [action for action in potential_actions
                                     if id(action) in visible or hasattr(action, 'choice_id')]
                ids = {getattr(action, 'choice_id', None) for action in potential_actions}
                economic_view = replace(economic_view,
                                        offers=tuple(action for action in economic_view.offers
                                                     if action.choice_id in ids))

            # Step 2: Create PromptBuilder for this character
            if not PromptBuilder:
                logger.warning("PromptBuilder not available, falling back to utility-based actions")
                return potential_actions[:1] if potential_actions else []
                
            prompt_builder = PromptBuilder(character, graph_manager=self.graph_manager)

            # Step 3: Generate action choices with utility scores from potential actions
            action_choices = []
            character_state_dict = self.get_character_state_dict(character)

            for i, action in enumerate(potential_actions if economic_view is not None else potential_actions[:5]):
                if hasattr(action, 'choice_id'):
                    # Render bound choices once, with IDs, in the inventory section.
                    continue
                action_name = getattr(action, "name", str(action))
                # Calculate utility for this action to show reasoning
                utility_score = calculate_action_utility(
                    character_state_dict,
                    build_utility_action_view(action, self.get_character_planning_state(character)),
                    build_signed_remaining_goal(
                        (
                            character.get_current_goal()
                            if hasattr(character, "get_current_goal")
                            else None
                        ),
                        character_state_dict,
                    ),
                )

                # Create detailed action choice with utility reasoning
                action_choice = f"{i+1}. {action_name} (Utility: {utility_score:.1f})"

                # Add action effects if available
                if hasattr(action, "effects") and action.effects:
                    effects_str = ", ".join(
                        [
                            f"{eff.get('attribute', '')}: {eff.get('change_value', 0):+.1f}"
                            for eff in action.effects
                            if eff.get("attribute")
                        ]
                    )
                    if effects_str:
                        action_choice += f" - Effects: {effects_str}"

                action_choices.append(action_choice)

            # Step 4: Generate LLM prompt with enhanced action choices and character context
            from tiny_prompt_builder import GoalContextError

            character_name = getattr(character, 'name', 'Character') if hasattr(character, 'name') else 'Character'
            try:
                options = {'economic_view': economic_view} if economic_view is not None else {}
                prompt = prompt_builder.generate_decision_prompt(
                    time, weather, action_choices, character_state_dict, **options)
            except GoalContextError:
                # The context boundary has already diagnosed the failure.
                return potential_actions[:1]

            # Step 5: Query LLM
            logger.debug(
                f"Sending prompt to LLM for {character_name}: {prompt[:100]}..."
            )
            llm_responses = self.brain_io.input_to_model([prompt])

            if not llm_responses or len(llm_responses) == 0:
                logger.warning(f"No LLM response received for {character_name}")
                return potential_actions[:1]  # Return top utility action as fallback

            # Handle different response formats from LLM
            try:
                if isinstance(llm_responses[0], tuple):
                    llm_response_text = llm_responses[0][0]
                elif isinstance(llm_responses[0], str):
                    llm_response_text = llm_responses[0]
                else:
                    llm_response_text = str(llm_responses[0])
            except (IndexError, TypeError) as parse_error:
                logger.warning(f"Error parsing LLM response format: {parse_error}")
                return potential_actions[:1]
            logger.debug(f"LLM response for {character_name}: {llm_response_text}")

            # Step 6: Interpret LLM response
            try:
                selected_actions = self.output_interpreter.interpret_response(
                    llm_response_text, character, potential_actions
                )

                if selected_actions and len(selected_actions) > 0:
                    logger.info(
                        f"LLM selected action for {character_name}: {[a.name for a in selected_actions]}"
                    )
                    return selected_actions
                else:
                    logger.warning(
                        f"LLM response could not be interpreted for {character_name}"
                    )
                    return potential_actions[:1]  # Fallback to top utility action

            except WorldIntegrityError:
                raise
            except Exception as interpretation_error:
                logger.error(
                    f"Error interpreting LLM response for {character_name}: {interpretation_error}"
                )
                return potential_actions[:1]  # Fallback to top utility action

        except WorldIntegrityError:
            raise
        except Exception as e:
            character_name = getattr(character, 'name', 'Character') if hasattr(character, 'name') else 'Character'
            logger.error(f"Error in LLM decision-making for {character_name}: {e}")
            # Always fallback to utility-based decision making
            return self.get_daily_actions(character)[:1]

    # --- Other methods from the original file (potentially needing updates) ---
    def resolve_actor(self, identifier):
        """Resolve UUID/exact name first; accept a casefold alias only if unique."""
        return resolve_registered_actor(self.graph_manager, identifier)

    @staticmethod
    def _remembered_daily_activity(actor):
        """Read the latest important successful experience with a daily action."""
        recall = getattr(actor, "recall_recent_memories", None)
        if recall is None:
            return None
        try:
            memories = tuple(recall() or ())
        except WorldIntegrityError:
            raise
        except (AttributeError, TypeError, ValueError, RuntimeError) as error:
            logger.debug("Could not read optional daily preferences for %s: %s", actor.name, error)
            return None
        for memory in reversed(memories):
            score = getattr(memory, "importance_score", None)
            description = getattr(memory, "description", None)
            if (type(score) not in (int, float) or not 7 < score < math.inf
                    or not isinstance(description, str)):
                continue
            outcome = re.fullmatch(r"(rest|leisure activity) was (?:a success|successful)[.!]?",
                                   description.strip().casefold())
            if outcome:
                return outcome.group(1)
        return None

    def _daily_memory_candidate(self, actor, candidates):
        activity = self._remembered_daily_activity(actor)
        if activity is None:
            return None
        return next((action for action in candidates
                     if getattr(action, "_daily_memory_activity", None) == activity), None)

    def create_daily_request(self, character):
        actor = self.resolve_actor(character)
        return PlanRequest(actor.uuid, self._goal_for_event_type('new_day'),
                           source='daily', priority=(0, 0))

    def create_event_requests(self, events, *, default_subjects=(), on_invalid_subject=None):
        """Build requests without searching; an optional callback isolates bad actor references."""
        requests = []
        for event in events:
            read = event.get if isinstance(event, dict) else lambda key, default=None: getattr(event, key, default)
            event_type = str(read('_normalized_event_type') or read('type')
                             or read('event_type') or 'generic').strip().lower()
            context = self._build_event_context(event, event_type)
            subjects = []
            explicit = False
            for key in ('participants', 'characters', 'targets', 'character', 'subject'):
                value = read(key)
                if value is not None and not (isinstance(value, (list, tuple, set, frozenset)) and not value):
                    explicit = True
                    subjects.extend(value if isinstance(value, (list, tuple, set, frozenset)) else (value,))
            if not explicit:
                subjects = list(default_subjects)
            seen = set()
            for subject in subjects:
                try:
                    actor = self.resolve_actor(subject)
                except (KeyError, TypeError, ValueError) as error:
                    if on_invalid_subject is None:
                        raise
                    on_invalid_subject(subject, error)
                    continue
                if actor.uuid in seen:
                    continue
                seen.add(actor.uuid)
                importance = max(0, int(read('_normalized_importance', read('importance', 5))))
                impact = abs(int(read('_normalized_impact', read('impact', 0))))
                goal = self._goal_for_event_type(event_type, situation_context=context)
                extras = self._event_planning_actions(event_type, goal)
                requests.append(PlanRequest(actor.uuid, goal, source=f'event:{event_type}',
                                            priority=(importance, impact), extra_actions=extras))
        return requests

    def _event_planning_actions(self, event_type, goal):
        if event_type in ('crisis', 'disaster', 'emergency'):
            return (Action('Seek Safety', [], [
                {'targets':['initiator'], 'attribute':'safety', 'change_value':20},
                {'targets':['initiator'], 'attribute':'energy', 'change_value':-10}],
                cost=.2, graph_manager=self.graph_manager),
                Action('Help Others', [], [
                    {'targets':['initiator'], 'attribute':'social_wellbeing', 'change_value':15},
                    {'targets':['initiator'], 'attribute':'satisfaction', 'change_value':10}],
                    cost=.3, graph_manager=self.graph_manager))
        if event_type in ('work', 'task', 'project'):
            return (WorkAction(name='Contribute to Project', effects=[
                {'targets':['initiator'], 'attribute':'job_performance', 'change_value':10},
                {'targets':['initiator'], 'attribute':'energy', 'change_value':-15}],
                graph_manager=self.graph_manager),)
        if event_type in ('weather', 'environmental'):
            negative = goal.name == 'weather_adaptation'
            action_type = SleepAction if negative else WanderAction
            return (action_type(name='Take Shelter' if negative else 'Enjoy Outdoors', effects=[
                {'targets':['initiator'], 'attribute':'safety' if negative else 'happiness',
                 'change_value':15 if negative else .10},
                {'targets':['initiator'], 'attribute':'energy', 'change_value':10 if negative else 5}],
                graph_manager=self.graph_manager),)
        return ()

    def action_key(self, action, character):
        actor, node = _resolve_action_entity(self.graph_manager, character, 'character')
        conditions, effects = self.goap_planner._model_action(action, actor, node)
        # _model_action admits actor-local contracts only and normalizes binding.
        quote = (action.target, action.item_key, action.purchase_slot) if type(action) is BuyFoodAction else ()
        return (type(action).__module__, type(action).__qualname__, action.name, str(actor.uuid), quote,
                tuple((attribute, condition.operator, _freeze_planning_value(condition.satisfy_value))
                      for condition, attribute in conditions),
                tuple((effect.attribute, effect.operation, effect.change) for effect in effects))

    def goal_key(self, request):
        goal = request.goal
        if callable(getattr(goal, 'iter_completion_conditions', None)):
            conditions = []
            for condition in goal.iter_completion_conditions():
                target = condition.target
                if target is None or (isinstance(target, str) and target == 'initiator'):
                    target = request.actor_uuid
                elif isinstance(target, str) and target == 'target':
                    target = goal.target
                entity, _ = _resolve_action_entity(self.graph_manager, target)
                conditions.append((str(entity.uuid), _canonical_attribute(condition.attribute),
                                   condition.operator, _freeze_planning_value(condition.satisfy_value)))
            return ('conditions', tuple(conditions))
        return ('targets', _freeze_planning_value(goal.target_effects))

    def request_key(self, request):
        return (request.actor_uuid, request.source, self.goal_key(request),
                tuple(self.action_key(action, request.actor_uuid) for action in request.extra_actions))

    def request_candidates(self, request):
        actor = self.resolve_actor(request.actor_uuid)
        from tiny_economic_simulation import VILLAGE_PLAN_SOURCE
        if request.source == VILLAGE_PLAN_SOURCE:
            economy = getattr(self.graph_manager, 'economic_simulation', None)
            if getattr(economy, 'village_terms', None) is None:
                return []
            if request.extra_actions:
                return list(request.extra_actions)
            condition, = request.goal.iter_completion_conditions()
            kind = {('hunger_level', 'le'): OwnedEatAction, ('wealth_money', 'ge'): ShiftAction,
                    ('wealth_money', 'le'): BuyFoodAction}.get((condition.attribute, condition.operator))
            return [action for action in economy.decision_view(actor).offers if type(action) is kind]
        candidates = self._get_planning_actions(actor, request.extra_actions)
        if request.source.startswith('event:'):
            # A notification can request a project response, but it does not
            # authorize new wages. Scheduled shifts carry their own slot.
            candidates = [action for action in candidates if not isinstance(action, ShiftAction)
                          or any(action is explicit for explicit in request.extra_actions)]
        return candidates

    def candidate_keys(self, request):
        keys = set()
        for action in self.request_candidates(request):
            try:
                keys.add(self.action_key(action, request.actor_uuid))
            except (UnsupportedPlanningAction, KeyError, TypeError, ValueError):
                continue
        return keys

    def request_fingerprint(self, request):
        actor = self.resolve_actor(request.actor_uuid)
        planner = self.goap_planner
        state = planner._planning_snapshot(self._get_current_state_for_character(actor))
        reads = {_canonical_attribute(key) for key in getattr(request.goal, 'target_effects', {})}
        partners = []
        if callable(getattr(request.goal, 'iter_completion_conditions', None)):
            for condition in request.goal.iter_completion_conditions():
                target = condition.target
                if target is None or (isinstance(target, str) and target == 'initiator'):
                    target = actor
                elif isinstance(target, str) and target == 'target':
                    target = request.goal.target
                target, node = _resolve_action_entity(self.graph_manager, target)
                if target is actor:
                    reads.add('job' if condition.attribute == 'has_job' else _canonical_attribute(condition.attribute))
                else:
                    values = native_character_state(target)
                    if node is not None:
                        registered = dict(self.graph_manager.G.nodes[node])
                        if condition.attribute == 'has_job':
                            values = registered
                        else:
                            values.update(native_character_state(registered))
                    attribute = 'job' if condition.attribute == 'has_job' else _canonical_attribute(condition.attribute)
                    if attribute == 'job' and attribute in values:
                        values[attribute] = normalize_job_name(values[attribute])
                    partners.append((str(target.uuid), attribute,
                                     ('value', _freeze_planning_value(values[attribute]))
                                     if attribute in values else ('missing',)))
        catalog = []
        for action in self.request_candidates(request):
            try:
                key = self.action_key(action, actor)
                if type(action.cost) not in (int, float) or not math.isfinite(action.cost):
                    raise ValueError('Candidate cost must be finite')
                conditions, effects = planner._model_action(action, actor, actor)
                reads.update(attribute for _, attribute in conditions)
                reads.update(effect.attribute for effect in effects)
                catalog.append((key, action.cost))
            except (UnsupportedPlanningAction, KeyError, TypeError, ValueError):
                continue
        dependency_state = tuple((key, ('value', _freeze_planning_value(state.get(key)))
                                       if key in state.dict_or_obj else ('missing',))
                                 for key in sorted(reads))
        return (self.goal_key(request), dependency_state, tuple(partners),
                frozenset(catalog), planner.MAX_PLAN_LENGTH, planner.MAX_PLANNING_EXPANSIONS)

    def plan_request(self, request, *, excluded_action_keys=(), failed_action=None):
        try:
            actor = self.resolve_actor(request.actor_uuid)
            candidates = []
            for action in self.request_candidates(request):
                try:
                    key = self.action_key(action, actor)
                except (UnsupportedPlanningAction, KeyError, TypeError, ValueError):
                    continue
                if key not in excluded_action_keys:
                    candidates.append(action)
            preferred = (self._daily_memory_candidate(actor, candidates)
                         if request.source in ('daily', 'event:new_day') else None)
            preference = {"preferred_first_action": preferred} if preferred is not None else {}
            result = (self.handle_plan_execution_failure(
                          actor, request.goal, failed_action, actions=candidates, **preference)
                      if failed_action is not None else
                      self.plan_for_goal(actor, request.goal, actions=candidates, **preference))
            if result is None:
                return PlanProposal(request, 'NO_PLAN', reason='No sequence within planner bounds')
            return PlanProposal(request, 'PLAN' if result else 'SATISFIED', tuple(result))
        except WorldIntegrityError:
            raise
        except Exception as error:
            logger.warning('Planning request %s failed: %s', request.request_id, error)
            return PlanProposal(request, 'ERROR', reason=f'{type(error).__name__}: {error}')

    def update_strategy(self, events, subject="Emma"):
        """
        Updates strategy based on events using GOAP planning with optional LLM integration.
        Enhanced to handle various event types and respond meaningfully.
        """
        if events is None:
            events = []
        if not isinstance(events, (list, tuple, set)):
            events = [events]

        if not events:
            return self.plan_daily_activities(subject)

        plans = {}
        for event in events:
            event_type = self._get_event_type(event)
            affected_characters = self._get_affected_characters(event, subject)

            for character in affected_characters:
                character_obj = self._resolve_character(character)
                char_id = self._get_character_identifier(character_obj)
                situation_context = self._build_event_context(event, event_type)
                use_llm_for_strategy = (
                    self._should_use_llm_for_strategy(character_obj)
                    or self.should_use_llm_for_decision(character_obj, situation_context)
                )
                if event_type == "new_day":
                    plans[char_id] = self._handle_new_day_strategy(
                        character_obj, use_llm_for_strategy
                    )
                    continue

                if event_type in ["social", "celebration", "festival"]:
                    plans[char_id] = self._handle_social_event(event, character_obj, situation_context)
                    continue
                if event_type in ["economic", "trade", "market"]:
                    plans[char_id] = self._handle_economic_event(event, character_obj, situation_context)
                    continue
                if event_type in ["crisis", "disaster", "emergency"]:
                    plans[char_id] = self._handle_crisis_event(event, character_obj, situation_context)
                    continue
                if event_type in ["work", "task", "project"]:
                    plans[char_id] = self._handle_work_event(event, character_obj, situation_context)
                    continue
                if event_type in ["weather", "environmental"]:
                    plans[char_id] = self._handle_environmental_event(event, character_obj, situation_context)
                    continue

                if use_llm_for_strategy and self.should_use_llm_for_decision(
                    character_obj, situation_context
                ):
                    plans[char_id] = self.decide_action_with_llm(character_obj)
                    continue

                goal = self._goal_for_event_type(event_type, situation_context=situation_context)
                plans[char_id] = self.plan_for_goal(character_obj, goal)

        return plans

    def _build_event_context(self, event, event_type):
        context = {
            "event_type": event_type,
            "social_complexity": 0.0,
            "novelty_score": 0.0,
        }
        if event_type in ["social", "celebration", "festival"]:
            context["social_complexity"] = 0.9
        if event_type in ["crisis", "disaster", "emergency"]:
            context["force_llm"] = True
        if event_type not in ["new_day", "social", "economic", "work", "weather", "environmental", "crisis"]:
            context["novelty_score"] = 0.7
        for attr in ("impact", "importance", "time_of_day", "weather"):
            if hasattr(event, attr):
                context[attr] = getattr(event, attr)
            elif isinstance(event, dict) and attr in event:
                context[attr] = event.get(attr)
        return context

    def _get_event_type(self, event):
        if hasattr(event, "type"):
            return event.type
        if isinstance(event, dict):
            return event.get("type", "unknown")
        return str(type(event).__name__).lower()

    def _get_affected_characters(self, event, default_subject):
        def _is_mock_object(obj):
            if obj is None:
                return False
            obj_class = getattr(obj, "__class__", None)
            module = getattr(obj_class, "__module__", "") if obj_class is not None else ""
            return module.startswith("unittest.mock") or module.endswith(".mock")

        characters = []
        for attr in ("participants", "characters", "targets"):
            if hasattr(event, attr):
                participants = getattr(event, attr)
                if participants and not _is_mock_object(participants):
                    if isinstance(participants, (list, tuple, set)):
                        characters.extend(participants)
                    elif isinstance(participants, str) or hasattr(participants, "name"):
                        characters.append(participants)

        for attr in ("character", "subject"):
            if hasattr(event, attr):
                candidate = getattr(event, attr)
                if candidate and not _is_mock_object(candidate):
                    characters.append(candidate)

        if not characters:
            characters.append(default_subject)

        # Deduplicate while preserving order
        seen = set()
        unique = []
        for char in characters:
            identifier = self._get_normalized_identifier(char)
            if identifier not in seen:
                seen.add(identifier)
                unique.append(char)
        return unique

    def _get_character_identifier(self, character):
        return self._get_normalized_identifier(character)

    def _get_normalized_identifier(self, character):
        if isinstance(character, str):
            base = character
        elif isinstance(character, dict) and "name" in character:
            base = str(character.get("name"))
        elif hasattr(character, "name"):
            try:
                base = getattr(character, "name")
            except Exception:
                base = str(character)
        else:
            base = str(character)

        return base.strip().lower() if isinstance(base, str) else str(base).strip().lower()

    def _resolve_character(self, character):
        if not isinstance(character, str):
            return character

        if self.graph_manager:
            try:
                characters_map = getattr(self.graph_manager, "characters", None)
                if isinstance(characters_map, dict):
                    resolved = characters_map.get(character)
                    if resolved is not None:
                        return resolved

                get_character = getattr(self.graph_manager, "get_character", None)
                if callable(get_character):
                    resolved = get_character(character)
                    if resolved is not None:
                        if not hasattr(resolved, "name") or not isinstance(
                            getattr(resolved, "name", None), str
                        ):
                            logger.debug(
                                f"Resolved character object for '{character}' lacks a valid string 'name' attribute"
                            )
                        return resolved
            except Exception as e:
                logger.debug(f"Could not resolve character '{character}' from graph: {e}")
        return character

    def _should_use_llm_for_strategy(self, character):
        if hasattr(character, "use_llm_decisions"):
            return character.use_llm_decisions
        char_id = self._get_character_identifier(character)
        return hasattr(self, "_characters_using_llm") and char_id in self._characters_using_llm

    def _get_current_state_for_character(self, character):
        # #740: native planning state for GOAP (graph-first, standalone fallback)
        return State(self.get_character_planning_state(character))

    def _get_actions_for_character(self, character):
        if self.graph_manager is not None:
            identifier = character.get("name") if isinstance(character, dict) else getattr(character, "name", character)
            return self._convert_actions_to_objects(self.graph_manager.get_possible_actions(identifier))
        return self.get_daily_actions(character) or []

    def _convert_actions_to_objects(self, possible_actions):
        converted = []
        for action in possible_actions or []:
            if isinstance(action, Action):
                converted.append(action)
            elif isinstance(action, dict):
                candidate = action.get('action')
                if isinstance(candidate, Action):
                    converted.append(candidate)
                else:
                    logger.warning("Skipping graph action without a real executable Action: %s", action.get('name'))
            else:
                logger.warning("Skipping unsupported action type: %s", type(action).__name__)
        return converted

    def _get_planning_actions(self, character, extra_actions=()):
        """Keep enabling daily actions alongside real graph/event actions."""
        actor, _ = _resolve_action_entity(self.graph_manager, character, 'character')
        candidates = [action for action in self._build_daily_action_candidates(actor)
                      if not isinstance(action, OwnedEatAction)]
        inventory = self.get_character_planning_state(actor).get('inventory')
        candidates.extend(owned_eat_actions(inventory, self.graph_manager, actor=actor))
        if self.graph_manager is not None:
            candidates.extend(action for action in self._convert_actions_to_objects(
                self.graph_manager.get_possible_actions(actor))
                if not isinstance(action, OwnedEatAction))
        candidates.extend(extra_actions)
        result, seen = [], set()
        for action in candidates:
            if id(action) not in seen:
                seen.add(id(action))
                result.append(action)
        return result

    def _get_money_value(self, character_state):
        if isinstance(character_state, State):
            nested_state = getattr(character_state, "dict_or_obj", None)
            character_state = nested_state if nested_state is not None else character_state

        if isinstance(character_state, dict):
            for key in ("money", "wealth_money"):
                if key in character_state:
                    try:
                        return float(character_state.get(key, 0.0))
                    except (TypeError, ValueError):
                        return 0.0
        for key in ("money", "wealth_money"):
            if hasattr(character_state, key):
                try:
                    return float(getattr(character_state, key))
                except (TypeError, ValueError):
                    return 0.0
        return 0.0

    def _select_best_action(self, actions, character, current_goal=None):
        if not actions:
            return None

        character_state = self.get_character_state_dict(character)

        def _score(action):
            try:
                # #740 boundary: normalized deltas + signed remaining goal (see get_daily_actions)
                return calculate_action_utility(
                    character_state,
                    build_utility_action_view(action, self.get_character_planning_state(character)),
                    build_signed_remaining_goal(current_goal, character_state),
                )
            except (AttributeError, TypeError, ValueError):
                utility = getattr(action, "utility", None)
                return utility if isinstance(utility, (int, float)) else float("-inf")

        return max(actions, key=_score)

    def _goal_for_event_type(self, event_type, character_state=None, situation_context=None):
        """One native-unit goal policy shared by event producers."""
        context = situation_context or {}
        impact = context.get('event_impact', context.get('impact', 0))
        if not isinstance(impact, (int, float)) or not math.isfinite(impact):
            raise ValueError('Event impact must be a finite number')
        positive = max(0, impact)
        if event_type == 'new_day':
            name, targets, priority = 'daily_wellbeing', {'satisfaction': SATISFACTION_TARGET, 'energy': ENERGY_TARGET}, 0.8
        elif event_type in ('social', 'celebration', 'festival'):
            name, targets, priority = 'social_engagement', {
                'social_wellbeing': min(100, 80 + min(positive, 20)),
                'happiness': min(1.0, .75 + min(positive, 20) / 100)}, .8
        elif event_type in ('economic', 'trade', 'market'):
            name, targets, priority = 'economic_opportunity', {
                'wealth_money': 100 + min(positive * 2, 50), 'satisfaction': 70}, .9
        elif event_type in ('crisis', 'disaster', 'emergency'):
            name, targets, priority = 'crisis_response', {
                'safety': min(100, 90 + max(0, -impact)), 'energy': 60}, 1.0
        elif event_type in ('work', 'task', 'project'):
            name, targets, priority = 'work_productivity', {
                'job_performance': min(100, 85 + min(positive, 15)), 'satisfaction': 65}, .7
        elif event_type in ('weather', 'environmental') and impact < 0:
            name, targets, priority = 'weather_adaptation', {
                'safety': min(100, 80 + abs(impact)), 'energy': 70}, min(1.0, .8 + abs(impact) * .02)
        elif event_type in ('weather', 'environmental'):
            name, targets, priority = 'enjoy_weather', {
                'happiness': min(1.0, .8 + impact / 100), 'energy': 75}, .6
        else:
            name, targets, priority = 'balanced_response', {'satisfaction': 70, 'energy': 65}, .6
        if event_type not in ('crisis', 'disaster', 'emergency') and not (
                event_type in ('weather', 'environmental') and impact < 0):
            priority = self._normalize_event_importance(context, priority)
        return Goal(name=name, target_effects=targets, priority=priority)

    def _build_goals_for_event(self, event_type, character, current_state):
        character_state = {}
        if isinstance(current_state, State):
            dict_or_obj = getattr(current_state, "dict_or_obj", None)
            if isinstance(dict_or_obj, dict):
                character_state = dict_or_obj
            elif dict_or_obj is not None and hasattr(dict_or_obj, "__dict__"):
                # Fallback: use the object's __dict__ if it carries state as attributes
                character_state = dict_or_obj.__dict__
        if not character_state:
            character_state = self.get_character_planning_state(character)

        goals = [self._goal_for_event_type(event_type, character_state)]
        if event_type != "new_day":
            goals.append(
                Goal(
                    name="daily_wellbeing",
                    target_effects={
                        "satisfaction": max(character_state.get("satisfaction", 50), SATISFACTION_TARGET),
                        "energy": max(character_state.get("energy", 50), ENERGY_TARGET),
                    },
                    priority=0.6,
                )
            )
        return goals

    def _rank_goals(self, character, goals):
        if not goals:
            return []
        ranked = []
        for goal in goals:
            importance = getattr(goal, "priority", 0.5)
            if (
                self.goap_planner
                and self.graph_manager
                and hasattr(self.goap_planner, "evaluate_goal_importance")
                and hasattr(character, "__dict__")
            ):
                try:
                    importance = (goal.evaluate_utility() if callable(getattr(goal, "iter_completion_conditions", None))
                                  else goal.priority)
                except GoalEvaluationError:
                    raise
                except Exception as e:
                    logger.debug(f"Goal importance fallback for {goal.name}: {e}")
            try:
                goal.priority = importance
            except Exception as e:
                logger.warning(
                    "Failed to update priority for goal '%s' (%r): %s",
                    getattr(goal, "name", type(goal).__name__),
                    goal,
                    e,
                )
            ranked.append((importance, goal))
        ranked.sort(key=lambda item: item[0], reverse=True)
        return [goal for _, goal in ranked]

    def _filter_actions_for_event(self, event_type, actions):
        if not actions:
            return actions
        lowered = event_type.lower() if event_type else ""
        if lowered in ["social", "celebration", "festival"]:
            filtered = [
                a
                for a in actions
                if hasattr(a, "name")
                and any(
                    keyword in a.name.lower()
                    for keyword in [
                        "talk",
                        "social",
                        "help",
                        "meet",
                        "chat",
                        "party",
                        "greet",
                        "visit",
                        "friend",
                    ]
                )
            ]
            if not filtered:
                logger.warning(
                    "No social-specific actions found for event_type '%s'; falling back to all actions.",
                    event_type,
                )
                return actions
            return filtered
        if lowered in ["economic", "trade", "market", "work", "task", "project"]:
            filtered = [
                a
                for a in actions
                if hasattr(a, "name")
                and any(
                    keyword in a.name.lower()
                    for keyword in [
                        "work",
                        "trade",
                        "craft",
                        "build",
                        "sell",
                        "buy",
                        "earn",
                        "job",
                    ]
                )
            ]
            if not filtered:
                logger.warning(
                    "No economic/work-specific actions found for event_type '%s'; falling back to all actions.",
                    event_type,
                )
                return actions
            return filtered
        return actions

    def _plan_event(self, event_type, character, situation_context=None, extra_actions=()):
        goal = self._goal_for_event_type(event_type, situation_context=situation_context)
        return self._plan_with_goal_and_actions(
            character, goal, self._get_planning_actions(character, extra_actions))

    def _handle_social_event(self, event, character, situation_context=None):
        return self._plan_event('social', character, situation_context)

    def _handle_economic_event(self, event, character, situation_context=None):
        return self._plan_event('economic', character, situation_context)

    def _handle_crisis_event(self, event, character, situation_context=None):
        safety = Action('Seek Safety', [], [
            {'targets': ['initiator'], 'attribute': 'safety', 'change_value': 20},
            {'targets': ['initiator'], 'attribute': 'energy', 'change_value': -10}],
            cost=.2, graph_manager=self.graph_manager)
        help_others = Action('Help Others', [], [
            {'targets': ['initiator'], 'attribute': 'social_wellbeing', 'change_value': 15},
            {'targets': ['initiator'], 'attribute': 'satisfaction', 'change_value': 10}],
            cost=.3, graph_manager=self.graph_manager)
        return self._plan_event('crisis', character, situation_context, [safety, help_others])

    def _handle_work_event(self, event, character, situation_context=None):
        contribute = WorkAction(name='Contribute to Project', effects=[
            {'targets': ['initiator'], 'attribute': 'job_performance', 'change_value': 10},
            {'targets': ['initiator'], 'attribute': 'energy', 'change_value': -15}],
            graph_manager=self.graph_manager)
        return self._plan_event('work', character, situation_context, [contribute])

    def _handle_environmental_event(self, event, character, situation_context=None):
        context = dict(situation_context or {})
        if 'event_impact' not in context and 'impact' not in context:
            context['event_impact'] = event.get('impact', 0) if isinstance(event, dict) else getattr(event, 'impact', 0)
        goal = self._goal_for_event_type('weather', situation_context=context)
        if goal.name == 'weather_adaptation':
            action = SleepAction(name='Take Shelter', effects=[
                {'targets': ['initiator'], 'attribute': 'safety', 'change_value': 15},
                {'targets': ['initiator'], 'attribute': 'energy', 'change_value': 10}],
                graph_manager=self.graph_manager)
        else:
            action = WanderAction(name='Enjoy Outdoors', effects=[
                {'targets': ['initiator'], 'attribute': 'happiness', 'change_value': .10},
                {'targets': ['initiator'], 'attribute': 'energy', 'change_value': 5}],
                graph_manager=self.graph_manager)
        return self._plan_with_goal_and_actions(
            character, goal, self._get_planning_actions(character, [action]))

    def _handle_new_day_strategy(self, character, use_llm=False):
        """Keep optional LLM choices separate from validated GOAP planning."""
        if use_llm and self.use_llm and self._ensure_llm():
            try:
                return self.decide_action_with_llm(character, time='morning', weather='clear')
            except Exception as error:
                logger.warning('LLM new-day selection failed: %s', error)
        return self.plan_daily_activities(character)

    def _handle_generic_event(self, event, character):
        return self._plan_event('generic', character)

    def plan_for_goal(self, character, goal, actions=None, current_state=None, *,
                      preferred_first_action=None, use_daily_memory=False) -> list[Action] | None:
        """Return a full validated sequence, [] when satisfied, or None within bounds.

        Required Goal/state errors propagate. Utility-selected immediate actions
        are not substitutes for a plan reaching the requested goal.
        """
        actor, _ = _resolve_action_entity(self.graph_manager, character, 'character')
        if self.goap_planner is None:
            logger.warning('GOAP planning unavailable for %s', getattr(actor, 'name', actor))
            return None
        actor, _ = self.goap_planner._planning_actor(actor, goal)
        state = self._get_current_state_for_character(actor) if current_state is None else current_state
        # Preserve the already-satisfied outcome even if no candidate source is available.
        if self.goap_planner._goal_satisfied(goal, self.goap_planner._planning_snapshot(state)):
            return []
        candidates = self._get_planning_actions(actor) if actions is None else actions
        if use_daily_memory:
            preferred_first_action = self._daily_memory_candidate(actor, candidates)
        preference = ({"preferred_first_action": preferred_first_action}
                      if preferred_first_action is not None else {})
        return self.goap_planner.plan_actions(actor, goal, state, candidates, **preference)

    def _plan_with_goal_and_actions(self, character, goal, actions):
        return self.plan_for_goal(character, goal, actions=actions)

    def plan_daily_activities(self, character) -> list[Action] | None:
        return self.plan_for_goal(character, self._goal_for_event_type('new_day'), use_daily_memory=True)

    def handle_plan_execution_failure(self, character, goal, failed_action, actions=None, *,
                                      preferred_first_action=None) -> list[Action] | None:
        """One fresh bounded search for the original goal after an actual failure.

        A failed action may have partially written state; never reuse the old
        snapshot. #741 owns invoking/scheduling this handoff across live ticks.
        """
        actor, _ = _resolve_action_entity(self.graph_manager, character, 'character')
        candidates = self._get_planning_actions(actor) if actions is None else actions
        preference = ({"preferred_first_action": preferred_first_action}
                      if preferred_first_action is not None else {})
        return self.plan_for_goal(actor, goal, **preference,
                                  actions=[action for action in candidates if action is not failed_action])

    def get_career_actions(self, character, job_details):
        # This is a placeholder and would need similar utility-based ranking
        return [
            {
                "name": "Accept Offer",
                "career_progress": 15,
                "cost": 0,
                "effects": [],
            },  # Mocking for Action structure
            {
                "name": "Negotiate Salary",
                "career_progress": 5,
                "cost": 0,
                "effects": [],
            },
            {"name": "Decline Offer", "career_progress": 0, "cost": 0, "effects": []},
        ]

    def respond_to_job_offer(self, character, job_details, graph=None):
        """
        Plans a response to a job offer using GOAP planning when available,
        with fallback to utility-based decision.
        """
        # Get career actions
        career_actions = self.get_career_actions(character, job_details)
        
        # If GOAP planner is not available, return first action (highest utility)
        if not self.goap_planner:
            logger.debug("GOAP planner not available, using first career action")
            return career_actions[0] if career_actions else None
        
        # Create a proper Goal object for career decisions
        goal = Goal(
            name="career_advancement",
            target_effects={"career_progress": 80, "satisfaction": 70},
            priority=0.9
        )
        
        # Create current state
        current_state = State({"satisfaction": 70, "career_progress": 50})  # Assuming current state
        
        # Convert dictionary actions to Action objects if needed
        actions = []
        for action_dict in career_actions:
            if isinstance(action_dict, dict):
                action_obj = Action(
                    name=action_dict["name"],
                    preconditions=[],
                    effects=[
                        {"attribute": "career_progress", "change_value": action_dict.get("career_progress", 0)},
                        {"attribute": "satisfaction", "change_value": action_dict.get("cost", 0) * -1}  # Cost reduces satisfaction
                    ],
                    cost=action_dict.get("cost", 0),
                    graph_manager=self.graph_manager,
                )
                actions.append(action_obj)
            else:
                actions.append(action_dict)

        # Use GOAP to plan career moves with correct interface
        try:
            plan = self.goap_planner.plan_actions(character, goal, current_state, actions)

            # Evaluate the utility of the plan
            if plan:
                final_decision = self.goap_planner.evaluate_utility(plan, character)
                return final_decision
            else:
                # Fallback to first action if no plan found
                return actions[0] if actions else None
        except Exception as e:
            logger.warning(f"GOAP planning failed for job offer, using fallback: {e}")
            return actions[0] if actions else None
