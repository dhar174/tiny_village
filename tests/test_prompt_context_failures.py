"""Real Character goal context and its effect on model and action selection."""

import textwrap

from tests.test_goap_graph_contracts import WORLD_SETUP
from tests.test_graph_initialization import FreshPythonTestCase


class TestPromptContextFailures(FreshPythonTestCase):
    def run_world(self, source):
        setup = """
from unittest import TestCase
from unittest.mock import Mock, patch
import tiny_prompt_builder as prompts
from tiny_prompt_builder import ContextManager, NeedsPriorities, PromptBuilder

character = next(iter(controller.characters.values()))
assert isinstance(character, Character) and graph.characters[character.name] is character
case = TestCase()
"""
        self.run_python(
            WORLD_SETUP + "\ntry:\n"
            + textwrap.indent(setup + textwrap.dedent(source), "    ")
            + "\nfinally:\n    controller.close()\n"
        )

    def run_llm_world(self, source):
        self.run_world('''
import json
import tiny_strategy_manager
from tiny_output_interpreter import OutputInterpreter

strategy = controller.strategy_manager
choices = strategy.get_daily_actions(character)
assert len(choices) >= 2
response = json.dumps({"action": getattr(choices[1], "choice_kind", choices[1].name),
                       "parameters": {"choice_id": choices[1].choice_id}
                       if hasattr(choices[1], "choice_id") else {}})
provider = Mock(spec_set=["input_to_model"])
provider.input_to_model.return_value = [response]
strategy.use_llm = True
strategy.brain_io = provider
strategy.output_interpreter = OutputInterpreter(graph_manager=graph)
with (
    patch.object(tiny_strategy_manager, "PromptBuilder", PromptBuilder),
    patch.object(strategy.output_interpreter, "interpret_response",
                 wraps=strategy.output_interpreter.interpret_response) as interpret,
):
''' + textwrap.indent(textwrap.dedent(source), "    "))

    def test_real_character_builds_complete_context_and_prompts(self):
        self.run_world('''
goals = character.evaluate_goals()
assert len(goals) > 3 and all(isinstance(goal, Goal) for _, goal in goals)
needs = NeedsPriorities().calculate_needs_priorities(character)
assert len(needs) == 17
assert needs["wealth"] == character.get_motives().get_wealth_motive().get_score()

with case.assertNoLogs("tiny_prompt_builder", level="WARNING"):
    assert ContextManager(character).gather_goal_context() == {
        "active_goals": goals[:3], "goal_priorities": {}, "needs_priorities": needs,
    }
    builder = PromptBuilder(character, graph_manager=graph)
    decision = builder.generate_decision_prompt("morning", "clear", ["1. Rest"])
    routine = builder.generate_daily_routine_prompt("morning", "clear", ["Rest"])
assert goals[0][1].name in decision and "MOST PRESSING NEEDS" in decision
assert "1. Rest" in decision and "Rest" in routine
''')

    def test_valid_empty_context_and_absent_optional_evaluator(self):
        self.run_world('''
from types import SimpleNamespace

empty = {"active_goals": [], "goal_priorities": {}, "needs_priorities": {}}
with case.assertNoLogs("tiny_prompt_builder", level="WARNING"):
    with (
        patch.object(character, "evaluate_goals", return_value=[]),
        patch.object(NeedsPriorities, "calculate_needs_priorities", return_value={}),
    ):
        assert ContextManager(character).gather_goal_context() == empty
        builder = PromptBuilder(character, graph_manager=graph)
        decision = builder.generate_decision_prompt("morning", "clear", ["1. Rest"])
        assert "No active goals currently" in decision and "MOST PRESSING NEEDS" not in decision

    legacy = SimpleNamespace()
    priorities = {"health": 7}
    with patch.object(NeedsPriorities, "calculate_needs_priorities", return_value=priorities) as needs:
        assert ContextManager(legacy).gather_goal_context() == dict(empty, needs_priorities=priorities)
        needs.assert_called_once_with(legacy)
''')

    def test_each_failed_operation_is_visible_and_retains_its_original_cause(self):
        self.run_world('''
import logging
import traceback

goal_op = "evaluate_goals"
needs_op = "calculate_needs_priorities"
secret = "PRIVATE_PROMPT_OR_MEMORY_MARKER"
causes = {goal_op: RuntimeError(secret), needs_op: ValueError(secret)}
evaluate = character.evaluate_goals
calculate = NeedsPriorities.calculate_needs_priorities
manager = ContextManager(character)

for failed in [(goal_op,), (needs_op,), (goal_op, needs_op)]:
    with patch.object(character, goal_op, wraps=evaluate, side_effect=(
        causes[goal_op] if goal_op in failed else None
    )) as goals, patch.object(NeedsPriorities, needs_op, autospec=True, side_effect=(
        causes[needs_op] if needs_op in failed else calculate
    )) as needs, case.assertLogs("tiny_prompt_builder", level="WARNING") as capture:
        try:
            manager.gather_goal_context()
        except prompts.GoalContextError as error:
            assert isinstance(error.failures, tuple)
            assert tuple(failure.operation for failure in error.failures) == failed
            assert all(failure.cause is causes[failure.operation] for failure in error.failures)
            stack = traceback.format_exc()
            assert "in gather_goal_context" in stack, "redaction check must inspect the actual traceback"
            rendered = [str(error), repr(error), repr(error.failures), stack]
        else:
            raise AssertionError("failed context was returned as usable")

    goals.assert_called_once_with()
    needs.assert_called_once()
    assert [r.getMessage() for r in capture.records] == [
        f"prompt_goal_context_failed operation={op} exception_type={type(causes[op]).__name__}"
        for op in failed
    ]
    assert all(r.levelno == logging.WARNING and r.exc_info is None and r.stack_info is None
               for r in capture.records)
    assert all(secret not in text for text in rendered + capture.output)

with case.assertNoLogs("tiny_prompt_builder", level="WARNING"):
    assert manager.gather_goal_context()["active_goals"] == evaluate()[:3]
''')

    def test_invalid_containers_and_broken_evaluator_are_not_empty_context(self):
        self.run_world('''
manager = ContextManager(character)
for target, attribute, replacement, operation in [
    (character, "evaluate_goals", None, "evaluate_goals"),
    (character, "evaluate_goals", Mock(return_value=""), "evaluate_goals"),
    (NeedsPriorities, "calculate_needs_priorities", Mock(return_value=[]), "calculate_needs_priorities"),
]:
    with patch.object(target, attribute, replacement):
        with case.assertRaises(Exception) as raised:
            manager.gather_goal_context()
    error = raised.exception
    assert isinstance(error, prompts.GoalContextError), type(error)
    failure, = error.failures
    assert failure.operation == operation and isinstance(failure.cause, TypeError)

fault = AttributeError("present evaluator cannot be read")
def broken_getter(_):
    raise fault

with patch.object(Character, "evaluate_goals", property(broken_getter)):
    with case.assertRaises(prompts.GoalContextError) as raised:
        manager.gather_goal_context()
failure, = raised.exception.failures
assert failure.operation == "evaluate_goals" and failure.cause is fault
''')

    def test_assembly_and_both_prompt_builders_stop_before_memory_reads(self):
        self.run_world('''
builder = PromptBuilder(character, graph_manager=graph)
manager = builder.context_manager
fault = RuntimeError("controlled needs error")
with (
    patch.object(NeedsPriorities, "calculate_needs_priorities", side_effect=fault),
    patch.object(manager, "gather_memory_context", wraps=manager.gather_memory_context) as memory,
):
    for build in (
        lambda: manager.assemble_complete_context("morning", "clear", memory_query="test"),
        lambda: builder.generate_daily_routine_prompt("morning", "clear", ["Rest"]),
        lambda: builder.generate_decision_prompt("morning", "clear", ["1. Rest"]),
    ):
        with case.assertRaises(Exception) as raised:
            build()
        assert isinstance(raised.exception, prompts.GoalContextError)
        failure, = raised.exception.failures
        assert failure.operation == "calculate_needs_priorities" and failure.cause is fault
    memory.assert_not_called()
''')

    def test_healthy_decision_matches_the_real_advertised_action(self):
        self.run_llm_world('''
selected = strategy.decide_action_with_llm(character, potential_actions=choices)
assert len(selected) == 1 and selected[0] is choices[1]
provider.input_to_model.assert_called_once()
prompt, = provider.input_to_model.call_args.args[0]
if hasattr(choices[1], 'choice_id'):
    assert choices[1].choice_id in prompt
else:
    assert f"2. {choices[1].name} (Utility:" in prompt
interpret.assert_called_once()
assert interpret.call_args.args[:2] == (response, character)
assert choices[1] in interpret.call_args.args[2]
''')

    def test_malformed_goal_or_need_values_stop_before_memories_or_model(self):
        self.run_llm_world('''
goal = character.evaluate_goals()[0][1]
builder = PromptBuilder(character, graph_manager=graph)
for target, method, value, operation, cause_type in [
    (character, "evaluate_goals", [(1.0, None)], "evaluate_goals", AttributeError),
    (character, "evaluate_goals", [(1.0,)], "evaluate_goals", TypeError),
    (character, "evaluate_goals", [(float("inf"), goal)], "evaluate_goals", ValueError),
    (NeedsPriorities, "calculate_wealth_priority", None, "calculate_needs_priorities", TypeError),
    (NeedsPriorities, "calculate_wealth_priority", float("nan"), "calculate_needs_priorities", ValueError),
    (NeedsPriorities, "calculate_needs_priorities", {None: 1.0}, "calculate_needs_priorities", TypeError),
]:
    with (
        patch.object(target, method, return_value=value),
        patch.object(ContextManager, "gather_memory_context", autospec=True, return_value=[]) as memories,
        patch.object(strategy, "get_daily_actions", wraps=strategy.get_daily_actions) as rank,
        case.assertLogs("tiny_prompt_builder", level="WARNING") as capture,
    ):
        for build, labels in [
            (builder.generate_decision_prompt, ["1. Rest"]),
            (builder.generate_daily_routine_prompt, ["Rest"]),
        ]:
            with case.assertRaises(prompts.GoalContextError) as raised:
                build("morning", "clear", labels)
            failure, = raised.exception.failures
            assert failure.operation == operation and isinstance(failure.cause, cause_type)
        selected = strategy.decide_action_with_llm(character, potential_actions=choices)
    assert len(selected) == 1 and selected[0] is choices[0]
    memories.assert_not_called()
    rank.assert_not_called()
    provider.input_to_model.assert_not_called()
    interpret.assert_not_called()
    expected = f"prompt_goal_context_failed operation={operation} exception_type={cause_type.__name__}"
    assert [record.getMessage() for record in capture.records] == [expected] * 3
''')

    def test_context_failure_skips_the_model_and_reuses_the_supplied_first_action(self):
        self.run_llm_world('''
for target, operation in [
    (character, "evaluate_goals"),
    (NeedsPriorities, "calculate_needs_priorities"),
]:
    with (
        patch.object(target, operation, side_effect=RuntimeError("PRIVATE_CONTEXT")) as fail,
        patch.object(strategy, "get_daily_actions", wraps=strategy.get_daily_actions) as rank,
        case.assertLogs(level="WARNING") as capture,
    ):
        selected = strategy.decide_action_with_llm(character, potential_actions=choices)
    assert len(selected) == 1 and selected[0] is choices[0], "fallback replaced the supplied action"
    rank.assert_not_called()
    fail.assert_called_once()
    assert all("PRIVATE_CONTEXT" not in line for line in capture.output)
    provider.input_to_model.assert_not_called()
    interpret.assert_not_called()
''')

    def test_live_controller_accounts_for_the_ranked_fallback_once(self):
        self.run_llm_world('''
real_rank = strategy.get_daily_actions
ranked = []
def remember_ranking(actor, **kwargs):
    actions = real_rank(actor, **kwargs)
    ranked.append(actions)
    return actions

character.use_llm_decisions = True
# The controller also refreshes goals before the decision. Inject a needs
# failure so this counter isolates the prompt calculation on the live tick.
with (
    patch.object(NeedsPriorities, "calculate_needs_priorities",
                 side_effect=RuntimeError("needs failure")) as fail,
    patch.object(strategy, "get_daily_actions", side_effect=remember_ranking) as rank,
    patch.object(controller, "_run_selected_action", wraps=controller._run_selected_action) as execute,
):
    controller.update_game_state(1)
assert rank.call_count == 1, f"expected one ranking, got {rank.call_count}"
assert rank.call_args.args[0] is character
fail.assert_called_once_with(character)
execute.assert_called_once()
assert execute.call_args.args[0] is ranked[0][0]
provider.input_to_model.assert_not_called()
interpret.assert_not_called()

row, = controller.action_resolver.execution_history
assert row["success"] and row["source"] == "llm" and row["action_name"] == ranked[0][0].name
assert controller.game_statistics["actions_executed"] == 1
assert controller.game_statistics["actions_failed"] == 0
''')

    def test_no_candidates_never_gathers_context_or_calls_the_model(self):
        self.run_llm_world('''
with patch.object(ContextManager, "gather_goal_context", autospec=True) as gather:
    assert strategy.decide_action_with_llm(character, potential_actions=[]) == []
gather.assert_not_called()
provider.input_to_model.assert_not_called()
interpret.assert_not_called()
assert not controller.action_resolver.execution_history
''')
