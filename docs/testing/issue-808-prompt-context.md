# #808 prompt goal context

## Caller contract

- On success, `ContextManager.gather_goal_context()` returns `active_goals`
  (the first three of the evaluator's ordered results), the unchanged
  `goal_priorities` placeholder, and the `needs_priorities` mapping. A valid
  empty result is usable context. A legacy actor without an evaluator still
  gets an empty goal list and a needs calculation.
- If either calculation raises or returns data the prompt cannot use, the
  manager raises `GoalContextError`. The top three goal entries must be
  score/goal pairs with readable names and descriptions. Need priorities
  must have string names. Both calculations must provide finite numeric
  scores. The manager attempts both operations once per context assembly
  and does not return partial context. The error's `failures` tuple
  holds `GoalContextFailure` records in operation order. Each record exposes
  the original exception as `.cause` for deliberate in-process inspection.
  The default error, record representation and
  `prompt_goal_context_failed` warnings exclude the cause message and
  traceback. Each warning identifies one failing operation and exception
  class. Do not log or serialize the raw cause by default.
- Both public prompt builders propagate that error before fetching prompt
  memories. `StrategyManager.decide_action_with_llm()` catches it at prompt
  construction and returns the first already-ranked candidate without
  reranking, retrying the calculation, calling the model, or interpreting a
  response. On the available LLM route, no candidates means an empty result
  before prompt construction. Lazy provider initialization and the
  unavailable or disabled path are unchanged. The controller accounts for
  the selected fallback as usual. The `llm` history source identifies the
  route and does not certify that inference occurred.

The unused wealth getter was removed from needs calculation to unblock the
real Character path without changing the wealth-motive score. This contract
does not change independent goal refreshes elsewhere in the tick, the Goal
and motive work in #802/#803, recovery policy in #137, or prompt expansion in
#158/#583.

## Reproduction and regression coverage

On base `bfd3c5bfa178648ba8e8d8fc2619ebf53367ccac`, the retained dual-fault
probe exited 1 after returning empty goals and needs with no diagnostics.
Running the new real Character needs regression against that base also
exited 1 because Character has no `get_wealth()` method. The original
probe is historical evidence and is not a post-fix test for the typed error.

```sh
# Historical failure, on the base revision only.
PYTHONPATH=. python -B docs/planning/issue-737/evidence/probes/prompt_failure.py

# Replacement, with the corresponding locked Python 3.12 interpreter.
python -B -m unittest -v tests.test_prompt_context_failures
python -B scripts/run_ci_checks.py --profile core --artifacts .test-artifacts/issue-808/core
python -B scripts/run_ci_checks.py --profile dev --artifacts .test-artifacts/issue-808/dev
python -B scripts/run_ci_checks.py --profile visual --artifacts .test-artifacts/issue-808/visual
```

The core suite uses a registered, basic-memory Character to verify successful
goals and all 17 needs priorities, normal empty context, ordered failure
causes and redacted diagnostics and traceback. It verifies that malformed
goal entries and unusable needs scores stop before memory lookup and use
the same fallback. It verifies that the advertised action
matches the real interpreter's selection with a stubbed model response.
Fault injection verifies no inference or interpretation and one fallback
action accounted for on the live controller tick. These are offline
checks. They do not establish live model or broader gameplay readiness.

[D032](../decisions.md#d032--approve-737-pr-dispositions-and-local-board-closeout)
retains the diagnostic intent of [PR #711](https://github.com/dhar174/tiny_village/pull/711).
Its pinned patch logs both failures generically and still returns apparently
valid empty context. The #808 replacement leaves #711 intact for maintainer
disposition after review of the replacement.
