# #746 live action outcome accounting

Daily and event plans share the controller's selected-action boundary. It
invokes the action once, uses existing GOAP verification if applicable, and
settles the attempt once. The Action remains the owner of actual effects.

- One settled attempt increments either the success or failure counter.
  Only a success can add the generic `Performed action: …` memory or advance
  a matching quest. Domain memories and action effects such as wages are
  separate. Event feedback uses the existing actor-specific notifications.
  Daily actions do not add event toasts.
- Failure history distinguishes a false return, an exception, an action
  that cannot execute, verification mismatch, and verification exception.
  A GOAP mismatch identifies the first divergent field and store or alias.
  Earlier successful writes in a failed action can remain. The scheduler can
  still choose a fresh recovery alternative on a later eligible tick.
- Accounting sinks are best effort and independent. A sink error is
  diagnostic, not an execution failure or a reason to repeat a write. For
  example, the memory record might already exist when its sink reports an
  error. A history sink failure is logged using the attempt ID.

## Inspecting the trace

Inspect `controller.action_resolver.execution_history`. The most recent
1,000 rows remain available, with the UUID-typed `character_id` used by
existing history and UI consumers. Serialize UUIDs to strings for a JSON
artifact. The old three-argument history API cannot know pre-state and
reports `character_energy_before` as unknown.

- `event_origin` identifies the triggering occurrence on the live successful
  receipt handoff or the explicitly marked handlerless fallback. Actor
  fan-out shares an occurrence ID. Same-name submissions do not. When the
  scheduler coalesces two requests, the survivor keeps its original origin.
- `plan` is the selected request ID, goal, execution ID, plan revision,
  ordered action names and zero-based cursor at selection. A newly
  installed plan revision keeps the same request identity. Immediate or
  LLM calls without a plan leave it null. `attempt_id` identifies the actual
  invocation boundary and is distinct even when a name or Action repeats.
  Legacy actions without names use their existing fallback label, and
  unlabeled goals are recorded without a name.
- `source` identifies the controller route. The `llm` route may return a
  utility fallback and does not prove that inference ran.
- `modeled_effects` records the planner's supported scalar operations.
  `observed_fields` separately describes before/after values in the graph,
  object and seeded graph aliases. Missing and unavailable reads are not
  presented as zero. An observation doesn't replay an effect, upgrade a
  failure, or prove every side effect of an opaque action was captured.
  If an implicit action binds an actor during its call, the trace can show
  that actor's after-state even on failure. Pre-state stays unavailable.
  Optional actor labels and IDs cannot interrupt settlement.

This trace is session-local. It provides no persistence guarantee,
transactional rollback, or change to event lifecycle, GOAP cadence,
state recovery or optional memory capabilities.

## Verification

Use the locked Python 3.12 core interpreter for the headless tests and the
locked visual interpreter for the dummy-SDL class. The supported profile
runner includes these selectors.

```sh
python -B -m unittest -v tests.test_action_execution_integration tests.test_tiny_gameplay_controller_event_processing tests.test_active_plan_execution.TestActivePlanExecution
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy python -B -m unittest -v tests.test_active_plan_execution.TestVisualPlanExecution
python -B scripts/run_ci_checks.py --profile core --artifacts .test-artifacts/issue-746/core
python -B scripts/run_ci_checks.py --profile dev --artifacts .test-artifacts/issue-746/dev
python -B scripts/run_ci_checks.py --profile visual --artifacts .test-artifacts/issue-746/visual
```

The weather fixture checks an actual shelter action changing energy from
60 to 70 and safety from 75 to 90 in both stores. The paired-villager case
separates one refusal from the other actor's success. The automatic daily
fixture checks eight real Rest/Leisure attempts. A separate Rest/Work plan
tests real quest advancement. These scenarios use the existing scheduler
and actual object and graph state, with narrow fault injection to test
failure handling.
