# #137 state-preserving recovery

## Contract

Simulation remains live after an isolated rejection, a coherent failed
action, an optional prompt fallback, or a failed accounting sink. A GOAP
replacement starts from current authoritative state. The failed candidate is
excluded for the existing failure epoch, cooldown and budget. A settled
attempt or consumed event slot is never dispatched again by recovery.
Unmodeled autonomous choices park on failure until an explicit request is
admitted. A verified replacement result, not the installation of a new plan,
records recovery.

After construction, the controller guards its authoritative graph, event
handler, action resolver, and registered actors. It does not substitute a
manager or fresh villagers during play. Admission and dispatch check the
original strategy, registered actors, and the identity of both graph
references used for reads and writes. The explicit legacy handlerless
adapter is distinct from loss of the live handler. A configured empty world
is not a fault. Native scalar writes verify both completion and restoration.
A failed restoration survives bool-returning action and effect APIs as a
typed integrity fault. In an event batch, the completed prefix is retained
in the fault evidence, later occurrences stay queued, and no new
consequences or actions are dispatched after the fault.

A fatal latch is independent of normal pause. The active tick stops at the
first detected integrity failure. Scheduled callbacks, animation, each
building's production and feature updates recheck the live world after
returning, so a callback that returns normally cannot hide a fatal latch or
loss of authority from the next dispatch. Later ticks, action admissions,
mutating input, saves, checkpoints, partial loads and legacy resets cannot
clear it. The visual shell can still offer **D** to export failure metadata
and **Esc** to quit. Export is not a save and does not overwrite an existing
file. Reports omit raw exception details and actor planning reasons. The
bounded in-process journal keeps causal details for contributors, with a
separate retained fatal record. No automatic restore or recovery from an
untrusted save is claimed.

A failed map draw is eligible for at most three explicit **F5** redraws
using the same renderer. Ordinary frames do not retry it. A successfully
presented redraw resolves the fault. Map movement and shared production
updates are not treated as safe redraws. Headless mode does not load pygame
to implement recovery.

The actor recovery notice names the affected villager. When a recovery plan
is still current, it reads the phase of the request linked to that specific
incident, not the last recorded diagnostic decision. A failed shelter
attempt can move from waiting to blocked once the planner finds no
replacement. A replacement merely installed is displayed as planned, and
only the verified execution is shown as progress. An unrelated request
does not overwrite the old plan's display state. This is feedback only:
rendering cannot advance requests or rewrite the recovery journal.

Integrity checks cover live bindings, modeled actor fields, observed native
mirrors and the supported synchronized write path. They are not a
transaction over arbitrary callback state. An unavailable optional observer
does not turn a separately verified outcome into a failure. A coherent
partial write is retained. This issue does not repair arbitrary opaque
effects, invent inventory rollback, or validate Phase 7 persistence.

## Verification and #747 walkthrough

Use the corresponding locked Python 3.12 interpreters. The existing
fresh-process harness uses real registered Characters, native actions, and
the real handler and dummy SDL display. Inject failures only at the
boundary under test.

```sh
python -B -m unittest -v tests.test_runtime_recovery.TestCoreRecovery
SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy python -B -m unittest -v tests.test_runtime_recovery.TestVisualRecovery
python -B scripts/run_ci_checks.py --profile core --artifacts .test-artifacts/issue-137/core
python -B scripts/run_ci_checks.py --profile dev --artifacts .test-artifacts/issue-137/dev
python -B scripts/run_ci_checks.py --profile visual --artifacts .test-artifacts/issue-137/visual
```

1. **Isolated failure.** Run the coherent partial write test. The first
   villager has one committed token and a failed attempt, while the second
   villager progresses that tick. Neither the failed write nor the already
   applied increment is replayed. The subsequent alternative reaches two
   tokens and earns one successful action memory.
2. **Recovery.** Run the visual redraw tests. One real redraw resolves an
   isolated view fault and records one recovery. Repeated failures exhaust
   three explicit retries without reconstructing the renderer or the world.
3. **Integrity stop.** Run the divergence and failed event restoration
   tests. Compare the actual graph and Character values, the retained
   action attempt, and the completed/undispatched events. The next actor
   and the next event do not run. Inspect the fatal diagnostic ID and the
   safe-action allowlist. Normal Save, Play and F5 are not escape hatches.
   The scheduled-callback test covers a fatal admission refusal that returns
   normally. At `8cfcbae` the second callback still ran. After the fix only
   the first callback ran, actor and graph energy both stayed at 35, and
   animation, production and features received no calls. The next tick kept
   the original fatal diagnostic and planning time at 1.0. The adjacent
   dispatch test also verifies loss of authority after a normal return from
   animation, production, weather, social or quest updates, and the full
   dispatch order when no fault occurs.
4. **Diagnostic handoff.** Run the export and visual input tests. Export
   writes the recovery report without serializing simulation state, reports
   failure truthfully, and leaves the halt latched. Quit remains available.
5. **Actor feedback.** Run the two actor-notice regressions in
   `TestVisualRecovery`. In the same shared shelter tick, Gamma completes
   shelter while Beta's refusal starts recovery. On the next tick, Beta
   becomes blocked and the HUD names Beta without promising another try.
   Compare the separate backup test before and after verified execution.

The pre-change tests on `41912a9` demonstrated two failures. The no-op
strategy retry reported success, and a corrupting action allowed the second
villager's action in the same tick. The PR records the exact replacement
revision and observed test outcome.

This is the scoped recovery input for #747, not its human walkthrough or
approval. #88–#92 retain their individual acceptance records. Health
telemetry and prediction (#85–#87), persistence, Phase 5 gating, and
PR #711 disposition are unchanged.
