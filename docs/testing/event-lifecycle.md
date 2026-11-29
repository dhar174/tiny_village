# Live event lifecycle

The live controller consumes the handler's successful receipts in the order
effects ran. Consequences and plan admission use that order. An admitted plan
still follows the normal simulation cadence and may coalesce with an
equivalent pending plan.

- One poll uses one local event-clock timestamp. Scheduled work is eligible
  from its due time until one hour after it, excluding the cutoff. Only the
  latest eligible recurring slot is considered. Monthly and yearly slots
  clamp short months without moving the recurrence anchor.
- Ready work is ordered by descending importance, descending absolute impact,
  normalized type, name, then enqueue order. A child only becomes ready
  after its parent's dispatch succeeds.
- The handler settles an attempted occurrence by identity and slot.
  Enqueuing the same payload reference twice while pending does not duplicate
  its effects. Distinct submissions can share a name.
- Effects use registered participants and preserve the supplied venue.
  An empty target group or an unmet effect condition can be a valid no-op.
  An untargeted event can still apply world consequences without a villager plan.
- A malformed descriptor is rejected before dispatch starts. A runtime
  failure emits no success receipt or children and does not replay earlier
  writes. This is not a rollback guarantee.
- One generation of cascade children is supported. Each parent can submit
  eight, the pending cascade queue admits 64, and one batch attempts at most
  32 events. Tick overflow waits for another poll. Excess or nested children
  are diagnosed. Delayed children use the same eligibility rule as roots.

For regressions, use the existing event payload and controller event suites
with a fixed clock, real Characters, and registered locations. Inspect both
the Character and graph after non-commutative effects, plus receipt order,
world counters, and plan admission. Run the locked core, dev and visual
profiles before merging runtime changes.

This contract covers the live event dispatch path. It does not change dynamic
event generation policy, the graph equality contract for typed events, save
format, or transactional recovery.
