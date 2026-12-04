# TASK038 — Minimum playable pixel-art pass (#835)

## Request and scope

Turn the #747 pixel-art direction into the normal playable surface, not
the illustrated test scene. On 2026-12-04 (America/New_York), the maintainer
asked to publish and implement the proposed minimal art pass.
[Scoped issue](https://github.com/dhar174/tiny_village/issues/835)

## Implementation

- The default Pygame map has procedural meadow and decorative paths linked
  to the painted facade doors. Building art and villager sprites only read
  the existing world geometry. Keep the explicit map-image path and
  missing-image fallback compatible.
- Preserve the foot click radius and allow selecting visible sprite pixels.
  The Events panel gets only a contrast backplate, not a new layout.
- Retain the existing actor-recovery and fatal-stop paths. The test/launch
  instructions distinguish deterministic visual evidence from a maintainer's
  live observation. [Verification](../../docs/testing/issue-835-playable-pixel-village.md)

## PR #836 review corrections

- 2026-12-04 America/New_York — Topmost opaque pixels now take precedence
  over the legacy foot radius. Farm and other south-side paths leave the
  painted door first and route around the lot rather than under it. These
  paths do not assert or change the simulation entrance.
- The Events panel stays in its own lane, marks overflow after two lines,
  and uses a darker backing. Regressions exercise the reported overlap,
  both sides of the road, long notices and all priority colors.

## Handoff

Review the art through the stock launch and confirm it is sufficient for
the Phase 5 walkthrough. A passing check does not close #835 or decide H5.
The full Phase 8 design is out of scope.
