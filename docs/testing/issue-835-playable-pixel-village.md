# Minimum playable pixel village — #835

`main.py` now uses Meadow & Terracotta world art in its normal visual mode.
The new map uses the existing building footprints for facades and their
entrances for decorative paths. Villager sprites and nameplates follow
the live map position. The original click radius still works, and visible
sprite pixels can also be selected. None of the art changes terrain costs,
collision, event execution, credited effects, or recovery.

Run with the existing locked Python 3.12 visual profile and a display:

```sh
python -B main.py --mode visual --no-llm --characters 3
```

An explicitly configured map image is still used as-is. The fallback for
a missing or invalid explicit image is unchanged. The generated meadow is
for the normal launch without a custom image. Drawing uses integer-scaled
original artwork derived from the #747 review scene. The named villagers,
buildings and coordinates are real, not transplanted from its staged map.
The small Events panel has an opaque backing for readability. This is not
the #761 HUD redesign, a new camera, animation, or an H5 decision.

## Checks

```sh
python -B -m unittest -v tests.test_pixel_village.TestPixelVillage
python -B scripts/run_ci_checks.py --profile visual --artifacts .test-artifacts/issue-835/visual
```

The regression checks start the real renderer with dummy SDL. They verify
featured terrain, the facade on the Town Hall footprint, selection of the
painted villager before and after moving, explicit map image compatibility,
and invariant contrast over different map colors.

For the Phase 5 replay, use the event/recovery fixtures in the
[recovery walkthrough](issue-137-state-preserving-recovery.md). Compare the
targeted shelter success, the rejected internal payload and later valid
delivery, Beta waiting then blocked with Gamma succeeding, planned then
verified replacement, and the separately induced fatal halt. Use **D** and
**Esc** after halt to export diagnostics and quit. A toast is temporary,
even though its action outcome stays settled. The fatal screen still
hides untrusted world presentation and ignores normal controls.

The captured implementation evidence uses real Pygame surfaces with dummy
SDL and controlled fixture inputs, not a human review on a native display.
Only the maintainer can record the decision on [#748](https://github.com/dhar174/tiny_village/issues/748).
