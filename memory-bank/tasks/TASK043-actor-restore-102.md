# TASK043 — P7-03 actor restoration

- Request: preserve a villager's established identity, profile, inventory, motives, career, goals, and in-progress plan on the saved world from #103.
- Implementation: capture live actor and plan sections in v1 and stage them in a fresh paused controller. Read the [actor restore contract and regression traces](../../docs/testing/issue-102-actor-restore.md).
- Progress on 2026-12-14 America/New_York: #103 closed as completed after its three acceptance boxes and merged-main evidence were checked. #102 uses base `1f0dd37c`. Scoped specialist reviews covered the world/actor boundary, planner contracts, and regression design.
- Handoff: #104 owns relationship edges and history, #105 owns economy timing and replay, #756 owns full state assembly and portable activation, and #757 verifies a separate-process restart. The public same-session checkpoint continues on its existing path.
