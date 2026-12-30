# TASK040 — P6-04 economic integration

- Request: implement #198 in isolation and publish for review without merging or altering draft #694.
- Base: `7647e07`. H5 is human-approved and #195/#196/#199 are closed. The hosted #694 delta supplied requirements, not implementation to rebase.
- Contract and verification commands are retained in [the P6-04 integration notes](../../docs/testing/issue-198-economic-integration.md). `JobManager` owns the single work transaction, the graph holds a settled actor/slot receipt, and native inventory changes are journaled alongside balance effects. Existing `EatAction` owns each meal debit.
- Handoff boundary: #750 chooses economically feasible actions and #751 supplies the full deterministic demo and funding policy. No promotion, ownership, or H6 change is implied by this draft.
