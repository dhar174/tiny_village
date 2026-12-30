# TASK039 — Job qualifications and promotions

## Scope

Complete the education, previous experience, and promotion gaps identified while verifying [#199](https://github.com/dhar174/tiny_village/issues/199) and [#203](https://github.com/dhar174/tiny_village/issues/203). Base `d839ede`. Do not route work, promotion, or checkpoint restoration through the economic integration in #198.

## Runtime contract

- Custom Character data can provide `education_credentials` as a list of earned credential names and `job_experience_hours` as a mapping of distinct role or catalog work-area names to nonnegative hours. For example, use `["High school diploma"]` and `{"Gardener": 2080}`. An absent record does not imply a qualification. Use graph values when present. `assign_character_to_job` remains the explicit administrative assignment path. Normal applications and promotions both screen candidates.
- Numeric catalog ranges use their lower bound, with a work year of 2,080 hours (260 eight-hour shifts). Experience credit is role-specific unless the catalog names an applicable work area or a documented promotion path transfers experience. Use separate ledger entries only for distinct work, not duplicate reports of the same hours. Case and spacing variants of a role's ledger key do not erase its credited hours during a shift.
- Credentials match the catalog names and stated alternatives, such as a GED where an equivalent diploma is accepted and the catalog's experience alternative for Chef. Unlisted equivalencies such as an unspecified related degree are not inferred. Where the catalog does not give a numeric minimum (`Varies` or `Variable`), the mandatory numeric minimum is zero.
- `JobManager.progress_career(character, auto_promote=False)` previews supported upgrades without writing state. A confirmed promotion changes the assignment only. Gardener can advance to Farmer and Tutor to Teacher with at least 70 performance, at least 40 hours in the current role, the destination's qualifications, and higher catalog pay. The usual shift path grants skill and experience progression, not automatic promotions or bonus wages.
- The career checkpoint stores assignment, availability, credentials, experience, skills and performance, restoring to the same registered actor UUIDs as one batch. It does not recreate a roster or rewind money, work output, inventory or needs. Older saves without career records retain their previous behavior.

## Verification and handoff

- Regression module: `/workspace/.venvs/phase6-core/bin/python -B -m unittest -v tests.test_tiny_jobs`. Exercises rejected applications, credential alternatives, configured history, progression through a real shift, save/load, repeat load, invalid payload rejection and rollback across actors.
- Canonical verification: `/workspace/.venvs/phase6-core/bin/python -B scripts/run_ci_checks.py --profile core --artifacts /workspace/scratch/phase6-evidence/issue-199-qualifications-final-core`.
- 2026-12-05 America/New_York — split qualification screening, promotion, and career checkpoint restore from the wider economy work. #199, #203 and #198 remain open until separate GitHub integration.
