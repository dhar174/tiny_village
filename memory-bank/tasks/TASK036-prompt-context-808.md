# TASK036 — Prompt goal-context failures (#808)

**Status**: Implementation verified locally in the focused suite. Maintainer
acceptance is separate.

## Request and approach

Preserve the diagnostic intent of [PR #711](https://github.com/dhar174/tiny_village/pull/711)
without treating a failed calculation as valid empty context. Remove the
unused wealth getter that breaks the real Character needs path. Expose
ordered, typed causes with redacted default diagnostics and let the optional
LLM decision use its first existing utility candidate on a context failure.

## Progress

- 2026-11-29 America/New_York — Reproduced the two baseline failures on
  `bfd3c5b`, implemented the failure boundary and utility fallback, and
  verified all nine focused regressions using a real Character, strategy,
  interpreter and controller. See the [contract and verification commands](../../docs/testing/issue-808-prompt-context.md).
- Full locked-profile and hosted receipts belong to the replacement PR.
  Keep #711 intact pending maintainer disposition. #137 recovery and the
  separate #802/#803 requirements are outside this implementation.
