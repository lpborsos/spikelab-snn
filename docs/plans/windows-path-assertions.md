# Windows path assertion fix

**Status:** Complete\
**Requirement:** Make filesystem error assertions portable across POSIX and Windows paths.

## Scope

- Stop interpreting temporary filesystem paths as regular expressions.
- Build expected artifact paths with `pathlib.Path` instead of hardcoded separators.
- Preserve checks for error type, diagnostic context, and chained causes.

## Verification

- Run the focused configuration and serialization path-error tests.
- Run the complete repository verification gate from `AGENTS.md`.

## Out of scope

- Production error-message changes or platform-specific test skips.
