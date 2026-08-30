Authoritative sources: [`docs/math-spec.md`](../docs/math-spec.md) · [`docs/project-management/PRD.md`](../docs/project-management/PRD.md) · [`docs/architecture.md`](../docs/architecture.md) · [`AGENTS.md`](../AGENTS.md)

## Task and requirements

- Task ID:
- Requirement IDs:
- Related issue:

## Observable change

Describe the behavior a user or caller can observe. State `No observable behavior change` only for documentation, tooling, or internal maintenance work.

## Scope

- Included:
- Explicitly excluded:

## Verification

List exact commands and results.

| Command                                                            | Result |
| ------------------------------------------------------------------ | ------ |
| Focused check                                                      |        |
| `ruff format --check .`                                            |        |
| `mdformat --check .`                                               |        |
| `ruff check .`                                                     |        |
| `mypy src/spikelab_snn`                                            |        |
| `pytest -m "not reference" --cov=spikelab_snn --cov-fail-under=90` |        |
| `python -m build`                                                  |        |

## Tests and documentation

- Tests added or updated:
- Documentation added or updated:
- Screenshots, only for visualization changes:

## PRD and architecture

- PRD deviation: None / describe the approved deviation.
- Mathematical-contract impact: None / link the maintainer approval and ADR.
- New dependency: None / link the ADR.

## Assumptions and risks

- Assumptions:
- Remaining risks:

## Completion checklist

- [ ] This pull request addresses one task or a tightly coupled group.
- [ ] Acceptance criteria are satisfied.
- [ ] Focused behavioral tests exist and pass where behavior changed.
- [ ] Public behavior is reflected in documentation.
- [ ] Caller-owned inputs remain unmodified where applicable.
- [ ] No unrelated scope, generated artifact, large binary, or unapproved dependency is included.
- [ ] The task plan or tracker is updated.
- [ ] CI is green.
- [ ] I reviewed [`docs/definition-of-done.md`](../docs/definition-of-done.md).
