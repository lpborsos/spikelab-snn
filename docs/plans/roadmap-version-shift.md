# Roadmap version shift

**Historical decision:** The initial label shift below was subsequently refined by the [mathematical learning roadmap plan](mathematical-learning-roadmap.md): `0.3.0` and `0.4.0` now have release-specific requirements, `0.4.0` is the intended endpoint, and `0.5.0` is deferred rather than required. The original label decision is retained for context.

## Scope

Record the maintainer's 2026-09-17 decision in both PRDs:

- Keep encoding expansion at `v0.2.0`.
- Assign training fundamentals to `v0.3.0`.
- Move additional learning and neuron behavior to `v0.4.0`.
- Move data and hardware-oriented work to `v0.5.0`.

Preserve feature scope, numerical contracts, and release acceptance criteria. Do not assign release dates or authorize implementation of future releases.

## Changes

Update Section 27 of `docs/project-management/PRD.md` and Sections 2.2 and 27 of `docs/project-management/PRD-0.2.0.md`. Remove the statement that training has no assigned version; keep unrelated future encoding ideas unversioned.

## Verification

Check Markdown formatting and confirm both PRDs state the same release assignments. No runtime behavior changes.
