# Mathematical learning roadmap documentation

## Scope and authority

The maintainer authorized documentation updates on 2026-09-17, not implementation. The guiding pillar is to perform mathematical simulation or inference and training of spiking neural networks at its most simple basic form to demonstrate understanding of the mathematics.

This plan extends the earlier version-label decision in `roadmap-version-shift.md`: `0.3.0` demonstrates minimal multilayer and temporal gradient propagation; `0.4.0` adds Hebbian learning, pair-based STDP, reward-modulated STDP, adaptive thresholds, refractory periods, and delayed recurrence with feedback-weight gradients. `0.5.0` is deferred, not required. Existing `0.2.0` behavior and release evidence remain unchanged.

## Documentation tasks

1. Integrate the pillar into README, contributor and agent guidance, architecture, mathematics, verification, limitations, and definition of done without claiming future capabilities already exist.
1. Create `PRD-0.3.0.md` with epics, stories, dependency-ordered tasks, acceptance criteria, mathematical decision gates, and observable evidence.
1. Create `PRD-0.4.0.md` with the same structure, requiring all six approved demonstrations but not all combinations of them.
1. Synchronize the original and encoding PRD roadmaps. Record `0.4.0` as the intended project endpoint; future nanoSpikeGPT and cyberspike are motivations, not applications to implement or production guarantees.
1. Check release/task consistency, local links, Markdown formatting, and scope/status language. Do not run numerical tests or claim new runtime evidence for this documentation-only task.

## Ownership and constraints

The main editor owns existing documents and this plan. Independent writers own only the new `0.3.0` and `0.4.0` PRDs, using `SPL03` and `SPL04` task IDs respectively. Numerical proposals are not accepted equations: implementation is blocked until the relevant mathematical design has maintainer approval, an accepted ADR, synchronized math/architecture text, and independent worked examples. No production code, dependencies, or accepted numerical equations change here.

## Verification record

Documentation updates are complete. The new PRDs contain 11 `SPL03` tasks and 18 `SPL04` tasks, with epics, stories, dependencies, affected modules, acceptance criteria, and evidence requirements. All named task references resolve and listed dependencies point to earlier tasks. Local Markdown file/heading links resolve, and `.venv/bin/python -m mdformat --check .` passes.

A fresh-reader review confirmed the six `0.4.0` demonstrations, the minimal multilayer/temporal `0.3.0` scope, and the deferred downstream work. Integration review aligned recurrent-gradient verification with the surrogate convention rather than requiring finite differences of a hard-spiking model. The `0.3.0` prerequisite wording was clarified so it cannot stand in for missing `0.2.0` release evidence.

No code or accepted numerical equations changed. Numerical tests and builds were not run for this documentation-only task. Future implementation gates remain required by the release PRDs and repository definition of done; this plan is not evidence that those releases are implemented.
