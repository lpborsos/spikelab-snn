---
name: commit
description: Safely create a focused SpikeLab SNN Git commit from reviewed changes. Use whenever the user asks to commit, stage and commit, prepare a commit, or make the current work commit-ready. Protect unrelated work, run the repository's canonical Ruff, mdformat, mypy, pytest/coverage, build, and relevant smoke gates, stage exact paths, and create one accurate conventional commit without pushing.
---

# Commit

Create one focused commit only after implementation, tests, documentation, and impact updates are settled. Never push, open or merge a pull request, amend, reset, discard work, or rewrite history unless separately requested.

A request to commit authorizes the commit described by the current task. Do not add an extra confirmation step unless the intended paths or message remain materially ambiguous after inspecting repository evidence.

## 1. Establish branch and scope safety

Inspect the current branch, working tree, staged changes, and diffs.

- Preserve the checked-out branch.
- Stop if there are no changes.
- Classify every changed path as intended work, required impact artifact, generated output, or unrelated user work.
- Never stage unrelated paths or use broad staging commands such as `git add .` or `git add -A`.
- Never discard, overwrite, or silently include pre-existing user changes.
- Treat tracked build output, caches, coverage data, virtual environments, `*.egg-info`, and secrets as accidental artifacts unless the repository explicitly says otherwise.
- If pre-staged changes make the intended commit ambiguous, ask whether they belong. Otherwise preserve and include only what the task clearly authorizes.

## 2. Review the impact

Read the applicable task requirements and repository authorities. Confirm whether the change requires updates to:

- focused behavioral tests;
- public API exports and type information;
- `docs/math-spec.md` for approved numerical changes;
- architecture, README, examples, or CLI documentation;
- dependency declarations or an ADR;
- stale callers, names, comments, and compatibility paths.

Reject unapproved changes to equations, indexing, comparison operators, orientation, dtype, reset semantics, update order, runtime dependencies, or MVP scope.

## 3. Run the canonical gate

Run focused tests for the changed behavior first. Then run the complete repository gate exactly as specified in `AGENTS.md`:

```bash
ruff format --check .
mdformat --check .
ruff check .
mypy src/spikelab_snn
pytest -m "not reference" --cov=spikelab_snn --cov-fail-under=90
python -m build
```

Run an applicable smoke scenario after the automated gate when the changed surface needs it, such as:

```bash
python -m spikelab_snn --help
```

Use the actual relevant CLI or example rather than substituting `--help` when behavior beyond argument registration changed.

On failure, fix the narrow cause, rerun the affected focused check, then rerun the complete gate before committing. Never bypass hooks, weaken tests, exclude failing code, or report a partial gate as complete.

## 4. Determine the message

Use a user-provided message only if it accurately describes the staged change. Otherwise derive:

```text
<type>(<scope>): <imperative summary>
```

Use `feat`, `fix`, `refactor`, `test`, `docs`, `build`, `ci`, `chore`, or `perf`. Choose a concrete scope such as `encoders`, `lif`, `simulation`, `decoders`, `cli`, `viz`, `docs`, or `tests`. Keep the subject focused on the observable change.

Do not fabricate human review, test execution, issue links, sign-offs, or authorship trailers.

## 5. Stage exact paths and create the commit

- Stage only the intended explicit paths.
- Inspect the staged diff, whitespace errors, and staged path set.
- Ensure the staged content matches the validated working-tree content and contains no secret, cache, build, coverage, debug, or unrelated artifact.
- Create one conventional commit with the accurate final message.
- Re-read the resulting commit identifier, message, and path set.

## Report

Report:

- commit SHA and message;
- included paths and any intentionally excluded changed paths;
- focused tests, complete gate, and smoke commands actually run with results;
- documentation or impact artifacts changed or deliberately not applicable;
- any remaining risk.

Do not push as a side effect.
