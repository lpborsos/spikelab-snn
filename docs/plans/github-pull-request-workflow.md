# GitHub pull-request workflow

## Scope

The maintainer requested PowerChat's merge-request template and skill copied into
SpikeLab SNN with only GitHub and project-specific adaptations. This is repository
tooling, not a new numerical feature or authorization for `0.4.0` implementation.

## Changes

1. Replace `.github/pull_request_template.md` with the supplied template, changing
   MR terminology to PR terminology without adding sections.
1. Copy `create-mr` and its companion `update-mr` into `.codex/skills/create-pr/`
   and `.codex/skills/update-pr/`, including explicit-invocation policies.
1. Adapt GitLab commands, template links, and PowerChat-specific evidence to
   GitHub and SpikeLab SNN. Preserve preview/approval and no-merge boundaries.

## Acceptance and verification

- The template retains the source headings and order.
- Both skills resolve their template/companion links and retain invocation policies.
- Changed Markdown passes the repository's `mdformat --check` command.
- Report live release-branch, pull-request, and CI status separately from local
  tooling changes; do not commit, push, merge, tag, or publish as a side effect.
