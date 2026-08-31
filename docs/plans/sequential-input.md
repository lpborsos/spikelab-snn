# Sequential input implementation plan

**Status:** Complete\
**Requirements:** `tmp/sequential-input-contract.md`, follow-up artifact isolation request

## Dependencies

- Existing configured CLI, encoders, `DenseLIFNetwork`, `simulate`, decoders, and result serialization.
- No unresolved numerical decision: each sample retains the existing time-major simulator contract and starts from `network.initial_membrane`.

## Scope

- Add mutually exclusive inline JSON and JSON/JSON Lines dataset sources to `spikelab-snn simulate`.
- Validate records in source order and stream JSON Lines without accumulating prior samples or traces.
- Reuse one local rate-encoder generator across a dataset while isolating network state per sample.
- Emit per-sample JSON Lines or concise human output followed by a completion summary.
- Persist conditional per-sample artifacts through staging directories and a flushed dataset manifest.
- Allocate a unique `<epoch-nanoseconds>-<run-name>` sibling directory for every artifact-producing run.
- Preserve overwrite protection inside each allocated run directory; prior runs remain immutable.
- Report the allocated artifact directory and add focused CLI coverage for consecutive runs.
- Provide a runnable `examples/sequential.toml` configuration and exercise it through the real CLI.

## Verification

- Run focused sequential-input tests and existing CLI/serialization tests.
- Run the complete repository verification gate from `AGENTS.md`.
- Review `docs/definition-of-done.md` and mark this plan complete only after every applicable item passes.

## Out of scope

- Batched or parallel simulation, three-dimensional simulator inputs, state carryover, plotting, dataset preprocessing, retries, shuffling, CSV input, and dataset inspection.
