# ADR-0002: Typed encoding inputs and an optional physical clock

## Status

Accepted. The maintainer approved the decisions in the 0.2.0 PRD and authorized implementation on 2026-09-05.

## Date

2026-09-05

## ADR Dependencies

Depends on [ADR-0001](0001-core-design.md). Enables SPL02-001 through SPL02-031 in the [0.2.0 PRD](../project-management/PRD-0.2.0.md). This extends static input handling without replacing the accepted numerical core.

## Context

Static feature vectors cannot describe adjacent sample transitions or timestamped ON/OFF events. Population representation and signed inputs expand raw features into more spike channels. Physical encoders need a conversion from milliseconds or Hz to discrete bins, but existing simulations already have sufficient step-based timing.

## Decision

- Preserve the three existing encoders and all LIF, dtype, ownership, reset, and weight-orientation contracts.
- Represent input explicitly as one of static values, sampled matrices, Boolean spikes, or signed event records. Validate each form without implicit reshaping.
- Distinguish raw feature count from encoded channel count. Group expanded channels by feature, then ON/OFF or supplied population-center order. Weights explicitly match encoded columns. Direct Boolean inputs use identity columns and do not invent upstream provenance.
- Introduce an optional positive `timestep_ms`; require it only for physical encoding or timestamped input. Use floor-based bins and `[0, timesteps * timestep_ms)`. Merge same-channel arrivals into Boolean occupancy. Do not reinterpret per-step `beta`.
- Generate Poisson events using exponential inter-arrival times. Population uses Gaussian responses followed by exactly linear TTFS, Bernoulli, or Poisson. Widths are either a shared scalar or a separate complete feature-by-center matrix.
- Use the PRD formulas for adjacent delta, competition ranks, fixed-count ISI bursts, and periodic phase. Phase has `none` and `period` zero policies, defaulting to `none`.
- Keep numerical functions independent of configuration and CLI. One configured encoding boundary constructs encoders, applies typed inputs, and provides metadata for single and sequential consumers.
- Preserve independent sequential records and one advancing local RNG stream. Validate the complete dataset before reports or artifact creation.
- Resolve explicit CLI parameters over TOML and apply defaults afterward. Reject irrelevant settings and explicit mutually exclusive width forms.

## Alternatives considered

A mandatory physical clock would break or mislabel existing step-only uses. An event-driven or count-valued simulator would replace the Boolean discrete core. Direct Poisson occupancy sampling would not demonstrate the selected waiting-time algorithm. Generic encoder pipelines and automatic weight expansion would hide semantics and add unrequested scope. These alternatives are rejected.

## Consequences

Configuration and presentation must understand input kinds and expanded channel mappings. Dense population arrays and offline prevalidation can use more memory; high-rate Poisson generation can perform substantial work before collisions are merged. Those costs are documented rather than concealed by an algorithm substitution.

Existing static calls remain valid. New input forms and clock settings are additive. CLI parameter-only overrides intentionally no longer require repeating the encoder selection. Training, physical membrane time constants, continuous chunk state, and live sensors remain excluded.

## Migration and validation

Implement the ordered tasks in the PRD. Defend literal worked arrays, bin endpoints, channel ordering with non-symmetric weights, population width shape, phase-zero onset, independent sequential state, local RNG advancement, CLI/TOML equivalence, metadata round trips, and non-mutation. Execute the complete repository gate and every handwritten example before release. No new core runtime dependency is required.
