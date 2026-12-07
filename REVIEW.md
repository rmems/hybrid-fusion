# REVIEW.md

Code review guidelines for hybrid-fusion.

## Architecture reference

The core data flow is:

```text
token_ids -> Transformer::hidden_states -> projector -> tanh -> SpikingNetwork::step -> fired_neurons
```

`hybrid-fusion` is a **pure orchestration crate** — it defines traits and wires them together. It must never depend on concrete SNN or Transformer implementations.

## Review checklist

Copy-paste this into every PR review:

### Trait boundaries

- [ ] No concrete `cortex-tensor`, `neuromod`, or backend-specific types in public API
      (tracked exception: the feature-gated `AxonEncoderAdapter` takes
      `axon_encoder::Encoder` types, RM-1811)
- [ ] Pluggable surface stays trait/type contracts: `Transformer`, `SpikingNetwork`
      (incl. `step_frozen`), `SpikeEncoder` / `SpikeDecoder`, `ExpertRouter`
      (incl. `gate_logits`), `SpikeActivity`, the `SpikingExpertRouter` host,
      and neutral planning topology
      (`HybridTopology`, `TopologySource`). `GgufLoader` / `SafetensorsLoader`
      are deprecated compatibility shims; do not add a new loader abstraction
      (plus config/output types)
- [ ] hybrid-fusion's ANN↔SNN step contract stays in sync with cortex-tensor's
      twin `src/snn` contract (issue #61, decision RM-2206/RM-2360): wording
      must not claim cortex-tensor is ANN-only or that this is the stack's
      single contract, the mapping lives in
      `docs/adr/0002-snn-step-contract-parity.md`, and
      `smoke/cortex-neuromod/tests/snn_contract_parity.rs` runs both trait
      sets against the same seeded inputs (CI gates it via the smoke package)
- [ ] No new `use` statements pulling in concrete backend crates
- [ ] Public types are generic over trait bounds, not pinned to implementations
- [ ] Reverse-path MoE: pure routing math / types here; mmap loaders and gate matmul
      stay in `engram-parser` / `cortex-tensor` (see `docs/extraction-map.md`)
- [ ] Reference: issue #5 boundary matrix for ownership rules

### Invariants

- [ ] Stimuli values are always in `[-1, 1]` (enforced by `tanh` in projector;
      the `SpikingExpertRouter` path feeds encoder-encoded gate logits instead,
      and the backend's own preflight rejects what it cannot integrate)
- [ ] Tensor dimension extents are always > 0 (reject any axis of length 0; rank-0 scalars are allowed)
- [ ] `token_ids` is never empty (validated in `HybridNetwork::forward`)
- [ ] `token_ids.len()` never exceeds `transformer.max_seq_len()`
- [ ] `HybridNetwork::try_new` rejects zero or disagreeing transformer dim,
      max sequence length, and SNN channel counts (`HybridError::ConfigMismatch`)
- [ ] Hidden-state rank is 1 (`[dim]`) or 2 (`[seq, dim]`); other ranks error before `snn.step`
- [ ] `Transformer::dim()` is `> 0`; Rank-2 `shape[0] == token_ids.len()` and hidden width equals `Transformer::dim()`
- [ ] Hidden / pooled / stimuli buffers are finite; zero-channel SNNs are rejected
- [ ] JSON serialization of `f32`-bearing record types (`HybridOutput`, `ExpertRouteOutput`,
      `SpikingRouteOutput`, `SpikeActivity`, `NeuroModulators`, `Tensor`) fails closed on
      NaN/±Inf with an error naming the field, never writes `null` (`serde_finite` policy, RM-1465)
- [ ] `global_step` is unchanged on every forward-path validation failure
- [ ] No silent fallback on shape mismatches — return an error

### Safety

- [ ] No `unsafe` code unless explicitly justified with a safety comment
- [ ] No new dependencies on concrete SNN or Transformer implementations
- [ ] Feature gates used correctly for optional functionality

### Testing

- [ ] `cargo test --all-features` passes
- [ ] `cargo clippy -- -D warnings` is clean
- [ ] New code has corresponding tests
- [ ] Tests cover happy path and edge cases (empty input, max-length, zero-dim rejection)

### Documentation

- [ ] SPDX license header on all `.rs` files
- [ ] Doc comments on all public items (`///` for items, `//!` for modules)
- [ ] Breaking changes documented in CHANGELOG.md

## What to look for in trait changes

Changes to `Transformer`, `SpikingNetwork`, `ExpertRouter`, `SpikeActivity`, or
`NeuroModulators` require extra scrutiny:

1. **Backward compatibility** — adding a method with a default impl is safe; removing or renaming one breaks every downstream implementor
2. **Semantic contracts** — does the new method carry invariants (e.g., output bounds, shape requirements)? Document them in the trait-level doc comment
3. **Boundary ownership** — verify the owning crate/team is listed in the
   [issue #5](https://github.com/rmems/hybrid-fusion/issues/5) boundary matrix
   (historically tracked as LIM-9) before merging trait changes
4. **Downstream impact** — check if `neuromod`, `cortex-tensor`, or any SNN backend implements the trait and would break

## Boundary matrix

The [issue #5](https://github.com/rmems/hybrid-fusion/issues/5) boundary matrix
(historically “LIM-9”) is the source of truth for which team owns which trait
and which crate may depend on which. Consult it before merging any change that touches:

- Trait definitions in `src/traits.rs`
- Public re-exports in `src/lib.rs`
- `Cargo.toml` dependencies

## Common review comments

### Edition 2024 is intentional

Do not suggest downgrading to edition 2021. This project uses edition 2024.

### tanh is the boundary enforcer

The projector applies `tanh` to guarantee stimuli are in `[-1, 1]`. If you see code that bypasses the projector to feed raw values into `SpikingNetwork::step`, flag it.

### Zero-extent tensor axes are a bug

If a code path produces a tensor with any axis of length 0, that is always an error — never silently propagate it. Rank-0 (scalar) tensors with `shape = []` and one element are allowed.

## AI reviewer notes

### Codacy

- Flags markdown lint issues — check CHANGELOG formatting
- May flag `println!` — prefer `eprintln!` or logging in library code

### Gemini

- May flag relative links in doc comments — use plain text license references
- Generally accurate on code quality suggestions

### CodeRabbit

- Auto-resolves threads when fix is pushed — verify thread status before merging
- Sometimes flags pre-existing issues — confirm the issue was introduced by the PR

## CI/CD reference

Run locally before pushing:

```bash
cargo check                                  # compile check
cargo test --all-features                    # all unit + doc tests
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps                 # default features
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps --all-features  # all features
cargo clippy --all-targets --all-features -- -D warnings  # match CI
```
