# hybrid-fusion

[![CI](https://github.com/rmems/hybrid-fusion/actions/workflows/ci.yml/badge.svg)](https://github.com/rmems/hybrid-fusion/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/hybrid-fusion.svg)](https://crates.io/crates/hybrid-fusion)
[![docs.rs](https://docs.rs/hybrid-fusion/badge.svg)](https://docs.rs/hybrid-fusion)
[![Maintainability](https://qlty.sh/gh/rmems/projects/hybrid-fusion/maintainability.svg)](https://qlty.sh/gh/rmems/projects/hybrid-fusion)
[![Rust 1.99.0](https://img.shields.io/badge/Rust-1.99.0-orange)](https://github.com/rmems/hybrid-fusion/blob/main/rust-toolchain.toml)
[![MSRV 1.99.0](https://img.shields.io/badge/MSRV-1.99.0-blue)](https://github.com/rmems/hybrid-fusion/blob/main/Cargo.toml)
[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue.svg)](LICENSE-MIT)

**Pure-Rust master orchestrator for a hybrid transformer <-> spiking neural
network stack.** Zero Candle, zero CUDA, zero Julia.

`hybrid-fusion` defines the orchestration contract for piping transformer
hidden states into spiking neural network dynamics. It is intentionally
**backend-agnostic**: transformer and SNN implementations are injected via
traits (`Transformer`, `SpikingNetwork`), so downstream consumers choose
their own math engines.

## Architecture

```text
token_ids: &[u32]
     |
     v  Transformer::hidden_states
Tensor   [seq_len, dim]
     |
     v  projector::embed_to_stimuli_with_width   (pool -> resize -> tanh)
stimuli: Vec<f32>       in [-1, 1], length == snn.num_channels()
     |
     v  SpikingNetwork::step(&stimuli, &modulators)
fired_neurons: Vec<usize>
```

The `tanh` squash is applied **after** pooling and resizing so the values
fed into the SNN are always bounded.

## Scope / Boundaries

This crate **owns**:

- Orchestration of hybrid ANN -> SNN forward-pass paths.
- Transformer hidden-state pooling and resizing into bounded SNN stimuli.
- The public `HybridNetwork<T, S>` API and error boundaries.
- Pure MoE routing math (top-k, normalize, synthetic gate scores) in `routing`
  ([#26](https://github.com/rmems/hybrid-fusion/issues/26)); not tensor matmul
  against checkpoint weights.
- Reverse-path orchestration (`ReverseHybridPath`): SNN activity → embedding → MoE route
  ([#23](https://github.com/rmems/hybrid-fusion/issues/23)).
- Neutral planning topology (`AnnTopology`, `SnnTopology`, `HybridTopology`) and
  `HybridExecutionPlan` compiled from it. ANN dimensions may come from a
  `TopologySource`. SNN dimensions are caller-supplied.

This crate **does not own**:

- Tensor / transformer math -> [`cortex-hybrid`](https://github.com/rmems/cortex-hybrid)
  (including real-weight gate matmul once backends land).
- GGUF / Safetensors parsing, mmap, layout discovery, tensor-role
  classification, and model-topology discovery ->
  [`engram-parser`](https://github.com/rmems/engram-parser), the sole
  checkpoint-format owner. Migration:
  [Migrating off format-specific loaders](docs/implementing-backends.md#migrating-off-format-specific-loaders).
- Neuron dynamics and SNN integration internals ->
  [`neuromod`](https://github.com/Limen-Neural/neuromod)
  (still under Limen-Neural until that crate returns to `rmems`).
- SNN runtime / scheduling -> `brainstem-daemon`.

See [issue #5](https://github.com/rmems/hybrid-fusion/issues/5) for the full
boundary matrix, and [docs/extraction-map.md](docs/extraction-map.md) for the
v0.3 ownership plan.

## Installation

For the crates.io release, use Rust 1.99.0 or later and add this to your
project's `Cargo.toml`:

```toml
[dependencies]
hybrid-fusion = "0.4"
```

Cargo enables no optional features by default. Enable `backends` for the
reference backends, `neuromod` for the SNN adapter, or `axon-encoder` for the
sensory encoder adapter.

## Quick start

Prefer [`HybridNetwork::try_new`](https://docs.rs/hybrid-fusion/latest/hybrid_fusion/struct.HybridNetwork.html#method.try_new)
so transformer dim, max sequence length, and SNN channel count are checked
against the backends before the first forward call.
[`HybridNetwork::new`](https://docs.rs/hybrid-fusion/latest/hybrid_fusion/struct.HybridNetwork.html#method.new)
remains as an unvalidated pre-1.0 compatibility constructor.

```rust
use hybrid_fusion::{
    HybridConfig, HybridNetwork, NeuroModulators, Result, SpikingNetwork, Tensor, Transformer,
};

struct TinyTransformer {
    dim: usize,
    max_seq_len: usize,
}

impl Transformer for TinyTransformer {
    fn hidden_states(&self, token_ids: &[u32]) -> Result<Tensor> {
        let seq = token_ids.len();
        Tensor::try_from_vec(vec![0.1; seq * self.dim], &[seq, self.dim])
    }
    fn dim(&self) -> usize {
        self.dim
    }
    fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }
    fn param_count(&self) -> usize {
        0
    }
}

struct TinySnn {
    channels: usize,
}

impl SpikingNetwork for TinySnn {
    fn step(
        &mut self,
        _stimuli: &[f32],
        _modulators: &NeuroModulators,
    ) -> Result<Vec<usize>> {
        Ok(Vec::new())
    }
    fn num_channels(&self) -> usize {
        self.channels
    }
}

let config = HybridConfig::tiny();
let transformer = TinyTransformer {
    dim: config.transformer.dim,
    max_seq_len: config.transformer.max_seq_len,
};
let snn = TinySnn {
    channels: config.snn_input_channels,
};
let mut net = HybridNetwork::try_new(transformer, snn, config).unwrap();
let out = net.forward(&[1u32, 2, 3, 4], None).unwrap();
assert_eq!(out.embedding.len(), 128);
```

## Public surface

| Item | Purpose |
|------|---------|
| `HybridNetwork<T, S>` | Generic orchestrator over any `Transformer` + `SpikingNetwork`. Prefer `try_new` for construction. |
| `ReverseHybridPath<R>` | Reverse-path host: activity → project → `ExpertRouter` → MoE fields. |
| `Transformer` trait | Backend-agnostic transformer interface. Reports `BackendCapabilities`. |
| `SpikingNetwork` trait | Backend-agnostic SNN interface. Reports `BackendCapabilities`. |
| `ExpertRouter` trait | MoE routing: embedding → expert weights / selection. |
| `SpikeActivity` | Pure spike/membrane bag for reverse-path projection. |
| `ProjectionMode` + `project_spike_activity` | SNN activity → dense embedding for MoE (pure modes). |
| `routing` helpers | Always-on pure MoE math (gates, softmax, top-k, entropy). |
| `AnnTopology` / `SnnTopology` / `HybridTopology` | Format-neutral planning input. No checkpoint file and no format loader required. |
| `TopologySource` | Adapter hook that yields `AnnTopology`. This crate does not open files. |
| `GgufLoader` / `SafetensorsLoader` | **Deprecated** compatibility shims. Parsing belongs to `engram-parser`. See the [migration guide](docs/implementing-backends.md#migrating-off-format-specific-loaders). |
| `SyntheticExpertRouter` / `StubExpertRouter` | File-free `ExpertRouter` impls (**requires `backends` feature**). |
| `NeuromodSnn` | Real SNN backend adapter over `neuromod` 0.7 (LIF/Izhikevich) implementing `SpikingNetwork` (**requires `neuromod` feature**). `SimpleSnn` under `backends` is a reference/mock only. |
| `NeuroModulators` | Neuromodulator struct passed to SNN steps. |
| `HybridConfig` / `TransformerConfig` | Predefined configs (`tiny`, `olmo_1b`). |
| `projector::embed_to_stimuli_with_width` | Pool -> resize -> tanh adapter. |
| `Tensor` | Lightweight owned tensor (data + shape). |
| `HybridError` / `ForwardValueStage` | Orchestration errors, including hidden-state contract diagnostics. |
| `BackendCapabilities` / `CapabilityNegotiation` | Side-effect-free backend reports and policy-driven stage/backend compatibility. No device management. |

## Guides

- **[Implementing a Backend](docs/implementing-backends.md)** — trait contracts, data flow, tensor shape conventions, and a minimal working example for `Transformer` + `SpikingNetwork`.
- **[Extraction map](docs/extraction-map.md)** — what is extractable from corinth-canal / grok-ozempic into hybrid-fusion vs sibling crates (MoE, dual GGUF+Safetensors, non-extract list).

## Sensory encoding adapter (optional `axon-encoder` feature)

`AxonEncoderAdapter`'s rate and temporal ANN→SNN coding comes from
[`axon-encoder`](https://crates.io/crates/axon-encoder) 0.6; it does not
replace the in-tree `SpikeEncoder` implementations (`RateEncoder` in
`src/encoding.rs`). The optional `axon-encoder` feature exposes
`AxonEncoderAdapter`, a `DomainAdapter` that mean-pools, resizes and `tanh`s
the hidden state, then advances a wrapped `axon_encoder::Encoder` by one
`encode_step` tick per call. Constructors: `rate` (`RateEncoder`),
`embedding_rate` (`EmbeddingRateEncoder`), `temporal` (`TemporalEncoder`),
`with_encoder_channels` (any channel-fixed encoder) and `with_encoder` (any
width-agnostic encoder). SNN→ANN decoding stays in-tree via
`PoolResizeTanhAdapter`. Plug it into a host with
`HybridNetwork::with_adapter`.

```sh
cargo build --features axon-encoder
```

This feature is a tracked exception to the no-concrete-backend-types rule:
the adapter's public API takes axon-encoder encoder types, because callers
configure those encoders directly.

## Spiking backend (optional `neuromod` feature)

`hybrid-fusion` stays backend-agnostic, but it ships one production-oriented
`SpikingNetwork` implementation behind the optional `neuromod` feature:
`NeuromodSnn`, an adapter over [`neuromod`](https://crates.io/crates/neuromod)
0.7's LIF/Izhikevich spiking engine. `SimpleSnn` (under the `backends` feature)
is a deterministic reference/mock only, kept for tests and examples; enable
`neuromod` and use `NeuromodSnn` when you need real neuron dynamics.

```sh
cargo build --features neuromod
```

### Fixed-seed smoke tests (issue #45, RM-2208)

`smoke/cortex-neuromod` runs real cortex-hybrid ANN stages into real SNN
backends. It is a separate package, not a feature of this library and not a
Cargo workspace member, so resolving or publishing `hybrid-fusion` does not
fetch cortex-hybrid.

```sh
cargo test --manifest-path smoke/cortex-neuromod/Cargo.toml --locked
```

The harness uses published `cortex-hybrid` 0.2.0 from crates.io (package VCS
commit `704c3128f9bca71266fb5f40d41faa7862412c3c`) and depends on this crate
with `neuromod` and `axon-encoder` enabled. Verified on 2026-11-25: 18 passed,
0 failed, 0 ignored. `cargo test` and `cargo test --features neuromod` in the
library root do not build it.

Fixtures, also documented at the top of the test modules:

- Token ids `[1, 3, 0]` through cortex-hybrid `ReferenceExecutor`'s embedding
  stage (vocab 4, dim 4, fixed token and position tables).
- `embed_to_stimuli_with_width` mean-pools, resizes to 4 channels, and applies
  `tanh`.
- `NeuromodSnn::with_seed(4, 4, 0x45_5EE5)` stepped 4 times on that stimulus.
- Every hidden value and stimulus must be finite. Fired indices must be in
  `0..4`. Total spikes must be in `1..=16` (not silent; at most one fire per
  neuron per step).
- A second network with the same seed, and `reset()` plus `reseed(0x45_5EE5)`,
  must emit the same per-step fired indices. A different seed may differ.
- `tests/ann_snn_ann_round_trip.rs` chains the cortex-only ANN→SNN→ANN path:
  embedding `[3, 4]` → mean-pooled `[4]` signal → axon `EmbeddingRateEncoder`
  → cortex `NeuromodNetwork` (4 LIF channels, seed `0x2208_5EED`, 5 frozen
  ticks) → `SpikeCountDecoder` readout `[4]` → cortex readout stage `[1, 2]`.
  Its spike trace and readouts are golden-tested under `tests/fixtures/`.

The crate's MSRV is `rust-version = 1.99.0` for **all** builds, default and
feature-enabled alike. The optional `axon-encoder` 0.6 dependency requires
Rust 1.99.0, and Cargo applies the declared minimum to the entire package.
The default library code builds on Rust 1.88.0 when tested with a lower local
manifest floor. The development compiler is pinned separately in
`rust-toolchain.toml`.

### Neuromodulator mapping

`neuromod`'s modulator vocabulary (`{ dopamine, serotonin, acetylcholine,
norepinephrine }`, all defaulting to `0.0`) differs from hybrid-fusion's.
`NeuromodSnn` converts explicitly, setting every neuromod field:

| hybrid-fusion field | neuromod field   | note |
|---------------------|------------------|------|
| `dopamine`          | `dopamine`       | `(dopamine + aux_dopamine).clamp(0.0, 1.0)` |
| `aux_dopamine`      | `dopamine`       | folded into `dopamine` (secondary reward channel) |
| `cortisol`          | `norepinephrine` | direct; norepinephrine models stress/arousal |
| `acetylcholine`     | `acetylcholine`  | direct |
| `tempo`             | *(none)*         | intentionally not mapped (step/timebase policy; neuromod's step has no timebase input) |
| *(none)*            | `serotonin`      | left at `0.0`; no hybrid-fusion source |

Note that hybrid-fusion defaults `dopamine` and `acetylcholine` to `0.5` and
`tempo` to `1.0`, while all neuromod modulators default to `0.0`.

Stepping is deterministic by construction: build with
`NeuromodSnn::with_seed(num_channels, num_neurons, seed)?`, and the trait `step` routes
through an owned seeded generator (backed by neuromod's `step_with_rng`), so the
same dimensions, seed and stimulus sequence reproduce the same fired-index sequence.
`reset()` resets neuron dynamics without reseeding; `reseed(seed)` restarts the
random stream.

Input and output widths are explicit: `num_channels()` is the stimulus width;
`num_neurons()` is the output LIF population and fired-ID domain. For example,
`NeuromodSnn::with_seed(16_384, 8, seed)?` chooses eight fully connected outputs,
not 16,384 outputs with only the first eight reachable. Use `num_neurons()` (or
`HybridOutput.num_neurons`) for `SpikeActivity::from_fired` and the reverse host.
No spike IDs are replicated or padded to the input width.

Those dimensions allocate **2 MiB of matrix payload**, not total process memory:
512 KiB weights, 1 MiB eligibility, 512 KiB replay weights.
`pre_inference_matrix_bytes(inputs, outputs)` reports that payload; constructors
reject zero dimensions or payloads above `MAX_MATRIX_BYTES` (64 MiB) before
allocation. Memory is linear in input width only for a fixed output population.
See the [migration and upstream limitations](docs/implementing-backends.md#rm-1940-migration)
before choosing a topology; reduced and full populations are not equivalent.

### Public vocabulary decision

hybrid-fusion keeps its public `NeuroModulators { dopamine, cortisol,
acetylcholine, tempo, aux_dopamine }` unchanged, and the adapter performs the
explicit conversion above. This keeps churn low, preserves backward
compatibility for existing callers, and keeps neuromod types out of the public
contract: no neuromod type appears in any public signature or re-export.

## Status

Experimental. API is expected to change as backend crates evolve.

## License

Licensed under either of [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE)
at your option.
