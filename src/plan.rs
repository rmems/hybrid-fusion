// SPDX-License-Identifier: MIT OR Apache-2.0

//! Typed stage graph and validated [`HybridExecutionPlan`] (v0.4 execution
//! contract, RM-1804 / issue #40).
//!
//! This module is the structural description of a hybrid ANN ↔ SNN pipeline.
//! It owns **no numerical implementation**: stages carry names, kinds,
//! shape/dtype port contracts, and an execution-domain assignment; edges are
//! explicit [`EdgeKind::Forward`] or [`EdgeKind::Feedback`] connections.
//! [`StageGraph::compile`] validates the graph into a deterministic
//! [`HybridExecutionPlan`] — deterministic stage IDs, deterministic
//! topological order, deterministic serialization — while the existing
//! [`crate::HybridNetwork`] / [`crate::ReverseHybridPath`] hosts keep their
//! numerical semantics unchanged.
//!
//! Capability negotiation lives in [`crate::capabilities`]: a compiled plan is
//! the structural input, and [`crate::CapabilityNegotiation`] checks offered
//! [`crate::BackendCapabilities`] against per-stage requirements before any
//! backend runs. Format-neutral dimensions enter through
//! [`crate::HybridTopology`]. This module still does not model devices,
//! checkpoint parsing, neuron dynamics, or model-family policy, and a compiled
//! plan is a description: it is not connected to host execution.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::adapter::DomainAdapter;
use crate::encoding::{SpikeDecoding, SpikeEncoding};
use crate::topology::{AnnTopology, HybridTopology, SnnTopology};
use crate::types::{Dtype, HybridConfig, ProjectionMode};

// ── Identifiers ─────────────────────────────────────────────────────────────

/// Deterministic stage identifier: assigned in insertion order (`s0`, `s1`, …)
/// and stable across serialization round-trips.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct StageId(u32);

impl StageId {
    /// Raw numeric index (insertion order).
    pub fn index(self) -> u32 {
        self.0
    }
}

impl fmt::Display for StageId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "s{}", self.0)
    }
}

// ── Stage taxonomy ──────────────────────────────────────────────────────────

/// Semantic role of a stage in the graph.
///
/// Each kind maps to a default [`ExecutionDomain`] and an allowed-domain set
/// used by [`StageGraph::compile`]; the mapping is intentionally coarse — it
/// places the stage on the side of the ANN/SNN boundary it belongs to, not on
/// a specific device.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum StageKind {
    /// Token / position embedding lookup.
    Embedding,
    /// Attention block (self- or cross-attention).
    Attention,
    /// Dense feed-forward / MLP block.
    DenseMlp,
    /// Monolithic transformer stack (embedding + attention + MLP treated as a
    /// single stage, matching the current [`crate::Transformer`] trait).
    Transformer,
    /// MoE gating / router stage.
    MoeRouter,
    /// MoE expert evaluation stage.
    MoeExperts,
    /// ANN ↔ SNN projection / adaptation stage (e.g. `project_spike_activity`
    /// or `embed_to_stimuli_with_width`).
    Adaptation,
    /// Spiking network block (one or more SNN timesteps).
    SpikingBlock,
    /// Readout / output projection stage.
    Readout,
}

impl StageKind {
    /// Domain a stage runs in when [`ExecutionDomain::Auto`] is assigned.
    pub fn default_domain(self) -> ExecutionDomain {
        match self {
            Self::Embedding
            | Self::Attention
            | Self::DenseMlp
            | Self::Transformer
            | Self::Readout => ExecutionDomain::Ann,
            Self::MoeRouter | Self::MoeExperts => ExecutionDomain::Moe,
            Self::Adaptation => ExecutionDomain::Adapter,
            Self::SpikingBlock => ExecutionDomain::Snn,
        }
    }

    /// Domains this kind may be explicitly assigned to.
    ///
    /// A stage pinned outside its allowed set fails compilation with
    /// [`PlanError::InvalidDomain`]. [`ExecutionDomain::Auto`] is always
    /// accepted and resolves to [`Self::default_domain`].
    pub fn allowed_domains(self) -> &'static [ExecutionDomain] {
        match self {
            Self::Embedding | Self::Attention | Self::DenseMlp | Self::Transformer => {
                &[ExecutionDomain::Ann]
            }
            Self::MoeRouter | Self::MoeExperts => &[ExecutionDomain::Moe, ExecutionDomain::Ann],
            Self::Adaptation => &[ExecutionDomain::Adapter, ExecutionDomain::Ann],
            Self::SpikingBlock => &[ExecutionDomain::Snn],
            Self::Readout => &[ExecutionDomain::Ann, ExecutionDomain::Adapter],
        }
    }
}

/// Execution-domain assignment for a stage.
///
/// This is the **assignment hook** RM-1804 exposes for capability negotiation
/// (RM-1805 / [`crate::CapabilityNegotiation`]): a planner may pin a stage to a
/// domain with [`StageGraph::set_domain`], subject to
/// [`StageKind::allowed_domains`]. [`Auto`](Self::Auto) defers to the kind's
/// default domain at compile time. Negotiation then checks that an offered
/// backend actually advertises that domain.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
pub enum ExecutionDomain {
    /// Resolved from [`StageKind::default_domain`] during compilation.
    #[default]
    Auto,
    /// Dense ANN host compute (transformer, embedding, MLP, readout).
    Ann,
    /// Spiking runtime (SNN timestep execution).
    Snn,
    /// MoE routing / expert evaluation.
    Moe,
    /// ANN ↔ SNN boundary adapter (projection, pooling, encoding).
    Adapter,
}

// ── Port contracts ──────────────────────────────────────────────────────────

/// One dimension of a port's shape contract.
///
/// `Fixed` pins an extent; `Symbolic` binds a name that unifies across edges
/// of the same plan (e.g. `"seq"`); `Any` accepts any extent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DimSpec {
    /// Any extent is acceptable.
    Any,
    /// Exact extent; must be `> 0` (same zero-axis rule as [`crate::Tensor`]).
    Fixed(usize),
    /// Named extent unified across the plan; two different bindings of the
    /// same symbol are incompatible.
    Symbolic(String),
}

impl DimSpec {
    fn resolve(&self, bindings: &BTreeMap<String, usize>) -> Option<usize> {
        match self {
            Self::Fixed(value) => Some(*value),
            Self::Symbolic(name) => bindings.get(name).copied(),
            Self::Any => None,
        }
    }
}

/// Shape/dtype contract on a stage input or output port.
///
/// `dtype: None` means "any dtype". `dims: []` means "rank unconstrained"
/// (wildcard) — it does **not** mean a rank-0 scalar.
///
/// `encoding` / `decoding` declare the spike boundary contract on
/// Adapter→SNN and SNN→Adapter edges (issue #61): they are `None` except on
/// those edges, and are the plan-side mirror of
/// [`SpikeEncoder::encoding`](crate::SpikeEncoder::encoding) /
/// [`SpikeDecoder::decoding`](crate::SpikeDecoder::decoding).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PortSpec {
    /// Element dtype, if constrained.
    pub dtype: Option<Dtype>,
    /// Per-axis contract; empty = rank unconstrained.
    pub dims: Vec<DimSpec>,
    /// Declared ANN→SNN stimulus encoding; `Some` only on ports feeding a
    /// spiking stage. Defaults absent so plans written before the field
    /// existed deserialize unchanged.
    #[serde(default)]
    pub encoding: Option<SpikeEncoding>,
    /// Declared SNN→ANN readout decoding; `Some` only on ports fed by a
    /// spiking stage.
    #[serde(default)]
    pub decoding: Option<SpikeDecoding>,
}

impl PortSpec {
    /// Unconstrained port (any dtype, any rank). Use sparingly: explicit
    /// contracts catch malformed graphs earlier.
    pub fn any() -> Self {
        Self {
            dtype: None,
            dims: Vec::new(),
            encoding: None,
            decoding: None,
        }
    }

    /// `f32` port with the given per-axis contract.
    pub fn f32(dims: Vec<DimSpec>) -> Self {
        Self {
            dtype: Some(Dtype::F32),
            dims,
            encoding: None,
            decoding: None,
        }
    }

    /// `f32` port with all axes pinned to fixed extents.
    pub fn f32_exact(dims: &[usize]) -> Self {
        Self::f32(dims.iter().map(|&d| DimSpec::Fixed(d)).collect())
    }

    /// Declare the ANN→SNN stimulus encoding on this port (issue #61).
    pub fn with_encoding(mut self, encoding: SpikeEncoding) -> Self {
        self.encoding = Some(encoding);
        self
    }

    /// Declare the SNN→ANN readout decoding on this port (issue #61).
    pub fn with_decoding(mut self, decoding: SpikeDecoding) -> Self {
        self.decoding = Some(decoding);
        self
    }

    /// Test compatibility with a producer port under `bindings`, mutating
    /// `bindings` to record newly unified symbolic extents. Returns a
    /// human-readable reason on mismatch.
    ///
    /// Spike contracts: a consumer that declares an encoding/decoding must be
    /// fed by a producer that declares the same scheme and step/window count
    /// (issue #61) — "stimuli reach the SNN with no declared encoding" is a
    /// plan error, and so is a `Rate`/`Latency` mismatch. A `range` mismatch
    /// is **not** an error: the projector already bounds stimuli, and range
    /// differences are a negotiation-report concern, not a structural break.
    fn compatible_with(
        producer: &PortSpec,
        consumer: &PortSpec,
        bindings: &mut DimBindings,
    ) -> std::result::Result<(), String> {
        if let (Some(p), Some(c)) = (producer.dtype, consumer.dtype)
            && p != c
        {
            return Err(format!("dtype mismatch: {p:?} vs {c:?}"));
        }
        if !producer.dims.is_empty() && !consumer.dims.is_empty() {
            if producer.dims.len() != consumer.dims.len() {
                return Err(format!(
                    "rank mismatch: {} vs {}",
                    producer.dims.len(),
                    consumer.dims.len()
                ));
            }
            for (axis, (p, c)) in producer.dims.iter().zip(&consumer.dims).enumerate() {
                unify_dim(p, c, bindings).map_err(|r| format!("axis {axis}: {r}"))?;
            }
        }
        match (&producer.encoding, &consumer.encoding) {
            (None, None) | (Some(_), None) => {}
            (None, Some(c)) => {
                return Err(format!(
                    "consumer declares spike encoding {:?} with {} timestep(s) but the \
                     producer declares none: stimuli would reach the SNN with no \
                     declared encoding",
                    c.kind, c.timesteps
                ));
            }
            (Some(p), Some(c)) => {
                if p.kind != c.kind {
                    return Err(format!(
                        "spike encoding mismatch: {:?} vs {:?}",
                        p.kind, c.kind
                    ));
                }
                if p.timesteps != c.timesteps {
                    return Err(format!(
                        "spike encoding timestep mismatch: {} vs {}",
                        p.timesteps, c.timesteps
                    ));
                }
            }
        }
        match (&producer.decoding, &consumer.decoding) {
            (None, None) | (Some(_), None) => {}
            (None, Some(c)) => {
                return Err(format!(
                    "consumer declares spike decoding {:?} over a {} tick window but \
                     the producer declares none: readouts would leave the SNN with \
                     no declared decoding",
                    c.kind, c.window
                ));
            }
            (Some(p), Some(c)) => {
                if p.kind != c.kind {
                    return Err(format!(
                        "spike decoding mismatch: {:?} vs {:?}",
                        p.kind, c.kind
                    ));
                }
                if p.window != c.window {
                    return Err(format!(
                        "spike decoding window mismatch: {} vs {}",
                        p.window, c.window
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Union-find over symbolic dimension names, plus each equivalence class's
/// concrete extent (`Some(v)` once bound, `None` while still free).
///
/// `Symbolic("x") ↔ Symbolic("y")` edges merge the two symbols so
/// compatibility is independent of edge insertion order: later `Fixed`
/// bindings land on the union root and conflicting extents are rejected.
#[derive(Debug, Default)]
struct DimBindings {
    /// Symbol → union root (only present for non-root symbols).
    parent: BTreeMap<String, String>,
    /// Root symbol → bound extent.
    value: BTreeMap<String, Option<usize>>,
}

impl DimBindings {
    /// Find the union root of `name`, creating it (unbound) if absent.
    fn root(&mut self, name: &str) -> String {
        let mut r = name.to_string();
        while let Some(p) = self.parent.get(&r) {
            r = p.clone();
        }
        // Path compression (best-effort; correctness does not depend on it).
        let mut c = name.to_string();
        while let Some(p) = self.parent.get(&c).cloned() {
            if p != r {
                self.parent.insert(c.clone(), r.clone());
            }
            c = p;
        }
        self.value.entry(r.clone()).or_insert(None);
        r
    }

    /// Merge two symbolic names; rejects conflicting concrete bindings.
    fn union(&mut self, a: &str, b: &str) -> std::result::Result<(), String> {
        let (ra, rb) = (self.root(a), self.root(b));
        if ra == rb {
            return Ok(());
        }
        // Deterministic root choice: lexicographically smaller name wins.
        let (lo, hi) = if ra < rb { (ra, rb) } else { (rb, ra) };
        let va = self.value.get(&lo).copied().flatten();
        let vb = self.value.get(&hi).copied().flatten();
        match (va, vb) {
            (Some(x), Some(y)) if x != y => Err(format!(
                "symbols '{a}' and '{b}' resolve to conflicting extents {x} vs {y}"
            )),
            _ => {
                self.value.insert(lo.clone(), va.or(vb));
                self.value.remove(&hi);
                self.parent.insert(hi, lo);
                Ok(())
            }
        }
    }

    /// Bind a symbolic name to a concrete extent.
    fn bind(&mut self, name: &str, v: usize) -> std::result::Result<(), String> {
        let r = self.root(name);
        match self.value.get(&r).copied().flatten() {
            Some(bound) if bound != v => Err(format!(
                "symbol '{name}' already bound to {bound}, cannot rebind to {v}"
            )),
            _ => {
                self.value.insert(r, Some(v));
                Ok(())
            }
        }
    }

    /// Materialize every symbol whose equivalence class has a fixed extent.
    fn resolved(mut self) -> BTreeMap<String, usize> {
        let names: BTreeSet<String> = self
            .parent
            .keys()
            .chain(self.parent.values())
            .chain(self.value.keys())
            .cloned()
            .collect();
        names
            .into_iter()
            .filter_map(|name| {
                let root = self.root(&name);
                self.value
                    .get(&root)
                    .copied()
                    .flatten()
                    .map(|value| (name, value))
            })
            .collect()
    }
}

fn unify_dim(
    producer: &DimSpec,
    consumer: &DimSpec,
    bindings: &mut DimBindings,
) -> std::result::Result<(), String> {
    use DimSpec::{Any, Fixed, Symbolic};
    match (producer, consumer) {
        (Any, _) | (_, Any) => Ok(()),
        (Fixed(a), Fixed(b)) if a == b => Ok(()),
        (Fixed(a), Fixed(b)) => Err(format!("extent mismatch: {a} vs {b}")),
        (Symbolic(a), Symbolic(b)) => bindings.union(a, b),
        (Symbolic(name), Fixed(v)) | (Fixed(v), Symbolic(name)) => bindings.bind(name, *v),
    }
}

// ── Edges ───────────────────────────────────────────────────────────────────

/// Direction/intent of a graph edge.
///
/// `Forward` edges must form a DAG and define the compiled topological order.
/// `Feedback` edges are explicit recurrent/reverse connections; they are
/// excluded from ordering but are still contract-checked, and require the
/// graph to opt in via [`StageGraph::allow_feedback`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EdgeKind {
    /// Producer → consumer dataflow edge.
    Forward,
    /// Explicit recurrent / reverse-path edge (e.g. SNN activity fed back).
    Feedback,
}

/// A directed edge between two stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Edge {
    /// Producer stage.
    pub from: StageId,
    /// Consumer stage.
    pub to: StageId,
    /// Forward dataflow or explicit feedback.
    pub kind: EdgeKind,
}

// ── Stages ──────────────────────────────────────────────────────────────────

/// One node of the stage graph: name, kind, port contracts, domain hook, and
/// free-form deterministic metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Stage {
    /// Deterministic ID assigned at insertion.
    pub id: StageId,
    /// Human-readable name (must be unique within the graph).
    pub name: String,
    /// Semantic role.
    pub kind: StageKind,
    /// Domain assignment hook (`Auto` resolves at compile time).
    pub domain: ExecutionDomain,
    /// Input port contract; checked against every incoming edge's producer.
    pub input: PortSpec,
    /// Output port contract; checked against every outgoing edge's consumer.
    pub output: PortSpec,
    /// Deterministic metadata (sorted map), e.g. `projection_mode`.
    pub attrs: BTreeMap<String, String>,
}

// ── Errors ──────────────────────────────────────────────────────────────────

/// Structured validation failure for [`StageGraph::compile`].
///
/// Every variant carries the offending IDs/names so callers can pinpoint the
/// defect without parsing the message text.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum PlanError {
    /// The graph has no stages.
    #[error("empty stage graph")]
    Empty,

    /// Two stages share a name.
    #[error("duplicate stage name '{name}'")]
    DuplicateStageName { name: String },

    /// An edge references a stage ID not present in the graph.
    #[error("edge endpoint {stage} does not name a stage")]
    UnknownStage { stage: StageId },

    /// A stage is not reachable from any forward-edge source.
    #[error("stage {stage} ('{name}') is disconnected from the forward flow")]
    Disconnected { stage: StageId, name: String },

    /// Forward edges form a cycle; the listed stages participate in the
    /// unsorted remainder (in deterministic ID order).
    #[error("forward edges form a cycle involving stages {stages:?}")]
    Cyclic { stages: Vec<StageId> },

    /// A `Feedback` edge exists but the graph did not opt in via
    /// [`StageGraph::allow_feedback`].
    #[error("feedback edge {from} -> {to} requires StageGraph::allow_feedback(true)")]
    FeedbackNotPermitted { from: StageId, to: StageId },

    /// Producer output and consumer input contracts do not unify.
    #[error("edge {from} -> {to}: incompatible port contract: {reason}")]
    IncompatibleContract {
        from: StageId,
        to: StageId,
        reason: String,
    },

    /// A stage was pinned to a domain outside its kind's allowed set.
    #[error("stage {stage} ('{name}') of kind {kind:?} cannot run in domain {domain:?}")]
    InvalidDomain {
        stage: StageId,
        name: String,
        kind: StageKind,
        domain: ExecutionDomain,
    },

    /// A port contract is itself malformed (e.g. `Fixed(0)`).
    #[error("stage {stage} ('{name}') has invalid port contract: {reason}")]
    InvalidContract {
        stage: StageId,
        name: String,
        reason: String,
    },

    /// Serialization round-trip of a plan failed structural re-validation.
    #[error("serialized plan is structurally inconsistent: {0}")]
    Inconsistent(String),

    /// A compatibility constructor was given invalid structural parameters
    /// (e.g. zero-valued dimensions).
    #[error("invalid plan parameters: {0}")]
    InvalidParameters(String),

    /// Topology input is absent or not a positive dimension.
    ///
    /// `field` is a stable discriminator
    /// ([`crate::AnnTopology::FIELD_HIDDEN_DIM`],
    /// [`crate::AnnTopology::FIELD_MAX_SEQ_LEN`],
    /// [`crate::SnnTopology::FIELD_INPUT_CHANNELS`],
    /// [`crate::SnnTopology::FIELD_OUTPUT_POPULATION`]),
    /// not a display sentence. Match `field` rather than the Display text, the
    /// same convention as [`Self::IncompatibleCapability`]'s `field`.
    #[error("invalid topology field '{field}': {reason}")]
    InvalidTopology {
        /// Stable field name. Match this, not the Display text.
        field: &'static str,
        /// Why the field cannot be used for planning.
        reason: String,
    },

    /// No offered backend can run `stage` in `domain`.
    ///
    /// Produced by capability negotiation ([`crate::CapabilityNegotiation`]),
    /// not by structural [`StageGraph::compile`]. `reason` names the missing
    /// offer or domain; callers should match this variant rather than scanning
    /// the string.
    #[error("stage {stage} has no backend for domain {domain:?}: {reason}")]
    UnsupportedBackend {
        /// Stage that could not be placed.
        stage: StageId,
        /// Domain the requirement asked for.
        domain: ExecutionDomain,
        /// Why no offer was usable.
        reason: String,
    },

    /// A backend advertises the domain but not the required numerical contract.
    ///
    /// `field` is a stable name (`"dtype"`, `"channels"`, `"num_neurons"`,
    /// `"hidden_dim"`, `"max_sequence"`, `"max_batch"`, `"streaming"`,
    /// `"stateful"`, `"reset"`),
    /// not a display sentence. `required` and `backend` are the two sides of
    /// the comparison.
    #[error("stage {stage} requires {field}={required}, backend advertises {backend}")]
    IncompatibleCapability {
        /// Stage whose requirement failed.
        stage: StageId,
        /// Stable field name. Match this, not the Display text.
        field: &'static str,
        /// Value the stage required.
        required: String,
        /// Value the backend advertised (`"unset"` / `"none"` when absent).
        backend: String,
    },

    /// A stage requires an optional feature the selected backend does not list.
    #[error("stage {stage} requires feature '{feature}', which the backend does not advertise")]
    UnsupportedFeature {
        /// Stage whose requirement failed.
        stage: StageId,
        /// Feature name that was absent.
        feature: crate::capabilities::RequiredFeature,
    },

    /// A named fallback matches shape and domain but not the required feature
    /// set, so substituting it would change stage semantics.
    #[error(
        "stage {stage}: backend '{candidate}' is not a semantic substitute for '{rejected}': {reason}"
    )]
    SemanticMismatch {
        /// Stage that would have been substituted.
        stage: StageId,
        /// Preferred backend that was rejected.
        rejected: String,
        /// Fallback that fit the shape but not the features.
        candidate: String,
        /// The feature (or other) mismatch that blocked substitution.
        reason: String,
    },

    /// A stage's [`StageId`] does not equal its position in the stage list
    /// (possible only on a hand-built or deserialized [`StageGraph`] —
    /// [`StageGraph::add_stage`] always assigns sequential IDs).
    #[error("stage at index {position} carries non-sequential id {id}")]
    NonSequentialStageId { position: usize, id: StageId },

    /// A [`crate::PlacementPolicy`] decision set is malformed: it names an
    /// unknown stage, decides a stage twice, leaves a stage undecided, or
    /// overwrites an existing stage attribute. `reason` names the offending
    /// stages in deterministic [`StageId`] order.
    #[error("invalid placement decisions: {reason}")]
    InvalidPlacement {
        /// Why the decision set is not a total assignment over the graph.
        reason: String,
    },
}

// ── Graph builder ───────────────────────────────────────────────────────────

/// Builder for a typed stage graph. Stages are appended in deterministic
/// order; [`compile`](Self::compile) validates and freezes a
/// [`HybridExecutionPlan`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StageGraph {
    stages: Vec<Stage>,
    edges: Vec<Edge>,
    allow_feedback: bool,
}

impl StageGraph {
    /// Empty graph with no feedback opt-in.
    pub fn new() -> Self {
        Self::default()
    }

    /// Opt in (or out) of [`EdgeKind::Feedback`] edges. Default: off.
    pub fn allow_feedback(&mut self, allowed: bool) -> &mut Self {
        self.allow_feedback = allowed;
        self
    }

    /// Append a stage and return its deterministic [`StageId`].
    pub fn add_stage(
        &mut self,
        name: impl Into<String>,
        kind: StageKind,
        input: PortSpec,
        output: PortSpec,
    ) -> StageId {
        let id = StageId(self.stages.len() as u32);
        self.stages.push(Stage {
            id,
            name: name.into(),
            kind,
            domain: ExecutionDomain::Auto,
            input,
            output,
            attrs: BTreeMap::new(),
        });
        id
    }

    /// Pin a stage's execution domain (RM-1805 negotiation hook).
    ///
    /// Returns `false` if `id` is not a stage of this graph; domain legality
    /// itself is checked by [`compile`](Self::compile).
    pub fn set_domain(&mut self, id: StageId, domain: ExecutionDomain) -> bool {
        match self.stages.get_mut(id.index() as usize) {
            Some(stage) if stage.id == id => {
                stage.domain = domain;
                true
            }
            _ => false,
        }
    }

    /// Set a metadata attribute on a stage.
    ///
    /// Returns `false` if `id` is not a stage of this graph.
    pub fn set_attr(
        &mut self,
        id: StageId,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> bool {
        match self.stages.get_mut(id.index() as usize) {
            Some(stage) if stage.id == id => {
                stage.attrs.insert(key.into(), value.into());
                true
            }
            _ => false,
        }
    }

    /// Add a [`EdgeKind::Forward`] edge.
    pub fn connect(&mut self, from: StageId, to: StageId) -> &mut Self {
        self.edges.push(Edge {
            from,
            to,
            kind: EdgeKind::Forward,
        });
        self
    }

    /// Add an [`EdgeKind::Feedback`] edge (requires
    /// [`allow_feedback`](Self::allow_feedback) at compile time).
    pub fn connect_feedback(&mut self, from: StageId, to: StageId) -> &mut Self {
        self.edges.push(Edge {
            from,
            to,
            kind: EdgeKind::Feedback,
        });
        self
    }

    /// Stages in insertion order.
    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }

    /// Edges in insertion order.
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    /// Look up a stage by name.
    pub fn stage_by_name(&self, name: &str) -> Option<&Stage> {
        self.stages.iter().find(|s| s.name == name)
    }

    /// Validate and freeze into a [`HybridExecutionPlan`].
    ///
    /// Checks, in order: non-empty graph, sequential stage IDs, unique names,
    /// known edge endpoints, feedback opt-in, domain legality, per-stage
    /// contract sanity, forward-DAG acyclicity (Kahn's algorithm with
    /// `StageId` ordering — deterministic), full forward reachability (no
    /// disconnected stages), and per-edge port contract unification (shared
    /// symbolic bindings). The product of known extents on each port must
    /// fit in `usize`, both before and after symbolic bindings are resolved.
    /// Each edge's combined known extents must also fit after resolution.
    pub fn compile(&self) -> std::result::Result<HybridExecutionPlan, PlanError> {
        if self.stages.is_empty() {
            return Err(PlanError::Empty);
        }
        check_sequential_ids(&self.stages)?;
        check_unique_names(&self.stages)?;
        self.check_endpoints()?;
        self.check_feedback_permitted()?;
        check_domains(&self.stages)?;
        check_contract_sanity(&self.stages, &BTreeMap::new())?;
        let order = self.forward_topo_order()?;
        self.check_reachability()?;
        let resolved_dims = self.check_edge_contracts()?;
        if !resolved_dims.is_empty() {
            check_contract_sanity(&self.stages, &resolved_dims)?;
        }
        self.check_edge_extents(&resolved_dims)?;

        Ok(HybridExecutionPlan {
            stages: self.stages.clone(),
            edges: self.edges.clone(),
            order,
            allow_feedback: self.allow_feedback,
            resolved_dims,
        })
    }

    fn check_endpoints(&self) -> std::result::Result<(), PlanError> {
        for e in &self.edges {
            for endpoint in [e.from, e.to] {
                if self.stage(endpoint).is_none() {
                    return Err(PlanError::UnknownStage { stage: endpoint });
                }
            }
        }
        Ok(())
    }

    fn stage(&self, id: StageId) -> Option<&Stage> {
        self.stages.get(id.index() as usize).filter(|s| s.id == id)
    }

    fn check_feedback_permitted(&self) -> std::result::Result<(), PlanError> {
        if self.allow_feedback {
            return Ok(());
        }
        if let Some(e) = self.edges.iter().find(|e| e.kind == EdgeKind::Feedback) {
            return Err(PlanError::FeedbackNotPermitted {
                from: e.from,
                to: e.to,
            });
        }
        Ok(())
    }

    /// Kahn's algorithm over forward edges only; ties break by `StageId` so the
    /// resulting order is deterministic.
    fn forward_topo_order(&self) -> std::result::Result<Vec<StageId>, PlanError> {
        let mut in_degree: BTreeMap<StageId, usize> =
            self.stages.iter().map(|s| (s.id, 0)).collect();
        let mut forward_adj: BTreeMap<StageId, Vec<StageId>> = BTreeMap::new();
        for e in self.edges.iter().filter(|e| e.kind == EdgeKind::Forward) {
            *in_degree.entry(e.to).or_insert(0) += 1;
            forward_adj.entry(e.from).or_default().push(e.to);
        }
        // BTreeSet gives deterministic smallest-ID-first extraction.
        let mut ready: BTreeSet<StageId> = in_degree
            .iter()
            .filter(|&(_, &d)| d == 0)
            .map(|(&id, _)| id)
            .collect();
        let mut order = Vec::with_capacity(self.stages.len());
        while let Some(&id) = ready.iter().next() {
            ready.remove(&id);
            order.push(id);
            if let Some(nexts) = forward_adj.get(&id) {
                for &n in nexts {
                    let d = in_degree.get_mut(&n).expect("endpoint checked");
                    *d -= 1;
                    if *d == 0 {
                        ready.insert(n);
                    }
                }
            }
        }
        if order.len() != self.stages.len() {
            let mut stages: Vec<StageId> = in_degree
                .iter()
                .filter(|&(_, &d)| d > 0)
                .map(|(&id, _)| id)
                .collect();
            stages.sort_unstable();
            return Err(PlanError::Cyclic { stages });
        }
        Ok(order)
    }

    /// The graph must be a single weakly-connected component over
    /// *forward* edges: every stage reachable from `s0` treating forward
    /// edges as undirected. Orphan stages, second disconnected chains, and
    /// stages that only appear in feedback edges all fail — a feedback-only
    /// stage has no forward path and cannot belong to the forward flow.
    fn check_reachability(&self) -> std::result::Result<(), PlanError> {
        let mut seen: BTreeSet<StageId> = BTreeSet::from([self.stages[0].id]);
        let mut work: Vec<StageId> = vec![self.stages[0].id];
        while let Some(id) = work.pop() {
            for e in self.edges.iter().filter(|e| e.kind == EdgeKind::Forward) {
                let next = if e.from == id {
                    Some(e.to)
                } else if e.to == id {
                    Some(e.from)
                } else {
                    None
                };
                if let Some(n) = next
                    && seen.insert(n)
                {
                    work.push(n);
                }
            }
        }
        if let Some(&stage) = self
            .stages
            .iter()
            .map(|s| &s.id)
            .find(|id| !seen.contains(id))
        {
            let name = self
                .stage(stage)
                .map(|s| s.name.clone())
                .unwrap_or_default();
            return Err(PlanError::Disconnected { stage, name });
        }
        Ok(())
    }

    fn check_edge_contracts(&self) -> std::result::Result<BTreeMap<String, usize>, PlanError> {
        let mut bindings = DimBindings::default();
        for e in &self.edges {
            let producer = self.stage(e.from).expect("endpoint checked");
            let consumer = self.stage(e.to).expect("endpoint checked");
            PortSpec::compatible_with(&producer.output, &consumer.input, &mut bindings).map_err(
                |reason| PlanError::IncompatibleContract {
                    from: e.from,
                    to: e.to,
                    reason,
                },
            )?;
        }
        Ok(bindings.resolved())
    }

    fn check_edge_extents(
        &self,
        bindings: &BTreeMap<String, usize>,
    ) -> std::result::Result<(), PlanError> {
        for edge in &self.edges {
            let producer = self.stage(edge.from).expect("endpoint checked");
            let consumer = self.stage(edge.to).expect("endpoint checked");
            // Unification already checked rank and agreement on shared axes.
            // A rank wildcard gives an empty zip, leaving the per-port check
            // to cover the constrained side.
            let count = producer
                .output
                .dims
                .iter()
                .zip(&consumer.input.dims)
                .filter_map(|(output, input)| {
                    output.resolve(bindings).or_else(|| input.resolve(bindings))
                })
                .try_fold(1usize, usize::checked_mul);
            if count.is_none() {
                return Err(PlanError::IncompatibleContract {
                    from: edge.from,
                    to: edge.to,
                    reason: format!(
                        "combined output of '{}' and input of '{}' shape product overflows usize",
                        producer.name, consumer.name
                    ),
                });
            }
        }
        Ok(())
    }
}

fn check_sequential_ids(stages: &[Stage]) -> std::result::Result<(), PlanError> {
    for (position, s) in stages.iter().enumerate() {
        if s.id.index() as usize != position {
            return Err(PlanError::NonSequentialStageId { position, id: s.id });
        }
    }
    Ok(())
}

fn check_unique_names(stages: &[Stage]) -> std::result::Result<(), PlanError> {
    let mut seen = BTreeSet::new();
    for s in stages {
        if !seen.insert(&s.name) {
            return Err(PlanError::DuplicateStageName {
                name: s.name.clone(),
            });
        }
    }
    Ok(())
}

fn check_domains(stages: &[Stage]) -> std::result::Result<(), PlanError> {
    for s in stages {
        if s.domain != ExecutionDomain::Auto && !s.kind.allowed_domains().contains(&s.domain) {
            return Err(PlanError::InvalidDomain {
                stage: s.id,
                name: s.name.clone(),
                kind: s.kind,
                domain: s.domain,
            });
        }
    }
    Ok(())
}

fn check_contract_sanity(
    stages: &[Stage],
    bindings: &BTreeMap<String, usize>,
) -> std::result::Result<(), PlanError> {
    for s in stages {
        for (side, port) in [("input", &s.input), ("output", &s.output)] {
            if port.dims.contains(&DimSpec::Fixed(0)) {
                return Err(PlanError::InvalidContract {
                    stage: s.id,
                    name: s.name.clone(),
                    reason: format!("{side} Fixed(0) extent violates the >0 axis rule"),
                });
            }
            // Every unknown axis is positive, so the known product is a
            // lower bound even when the full shape is still dynamic.
            let count = port
                .dims
                .iter()
                .filter_map(|dim| dim.resolve(bindings))
                .try_fold(1usize, usize::checked_mul);
            if count.is_none() {
                return Err(PlanError::InvalidContract {
                    stage: s.id,
                    name: s.name.clone(),
                    reason: format!("{side} shape product overflows usize"),
                });
            }
        }
    }
    Ok(())
}

// ── Compiled plan ───────────────────────────────────────────────────────────

/// Deserialization wire shape for [`HybridExecutionPlan`]. Private: the only
/// way to obtain a plan from serialized data is [`HybridExecutionPlan::from_json`],
/// which revalidates through the full `compile` suite.
#[derive(Debug, Deserialize)]
struct WirePlan {
    stages: Vec<Stage>,
    edges: Vec<Edge>,
    order: Vec<StageId>,
    allow_feedback: bool,
}

/// A validated, frozen stage graph.
///
/// `order` is the deterministic topological order over forward edges
/// (smallest `StageId` first among ready nodes). Feedback edges never appear
/// in `order`; they describe recurrence for the executor, not sequencing.
///
/// Serialize with [`to_json`](Self::to_json) / [`from_json`](Self::from_json);
/// field order and stage ordering are deterministic, so identical plans hash
/// and diff identically.
///
/// `Deserialize` is deliberately **not** derived: `from_json` is the only
/// deserialization entry point, so every deserialized plan is revalidated
/// through the full `compile` suite.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HybridExecutionPlan {
    stages: Vec<Stage>,
    edges: Vec<Edge>,
    order: Vec<StageId>,
    allow_feedback: bool,
    /// Derived by compilation from edge unification; omitted from wire JSON
    /// and recomputed by [`Self::from_json`].
    #[serde(skip)]
    resolved_dims: BTreeMap<String, usize>,
}

impl HybridExecutionPlan {
    /// All stages in insertion (ID) order.
    pub fn stages(&self) -> &[Stage] {
        &self.stages
    }

    /// All edges (forward and feedback) in insertion order.
    pub fn edges(&self) -> &[Edge] {
        &self.edges
    }

    /// Deterministic execution order over forward edges.
    pub fn execution_order(&self) -> &[StageId] {
        &self.order
    }

    /// Whether feedback edges are permitted in this plan.
    pub fn allows_feedback(&self) -> bool {
        self.allow_feedback
    }

    /// Look up a stage by [`StageId`].
    pub fn stage(&self, id: StageId) -> Option<&Stage> {
        self.stages.get(id.index() as usize).filter(|s| s.id == id)
    }

    /// Look up a stage by name.
    pub fn stage_by_name(&self, name: &str) -> Option<&Stage> {
        self.stages.iter().find(|s| s.name == name)
    }

    /// The stage's resolved execution domain (`Auto` is never returned).
    pub fn resolved_domain(&self, id: StageId) -> Option<ExecutionDomain> {
        self.stage(id).map(|s| {
            if s.domain == ExecutionDomain::Auto {
                s.kind.default_domain()
            } else {
                s.domain
            }
        })
    }

    /// Resolve a fixed or compilation-bound symbolic dimension.
    pub(crate) fn resolved_dim(&self, dim: &DimSpec) -> Option<usize> {
        dim.resolve(&self.resolved_dims)
    }

    /// Forward edges into `stage`, in insertion order.
    pub fn forward_inputs(&self, stage: StageId) -> Vec<&Edge> {
        self.edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Forward && e.to == stage)
            .collect()
    }

    /// Feedback edges into `stage`, in insertion order.
    pub fn feedback_inputs(&self, stage: StageId) -> Vec<&Edge> {
        self.edges
            .iter()
            .filter(|e| e.kind == EdgeKind::Feedback && e.to == stage)
            .collect()
    }

    /// Deterministic JSON serialization (pretty-printed).
    pub fn to_json(&self) -> crate::error::Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// Deserialize and re-validate. The serialized stages/edges are rebuilt
    /// into a [`StageGraph`] and recompiled with the full validation suite
    /// (sequential IDs, unique names, endpoints, feedback opt-in, domain
    /// legality, contract sanity, acyclicity, connectivity, edge contracts);
    /// the stored `order` must then equal the recomputed deterministic
    /// forward topological order, which also rejects duplicates, truncated
    /// orders, and precedence violations.
    pub fn from_json(json: &str) -> std::result::Result<Self, PlanError> {
        let plan: WirePlan =
            serde_json::from_str(json).map_err(|e| PlanError::Inconsistent(e.to_string()))?;
        let graph = StageGraph {
            stages: plan.stages.clone(),
            edges: plan.edges.clone(),
            allow_feedback: plan.allow_feedback,
        };
        let revalidated = graph.compile()?;
        if revalidated.order != plan.order {
            return Err(PlanError::Inconsistent(
                "execution order is not the deterministic forward order".into(),
            ));
        }
        Ok(revalidated)
    }

    /// Deterministic multi-line debug rendering (stage order, edges, domains).
    ///
    /// Suitable for plan review diffs: same graph → same text.
    pub fn describe(&self) -> String {
        let mut out = String::from("HybridExecutionPlan {\n");
        for (i, &id) in self.order.iter().enumerate() {
            let s = self.stage(id).expect("order covers stages");
            let domain = self.resolved_domain(id).expect("stage exists");
            out.push_str(&format!(
                "  [{i}] {} '{}' kind={:?} domain={domain:?}\n",
                s.id, s.name, s.kind
            ));
        }
        for e in &self.edges {
            out.push_str(&format!("  edge {:?} {} -> {}\n", e.kind, e.from, e.to));
        }
        out.push('}');
        out
    }

    // ── Compatibility constructors (RM-1804) ────────────────────────────

    /// Plan describing the existing [`crate::HybridNetwork`] forward flow:
    /// `token_ids → Transformer → Adaptation(project/tanh) → SpikingBlock`.
    ///
    /// This is a **description** of the current semantics, not a replacement:
    /// numerical execution still lives in `HybridNetwork::forward`. Stage
    /// contracts come from `topology` (hidden width, sequence window, SNN
    /// input channels, SNN output population). `architecture` is not copied
    /// into the plan. For an injected backend use
    /// `HybridNetwork::execution_plan`, which reads its actual output population.
    ///
    /// # Errors
    ///
    /// [`PlanError::InvalidTopology`] when any topology dimension is `0`,
    /// including a value mutated after [`HybridTopology::new`].
    pub fn from_topology(topology: &HybridTopology) -> std::result::Result<Self, PlanError> {
        Self::from_topology_with_encoding(
            topology,
            crate::PoolResizeTanhAdapter::default().encoding(),
        )
    }

    /// [`from_topology`](Self::from_topology) with an explicit declared
    /// [`SpikeEncoding`] on the adaptation port — the honest description when
    /// the host runs an injected [`crate::DomainAdapter`] rather than the reference
    /// pool→resize→`tanh` path (RM-1811). `encoding` is what the injected
    /// adapter reports via [`crate::DomainAdapter::encoding`].
    ///
    /// # Errors
    ///
    /// [`PlanError::InvalidTopology`] when any topology dimension is `0`.
    pub fn from_topology_with_encoding(
        topology: &HybridTopology,
        encoding: crate::SpikeEncoding,
    ) -> std::result::Result<Self, PlanError> {
        let topology = HybridTopology::new(topology.ann.clone(), topology.snn.clone())?;
        let hidden_dim = topology.ann.hidden_dim;
        let max_seq_len = topology.ann.max_seq_len;
        let input_channels = topology.snn.input_channels;
        let output_population = topology.snn.output_population;

        let mut g = StageGraph::new();
        let ann = g.add_stage(
            "ann.transformer",
            StageKind::Transformer,
            // token_ids: [seq] of u32
            PortSpec {
                dtype: Some(Dtype::U32),
                dims: vec![DimSpec::Symbolic("seq".into())],
                encoding: None,
                decoding: None,
            },
            // hidden states: the Transformer contract accepts two f32
            // layouts — canonical rank-2 [seq, dim] and pre-pooled rank-1
            // [dim] — so the port keeps rank unconstrained and records the
            // accepted layouts in attrs instead of asserting [seq, dim].
            PortSpec::f32(vec![]),
        );
        g.set_attr(ann, "role", "transformer.hidden_states");
        g.set_attr(ann, "accepted_layouts", "[dim] | [seq, dim]");
        g.set_attr(ann, "last_axis", hidden_dim.to_string());
        g.set_attr(ann, "max_sequence", max_seq_len.to_string());

        let adapt = g.add_stage(
            "adapt.project_stimuli",
            StageKind::Adaptation,
            // mirrors the transformer's accepted hidden-state layouts
            PortSpec::f32(vec![]),
            // bounded stimuli in [-1, 1] via the declared adapter encoding
            PortSpec::f32_exact(&[input_channels]).with_encoding(encoding),
        );
        g.set_attr(adapt, "role", "domain_adapter.encode_stimuli");
        g.set_attr(adapt, "hidden_dim", hidden_dim.to_string());
        g.set_attr(adapt, "output_bounds", "[-1,1]");

        let snn = g.add_stage(
            "snn.step",
            StageKind::SpikingBlock,
            PortSpec::f32_exact(&[input_channels]),
            // fired neuron indices: Vec<usize> — pointer-width dependent, so
            // no concrete dtype is claimed.
            PortSpec::any(),
        );
        g.set_attr(snn, "role", "spiking_network.step");
        g.set_attr(snn, "output_contract", "fired_neurons: Vec<usize>");
        g.set_attr(snn, "num_neurons", output_population.to_string());
        g.set_attr(snn, "fired_id_domain", "0..num_neurons");
        // step also consumes caller-supplied NeuroModulators alongside the
        // stimulus tensor (see HybridNetwork::forward signature).
        g.set_attr(snn, "aux_inputs", "NeuroModulators");

        g.connect(ann, adapt);
        g.connect(adapt, snn);
        g.compile()
    }

    /// Plan describing the existing [`crate::HybridNetwork`] forward flow,
    /// derived from the four dimensions [`from_topology`](Self::from_topology)
    /// reads.
    ///
    /// This is a **description** of the current semantics, not a replacement:
    /// numerical execution still lives in `HybridNetwork::forward`. For an
    /// injected backend use `HybridNetwork::execution_plan`, which reads its
    /// actual output population.
    ///
    /// # Errors
    ///
    /// [`PlanError::InvalidParameters`] if `transformer.dim`,
    /// `transformer.max_seq_len`, `snn_input_channels`, or `snn_lif_neurons` is `0` (note
    /// [`crate::HybridNetwork::new`] permits such configs without validation).
    pub fn from_hybrid_config(config: &HybridConfig) -> std::result::Result<Self, PlanError> {
        Self::from_hybrid_config_with_encoding(
            config,
            crate::PoolResizeTanhAdapter::default().encoding(),
        )
    }

    /// [`from_hybrid_config`](Self::from_hybrid_config) with an explicit declared
    /// [`SpikeEncoding`] on the adaptation port — see
    /// [`from_topology_with_encoding`](Self::from_topology_with_encoding).
    ///
    /// # Errors
    ///
    /// Same validation failures as [`from_hybrid_config`](Self::from_hybrid_config).
    pub fn from_hybrid_config_with_encoding(
        config: &HybridConfig,
        encoding: crate::SpikeEncoding,
    ) -> std::result::Result<Self, PlanError> {
        if config.transformer.dim == 0
            || config.transformer.max_seq_len == 0
            || config.snn_input_channels == 0
            || config.snn_lif_neurons == 0
        {
            return Err(PlanError::InvalidParameters(format!(
                "transformer.dim ({}), transformer.max_seq_len ({}), \
                 snn_input_channels ({}), and snn_lif_neurons ({}) must be > 0",
                config.transformer.dim,
                config.transformer.max_seq_len,
                config.snn_input_channels,
                config.snn_lif_neurons
            )));
        }
        let topology = HybridTopology::new(
            AnnTopology::new(config.transformer.dim, config.transformer.max_seq_len, None)?,
            SnnTopology::new(config.snn_input_channels, config.snn_lif_neurons)?,
        )?;
        Self::from_topology_with_encoding(&topology, encoding)
    }

    /// Reverse-path plan from neutral topology.
    ///
    /// `output_population` is the neuron population. `embed_dim` is the router
    /// embedding width and is independent of [`AnnTopology::hidden_dim`]: a
    /// router may project into a width other than the ANN hidden size.
    /// [`ReverseHybridPath::new`](crate::ReverseHybridPath::new) takes the same
    /// independent width. SNN input channels, ANN hidden width, and the
    /// architecture label are not copied into the projection ports. Delegates
    /// to [`from_reverse_path`](Self::from_reverse_path).
    ///
    /// # Errors
    ///
    /// [`PlanError::InvalidTopology`] when any topology dimension is `0`.
    /// [`PlanError::InvalidParameters`] when `embed_dim` is `0`.
    pub fn from_reverse_topology(
        topology: &HybridTopology,
        mode: ProjectionMode,
        embed_dim: usize,
    ) -> std::result::Result<Self, PlanError> {
        let topology = HybridTopology::new(topology.ann.clone(), topology.snn.clone())?;
        Self::from_reverse_path(mode, topology.snn.output_population, embed_dim)
    }

    /// Plan describing the existing [`crate::ReverseHybridPath`] flow:
    /// `SpikeActivity → Adaptation(project) → MoeRouter`.
    ///
    /// The pipeline ends at the router: `forward_activity` returns the
    /// `ExpertRouteOutput` directly without running experts or a readout, so
    /// the router's output port is the composite contract, not a plain
    /// float vector.
    ///
    /// Represents the reverse direction as an ordinary stage pipeline instead
    /// of a second unrelated host abstraction; `mode` is recorded as stage
    /// metadata.
    ///
    /// # Errors
    ///
    /// [`PlanError::InvalidParameters`] if `n_neurons` or `embed_dim` is `0`.
    pub fn from_reverse_path(
        mode: ProjectionMode,
        n_neurons: usize,
        embed_dim: usize,
    ) -> std::result::Result<Self, PlanError> {
        Self::from_reverse_path_with_decoding(
            mode,
            n_neurons,
            embed_dim,
            crate::PoolResizeTanhAdapter::new(mode).decoding(),
        )
    }

    /// [`from_reverse_path`](Self::from_reverse_path) with an explicit declared
    /// [`SpikeDecoding`] on the adaptation port — the honest description when
    /// the host runs an injected [`crate::DomainAdapter`] rather than the reference
    /// `ProjectionMode` path (RM-1811).
    ///
    /// `mode` is still recorded as stage metadata (it is the host's declared
    /// projection mode); `decoding` is what the injected adapter reports via
    /// [`crate::DomainAdapter::decoding`].
    ///
    /// # Errors
    ///
    /// [`PlanError::InvalidParameters`] if `n_neurons` or `embed_dim` is `0`.
    pub fn from_reverse_path_with_decoding(
        mode: ProjectionMode,
        n_neurons: usize,
        embed_dim: usize,
        decoding: crate::SpikeDecoding,
    ) -> std::result::Result<Self, PlanError> {
        if n_neurons == 0 || embed_dim == 0 {
            return Err(PlanError::InvalidParameters(format!(
                "n_neurons ({n_neurons}) and embed_dim ({embed_dim}) must be > 0"
            )));
        }
        let mut g = StageGraph::new();
        let activity = g.add_stage(
            "snn.activity",
            StageKind::SpikingBlock,
            PortSpec::any(),
            // SpikeActivity is a composite (sparse spike_train of fired
            // indices + potentials + iz_potentials), not a dense tensor —
            // keep the port unconstrained and record the real contract in
            // attrs rather than asserting a fictitious f32[t, n] shape.
            PortSpec::any(),
        );
        g.set_attr(activity, "role", "SpikeActivity");
        g.set_attr(
            activity,
            "contract",
            "SpikeActivity{spike_train, potentials, iz_potentials}",
        );
        g.set_attr(activity, "n_neurons", n_neurons.to_string());

        let project = g.add_stage(
            "adapt.project_activity",
            StageKind::Adaptation,
            // consumes the composite SpikeActivity (see snn.activity)
            PortSpec::any(),
            PortSpec::f32_exact(&[embed_dim]).with_decoding(decoding),
        );
        g.set_attr(project, "projection_mode", format!("{mode:?}"));
        g.set_attr(project, "role", "domain_adapter.decode_activity");
        g.set_attr(project, "num_neurons", n_neurons.to_string());

        let router = g.add_stage(
            "moe.router",
            StageKind::MoeRouter,
            PortSpec::f32_exact(&[embed_dim]),
            // ExpertRouteOutput is a composite (weights + selected indices +
            // optional entropy), not a dense tensor — same composite-port
            // convention as snn.activity.
            PortSpec::any(),
        );
        g.set_attr(router, "role", "expert_router.route");
        g.set_attr(
            router,
            "contract",
            "ExpertRouteOutput{weights, selected_experts, routing_entropy}",
        );

        g.connect(activity, project);
        g.connect(project, router);
        g.compile()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoding::SpikeEncodingKind;

    fn linear_graph() -> StageGraph {
        let mut g = StageGraph::new();
        let a = g.add_stage(
            "embed",
            StageKind::Embedding,
            PortSpec::any(),
            PortSpec::f32(vec![DimSpec::Fixed(8)]),
        );
        let b = g.add_stage(
            "snn",
            StageKind::SpikingBlock,
            PortSpec::f32(vec![DimSpec::Fixed(8)]),
            PortSpec::any(),
        );
        g.connect(a, b);
        g
    }

    #[test]
    fn forward_plan_order_is_deterministic() {
        let mut g = linear_graph();
        let c = g.add_stage(
            "readout",
            StageKind::Readout,
            PortSpec::any(),
            PortSpec::any(),
        );
        g.connect(StageId(1), c);
        let plan = g.compile().unwrap();
        assert_eq!(
            plan.execution_order(),
            &[StageId(0), StageId(1), StageId(2)]
        );
    }

    #[test]
    fn parallel_branches_order_by_stage_id() {
        let mut g = StageGraph::new();
        let src = g.add_stage(
            "src",
            StageKind::Embedding,
            PortSpec::any(),
            PortSpec::any(),
        );
        // Add b2 first so it gets the lower ID; both branch off src.
        let b1 = g.add_stage("b1", StageKind::Attention, PortSpec::any(), PortSpec::any());
        let b2 = g.add_stage("b2", StageKind::DenseMlp, PortSpec::any(), PortSpec::any());
        let sink = g.add_stage("sink", StageKind::Readout, PortSpec::any(), PortSpec::any());
        g.connect(src, b2);
        g.connect(src, b1);
        g.connect(b1, sink);
        g.connect(b2, sink);
        let plan = g.compile().unwrap();
        assert_eq!(
            plan.execution_order(),
            &[src, b1, b2, sink],
            "ready set must pop lowest StageId first"
        );
    }

    #[test]
    fn compat_plan_represents_ann_to_snn() {
        let plan = HybridExecutionPlan::from_hybrid_config(&HybridConfig::tiny()).unwrap();
        assert_eq!(plan.stages().len(), 3);
        assert_eq!(
            plan.execution_order(),
            &[StageId(0), StageId(1), StageId(2)]
        );
        assert_eq!(plan.resolved_domain(StageId(0)), Some(ExecutionDomain::Ann));
        assert_eq!(plan.resolved_domain(StageId(2)), Some(ExecutionDomain::Snn));
        assert!(plan.describe().contains("adapt.project_stimuli"));
    }

    #[test]
    fn compat_plan_represents_reverse_flow() {
        let plan = HybridExecutionPlan::from_reverse_path(ProjectionMode::RateSum, 32, 64).unwrap();
        // Ends at the router — forward_activity returns ExpertRouteOutput
        // directly, with no readout stage.
        assert_eq!(plan.stages().len(), 3);
        let project = plan.stage_by_name("adapt.project_activity").unwrap();
        assert_eq!(project.attrs.get("projection_mode").unwrap(), "RateSum");
        assert_eq!(plan.resolved_domain(StageId(2)), Some(ExecutionDomain::Moe));
    }

    #[test]
    fn rejects_empty_graph() {
        assert_eq!(StageGraph::new().compile().unwrap_err(), PlanError::Empty);
    }

    #[test]
    fn rejects_duplicate_names() {
        let mut g = linear_graph();
        g.add_stage(
            "embed",
            StageKind::Attention,
            PortSpec::any(),
            PortSpec::any(),
        );
        assert_eq!(
            g.compile().unwrap_err(),
            PlanError::DuplicateStageName {
                name: "embed".into()
            }
        );
    }

    #[test]
    fn rejects_disconnected_stage() {
        let mut g = linear_graph();
        g.add_stage(
            "orphan",
            StageKind::DenseMlp,
            PortSpec::any(),
            PortSpec::any(),
        );
        match g.compile().unwrap_err() {
            PlanError::Disconnected { stage, name } => {
                assert_eq!(stage, StageId(2));
                assert_eq!(name, "orphan");
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn rejects_forward_cycle() {
        let mut g = StageGraph::new();
        let a = g.add_stage("a", StageKind::DenseMlp, PortSpec::any(), PortSpec::any());
        let b = g.add_stage("b", StageKind::DenseMlp, PortSpec::any(), PortSpec::any());
        g.connect(a, b);
        g.connect(b, a);
        assert_eq!(
            g.compile().unwrap_err(),
            PlanError::Cyclic { stages: vec![a, b] }
        );
    }

    #[test]
    fn feedback_requires_opt_in() {
        let mut g = StageGraph::new();
        let a = g.add_stage(
            "ann",
            StageKind::Transformer,
            PortSpec::any(),
            PortSpec::any(),
        );
        let b = g.add_stage(
            "snn",
            StageKind::SpikingBlock,
            PortSpec::any(),
            PortSpec::any(),
        );
        g.connect(a, b);
        g.connect_feedback(b, a);
        match g.compile().unwrap_err() {
            PlanError::FeedbackNotPermitted { from, to } => {
                assert_eq!((from, to), (b, a));
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn feedback_edge_allowed_when_opted_in() {
        let mut g = StageGraph::new();
        let a = g.add_stage(
            "ann",
            StageKind::Transformer,
            PortSpec::any(),
            PortSpec::any(),
        );
        let b = g.add_stage(
            "snn",
            StageKind::SpikingBlock,
            PortSpec::any(),
            PortSpec::any(),
        );
        g.allow_feedback(true);
        g.connect(a, b);
        g.connect_feedback(b, a);
        let plan = g.compile().unwrap();
        // Feedback does not break the forward DAG.
        assert_eq!(plan.execution_order(), &[a, b]);
        assert_eq!(plan.feedback_inputs(a).len(), 1);
        assert!(plan.allows_feedback());
    }

    #[test]
    fn feedback_only_stage_is_not_forward_connected() {
        // A stage reachable only through feedback edges has no forward path;
        // it must not validate as part of the forward flow.
        let mut g = StageGraph::new();
        let a = g.add_stage(
            "ann",
            StageKind::Transformer,
            PortSpec::any(),
            PortSpec::any(),
        );
        let b = g.add_stage(
            "snn",
            StageKind::SpikingBlock,
            PortSpec::any(),
            PortSpec::any(),
        );
        g.allow_feedback(true);
        g.connect_feedback(b, a);
        assert!(matches!(
            g.compile().unwrap_err(),
            PlanError::Disconnected { stage, .. } if stage == b
        ));
    }

    #[test]
    fn rejects_incompatible_contract() {
        let mut g = StageGraph::new();
        let a = g.add_stage(
            "a",
            StageKind::DenseMlp,
            PortSpec::any(),
            PortSpec::f32_exact(&[16]),
        );
        let b = g.add_stage(
            "b",
            StageKind::SpikingBlock,
            PortSpec::f32_exact(&[8]),
            PortSpec::any(),
        );
        g.connect(a, b);
        match g.compile().unwrap_err() {
            PlanError::IncompatibleContract { from, to, reason } => {
                assert_eq!((from, to), (a, b));
                assert!(reason.contains("16"), "{reason}");
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn symbolic_dims_unify_across_edges() {
        let mut g = StageGraph::new();
        let a = g.add_stage(
            "a",
            StageKind::Embedding,
            PortSpec::any(),
            PortSpec::f32(vec![DimSpec::Symbolic("w".into())]),
        );
        let b = g.add_stage(
            "b",
            StageKind::DenseMlp,
            PortSpec::f32(vec![DimSpec::Fixed(4)]),
            PortSpec::f32(vec![DimSpec::Symbolic("w".into())]),
        );
        let c = g.add_stage(
            "c",
            StageKind::Readout,
            PortSpec::f32(vec![DimSpec::Fixed(4)]),
            PortSpec::any(),
        );
        g.connect(a, b);
        g.connect(b, c);
        g.compile().unwrap();

        // Conflicting binding of the same symbol fails.
        let mut g2 = StageGraph::new();
        let a2 = g2.add_stage(
            "a",
            StageKind::Embedding,
            PortSpec::any(),
            PortSpec::f32(vec![DimSpec::Fixed(4)]),
        );
        let b2 = g2.add_stage(
            "b",
            StageKind::DenseMlp,
            PortSpec::f32(vec![DimSpec::Symbolic("w".into())]),
            PortSpec::f32(vec![DimSpec::Fixed(9)]),
        );
        let c2 = g2.add_stage(
            "c",
            StageKind::Readout,
            PortSpec::f32(vec![DimSpec::Symbolic("w".into())]),
            PortSpec::any(),
        );
        g2.connect(a2, b2);
        g2.connect(b2, c2);
        assert!(matches!(
            g2.compile().unwrap_err(),
            PlanError::IncompatibleContract { .. }
        ));
    }

    #[test]
    fn rejects_invalid_domain_assignment() {
        let mut g = linear_graph();
        assert!(g.set_domain(StageId(1), ExecutionDomain::Ann));
        match g.compile().unwrap_err() {
            PlanError::InvalidDomain { stage, domain, .. } => {
                assert_eq!(stage, StageId(1));
                assert_eq!(domain, ExecutionDomain::Ann);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn domain_hook_allows_permitted_override() {
        let mut g = linear_graph();
        // Adaptation may run in Adapter or Ann; an explicit Ann pin is legal.
        let adapt = g.add_stage(
            "adapt",
            StageKind::Adaptation,
            PortSpec::any(),
            PortSpec::any(),
        );
        g.connect(StageId(1), adapt);
        assert!(g.set_domain(adapt, ExecutionDomain::Ann));
        let plan = g.compile().unwrap();
        assert_eq!(plan.resolved_domain(adapt), Some(ExecutionDomain::Ann));
    }

    #[test]
    fn set_domain_rejects_unknown_id() {
        let mut g = linear_graph();
        assert!(!g.set_domain(StageId(99), ExecutionDomain::Snn));
    }

    #[test]
    fn rejects_zero_fixed_extent() {
        let mut g = StageGraph::new();
        g.add_stage(
            "bad",
            StageKind::DenseMlp,
            PortSpec::any(),
            PortSpec::f32(vec![DimSpec::Fixed(0)]),
        );
        assert!(matches!(
            g.compile().unwrap_err(),
            PlanError::InvalidContract { .. }
        ));
    }

    fn assert_extent_overflow(err: PlanError, id: StageId, port: &str) {
        let PlanError::InvalidContract {
            stage,
            name,
            reason,
        } = err
        else {
            panic!("expected an invalid port contract, got {err:?}");
        };
        assert_eq!(stage, id);
        assert_eq!(name, "matrix");
        assert!(
            reason.contains(port) && reason.contains("overflow"),
            "{reason}"
        );
    }

    #[test]
    fn rejects_fixed_product_overflow_on_compile_and_import() {
        let mut g = StageGraph::new();
        let id = g.add_stage(
            "matrix",
            StageKind::DenseMlp,
            PortSpec::f32_exact(&[usize::MAX, 1]),
            PortSpec::any(),
        );
        let mut plan = g.compile().unwrap();
        let bad = PortSpec::f32_exact(&[usize::MAX, 2]);
        g.stages[0].input = bad.clone();
        plan.stages[0].input = bad;
        assert_extent_overflow(g.compile().unwrap_err(), id, "input");
        assert_extent_overflow(
            HybridExecutionPlan::from_json(&plan.to_json().unwrap()).unwrap_err(),
            id,
            "input",
        );
    }

    #[test]
    fn rechecks_product_after_two_independent_symbol_bindings() {
        use DimSpec::Symbolic;
        let mut g = StageGraph::new();
        let a = g.add_stage(
            "rows",
            StageKind::Embedding,
            PortSpec::any(),
            PortSpec::f32_exact(&[usize::MAX]),
        );
        let b = g.add_stage(
            "axes",
            StageKind::DenseMlp,
            PortSpec::f32(vec![Symbolic("rows".into())]),
            PortSpec::f32(vec![Symbolic("cols".into())]),
        );
        // Neither edge has an overflowing port. Only the terminal output
        // combines both bindings, and it has no outgoing edge of its own.
        let c = g.add_stage(
            "matrix",
            StageKind::Readout,
            PortSpec::f32_exact(&[1]),
            PortSpec::f32(vec![Symbolic("rows".into()), Symbolic("cols".into())]),
        );
        g.connect(a, b);
        g.connect(b, c);
        let mut plan = g.compile().unwrap();
        let json = plan.to_json().unwrap();
        let restored = HybridExecutionPlan::from_json(&json).unwrap();
        assert_eq!(restored, plan);
        assert_eq!(restored.to_json().unwrap(), json);

        g.stages[2].input = PortSpec::f32_exact(&[2]);
        plan.stages[2].input = PortSpec::f32_exact(&[2]);
        assert_extent_overflow(g.compile().unwrap_err(), c, "output");
        assert_extent_overflow(
            HybridExecutionPlan::from_json(&plan.to_json().unwrap()).unwrap_err(),
            c,
            "output",
        );
    }

    #[test]
    fn rejects_overflow_from_complementary_edge_extents() {
        use DimSpec::{Any, Fixed, Symbolic};

        for reverse_order in [false, true] {
            let mut g = StageGraph::new();
            let a = g.add_stage(
                "a",
                StageKind::Embedding,
                PortSpec::any(),
                PortSpec::f32_exact(&[usize::MAX]),
            );
            let b = g.add_stage(
                "b",
                StageKind::DenseMlp,
                PortSpec::f32(vec![Symbolic("rows".into())]),
                PortSpec::f32(vec![Symbolic("rows".into()), Any]),
            );
            let c = g.add_stage(
                "c",
                StageKind::Readout,
                PortSpec::f32(vec![Any, Fixed(1)]),
                PortSpec::any(),
            );
            if reverse_order {
                g.connect(b, c);
                g.connect(a, b);
            } else {
                g.connect(a, b);
                g.connect(b, c);
            }
            let mut plan = g.compile().unwrap();
            let json = plan.to_json().unwrap();
            let restored = HybridExecutionPlan::from_json(&json).unwrap();
            assert_eq!(restored, plan);
            assert_eq!(restored.to_json().unwrap(), json);

            g.stages[2].input.dims[1] = Fixed(2);
            plan.stages[2].input.dims[1] = Fixed(2);
            let compiled = g.compile();
            let imported = HybridExecutionPlan::from_json(&plan.to_json().unwrap());
            assert!(
                compiled.is_err() && imported.is_err(),
                "expected both paths to reject overflow, got compile={compiled:?}, import={imported:?}",
            );
            for err in [compiled.unwrap_err(), imported.unwrap_err()] {
                let PlanError::IncompatibleContract { from, to, reason } = err else {
                    panic!("expected an incompatible edge, got {err:?}");
                };
                assert_eq!((from, to), (b, c));
                assert!(
                    reason.contains("output") && reason.contains("input"),
                    "{reason}"
                );
                assert!(reason.contains("overflows usize"), "{reason}");
            }
        }
    }

    #[test]
    fn dynamic_axes_preserve_valid_shapes_but_cannot_hide_overflow() {
        use DimSpec::{Any, Fixed, Symbolic};
        let mut g = StageGraph::new();
        let id = g.add_stage(
            "matrix",
            StageKind::DenseMlp,
            PortSpec::any(),
            PortSpec::f32(vec![Any, Fixed(usize::MAX), Symbolic("free".into())]),
        );
        let plan = g.compile().unwrap();
        assert_eq!(
            HybridExecutionPlan::from_json(&plan.to_json().unwrap()).unwrap(),
            plan
        );
        g.stages[0].output.dims.push(Fixed(2));
        assert_extent_overflow(g.compile().unwrap_err(), id, "output");
    }

    #[test]
    fn json_round_trip_is_deterministic() {
        let plan = HybridExecutionPlan::from_hybrid_config(&HybridConfig::tiny()).unwrap();
        let j1 = plan.to_json().unwrap();
        let back = HybridExecutionPlan::from_json(&j1).unwrap();
        assert_eq!(back, plan);
        let j2 = back.to_json().unwrap();
        assert_eq!(j1, j2, "serialization must be deterministic");
    }

    #[test]
    fn from_json_rejects_inconsistent_order() {
        let mut plan = HybridExecutionPlan::from_hybrid_config(&HybridConfig::tiny()).unwrap();
        plan.order.pop();
        let json = serde_json::to_string(&plan).unwrap();
        assert!(matches!(
            HybridExecutionPlan::from_json(&json).unwrap_err(),
            PlanError::Inconsistent(_)
        ));
    }

    #[test]
    fn from_hybrid_config_rejects_zero_dims() {
        let mut cfg = HybridConfig::tiny();
        cfg.snn_input_channels = 0;
        assert!(matches!(
            HybridExecutionPlan::from_hybrid_config(&cfg).unwrap_err(),
            PlanError::InvalidParameters(_)
        ));
        let mut cfg = HybridConfig::tiny();
        cfg.transformer.dim = 0;
        assert!(matches!(
            HybridExecutionPlan::from_hybrid_config(&cfg).unwrap_err(),
            PlanError::InvalidParameters(_)
        ));
        let mut cfg = HybridConfig::tiny();
        cfg.transformer.max_seq_len = 0;
        assert!(matches!(
            HybridExecutionPlan::from_hybrid_config(&cfg).unwrap_err(),
            PlanError::InvalidParameters(_)
        ));
        assert!(matches!(
            HybridExecutionPlan::from_reverse_path(ProjectionMode::RateSum, 0, 16).unwrap_err(),
            PlanError::InvalidParameters(_)
        ));
    }

    #[test]
    fn symbolic_symbolic_unification_is_order_independent() {
        // Edge a→b merges symbols "x" and "y"; the later "y"→fixed edge must
        // bind the merged class so the result matches the reverse graph where
        // the fixed edge is visited first.
        let mk = |first: char| {
            let mut g = StageGraph::new();
            let a = g.add_stage(
                "a",
                StageKind::Embedding,
                PortSpec::any(),
                PortSpec::f32(vec![DimSpec::Symbolic(
                    if first == 'x' { "x" } else { "w" }.into(),
                )]),
            );
            let b = g.add_stage(
                "b",
                StageKind::DenseMlp,
                PortSpec::f32(vec![DimSpec::Symbolic(
                    if first == 'x' { "y" } else { "z" }.into(),
                )]),
                PortSpec::f32(vec![DimSpec::Symbolic(
                    if first == 'x' { "y" } else { "z" }.into(),
                )]),
            );
            let c = g.add_stage(
                "c",
                StageKind::Readout,
                PortSpec::f32(vec![DimSpec::Fixed(7)]),
                PortSpec::any(),
            );
            g.connect(a, b);
            g.connect(b, c);
            g
        };
        assert!(mk('x').compile().is_ok());
        assert!(mk('w').compile().is_ok());

        // Conflicting fixed extents through a merged symbolic class fail
        // regardless of merge order.
        for lo in [4usize, 9] {
            let hi = if lo == 4 { 9 } else { 4 };
            let mut g = StageGraph::new();
            let a = g.add_stage(
                "a",
                StageKind::Embedding,
                PortSpec::any(),
                PortSpec::f32(vec![DimSpec::Symbolic("x".into())]),
            );
            let b = g.add_stage(
                "b",
                StageKind::DenseMlp,
                PortSpec::f32(vec![DimSpec::Symbolic("y".into())]),
                PortSpec::f32(vec![DimSpec::Fixed(hi)]),
            );
            let c = g.add_stage(
                "c",
                StageKind::Readout,
                PortSpec::f32(vec![DimSpec::Fixed(lo)]),
                PortSpec::any(),
            );
            g.connect(a, b); // x ~ y
            g.connect(b, c); // class {x,y} = hi, c wants lo
            assert!(matches!(
                g.compile().unwrap_err(),
                PlanError::IncompatibleContract { .. }
            ));
        }
    }

    #[test]
    fn compile_rejects_non_sequential_stage_ids() {
        let plan = HybridExecutionPlan::from_hybrid_config(&HybridConfig::tiny()).unwrap();
        let mut graph = StageGraph {
            stages: plan.stages.clone(),
            edges: plan.edges.clone(),
            allow_feedback: plan.allow_feedback,
        };
        graph.stages[1].id = StageId(7);
        assert!(matches!(
            graph.compile().unwrap_err(),
            PlanError::NonSequentialStageId { position: 1, .. }
        ));
    }

    #[test]
    fn compat_plan_accepts_rank_one_hidden_state_contract() {
        let plan = HybridExecutionPlan::from_hybrid_config(&HybridConfig::tiny()).unwrap();
        // The transformer output port must not over-assert [seq, dim]: rank
        // stays unconstrained and the accepted layouts are metadata.
        let ann = plan.stage(StageId(0)).unwrap();
        assert_eq!(ann.output.dims.len(), 0);
        assert_eq!(
            ann.attrs.get("accepted_layouts").map(String::as_str),
            Some("[dim] | [seq, dim]")
        );
    }

    #[test]
    fn reverse_plan_models_spike_activity_composite() {
        let plan = HybridExecutionPlan::from_reverse_path(ProjectionMode::RateSum, 8, 16).unwrap();
        let activity = plan.stage(StageId(0)).unwrap();
        // SpikeActivity is a composite struct, not a dense tensor: the port
        // must not assert a fictitious f32[t, n] shape.
        assert_eq!(activity.output, PortSpec::any());
        assert_eq!(
            activity.attrs.get("contract").map(String::as_str),
            Some("SpikeActivity{spike_train, potentials, iz_potentials}")
        );
    }

    #[test]
    fn from_json_rejects_non_topological_order() {
        let mut plan = HybridExecutionPlan::from_hybrid_config(&HybridConfig::tiny()).unwrap();
        plan.order.reverse();
        let json = serde_json::to_string(&plan).unwrap();
        assert!(matches!(
            HybridExecutionPlan::from_json(&json).unwrap_err(),
            PlanError::Inconsistent(_)
        ));
    }

    #[test]
    fn from_json_rejects_duplicate_order_ids() {
        let mut plan = HybridExecutionPlan::from_hybrid_config(&HybridConfig::tiny()).unwrap();
        // Duplicate s0, drop s2 — same length, same set membership, but not a
        // valid execution sequence.
        plan.order[2] = StageId(0);
        let json = serde_json::to_string(&plan).unwrap();
        assert!(matches!(
            HybridExecutionPlan::from_json(&json).unwrap_err(),
            PlanError::Inconsistent(_)
        ));
    }

    #[test]
    fn describe_is_deterministic() {
        let plan = HybridExecutionPlan::from_reverse_path(ProjectionMode::RateSum, 8, 16).unwrap();
        let a = plan.describe();
        let plan2 = HybridExecutionPlan::from_reverse_path(ProjectionMode::RateSum, 8, 16).unwrap();
        assert_eq!(a, plan2.describe());
        assert!(a.contains("edge Forward s0 -> s1"));
    }

    // ── Spike encoding/decoding port contracts (issue #61) ──────────────────

    fn spike_graph(producer: PortSpec, consumer: PortSpec) -> StageGraph {
        let mut g = StageGraph::new();
        let src = g.add_stage("src", StageKind::Adaptation, PortSpec::any(), producer);
        let snn = g.add_stage("snn", StageKind::SpikingBlock, consumer, PortSpec::any());
        g.connect(src, snn);
        g
    }

    #[test]
    fn undeclared_producer_encoding_is_a_plan_error() {
        // The SNN input port declares how stimuli reach it; the adaptation
        // stage stays silent about encoding — "no declared encoding".
        let g = spike_graph(
            PortSpec::f32_exact(&[4]),
            PortSpec::f32_exact(&[4]).with_encoding(SpikeEncoding::default()),
        );
        let err = g.compile().unwrap_err();
        assert!(
            matches!(err, PlanError::IncompatibleContract { .. }),
            "{err:?}"
        );
        let reason = err.to_string();
        assert!(
            reason.contains("no declared encoding") || reason.contains("declares none"),
            "{reason}"
        );
    }

    #[test]
    fn matching_declarations_compile_and_mismatches_do_not() {
        // Matching declarations on both ends compile.
        let g = spike_graph(
            PortSpec::f32_exact(&[4]).with_encoding(SpikeEncoding::new(
                SpikeEncodingKind::Rate,
                1,
                None,
            )),
            PortSpec::f32_exact(&[4]).with_encoding(SpikeEncoding::default()),
        );
        assert!(g.compile().is_ok());

        // Kind mismatch is a plan error.
        let g = spike_graph(
            PortSpec::f32_exact(&[4]).with_encoding(SpikeEncoding::new(
                SpikeEncodingKind::Latency,
                1,
                None,
            )),
            PortSpec::f32_exact(&[4]).with_encoding(SpikeEncoding::default()),
        );
        assert!(matches!(
            g.compile().unwrap_err(),
            PlanError::IncompatibleContract { .. }
        ));

        // Timestep mismatch is a plan error.
        let g = spike_graph(
            PortSpec::f32_exact(&[4]).with_encoding(SpikeEncoding::new(
                SpikeEncodingKind::Rate,
                2,
                None,
            )),
            PortSpec::f32_exact(&[4]).with_encoding(SpikeEncoding::default()),
        );
        assert!(matches!(
            g.compile().unwrap_err(),
            PlanError::IncompatibleContract { .. }
        ));

        // Range mismatch is NOT an error: the projector already bounds
        // stimuli; range differences belong to negotiation reporting.
        let g = spike_graph(
            PortSpec::f32_exact(&[4]).with_encoding(SpikeEncoding::new(
                SpikeEncodingKind::Rate,
                1,
                Some((0.0, 1.0)),
            )),
            PortSpec::f32_exact(&[4]).with_encoding(SpikeEncoding::new(
                SpikeEncodingKind::Rate,
                1,
                Some((-1.0, 1.0)),
            )),
        );
        assert!(g.compile().is_ok());
    }

    #[test]
    fn undeclared_producer_decoding_is_a_plan_error() {
        // SNN output → readout stage: the consumer declares the decoding, the
        // producer stays silent.
        let mut g = StageGraph::new();
        let snn = g.add_stage(
            "snn",
            StageKind::SpikingBlock,
            PortSpec::any(),
            PortSpec::f32_exact(&[4]),
        );
        let read = g.add_stage(
            "read",
            StageKind::Readout,
            PortSpec::f32_exact(&[4]).with_decoding(SpikeDecoding::default()),
            PortSpec::any(),
        );
        g.connect(snn, read);
        let err = g.compile().unwrap_err();
        assert!(
            matches!(err, PlanError::IncompatibleContract { .. }),
            "{err:?}"
        );

        // Declared on both ends with the same scheme and window: compiles.
        let mut g = StageGraph::new();
        let snn = g.add_stage(
            "snn",
            StageKind::SpikingBlock,
            PortSpec::any(),
            PortSpec::f32_exact(&[4]).with_decoding(SpikeDecoding::default()),
        );
        let read = g.add_stage(
            "read",
            StageKind::Readout,
            PortSpec::f32_exact(&[4]).with_decoding(SpikeDecoding::default()),
            PortSpec::any(),
        );
        g.connect(snn, read);
        assert!(g.compile().is_ok());
    }

    #[test]
    fn port_spec_spike_fields_default_for_legacy_plans() {
        // Plans serialized before the encoding/decoding fields existed
        // deserialize with them absent.
        let json = r#"{
            "dtype": "F32",
            "dims": [{"Fixed": 4}]
        }"#;
        let spec: PortSpec = serde_json::from_str(json).unwrap();
        assert_eq!(spec, PortSpec::f32_exact(&[4]));
        assert!(spec.encoding.is_none() && spec.decoding.is_none());

        // Round-trip keeps them.
        let spec = PortSpec::f32_exact(&[4])
            .with_encoding(SpikeEncoding::default())
            .with_decoding(SpikeDecoding::default());
        let json = serde_json::to_string(&spec).unwrap();
        assert!(
            json.contains("\"encoding\"") && json.contains("\"decoding\""),
            "{json}"
        );
        let back: PortSpec = serde_json::from_str(&json).unwrap();
        assert_eq!(back, spec);
    }
}
