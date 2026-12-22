// SPDX-License-Identifier: MIT OR Apache-2.0

//! RM-1816 fixtures for the existing one-call, one-tick forward path.
//!
//! The host can reject a request before execution or fail after a backend has
//! started work. The call trace and the success counter tell those cases apart.

use std::sync::{Arc, Mutex};

use hybrid_fusion::{
    BackendCapabilities, DomainAdapter, HybridConfig, HybridError, HybridNetwork, NeuroModulators,
    Result, SpikeActivity, SpikingNetwork, Tensor, Transformer,
};

const WIDTH: usize = 2;
const MAX_TOKENS: usize = 3;

#[derive(Debug, PartialEq, Eq)]
enum Call {
    HiddenStates(Vec<u32>),
    Encode { shape: Vec<usize>, phase: u32 },
    Step(u32),
    ResetSnn,
    ResetAdapter,
}

type Trace = Arc<Mutex<Vec<Call>>>;

struct TracedTransformer {
    trace: Trace,
    output_width: usize,
}

impl Transformer for TracedTransformer {
    fn hidden_states(&self, token_ids: &[u32]) -> Result<Tensor> {
        self.trace
            .lock()
            .unwrap()
            .push(Call::HiddenStates(token_ids.to_vec()));
        let data = token_ids
            .iter()
            .flat_map(|&token| std::iter::repeat_n(token as f32, self.output_width))
            .collect();
        Tensor::try_from_vec(data, &[token_ids.len(), self.output_width])
    }

    fn dim(&self) -> usize {
        WIDTH
    }

    fn max_seq_len(&self) -> usize {
        MAX_TOKENS
    }

    fn param_count(&self) -> usize {
        0
    }
}

struct TracedAdapter {
    trace: Trace,
    phase: u32,
}

impl DomainAdapter for TracedAdapter {
    fn encode_stimuli(&mut self, hidden: &Tensor, snn_width: usize) -> Result<Vec<f32>> {
        hybrid_fusion::adapter::validate_encode_input(hidden, snn_width)?;
        self.phase = (self.phase + 1) % 4;
        self.trace.lock().unwrap().push(Call::Encode {
            shape: hidden.shape().to_vec(),
            phase: self.phase,
        });
        Ok(vec![self.phase as f32 / 4.0; snn_width])
    }

    fn decode_activity(&mut self, _: &SpikeActivity, _: usize, _: usize) -> Result<Vec<f32>> {
        Err(HybridError::InvalidConfig("encode-only fixture".into()))
    }

    fn reset(&mut self) {
        self.phase = 0;
        self.trace.lock().unwrap().push(Call::ResetAdapter);
    }
}

struct TracedSnn {
    trace: Trace,
    ticks: u32,
    fail_step: bool,
    fail_reset: bool,
}

impl SpikingNetwork for TracedSnn {
    fn step(&mut self, _: &[f32], _: &NeuroModulators) -> Result<Vec<usize>> {
        self.ticks += 1;
        self.trace.lock().unwrap().push(Call::Step(self.ticks));
        if self.fail_step {
            return Err(HybridError::SnnStep("fixture step failed".into()));
        }
        Ok(vec![self.ticks as usize % WIDTH])
    }

    fn num_channels(&self) -> usize {
        WIDTH
    }

    fn reset(&mut self) -> Result<()> {
        self.trace.lock().unwrap().push(Call::ResetSnn);
        if self.fail_reset {
            return Err(HybridError::SnnStep("fixture reset failed".into()));
        }
        self.ticks = 0;
        Ok(())
    }

    fn capabilities(&self) -> BackendCapabilities {
        BackendCapabilities::snn("traced-snn")
            .with_channels(WIDTH)
            .with_num_neurons(WIDTH)
            .with_stateful(true)
            .with_reset(true)
    }
}

struct ForwardFixture {
    network: HybridNetwork<TracedTransformer, TracedSnn>,
    trace: Trace,
}

impl ForwardFixture {
    fn new() -> Self {
        let trace = Trace::default();
        let mut config = HybridConfig::tiny();
        config.transformer.dim = WIDTH;
        config.transformer.max_seq_len = MAX_TOKENS;
        config.snn_input_channels = WIDTH;
        let network = HybridNetwork::try_with_adapter(
            TracedTransformer {
                trace: trace.clone(),
                output_width: WIDTH,
            },
            TracedSnn {
                trace: trace.clone(),
                ticks: 0,
                fail_step: false,
                fail_reset: false,
            },
            config,
            Box::new(TracedAdapter {
                trace: trace.clone(),
                phase: 0,
            }),
        )
        .unwrap();
        Self { network, trace }
    }

    fn take_trace(&self) -> Vec<Call> {
        std::mem::take(&mut *self.trace.lock().unwrap())
    }
}

fn forward_trace(tokens: &[u32], phase: u32, tick: u32) -> [Call; 3] {
    [
        Call::HiddenStates(tokens.to_vec()),
        Call::Encode {
            shape: vec![tokens.len(), WIDTH],
            phase,
        },
        Call::Step(tick),
    ]
}

#[test]
fn per_call_context_limit_rejects_before_backend_work_and_allows_a_shorter_retry() {
    let mut fixture = ForwardFixture::new();
    let at_limit = [1, 2, 3];
    assert_eq!(at_limit.len(), MAX_TOKENS);
    let out = fixture.network.forward(&at_limit, None).unwrap();
    assert_eq!(out.global_step, 1);
    assert_eq!(fixture.take_trace(), forward_trace(&at_limit, 1, 1));

    let error = fixture.network.forward(&[1, 2, 3, 4], None).unwrap_err();
    assert!(matches!(
        error,
        HybridError::InputLengthMismatch {
            expected: MAX_TOKENS,
            got: 4,
        }
    ));
    assert_eq!(fixture.network.global_step(), 1);
    assert!(fixture.take_trace().is_empty());

    let retry = [7];
    let out = fixture.network.forward(&retry, None).unwrap();
    assert_eq!(out.global_step, 2);
    assert_eq!(fixture.take_trace(), forward_trace(&retry, 2, 2));
}

#[test]
fn changing_hidden_width_is_rejected_before_adapter_or_spiking_state_advances() {
    let mut fixture = ForwardFixture::new();
    let tokens = [1, 2];
    fixture.network.forward(&tokens, None).unwrap();
    assert_eq!(fixture.take_trace(), forward_trace(&tokens, 1, 1));

    fixture.network.transformer.output_width = WIDTH + 1;
    let error = fixture.network.forward(&tokens, None).unwrap_err();
    assert!(matches!(
        error,
        HybridError::HiddenStateDim {
            expected: WIDTH,
            got,
        } if got == WIDTH + 1
    ));
    assert_eq!(fixture.take_trace(), [Call::HiddenStates(tokens.to_vec())]);
    assert_eq!(fixture.network.global_step(), 1);

    fixture.network.transformer.output_width = WIDTH;
    fixture.network.forward(&tokens, None).unwrap();
    assert_eq!(fixture.take_trace(), forward_trace(&tokens, 2, 2));
    assert_eq!(fixture.network.global_step(), 2);
}

#[test]
fn downstream_failure_leaves_backend_progress_until_successful_reset() {
    let mut fixture = ForwardFixture::new();
    let tokens = [2, 6];
    let baseline = fixture.network.forward(&tokens, None).unwrap();
    assert_eq!(fixture.take_trace(), forward_trace(&tokens, 1, 1));

    fixture.network.snn.fail_step = true;
    let error = fixture.network.forward(&tokens, None).unwrap_err();
    assert!(matches!(error, HybridError::SnnStep(msg) if msg == "fixture step failed"));
    assert_eq!(fixture.take_trace(), forward_trace(&tokens, 2, 2));
    assert_eq!(fixture.network.global_step(), 1);
    assert_eq!(fixture.network.snn.ticks, 2);

    fixture.network.snn.fail_reset = true;
    let error = fixture.network.reset().unwrap_err();
    assert!(matches!(error, HybridError::SnnStep(msg) if msg == "fixture reset failed"));
    assert_eq!(fixture.take_trace(), [Call::ResetSnn]);
    assert_eq!(fixture.network.global_step(), 1);
    assert_eq!(fixture.network.snn.ticks, 2);

    fixture.network.snn.fail_reset = false;
    fixture.network.snn.fail_step = false;
    fixture.network.reset().unwrap();
    assert_eq!(fixture.take_trace(), [Call::ResetSnn, Call::ResetAdapter]);
    assert_eq!(fixture.network.global_step(), 0);
    assert_eq!(fixture.network.snn.ticks, 0);

    let replay = fixture.network.forward(&tokens, None).unwrap();
    assert_eq!(fixture.take_trace(), forward_trace(&tokens, 1, 1));
    assert_eq!(replay.global_step, baseline.global_step);
    assert_eq!(replay.embedding, baseline.embedding);
    assert_eq!(replay.stimuli, baseline.stimuli);
    assert_eq!(replay.fired_neurons, baseline.fired_neurons);
}
