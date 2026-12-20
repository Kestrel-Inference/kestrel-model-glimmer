// SPDX-License-Identifier: Apache-2.0

//! Graph-aware Muse-Glimmer decode step: warm-up, capture, replay lifecycle
//! with eager fallback for resident single-token decode geometry.

use std::collections::HashMap;

use crate::model::{GlimmerForwardInput, GlimmerForwardOutput};
use kestrel_backend::{BackendError, Graph};
use kestrel_backend_abi::KESTREL_ERR_UNSUPPORTED;
use kestrel_engine::types::EngineError;

use super::GlimmerEngine;

const MAX_DECODE_GRAPHS: usize = 4;
const MAX_WARMED_GEOMETRIES: usize = 8;
const MAX_GRAPH_FAILURES: u32 = 2;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct DecodeGraphGeometry {
    pub(super) tokens: usize,
    pub(super) num_seqs: usize,
    pub(super) max_blocks_per_seq: usize,
}

impl DecodeGraphGeometry {
    pub(super) fn for_decode_input(input: &GlimmerForwardInput<'_>) -> Option<Self> {
        let tokens = input.token_ids.len();
        let num_seqs = input.seq_lens.len();
        if tokens == 0 || tokens != num_seqs || input.max_blocks_per_seq == 0 {
            return None;
        }
        if input.query_lens.len() != num_seqs
            || !input.query_lens.iter().all(|&query_len| query_len == 1)
        {
            return None;
        }
        Some(Self {
            tokens,
            num_seqs,
            max_blocks_per_seq: input.max_blocks_per_seq,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum DecodeGraphStep {
    Eager,
    Capture,
    Replay,
}

#[derive(Debug)]
struct GraphPolicy {
    enabled: bool,
    backend_supported: bool,
    failures: u32,
    warmed: Vec<DecodeGraphGeometry>,
    ready: Vec<DecodeGraphGeometry>,
    workspace_generation: Option<u64>,
}

impl GraphPolicy {
    fn new() -> Self {
        Self {
            enabled: true,
            backend_supported: true,
            failures: 0,
            warmed: Vec::new(),
            ready: Vec::new(),
            workspace_generation: None,
        }
    }

    fn active(&self) -> bool {
        self.enabled && self.backend_supported && self.failures < MAX_GRAPH_FAILURES
    }

    fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.warmed.clear();
            self.ready.clear();
        }
    }

    fn invalidate(&mut self) {
        self.warmed.clear();
        self.ready.clear();
        self.workspace_generation = None;
    }

    fn observe_workspace(&mut self, generation: u64) -> bool {
        if self.workspace_generation == Some(generation) {
            return false;
        }
        self.warmed.clear();
        self.ready.clear();
        self.workspace_generation = Some(generation);
        true
    }

    fn decide(&self, key: DecodeGraphGeometry) -> DecodeGraphStep {
        if !self.active() {
            return DecodeGraphStep::Eager;
        }
        if self.ready.contains(&key) {
            DecodeGraphStep::Replay
        } else if self.warmed.contains(&key) {
            DecodeGraphStep::Capture
        } else {
            DecodeGraphStep::Eager
        }
    }

    fn note_warm(&mut self, key: DecodeGraphGeometry) {
        if !self.active() || self.warmed.contains(&key) {
            return;
        }
        self.warmed.push(key);
        if self.warmed.len() > MAX_WARMED_GEOMETRIES {
            self.warmed.remove(0);
        }
    }

    fn note_capture_success(&mut self, key: DecodeGraphGeometry) -> Option<DecodeGraphGeometry> {
        self.failures = 0;
        if let Some(index) = self.ready.iter().position(|ready| *ready == key) {
            self.ready.remove(index);
        }
        self.ready.push(key);
        if self.ready.len() > MAX_DECODE_GRAPHS {
            Some(self.ready.remove(0))
        } else {
            None
        }
    }

    fn note_replay_success(&mut self) {
        self.failures = 0;
    }

    fn remove_ready(&mut self, key: DecodeGraphGeometry) {
        self.ready.retain(|ready| *ready != key);
    }

    fn note_failure(&mut self) -> bool {
        self.failures = self.failures.saturating_add(1);
        if self.failures >= MAX_GRAPH_FAILURES {
            self.warmed.clear();
            self.ready.clear();
            true
        } else {
            false
        }
    }

    fn mark_unsupported(&mut self) {
        self.backend_supported = false;
        self.warmed.clear();
        self.ready.clear();
    }
}

pub(super) struct DecodeGraphRuntime {
    policy: GraphPolicy,
    graphs: HashMap<DecodeGraphGeometry, Graph>,
    captures: u64,
    replays: u64,
}

impl DecodeGraphRuntime {
    pub(super) fn new() -> Self {
        Self {
            policy: GraphPolicy::new(),
            graphs: HashMap::new(),
            captures: 0,
            replays: 0,
        }
    }

    pub(super) fn is_enabled(&self) -> bool {
        self.policy.enabled
    }

    pub(super) fn is_active(&self) -> bool {
        self.policy.active()
    }

    pub(super) fn captures(&self) -> u64 {
        self.captures
    }

    pub(super) fn replays(&self) -> u64 {
        self.replays
    }

    pub(super) fn set_enabled(&mut self, enabled: bool) {
        self.policy.set_enabled(enabled);
        if !enabled {
            self.graphs.clear();
        }
    }

    pub(super) fn invalidate(&mut self) {
        self.policy.invalidate();
        self.graphs.clear();
    }

    pub(super) fn observe_workspace(&mut self, generation: u64) {
        if self.policy.observe_workspace(generation) {
            self.graphs.clear();
        }
    }

    pub(super) fn decide(&self, key: DecodeGraphGeometry) -> DecodeGraphStep {
        self.policy.decide(key)
    }

    pub(super) fn graph(&self, key: &DecodeGraphGeometry) -> Option<&Graph> {
        self.graphs.get(key)
    }

    pub(super) fn note_warm(&mut self, key: DecodeGraphGeometry) {
        self.policy.note_warm(key);
    }

    pub(super) fn note_capture_success(&mut self, key: DecodeGraphGeometry, graph: Graph) {
        self.captures = self.captures.saturating_add(1);
        let evicted = self.policy.note_capture_success(key);
        if let Some(previous) = self.graphs.insert(key, graph) {
            drop(previous);
        }
        if let Some(evicted) = evicted {
            let _ = self.graphs.remove(&evicted);
        }
    }

    pub(super) fn note_replay_success(&mut self) {
        self.replays = self.replays.saturating_add(1);
        self.policy.note_replay_success();
    }

    pub(super) fn note_replay_failure(&mut self, key: DecodeGraphGeometry) {
        let _ = self.graphs.remove(&key);
        self.policy.remove_ready(key);
        if self.policy.note_failure() {
            self.graphs.clear();
        }
    }

    pub(super) fn note_capture_failure(&mut self) {
        if self.policy.note_failure() {
            self.graphs.clear();
        }
    }

    pub(super) fn note_unsupported(&mut self) {
        self.policy.mark_unsupported();
        self.graphs.clear();
    }
}

fn is_unsupported(error: &BackendError) -> bool {
    matches!(error, BackendError::Status { code, .. } if *code == KESTREL_ERR_UNSUPPORTED)
}

impl GlimmerEngine {
    pub fn set_decode_graph_enabled(&mut self, enabled: bool) {
        self.decode_graph.set_enabled(enabled);
    }

    pub fn decode_graph_enabled(&self) -> bool {
        self.decode_graph.is_enabled()
    }

    pub fn decode_graph_captures(&self) -> u64 {
        self.decode_graph.captures()
    }

    pub fn decode_graph_replays(&self) -> u64 {
        self.decode_graph.replays()
    }

    /// Runs one single-token decode step through graph warm-up/capture/replay
    /// or eager fallback, then validates the produced logits metadata.
    pub(super) fn forward_decode(
        &mut self,
        input: &GlimmerForwardInput<'_>,
    ) -> Result<(), EngineError> {
        let output = self.forward_decode_last_logits(input)?;
        self.validate_single_logits(output)
    }

    fn forward_decode_last_logits(
        &mut self,
        input: &GlimmerForwardInput<'_>,
    ) -> Result<GlimmerForwardOutput, EngineError> {
        let graph_allowed = !self.decode_graph_suppressed
            && self.model.decode_graph_eligible()
            && self.decode_graph.is_active();
        let graph_geometry = if graph_allowed {
            DecodeGraphGeometry::for_decode_input(input)
        } else {
            None
        };
        if let Some(geometry) = graph_geometry
            && self.model.workspace_would_grow(
                geometry.tokens,
                geometry.num_seqs,
                geometry.max_blocks_per_seq,
            )
        {
            self.decode_graph.invalidate();
        }
        self.model
            .prepare_forward_step(&self.context, &self.stream, input)?;
        let generation = self.model.workspace_generation();
        self.decode_graph.observe_workspace(generation);
        let graph_allowed = !self.decode_graph_suppressed
            && self.model.decode_graph_eligible()
            && self.decode_graph.is_active();
        let key = if graph_geometry.is_some() && graph_allowed {
            graph_geometry
        } else {
            None
        };
        let step = key.map_or(DecodeGraphStep::Eager, |key| self.decode_graph.decide(key));
        let mut output = match step {
            DecodeGraphStep::Replay => {
                let Some(key) = key else {
                    return Err(EngineError::Backend(
                        "Glimmer decode graph replay requires decode geometry".to_string(),
                    ));
                };
                let launched = {
                    let Self {
                        context,
                        stream,
                        decode_graph,
                        ..
                    } = self;
                    let Some(graph) = decode_graph.graph(&key) else {
                        return Err(EngineError::Backend(
                            "Glimmer decode graph cache is inconsistent".to_string(),
                        ));
                    };
                    context.graph_launch(stream, graph)
                };
                match launched {
                    Ok(()) => {
                        self.decode_graph.note_replay_success();
                        Some(GlimmerForwardOutput {
                            logits_dtype: self.model.compute_dtype(),
                            rows: input.seq_lens.len(),
                            vocab_size: self.model.config().text.vocab_size,
                        })
                    }
                    Err(_) => {
                        self.decode_graph.note_replay_failure(key);
                        None
                    }
                }
            }
            DecodeGraphStep::Capture => {
                let Some(key) = key else {
                    return Err(EngineError::Backend(
                        "Glimmer decode graph capture requires decode geometry".to_string(),
                    ));
                };
                self.try_capture_decode_step(key)?
            }
            DecodeGraphStep::Eager => None,
        };
        if output.is_none() {
            let computed = {
                let Self {
                    context,
                    stream,
                    model,
                    ..
                } = self;
                model.compute_forward_last_logits(context, stream)?
            };
            if let Some(key) = key {
                self.decode_graph.note_warm(key);
            }
            output = Some(computed);
        }
        let output = output
            .ok_or_else(|| EngineError::Backend("Glimmer decode produced no logits".to_string()))?;
        self.model.finish_forward_step()?;
        Ok(output)
    }

    fn try_capture_decode_step(
        &mut self,
        key: DecodeGraphGeometry,
    ) -> Result<Option<GlimmerForwardOutput>, EngineError> {
        let begin = {
            let Self {
                context, stream, ..
            } = self;
            context.stream_begin_capture(stream)
        };
        if let Err(error) = begin {
            if is_unsupported(&error) {
                self.decode_graph.note_unsupported();
            } else {
                self.decode_graph.note_capture_failure();
            }
            return Ok(None);
        }
        let computed = {
            let Self {
                context,
                stream,
                model,
                ..
            } = self;
            model.compute_forward_last_logits(context, stream)
        };
        match computed {
            Ok(output) => {
                let ended = {
                    let Self {
                        context, stream, ..
                    } = self;
                    context.stream_end_capture(stream)
                };
                let graph = match ended {
                    Ok(graph) => graph,
                    Err(_) => {
                        let _ = self.stream.sync();
                        self.decode_graph.note_capture_failure();
                        return Ok(None);
                    }
                };
                match self.context.graph_launch(&self.stream, &graph) {
                    Ok(()) => {
                        self.decode_graph.note_capture_success(key, graph);
                        Ok(Some(output))
                    }
                    Err(_) => {
                        drop(graph);
                        self.decode_graph.note_capture_failure();
                        Ok(None)
                    }
                }
            }
            Err(_) => {
                let ended = {
                    let Self {
                        context, stream, ..
                    } = self;
                    context.stream_end_capture(stream)
                };
                match ended {
                    Ok(graph) => {
                        let _ = self.context.graph_destroy(graph);
                    }
                    Err(_) => {
                        let _ = self.stream.sync();
                    }
                }
                self.decode_graph.note_capture_failure();
                Ok(None)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DecodeGraphGeometry, DecodeGraphStep, GraphPolicy, MAX_DECODE_GRAPHS};
    use crate::model::GlimmerForwardInput;

    fn geometry(tokens: usize, num_seqs: usize, blocks: usize) -> DecodeGraphGeometry {
        DecodeGraphGeometry {
            tokens,
            num_seqs,
            max_blocks_per_seq: blocks,
        }
    }

    #[test]
    fn geometry_accepts_only_single_token_decode_batches() {
        let tokens = [7_u32];
        let positions = [3_u32];
        let slot_mapping = [3_i32];
        let block_table = [0_i32, 1];
        let seq_lens = [4_u32];
        let query_lens = [1_u32];
        let decode = GlimmerForwardInput {
            token_ids: &tokens,
            positions: &positions,
            slot_mapping: &slot_mapping,
            block_table: &block_table,
            max_blocks_per_seq: 2,
            seq_lens: &seq_lens,
            query_lens: &query_lens,
        };
        assert_eq!(
            DecodeGraphGeometry::for_decode_input(&decode),
            Some(geometry(1, 1, 2))
        );
        let prefill_query = GlimmerForwardInput {
            query_lens: &[2],
            ..decode
        };
        assert_eq!(DecodeGraphGeometry::for_decode_input(&prefill_query), None);
        let mismatched = GlimmerForwardInput {
            seq_lens: &[4, 4],
            ..decode
        };
        assert_eq!(DecodeGraphGeometry::for_decode_input(&mismatched), None);
        let zero_blocks = GlimmerForwardInput {
            max_blocks_per_seq: 0,
            ..decode
        };
        assert_eq!(DecodeGraphGeometry::for_decode_input(&zero_blocks), None);
    }

    #[test]
    fn policy_requires_warmup_before_capture_and_replays_thereafter() {
        let mut policy = GraphPolicy::new();
        let key = geometry(1, 1, 4);
        assert_eq!(policy.decide(key), DecodeGraphStep::Eager);
        policy.observe_workspace(1);
        policy.note_warm(key);
        assert_eq!(policy.decide(key), DecodeGraphStep::Capture);
        assert_eq!(policy.note_capture_success(key), None);
        assert_eq!(policy.decide(key), DecodeGraphStep::Replay);
    }

    #[test]
    fn policy_evicts_oldest_graph_beyond_limit() {
        let mut policy = GraphPolicy::new();
        policy.observe_workspace(1);
        let mut keys = Vec::new();
        for num_seqs in 1..=MAX_DECODE_GRAPHS {
            let key = geometry(num_seqs, num_seqs, 4);
            policy.note_warm(key);
            assert_eq!(policy.note_capture_success(key), None);
            keys.push(key);
        }
        let overflow = geometry(MAX_DECODE_GRAPHS + 1, MAX_DECODE_GRAPHS + 1, 4);
        policy.note_warm(overflow);
        assert_eq!(policy.note_capture_success(overflow), Some(keys[0]));
        assert_eq!(policy.decide(keys[0]), DecodeGraphStep::Capture);
        assert_eq!(policy.decide(overflow), DecodeGraphStep::Replay);
    }

    #[test]
    fn policy_workspace_reset_and_disable_clear_capture_state() {
        let mut policy = GraphPolicy::new();
        let key = geometry(1, 1, 4);
        policy.observe_workspace(1);
        policy.note_warm(key);
        policy.note_capture_success(key);
        assert!(!policy.observe_workspace(1));
        assert!(policy.observe_workspace(2));
        assert_eq!(policy.decide(key), DecodeGraphStep::Eager);
        policy.note_warm(key);
        policy.set_enabled(false);
        assert_eq!(policy.decide(key), DecodeGraphStep::Eager);
        policy.set_enabled(true);
        policy.note_warm(key);
        assert_eq!(policy.decide(key), DecodeGraphStep::Capture);
    }

    #[test]
    fn policy_disables_after_repeated_failures_or_unsupported_backend() {
        let mut policy = GraphPolicy::new();
        let key = geometry(1, 1, 4);
        policy.observe_workspace(1);
        policy.note_warm(key);
        assert!(!policy.note_failure());
        assert_eq!(policy.decide(key), DecodeGraphStep::Capture);
        assert!(policy.note_failure());
        assert_eq!(policy.decide(key), DecodeGraphStep::Eager);
        assert!(!policy.active());

        let mut unsupported = GraphPolicy::new();
        unsupported.observe_workspace(1);
        unsupported.note_warm(key);
        unsupported.mark_unsupported();
        assert_eq!(unsupported.decide(key), DecodeGraphStep::Eager);
        assert!(!unsupported.active());
    }

    #[test]
    fn policy_replay_failure_removes_only_that_geometry() {
        let mut policy = GraphPolicy::new();
        policy.observe_workspace(1);
        let first = geometry(1, 1, 4);
        let second = geometry(2, 2, 4);
        policy.note_warm(first);
        policy.note_warm(second);
        policy.note_capture_success(first);
        policy.note_capture_success(second);
        policy.remove_ready(first);
        assert!(!policy.note_failure());
        assert_eq!(policy.decide(first), DecodeGraphStep::Capture);
        assert_eq!(policy.decide(second), DecodeGraphStep::Replay);
        policy.mark_unsupported();
        assert_eq!(policy.decide(second), DecodeGraphStep::Eager);
    }
}
