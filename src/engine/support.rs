// SPDX-License-Identifier: Apache-2.0

use kestrel_engine::thinking::ThinkingState;
use kestrel_engine::types::{EngineError, FinishReason, GenerateRequest, SamplingParams};
use kestrel_kv::PagedKvPool;

pub(super) fn validate_sampling(sampling: &SamplingParams) -> Result<(), EngineError> {
    if !sampling.temperature.is_finite() || sampling.temperature < 0.0 {
        return Err(EngineError::InvalidArgument(format!(
            "temperature {} must be finite and non-negative",
            sampling.temperature
        )));
    }
    if !sampling.top_p.is_finite() || sampling.top_p <= 0.0 || sampling.top_p > 1.0 {
        return Err(EngineError::InvalidArgument(format!(
            "top_p {} must be within (0, 1]",
            sampling.top_p
        )));
    }
    Ok(())
}

/// Builds the padded row-major `[1, max_blocks_per_seq]` block table for a
/// single sequential sequence, reusing the host allocation across steps.
/// Padding entries stay zero (a valid block id) and are ignored by validation
/// and kernels because only `seq_len.div_ceil(block_size)` blocks are read.
pub(super) fn build_block_table_into(
    pool: &PagedKvPool,
    seq_id: u64,
    max_blocks_per_seq: usize,
    table: &mut Vec<i32>,
) -> Result<(), EngineError> {
    table.clear();
    table.resize(max_blocks_per_seq, 0);
    let blocks = pool.block_table(seq_id).ok_or_else(|| {
        EngineError::Kv(format!("sequence {seq_id} is not registered in KV pool"))
    })?;
    if blocks.is_empty() {
        return Err(EngineError::Kv(format!(
            "sequence {seq_id} has no allocated KV blocks"
        )));
    }
    if blocks.len() > max_blocks_per_seq {
        return Err(EngineError::Kv(format!(
            "sequence {seq_id} block table length {} exceeds capacity {max_blocks_per_seq}",
            blocks.len()
        )));
    }
    table[..blocks.len()].copy_from_slice(blocks);
    Ok(())
}

pub(super) struct TokenStream<'a, F> {
    pub request: &'a GenerateRequest,
    pub thinking: ThinkingState,
    pub tokens: Vec<u32>,
    request_index: usize,
    on_token: &'a mut F,
}
impl<'a, F: FnMut(usize, u32)> TokenStream<'a, F> {
    pub fn new(request_index: usize, request: &'a GenerateRequest, on_token: &'a mut F) -> Self {
        Self {
            request,
            thinking: ThinkingState::new(request.thinking_budget),
            tokens: Vec::new(),
            request_index,
            on_token,
        }
    }
    pub fn accept(&mut self, sampled: u32) -> std::ops::ControlFlow<FinishReason, u32> {
        use std::ops::ControlFlow::{Break, Continue};
        let request = self.request;
        let token = self
            .thinking
            .constrain_next(request.thinking_budget, sampled);
        self.thinking.observe(request.thinking_budget, token);
        (self.on_token)(self.request_index, token);
        self.tokens.push(token);
        if request.stop_tokens.contains(&token) {
            Break(FinishReason::StopToken)
        } else if self.tokens.len() >= request.max_new_tokens {
            Break(FinishReason::Length)
        } else {
            Continue(token)
        }
    }
}
