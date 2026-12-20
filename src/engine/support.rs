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

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(super) fn accept_sampled<F>(
    request_index: usize,
    request: &GenerateRequest,
    sampled: u32,
    output: &mut Vec<u32>,
    thinking: &mut ThinkingState,
    pending: &mut Option<u32>,
    finish: &mut Option<FinishReason>,
    on_token: &mut F,
) where
    F: FnMut(usize, u32),
{
    let token = thinking.constrain_next(request.thinking_budget, sampled);
    thinking.observe(request.thinking_budget, token);
    on_token(request_index, token);
    output.push(token);
    if request.stop_tokens.contains(&token) {
        *finish = Some(FinishReason::StopToken);
    } else if output.len() >= request.max_new_tokens {
        *finish = Some(FinishReason::Length);
    } else {
        *pending = Some(token);
    }
}
