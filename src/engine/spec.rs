// SPDX-License-Identifier: Apache-2.0

//! DFlash2 speculative decode loop for the single-sequence Glimmer engine:
//! block proposals from draft taps, multi-token target verification with
//! sliding-ring snapshot/rollback, greedy/sampling equality acceptance, and
//! KV/draft-context/tap restoration on rejection.

use kestrel_backend::{Context, Stream};
use kestrel_dflash2::{DraftRuntime, DraftRuntimeError};
use kestrel_engine::batch::{checked_u32, kv_error};
use kestrel_engine::sampling::SampleScratch;
use kestrel_engine::spec_sampling::{
    fill_proposal_uniforms, read_logits_rows, verify_speculative_rows,
};
use kestrel_engine::thinking::ThinkingState;
use kestrel_engine::types::{
    EngineError, FinishReason, GenerateOutput, GenerateRequest, SpecDecodeStats,
};
use kestrel_kv::PagedKvPool;

use crate::dflash2::SlidingRingSnapshot;
use crate::engine::GlimmerEngine;
use crate::model::{GlimmerForwardInput, GlimmerForwardOutput, GlimmerModel};

use super::{accept_sampled, build_block_table_into};

fn draft_error(error: DraftRuntimeError) -> EngineError {
    crate::dflash2::map_runtime_error(error)
}

impl GlimmerEngine {
    pub(super) fn run_sequence_speculative<F>(
        &mut self,
        request_index: usize,
        request: &GenerateRequest,
        seq_id: u64,
        on_token: &mut F,
    ) -> Result<GenerateOutput, EngineError>
    where
        F: FnMut(usize, u32),
    {
        let mut sample_scratch = SampleScratch::default();
        let (output, finish_reason, forwarded_tokens) = {
            let draft = self
                .draft
                .as_mut()
                .ok_or_else(|| EngineError::Backend("dflash2 draft is not loaded".to_string()))?;
            let mut runner = SpecRunner {
                context: &self.context,
                stream: &self.stream,
                model: &mut self.model,
                draft,
                ring_snapshot: self.ring_snapshot.as_ref(),
                pool: &mut self.pool,
                max_blocks_per_seq: self.max_blocks_per_seq,
                plan_max_context: self.plan.max_context,
                prefill_chunk_tokens: self.prefill_chunk_tokens,
                vocab_size: self.vocab_size,
                stats: &mut self.spec_stats,
                sample_scratch: &mut sample_scratch,
            };
            runner.run_sequence(request_index, request, seq_id, on_token)?
        };
        self.store_prefix_snapshot(seq_id, request.session_id, &forwarded_tokens)?;
        Ok(GenerateOutput {
            tokens: output,
            finish_reason,
        })
    }
}

struct SpecRunner<'a> {
    context: &'a Context,
    stream: &'a Stream,
    model: &'a mut GlimmerModel,
    draft: &'a mut DraftRuntime,
    ring_snapshot: Option<&'a SlidingRingSnapshot>,
    pool: &'a mut PagedKvPool,
    max_blocks_per_seq: usize,
    plan_max_context: usize,
    prefill_chunk_tokens: usize,
    vocab_size: usize,
    stats: &'a mut SpecDecodeStats,
    sample_scratch: &'a mut SampleScratch,
}

impl SpecRunner<'_> {
    fn append_taps(&mut self, rows: usize, start_position: usize) -> Result<(), EngineError> {
        let taps = self
            .model
            .last_taps()
            .ok_or_else(|| EngineError::Backend("Glimmer tap capture is not active".to_string()))?;
        if taps.rows != rows {
            return Err(EngineError::Backend(format!(
                "Glimmer taps contain {} rows for {rows} tokens",
                taps.rows
            )));
        }
        self.draft
            .append_context_taps(self.context, self.stream, 0, &taps, 0, rows, start_position)
            .map_err(draft_error)
    }

    fn forward_tokens(
        &mut self,
        seq_id: u64,
        token_ids: &[u32],
        old_kv_len: usize,
        slots: &[i32],
        block_table: &mut Vec<i32>,
        all_logits: bool,
    ) -> Result<GlimmerForwardOutput, EngineError> {
        let query_len = token_ids.len();
        if slots.len() != query_len {
            return Err(EngineError::Kv(format!(
                "sequence {seq_id} allocated {} slots for {query_len} tokens",
                slots.len()
            )));
        }
        let new_len = old_kv_len
            .checked_add(query_len)
            .ok_or_else(|| EngineError::InvalidArgument("verify position overflows".to_string()))?;
        let mut positions = Vec::with_capacity(query_len);
        for position in old_kv_len..new_len {
            positions.push(checked_u32(position, "Glimmer verify position")?);
        }
        let seq_len = checked_u32(new_len, "Glimmer verify sequence length")?;
        let query_len_u32 = checked_u32(query_len, "Glimmer verify query length")?;
        build_block_table_into(self.pool, seq_id, self.max_blocks_per_seq, block_table)?;
        let input = GlimmerForwardInput {
            token_ids,
            positions: &positions,
            slot_mapping: slots,
            block_table,
            max_blocks_per_seq: self.max_blocks_per_seq,
            seq_lens: std::slice::from_ref(&seq_len),
            query_lens: std::slice::from_ref(&query_len_u32),
        };
        let output = if all_logits {
            self.model
                .forward_all_logits(self.context, self.stream, &input)?
        } else {
            self.model
                .forward_last_logits(self.context, self.stream, &input)?
        };
        let expected_rows = if all_logits { query_len } else { 1 };
        if output.rows != expected_rows {
            return Err(EngineError::Backend(format!(
                "Muse-Glimmer forward returned {} logit rows for {expected_rows} expected",
                output.rows
            )));
        }
        if output.logits_dtype != self.model.compute_dtype() {
            return Err(EngineError::Backend(format!(
                "Muse-Glimmer logits dtype {} does not match compute dtype {}",
                output.logits_dtype,
                self.model.compute_dtype()
            )));
        }
        if output.vocab_size != self.vocab_size {
            return Err(EngineError::Backend(format!(
                "Muse-Glimmer forward returned vocab {} but model vocab is {}",
                output.vocab_size, self.vocab_size
            )));
        }
        if all_logits {
            self.model
                .publish_verify_last_logits(self.context, self.stream, query_len)?;
        }
        Ok(output)
    }

    fn sample_last(&mut self, request: &GenerateRequest, seed: u64) -> Result<u32, EngineError> {
        let sampling = &request.sampling;
        let temperatures = [sampling.temperature];
        let top_p = [sampling.top_p];
        let top_k = [sampling.top_k];
        let tokens = self.sample_scratch.sample_rows(
            self.context,
            self.stream,
            self.model.logits_buffer(),
            self.model.compute_dtype(),
            1,
            self.vocab_size,
            &temperatures,
            &top_p,
            &top_k,
            &[seed],
            &[sampling.min_p],
        )?;
        tokens
            .first()
            .copied()
            .ok_or_else(|| EngineError::Backend("sample returned no token".to_string()))
    }

    fn sample_verify(
        &mut self,
        request: &GenerateRequest,
        rows: usize,
        seed: u64,
        out: &mut Vec<u32>,
    ) -> Result<(), EngineError> {
        let sampling = &request.sampling;
        let logits = self.model.verify_logits_buffer().ok_or_else(|| {
            EngineError::Backend("verify logits buffer is not allocated".to_string())
        })?;
        let logits_dtype = self.model.compute_dtype();
        let sampled = self.sample_scratch.sample_repeated(
            self.context,
            self.stream,
            logits,
            logits_dtype,
            rows,
            self.vocab_size,
            sampling.temperature,
            sampling.top_p,
            sampling.top_k,
            sampling.min_p,
            seed,
        )?;
        if sampled.len() != rows {
            return Err(EngineError::Backend(format!(
                "sample returned {} tokens for {rows} verify rows",
                sampled.len()
            )));
        }
        out.clear();
        out.extend_from_slice(sampled);
        Ok(())
    }

    fn verify_exact(
        &self,
        request: &GenerateRequest,
        verify_len: usize,
        output_len: usize,
        thinking: &ThinkingState,
        proposal: &kestrel_dflash2::DraftBlockProposal,
    ) -> Result<kestrel_engine::spec_sampling::SpeculativeVerifyOutcome, EngineError> {
        let logits = self.model.verify_logits_buffer().ok_or_else(|| {
            EngineError::Backend("verify logits buffer is not allocated".to_string())
        })?;
        let rows = read_logits_rows(
            self.context,
            self.stream,
            logits,
            self.model.compute_dtype(),
            verify_len,
            self.vocab_size,
        )?;
        verify_speculative_rows(
            &rows,
            verify_len,
            self.vocab_size,
            &request.sampling,
            thinking,
            request.thinking_budget,
            request.sampling.seed,
            output_len,
            &proposal.proposals,
            &proposal.candidate_ids,
            &proposal.q_probs,
            proposal.top_k,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    fn emit<F>(
        &mut self,
        request_index: usize,
        request: &GenerateRequest,
        token: u32,
        output: &mut Vec<u32>,
        thinking: &mut ThinkingState,
        pending: &mut Option<u32>,
        finish: &mut Option<FinishReason>,
        on_token: &mut F,
    ) where
        F: FnMut(usize, u32),
    {
        self.stats.delivered_tokens = self.stats.delivered_tokens.saturating_add(1);
        accept_sampled(
            request_index,
            request,
            token,
            output,
            thinking,
            pending,
            finish,
            on_token,
        );
    }

    fn run_sequence<F>(
        &mut self,
        request_index: usize,
        request: &GenerateRequest,
        seq_id: u64,
        on_token: &mut F,
    ) -> Result<(Vec<u32>, FinishReason, Vec<u32>), EngineError>
    where
        F: FnMut(usize, u32),
    {
        let prompt_len = request.prompt.len();
        if prompt_len == 0 {
            return Err(EngineError::InvalidArgument(
                "prompt must not be empty".to_string(),
            ));
        }
        if self.prefill_chunk_tokens == 0 {
            return Err(EngineError::InvalidArgument(
                "prefill_chunk_tokens must be greater than 0".to_string(),
            ));
        }
        self.draft.reset_slot(0).map_err(draft_error)?;
        let mut kv_len = 0usize;
        let mut block_table = Vec::new();
        while kv_len < prompt_len {
            let remaining = prompt_len - kv_len;
            let chunk_len = remaining.min(self.prefill_chunk_tokens);
            let chunk_end = kv_len + chunk_len;
            let slots = self
                .pool
                .append_slots(seq_id, chunk_len)
                .map_err(kv_error)?;
            let chunk_start = kv_len;
            self.forward_tokens(
                seq_id,
                &request.prompt[chunk_start..chunk_end],
                chunk_start,
                &slots,
                &mut block_table,
                false,
            )?;
            self.append_taps(chunk_len, chunk_start)?;
            kv_len = chunk_end;
        }
        let mut output = Vec::new();
        let mut forwarded_tokens = request.prompt.clone();
        let mut thinking = ThinkingState::new(request.thinking_budget);
        let mut pending = None;
        let mut finish = None;
        let sampled = self.sample_last(request, request.sampling.seed)?;
        accept_sampled(
            request_index,
            request,
            sampled,
            &mut output,
            &mut thinking,
            &mut pending,
            &mut finish,
            on_token,
        );
        let mut target_tokens = Vec::new();
        let mut verify_tokens = Vec::new();
        let mut uniforms = Vec::new();
        while finish.is_none() {
            let anchor = pending.take().ok_or_else(|| {
                EngineError::Backend("active sequence has no pending token".to_string())
            })?;
            let old_kv_len = kv_len;
            if old_kv_len >= self.plan_max_context {
                return Err(EngineError::Backend(format!(
                    "sequence {seq_id} position {old_kv_len} exceeds max_context {}",
                    self.plan_max_context
                )));
            }
            let block_size = self.draft.config().block_size;
            let proposal_rows = block_size.checked_sub(1).ok_or_else(|| {
                EngineError::Backend("dflash2 block_size must be at least 2".to_string())
            })?;
            let max_query_tokens = self
                .model
                .sliding
                .as_ref()
                .map_or(usize::MAX, |layout| layout.max_query_tokens);
            let verify_len = block_size
                .min(self.plan_max_context - old_kv_len)
                .min(max_query_tokens);
            if verify_len == 0 {
                return Err(EngineError::InvalidArgument(
                    "dflash2 verify length must be positive".to_string(),
                ));
            }
            let temperature = request.sampling.temperature;
            if temperature > 0.0 {
                fill_proposal_uniforms(
                    request.sampling.seed,
                    output.len(),
                    proposal_rows,
                    &mut uniforms,
                );
            } else {
                uniforms.clear();
            }
            let proposal_block = {
                let embed = &self.model.weights.embed;
                let lm_head = &self.model.weights.lm_head;
                let uniforms = (temperature > 0.0).then_some(uniforms.as_slice());
                self.draft
                    .propose_block(
                        self.context,
                        self.stream,
                        0,
                        anchor,
                        old_kv_len,
                        embed,
                        lm_head,
                        temperature.max(0.0),
                        uniforms,
                    )
                    .map_err(draft_error)?
            };
            if proposal_block.proposals.len() != proposal_rows {
                return Err(EngineError::Backend(format!(
                    "dflash2 returned {} proposals for {proposal_rows} block rows",
                    proposal_block.proposals.len()
                )));
            }
            let proposals = proposal_block.proposals.as_slice();
            verify_tokens.clear();
            verify_tokens.push(anchor);
            verify_tokens.extend_from_slice(&proposals[..verify_len - 1]);
            for &token in &verify_tokens {
                if token as usize >= self.vocab_size {
                    return Err(EngineError::Backend(format!(
                        "dflash2 proposed token {token} is outside vocab_size {}",
                        self.vocab_size
                    )));
                }
            }
            self.stats.draft_rounds = self.stats.draft_rounds.saturating_add(1);
            self.stats.draft_proposed = self
                .stats
                .draft_proposed
                .saturating_add((verify_len - 1) as u64);
            self.stats.verified_tokens =
                self.stats.verified_tokens.saturating_add(verify_len as u64);

            if let Some(snapshot) = self.ring_snapshot {
                self.model
                    .snapshot_sliding_rings(self.context, self.stream, snapshot)?;
            }
            let slots = self
                .pool
                .append_slots(seq_id, verify_len)
                .map_err(kv_error)?;
            self.forward_tokens(
                seq_id,
                &verify_tokens,
                old_kv_len,
                &slots,
                &mut block_table,
                true,
            )?;
            let output_len = output.len();
            let (accepted, final_token) = if temperature > 0.0 {
                let outcome =
                    self.verify_exact(request, verify_len, output_len, &thinking, &proposal_block)?;
                (outcome.accepted, outcome.output_token)
            } else {
                let seed = request.sampling.seed.wrapping_add(output_len as u64);
                self.sample_verify(request, verify_len, seed, &mut target_tokens)?;
                let mut thinking_probe = thinking;
                for token in &mut target_tokens {
                    *token = ThinkingState::constrain_step(
                        request.thinking_budget,
                        &mut thinking_probe,
                        *token,
                    );
                }
                let mut accepted = 0usize;
                while accepted < verify_len - 1 && target_tokens[accepted] == proposals[accepted] {
                    accepted += 1;
                }
                let final_token = if accepted == verify_len - 1 {
                    target_tokens[verify_len - 1]
                } else {
                    target_tokens[accepted]
                };
                (accepted, final_token)
            };
            self.stats.draft_accepted = self.stats.draft_accepted.saturating_add(accepted as u64);
            self.stats.trimmed_tokens = self
                .stats
                .trimmed_tokens
                .saturating_add(((verify_len - 1) - accepted) as u64);
            if accepted == verify_len - 1 {
                self.append_taps(verify_len, old_kv_len)?;
                kv_len = old_kv_len + verify_len;
                forwarded_tokens.extend_from_slice(&verify_tokens[..verify_len]);
                let mut stopped = false;
                for &proposal in proposals.iter().take(accepted) {
                    self.emit(
                        request_index,
                        request,
                        proposal,
                        &mut output,
                        &mut thinking,
                        &mut pending,
                        &mut finish,
                        on_token,
                    );
                    if finish.is_some() {
                        stopped = true;
                        break;
                    }
                }
                if !stopped {
                    let bonus = final_token;
                    self.emit(
                        request_index,
                        request,
                        bonus,
                        &mut output,
                        &mut thinking,
                        &mut pending,
                        &mut finish,
                        on_token,
                    );
                }
            } else {
                let correction = final_token;
                let prefix_len = accepted + 1;
                if let Some(snapshot) = self.ring_snapshot {
                    self.model
                        .restore_sliding_rings(self.context, self.stream, snapshot)?;
                }
                self.pool.rollback_seq_len(seq_id, old_kv_len);
                let slots = self
                    .pool
                    .append_slots(seq_id, prefix_len)
                    .map_err(kv_error)?;
                let prefix_tokens = &verify_tokens[..prefix_len];
                self.forward_tokens(
                    seq_id,
                    prefix_tokens,
                    old_kv_len,
                    &slots,
                    &mut block_table,
                    true,
                )?;
                self.append_taps(prefix_len, old_kv_len)?;
                kv_len = old_kv_len + prefix_len;
                forwarded_tokens.extend_from_slice(prefix_tokens);
                let mut stopped = false;
                for &proposal in proposals.iter().take(accepted) {
                    self.emit(
                        request_index,
                        request,
                        proposal,
                        &mut output,
                        &mut thinking,
                        &mut pending,
                        &mut finish,
                        on_token,
                    );
                    if finish.is_some() {
                        stopped = true;
                        break;
                    }
                }
                if !stopped {
                    self.emit(
                        request_index,
                        request,
                        correction,
                        &mut output,
                        &mut thinking,
                        &mut pending,
                        &mut finish,
                        on_token,
                    );
                }
            }
        }
        let finish_reason = finish.ok_or_else(|| {
            EngineError::Backend("generation finished without a reason".to_string())
        })?;
        Ok((output, finish_reason, forwarded_tokens))
    }
}

#[cfg(test)]
mod tests {
    use super::fill_proposal_uniforms;

    #[test]
    fn fill_proposal_uniforms_is_deterministic_and_reuses_storage() {
        let seed = 0x1234_5678_9ABC_DEF0u64;
        let output_len = 5usize;
        let mut uniforms = vec![-1.0; 4];
        fill_proposal_uniforms(seed, output_len, 3, &mut uniforms);
        assert_eq!(uniforms.len(), 3);
        for (row, value) in uniforms.iter().enumerate() {
            assert_eq!(
                *value,
                kestrel_engine::spec_sampling::proposal_uniform(seed, output_len, row)
            );
            assert!((0.0..1.0).contains(value));
        }
        fill_proposal_uniforms(seed, output_len, 1, &mut uniforms);
        assert_eq!(uniforms.len(), 1);
    }
}
