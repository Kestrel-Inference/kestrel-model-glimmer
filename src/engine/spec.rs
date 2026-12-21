// SPDX-License-Identifier: Apache-2.0

//! DFlash2 speculative decode loop for the single-sequence Glimmer engine:
//! block proposals from draft taps, multi-token target verification with
//! bounded sliding-ring rollback, greedy/sampling equality acceptance, and
//! KV/draft-context/tap restoration on rejection.

use kestrel_dflash2::DraftRuntimeError;
use kestrel_engine::batch::{checked_u32, kv_error};
use kestrel_engine::sampling::SampleScratch;
use kestrel_engine::spec_sampling::{
    fill_proposal_uniforms, read_logits_rows, verify_speculative_rows,
};
use kestrel_engine::thinking::ThinkingState;
use kestrel_engine::types::{EngineError, FinishReason, GenerateOutput, GenerateRequest};

use crate::engine::GlimmerEngine;
use crate::model::{GlimmerForwardInput, GlimmerForwardOutput};

use super::{TokenStream, build_block_table_into};
use std::ops::ControlFlow;

fn draft_error(error: DraftRuntimeError) -> EngineError {
    crate::dflash2::map_runtime_error(error)
}

impl GlimmerEngine {
    pub(super) fn run_sequence_speculative<F>(
        &mut self,
        request_index: usize,
        request: &GenerateRequest,
        seq_id: u64,
        prefix_len: usize,
        on_token: &mut F,
    ) -> Result<GenerateOutput, EngineError>
    where
        F: FnMut(usize, u32),
    {
        if prefix_len > 0 {
            self.restore_prefix(seq_id, request.session_id, prefix_len, request.prompt.len())?;
        }
        let mut sample_scratch = SampleScratch::default();
        let (output, finish_reason, forwarded_tokens) = {
            let mut runner = SpecRunner {
                engine: self,
                sample_scratch: &mut sample_scratch,
            };
            runner.run_sequence(request_index, request, seq_id, prefix_len, on_token)?
        };
        if self.store_prefix_snapshot(seq_id, request.session_id, &forwarded_tokens)?
            && self.draft.is_some()
        {
            self.draft_session = Some((request.session_id, forwarded_tokens.len()));
        }
        Ok(GenerateOutput {
            tokens: output,
            finish_reason,
        })
    }
}

struct SpecRunner<'a> {
    engine: &'a mut GlimmerEngine,
    sample_scratch: &'a mut SampleScratch,
}

impl SpecRunner<'_> {
    fn append_taps(&mut self, rows: usize, start_position: usize) -> Result<(), EngineError> {
        let Some(draft) = self.engine.draft.as_mut() else {
            return Ok(());
        };
        let taps =
            self.engine.model.last_taps().ok_or_else(|| {
                EngineError::Backend("Glimmer tap capture is not active".to_string())
            })?;
        if taps.rows < rows {
            return Err(EngineError::Backend(format!(
                "Glimmer taps contain {} rows for {rows} tokens",
                taps.rows
            )));
        }
        let start = self
            .engine
            .model
            .stages
            .as_ref()
            .map(|_| std::time::Instant::now());
        draft
            .append_context_taps(
                &self.engine.context,
                &self.engine.stream,
                0,
                &taps,
                0,
                rows,
                start_position,
            )
            .map_err(draft_error)?;
        if let (Some(stages), Some(start)) = (&self.engine.model.stages, start) {
            self.engine
                .stream
                .sync()
                .map_err(kestrel_engine::backend_error)?;
            stages.add("draft", "commit_taps", rows as u64, start.elapsed());
        }
        Ok(())
    }

    fn forward_tokens(
        &mut self,
        seq_id: u64,
        token_ids: &[u32],
        old_kv_len: usize,

        block_table: &mut Vec<i32>,
        all_logits: bool,
    ) -> Result<GlimmerForwardOutput, EngineError> {
        let query_len = token_ids.len();
        self.engine.ensure_text_kv(seq_id, old_kv_len, query_len)?;
        let slots = self
            .engine
            .pool
            .append_slots(seq_id, query_len)
            .map_err(kv_error)?;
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
        build_block_table_into(
            &self.engine.pool,
            seq_id,
            self.engine.max_blocks_per_seq,
            block_table,
        )?;
        let input = GlimmerForwardInput {
            token_ids,
            positions: &positions,
            slot_mapping: &slots,
            block_table,
            max_blocks_per_seq: self.engine.max_blocks_per_seq,
            seq_lens: std::slice::from_ref(&seq_len),
            query_lens: std::slice::from_ref(&query_len_u32),
        };
        let output = if all_logits && self.engine.draft.is_none() && query_len == 1 {
            let suppressed = self.engine.model.stages.is_some();
            self.engine.decode_graph.decode(
                &self.engine.context,
                &self.engine.stream,
                &mut self.engine.model,
                suppressed,
                &input,
            )?
        } else if all_logits {
            self.engine.model.forward_all_logits(
                &self.engine.context,
                &self.engine.stream,
                &input,
            )?
        } else {
            self.engine.model.forward_last_logits(
                &self.engine.context,
                &self.engine.stream,
                &input,
            )?
        };
        let expected_rows = if all_logits { query_len } else { 1 };
        if output.rows != expected_rows {
            return Err(EngineError::Backend(format!(
                "Muse-Glimmer forward returned {} logit rows for {expected_rows} expected",
                output.rows
            )));
        }
        if output.logits_dtype != self.engine.model.compute_dtype() {
            return Err(EngineError::Backend(format!(
                "Muse-Glimmer logits dtype {} does not match compute dtype {}",
                output.logits_dtype,
                self.engine.model.compute_dtype()
            )));
        }
        if output.vocab_size != self.engine.vocab_size {
            return Err(EngineError::Backend(format!(
                "Muse-Glimmer forward returned vocab {} but model vocab is {}",
                output.vocab_size, self.engine.vocab_size
            )));
        }
        Ok(output)
    }

    fn sample_last(&mut self, request: &GenerateRequest, seed: u64) -> Result<u32, EngineError> {
        let sampling = &request.sampling;
        let temperatures = [sampling.temperature];
        let top_p = [sampling.top_p];
        let top_k = [sampling.top_k];
        let timer = self
            .engine
            .model
            .stages
            .as_ref()
            .map(|_| std::time::Instant::now());
        let tokens = self.sample_scratch.sample_rows(
            &self.engine.context,
            &self.engine.stream,
            self.engine.model.logits_buffer(),
            self.engine.model.compute_dtype(),
            1,
            self.engine.vocab_size,
            &temperatures,
            &top_p,
            &top_k,
            &[seed],
            &[sampling.min_p],
        )?;
        if let (Some(stages), Some(start)) = (&self.engine.model.stages, timer) {
            stages.add("sampling", "last", 1, start.elapsed());
        }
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
        let logits = self.engine.model.verify_logits_buffer().ok_or_else(|| {
            EngineError::Backend("verify logits buffer is not allocated".to_string())
        })?;
        let logits_dtype = self.engine.model.compute_dtype();
        let timer = self
            .engine
            .model
            .stages
            .as_ref()
            .map(|_| std::time::Instant::now());
        let sampled = self.sample_scratch.sample_repeated(
            &self.engine.context,
            &self.engine.stream,
            logits,
            logits_dtype,
            rows,
            self.engine.vocab_size,
            sampling.temperature,
            sampling.top_p,
            sampling.top_k,
            sampling.min_p,
            seed,
        )?;
        if let (Some(stages), Some(start)) = (&self.engine.model.stages, timer) {
            stages.add("sampling", "verify", rows as u64, start.elapsed());
        }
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
        let logits = self.engine.model.verify_logits_buffer().ok_or_else(|| {
            EngineError::Backend("verify logits buffer is not allocated".to_string())
        })?;
        let rows = read_logits_rows(
            &self.engine.context,
            &self.engine.stream,
            logits,
            self.engine.model.compute_dtype(),
            verify_len,
            self.engine.vocab_size,
        )?;
        verify_speculative_rows(
            &rows,
            verify_len,
            self.engine.vocab_size,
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

    fn prefill(
        &mut self,
        seq_id: u64,
        request: &GenerateRequest,
        prefix_len: usize,
        block_table: &mut Vec<i32>,
    ) -> Result<(), EngineError> {
        let prompt_len = request.prompt.len();
        if prompt_len == 0 {
            return Err(EngineError::InvalidArgument(
                "prompt must not be empty".to_string(),
            ));
        }
        if self.engine.prefill_chunk_tokens == 0 {
            return Err(EngineError::InvalidArgument(
                "prefill_chunk_tokens must be greater than 0".to_string(),
            ));
        }
        if prefix_len == 0
            && let Some(draft) = self.engine.draft.as_mut()
        {
            draft.reset_slot(0).map_err(draft_error)?;
        }
        let mut kv_len = prefix_len;
        while kv_len < prompt_len {
            let timer = (self.engine.request_number > 0
                && prompt_len > self.engine.prefill_chunk_tokens)
                .then(std::time::Instant::now);
            let remaining = prompt_len - kv_len;
            let chunk_len = remaining.min(self.engine.prefill_chunk_tokens);
            let chunk_end = kv_len + chunk_len;
            let chunk_start = kv_len;
            self.forward_tokens(
                seq_id,
                &request.prompt[chunk_start..chunk_end],
                chunk_start,
                block_table,
                false,
            )?;
            self.append_taps(chunk_len, chunk_start)?;
            super::profile::prefill_chunk(
                self.engine.request_number,
                timer,
                kv_len,
                chunk_end,
                prompt_len,
            );
            kv_len = chunk_end;
        }

        Ok(())
    }

    fn run_sequence<F>(
        &mut self,
        request_index: usize,
        request: &GenerateRequest,
        seq_id: u64,
        prefix_len: usize,
        on_token: &mut F,
    ) -> Result<(Vec<u32>, FinishReason, Vec<u32>), EngineError>
    where
        F: FnMut(usize, u32),
    {
        let mut block_table = Vec::new();
        self.prefill(seq_id, request, prefix_len, &mut block_table)?;
        let mut kv_len = request.prompt.len();
        let mut output = TokenStream::new(request_index, request, on_token);
        let mut forwarded_tokens = request.prompt.clone();
        let sampled = self.sample_last(request, request.sampling.seed)?;
        let mut step = output.accept(sampled);
        let mut scratch = RoundScratch::default();
        let finish_reason = loop {
            let anchor = match step {
                ControlFlow::Break(reason) => break reason,
                ControlFlow::Continue(token) => token,
            };
            let old_kv_len = kv_len;
            if old_kv_len >= self.engine.plan.max_context {
                return Err(EngineError::Backend(format!(
                    "sequence {seq_id} position {old_kv_len} exceeds max_context {}",
                    self.engine.plan.max_context
                )));
            }

            let proposal = if self.engine.draft.is_none() {
                let limit = self
                    .engine
                    .lookup_tokens
                    .min(self.engine.plan.max_context - old_kv_len - 1)
                    .min(request.max_new_tokens - output.tokens.len());
                forwarded_tokens.push(anchor);
                self.lookup(&forwarded_tokens, anchor, limit, &mut scratch.verify_tokens);
                forwarded_tokens.pop();
                None
            } else {
                Some(self.propose(
                    request,
                    anchor,
                    old_kv_len,
                    output.tokens.len(),
                    &mut scratch,
                )?)
            };
            let verify_tokens = &scratch.verify_tokens;
            let verify_len = verify_tokens.len();
            self.forward_tokens(seq_id, verify_tokens, old_kv_len, &mut block_table, true)?;
            let (matched, final_token) = self.verify(
                request,
                proposal.as_ref(),
                &output,
                &mut scratch.target_tokens,
                verify_tokens,
            )?;
            let before = output.tokens.len();
            step = deliver_verified(&mut output, &verify_tokens[1..][..matched], final_token);
            let delivered = output.tokens.len() - before;
            let accepted = matched.min(delivered);
            self.engine.spec_stats.delivered_tokens = self
                .engine
                .spec_stats
                .delivered_tokens
                .saturating_add(delivered as u64);
            self.engine.spec_stats.draft_accepted = self
                .engine
                .spec_stats
                .draft_accepted
                .saturating_add(accepted as u64);
            self.engine.spec_stats.trimmed_tokens = self
                .engine
                .spec_stats
                .trimmed_tokens
                .saturating_add(((verify_len - 1) - accepted) as u64);

            // Each emitted token consumes one verified row, starting at the anchor.
            // The last emission (including EOS) has not been consumed by the next step.
            let prefix_len = delivered;
            let prefix_tokens = &verify_tokens[..prefix_len];
            if prefix_len != verify_len {
                // Each verification fits the spare ring tail. The committed anchor
                // keeps the next window live. The correction overwrites the first
                // rejected position and the original tap stride stays intact.
                self.engine
                    .pool
                    .rollback_seq_len(seq_id, old_kv_len + prefix_len);
                if request.session_id != 0 {
                    self.engine.model.publish_verify_last_logits(
                        &self.engine.context,
                        &self.engine.stream,
                        prefix_len,
                    )?;
                }
            }
            self.append_taps(prefix_len, old_kv_len)?;
            kv_len = old_kv_len + prefix_len;
            forwarded_tokens.extend_from_slice(prefix_tokens);
        };
        Ok((output.tokens, finish_reason, forwarded_tokens))
    }

    fn lookup(
        &mut self,
        forwarded_tokens: &[u32],
        anchor: u32,
        limit: usize,
        tokens: &mut Vec<u32>,
    ) {
        tokens.clear();
        tokens.push(anchor);
        if !self
            .engine
            .numbers
            .extend(forwarded_tokens, limit, self.engine.vocab_size, tokens)
        {
            let history = &forwarded_tokens[..forwarded_tokens.len() - 1];
            let candidates = super::lookup::continuation(history, anchor, limit);
            if candidates.len() >= 3 {
                tokens.extend_from_slice(candidates);
            }
        }
        if tokens.len() > 1 {
            self.engine.spec_stats.draft_rounds =
                self.engine.spec_stats.draft_rounds.saturating_add(1);
            self.engine.spec_stats.draft_proposed = self
                .engine
                .spec_stats
                .draft_proposed
                .saturating_add((tokens.len() - 1) as u64);
            self.engine.spec_stats.verified_tokens = self
                .engine
                .spec_stats
                .verified_tokens
                .saturating_add(tokens.len() as u64);
        }
    }

    fn propose(
        &mut self,
        request: &GenerateRequest,
        anchor: u32,
        old_kv_len: usize,
        output_len: usize,
        scratch: &mut RoundScratch,
    ) -> Result<kestrel_dflash2::DraftBlockProposal, EngineError> {
        let RoundScratch {
            uniforms,
            verify_tokens,
            ..
        } = scratch;
        let draft = self
            .engine
            .draft
            .as_mut()
            .ok_or_else(|| EngineError::Backend("DFlash2 runtime is missing".into()))?;
        let block_size = draft.config().block_size;
        let proposal_rows = block_size.checked_sub(1).ok_or_else(|| {
            EngineError::Backend("dflash2 block_size must be at least 2".to_string())
        })?;
        let max_query_tokens = self
            .engine
            .model
            .sliding
            .as_ref()
            .map_or(usize::MAX, |layout| layout.max_query_tokens);
        // The anchor is already delivered. Never count accepted candidates beyond the request.
        let verify_len = block_size
            .min((request.max_new_tokens - output_len).saturating_add(1))
            .min(self.engine.plan.max_context - old_kv_len)
            .min(max_query_tokens);
        if verify_len == 0 {
            return Err(EngineError::InvalidArgument(
                "dflash2 verify length must be positive".to_string(),
            ));
        }
        let temperature = request.sampling.temperature;
        if temperature > 0.0 {
            fill_proposal_uniforms(request.sampling.seed, output_len, proposal_rows, uniforms);
        } else {
            uniforms.clear();
        }
        let timer = self
            .engine
            .model
            .stages
            .as_ref()
            .map(|_| std::time::Instant::now());
        let proposal_block = {
            let table = &self.engine.model.weights.embed;
            let mask = u32::try_from(draft.config().mask_token_id)
                .map_err(|_| EngineError::InvalidArgument("invalid draft mask id".into()))?;
            let pair = table.draft_pair(
                &self.engine.context,
                anchor,
                mask,
                self.engine.model.compute_dtype(),
            )?;
            let embed = match table {
                crate::weights::Embedding::Device(weight) => weight,
                crate::weights::Embedding::Host(_) => pair
                    .as_ref()
                    .ok_or_else(|| EngineError::Backend("missing draft embedding pair".into()))?,
            };
            let lm_head = &self.engine.model.weights.lm_head;
            let uniforms = (temperature > 0.0).then_some(uniforms.as_slice());
            draft
                .propose_block(
                    &self.engine.context,
                    &self.engine.stream,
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
        if let (Some(stages), Some(start)) = (&self.engine.model.stages, timer) {
            stages.add("draft", "propose", proposal_rows as u64, start.elapsed());
        }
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
        for &token in verify_tokens.iter() {
            if token as usize >= self.engine.vocab_size {
                return Err(EngineError::Backend(format!(
                    "dflash2 proposed token {token} is outside vocab_size {}",
                    self.engine.vocab_size
                )));
            }
        }
        self.engine.spec_stats.draft_rounds = self.engine.spec_stats.draft_rounds.saturating_add(1);
        self.engine.spec_stats.draft_proposed = self
            .engine
            .spec_stats
            .draft_proposed
            .saturating_add((verify_len - 1) as u64);
        self.engine.spec_stats.verified_tokens = self
            .engine
            .spec_stats
            .verified_tokens
            .saturating_add(verify_len as u64);

        Ok(proposal_block)
    }
    fn verify<F>(
        &mut self,
        request: &GenerateRequest,
        proposal_block: Option<&kestrel_dflash2::DraftBlockProposal>,
        output: &TokenStream<'_, F>,
        target_tokens: &mut Vec<u32>,
        verify_tokens: &[u32],
    ) -> Result<(usize, u32), EngineError> {
        let verify_len = verify_tokens.len();
        let output_len = output.tokens.len();
        let thinking = output.thinking;
        let proposals = &verify_tokens[1..];
        if request.sampling.temperature > 0.0 {
            let proposal_block = proposal_block.ok_or_else(|| {
                EngineError::Backend("sampling requires a draft distribution".into())
            })?;
            let outcome =
                self.verify_exact(request, verify_len, output_len, &thinking, proposal_block)?;
            return Ok((outcome.accepted, outcome.output_token));
        }
        let seed = request.sampling.seed.wrapping_add(output_len as u64);
        if self.engine.draft.is_none() && verify_len == 1 {
            return Ok((0, self.sample_last(request, seed)?));
        }
        self.sample_verify(request, verify_len, seed, target_tokens)?;
        let mut thinking_probe = thinking;
        for token in target_tokens.iter_mut() {
            *token =
                ThinkingState::constrain_step(request.thinking_budget, &mut thinking_probe, *token);
        }
        let mut accepted = 0usize;
        while accepted < verify_len - 1 && target_tokens[accepted] == proposals[accepted] {
            accepted += 1;
        }

        Ok((accepted, target_tokens[accepted]))
    }
}
fn deliver_verified<F: FnMut(usize, u32)>(
    output: &mut TokenStream<'_, F>,
    matched: &[u32],
    final_token: u32,
) -> ControlFlow<FinishReason, u32> {
    for &token in matched {
        output.accept(token)?;
    }
    output.accept(final_token)
}

#[derive(Default)]
struct RoundScratch {
    target_tokens: Vec<u32>,
    verify_tokens: Vec<u32>,
    uniforms: Vec<f32>,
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
