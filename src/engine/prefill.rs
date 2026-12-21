// SPDX-License-Identifier: Apache-2.0

use super::{GlimmerEngine, build_block_table_into};
use crate::{
    media::{self, MediaProjection},
    model::{GlimmerForwardInput, GlimmerMediaScatter},
    prefix,
};
use kestrel_engine::{
    EngineError, GenerateRequest,
    batch::{checked_u32, kv_error},
};

impl GlimmerEngine {
    pub(super) fn prefill(
        &mut self,
        seq_id: u64,
        request: &GenerateRequest,
        prefix: Option<(u64, usize)>,
        media: Option<&MediaProjection>,
        block_table: &mut Vec<i32>,
    ) -> Result<(), EngineError> {
        let prompt_len = request.prompt.len();
        if prompt_len == 0 {
            return Err(EngineError::InvalidArgument(
                "prompt must not be empty".to_string(),
            ));
        }
        let chunk_limit = self.prefill_chunk_tokens;
        if chunk_limit == 0 {
            return Err(EngineError::InvalidArgument(
                "prefill_chunk_tokens must be greater than 0".to_string(),
            ));
        }

        let mut kv_len = match prefix {
            Some((session_id, len)) => {
                self.restore_prefix(seq_id, session_id, len, prompt_len)?;
                len
            }
            None => 0,
        };
        while kv_len < prompt_len {
            let timer =
                (self.request_number > 0 && prompt_len > chunk_limit).then(std::time::Instant::now);
            let remaining = prompt_len - kv_len;
            let chunk_len = remaining.min(chunk_limit);
            let chunk_end = kv_len + chunk_len;
            let slots = self
                .pool
                .append_slots(seq_id, chunk_len)
                .map_err(kv_error)?;
            if slots.len() != chunk_len {
                return Err(EngineError::Kv(format!(
                    "sequence {seq_id} allocated {} slots for {chunk_len} chunk tokens",
                    slots.len()
                )));
            }
            let mut positions = Vec::with_capacity(chunk_len);
            for offset in 0..chunk_len {
                let position = kv_len.checked_add(offset).ok_or_else(|| {
                    EngineError::InvalidArgument("prefill position overflows".to_string())
                })?;
                positions.push(checked_u32(position, "prefill position")?);
            }
            let seq_len = checked_u32(chunk_end, "prefill sequence length")?;
            let query_len = checked_u32(chunk_len, "prefill chunk length")?;
            let seq_lens = [seq_len];
            let query_lens = [query_len];
            build_block_table_into(&self.pool, seq_id, self.max_blocks_per_seq, block_table)?;
            let chunk_input = GlimmerForwardInput {
                token_ids: &request.prompt[kv_len..chunk_end],
                positions: &positions,
                slot_mapping: &slots,
                block_table,
                max_blocks_per_seq: self.max_blocks_per_seq,
                seq_lens: &seq_lens,
                query_lens: &query_lens,
            };
            if let Some(projection) = media
                && let Some(relative) =
                    media::chunk_scatter_positions(&projection.positions, kv_len, chunk_end)?
            {
                let scatter = GlimmerMediaScatter {
                    source: &projection.buffer,
                    rows: projection.positions.len(),
                    positions: &relative,
                    text_hidden: projection.text_hidden,
                };
                self.forward_with_media(&chunk_input, Some(&scatter))?;
            } else {
                self.forward(&chunk_input)?;
            }
            super::profile::prefill_chunk(
                self.request_number,
                timer,
                kv_len,
                chunk_end,
                prompt_len,
            );
            kv_len = chunk_end;
        }

        Ok(())
    }
    pub(super) fn restore_prefix(
        &mut self,
        seq_id: u64,
        session_id: u64,
        prefix_len: usize,
        prompt_len: usize,
    ) -> Result<(), EngineError> {
        if prefix_len == 0 || prefix_len > prompt_len {
            return Err(EngineError::Backend(format!(
                "prefix cache matched {prefix_len} tokens for prompt length {prompt_len}"
            )));
        }
        let slots = self
            .pool
            .append_slots(seq_id, prefix_len)
            .map_err(kv_error)?;
        if slots.len() != prefix_len {
            return Err(EngineError::Kv(format!(
                "sequence {seq_id} allocated {} slots for {prefix_len} prefix tokens",
                slots.len()
            )));
        }
        let prefix_table = self.pool.block_table(seq_id).ok_or_else(|| {
            EngineError::Kv(format!("sequence {seq_id} is not registered in KV pool"))
        })?;
        {
            let cache = self.prefix_cache.as_ref().ok_or_else(|| {
                EngineError::Backend("prefix cache was disabled after a lookup hit".to_string())
            })?;
            let snapshot = cache.snapshot(session_id).ok_or_else(|| {
                EngineError::Backend(
                    "prefix cache snapshot disappeared after a lookup hit".to_string(),
                )
            })?;
            prefix::restore_prefix_state(
                &self.context,
                &self.stream,
                &self.model,
                snapshot,
                prefix_table,
            )?;
            if prefix_len == prompt_len {
                prefix::restore_logits(&self.context, &self.stream, &self.model, snapshot)?;
            }
        }

        Ok(())
    }
}
