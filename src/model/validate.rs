// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Forward input validation for Muse-Glimmer text steps, including optional
//! vision embedding scatter coverage checks.

use crate::config::GlimmerConfig;
use crate::kv_layout::validate_sliding_batch_input;
use crate::model::{GlimmerForwardInput, GlimmerMediaScatter};
use kestrel_models::ModelError;

fn validate_tokens(
    config: &GlimmerConfig,
    input: &GlimmerForwardInput<'_>,
    allow_image_tokens: bool,
) -> Result<(), ModelError> {
    let vocab = config.text.vocab_size as u64;
    for (index, &token) in input.token_ids.iter().enumerate() {
        if token as u64 >= vocab {
            return Err(ModelError::InvalidInput(format!(
                "token_ids[{index}] {token} is outside vocab_size {vocab}"
            )));
        }
        if config.video_token_id == Some(token) {
            return Err(ModelError::Unsupported(
                "Muse-Glimmer video tokens are not supported".to_string(),
            ));
        }
        if !allow_image_tokens && config.image_token_id == Some(token) {
            return Err(ModelError::Unsupported(
                "Muse-Glimmer vision tokens require media descriptors".to_string(),
            ));
        }
    }

    Ok(())
}
pub(super) fn validate_forward_input(
    model: &super::GlimmerModel,
    input: &GlimmerForwardInput<'_>,
    allow_image_tokens: bool,
) -> Result<(), ModelError> {
    let max_context = model.max_context;
    let max_sequences = model.max_sequences;
    let block_size = model.block_size;
    let num_kv_blocks = model.num_kv_blocks;
    let sliding = model.sliding.as_ref();
    let tokens = input.token_ids.len();
    let num_seqs = input.seq_lens.len();
    if tokens == 0 || num_seqs == 0 {
        return Err(ModelError::InvalidInput(
            "forward input must contain tokens and at least one sequence".to_string(),
        ));
    }
    if num_seqs > max_sequences {
        return Err(ModelError::InvalidInput(format!(
            "sequence count {num_seqs} exceeds max_sequences {max_sequences}"
        )));
    }
    if input.positions.len() != tokens || input.slot_mapping.len() != tokens {
        return Err(ModelError::InvalidInput(
            "positions/slot_mapping lengths must equal token_ids length".to_string(),
        ));
    }
    if input.query_lens.len() != num_seqs {
        return Err(ModelError::InvalidInput(
            "query_lens length must equal seq_lens length".to_string(),
        ));
    }
    if input.max_blocks_per_seq == 0 {
        return Err(ModelError::InvalidInput(
            "max_blocks_per_seq must be positive".to_string(),
        ));
    }
    let table_len = num_seqs
        .checked_mul(input.max_blocks_per_seq)
        .ok_or_else(|| ModelError::InvalidInput("block_table size overflows".to_string()))?;
    if input.block_table.len() != table_len {
        return Err(ModelError::InvalidInput(format!(
            "block_table has {} entries, expected {table_len}",
            input.block_table.len()
        )));
    }
    validate_tokens(&model.config, input, allow_image_tokens)?;
    for (index, &position) in input.positions.iter().enumerate() {
        if position as usize >= max_context {
            return Err(ModelError::InvalidInput(format!(
                "positions[{index}] {position} exceeds max_context {max_context}"
            )));
        }
    }
    let total_slots = num_kv_blocks
        .checked_mul(block_size)
        .ok_or_else(|| ModelError::InvalidInput("KV slot count overflows".to_string()))?;
    for (index, &slot) in input.slot_mapping.iter().enumerate() {
        if slot < 0 || slot as usize >= total_slots {
            return Err(ModelError::InvalidInput(format!(
                "slot_mapping[{index}] {slot} is outside KV capacity {total_slots}"
            )));
        }
    }
    let mut query_sum = 0usize;
    for seq in 0..num_seqs {
        let seq_len = input.seq_lens[seq] as usize;
        let query_len = input.query_lens[seq] as usize;
        if seq_len == 0 || seq_len > max_context {
            return Err(ModelError::InvalidInput(format!(
                "seq_lens[{seq}] {seq_len} is outside max_context {max_context}"
            )));
        }
        if query_len == 0 || query_len > seq_len {
            return Err(ModelError::InvalidInput(format!(
                "query_lens[{seq}] {query_len} must be within 1..={seq_len}"
            )));
        }
        if let Some(layout) = sliding
            && query_len > layout.max_query_tokens
        {
            return Err(ModelError::InvalidInput(format!(
                "query_lens[{seq}] {query_len} exceeds sliding ring chunk capacity {} (sliding_window {}, ring_tokens {})",
                layout.max_query_tokens, layout.window, layout.ring_tokens
            )));
        }
        query_sum = query_sum
            .checked_add(query_len)
            .ok_or_else(|| ModelError::InvalidInput("query_lens sum overflows".to_string()))?;
        let needed_blocks = seq_len.div_ceil(block_size);
        if needed_blocks > input.max_blocks_per_seq {
            return Err(ModelError::InvalidInput(format!(
                "sequence {seq} needs {needed_blocks} blocks but max_blocks_per_seq is {}",
                input.max_blocks_per_seq
            )));
        }
        let row = seq
            .checked_mul(input.max_blocks_per_seq)
            .ok_or_else(|| ModelError::InvalidInput("block table row overflows".to_string()))?;
        for block in 0..needed_blocks {
            let block_id = *input.block_table.get(row + block).ok_or_else(|| {
                ModelError::InvalidInput(format!(
                    "block_table[{seq}][{block}] is missing from the packed table"
                ))
            })?;
            if block_id < 0 || block_id as usize >= num_kv_blocks {
                return Err(ModelError::InvalidInput(format!(
                    "block_table[{seq}][{block}] = {block_id} is outside {num_kv_blocks} blocks"
                )));
            }
        }
    }
    if query_sum != tokens {
        return Err(ModelError::InvalidInput(format!(
            "query_lens sum {query_sum} does not match token_ids length {tokens}"
        )));
    }
    if let Some(layout) = sliding {
        validate_sliding_batch_input(layout, input.seq_lens, input.query_lens, input.positions)?;
    }
    Ok(())
}

/// Validates a media scatter source/positions against a chunk's token ids.
/// Image token positions must be covered exactly once; video tokens are
/// rejected; negative positions other than `-1` are rejected.
pub(crate) fn validate_media_scatter_input(
    config: &GlimmerConfig,
    input: &GlimmerForwardInput<'_>,
    media: &GlimmerMediaScatter<'_>,
    elem_size: u64,
) -> Result<(), ModelError> {
    if media.text_hidden != config.text.hidden_size {
        return Err(ModelError::InvalidInput(format!(
            "vision scatter hidden width {} does not match text hidden_size {}",
            media.text_hidden, config.text.hidden_size
        )));
    }
    if media.rows != media.positions.len() {
        return Err(ModelError::InvalidInput(format!(
            "vision scatter has {} source rows but {} positions",
            media.rows,
            media.positions.len()
        )));
    }
    let required_bytes = (media.rows as u128)
        .checked_mul(media.text_hidden as u128)
        .and_then(|value| value.checked_mul(elem_size as u128))
        .ok_or_else(|| {
            ModelError::InvalidInput("vision scatter buffer size overflows".to_string())
        })?;
    if u128::from(media.source.len()) < required_bytes {
        return Err(ModelError::InvalidInput(format!(
            "vision scatter source buffer has {} bytes, expected at least {required_bytes}",
            media.source.len()
        )));
    }
    let tokens = input.token_ids.len();
    let mut covered = vec![false; tokens];
    for (row, &position) in media.positions.iter().enumerate() {
        if position == -1 {
            continue;
        }
        if position < 0 {
            return Err(ModelError::InvalidInput(format!(
                "vision scatter row {row} has invalid negative position {position}"
            )));
        }
        let index = position as usize;
        if index >= tokens {
            return Err(ModelError::InvalidInput(format!(
                "vision scatter row {row} position {position} exceeds chunk tokens {tokens}"
            )));
        }
        if covered[index] {
            return Err(ModelError::InvalidInput(format!(
                "vision scatter duplicate position {position}"
            )));
        }
        covered[index] = true;
        let expected = config.image_token_id.ok_or_else(|| {
            ModelError::Unsupported(
                "vision scatter requires image_token_id in config.json".to_string(),
            )
        })?;
        if input.token_ids[index] != expected {
            return Err(ModelError::InvalidInput(format!(
                "vision scatter position {position} has token {}, expected image token {expected}",
                input.token_ids[index]
            )));
        }
    }
    if let Some(image_id) = config.image_token_id {
        for (index, &token) in input.token_ids.iter().enumerate() {
            if token == image_id && !covered[index] {
                return Err(ModelError::InvalidInput(format!(
                    "image token at index {index} is not covered by vision media scatter positions"
                )));
            }
        }
    }
    Ok(())
}
