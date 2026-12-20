// SPDX-License-Identifier: Apache-2.0

//! Persistent device input buffers for Muse-Glimmer forward passes.
//!
//! Buffers are allocated once and reused across steps, growing only when a
//! call needs more tokens, sequences, or block-table columns. Decode-graph
//! replay relies on these fixed device addresses: `prepare_forward_step`
//! uploads host metadata into them before capture/replay, and
//! `compute_forward_last_logits` reads only the device buffers.

use kestrel_backend::{Buffer, Context, Stream};
use kestrel_models::ModelError;
use kestrel_models::error::backend_error;

use crate::kv_layout::{SlidingBatchMetadata, SlidingKvLayout};
use crate::model::GlimmerForwardInput;

const WORD_BYTES: usize = 4;

struct SlidingInputs {
    block_table_elements: usize,
    slot_mapping: Buffer,
    seq_lens: Buffer,
    block_table: Buffer,
}

pub(crate) struct PreparedInputs {
    token_capacity: usize,
    seq_capacity: usize,
    block_table_elements: usize,
    sliding: Option<SlidingInputs>,
    pub(crate) token_ids: Buffer,
    pub(crate) positions: Buffer,
    pub(crate) slot_mapping: Buffer,
    pub(crate) seq_lens: Buffer,
    pub(crate) query_lens: Buffer,
    pub(crate) block_table: Buffer,
    host_scratch: Vec<u8>,
}

impl PreparedInputs {
    pub(crate) fn sliding_slot_mapping(&self) -> Option<&Buffer> {
        self.sliding.as_ref().map(|sliding| &sliding.slot_mapping)
    }

    pub(crate) fn sliding_seq_lens(&self) -> Option<&Buffer> {
        self.sliding.as_ref().map(|sliding| &sliding.seq_lens)
    }

    pub(crate) fn sliding_block_table(&self) -> Option<&Buffer> {
        self.sliding.as_ref().map(|sliding| &sliding.block_table)
    }
}

fn word_bytes(count: usize, what: &str) -> Result<u64, ModelError> {
    let bytes = count
        .checked_mul(WORD_BYTES)
        .ok_or_else(|| ModelError::Backend(format!("{what} byte size overflows usize")))?;
    u64::try_from(bytes).map_err(|_| ModelError::Backend(format!("{what} byte size exceeds u64")))
}

fn alloc_words(ctx: &Context, count: usize, what: &str) -> Result<Buffer, ModelError> {
    ctx.alloc_buffer(word_bytes(count, what)?)
        .map_err(backend_error)
}

fn fits(
    inputs: Option<&PreparedInputs>,
    tokens: usize,
    num_seqs: usize,
    max_blocks_per_seq: usize,
    sliding: Option<&SlidingKvLayout>,
) -> bool {
    let Some(inputs) = inputs else {
        return false;
    };
    if inputs.token_capacity < tokens || inputs.seq_capacity < num_seqs {
        return false;
    }
    let Some(blocks) = num_seqs.checked_mul(max_blocks_per_seq) else {
        return false;
    };
    if inputs.block_table_elements < blocks {
        return false;
    }
    match sliding {
        None => true,
        Some(layout) => {
            let Some(sliding_blocks) = num_seqs.checked_mul(layout.max_table_blocks) else {
                return false;
            };
            inputs
                .sliding
                .as_ref()
                .is_some_and(|current| current.block_table_elements >= sliding_blocks)
        }
    }
}

/// True when `inputs` would need a new allocation for the given geometry.
pub(crate) fn inputs_would_grow(
    inputs: Option<&PreparedInputs>,
    tokens: usize,
    num_seqs: usize,
    max_blocks_per_seq: usize,
    sliding: Option<&SlidingKvLayout>,
) -> bool {
    !fits(inputs, tokens, num_seqs, max_blocks_per_seq, sliding)
}

/// Returns reuse-or-allocate persistent input buffers sized for at least the
/// requested geometry. Growth is monotonic so existing captures stay valid
/// until the model workspace generation advances.
pub(crate) fn ensure_inputs<'a>(
    slot: &'a mut Option<PreparedInputs>,
    ctx: &Context,
    tokens: usize,
    num_seqs: usize,
    max_blocks_per_seq: usize,
    sliding: Option<&SlidingKvLayout>,
) -> Result<(&'a mut PreparedInputs, bool), ModelError> {
    if fits(slot.as_ref(), tokens, num_seqs, max_blocks_per_seq, sliding) {
        let inputs = slot
            .as_mut()
            .ok_or_else(|| ModelError::Backend("input buffers were not allocated".to_string()))?;
        return Ok((inputs, false));
    }
    let blocks = num_seqs
        .checked_mul(max_blocks_per_seq)
        .ok_or_else(|| ModelError::Backend("block table capacity overflows usize".to_string()))?;
    let sliding_blocks =
        match sliding {
            Some(layout) => Some(num_seqs.checked_mul(layout.max_table_blocks).ok_or_else(
                || ModelError::Backend("sliding block table capacity overflows usize".to_string()),
            )?),
            None => None,
        };
    let (old_tokens, old_seqs, old_blocks, old_sliding) = match slot.as_ref() {
        Some(inputs) => (
            inputs.token_capacity,
            inputs.seq_capacity,
            inputs.block_table_elements,
            inputs
                .sliding
                .as_ref()
                .map_or(0, |sliding| sliding.block_table_elements),
        ),
        None => (0, 0, 0, 0),
    };
    let token_capacity = tokens.max(old_tokens).max(1);
    let seq_capacity = num_seqs.max(old_seqs).max(1);
    let block_table_elements = blocks.max(old_blocks).max(1);
    let sliding = match sliding {
        Some(_) => {
            let sliding_elements = sliding_blocks.unwrap_or(0).max(old_sliding).max(1);
            Some(SlidingInputs {
                block_table_elements: sliding_elements,
                slot_mapping: alloc_words(ctx, token_capacity, "sliding slot mapping")?,
                seq_lens: alloc_words(ctx, seq_capacity, "sliding seq lens")?,
                block_table: alloc_words(ctx, sliding_elements, "sliding block table")?,
            })
        }
        None => None,
    };
    let inputs = PreparedInputs {
        token_capacity,
        seq_capacity,
        block_table_elements,
        sliding,
        token_ids: alloc_words(ctx, token_capacity, "token ids")?,
        positions: alloc_words(ctx, token_capacity, "positions")?,
        slot_mapping: alloc_words(ctx, token_capacity, "slot mapping")?,
        seq_lens: alloc_words(ctx, seq_capacity, "seq lens")?,
        query_lens: alloc_words(ctx, seq_capacity, "query lens")?,
        block_table: alloc_words(ctx, block_table_elements, "block table")?,
        host_scratch: Vec::new(),
    };
    *slot = Some(inputs);
    let inputs = slot
        .as_mut()
        .ok_or_else(|| ModelError::Backend("input buffer allocation failed".to_string()))?;
    Ok((inputs, true))
}

fn fill_words<T: Copy>(
    scratch: &mut Vec<u8>,
    values: &[T],
    encode: fn(T) -> [u8; WORD_BYTES],
) -> Result<(), ModelError> {
    let bytes = values
        .len()
        .checked_mul(WORD_BYTES)
        .ok_or_else(|| ModelError::Backend("input metadata size overflows".to_string()))?;
    if scratch.capacity() < bytes {
        let missing = bytes - scratch.capacity();
        scratch.try_reserve_exact(missing).map_err(|_| {
            ModelError::Backend("failed to allocate input upload scratch".to_string())
        })?;
    }
    scratch.clear();
    for &value in values {
        scratch.extend_from_slice(&encode(value));
    }
    Ok(())
}

fn copy_words<T: Copy>(
    scratch: &mut Vec<u8>,
    ctx: &Context,
    stream: &Stream,
    values: &[T],
    encode: fn(T) -> [u8; WORD_BYTES],
    dst: &Buffer,
) -> Result<(), ModelError> {
    fill_words(scratch, values, encode)?;
    if scratch.is_empty() {
        return Ok(());
    }
    ctx.copy_h2d(stream, scratch, dst, 0).map_err(backend_error)
}

/// Uploads the host forward metadata into the persistent input buffers.
/// Runs outside capture (called from `prepare_forward_step`).
pub(crate) fn copy_prepared_inputs(
    inputs: &mut PreparedInputs,
    ctx: &Context,
    stream: &Stream,
    input: &GlimmerForwardInput<'_>,
    sliding: Option<&SlidingBatchMetadata>,
) -> Result<(), ModelError> {
    let PreparedInputs {
        host_scratch,
        token_ids,
        positions,
        slot_mapping,
        seq_lens,
        query_lens,
        block_table,
        sliding: sliding_buffers,
        ..
    } = inputs;
    copy_words(
        host_scratch,
        ctx,
        stream,
        input.token_ids,
        u32::to_ne_bytes,
        token_ids,
    )?;
    copy_words(
        host_scratch,
        ctx,
        stream,
        input.positions,
        u32::to_ne_bytes,
        positions,
    )?;
    copy_words(
        host_scratch,
        ctx,
        stream,
        input.slot_mapping,
        i32::to_ne_bytes,
        slot_mapping,
    )?;
    copy_words(
        host_scratch,
        ctx,
        stream,
        input.seq_lens,
        u32::to_ne_bytes,
        seq_lens,
    )?;
    copy_words(
        host_scratch,
        ctx,
        stream,
        input.query_lens,
        u32::to_ne_bytes,
        query_lens,
    )?;
    copy_words(
        host_scratch,
        ctx,
        stream,
        input.block_table,
        i32::to_ne_bytes,
        block_table,
    )?;
    if let Some(metadata) = sliding {
        let Some(sliding_inputs) = sliding_buffers.as_mut() else {
            return Err(ModelError::Backend(
                "sliding input buffers were not allocated".to_string(),
            ));
        };
        copy_words(
            host_scratch,
            ctx,
            stream,
            &metadata.slot_mapping,
            i32::to_ne_bytes,
            &sliding_inputs.slot_mapping,
        )?;
        copy_words(
            host_scratch,
            ctx,
            stream,
            &metadata.effective_seq_lens,
            u32::to_ne_bytes,
            &sliding_inputs.seq_lens,
        )?;
        copy_words(
            host_scratch,
            ctx,
            stream,
            &metadata.block_table,
            i32::to_ne_bytes,
            &sliding_inputs.block_table,
        )?;
    }
    Ok(())
}
