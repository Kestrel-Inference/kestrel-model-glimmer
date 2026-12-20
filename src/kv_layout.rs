// SPDX-License-Identifier: Apache-2.0

//! Sliding-window KV ring layout and per-forward metadata construction.
//!
//! Sliding-attention layers only ever attend to the most recent
//! `sliding_window` positions, so each sequence owns a ring of
//! `R_blocks` KV blocks (`R_tokens = R_blocks * block_size` tokens) inside
//! that layer's cache instead of a full-context block table:
//!
//! - ring capacity: `R_tokens = round_up_to_multiple(block_size,
//!   sliding_window + prefill_chunk_tokens - 1)`;
//! - a token at absolute position `p` of sequence `seq` is stored in ring
//!   block `seq * R_blocks + (p / block_size) % R_blocks`, slot offset
//!   `p % block_size`;
//! - sliding layers share one ring block table across all sliding layers
//!   because every sliding layer uses the same ring geometry.
//!
//! The generic paged-attention kernels index `block_table[seq_row +
//! position / block_size]` using the *virtual* absolute position derived from
//! the per-sequence `seq_len` and `query_lens` (decode: `seq_len - 1`). They
//! have no separate ring-offset argument, so a sliding layer passes a
//! virtualized `seq_len = S_eff` together with a ring block table whose
//! columns map virtual block indices back onto physical ring blocks.
//!
//! Subtlety found while matching the kernels: when `seq_len > R_tokens`, the
//! natural origin shift `seq_len - R_tokens` is not necessarily a multiple of
//! `block_size` (sequence lengths are arbitrary while `R_tokens` is a multiple
//! of `block_size`). A non-block-aligned shift mixes token offsets inside
//! blocks and breaks the kernel's `block_id * block_size + (position %
//! block_size)` addressing. We therefore shift the virtual origin by a
//! `block_size`-multiple `D` and allow one extra block-table column
//! (`R_blocks + 1`) so the effective window `S_eff = seq_len - D` stays in
//! `[R_tokens, R_tokens + block_size - 1]`.
//!
//! - If `seq_len <= R_tokens + block_size - 1`, `D = 0` and virtual positions
//!   equal absolute positions, so the kernel's own causal/window clamping is
//!   exact.
//! - Otherwise `D` is the smallest `block_size` multiple with
//!   `seq_len - D <= R_tokens + block_size - 1`; this gives
//!   `S_eff >= R_tokens >= sliding_window + prefill_chunk_tokens - 1`. The
//!   first query in the chunk therefore has virtual absolute position
//!   `S_eff - query_len >= sliding_window - 1`, so the kernel's sliding lower
//!   bound is never clamped to zero relative to the real window, and mapping
//!   every virtual position `x` to `x + D` reproduces the exact causal
//!   sliding window.
//!
//! The `R_tokens - sliding_window + 1` query guard guarantees that a chunk
//! never overwrites a key still needed by its earliest query: the oldest
//! needed key is at offset `query_len + sliding_window - 2` behind the last
//! token written in the chunk, which is strictly less than `R_tokens`.

use kestrel_models::ModelError;

use crate::config::GlimmerTextConfig;

/// Geometry of the per-layer sliding KV ring shared by all sliding layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SlidingKvLayout {
    pub(crate) block_size: usize,
    pub(crate) window: usize,
    /// Maximum query tokens per forward call accepted by the ring
    /// (`R_tokens - sliding_window + 1`, always `>= prefill_chunk_tokens`).
    pub(crate) max_query_tokens: usize,
    /// Ring capacity in tokens (`R_blocks * block_size`, a multiple of
    /// `block_size`).
    pub(crate) ring_tokens: usize,
    /// Ring capacity in blocks per sequence (`R_blocks`).
    pub(crate) ring_blocks: usize,
    pub(crate) max_sequences: usize,
    /// Sliding block-table columns per sequence (`R_blocks + 1`).
    pub(crate) max_table_blocks: usize,
    /// Total physical ring blocks in one sliding layer cache
    /// (`max_sequences * R_blocks`).
    pub(crate) total_ring_blocks: usize,
}

pub(crate) fn sliding_layer_count(config: &GlimmerTextConfig) -> usize {
    config
        .layer_types
        .iter()
        .filter(|kind| kind.is_sliding())
        .count()
}

pub(crate) fn full_attention_layer_count(config: &GlimmerTextConfig) -> usize {
    config
        .layer_types
        .iter()
        .filter(|kind| !kind.is_sliding())
        .count()
}

pub(crate) fn sliding_kv_layout(
    config: &GlimmerTextConfig,
    block_size: usize,
    max_sequences: usize,
    prefill_chunk_tokens: usize,
) -> Result<Option<SlidingKvLayout>, ModelError> {
    if block_size == 0 {
        return Err(ModelError::Config(
            "block_size must be positive for sliding KV layout".to_string(),
        ));
    }
    if max_sequences == 0 {
        return Err(ModelError::Config(
            "max_sequences must be positive for sliding KV layout".to_string(),
        ));
    }
    if prefill_chunk_tokens == 0 {
        return Err(ModelError::Config(
            "prefill_chunk_tokens must be positive for sliding KV layout".to_string(),
        ));
    }
    if sliding_layer_count(config) == 0 {
        return Ok(None);
    }
    let window = config.sliding_window.ok_or_else(|| {
        ModelError::Config("sliding_attention layers require a positive sliding_window".to_string())
    })?;
    if window == 0 {
        return Err(ModelError::Config(
            "sliding_window must be positive".to_string(),
        ));
    }
    if i32::try_from(window).is_err() {
        return Err(ModelError::Config(format!(
            "sliding_window {window} exceeds backend i32 limit {}",
            i32::MAX
        )));
    }
    let capacity_tokens = window
        .checked_add(prefill_chunk_tokens)
        .and_then(|value| value.checked_sub(1))
        .ok_or_else(|| {
            ModelError::Config("sliding KV ring token capacity overflows usize".to_string())
        })?;
    let ring_blocks = capacity_tokens.div_ceil(block_size);
    let ring_tokens = ring_blocks.checked_mul(block_size).ok_or_else(|| {
        ModelError::Config("sliding KV ring token capacity overflows usize".to_string())
    })?;
    let max_query_tokens = ring_tokens
        .checked_sub(window)
        .and_then(|value| value.checked_add(1))
        .ok_or_else(|| {
            ModelError::Config("sliding KV ring query capacity underflows".to_string())
        })?;
    if max_query_tokens == 0 || max_query_tokens < prefill_chunk_tokens {
        return Err(ModelError::Config(format!(
            "sliding KV ring supports {max_query_tokens} query tokens per forward, less than prefill_chunk_tokens {prefill_chunk_tokens} (sliding_window {window}, ring_tokens {ring_tokens})"
        )));
    }
    let max_table_blocks = ring_blocks.checked_add(1).ok_or_else(|| {
        ModelError::Config("sliding KV ring block table width overflows".to_string())
    })?;
    let total_ring_blocks = max_sequences.checked_mul(ring_blocks).ok_or_else(|| {
        ModelError::Config("sliding KV ring block count overflows usize".to_string())
    })?;
    let total_slots = total_ring_blocks.checked_mul(block_size).ok_or_else(|| {
        ModelError::Config("sliding KV ring slot count overflows usize".to_string())
    })?;
    let last_block = total_ring_blocks
        .checked_sub(1)
        .ok_or_else(|| ModelError::Config("sliding KV ring has no blocks".to_string()))?;
    let last_slot = total_slots
        .checked_sub(1)
        .ok_or_else(|| ModelError::Config("sliding KV ring has no slots".to_string()))?;
    if i32::try_from(last_block).is_err() || i32::try_from(last_slot).is_err() {
        return Err(ModelError::Config(format!(
            "sliding KV ring ({total_ring_blocks} blocks, {total_slots} slots) exceeds i32 backend block/slot range"
        )));
    }
    Ok(Some(SlidingKvLayout {
        block_size,
        window,
        max_query_tokens,
        ring_tokens,
        ring_blocks,
        max_sequences,
        max_table_blocks,
        total_ring_blocks,
    }))
}

/// Physical slot for one token in the per-sequence sliding ring.
pub(crate) fn sliding_ring_slot(
    layout: &SlidingKvLayout,
    seq_index: usize,
    position: usize,
) -> Result<i32, ModelError> {
    if seq_index >= layout.max_sequences {
        return Err(ModelError::InvalidInput(format!(
            "sequence index {seq_index} exceeds sliding max_sequences {}",
            layout.max_sequences
        )));
    }
    let logical_block = position / layout.block_size;
    let offset = position % layout.block_size;
    let ring_block_offset = logical_block % layout.ring_blocks;
    let block = seq_index
        .checked_mul(layout.ring_blocks)
        .and_then(|base| base.checked_add(ring_block_offset))
        .ok_or_else(|| {
            ModelError::InvalidInput("sliding ring block index overflows".to_string())
        })?;
    if block >= layout.total_ring_blocks {
        return Err(ModelError::InvalidInput(format!(
            "sliding ring block {block} is outside cache capacity {}",
            layout.total_ring_blocks
        )));
    }
    let slot = block
        .checked_mul(layout.block_size)
        .and_then(|value| value.checked_add(offset))
        .ok_or_else(|| ModelError::InvalidInput("sliding ring slot overflows".to_string()))?;
    i32::try_from(slot).map_err(|_| {
        ModelError::InvalidInput(format!("sliding ring slot {slot} exceeds i32 slot range"))
    })
}

/// Builds the ring block-table row for one sequence and returns the effective
/// virtual `seq_len` the attention kernel must receive.
///
/// Every column is filled with a valid ring block id; the kernel validates
/// and reads only the columns needed for `effective_seq_len` (at most
/// `R_blocks + 1`).
pub(crate) fn fill_sliding_block_table_row(
    layout: &SlidingKvLayout,
    seq_index: usize,
    seq_len: usize,
    query_len: usize,
    row: &mut [i32],
) -> Result<u32, ModelError> {
    if seq_index >= layout.max_sequences {
        return Err(ModelError::InvalidInput(format!(
            "sequence index {seq_index} exceeds sliding max_sequences {}",
            layout.max_sequences
        )));
    }
    if row.len() != layout.max_table_blocks {
        return Err(ModelError::Backend(format!(
            "sliding block-table row has {} columns, expected {}",
            row.len(),
            layout.max_table_blocks
        )));
    }
    if seq_len == 0 || query_len == 0 || query_len > seq_len {
        return Err(ModelError::InvalidInput(format!(
            "invalid sequence/query lengths {seq_len}/{query_len} for sliding ring"
        )));
    }
    if query_len > layout.max_query_tokens {
        return Err(ModelError::InvalidInput(format!(
            "query_len {query_len} exceeds sliding ring chunk capacity {} (sliding_window {}, ring_tokens {})",
            layout.max_query_tokens, layout.window, layout.ring_tokens
        )));
    }
    let effective_limit = layout
        .ring_tokens
        .checked_add(layout.block_size)
        .and_then(|value| value.checked_sub(1))
        .ok_or_else(|| {
            ModelError::Config("sliding KV ring effective limit overflows usize".to_string())
        })?;
    let shift = if seq_len <= effective_limit {
        0
    } else {
        let excess = seq_len - effective_limit;
        let shift_blocks = excess.div_ceil(layout.block_size);
        shift_blocks.checked_mul(layout.block_size).ok_or_else(|| {
            ModelError::InvalidInput("sliding ring origin shift overflows usize".to_string())
        })?
    };
    if !shift.is_multiple_of(layout.block_size) {
        return Err(ModelError::Backend(
            "sliding ring origin shift is not block aligned".to_string(),
        ));
    }
    let effective = seq_len.checked_sub(shift).ok_or_else(|| {
        ModelError::InvalidInput("sliding ring effective sequence length underflows".to_string())
    })?;
    if effective == 0 || effective > effective_limit {
        return Err(ModelError::InvalidInput(format!(
            "sliding ring effective sequence length {effective} is outside 1..={effective_limit} for seq_len {seq_len}"
        )));
    }
    if shift > 0 {
        let required = query_len
            .checked_add(layout.window)
            .and_then(|value| value.checked_sub(1))
            .ok_or_else(|| {
                ModelError::InvalidInput("sliding ring required window overflows".to_string())
            })?;
        if effective < required {
            return Err(ModelError::InvalidInput(format!(
                "sliding ring effective sequence length {effective} is shorter than required window {required} for query_len {query_len}, sliding_window {}",
                layout.window
            )));
        }
    }
    let start_block = (shift / layout.block_size) % layout.ring_blocks;
    let base_block = seq_index
        .checked_mul(layout.ring_blocks)
        .ok_or_else(|| ModelError::InvalidInput("sliding ring base block overflows".to_string()))?;
    let mut ring_offset = start_block;
    for entry in row.iter_mut() {
        let block = base_block.checked_add(ring_offset).ok_or_else(|| {
            ModelError::InvalidInput("sliding ring block id overflows".to_string())
        })?;
        if block >= layout.total_ring_blocks {
            return Err(ModelError::InvalidInput(format!(
                "sliding ring block {block} is outside cache capacity {}",
                layout.total_ring_blocks
            )));
        }
        *entry = i32::try_from(block).map_err(|_| {
            ModelError::InvalidInput(format!("sliding ring block id {block} exceeds i32 range"))
        })?;
        ring_offset += 1;
        if ring_offset == layout.ring_blocks {
            ring_offset = 0;
        }
    }
    u32::try_from(effective).map_err(|_| {
        ModelError::InvalidInput(format!(
            "sliding ring effective sequence length {effective} exceeds u32 range"
        ))
    })
}

/// Validates packed input against sliding ring bounds and checks that positions
/// match the causal positions derived from `seq_lens`/`query_lens` (the
/// mapping the attention kernels use).
pub(crate) fn validate_sliding_batch_input(
    layout: &SlidingKvLayout,
    seq_lens: &[u32],
    query_lens: &[u32],
    positions: &[u32],
) -> Result<(), ModelError> {
    let num_seqs = seq_lens.len();
    if query_lens.len() != num_seqs {
        return Err(ModelError::InvalidInput(
            "query_lens length must equal seq_lens length".to_string(),
        ));
    }
    if num_seqs > layout.max_sequences {
        return Err(ModelError::InvalidInput(format!(
            "sequence count {num_seqs} exceeds max_sequences {}",
            layout.max_sequences
        )));
    }
    let mut token_cursor = 0usize;
    for seq in 0..num_seqs {
        let seq_len = seq_lens[seq] as usize;
        let query_len = query_lens[seq] as usize;
        if query_len == 0 || query_len > seq_len {
            return Err(ModelError::InvalidInput(format!(
                "query_lens[{seq}] {query_len} must be within 1..={seq_len}"
            )));
        }
        if query_len > layout.max_query_tokens {
            return Err(ModelError::InvalidInput(format!(
                "query_lens[{seq}] {query_len} exceeds sliding ring chunk capacity {} (sliding_window {}, ring_tokens {})",
                layout.max_query_tokens, layout.window, layout.ring_tokens
            )));
        }
        let start_position = seq_len - query_len;
        for offset in 0..query_len {
            let token = token_cursor
                .checked_add(offset)
                .ok_or_else(|| ModelError::InvalidInput("token index overflows".to_string()))?;
            let expected = start_position.checked_add(offset).ok_or_else(|| {
                ModelError::InvalidInput("sliding position overflows".to_string())
            })?;
            let actual = positions.get(token).copied().ok_or_else(|| {
                ModelError::InvalidInput(format!(
                    "positions has {} entries but query_lens require more",
                    positions.len()
                ))
            })? as usize;
            if actual != expected {
                return Err(ModelError::InvalidInput(format!(
                    "positions[{token}] {actual} does not match causal position {expected} for sequence {seq} (seq_len {seq_len}, query_len {query_len})"
                )));
            }
            if actual > i32::MAX as usize {
                return Err(ModelError::InvalidInput(format!(
                    "positions[{token}] {actual} exceeds i32 backend slot range"
                )));
            }
        }
        token_cursor = token_cursor
            .checked_add(query_len)
            .ok_or_else(|| ModelError::InvalidInput("query_lens sum overflows".to_string()))?;
    }
    if token_cursor != positions.len() {
        return Err(ModelError::InvalidInput(format!(
            "query_lens sum {token_cursor} does not match positions length {}",
            positions.len()
        )));
    }
    Ok(())
}

/// Host-side per-forward metadata buffers for sliding layers.
#[derive(Debug)]
pub(crate) struct SlidingBatchMetadata {
    pub(crate) slot_mapping: Vec<i32>,
    pub(crate) block_table: Vec<i32>,
    pub(crate) effective_seq_lens: Vec<u32>,
    pub(crate) max_blocks_per_seq: usize,
}

pub(crate) fn build_sliding_batch_metadata(
    layout: &SlidingKvLayout,
    seq_lens: &[u32],
    query_lens: &[u32],
    positions: &[u32],
) -> Result<SlidingBatchMetadata, ModelError> {
    validate_sliding_batch_input(layout, seq_lens, query_lens, positions)?;
    let num_seqs = seq_lens.len();
    let table_len = num_seqs
        .checked_mul(layout.max_table_blocks)
        .ok_or_else(|| {
            ModelError::InvalidInput("sliding block table size overflows".to_string())
        })?;
    let mut block_table = vec![0i32; table_len];
    let mut effective_seq_lens = Vec::with_capacity(num_seqs);
    let mut slot_mapping = Vec::with_capacity(positions.len());
    let mut token_cursor = 0usize;
    for seq in 0..num_seqs {
        let seq_len = seq_lens[seq] as usize;
        let query_len = query_lens[seq] as usize;
        let row_start = seq.checked_mul(layout.max_table_blocks).ok_or_else(|| {
            ModelError::InvalidInput("sliding block table row overflows".to_string())
        })?;
        let row_end = row_start
            .checked_add(layout.max_table_blocks)
            .ok_or_else(|| {
                ModelError::InvalidInput("sliding block table row overflows".to_string())
            })?;
        let row = block_table
            .get_mut(row_start..row_end)
            .ok_or_else(|| ModelError::Backend("sliding block table slice missing".to_string()))?;
        let effective = fill_sliding_block_table_row(layout, seq, seq_len, query_len, row)?;
        effective_seq_lens.push(effective);
        for offset in 0..query_len {
            let token = token_cursor
                .checked_add(offset)
                .ok_or_else(|| ModelError::InvalidInput("token index overflows".to_string()))?;
            let position = *positions.get(token).ok_or_else(|| {
                ModelError::InvalidInput("sliding positions slice is incomplete".to_string())
            })? as usize;
            slot_mapping.push(sliding_ring_slot(layout, seq, position)?);
        }
        token_cursor = token_cursor
            .checked_add(query_len)
            .ok_or_else(|| ModelError::InvalidInput("query_lens sum overflows".to_string()))?;
    }
    Ok(SlidingBatchMetadata {
        slot_mapping,
        block_table,
        effective_seq_lens,
        max_blocks_per_seq: layout.max_table_blocks,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        SlidingKvLayout, build_sliding_batch_metadata, fill_sliding_block_table_row,
        sliding_kv_layout, sliding_ring_slot,
    };
    use crate::config::{GlimmerConfig, GlimmerTextConfig};
    use serde_json::json;

    fn text_config(window: usize) -> GlimmerTextConfig {
        let value = json!({
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "bos_token_id": 1,
                "eos_token_id": 2,
                "pad_token_id": 3,
                "sliding_window": window,
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 1.0,
                "output_multiplier": 1.0,
                "final_logit_softcapping": 20.0
            }
        });
        GlimmerConfig::from_value(&value).expect("config").text
    }

    fn make_layout(
        window: usize,
        block_size: usize,
        max_sequences: usize,
        chunk: usize,
    ) -> SlidingKvLayout {
        sliding_kv_layout(&text_config(window), block_size, max_sequences, chunk)
            .expect("layout")
            .expect("sliding layout present")
    }

    #[test]
    fn capacity_rounds_up_window_plus_chunk_minus_one() {
        let first = make_layout(2, 4, 1, 2);
        assert_eq!(first.ring_tokens, 4);
        assert_eq!(first.ring_blocks, 1);
        assert_eq!(first.max_query_tokens, 3);
        assert_eq!(first.max_table_blocks, 2);

        let second = make_layout(2048, 16, 2, 512);
        assert_eq!(second.ring_tokens, 2560);
        assert_eq!(second.ring_blocks, 160);
        assert_eq!(second.max_query_tokens, 513);
        assert_eq!(second.total_ring_blocks, 320);
        assert_eq!(second.max_table_blocks, 161);
    }

    #[test]
    fn ring_slot_wraps_per_sequence_base() {
        let layout = make_layout(2, 4, 2, 2);
        for position in 0..12usize {
            let seq0 = sliding_ring_slot(&layout, 0, position).expect("slot");
            let seq1 = sliding_ring_slot(&layout, 1, position).expect("slot");
            assert_eq!(seq0, (position % 4) as i32);
            assert_eq!(seq1, 4 + (position % 4) as i32);
        }
    }

    #[test]
    fn block_table_row_maps_virtual_window_to_ring() {
        let layout = make_layout(2, 4, 1, 2);
        let mut row = vec![-1i32; layout.max_table_blocks];
        // Shift is a block multiple; effective seq_len stays in ring range.
        let effective = fill_sliding_block_table_row(&layout, 0, 12, 2, &mut row).expect("row");
        assert_eq!(effective, 4);
        assert_eq!(row[0], 0);
        assert_eq!(row[1], 0);
        let effective = fill_sliding_block_table_row(&layout, 0, 5, 1, &mut row).expect("row");
        assert_eq!(effective, 5);
        assert_eq!(row[0], 0);
        assert_eq!(row[1], 0);
    }

    #[test]
    fn block_table_rotates_start_block_on_aligned_shift() {
        let layout = make_layout(2, 4, 1, 5);
        assert_eq!(layout.ring_tokens, 8);
        assert_eq!(layout.ring_blocks, 2);
        let mut row = vec![-1i32; layout.max_table_blocks];
        let effective = fill_sliding_block_table_row(&layout, 0, 12, 5, &mut row).expect("row");
        assert_eq!(effective, 8);
        assert_eq!(row, vec![1, 0, 1]);
        let effective = fill_sliding_block_table_row(&layout, 0, 11, 5, &mut row).expect("row");
        assert_eq!(effective, 11);
        assert_eq!(row, vec![0, 1, 0]);
    }

    #[test]
    fn metadata_builds_per_sequence_rows_and_slots() {
        let layout = make_layout(2, 4, 2, 2);
        let seq_lens = [12u32, 3];
        let query_lens = [2u32, 2];
        let positions = [10u32, 11, 1, 2];
        let metadata = build_sliding_batch_metadata(&layout, &seq_lens, &query_lens, &positions)
            .expect("metadata");
        assert_eq!(metadata.effective_seq_lens, vec![4, 3]);
        assert_eq!(metadata.max_blocks_per_seq, 2);
        assert_eq!(metadata.block_table.len(), 4);
        assert_eq!(metadata.slot_mapping.len(), 4);
        assert_eq!(metadata.slot_mapping[0], 2);
        assert_eq!(metadata.slot_mapping[1], 3);
        assert_eq!(metadata.slot_mapping[2], 5);
        assert_eq!(metadata.slot_mapping[3], 6);
    }

    #[test]
    fn oversized_query_and_bad_positions_fail_closed() {
        let layout = make_layout(2, 4, 1, 2);
        let mut row = vec![0i32; layout.max_table_blocks];
        let error =
            fill_sliding_block_table_row(&layout, 0, 4, 4, &mut row).expect_err("oversized query");
        assert!(error.to_string().contains("sliding ring chunk capacity"));
        let error =
            build_sliding_batch_metadata(&layout, &[5], &[1], &[3]).expect_err("position mismatch");
        assert!(error.to_string().contains("does not match causal position"));
    }
}
