// SPDX-License-Identifier: Apache-2.0

//! Reuse vision memory for text weights between media requests.
//! Only RAM-backed layers can move in either direction without rereading the checkpoint.
use super::GlimmerEngine;
use kestrel_engine::{backend_error, batch::kv_error, types::EngineError};
use kestrel_weights::WeightReader;
use std::sync::Arc;

pub(super) struct VisionSwap {
    pub(super) reader: Arc<WeightReader>,
    pub(super) device_index: u32,
    pub(super) reserve: u64,
    pub(super) free_after_promotion: u64,
    pub(super) demotions: usize,
}

fn promotion_count(sizes: &[u64], budget: u64) -> usize {
    let mut available = budget;
    let mut prefix = 0;
    let largest = sizes.iter().copied().max().unwrap_or(0);
    for &size in sizes {
        let Some(left) = available.checked_sub(size) else {
            return prefix;
        };
        available = left;
        if left >= largest {
            prefix += 1;
        }
    }
    sizes.len()
}

fn fits_after_upload(sizes: &[u64], count: usize, free: u64, reserve: u64) -> bool {
    let transient = sizes[count..].iter().copied().max().unwrap_or(0);
    free.checked_sub(reserve)
        .is_some_and(|remaining| remaining >= transient)
}

// The stage plan still admits the full configured context. Physical blocks
// are private to a single sequential request. Host snapshots use logical order.
fn active_blocks(limit: usize, block: usize, prompt: usize, output: usize) -> usize {
    let required = prompt
        .saturating_add(output.min(1))
        .max(16384)
        .div_ceil(block);
    required
        .checked_next_power_of_two()
        .unwrap_or(limit)
        .min(limit)
}

fn copy_spans(old: &[i32], new: &[i32]) -> Result<Vec<(u64, u64, u64)>, EngineError> {
    if old.len() != new.len() {
        return Err(EngineError::Kv(
            "KV block count changed during migration".into(),
        ));
    }
    let mut spans: Vec<(u64, u64, u64)> = Vec::new();
    for (&src, &dst) in old.iter().zip(new) {
        let invalid = |_| EngineError::Kv("negative KV page during migration".into());
        let from = u64::try_from(src).map_err(invalid)?;
        let to = u64::try_from(dst).map_err(invalid)?;
        if let Some((start, target, len)) = spans.last_mut()
            && *start + *len == from
            && *target + *len == to
        {
            *len += 1;
        } else {
            spans.push((from, to, 1));
        }
    }
    Ok(spans)
}

impl GlimmerEngine {
    pub(super) fn fit_text_kv(
        &mut self,
        request: &kestrel_engine::types::GenerateRequest,
    ) -> Result<(), EngineError> {
        if self.storage.elastic_kv && self.placement.is_some() {
            self.resize_text_kv(request.prompt.len(), request.max_new_tokens, None)?;
        }
        Ok(())
    }

    /// A verify pass can cross a block boundary even if its candidates are later rejected.
    pub(super) fn ensure_text_kv(
        &mut self,
        seq_id: u64,
        processed: usize,
        rows: usize,
    ) -> Result<(), EngineError> {
        if processed.saturating_add(rows)
            > self
                .model
                .num_kv_blocks
                .saturating_mul(self.plan.block_size)
            && self.storage.elastic_kv
            && self.placement.is_some()
        {
            self.resize_text_kv(processed, rows, Some(seq_id))?;
        }
        Ok(())
    }

    fn resize_text_kv(
        &mut self,
        processed: usize,
        rows: usize,
        sequence: Option<u64>,
    ) -> Result<(), EngineError> {
        let limit = self
            .plan
            .stages
            .first()
            .ok_or_else(|| EngineError::Backend("missing Glimmer stage".into()))?
            .num_kv_blocks;
        let block = self.plan.block_size;
        let blocks = if sequence.is_some() {
            active_blocks(limit, block, processed.saturating_add(rows), 0)
        } else {
            active_blocks(limit, block, processed, rows)
        };
        if blocks == self.model.num_kv_blocks {
            return Ok(());
        }
        let mut pool = kestrel_kv::PagedKvPool::new(blocks, block, false);
        if let Some(id) = sequence {
            pool.register_sequence(id, &[], false).map_err(kv_error)?;
            pool.append_slots(id, processed).map_err(kv_error)?;
        }
        self.before_swap()?;
        self.release_text_cache();
        let text = &self.config.text;
        let block_bytes = self.model.kv_quant.kv_cache_tensor_bytes(
            text.head_dim,
            text.num_key_value_heads,
            1,
            block,
            self.model.elem_size,
        )?;
        let bytes = block_bytes
            .checked_mul(blocks as u64)
            .ok_or_else(|| EngineError::Kv("Glimmer KV allocation size overflow".into()))?;
        let positions = blocks.saturating_mul(block).min(self.plan.max_context);
        let rope = crate::weights::rotary_caches(
            &self.context,
            &self.stream,
            positions,
            text.head_dim,
            &text.unique_rope_thetas(),
        )?;
        let mut replacements = Vec::new();
        for (index, kind) in text.layer_types.iter().enumerate() {
            if kind.is_sliding() {
                continue;
            }
            let allocate = || self.context.alloc_buffer(bytes).map_err(backend_error);
            replacements.push((
                index,
                crate::weights::LayerKvCache {
                    k_cache: allocate()?,
                    v_cache: allocate()?,
                },
            ));
        }
        if let Some(id) = sequence {
            // The old pool can be fragmented by previous turns and speculative rollback.
            // Migrate only full-attention pages. Rings and draft taps stay at their addresses.
            let missing = || EngineError::Kv(format!("missing KV sequence {id} during growth"));
            let old = self.pool.block_table(id).ok_or_else(missing)?;
            let new = pool.block_table(id).ok_or_else(missing)?;
            let spans = copy_spans(old, new)?;
            let result = replacements.iter().try_for_each(|(index, dst)| {
                let src = &self.model.weights.layers[*index].kv_cache;
                for &(from, to, count) in &spans {
                    for (target, source) in
                        [(&dst.k_cache, &src.k_cache), (&dst.v_cache, &src.v_cache)]
                    {
                        self.context
                            .copy_d2d(
                                &self.stream,
                                target,
                                to * block_bytes,
                                source,
                                from * block_bytes,
                                count * block_bytes,
                            )
                            .map_err(backend_error)?;
                    }
                }
                Ok::<_, EngineError>(())
            });
            self.stream.sync().map_err(backend_error)?;
            result?;
        }
        for (index, cache) in replacements {
            self.model.weights.layers[index].kv_cache = cache;
        }
        self.model.weights.rope_caches = rope;
        self.model.max_context = positions;
        self.max_blocks_per_seq = positions.div_ceil(block);
        self.model.num_kv_blocks = blocks;
        self.pool = pool;
        self.promote_text()
    }

    pub(super) fn enable_vision_swap(
        &mut self,
        reader: Arc<WeightReader>,
        device_index: u32,
        reserve: u64,
    ) -> Result<(), EngineError> {
        let model = &self.model;
        let layers = &model.weights.layers;
        if (model.vision.is_none() && !self.storage.text_only)
            || !layers.iter().any(|l| l.mlp.cached_bytes() > 0)
            || layers
                .iter()
                .any(|l| !l.mlp.is_resident() && l.mlp.cached_bytes() == 0)
        {
            return Ok(());
        }
        let tokens = self
            .prefill_chunk_tokens
            .min(self.plan.max_context)
            .max(self.plan.max_sequences);
        let workspace =
            crate::forward::Workspace::planned_bytes(&self.config.text, tokens, model.elem_size)?;
        let taps = model.tap_layers.as_ref().map_or(0, |layers| {
            (tokens as u64)
                .saturating_mul(layers.len() as u64)
                .saturating_mul(self.config.text.hidden_size as u64)
                .saturating_mul(model.elem_size)
        });
        self.placement = Some(VisionSwap {
            reader,
            device_index,
            reserve: reserve.saturating_add(workspace).saturating_add(taps),
            free_after_promotion: 0,
            demotions: 0,
        });
        // Reclaim the unused long-window tables before the first weight promotion.
        if self.storage.elastic_kv
            && active_blocks(model.num_kv_blocks, self.plan.block_size, 0, 0) < model.num_kv_blocks
        {
            return self.resize_text_kv(0, 0, None);
        }
        self.promote_text()
    }

    fn release_text_cache(&mut self) {
        for layer in &mut self.model.weights.layers {
            layer.mlp.demote();
        }
    }

    pub(super) fn before_swap(&mut self) -> Result<(), EngineError> {
        self.stream.sync().map_err(backend_error)?;
        self.decode_graph.invalidate();
        Ok(())
    }

    pub(super) fn prepare_vision(&mut self) -> Result<(), EngineError> {
        if self.storage.text_only {
            return Err(EngineError::Unsupported(
                "media requires vision=true".into(),
            ));
        }
        if self.placement.is_none() || self.model.vision.is_some() {
            return Ok(());
        }
        self.before_swap()?;
        self.release_text_cache();
        if let Some(plan) = &self.placement {
            self.model.vision = crate::vision::load_vision_runtime(
                &self.context,
                &self.stream,
                &plan.reader,
                &self.config,
                self.model.compute_dtype,
                self.model.elem_size,
            )?;
        }
        Ok(())
    }

    pub(super) fn prepare_text(&mut self) -> Result<(), EngineError> {
        if self.placement.is_none() || self.model.vision.is_none() {
            return Ok(());
        }
        self.before_swap()?;
        self.model.vision = None;
        self.promote_text()
    }

    fn promote_text(&mut self) -> Result<(), EngineError> {
        let Some(plan) = &mut self.placement else {
            return Ok(());
        };
        let free = self
            .plugin
            .device_caps(plan.device_index)
            .map_err(backend_error)?
            .vram_free_bytes;
        let layers = &mut self.model.weights.layers;
        let sizes: Vec<_> = layers
            .iter()
            .map(|l| l.mlp.cached_bytes())
            .filter(|&n| n > 0)
            .collect();
        // The draft's absolute-position cache grows independently, after target placement.
        let draft_growth = self
            .draft
            .as_ref()
            .filter(|_| self.storage.elastic_kv && self.model.max_context > 16384)
            .map_or(0, |draft| {
                (self.model.max_context as u64)
                    .saturating_add(draft.config().block_size as u64)
                    .saturating_mul(draft.config().head_dim as u64)
                    .saturating_mul(4)
            });
        let reserve = plan.reserve.saturating_add(draft_growth);
        let mut count = promotion_count(&sizes, free.saturating_sub(reserve));
        for layer in layers
            .iter_mut()
            .filter(|l| l.mlp.cached_bytes() > 0)
            .take(count)
        {
            if let Err(error) = layer.mlp.promote(&self.context) {
                self.release_text_cache();
                return Err(error.into());
            }
        }
        // Driver allocations can be larger than the checkpoint payload.
        // Recheck after promotion while the vision weights are still released.
        let mut promoted = layers
            .iter_mut()
            .filter(|l| l.mlp.cached_bytes() > 0 && l.mlp.is_resident())
            .rev();
        plan.demotions = 0;
        loop {
            let remaining = self
                .plugin
                .device_caps(plan.device_index)
                .map_err(backend_error)?
                .vram_free_bytes;
            plan.free_after_promotion = remaining;
            if fits_after_upload(&sizes, count, remaining, reserve) {
                return Ok(());
            }
            let Some(layer) = promoted.next() else {
                return Err(EngineError::Unsupported(format!(
                    "Glimmer text workspace and streamed MLP exceed remaining VRAM ({remaining} bytes)"
                )));
            };
            layer.mlp.demote();
            count -= 1;
            plan.demotions += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::promotion_count;

    #[test]
    fn actual_agent_turn_grows_full_attention_without_lowering_the_ceiling() {
        assert_eq!(super::active_blocks(32768, 16, 8958, 160), 1024);
        assert_eq!(super::active_blocks(65536, 16, 8958, 1_039_618), 1024);
        assert_eq!(super::active_blocks(32768, 16, 16384, 1), 2048);
        assert_eq!(super::active_blocks(32768, 16, 524200, 88), 32768);
        assert_eq!(super::active_blocks(1234, 16, 18560, 120), 1234);
        assert_eq!(super::active_blocks(128, 16, 0, 1), 128);
    }
    #[test]
    fn migration_preserves_logical_order_after_rollback() {
        assert_eq!(
            super::copy_spans(&[8, 9, 3, 4, 5], &[0, 1, 2, 3, 4]).unwrap(),
            [(8, 0, 2), (3, 2, 3)]
        );
        assert!(super::copy_spans(&[0], &[]).is_err());
        assert!(super::copy_spans(&[-1], &[0]).is_err());
    }

    #[test]
    fn allocator_overhead_cannot_consume_the_streaming_slot() {
        let sizes = [214; 4];
        assert!(super::fits_after_upload(&sizes, 3, 278, 64));
        assert!(!super::fits_after_upload(&sizes, 3, 210, 64));
        assert!(super::fits_after_upload(&sizes, 4, 64, 64));
        assert!(!super::fits_after_upload(&sizes, 4, 63, 64));
        assert!(!super::fits_after_upload(&[u64::MAX], 0, u64::MAX, 1));
    }

    #[test]
    fn text_budget_covers_the_largest_transient_layer() {
        assert_eq!(promotion_count(&[], 0), 0);
        assert_eq!(promotion_count(&[4, 8, 4], 16), 3);
        assert_eq!(promotion_count(&[4, 8, 4], 15), 1);
        assert_eq!(promotion_count(&[4, 8, 4], 11), 0);
        assert_eq!(promotion_count(&[4, 8, 4], 0), 0);
        assert_eq!(promotion_count(&[u64::MAX, 1], u64::MAX), 0);
    }
}
