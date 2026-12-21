// SPDX-License-Identifier: Apache-2.0

use super::{ForwardEnv, Workspace, dense_view, quant::run_quant_attention};
use crate::{inputs::PreparedInputs, model::GlimmerForwardGeometry, weights::GlimmerLayerWeights};
use kestrel_backend::{Buffer, PagedAttentionArgs};
use kestrel_backend_abi::{KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32};
use kestrel_models::{
    ModelError,
    device::{self, KvWriteOp},
    error::backend_error,
};

pub(super) struct AttentionPlan<'a> {
    pub(super) full: AttentionMetadata<'a>,
    sliding: Option<AttentionMetadata<'a>>,
}

pub(super) struct AttentionMetadata<'a> {
    pub(super) write_slots: &'a Buffer,
    pub(super) sliding_window: i32,
    pub(super) block_table: &'a Buffer,
    pub(super) seq_lens: &'a Buffer,
    pub(super) query_lens: Option<&'a Buffer>,
    pub(super) tokens: u64,
    pub(super) num_seqs: u64,
    pub(super) max_blocks: u64,
    pub(super) cache_blocks: u64,
}

impl<'a> AttentionPlan<'a> {
    pub(super) fn prepare(
        env: &ForwardEnv<'_>,
        inputs: &'a PreparedInputs,
        geometry: GlimmerForwardGeometry,
    ) -> Result<Self, ModelError> {
        let query_lens = (!geometry.is_decode).then_some(&inputs.query_lens);
        let tokens = device::to_u64(geometry.tokens, "token count")?;
        let num_seqs = device::to_u64(geometry.num_seqs, "sequence count")?;
        let full = AttentionMetadata {
            write_slots: &inputs.slot_mapping,
            sliding_window: 0,
            block_table: &inputs.block_table,
            seq_lens: &inputs.seq_lens,
            query_lens,
            tokens,
            num_seqs,
            max_blocks: device::to_u64(geometry.max_blocks_per_seq, "max blocks")?,
            cache_blocks: device::to_u64(env.num_kv_blocks, "num_kv_blocks")?,
        };
        let sliding = match env.sliding {
            None => None,
            Some(layout) => Some(AttentionMetadata {
                sliding_window: i32::try_from(layout.window).map_err(|_| {
                    ModelError::Config(format!(
                        "sliding_window {} exceeds backend i32 limit {}",
                        layout.window,
                        i32::MAX
                    ))
                })?,
                write_slots: inputs.sliding_slot_mapping().ok_or_else(|| {
                    ModelError::Backend("sliding slot mapping buffers are missing".into())
                })?,
                block_table: inputs.sliding_block_table().ok_or_else(|| {
                    ModelError::Backend("sliding block table buffers are missing".into())
                })?,
                seq_lens: inputs.sliding_seq_lens().ok_or_else(|| {
                    ModelError::Backend("sliding seq_lens buffers are missing".into())
                })?,
                query_lens,
                tokens,
                num_seqs,
                max_blocks: device::to_u64(layout.max_table_blocks, "sliding block table width")?,
                cache_blocks: device::to_u64(layout.total_ring_blocks, "sliding ring block count")?,
            }),
        };
        Ok(Self { full, sliding })
    }

    pub(super) fn for_layer(
        &self,
        index: usize,
        sliding: bool,
    ) -> Result<&AttentionMetadata<'a>, ModelError> {
        if !sliding {
            return Ok(&self.full);
        }
        self.sliding.as_ref().ok_or_else(|| {
            ModelError::Config(format!("layer {index}: sliding KV ring layout is missing"))
        })
    }
}

impl AttentionMetadata<'_> {
    pub(super) fn attend(
        &self,
        env: &ForwardEnv<'_>,
        layer: &GlimmerLayerWeights,
        ws: &Workspace,
    ) -> Result<(), ModelError> {
        if env.kv_quant.is_quantized() {
            let kind = env.kv_quant.quant_kind().ok_or_else(|| {
                ModelError::Backend("quantized KV mode has no extension quant kind".into())
            })?;
            return run_quant_attention(env, layer, ws, self, kind);
        }
        let config = &env.config.text;
        let num_kv_heads = config.num_key_value_heads as u64;
        let head_dim = config.head_dim as u64;
        device::kv_cache_write(
            env.ctx,
            env.stream,
            env.dtype,
            &KvWriteOp {
                k_cache: &layer.kv_cache.k_cache,
                v_cache: &layer.kv_cache.v_cache,
                k: &ws.k,
                v: &ws.v,
                slot_mapping: self.write_slots,
                num_tokens: self.tokens,
                num_kv_blocks: self.cache_blocks,
                block_size: env.block_size as u64,
                num_kv_heads,
                head_dim,
            },
        )?;

        run_attention(
            env,
            layer,
            ws,
            self,
            self.query_lens.is_none(),
            self.sliding_window,
        )
    }
}

fn run_attention(
    env: &ForwardEnv<'_>,
    layer: &crate::weights::GlimmerLayerWeights,
    ws: &Workspace,
    metadata: &AttentionMetadata<'_>,
    is_decode: bool,
    sliding_window: i32,
) -> Result<(), ModelError> {
    let config = &env.config.text;
    let head_dim = config.head_dim as u64;
    let num_q_heads = config.num_attention_heads as u64;
    let num_kv_heads = config.num_key_value_heads as u64;
    let block_size = env.block_size as u64;
    let q = dense_view(&ws.q, env.dtype, &[metadata.tokens, num_q_heads, head_dim])?;
    let out = dense_view(
        &ws.attn_out,
        env.dtype,
        &[metadata.tokens, num_q_heads, head_dim],
    )?;
    let cache_shape = [metadata.cache_blocks, block_size, num_kv_heads, head_dim];
    let k_cache = dense_view(&layer.kv_cache.k_cache, env.dtype, &cache_shape)?;
    let v_cache = dense_view(&layer.kv_cache.v_cache, env.dtype, &cache_shape)?;
    let block_table = dense_view(
        metadata.block_table,
        KESTREL_DTYPE_INT32,
        &[metadata.num_seqs, metadata.max_blocks],
    )?;
    let seq_lens = dense_view(
        metadata.seq_lens,
        KESTREL_DTYPE_UINT32,
        &[metadata.num_seqs],
    )?;
    let query_lens = match metadata.query_lens {
        Some(buffer) => Some(dense_view(
            buffer,
            KESTREL_DTYPE_UINT32,
            &[metadata.num_seqs],
        )?),
        None => None,
    };
    let scale = 1.0 / (head_dim as f32).sqrt();
    let args = PagedAttentionArgs {
        q,
        k_cache,
        v_cache,
        out,
        block_table,
        seq_lens,
        query_lens,
        softmax_scale: scale,
        sliding_window,
        num_q_heads: device::to_u32(num_q_heads, "num_q_heads")?,
        num_kv_heads: device::to_u32(num_kv_heads, "num_kv_heads")?,
        head_dim: device::to_u32(head_dim, "head_dim")?,
        block_size: device::to_u32(block_size, "block_size")?,
        causal: true,
    };
    if is_decode {
        env.ctx
            .paged_attention_decode(env.stream, &args)
            .map_err(backend_error)
    } else {
        env.ctx
            .paged_attention_prefill(env.stream, &args)
            .map_err(backend_error)
    }
}
