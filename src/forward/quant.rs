// SPDX-License-Identifier: Apache-2.0

//! Quantized-KV attention and extension-backed logit-softcap helpers.
//!
//! Quantized KV caches store canonical rows handled by the model-owned
//! `glimmer.ops` backend extension (`kv_write_quant` + `paged_attention_quant`,
//! preserving the existing full/sliding ring block tables and metadata).
//! Final-logit softcapping always uses the extension when it is present; the
//! host D2H/H2D fallback only applies when the extension is absent (which is
//! only allowed for dense compute-dtype KV).

use kestrel_backend::Buffer;
use kestrel_backend_abi::{KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT8, KESTREL_DTYPE_UINT32};
use kestrel_model_glimmer_ext::{KvWriteQuantArgs, LogitSoftcapArgs, PagedAttentionQuantArgs};
use kestrel_models::ModelError;
use kestrel_models::device;
use kestrel_models::error::{backend_error, weight_error};
use kestrel_weights::{decode_to_f32, encode_f32_values};

use super::{ForwardEnv, Workspace, attention::AttentionMetadata, dense_view};
use crate::weights::GlimmerLayerWeights;

pub(super) fn run_quant_attention(
    env: &ForwardEnv<'_>,
    layer: &GlimmerLayerWeights,
    ws: &Workspace,
    metadata: &AttentionMetadata<'_>,
    quant_kind: u32,
) -> Result<(), ModelError> {
    let config = &env.config.text;
    let num_q_heads = config.num_attention_heads as u64;
    let num_kv_heads = config.num_key_value_heads as u64;
    let head_dim = config.head_dim as u64;
    let tokens = metadata.tokens;
    let cache_blocks = metadata.cache_blocks;
    let write_slots = metadata.write_slots;
    let sliding_window = metadata.sliding_window;
    let ops = env.ops.ok_or_else(|| {
        ModelError::Backend("glimmer.ops extension is required for quantized KV".to_string())
    })?;
    let num_tokens = device::to_u32(tokens, "num_tokens")?;
    let num_blocks = device::to_u32(cache_blocks, "num_kv_blocks")?;
    let block_size = device::to_u32(env.block_size as u64, "block_size")?;
    let num_kv_heads_u32 = device::to_u32(num_kv_heads, "num_kv_heads")?;
    let head_dim_u32 = device::to_u32(head_dim, "head_dim")?;
    let k_cache_len = layer.kv_cache.k_cache.len();
    let v_cache_len = layer.kv_cache.v_cache.len();
    ops.kv_write_quant(
        env.ctx,
        env.stream,
        &KvWriteQuantArgs {
            k: dense_view(&ws.k, env.dtype, &[tokens, num_kv_heads, head_dim])?,
            v: dense_view(&ws.v, env.dtype, &[tokens, num_kv_heads, head_dim])?,
            k_cache: dense_view(&layer.kv_cache.k_cache, KESTREL_DTYPE_UINT8, &[k_cache_len])?,
            v_cache: dense_view(&layer.kv_cache.v_cache, KESTREL_DTYPE_UINT8, &[v_cache_len])?,
            slot_mapping: dense_view(write_slots, KESTREL_DTYPE_INT32, &[tokens])?,
            num_tokens,
            num_blocks,
            block_size,
            num_kv_heads: num_kv_heads_u32,
            head_dim: head_dim_u32,
            quant_kind,
        },
    )
    .map_err(backend_error)?;
    let scale = 1.0 / (head_dim as f32).sqrt();
    let num_q_heads_u32 = device::to_u32(num_q_heads, "num_q_heads")?;
    let query_lens = match metadata.query_lens {
        Some(buffer) => Some(dense_view(
            buffer,
            KESTREL_DTYPE_UINT32,
            &[metadata.num_seqs],
        )?),
        None => None,
    };
    ops.paged_attention_quant(
        env.ctx,
        env.stream,
        &PagedAttentionQuantArgs {
            q: dense_view(&ws.q, env.dtype, &[tokens, num_q_heads, head_dim])?,
            k_cache: dense_view(&layer.kv_cache.k_cache, KESTREL_DTYPE_UINT8, &[k_cache_len])?,
            v_cache: dense_view(&layer.kv_cache.v_cache, KESTREL_DTYPE_UINT8, &[v_cache_len])?,
            out: dense_view(&ws.attn_out, env.dtype, &[tokens, num_q_heads, head_dim])?,
            block_table: dense_view(
                metadata.block_table,
                KESTREL_DTYPE_INT32,
                &[metadata.num_seqs, metadata.max_blocks],
            )?,
            seq_lens: dense_view(
                metadata.seq_lens,
                KESTREL_DTYPE_UINT32,
                &[metadata.num_seqs],
            )?,
            query_lens,
            softmax_scale: scale,
            sliding_window,
            num_q_heads: num_q_heads_u32,
            num_kv_heads: num_kv_heads_u32,
            head_dim: head_dim_u32,
            block_size,
            num_blocks,
            quant_kind,
        },
    )
    .map_err(backend_error)
}

pub(super) fn apply_logit_softcap(
    env: &ForwardEnv<'_>,
    input: &Buffer,
    output: &Buffer,
    rows: u64,
    vocab: u64,
) -> Result<(), ModelError> {
    let text = &env.config.text;
    if let Some(ops) = env.ops {
        return ops
            .logit_softcap(
                env.ctx,
                env.stream,
                &LogitSoftcapArgs {
                    input: dense_view(input, env.dtype, &[rows, vocab])?,
                    out: dense_view(output, env.dtype, &[rows, vocab])?,
                    cap: text.final_logit_softcapping,
                    multiplier: text.output_multiplier,
                },
            )
            .map_err(backend_error);
    }
    let elements = rows
        .checked_mul(vocab)
        .ok_or_else(|| ModelError::Backend("logits element count overflows".to_string()))?;
    let byte_len = elements
        .checked_mul(env.elem_size)
        .ok_or_else(|| ModelError::Backend("logits byte length overflows".to_string()))?;
    let byte_len = usize::try_from(byte_len)
        .map_err(|_| ModelError::Backend("logits byte length exceeds usize".to_string()))?;
    let mut bytes = vec![0u8; byte_len];
    env.ctx
        .copy_d2h(env.stream, input, 0, &mut bytes)
        .map_err(backend_error)?;
    let mut values = decode_to_f32(&bytes, env.dtype).map_err(weight_error)?;
    softcap_host_values(
        &mut values,
        text.final_logit_softcapping,
        text.output_multiplier,
    );
    let encoded = encode_f32_values(&values, env.dtype).map_err(weight_error)?;
    env.ctx
        .copy_h2d(env.stream, &encoded, output, 0)
        .map_err(backend_error)
}

pub(super) fn softcap_host_values(values: &mut [f32], cap: f32, multiplier: f32) {
    let cap = f64::from(cap);
    let multiplier = f64::from(multiplier);
    for value in values {
        let scaled = f64::from(*value) * multiplier / cap;
        *value = (cap * scaled.tanh()) as f32;
    }
}

#[cfg(test)]
mod tests {
    use super::softcap_host_values;

    #[test]
    fn host_softcap_matches_capped_tanh_formula() {
        let mut values = [-1000.0f32, -1.0, 0.0, 1.0, 1000.0];
        softcap_host_values(&mut values, 20.0, 0.196_116_13);
        for (value, expected_input) in values.iter().zip([-1000.0f64, -1.0, 0.0, 1.0, 1000.0]) {
            let scaled = expected_input * 0.196_116_13f64 / 20.0;
            let expected = (20.0 * scaled.tanh()) as f32;
            assert!((*value - expected).abs() <= 1e-6);
        }
        let expected = 20.0f32 * ((0.196_116_13f64 * -1000.0 / 20.0).tanh() as f32);
        assert!((values[0] - expected).abs() < 1e-4);
        assert!(
            values
                .iter()
                .all(|value| value.is_finite() && value.abs() <= 20.0)
        );
    }
}
