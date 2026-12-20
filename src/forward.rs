// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer dense hybrid text forward: sliding-window / full-NoPE
//! attention, centered RMSNorms, sigmoid output gating, SwiGLU MLP, and
//! host-side tanh logit softcapping.

use kestrel_backend::{Buffer, Context, PagedAttentionArgs, SigmoidMulArgs, Stream, TensorView};
use kestrel_backend_abi::{KESTREL_DTYPE_INT32, KESTREL_DTYPE_UINT32};
use kestrel_model_glimmer_ext::GlimmerOps;
use kestrel_models::ModelError;
use kestrel_models::device::{
    self, AddOp, EmbeddingOp, KvWriteOp, LinearOp, RmsNormOp, RopeOp, SiluMulOp,
};
use kestrel_models::error::backend_error;
use kestrel_vision_ext::{ScatterEmbedArgs, VisionOps};

use crate::config::GlimmerConfig;
use crate::forward_quant::{apply_logit_softcap, run_quant_attention};
use crate::inputs::PreparedInputs;
use crate::kv_layout::SlidingKvLayout;
use crate::kv_quant::GlimmerKvQuant;
use crate::model::GlimmerForwardGeometry;
use crate::taps::{TapWorkspace, capture_layer_tap};
use crate::weights::GlimmerWeights;

pub(crate) struct Workspace {
    pub(crate) token_capacity: usize,
    hidden_a: Buffer,
    hidden_b: Buffer,
    norm: Buffer,
    pub(crate) o_out: Buffer,
    q_raw: Buffer,
    pub(crate) q: Buffer,
    k_raw: Buffer,
    pub(crate) k: Buffer,
    pub(crate) v: Buffer,
    gate: Buffer,
    pub(crate) attn_out: Buffer,
    gated: Buffer,
    gate_up: Buffer,
    mlp_mid: Buffer,
    last_hidden: Buffer,
    logit_raw: Buffer,
    pub(crate) taps: Option<TapWorkspace>,
}

impl Workspace {
    fn allocate(
        ctx: &Context,
        config: &GlimmerConfig,
        elem_size: u64,
        token_capacity: usize,
        tap_layers: Option<&[usize]>,
    ) -> Result<Self, ModelError> {
        let tokens = token_capacity as u64;
        let hidden = config.text.hidden_size as u64;
        let intermediate = config.text.intermediate_size as u64;
        let q_dim = config.text.q_dim() as u64;
        let kv_dim = config.text.kv_dim() as u64;
        let vocab = config.text.vocab_size as u64;
        let alloc = |shape: &[u64]| device::alloc_shape(ctx, shape, elem_size);
        let taps = match tap_layers {
            Some(layers) if !layers.is_empty() => {
                let num_taps = layers.len() as u64;
                let buffer = device::alloc_shape(ctx, &[num_taps, tokens, hidden], elem_size)?;
                Some(TapWorkspace {
                    layers: layers.to_vec(),
                    buffer,
                    rows: 0,
                })
            }
            _ => None,
        };
        Ok(Self {
            token_capacity,
            hidden_a: alloc(&[tokens, hidden])?,
            hidden_b: alloc(&[tokens, hidden])?,
            norm: alloc(&[tokens, hidden])?,
            o_out: alloc(&[tokens, hidden])?,
            q_raw: alloc(&[tokens, q_dim])?,
            q: alloc(&[tokens, q_dim])?,
            k_raw: alloc(&[tokens, kv_dim])?,
            k: alloc(&[tokens, kv_dim])?,
            v: alloc(&[tokens, kv_dim])?,
            gate: alloc(&[tokens, q_dim])?,
            attn_out: alloc(&[tokens, q_dim])?,
            gated: alloc(&[tokens, q_dim])?,
            gate_up: alloc(&[tokens, intermediate * 2])?,
            mlp_mid: alloc(&[tokens, intermediate])?,
            last_hidden: alloc(&[1, hidden])?,
            logit_raw: alloc(&[1, vocab])?,
            taps,
        })
    }
}

pub(crate) fn ensure_workspace<'a>(
    slot: &'a mut Option<Workspace>,
    ctx: &Context,
    elem_size: u64,
    config: &GlimmerConfig,
    tokens: usize,
    tap_layers: Option<&[usize]>,
) -> Result<&'a mut Workspace, ModelError> {
    let matches = slot.as_ref().is_some_and(|workspace| {
        if workspace.token_capacity < tokens {
            return false;
        }
        match (tap_layers, workspace.taps.as_ref()) {
            (None, None) => true,
            (Some(layers), Some(taps)) => taps.layers == layers,
            _ => false,
        }
    });
    if !matches {
        let old_capacity = slot
            .as_ref()
            .map_or(0, |workspace| workspace.token_capacity);
        let capacity = tokens.max(old_capacity).max(1);
        *slot = Some(Workspace::allocate(
            ctx, config, elem_size, capacity, tap_layers,
        )?);
    }
    slot.as_mut()
        .ok_or_else(|| ModelError::Backend("workspace allocation failed".to_string()))
}

pub(crate) struct ForwardEnv<'a> {
    pub(crate) ctx: &'a Context,
    pub(crate) stream: &'a Stream,
    pub(crate) config: &'a GlimmerConfig,
    pub(crate) dtype: u32,
    pub(crate) elem_size: u64,
    pub(crate) max_context: usize,
    pub(crate) block_size: usize,
    pub(crate) num_kv_blocks: usize,
    pub(crate) sliding: Option<SlidingKvLayout>,
    pub(crate) kv_quant: GlimmerKvQuant,
    pub(crate) ops: Option<GlimmerOps>,
    pub(crate) verify_logits: Option<&'a Buffer>,
    pub(crate) verify_logit_raw: Option<&'a Buffer>,
    pub(crate) verify_capacity: usize,
}

pub(crate) struct MediaScatterDevice<'a> {
    pub(crate) ops: VisionOps,
    pub(crate) source: &'a Buffer,
    pub(crate) positions: &'a Buffer,
    pub(crate) rows: usize,
    pub(crate) text_hidden: usize,
}

#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(crate) fn run_forward_prepared(
    config: &GlimmerConfig,
    dtype: u32,
    elem_size: u64,
    max_context: usize,
    block_size: usize,
    num_kv_blocks: usize,
    sliding: Option<SlidingKvLayout>,
    kv_quant: GlimmerKvQuant,
    ops: Option<GlimmerOps>,
    weights: &GlimmerWeights,
    logits: &Buffer,
    verify_logits: Option<&Buffer>,
    verify_logit_raw: Option<&Buffer>,
    verify_capacity: usize,
    media: Option<MediaScatterDevice<'_>>,
    workspace: &mut Workspace,
    ctx: &Context,
    stream: &Stream,
    inputs: &PreparedInputs,
    geometry: GlimmerForwardGeometry,
) -> Result<(), ModelError> {
    let env = ForwardEnv {
        ctx,
        stream,
        config,
        dtype,
        elem_size,
        max_context,
        block_size,
        num_kv_blocks,
        sliding,
        kv_quant,
        ops,
        verify_logits,
        verify_logit_raw,
        verify_capacity,
    };
    run_forward_with_env(&env, weights, logits, workspace, inputs, geometry, media)
}

fn run_forward_with_env(
    env: &ForwardEnv<'_>,
    weights: &GlimmerWeights,
    logits: &Buffer,
    ws: &mut Workspace,
    inputs: &PreparedInputs,
    geometry: GlimmerForwardGeometry,
    media: Option<MediaScatterDevice<'_>>,
) -> Result<(), ModelError> {
    let config = &env.config.text;
    let tokens = device::to_u64(geometry.tokens, "token count")?;
    let num_seqs = device::to_u64(geometry.num_seqs, "sequence count")?;
    let max_blocks = device::to_u64(geometry.max_blocks_per_seq, "max blocks")?;
    let hidden = config.hidden_size as u64;
    let intermediate = config.intermediate_size as u64;
    let q_dim = config.q_dim() as u64;
    let kv_dim = config.kv_dim() as u64;
    let head_dim = config.head_dim as u64;
    let num_heads = config.num_attention_heads as u64;
    let num_kv_heads = config.num_key_value_heads as u64;

    let token_ids_buf = &inputs.token_ids;
    let positions_buf = &inputs.positions;
    let slot_mapping_buf = &inputs.slot_mapping;
    let seq_lens_buf = &inputs.seq_lens;
    let is_decode = geometry.is_decode;
    let query_lens_buf = if is_decode {
        None
    } else {
        Some(&inputs.query_lens)
    };
    let block_table_buf = &inputs.block_table;
    let sliding_buffers = match env.sliding {
        Some(layout) => Some(SlidingAttentionBuffers {
            slot_mapping: inputs.sliding_slot_mapping().ok_or_else(|| {
                ModelError::Backend("sliding slot mapping buffers are missing".to_string())
            })?,
            block_table: inputs.sliding_block_table().ok_or_else(|| {
                ModelError::Backend("sliding block table buffers are missing".to_string())
            })?,
            seq_lens: inputs.sliding_seq_lens().ok_or_else(|| {
                ModelError::Backend("sliding seq_lens buffers are missing".to_string())
            })?,
            max_blocks: layout.max_table_blocks,
            total_blocks: device::to_u64(layout.total_ring_blocks, "sliding ring block count")?,
        }),
        None => None,
    };
    let sliding_window_i32 = match env.sliding {
        Some(layout) => i32::try_from(layout.window).map_err(|_| {
            ModelError::Config(format!(
                "sliding_window {} exceeds backend i32 limit {}",
                layout.window,
                i32::MAX
            ))
        })?,
        None => 0,
    };

    device::embedding_lookup(
        env.ctx,
        env.stream,
        env.dtype,
        &EmbeddingOp {
            weight: &weights.embed,
            token_ids: token_ids_buf,
            out: &ws.hidden_b,
            rows: tokens,
            hidden,
        },
    )?;
    device::rms_norm(
        env.ctx,
        env.stream,
        env.dtype,
        &RmsNormOp {
            input: &ws.hidden_b,
            weight: &weights.embed_norm_ones,
            out: &ws.hidden_a,
            rows: tokens,
            hidden,
            eps: config.rms_norm_eps,
        },
    )?;
    if let Some(media) = media {
        if media.text_hidden != config.hidden_size {
            return Err(ModelError::InvalidInput(format!(
                "vision scatter hidden width {} does not match text hidden width {}",
                media.text_hidden, config.hidden_size
            )));
        }
        let rows = device::to_u64(media.rows, "vision scatter rows")?;
        if rows > 0 {
            let count = device::to_u32(rows, "vision scatter count")?;
            let tokens_u32 = device::to_u32(tokens, "vision scatter tokens")?;
            let hidden_u32 = device::to_u32(hidden, "vision scatter hidden")?;
            media
                .ops
                .scatter_embed(
                    env.ctx,
                    env.stream,
                    &ScatterEmbedArgs {
                        src: dense_view(media.source, env.dtype, &[rows, hidden])?,
                        positions: dense_view(media.positions, KESTREL_DTYPE_INT32, &[rows])?,
                        dst: dense_view(&ws.hidden_a, env.dtype, &[tokens, hidden])?,
                        count,
                        tokens: tokens_u32,
                        hidden_size: hidden_u32,
                        flags: 0,
                    },
                )
                .map_err(backend_error)?;
        }
    }

    let full_metadata = AttentionMetadata {
        block_table: block_table_buf,
        seq_lens: seq_lens_buf,
        query_lens: query_lens_buf,
        tokens,
        num_seqs,
        max_blocks,
        cache_blocks: device::to_u64(env.num_kv_blocks, "num_kv_blocks")?,
    };
    let sliding_metadata = match &sliding_buffers {
        Some(buffers) => Some(AttentionMetadata {
            block_table: buffers.block_table,
            seq_lens: buffers.seq_lens,
            query_lens: query_lens_buf,
            tokens,
            num_seqs,
            max_blocks: device::to_u64(buffers.max_blocks, "sliding block table width")?,
            cache_blocks: buffers.total_blocks,
        }),
        None => None,
    };

    for (layer_idx, layer) in weights.layers.iter().enumerate() {
        device::rms_norm(
            env.ctx,
            env.stream,
            env.dtype,
            &RmsNormOp {
                input: &ws.hidden_a,
                weight: &layer.input_layernorm,
                out: &ws.norm,
                rows: tokens,
                hidden,
                eps: config.rms_norm_eps,
            },
        )?;
        gemm(
            env,
            &ws.norm,
            &layer.q_proj,
            &ws.q_raw,
            tokens,
            hidden,
            q_dim,
        )?;
        gemm(
            env,
            &ws.norm,
            &layer.k_proj,
            &ws.k_raw,
            tokens,
            hidden,
            kv_dim,
        )?;
        gemm(env, &ws.norm, &layer.v_proj, &ws.v, tokens, hidden, kv_dim)?;
        gemm(
            env,
            &ws.norm,
            &layer.attn_gate_proj,
            &ws.gate,
            tokens,
            hidden,
            q_dim,
        )?;
        device::rms_norm(
            env.ctx,
            env.stream,
            env.dtype,
            &RmsNormOp {
                input: &ws.q_raw,
                weight: &layer.q_norm,
                out: &ws.q,
                rows: tokens * num_heads,
                hidden: head_dim,
                eps: config.rms_norm_eps,
            },
        )?;
        device::rms_norm(
            env.ctx,
            env.stream,
            env.dtype,
            &RmsNormOp {
                input: &ws.k_raw,
                weight: &layer.k_norm,
                out: &ws.k,
                rows: tokens * num_kv_heads,
                hidden: head_dim,
                eps: config.rms_norm_eps,
            },
        )?;
        if let Some(cache_index) = weights.layer_rope_cache_index[layer_idx] {
            let cos_sin_cache = weights.rope_caches.get(cache_index).ok_or_else(|| {
                ModelError::Backend(format!(
                    "layer {layer_idx}: missing rotary cache index {cache_index}"
                ))
            })?;
            device::rope(
                env.ctx,
                env.stream,
                env.dtype,
                &RopeOp {
                    q: &ws.q,
                    k: &ws.k,
                    positions: positions_buf,
                    cos_sin_cache,
                    num_tokens: tokens,
                    num_q_heads: num_heads,
                    num_kv_heads,
                    head_dim,
                    max_context: env.max_context as u64,
                    rotary_dim: device::to_u32(head_dim, "rotary_dim")?,
                },
            )?;
        }
        let is_sliding = config.layer_types[layer_idx].is_sliding();
        let (write_slots, cache_blocks, metadata, sliding_window) = if is_sliding {
            let layout = env.sliding.as_ref().ok_or_else(|| {
                ModelError::Config(format!(
                    "layer {layer_idx}: sliding KV ring layout is missing"
                ))
            })?;
            let buffers = sliding_buffers.as_ref().ok_or_else(|| {
                ModelError::Config(format!(
                    "layer {layer_idx}: sliding attention buffers are missing"
                ))
            })?;
            let metadata = sliding_metadata.as_ref().ok_or_else(|| {
                ModelError::Config(format!(
                    "layer {layer_idx}: sliding attention metadata is missing"
                ))
            })?;
            (
                buffers.slot_mapping,
                device::to_u64(layout.total_ring_blocks, "sliding ring blocks")?,
                metadata,
                sliding_window_i32,
            )
        } else {
            (
                slot_mapping_buf,
                device::to_u64(env.num_kv_blocks, "num_kv_blocks")?,
                &full_metadata,
                0,
            )
        };
        if env.kv_quant.is_quantized() {
            let quant_kind = env.kv_quant.quant_kind().ok_or_else(|| {
                ModelError::Backend("quantized KV mode has no extension quant kind".to_string())
            })?;
            run_quant_attention(
                env,
                layer,
                ws,
                metadata,
                write_slots,
                tokens,
                cache_blocks,
                num_heads,
                num_kv_heads,
                head_dim,
                sliding_window,
                quant_kind,
            )?;
        } else {
            device::kv_cache_write(
                env.ctx,
                env.stream,
                env.dtype,
                &KvWriteOp {
                    k_cache: &layer.kv_cache.k_cache,
                    v_cache: &layer.kv_cache.v_cache,
                    k: &ws.k,
                    v: &ws.v,
                    slot_mapping: write_slots,
                    num_tokens: tokens,
                    num_kv_blocks: cache_blocks,
                    block_size: env.block_size as u64,
                    num_kv_heads,
                    head_dim,
                },
            )?;
            run_attention(env, layer, ws, metadata, is_decode, sliding_window)?;
        }
        env.ctx
            .sigmoid_mul(
                env.stream,
                &SigmoidMulArgs {
                    value: dense_view(&ws.attn_out, env.dtype, &[tokens, q_dim])?,
                    gate: dense_view(&ws.gate, env.dtype, &[tokens, q_dim])?,
                    out: dense_view(&ws.gated, env.dtype, &[tokens, q_dim])?,
                },
            )
            .map_err(backend_error)?;
        gemm(
            env,
            &ws.gated,
            &layer.o_proj,
            &ws.o_out,
            tokens,
            q_dim,
            hidden,
        )?;
        device::rms_norm(
            env.ctx,
            env.stream,
            env.dtype,
            &RmsNormOp {
                input: &ws.o_out,
                weight: &layer.post_attention_layernorm,
                out: &ws.norm,
                rows: tokens,
                hidden,
                eps: config.post_norm_eps,
            },
        )?;
        device::add(
            env.ctx,
            env.stream,
            env.dtype,
            &AddOp {
                a: &ws.hidden_a,
                b: &ws.norm,
                out: &ws.hidden_b,
                rows: tokens,
                cols: hidden,
            },
        )?;
        device::rms_norm(
            env.ctx,
            env.stream,
            env.dtype,
            &RmsNormOp {
                input: &ws.hidden_b,
                weight: &layer.pre_feedforward_layernorm,
                out: &ws.norm,
                rows: tokens,
                hidden,
                eps: config.rms_norm_eps,
            },
        )?;
        layer.mlp.run(env.ctx, env.stream, env.dtype, |mlp| {
            gemm(
                env,
                &ws.norm,
                &mlp.gate_up,
                &ws.gate_up,
                tokens,
                hidden,
                intermediate * 2,
            )?;
            device::silu_and_mul(
                env.ctx,
                env.stream,
                env.dtype,
                &SiluMulOp {
                    input: &ws.gate_up,
                    out: &ws.mlp_mid,
                    rows: tokens,
                    width: intermediate,
                },
            )?;
            gemm(
                env,
                &ws.mlp_mid,
                &mlp.down,
                &ws.o_out,
                tokens,
                intermediate,
                hidden,
            )
        })?;
        device::rms_norm(
            env.ctx,
            env.stream,
            env.dtype,
            &RmsNormOp {
                input: &ws.o_out,
                weight: &layer.post_feedforward_layernorm,
                out: &ws.norm,
                rows: tokens,
                hidden,
                eps: config.post_norm_eps,
            },
        )?;
        device::add(
            env.ctx,
            env.stream,
            env.dtype,
            &AddOp {
                a: &ws.hidden_b,
                b: &ws.norm,
                out: &ws.hidden_a,
                rows: tokens,
                cols: hidden,
            },
        )?;
        if let Some(taps) = ws.taps.as_ref() {
            capture_layer_tap(
                env.ctx,
                env.stream,
                env.elem_size,
                hidden,
                tokens,
                layer_idx,
                &ws.hidden_a,
                taps,
            )?;
        }
    }

    device::rms_norm(
        env.ctx,
        env.stream,
        env.dtype,
        &RmsNormOp {
            input: &ws.hidden_a,
            weight: &weights.final_norm,
            out: &ws.norm,
            rows: tokens,
            hidden,
            eps: config.rms_norm_eps,
        },
    )?;
    if geometry.all_logits {
        if geometry.tokens > env.verify_capacity {
            return Err(ModelError::InvalidInput(format!(
                "verify token count {} exceeds verify logits capacity {}",
                geometry.tokens, env.verify_capacity
            )));
        }
        let raw = env.verify_logit_raw.ok_or_else(|| {
            ModelError::Backend("verify logits raw buffer is not allocated".to_string())
        })?;
        let out = env.verify_logits.ok_or_else(|| {
            ModelError::Backend("verify logits buffer is not allocated".to_string())
        })?;
        let vocab = config.vocab_size as u64;
        gemm(env, &ws.norm, &weights.lm_head, raw, tokens, hidden, vocab)?;
        return apply_logit_softcap(env, raw, out, tokens, vocab);
    }
    let row_bytes = hidden
        .checked_mul(env.elem_size)
        .ok_or_else(|| ModelError::Backend("hidden row bytes overflow".to_string()))?;
    let last_offset = tokens
        .checked_sub(1)
        .and_then(|row| row.checked_mul(row_bytes))
        .ok_or_else(|| ModelError::Backend("last hidden offset overflows".to_string()))?;
    env.ctx
        .copy_d2d(
            env.stream,
            &ws.last_hidden,
            0,
            &ws.norm,
            last_offset,
            row_bytes,
        )
        .map_err(backend_error)?;
    let vocab = config.vocab_size as u64;
    gemm(
        env,
        &ws.last_hidden,
        &weights.lm_head,
        &ws.logit_raw,
        1,
        hidden,
        vocab,
    )?;
    apply_logit_softcap(env, &ws.logit_raw, logits, 1, vocab)
}

struct SlidingAttentionBuffers<'a> {
    slot_mapping: &'a Buffer,
    block_table: &'a Buffer,
    seq_lens: &'a Buffer,
    max_blocks: usize,
    total_blocks: u64,
}

pub(crate) struct AttentionMetadata<'a> {
    pub(crate) block_table: &'a Buffer,
    pub(crate) seq_lens: &'a Buffer,
    pub(crate) query_lens: Option<&'a Buffer>,
    pub(crate) tokens: u64,
    pub(crate) num_seqs: u64,
    pub(crate) max_blocks: u64,
    pub(crate) cache_blocks: u64,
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

fn gemm(
    env: &ForwardEnv<'_>,
    input: &Buffer,
    weight: &kestrel_backend::PreparedWeight,
    out: &Buffer,
    rows: u64,
    input_width: u64,
    output_width: u64,
) -> Result<(), ModelError> {
    device::gemm(
        env.ctx,
        env.stream,
        env.dtype,
        &LinearOp {
            input,
            weight,
            bias: None,
            out,
            rows,
            input_width,
            output_width,
        },
    )
}

pub(crate) fn dense_view<'a>(
    buffer: &'a Buffer,
    dtype: u32,
    shape: &[u64],
) -> Result<TensorView<'a>, ModelError> {
    TensorView::dense(buffer, dtype, shape).map_err(backend_error)
}
