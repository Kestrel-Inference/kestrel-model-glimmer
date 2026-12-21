// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer dense hybrid text forward: sliding-window / full-NoPE
//! attention, centered RMSNorms, sigmoid output gating, SwiGLU MLP, and
//! host-side tanh logit softcapping.

use kestrel_backend::{Buffer, Context, SigmoidMulArgs, Stream, TensorView};
use kestrel_backend_abi::KESTREL_DTYPE_INT32;
use kestrel_model_glimmer_ext::GlimmerOps;
use kestrel_models::ModelError;
use kestrel_models::device::{self, AddOp, EmbeddingOp, LinearOp, RmsNormOp, RopeOp, SiluMulOp};
use kestrel_models::error::backend_error;
use kestrel_vision_ext::{ScatterEmbedArgs, VisionOps};

use crate::config::GlimmerConfig;
mod attention;
mod quant;
use crate::inputs::PreparedInputs;
use crate::kv_layout::SlidingKvLayout;
use crate::kv_quant::GlimmerKvQuant;
use crate::model::GlimmerForwardGeometry;
use crate::taps::{TapWorkspace, capture_layer_tap};
use crate::weights::{GlimmerLayerWeights, GlimmerWeights};
use attention::AttentionPlan;
use quant::apply_logit_softcap;

pub(crate) struct Workspace {
    pub(crate) token_capacity: usize,
    hidden_a: Buffer,
    pub(crate) hidden_b: Buffer,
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
    /// Includes last_hidden, logit_raw and the model's output logits. Tap rows
    /// belong to the optional draft budget.
    pub(crate) fn planned_bytes(
        text: &crate::config::GlimmerTextConfig,
        tokens: usize,
        elem_size: u64,
    ) -> Result<u64, ModelError> {
        let hidden = text.hidden_size as u128;
        let row = 4 * hidden
            + 5 * text.q_dim() as u128
            + 3 * text.kv_dim() as u128
            + 3 * text.intermediate_size as u128;
        let tail = hidden + 2 * text.vocab_size as u128;
        row.checked_mul(tokens as u128)
            .and_then(|v| v.checked_add(tail))
            .and_then(|v| u64::try_from(v).ok())
            .and_then(|v| v.checked_mul(elem_size))
            .ok_or_else(|| ModelError::Config("Glimmer forward workspace overflows".into()))
    }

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
    pub(crate) stages: Option<&'a crate::engine::profile::Stages>,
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
    pub(crate) logits: &'a Buffer,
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

pub(crate) fn run_forward_prepared(
    env: &ForwardEnv<'_>,
    weights: &GlimmerWeights,
    ws: &Workspace,
    inputs: &PreparedInputs,
    geometry: GlimmerForwardGeometry,
    media: Option<MediaScatterDevice<'_>>,
) -> Result<(), ModelError> {
    let phase =
        crate::engine::profile::phase(geometry.is_decode, geometry.all_logits, geometry.tokens);
    let mut timer = env
        .stages
        .map(|sink| {
            crate::engine::profile::StageTimer::start(
                sink,
                env.stream,
                phase,
                geometry.tokens as u64,
            )
        })
        .transpose()?;
    let mut boundary = |layer, name| {
        if let Some(t) = &mut timer {
            t.mark(layer, name)
        } else {
            Ok(())
        }
    };
    let attention = AttentionPlan::prepare(env, inputs, geometry)?;
    let tokens = attention.full.tokens;
    embed(env, weights, ws, &inputs.token_ids, tokens, media)?;
    boundary(None, "embedding")?;
    for (index, layer) in weights.layers.iter().enumerate() {
        let mut mark = |name| boundary(Some(index), name);
        let metadata =
            attention.for_layer(index, env.config.text.layer_types[index].is_sliding())?;
        project_qkv(env, layer, ws, tokens)?;
        mark("qkv")?;
        apply_rotary(env, weights, ws, index, &inputs.positions, tokens)?;
        mark("rope")?;
        metadata.attend(env, layer, ws)?;
        mark(if env.config.text.layer_types[index].is_sliding() {
            "sliding_attention"
        } else {
            "full_attention"
        })?;
        gate_attention(env, layer, ws, tokens)?;
        mark("attention_output")?;
        feed_forward(env, layer, ws, tokens, &mut mark)?;
        mark("mlp_residual")?;
        if let Some(taps) = ws.taps.as_ref() {
            capture_layer_tap(env, tokens, index, &ws.hidden_a, taps)?;
        }
    }
    project_logits(env, weights, ws, geometry, tokens)?;
    boundary(None, "logits")
}

fn embed(
    env: &ForwardEnv<'_>,
    weights: &GlimmerWeights,
    ws: &Workspace,
    token_ids_buf: &Buffer,
    tokens: u64,
    media: Option<MediaScatterDevice<'_>>,
) -> Result<(), ModelError> {
    let config = &env.config.text;
    let hidden = config.hidden_size as u64;
    if let crate::weights::Embedding::Device(weight) = &weights.embed {
        device::embedding_lookup(
            env.ctx,
            env.stream,
            env.dtype,
            &EmbeddingOp {
                weight,
                token_ids: token_ids_buf,
                out: &ws.hidden_b,
                rows: tokens,
                hidden,
            },
        )?;
    }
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

    Ok(())
}

fn project_qkv(
    env: &ForwardEnv<'_>,
    layer: &GlimmerLayerWeights,
    ws: &Workspace,
    tokens: u64,
) -> Result<(), ModelError> {
    let config = &env.config.text;
    let hidden = config.hidden_size as u64;
    let q_dim = config.q_dim() as u64;
    let kv_dim = config.kv_dim() as u64;
    let head_dim = config.head_dim as u64;
    let num_heads = config.num_attention_heads as u64;
    let num_kv_heads = config.num_key_value_heads as u64;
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
    device::gemm(
        env.ctx,
        env.stream,
        env.dtype,
        &LinearOp {
            input: &ws.norm,
            weight: &layer.q_proj,
            bias: None,
            out: &ws.q_raw,
            rows: tokens,
            input_width: hidden,
            output_width: q_dim,
        },
    )?;
    device::gemm(
        env.ctx,
        env.stream,
        env.dtype,
        &LinearOp {
            input: &ws.norm,
            weight: &layer.k_proj,
            bias: None,
            out: &ws.k_raw,
            rows: tokens,
            input_width: hidden,
            output_width: kv_dim,
        },
    )?;
    device::gemm(
        env.ctx,
        env.stream,
        env.dtype,
        &LinearOp {
            input: &ws.norm,
            weight: &layer.v_proj,
            bias: None,
            out: &ws.v,
            rows: tokens,
            input_width: hidden,
            output_width: kv_dim,
        },
    )?;
    device::gemm(
        env.ctx,
        env.stream,
        env.dtype,
        &LinearOp {
            input: &ws.norm,
            weight: &layer.attn_gate_proj,
            bias: None,
            out: &ws.gate,
            rows: tokens,
            input_width: hidden,
            output_width: q_dim,
        },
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
    Ok(())
}

fn apply_rotary(
    env: &ForwardEnv<'_>,
    weights: &GlimmerWeights,
    ws: &Workspace,
    layer_idx: usize,
    positions_buf: &Buffer,
    tokens: u64,
) -> Result<(), ModelError> {
    let config = &env.config.text;
    let head_dim = config.head_dim as u64;
    let num_heads = config.num_attention_heads as u64;
    let num_kv_heads = config.num_key_value_heads as u64;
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
    Ok(())
}

fn gate_attention(
    env: &ForwardEnv<'_>,
    layer: &GlimmerLayerWeights,
    ws: &Workspace,
    tokens: u64,
) -> Result<(), ModelError> {
    let config = &env.config.text;
    let hidden = config.hidden_size as u64;
    let q_dim = config.q_dim() as u64;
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
    device::gemm(
        env.ctx,
        env.stream,
        env.dtype,
        &LinearOp {
            input: &ws.gated,
            weight: &layer.o_proj,
            bias: None,
            out: &ws.o_out,
            rows: tokens,
            input_width: q_dim,
            output_width: hidden,
        },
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
    Ok(())
}

fn feed_forward(
    env: &ForwardEnv<'_>,
    layer: &GlimmerLayerWeights,
    ws: &Workspace,
    tokens: u64,
    mark: &mut impl FnMut(&'static str) -> Result<(), ModelError>,
) -> Result<(), ModelError> {
    let config = &env.config.text;
    let hidden = config.hidden_size as u64;
    let intermediate = config.intermediate_size as u64;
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
    mark("mlp_norm")?;
    layer.mlp.run(env.ctx, env.stream, env.dtype, |mlp| {
        if !layer.mlp.is_resident() {
            mark("mlp_upload")?;
        }
        device::gemm(
            env.ctx,
            env.stream,
            env.dtype,
            &LinearOp {
                input: &ws.norm,
                weight: &mlp.gate_up,
                bias: None,
                out: &ws.gate_up,
                rows: tokens,
                input_width: hidden,
                output_width: intermediate * 2,
            },
        )?;
        mark("mlp_gate_up")?;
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
        mark("mlp_activation")?;
        device::gemm(
            env.ctx,
            env.stream,
            env.dtype,
            &LinearOp {
                input: &ws.mlp_mid,
                weight: &mlp.down,
                bias: None,
                out: &ws.o_out,
                rows: tokens,
                input_width: intermediate,
                output_width: hidden,
            },
        )
    })?;
    mark("mlp_down")?;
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
    Ok(())
}

fn project_logits(
    env: &ForwardEnv<'_>,
    weights: &GlimmerWeights,
    ws: &Workspace,
    geometry: GlimmerForwardGeometry,
    tokens: u64,
) -> Result<(), ModelError> {
    let config = &env.config.text;
    let hidden = config.hidden_size as u64;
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
        device::gemm(
            env.ctx,
            env.stream,
            env.dtype,
            &LinearOp {
                input: &ws.norm,
                weight: &weights.lm_head,
                bias: None,
                out: raw,
                rows: tokens,
                input_width: hidden,
                output_width: vocab,
            },
        )?;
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
    device::gemm(
        env.ctx,
        env.stream,
        env.dtype,
        &LinearOp {
            input: &ws.last_hidden,
            weight: &weights.lm_head,
            bias: None,
            out: &ws.logit_raw,
            rows: 1,
            input_width: hidden,
            output_width: vocab,
        },
    )?;
    apply_logit_softcap(env, &ws.logit_raw, env.logits, 1, vocab)
}

pub(crate) fn dense_view<'a>(
    buffer: &'a Buffer,
    dtype: u32,
    shape: &[u64],
) -> Result<TensorView<'a>, ModelError> {
    TensorView::dense(buffer, dtype, shape).map_err(backend_error)
}
