// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer official HF weight layout and prepared-weight loader.
//!
//! Official text tensors live under `model.language_model.*` with a separate
//! `lm_head.weight` (`tie_word_embeddings=false`). Loader transforms:
//! - centered RMSNorm weights (`x * rsqrt(var+eps) * (1 + weight)`) are
//!   prepared as `1 + weight` so the generic `rms_norm` kernel matches;
//! - weightless QK-norm is prepared as two vector weights: `qk_scale_factor`
//!   for queries (applied after the scaleless normalization) and `1.0` for
//!   keys, with `rms_norm_eps`; flattened `[tokens*heads, head_dim]` rows use
//!   the rank-2 backend kernel;
//! - MLP `gate_proj` and `up_proj` are fused row-wise into `[2*intermediate,
//!   hidden]` so one GEMM feeds `silu_and_mul` with per-row `[gate | up]`.

use std::collections::BTreeMap;

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream, WeightView};
use kestrel_backend_abi::KESTREL_ERR_UNSUPPORTED;
use kestrel_models::ModelError;
use kestrel_models::device;
use kestrel_models::error::{backend_error, weight_error};
use kestrel_weights::{
    W4_GROUP_SIZE, WeightReader, encode_f32_values, quantize_w4_group32, quantize_w8_per_channel,
};

use crate::config::{GlimmerConfig, GlimmerTextConfig};
use crate::kv_layout::SlidingKvLayout;
use crate::kv_quant::GlimmerKvQuant;

const LANGUAGE_PREFIX: &str = "model.language_model.";
const DENSE_QUANT_ENV: &str = "KESTREL_DENSE_QUANT";

mod quant;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub shape: Vec<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerTensorSpecs {
    pub input_layernorm: TensorSpec,
    pub post_attention_layernorm: TensorSpec,
    pub pre_feedforward_layernorm: TensorSpec,
    pub post_feedforward_layernorm: TensorSpec,
    pub q_proj: TensorSpec,
    pub k_proj: TensorSpec,
    pub v_proj: TensorSpec,
    pub o_proj: TensorSpec,
    pub attn_gate_proj: TensorSpec,
    pub mlp_gate_proj: TensorSpec,
    pub mlp_up_proj: TensorSpec,
    pub mlp_down_proj: TensorSpec,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelTensorSpecs {
    pub embed: TensorSpec,
    pub final_norm: TensorSpec,
    pub lm_head: TensorSpec,
    pub layers: Vec<LayerTensorSpecs>,
}

pub fn model_tensor_specs(config: &GlimmerTextConfig) -> ModelTensorSpecs {
    let hidden = config.hidden_size as u64;
    let intermediate = config.intermediate_size as u64;
    let vocab = config.vocab_size as u64;
    let q_dim = config.q_dim() as u64;
    let kv_dim = config.kv_dim() as u64;
    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for index in 0..config.num_hidden_layers {
        let base = format!("{LANGUAGE_PREFIX}layers.{index}");
        layers.push(LayerTensorSpecs {
            input_layernorm: TensorSpec {
                name: format!("{base}.input_layernorm.weight"),
                shape: vec![hidden],
            },
            post_attention_layernorm: TensorSpec {
                name: format!("{base}.post_attention_layernorm.weight"),
                shape: vec![hidden],
            },
            pre_feedforward_layernorm: TensorSpec {
                name: format!("{base}.pre_feedforward_layernorm.weight"),
                shape: vec![hidden],
            },
            post_feedforward_layernorm: TensorSpec {
                name: format!("{base}.post_feedforward_layernorm.weight"),
                shape: vec![hidden],
            },
            q_proj: TensorSpec {
                name: format!("{base}.self_attn.q_proj.weight"),
                shape: vec![q_dim, hidden],
            },
            k_proj: TensorSpec {
                name: format!("{base}.self_attn.k_proj.weight"),
                shape: vec![kv_dim, hidden],
            },
            v_proj: TensorSpec {
                name: format!("{base}.self_attn.v_proj.weight"),
                shape: vec![kv_dim, hidden],
            },
            o_proj: TensorSpec {
                name: format!("{base}.self_attn.o_proj.weight"),
                shape: vec![hidden, q_dim],
            },
            attn_gate_proj: TensorSpec {
                name: format!("{base}.self_attn.gate_proj.weight"),
                shape: vec![q_dim, hidden],
            },
            mlp_gate_proj: TensorSpec {
                name: format!("{base}.mlp.gate_proj.weight"),
                shape: vec![intermediate, hidden],
            },
            mlp_up_proj: TensorSpec {
                name: format!("{base}.mlp.up_proj.weight"),
                shape: vec![intermediate, hidden],
            },
            mlp_down_proj: TensorSpec {
                name: format!("{base}.mlp.down_proj.weight"),
                shape: vec![hidden, intermediate],
            },
        });
    }
    ModelTensorSpecs {
        embed: TensorSpec {
            name: format!("{LANGUAGE_PREFIX}embed_tokens.weight"),
            shape: vec![vocab, hidden],
        },
        final_norm: TensorSpec {
            name: format!("{LANGUAGE_PREFIX}norm.weight"),
            shape: vec![hidden],
        },
        lm_head: TensorSpec {
            name: "lm_head.weight".to_string(),
            shape: vec![vocab, hidden],
        },
        layers,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GlimmerWeightQuant {
    #[default]
    Dense,
    W4Group32,
    W8PerChannel,
}

impl GlimmerWeightQuant {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value.trim().to_ascii_lowercase().as_str() {
            "none" | "dense" | "off" => Ok(Self::Dense),
            "w4" | "int4" | "group32" => Ok(Self::W4Group32),
            "w8" | "int8" | "per_channel" => Ok(Self::W8PerChannel),
            other => Err(format!(
                "unknown Glimmer weight quantization '{other}' (expected none, w4, or w8)"
            )),
        }
    }

    /// Reads `KESTREL_DENSE_QUANT` during load (never on a hot path).
    pub fn from_env() -> Result<Option<Self>, ModelError> {
        let Some(raw) = std::env::var_os(DENSE_QUANT_ENV) else {
            return Ok(None);
        };
        let text = raw
            .to_str()
            .ok_or_else(|| ModelError::Config(format!("{DENSE_QUANT_ENV} is not valid UTF-8")))?;
        Self::parse(text).map(Some).map_err(ModelError::Config)
    }
}

pub(crate) struct LayerKvCache {
    pub(crate) k_cache: Buffer,
    pub(crate) v_cache: Buffer,
}

pub(crate) struct GlimmerLayerWeights {
    pub(crate) input_layernorm: Buffer,
    pub(crate) post_attention_layernorm: Buffer,
    pub(crate) pre_feedforward_layernorm: Buffer,
    pub(crate) post_feedforward_layernorm: Buffer,
    pub(crate) q_proj: PreparedWeight,
    pub(crate) k_proj: PreparedWeight,
    pub(crate) v_proj: PreparedWeight,
    pub(crate) o_proj: PreparedWeight,
    pub(crate) attn_gate_proj: PreparedWeight,
    pub(crate) mlp_gate_up: PreparedWeight,
    pub(crate) mlp_down_proj: PreparedWeight,
    pub(crate) q_norm: Buffer,
    pub(crate) k_norm: Buffer,
    pub(crate) kv_cache: LayerKvCache,
}

pub(crate) struct GlimmerWeights {
    pub(crate) embed: PreparedWeight,
    pub(crate) final_norm: Buffer,
    pub(crate) lm_head: PreparedWeight,
    pub(crate) embed_norm_ones: Buffer,
    pub(crate) layers: Vec<GlimmerLayerWeights>,
    pub(crate) rope_caches: Vec<Buffer>,
    pub(crate) layer_rope_cache_index: Vec<Option<usize>>,
}

pub(crate) struct LoadSettings<'a> {
    pub(crate) config: &'a GlimmerConfig,
    pub(crate) compute_dtype: u32,
    pub(crate) elem_size: u64,
    pub(crate) max_context: usize,
    pub(crate) block_size: usize,
    pub(crate) num_kv_blocks: usize,
    /// Fixed sliding-ring layout, present when the model has sliding layers.
    pub(crate) sliding: Option<SlidingKvLayout>,
    pub(crate) quant: GlimmerWeightQuant,
    pub(crate) kv_quant: GlimmerKvQuant,
}

pub(crate) fn load_weights(
    ctx: &Context,
    stream: &Stream,
    reader: &WeightReader,
    settings: &LoadSettings<'_>,
) -> Result<GlimmerWeights, ModelError> {
    let preparer = MatrixPreparer {
        ctx,
        reader,
        compute_dtype: settings.compute_dtype,
        quant: settings.quant,
    };
    let specs = model_tensor_specs(&settings.config.text);
    let hidden = settings.config.text.hidden_size;
    let embed = preparer.prepare_matrix(&specs.embed)?;
    let lm_head = preparer.prepare_matrix(&specs.lm_head)?;
    let final_norm = load_vector_weight(
        ctx,
        stream,
        reader,
        &specs.final_norm,
        settings.compute_dtype,
        false,
    )?;
    let embed_norm_ones = load_constant_vector(
        ctx,
        stream,
        settings.compute_dtype,
        hidden,
        1.0,
        "embed_norm",
    )?;

    let unique_thetas = settings.config.text.unique_rope_thetas();
    let mut theta_index = BTreeMap::new();
    for (index, theta) in unique_thetas.iter().enumerate() {
        theta_index.insert(theta.to_bits(), index);
    }
    let mut rope_caches = Vec::with_capacity(unique_thetas.len());
    for &theta in &unique_thetas {
        let values =
            rotary_cache_values(settings.max_context, settings.config.text.head_dim, theta)?;
        let bytes = device::f32s_to_ne_bytes(&values);
        rope_caches.push(device::upload_bytes(ctx, stream, &bytes)?);
    }

    let mut layers = Vec::with_capacity(settings.config.text.num_hidden_layers);
    let mut layer_rope_cache_index = Vec::with_capacity(settings.config.text.num_hidden_layers);
    for (layer_idx, layer_specs) in specs.layers.iter().enumerate() {
        let input_layernorm = load_vector_weight(
            ctx,
            stream,
            reader,
            &layer_specs.input_layernorm,
            settings.compute_dtype,
            true,
        )
        .map_err(|error| layer_error(layer_idx, error))?;
        let post_attention_layernorm = load_vector_weight(
            ctx,
            stream,
            reader,
            &layer_specs.post_attention_layernorm,
            settings.compute_dtype,
            true,
        )
        .map_err(|error| layer_error(layer_idx, error))?;
        let pre_feedforward_layernorm = load_vector_weight(
            ctx,
            stream,
            reader,
            &layer_specs.pre_feedforward_layernorm,
            settings.compute_dtype,
            true,
        )
        .map_err(|error| layer_error(layer_idx, error))?;
        let post_feedforward_layernorm = load_vector_weight(
            ctx,
            stream,
            reader,
            &layer_specs.post_feedforward_layernorm,
            settings.compute_dtype,
            true,
        )
        .map_err(|error| layer_error(layer_idx, error))?;
        let q_proj = preparer
            .prepare_matrix(&layer_specs.q_proj)
            .map_err(|error| layer_error(layer_idx, error))?;
        let k_proj = preparer
            .prepare_matrix(&layer_specs.k_proj)
            .map_err(|error| layer_error(layer_idx, error))?;
        let v_proj = preparer
            .prepare_matrix(&layer_specs.v_proj)
            .map_err(|error| layer_error(layer_idx, error))?;
        let o_proj = preparer
            .prepare_matrix(&layer_specs.o_proj)
            .map_err(|error| layer_error(layer_idx, error))?;
        let attn_gate_proj = preparer
            .prepare_matrix(&layer_specs.attn_gate_proj)
            .map_err(|error| layer_error(layer_idx, error))?;
        let mlp_gate_up = preparer
            .prepare_gate_up(&layer_specs.mlp_gate_proj, &layer_specs.mlp_up_proj)
            .map_err(|error| layer_error(layer_idx, error))?;
        let mlp_down_proj = preparer
            .prepare_matrix(&layer_specs.mlp_down_proj)
            .map_err(|error| layer_error(layer_idx, error))?;
        let head_dim = settings.config.text.head_dim;
        let q_norm = load_constant_vector(
            ctx,
            stream,
            settings.compute_dtype,
            head_dim,
            settings.config.text.qk_scale_factor,
            "q_norm",
        )
        .map_err(|error| layer_error(layer_idx, error))?;
        let k_norm =
            load_constant_vector(ctx, stream, settings.compute_dtype, head_dim, 1.0, "k_norm")
                .map_err(|error| layer_error(layer_idx, error))?;
        let cache_blocks = if settings.config.text.layer_types[layer_idx].is_sliding() {
            let layout = settings.sliding.ok_or_else(|| {
                ModelError::Config(format!(
                    "layer {layer_idx}: sliding KV ring layout is missing"
                ))
            })?;
            layout.total_ring_blocks
        } else {
            settings.num_kv_blocks
        };
        let cache_shape = [
            cache_blocks as u64,
            settings.block_size as u64,
            settings.config.text.num_key_value_heads as u64,
            head_dim as u64,
        ];
        let k_cache = allocate_kv_cache(
            ctx,
            settings.kv_quant,
            settings.elem_size,
            cache_blocks,
            settings.block_size,
            settings.config.text.num_key_value_heads,
            head_dim,
            &cache_shape,
        )
        .map_err(|error| layer_error(layer_idx, error))?;
        let v_cache = allocate_kv_cache(
            ctx,
            settings.kv_quant,
            settings.elem_size,
            cache_blocks,
            settings.block_size,
            settings.config.text.num_key_value_heads,
            head_dim,
            &cache_shape,
        )
        .map_err(|error| layer_error(layer_idx, error))?;
        let theta = settings.config.text.layer_rope_theta[layer_idx];
        let cache_index = if theta > 0.0 {
            theta_index.get(&theta.to_bits()).copied()
        } else {
            None
        };
        if theta > 0.0 && cache_index.is_none() {
            return Err(ModelError::Config(format!(
                "layer {layer_idx}: missing rotary cache for theta {theta}"
            )));
        }
        layers.push(GlimmerLayerWeights {
            input_layernorm,
            post_attention_layernorm,
            pre_feedforward_layernorm,
            post_feedforward_layernorm,
            q_proj,
            k_proj,
            v_proj,
            o_proj,
            attn_gate_proj,
            mlp_gate_up,
            mlp_down_proj,
            q_norm,
            k_norm,
            kv_cache: LayerKvCache { k_cache, v_cache },
        });
        layer_rope_cache_index.push(cache_index);
    }
    stream.sync().map_err(backend_error)?;
    Ok(GlimmerWeights {
        embed,
        final_norm,
        lm_head,
        embed_norm_ones,
        layers,
        rope_caches,
        layer_rope_cache_index,
    })
}

fn layer_error(layer_idx: usize, error: ModelError) -> ModelError {
    match error {
        ModelError::Config(_) | ModelError::Unsupported(_) => error,
        other => ModelError::Weights(format!("layer {layer_idx}: {other}")),
    }
}

#[allow(clippy::too_many_arguments)]
fn allocate_kv_cache(
    ctx: &Context,
    kv_quant: GlimmerKvQuant,
    elem_size: u64,
    cache_blocks: usize,
    block_size: usize,
    num_kv_heads: usize,
    head_dim: usize,
    dense_shape: &[u64],
) -> Result<Buffer, ModelError> {
    if kv_quant.is_quantized() {
        let bytes = kv_quant.kv_cache_tensor_bytes(
            head_dim,
            num_kv_heads,
            cache_blocks,
            block_size,
            elem_size,
        )?;
        ctx.alloc_buffer(bytes).map_err(backend_error)
    } else {
        device::alloc_shape(ctx, dense_shape, elem_size)
    }
}

struct MatrixPreparer<'a> {
    ctx: &'a Context,
    reader: &'a WeightReader,
    compute_dtype: u32,
    quant: GlimmerWeightQuant,
}

impl MatrixPreparer<'_> {
    fn prepare_matrix(&self, spec: &TensorSpec) -> Result<PreparedWeight, ModelError> {
        if let Some(prepared) = self.prepare_quant_matrix(spec)? {
            return Ok(prepared);
        }
        let values = read_matrix_values(self.reader, spec)?;
        self.prepare_f32_matrix(&spec.name, &spec.shape, &values)
    }

    fn prepare_gate_up(
        &self,
        gate: &TensorSpec,
        up: &TensorSpec,
    ) -> Result<PreparedWeight, ModelError> {
        if gate.shape.len() != 2 || up.shape != gate.shape {
            return Err(ModelError::Weights(format!(
                "MLP gate/up shape mismatch: {:?} vs {:?}",
                gate.shape, up.shape
            )));
        }
        if let Some(prepared) = self.prepare_quant_gate_up(gate, up)? {
            return Ok(prepared);
        }
        let gate_values = read_matrix_values(self.reader, gate)?;
        let up_values = read_matrix_values(self.reader, up)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(gate_values.len() + up_values.len())
            .map_err(|_| ModelError::Weights("failed to allocate fused MLP weights".to_string()))?;
        values.extend_from_slice(&gate_values);
        values.extend_from_slice(&up_values);
        let shape = vec![gate.shape[0] * 2, gate.shape[1]];
        let label = format!("{}+{}", gate.name, up.name);
        self.prepare_f32_matrix(&label, &shape, &values)
    }

    fn prepare_f32_matrix(
        &self,
        label: &str,
        shape: &[u64],
        values: &[f32],
    ) -> Result<PreparedWeight, ModelError> {
        if shape.len() != 2 {
            return Err(ModelError::Weights(format!(
                "weight '{label}' must be rank 2, got {shape:?}"
            )));
        }
        let expected = shape[0]
            .checked_mul(shape[1])
            .and_then(|count| usize::try_from(count).ok())
            .ok_or_else(|| ModelError::Weights(format!("weight '{label}' size overflows")))?;
        if values.len() != expected {
            return Err(ModelError::Weights(format!(
                "weight '{label}' has {} values, expected shape {shape:?}",
                values.len()
            )));
        }
        match self.quant {
            GlimmerWeightQuant::Dense => {
                let bytes = encode_f32_values(values, self.compute_dtype).map_err(weight_error)?;
                let view = WeightView::host(self.compute_dtype, shape, &bytes)
                    .map_err(|error| ModelError::Weights(format!("weight '{label}': {error}")))?;
                self.ctx.prepare_weight(&view).map_err(backend_error)
            }
            GlimmerWeightQuant::W4Group32 => {
                if !shape[1].is_multiple_of(W4_GROUP_SIZE) {
                    return Err(ModelError::Unsupported(format!(
                        "weight '{label}' columns {} are not divisible by {W4_GROUP_SIZE} for INT4 quantization",
                        shape[1]
                    )));
                }
                let (data, scales) =
                    quantize_w4_group32(values, shape[0], shape[1], label).map_err(weight_error)?;
                let view = WeightView::host_block_scaled_int4(shape, &data, &scales, 32)
                    .map_err(|error| ModelError::Weights(format!("weight '{label}': {error}")))?;
                prepare_or_unsupported(self.ctx, &view, label)
            }
            GlimmerWeightQuant::W8PerChannel => {
                let (data, scales) = quantize_w8_per_channel(values, shape[0], shape[1], label)
                    .map_err(weight_error)?;
                let view = WeightView::host_per_channel_int8(shape, &data, &scales)
                    .map_err(|error| ModelError::Weights(format!("weight '{label}': {error}")))?;
                prepare_or_unsupported(self.ctx, &view, label)
            }
        }
    }
}

fn prepare_or_unsupported(
    ctx: &Context,
    view: &WeightView<'_>,
    label: &str,
) -> Result<PreparedWeight, ModelError> {
    match ctx.prepare_weight(view) {
        Ok(weight) => Ok(weight),
        Err(error) => Err(match error {
            kestrel_backend::BackendError::Status { code, .. }
                if code == KESTREL_ERR_UNSUPPORTED =>
            {
                ModelError::Unsupported(format!(
                    "backend does not support quantized prepared weight '{label}'"
                ))
            }
            other => backend_error(other),
        }),
    }
}

fn read_matrix_values(reader: &WeightReader, spec: &TensorSpec) -> Result<Vec<f32>, ModelError> {
    verify_shape(reader, &spec.name, &spec.shape)?;
    reader.read_f32(&spec.name).map_err(weight_error)
}

fn verify_shape(reader: &WeightReader, name: &str, expected: &[u64]) -> Result<(), ModelError> {
    let shape = reader.shape(name).map_err(weight_error)?;
    if shape != expected {
        return Err(ModelError::Weights(format!(
            "tensor '{name}' has shape {shape:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

fn load_vector_weight(
    ctx: &Context,
    stream: &Stream,
    reader: &WeightReader,
    spec: &TensorSpec,
    compute_dtype: u32,
    centered: bool,
) -> Result<Buffer, ModelError> {
    verify_shape(reader, &spec.name, &spec.shape)?;
    let mut values = reader.read_f32(&spec.name).map_err(weight_error)?;
    if centered {
        for value in &mut values {
            *value += 1.0;
        }
    }
    let bytes = encode_f32_values(&values, compute_dtype).map_err(weight_error)?;
    device::upload_bytes(ctx, stream, &bytes)
}

fn load_constant_vector(
    ctx: &Context,
    stream: &Stream,
    compute_dtype: u32,
    length: usize,
    value: f32,
    label: &str,
) -> Result<Buffer, ModelError> {
    if length == 0 {
        return Err(ModelError::Config(format!(
            "{label} vector length must be positive"
        )));
    }
    let values = vec![value; length];
    let bytes = encode_f32_values(&values, compute_dtype).map_err(weight_error)?;
    device::upload_bytes(ctx, stream, &bytes)
}

pub(crate) fn rotary_cache_values(
    max_context: usize,
    head_dim: usize,
    rope_theta: f64,
) -> Result<Vec<f32>, ModelError> {
    if max_context == 0 {
        return Err(ModelError::Config(
            "max_context must be positive for rotary cache".to_string(),
        ));
    }
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return Err(ModelError::Config(format!(
            "head_dim {head_dim} must be a positive even integer"
        )));
    }
    if !rope_theta.is_finite() || rope_theta <= 0.0 {
        return Err(ModelError::Config(
            "rope_theta must be finite and positive".to_string(),
        ));
    }
    let half = head_dim / 2;
    let total = max_context
        .checked_mul(head_dim)
        .ok_or_else(|| ModelError::Backend("rotary cache size overflows".to_string()))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(total)
        .map_err(|_| ModelError::Backend("failed to allocate rotary cache".to_string()))?;
    values.resize(total, 0.0_f32);
    let mut inv_freq = Vec::with_capacity(half);
    for index in 0..half {
        let exponent = -2.0 * index as f64 / head_dim as f64;
        inv_freq.push(rope_theta.powf(exponent));
    }
    for position in 0..max_context {
        let start = position * head_dim;
        let row = &mut values[start..start + head_dim];
        let position_f64 = position as f64;
        for (index, &frequency) in inv_freq.iter().enumerate() {
            let angle = position_f64 * frequency;
            row[index] = angle.cos() as f32;
            row[half + index] = angle.sin() as f32;
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::{GlimmerWeightQuant, model_tensor_specs, rotary_cache_values};
    use crate::config::GlimmerConfig;

    const OFFICIAL_CONFIG: &str = include_str!("../tests/fixtures/glimmer_official_config.json");

    #[test]
    fn official_tensor_layout_uses_hf_language_model_prefix() {
        let config = GlimmerConfig::from_json_str(OFFICIAL_CONFIG).expect("official config");
        let specs = model_tensor_specs(&config.text);
        assert_eq!(specs.embed.name, "model.language_model.embed_tokens.weight");
        assert_eq!(specs.embed.shape, vec![202_048, 6_656]);
        assert_eq!(specs.final_norm.name, "model.language_model.norm.weight");
        assert_eq!(specs.final_norm.shape, vec![6_656]);
        assert_eq!(specs.lm_head.name, "lm_head.weight");
        assert_eq!(specs.lm_head.shape, vec![202_048, 6_656]);
        assert_eq!(specs.layers.len(), 52);
        let layer = &specs.layers[0];
        assert_eq!(
            layer.input_layernorm.name,
            "model.language_model.layers.0.input_layernorm.weight"
        );
        assert_eq!(
            layer.q_proj.name,
            "model.language_model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(layer.q_proj.shape, vec![4096, 6656]);
        assert_eq!(layer.k_proj.shape, vec![256, 6656]);
        assert_eq!(layer.o_proj.shape, vec![6656, 4096]);
        assert_eq!(
            layer.attn_gate_proj.name,
            "model.language_model.layers.0.self_attn.gate_proj.weight"
        );
        assert_eq!(layer.mlp_gate_proj.shape, vec![19_968, 6_656]);
        assert_eq!(layer.mlp_down_proj.shape, vec![6_656, 19_968]);
        assert_eq!(
            specs.layers[51].post_feedforward_layernorm.name,
            "model.language_model.layers.51.post_feedforward_layernorm.weight"
        );
    }

    #[test]
    fn quant_parser_accepts_supported_names() {
        assert_eq!(
            GlimmerWeightQuant::parse("none"),
            Ok(GlimmerWeightQuant::Dense)
        );
        assert_eq!(
            GlimmerWeightQuant::parse(" W8 "),
            Ok(GlimmerWeightQuant::W8PerChannel)
        );
        assert_eq!(
            GlimmerWeightQuant::parse("int4"),
            Ok(GlimmerWeightQuant::W4Group32)
        );
        assert!(GlimmerWeightQuant::parse("fp8").is_err());
    }

    #[test]
    fn rotary_cache_matches_hf_default_rope_theta_layout() {
        let values = rotary_cache_values(2, 4, 100.0).expect("cache");
        assert_eq!(values.len(), 8);
        // Row 0: position 0 => cos = [1, 1], sin = [0, 0].
        assert!((values[0] - 1.0).abs() < 1e-6);
        assert!((values[1] - 1.0).abs() < 1e-6);
        assert!(values[2].abs() < 1e-6);
        assert!(values[3].abs() < 1e-6);
        // Row 1: position 1 => frequencies [1, 100^-0.5].
        let freq = 100.0_f64.powf(-0.5);
        assert!((values[4] - 1.0_f64.cos() as f32).abs() < 1e-6);
        assert!((values[5] - freq.cos() as f32).abs() < 1e-6);
        assert!((values[6] - 1.0_f64.sin() as f32).abs() < 1e-6);
        assert!((values[7] - freq.sin() as f32).abs() < 1e-6);
    }
}
