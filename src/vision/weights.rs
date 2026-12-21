// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Dense Muse-Glimmer vision tower weight loading, checkpoint detection and
//! planning estimates.
//!
//! Official vision tensors live under `model.vision_tower.*` and
//! `model.vision_adapter.*` / `model.vision_projection.weight`. Vision weights
//! use dense compute storage. Linear projections also accept NVFP4 and
//! scaled FP8 sources. Vectors remain dense. The learned position table is
//! kept on the host for interpolation.

use std::path::Path;

use kestrel_backend::{Buffer, Context, PreparedWeight, Stream, WeightView};
use kestrel_backend_abi::{KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_models::ModelError;
use kestrel_models::device;
use kestrel_models::error::{backend_error, weight_error};
use kestrel_vision_ext::VisionOps;
use kestrel_weights::{WeightReader, encode_f32_values};

use crate::config::{GlimmerConfig, GlimmerVisionConfig};
use crate::vision::tower::VisionRuntime;

pub const VISION_PATCH_EMBED_TENSOR: &str =
    "model.vision_tower.patch_embedder.patch_embedding.weight";

const VISION_PREFIX: &str = "model.vision_tower";
const QUANT_SUFFIXES: [&str; 6] = [
    ".weight_packed",
    ".weight_scale",
    ".weight_scale_inv",
    ".weight_scale_2",
    ".qscale_weight",
    ".weight_global_scale",
];

pub(crate) struct VisionLayerWeights {
    pub(crate) norm1_weight: Buffer,
    pub(crate) norm1_bias: Buffer,
    pub(crate) norm2_weight: Buffer,
    pub(crate) norm2_bias: Buffer,
    pub(crate) q_proj: PreparedWeight,
    pub(crate) q_bias: Buffer,
    pub(crate) k_proj: PreparedWeight,
    pub(crate) k_bias: Buffer,
    pub(crate) v_proj: PreparedWeight,
    pub(crate) v_bias: Buffer,
    pub(crate) proj: PreparedWeight,
    pub(crate) proj_bias: Buffer,
    pub(crate) fc1: PreparedWeight,
    pub(crate) fc1_bias: Buffer,
    pub(crate) fc2: PreparedWeight,
    pub(crate) fc2_bias: Buffer,
}

pub(crate) struct VisionWeights {
    pub(crate) hidden_size: usize,
    pub(crate) intermediate_size: usize,
    pub(crate) num_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) patch_size: usize,
    pub(crate) patch_temporal: usize,
    pub(crate) merge_size: usize,
    pub(crate) patch_dim: usize,
    pub(crate) merged_hidden_size: usize,
    pub(crate) projector_hidden_size: usize,
    pub(crate) text_hidden_size: usize,
    pub(crate) pos_emb_height: usize,
    pub(crate) rope_theta: f64,
    pub(crate) layer_norm_eps: f32,
    pub(crate) perception_norm_eps: f32,
    pub(crate) layer_types: Vec<crate::config::VisionLayerType>,
    pub(crate) patch_embedding: PreparedWeight,
    /// Host f32 position table `[pos_emb_height * pos_emb_width, hidden_size]`.
    pub(crate) position_table: Vec<f32>,
    pub(crate) ln_pre_weight: Buffer,
    pub(crate) ln_pre_bias: Buffer,
    pub(crate) layers: Vec<VisionLayerWeights>,
    pub(crate) ln_post_weight: Buffer,
    pub(crate) ln_post_bias: Buffer,
    pub(crate) adapter_fc1: PreparedWeight,
    pub(crate) adapter_fc2: PreparedWeight,
    pub(crate) vision_projection: PreparedWeight,
    pub(crate) perception_norm_ones: Buffer,
}

/// Returns whether the checkpoint contains the official vision patch embedding
/// tensor (the canonical vision tower presence marker).
pub fn checkpoint_has_vision_weights(reader: &WeightReader) -> bool {
    reader.has_tensor(VISION_PATCH_EMBED_TENSOR)
}

/// Directory variant used by the protocol layer for dynamic `vision`
/// capability detection. Missing or unreadable weight files fail closed (no
/// vision capability).
pub fn checkpoint_has_vision_weights_dir(model_dir: &Path) -> bool {
    WeightReader::open(model_dir)
        .ok()
        .is_some_and(|reader| checkpoint_has_vision_weights(&reader))
}

fn we(message: impl Into<String>) -> ModelError {
    ModelError::Weights(message.into())
}

fn is_dense_float(dtype: u32) -> bool {
    matches!(
        dtype,
        KESTREL_DTYPE_F32 | KESTREL_DTYPE_F16 | KESTREL_DTYPE_BF16
    )
}

fn validate_vision_config(
    config: &GlimmerConfig,
    vision: &GlimmerVisionConfig,
) -> Result<(), ModelError> {
    if vision.pos_emb_height != vision.pos_emb_width {
        return Err(ModelError::Config(format!(
            "Muse-Glimmer vision requires a square position grid (got {}x{})",
            vision.pos_emb_height, vision.pos_emb_width
        )));
    }
    if !vision
        .hidden_size
        .is_multiple_of(vision.num_attention_heads)
    {
        return Err(ModelError::Config(format!(
            "vision hidden_size {} is not divisible by num_attention_heads {}",
            vision.hidden_size, vision.num_attention_heads
        )));
    }
    let head_dim = vision.hidden_size / vision.num_attention_heads;
    if head_dim < 4 || !head_dim.is_multiple_of(4) {
        return Err(ModelError::Unsupported(format!(
            "vision head_dim {head_dim} must be positive and divisible by 4 for axial 2D RoPE"
        )));
    }
    let merge_squared = vision
        .merge_size
        .checked_mul(vision.merge_size)
        .ok_or_else(|| ModelError::Config("vision merge_size squared overflows".to_string()))?;
    let merged_hidden = vision
        .hidden_size
        .checked_mul(merge_squared)
        .ok_or_else(|| ModelError::Config("vision merged hidden size overflows".to_string()))?;
    if merged_hidden != config.out_hidden_size {
        return Err(ModelError::Config(format!(
            "out_hidden_size {} does not match vision hidden_size {} * merge_size^2 = {merged_hidden}",
            config.out_hidden_size, vision.hidden_size
        )));
    }
    if config.image_token_id.is_none() {
        return Err(ModelError::Config(
            "vision checkpoint requires image_token_id in config.json".to_string(),
        ));
    }
    Ok(())
}

struct VisionLoader<'a> {
    ctx: &'a Context,
    reader: &'a WeightReader,
    compute_dtype: u32,
}

impl VisionLoader<'_> {
    fn verify_shape(&self, name: &str, expected: &[u64]) -> Result<(), ModelError> {
        let shape = self.reader.shape(name).map_err(weight_error)?;
        if shape != expected {
            return Err(we(format!(
                "vision tensor '{name}' has shape {shape:?}, expected {expected:?}"
            )));
        }
        Ok(())
    }

    fn reject_quantized(&self, name: &str) -> Result<(), ModelError> {
        let base = name.strip_suffix(".weight").unwrap_or(name);
        for suffix in QUANT_SUFFIXES {
            let companion = format!("{base}{suffix}");
            if self.reader.has_tensor(&companion) {
                return Err(ModelError::Unsupported(format!(
                    "vision weight '{name}' uses quantized source ({companion}); only dense F32/F16/BF16 vision weights are supported"
                )));
            }
        }
        Ok(())
    }

    fn check_dense_dtype(&self, name: &str) -> Result<u32, ModelError> {
        let dtype = self.reader.dtype(name).map_err(weight_error)?;
        if !is_dense_float(dtype) {
            return Err(ModelError::Unsupported(format!(
                "vision weight '{name}' has unsupported source dtype code {dtype}; only dense F32/F16/BF16 vision weights are supported"
            )));
        }
        Ok(dtype)
    }

    fn load_matrix(&self, name: &str, shape: &[u64]) -> Result<PreparedWeight, ModelError> {
        let values = match crate::weights::read_vision_quant(
            self.ctx,
            self.reader,
            self.compute_dtype,
            name,
            shape,
        )? {
            Some(values) => values,
            None => {
                self.reject_quantized(name)?;
                self.verify_shape(name, shape)?;
                self.check_dense_dtype(name)?;
                self.reader.read_f32(name).map_err(weight_error)?
            }
        };
        let bytes = encode_f32_values(&values, self.compute_dtype)
            .map_err(|error| we(format!("failed to encode vision weight '{name}': {error}")))?;
        let view = WeightView::host(self.compute_dtype, shape, &bytes)
            .map_err(|error| we(format!("invalid vision weight '{name}': {error}")))?;
        self.ctx.prepare_weight(&view).map_err(backend_error)
    }

    fn load_vector(
        &self,
        stream: &Stream,
        name: &str,
        shape: &[u64],
    ) -> Result<Buffer, ModelError> {
        self.reject_quantized(name)?;
        self.verify_shape(name, shape)?;
        self.check_dense_dtype(name)?;
        let values = self.reader.read_f32(name).map_err(weight_error)?;
        let bytes = encode_f32_values(&values, self.compute_dtype)
            .map_err(|error| we(format!("failed to encode vision vector '{name}': {error}")))?;
        device::upload_bytes(self.ctx, stream, &bytes)
    }

    fn require_bias(&self, stream: &Stream, base: &str, length: u64) -> Result<Buffer, ModelError> {
        self.load_vector(stream, &format!("{base}.bias"), &[length])
    }

    fn reject_unexpected_bias(&self, base: &str) -> Result<(), ModelError> {
        let bias = format!("{base}.bias");
        if self.reader.has_tensor(&bias) {
            return Err(we(format!(
                "vision tensor '{bias}' is unexpected for a bias-free linear layer"
            )));
        }
        Ok(())
    }
}

/// Loads the optional dense vision tower when the checkpoint contains vision
/// weights. Text-only checkpoints without vision weights return `Ok(None)`.
pub fn load_vision_runtime(
    ctx: &Context,
    stream: &Stream,
    reader: &WeightReader,
    config: &GlimmerConfig,
    compute_dtype: u32,
    elem_size: u64,
) -> Result<Option<VisionRuntime>, ModelError> {
    if !checkpoint_has_vision_weights(reader) {
        return Ok(None);
    }
    let vision = config.vision.as_ref().ok_or_else(|| {
        ModelError::Config(
            "checkpoint contains vision tower weights but config.json has no vision_config"
                .to_string(),
        )
    })?;
    validate_vision_config(config, vision)?;
    let loader = VisionLoader {
        ctx,
        reader,
        compute_dtype,
    };
    let hidden = vision.hidden_size;
    let hidden_u64 = hidden as u64;
    let intermediate = vision.intermediate_size;
    let intermediate_u64 = intermediate as u64;
    let patch_size = vision.patch_size;
    let patch_temporal = vision.patch_temporal;
    let merge_squared = vision.merge_size * vision.merge_size;
    let merged_hidden = hidden * merge_squared;
    let projector_hidden = config.projector_hidden_size;
    let text_hidden = config.text.hidden_size;
    let head_dim = hidden / vision.num_attention_heads;
    let patch_dim = patch_temporal
        .checked_mul(3)
        .and_then(|value| value.checked_mul(patch_size))
        .and_then(|value| value.checked_mul(patch_size))
        .ok_or_else(|| ModelError::Config("vision patch_dim overflows".to_string()))?;

    let patch_embedding = loader.load_matrix(
        &format!("{VISION_PREFIX}.patch_embedder.patch_embedding.weight"),
        &[hidden_u64, patch_dim as u64],
    )?;
    loader.reject_unexpected_bias(&format!("{VISION_PREFIX}.patch_embedder.patch_embedding"))?;
    let position_table = loader.position_table(vision, hidden_u64)?;
    let ln_pre_weight = loader.load_vector(
        stream,
        &format!("{VISION_PREFIX}.ln_pre.weight"),
        &[hidden_u64],
    )?;
    let ln_pre_bias = loader.load_vector(
        stream,
        &format!("{VISION_PREFIX}.ln_pre.bias"),
        &[hidden_u64],
    )?;
    let ln_post_weight = loader.load_vector(
        stream,
        &format!("{VISION_PREFIX}.ln_post.weight"),
        &[hidden_u64],
    )?;
    let ln_post_bias = loader.load_vector(
        stream,
        &format!("{VISION_PREFIX}.ln_post.bias"),
        &[hidden_u64],
    )?;

    let layers = loader.layers(
        stream,
        vision.num_hidden_layers,
        hidden_u64,
        intermediate_u64,
    )?;
    let adapter_fc1_base = "model.vision_adapter.fc1";
    let adapter_fc2_base = "model.vision_adapter.fc2";
    let projection_base = "model.vision_projection";
    let adapter_fc1 = loader.load_matrix(
        &format!("{adapter_fc1_base}.weight"),
        &[projector_hidden as u64, merged_hidden as u64],
    )?;
    loader.reject_unexpected_bias(adapter_fc1_base)?;
    let adapter_fc2 = loader.load_matrix(
        &format!("{adapter_fc2_base}.weight"),
        &[projector_hidden as u64, projector_hidden as u64],
    )?;
    loader.reject_unexpected_bias(adapter_fc2_base)?;
    let vision_projection = loader.load_matrix(
        &format!("{projection_base}.weight"),
        &[text_hidden as u64, projector_hidden as u64],
    )?;
    loader.reject_unexpected_bias(projection_base)?;
    let ones = vec![1.0f32; text_hidden];
    let ones_bytes = encode_f32_values(&ones, compute_dtype).map_err(weight_error)?;
    let perception_norm_ones = device::upload_bytes(ctx, stream, &ones_bytes)?;

    stream.sync().map_err(backend_error)?;
    let ops = VisionOps::from_context(ctx).ok();
    Ok(Some(VisionRuntime::new(
        VisionWeights {
            hidden_size: hidden,
            intermediate_size: intermediate,
            num_heads: vision.num_attention_heads,
            head_dim,
            patch_size,
            patch_temporal,
            merge_size: vision.merge_size,
            patch_dim,
            merged_hidden_size: merged_hidden,
            projector_hidden_size: projector_hidden,
            text_hidden_size: text_hidden,
            pos_emb_height: vision.pos_emb_height,
            rope_theta: vision.rope_theta,
            layer_norm_eps: vision.layer_norm_eps,
            perception_norm_eps: config.text.rms_norm_eps,
            layer_types: vision.layer_types.clone(),
            patch_embedding,
            position_table,
            ln_pre_weight,
            ln_pre_bias,
            layers,
            ln_post_weight,
            ln_post_bias,
            adapter_fc1,
            adapter_fc2,
            vision_projection,
            perception_norm_ones,
        },
        ops,
        compute_dtype,
        elem_size,
    )))
}

impl VisionLoader<'_> {
    fn layers(
        &self,
        stream: &Stream,
        count: usize,
        hidden_u64: u64,
        intermediate_u64: u64,
    ) -> Result<Vec<VisionLayerWeights>, ModelError> {
        let mut layers = Vec::with_capacity(count);
        for layer_index in 0..count {
            let base = format!("{VISION_PREFIX}.layers.{layer_index}");
            let norm1_base = format!("{base}.norm1");
            let norm2_base = format!("{base}.norm2");
            let attn_base = format!("{base}.attn");
            let mlp_base = format!("{base}.mlp");
            let norm1_weight =
                self.load_vector(stream, &format!("{norm1_base}.weight"), &[hidden_u64])?;
            let norm1_bias = self.require_bias(stream, &norm1_base, hidden_u64)?;
            let norm2_weight =
                self.load_vector(stream, &format!("{norm2_base}.weight"), &[hidden_u64])?;
            let norm2_bias = self.require_bias(stream, &norm2_base, hidden_u64)?;
            let q_proj = self.load_matrix(
                &format!("{attn_base}.q_proj.weight"),
                &[hidden_u64, hidden_u64],
            )?;
            let q_bias = self.require_bias(stream, &format!("{attn_base}.q_proj"), hidden_u64)?;
            let k_proj = self.load_matrix(
                &format!("{attn_base}.k_proj.weight"),
                &[hidden_u64, hidden_u64],
            )?;
            let k_bias = self.require_bias(stream, &format!("{attn_base}.k_proj"), hidden_u64)?;
            let v_proj = self.load_matrix(
                &format!("{attn_base}.v_proj.weight"),
                &[hidden_u64, hidden_u64],
            )?;
            let v_bias = self.require_bias(stream, &format!("{attn_base}.v_proj"), hidden_u64)?;
            let proj = self.load_matrix(
                &format!("{attn_base}.proj.weight"),
                &[hidden_u64, hidden_u64],
            )?;
            let proj_bias = self.require_bias(stream, &format!("{attn_base}.proj"), hidden_u64)?;
            let fc1 = self.load_matrix(
                &format!("{mlp_base}.fc1.weight"),
                &[intermediate_u64, hidden_u64],
            )?;
            let fc1_bias =
                self.require_bias(stream, &format!("{mlp_base}.fc1"), intermediate_u64)?;
            let fc2 = self.load_matrix(
                &format!("{mlp_base}.fc2.weight"),
                &[hidden_u64, intermediate_u64],
            )?;
            let fc2_bias = self.require_bias(stream, &format!("{mlp_base}.fc2"), hidden_u64)?;
            layers.push(VisionLayerWeights {
                norm1_weight,
                norm1_bias,
                norm2_weight,
                norm2_bias,
                q_proj,
                q_bias,
                k_proj,
                k_bias,
                v_proj,
                v_bias,
                proj,
                proj_bias,
                fc1,
                fc1_bias,
                fc2,
                fc2_bias,
            });
        }
        Ok(layers)
    }

    fn position_table(
        &self,
        vision: &GlimmerVisionConfig,
        hidden_u64: u64,
    ) -> Result<Vec<f32>, ModelError> {
        let pos_name = format!("{VISION_PREFIX}.patch_embedder.position_embedding_table.weight");
        let pos_rows = vision
            .pos_emb_height
            .checked_mul(vision.pos_emb_width)
            .ok_or_else(|| ModelError::Config("vision position table rows overflow".to_string()))?;
        self.reject_quantized(&pos_name)?;
        self.verify_shape(&pos_name, &[pos_rows as u64, hidden_u64])?;
        self.check_dense_dtype(&pos_name)?;
        let position_table = self.reader.read_f32(&pos_name).map_err(weight_error)?;
        if position_table.iter().any(|value| !value.is_finite()) {
            return Err(we(format!(
                "vision position table '{pos_name}' contains non-finite values"
            )));
        }
        Ok(position_table)
    }
}

fn add_elements(total: &mut u64, count: u64) -> Result<(), ModelError> {
    *total = total
        .checked_add(count)
        .ok_or_else(|| ModelError::Config("vision weight element count overflows".to_string()))?;
    Ok(())
}

fn scaled(a: u64, b: u64) -> Result<u64, ModelError> {
    a.checked_mul(b)
        .ok_or_else(|| ModelError::Config("vision weight element count overflows".to_string()))
}

/// Config-derived dense compute-dtype device weight byte estimate for the
/// complete vision tower + adapter + projection + host position table. Used by
/// execution planning when a checkpoint contains vision weights.
pub fn vision_weight_bytes_estimate(
    config: &GlimmerConfig,
    compute_dtype: u32,
) -> Result<u64, ModelError> {
    let vision = config.vision.as_ref().ok_or_else(|| {
        ModelError::Config("vision weight estimate requires vision_config".to_string())
    })?;
    validate_vision_config(config, vision)?;
    let elem_size = kestrel_models::validate::compute_elem_size(compute_dtype)?;
    let hidden = vision.hidden_size as u64;
    let intermediate = vision.intermediate_size as u64;
    let patch_dim = (vision.patch_temporal as u64)
        .checked_mul(3)
        .and_then(|value| value.checked_mul(vision.patch_size as u64))
        .and_then(|value| value.checked_mul(vision.patch_size as u64))
        .ok_or_else(|| ModelError::Config("vision patch_dim overflows".to_string()))?;
    let merge = (vision.merge_size as u64)
        .checked_mul(vision.merge_size as u64)
        .ok_or_else(|| ModelError::Config("vision merge_size squared overflows".to_string()))?;
    let merged_hidden = scaled(hidden, merge)?;
    let projector = config.projector_hidden_size as u64;
    let text = config.text.hidden_size as u64;
    let mut elements = 0u64;
    add_elements(&mut elements, scaled(hidden, patch_dim)?)?;
    add_elements(
        &mut elements,
        scaled(
            scaled(vision.pos_emb_height as u64, vision.pos_emb_width as u64)?,
            hidden,
        )?,
    )?;
    // ln_pre + ln_post weights and biases.
    add_elements(&mut elements, scaled(4, hidden)?)?;
    // Per-layer norms (2), attention (4 matrices + 4 biases), MLP (2 matrices
    // + fc1/fc2 biases).
    let mut per_layer = scaled(4, scaled(hidden, hidden)?)?;
    per_layer = per_layer
        .checked_add(scaled(2, scaled(hidden, intermediate)?)?)
        .and_then(|value| value.checked_add(scaled(4, hidden).ok()?))
        .and_then(|value| value.checked_add(intermediate))
        .and_then(|value| value.checked_add(hidden))
        .ok_or_else(|| ModelError::Config("vision layer element count overflows".to_string()))?;
    add_elements(
        &mut elements,
        per_layer
            .checked_mul(vision.num_hidden_layers as u64)
            .ok_or_else(|| ModelError::Config("vision layer total overflows".to_string()))?,
    )?;
    add_elements(&mut elements, scaled(projector, merged_hidden)?)?;
    add_elements(&mut elements, scaled(projector, projector)?)?;
    add_elements(&mut elements, scaled(text, projector)?)?;
    elements
        .checked_mul(elem_size)
        .ok_or_else(|| ModelError::Config("vision weight byte estimate overflows".to_string()))
}
