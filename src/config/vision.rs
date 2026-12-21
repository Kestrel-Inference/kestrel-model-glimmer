// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer vision config parsing (structure only; execution deferred).

use serde_json::{Map, Value};

use super::{
    DEFAULT_ROPE_TYPE, NO_PE_LAYER_STRIDE, TextRope, VISION_MODEL_TYPE, optional_bool,
    optional_f64, optional_string, optional_usize, require_object, require_positive,
    require_positive_f64,
};
use crate::ModelError;
use std::path::Path;

const DEFAULT_VISION_PATCH_SIZE: usize = 14;
const DEFAULT_VISION_POS_EMB_HEIGHT: usize = 32;
const DEFAULT_VISION_POS_EMB_WIDTH: usize = 32;
const DEFAULT_VISION_NUM_HEADS: usize = 16;
const DEFAULT_VISION_NUM_LAYERS: usize = 50;
const DEFAULT_VISION_HIDDEN_SIZE: usize = 1536;
const DEFAULT_VISION_INTERMEDIATE_SIZE: usize = 8960;
const DEFAULT_VISION_PATCH_TEMPORAL: usize = 2;
const DEFAULT_VISION_MERGE_SIZE: usize = 2;
const DEFAULT_VISION_LAYER_NORM_EPS: f64 = 1e-5;
const DEFAULT_VISION_ROPE_THETA: f64 = 10_000.0;
const DEFAULT_VISION_ACTIVATION: &str = "gelu";
const DEFAULT_VIDEO_COMPRESSION_RATIO: u32 = 4;
const DEFAULT_MAX_IMAGE_TOKENS: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionLayerType {
    WindowAttention,
    FullAttention,
}

impl VisionLayerType {
    pub fn parse(text: &str) -> Result<Self, ModelError> {
        match text {
            "window_attention" => Ok(Self::WindowAttention),
            "full_attention" => Ok(Self::FullAttention),
            other => Err(ModelError::Config(format!(
                "unsupported vision layer_type '{other}' (expected window_attention or full_attention)"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GlimmerVisionConfig {
    pub model_type: String,
    pub patch_size: usize,
    pub pos_emb_height: usize,
    pub pos_emb_width: usize,
    pub patch_temporal: usize,
    pub merge_size: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub hidden_act: String,
    pub max_position_embeddings: usize,
    pub layer_norm_eps: f32,
    pub layer_types: Vec<VisionLayerType>,
    pub rope_theta: f64,
    pub rope_type: String,
    pub use_ij_pos_encoding: bool,
    pub video_compression_ratio: u32,
    pub max_image_tokens: usize,
}

impl GlimmerVisionConfig {
    /// Reads the official `processor_config.json` image processor
    /// `max_image_tokens` override when present and positive.
    pub(super) fn processor_max_image_tokens(dir: &Path) -> Option<usize> {
        let bytes = std::fs::read(dir.join("processor_config.json")).ok()?;
        let value: Value = serde_json::from_slice(&bytes).ok()?;
        let map = value.as_object()?;
        let processor = map.get("image_processor")?.as_object()?;
        let raw = processor.get("max_image_tokens")?.as_u64()?;
        let parsed = usize::try_from(raw).ok()?;
        (parsed > 0).then_some(parsed)
    }

    pub(super) fn parse(value: &Value) -> Result<Self, ModelError> {
        let map = require_object(value, "vision config")?;
        if let Some(model_type) = optional_string(map, "model_type")?
            && model_type != VISION_MODEL_TYPE
        {
            return Err(ModelError::Config(format!(
                "unsupported vision model_type '{model_type}' (expected {VISION_MODEL_TYPE})"
            )));
        }
        let patch_size = optional_usize(map, "patch_size")?.unwrap_or(DEFAULT_VISION_PATCH_SIZE);
        let pos_emb_height =
            optional_usize(map, "pos_emb_height")?.unwrap_or(DEFAULT_VISION_POS_EMB_HEIGHT);
        let pos_emb_width =
            optional_usize(map, "pos_emb_width")?.unwrap_or(DEFAULT_VISION_POS_EMB_WIDTH);
        let patch_temporal =
            optional_usize(map, "patch_temporal")?.unwrap_or(DEFAULT_VISION_PATCH_TEMPORAL);
        let merge_size = optional_usize(map, "merge_size")?.unwrap_or(DEFAULT_VISION_MERGE_SIZE);
        let num_attention_heads =
            optional_usize(map, "num_attention_heads")?.unwrap_or(DEFAULT_VISION_NUM_HEADS);
        let num_hidden_layers =
            optional_usize(map, "num_hidden_layers")?.unwrap_or(DEFAULT_VISION_NUM_LAYERS);
        let hidden_size = optional_usize(map, "hidden_size")?.unwrap_or(DEFAULT_VISION_HIDDEN_SIZE);
        let intermediate_size =
            optional_usize(map, "intermediate_size")?.unwrap_or(DEFAULT_VISION_INTERMEDIATE_SIZE);
        let hidden_act = optional_string(map, "hidden_act")?
            .unwrap_or_else(|| DEFAULT_VISION_ACTIVATION.to_string());
        let layer_norm_eps =
            optional_f64(map, "layer_norm_eps")?.unwrap_or(DEFAULT_VISION_LAYER_NORM_EPS);
        let default_max_pos = pos_emb_height
            .checked_mul(pos_emb_width)
            .ok_or_else(|| ModelError::Config("vision pos_emb grid overflows".to_string()))?;
        let max_position_embeddings =
            optional_usize(map, "max_position_embeddings")?.unwrap_or(default_max_pos);
        for (name, value) in [
            ("patch_size", patch_size),
            ("pos_emb_height", pos_emb_height),
            ("pos_emb_width", pos_emb_width),
            ("patch_temporal", patch_temporal),
            ("merge_size", merge_size),
            ("num_attention_heads", num_attention_heads),
            ("num_hidden_layers", num_hidden_layers),
            ("hidden_size", hidden_size),
            ("intermediate_size", intermediate_size),
            ("max_position_embeddings", max_position_embeddings),
        ] {
            require_positive(name, value)?;
        }
        if !hidden_size.is_multiple_of(num_attention_heads) {
            return Err(ModelError::Config(format!(
                "vision hidden_size {hidden_size} is not a multiple of num_attention_heads {num_attention_heads}"
            )));
        }
        if hidden_act != DEFAULT_VISION_ACTIVATION {
            return Err(ModelError::Unsupported(format!(
                "unsupported vision hidden_act '{hidden_act}' (expected {DEFAULT_VISION_ACTIVATION})"
            )));
        }
        require_positive_f64("vision layer_norm_eps", layer_norm_eps)?;
        let rope = parse_vision_rope(map)?;
        let layer_types = match map.get("layer_types") {
            None | Some(Value::Null) => default_vision_layer_types(num_hidden_layers),
            Some(value) => parse_vision_layer_types(value, num_hidden_layers)?,
        };
        let use_ij_pos_encoding = optional_bool(map, "use_ij_pos_encoding")?.unwrap_or(true);
        let video_compression_ratio = match map.get("video_compression_ratio") {
            None | Some(Value::Null) => DEFAULT_VIDEO_COMPRESSION_RATIO,
            Some(value) => {
                let raw = value.as_u64().ok_or_else(|| {
                    ModelError::Config(
                        "video_compression_ratio must be a non-negative integer".to_string(),
                    )
                })?;
                u32::try_from(raw).map_err(|_| {
                    ModelError::Config(format!("video_compression_ratio {raw} exceeds u32 range"))
                })?
            }
        };
        if video_compression_ratio == 0 {
            return Err(ModelError::Config(
                "video_compression_ratio must be positive".to_string(),
            ));
        }
        let max_image_tokens =
            optional_usize(map, "max_image_tokens")?.unwrap_or(DEFAULT_MAX_IMAGE_TOKENS);
        require_positive("vision max_image_tokens", max_image_tokens)?;
        Ok(Self {
            model_type: VISION_MODEL_TYPE.to_string(),
            patch_size,
            pos_emb_height,
            pos_emb_width,
            patch_temporal,
            merge_size,
            num_attention_heads,
            num_hidden_layers,
            hidden_size,
            intermediate_size,
            hidden_act,
            max_position_embeddings,
            layer_norm_eps: super::compute_value("vision layer_norm_eps", layer_norm_eps)?,
            layer_types,
            rope_theta: rope.theta,
            rope_type: rope.kind,
            use_ij_pos_encoding,
            video_compression_ratio,
            max_image_tokens,
        })
    }
}

fn parse_vision_rope(map: &Map<String, Value>) -> Result<TextRope, ModelError> {
    let mut theta = optional_f64(map, "rope_theta")?;
    let mut kind = optional_string(map, "rope_type")?;
    if let Some(value) = map.get("rope_parameters")
        && !value.is_null()
    {
        let params = require_object(value, "vision rope_parameters")?;
        if let Some(parsed) = optional_f64(params, "rope_theta")? {
            theta = Some(parsed);
        }
        if let Some(parsed) = optional_string(params, "rope_type")? {
            kind = Some(parsed);
        }
    }
    let theta = theta.unwrap_or(DEFAULT_VISION_ROPE_THETA);
    require_positive_f64("vision rope_theta", theta)?;
    let kind = kind.unwrap_or_else(|| DEFAULT_ROPE_TYPE.to_string());
    if kind != DEFAULT_ROPE_TYPE && kind != "axial" {
        return Err(ModelError::Unsupported(format!(
            "unsupported vision rope_type '{kind}' (expected default or axial)"
        )));
    }
    Ok(TextRope { theta, kind })
}

fn default_vision_layer_types(num_layers: usize) -> Vec<VisionLayerType> {
    (0..num_layers)
        .map(|index| {
            if (index + 1) % NO_PE_LAYER_STRIDE == 0 || index + 1 == num_layers {
                VisionLayerType::FullAttention
            } else {
                VisionLayerType::WindowAttention
            }
        })
        .collect()
}

fn parse_vision_layer_types(
    value: &Value,
    num_layers: usize,
) -> Result<Vec<VisionLayerType>, ModelError> {
    let array = value
        .as_array()
        .ok_or_else(|| ModelError::Config("vision layer_types must be an array".to_string()))?;
    if array.len() != num_layers {
        return Err(ModelError::Config(format!(
            "vision layer_types has {} entries, expected num_hidden_layers {num_layers}",
            array.len()
        )));
    }
    let mut kinds = Vec::with_capacity(num_layers);
    for (index, entry) in array.iter().enumerate() {
        let text = entry.as_str().ok_or_else(|| {
            ModelError::Config(format!("vision layer_types[{index}] must be a string"))
        })?;
        kinds.push(VisionLayerType::parse(text)?);
    }
    Ok(kinds)
}
