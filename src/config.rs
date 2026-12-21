// SPDX-License-Identifier: Apache-2.0

//! Official `muse_glimmer` configuration parsing and validation.
//!
//! Mirrors `MuseGlimmerTextConfig` / `MuseGlimmerVisionConfig` /
//! `MuseGlimmerConfig` from transformers, including their field defaults,
//! `layer_types` and per-layer `layer_rope_theta` default patterns
//! (NoPE full-attention every fourth layer counted backward from the last),
//! while failing closed on unsupported activations, RoPE types, tied
//! embeddings, attention bias, and token-id/geometry inconsistencies.

use std::path::Path;

use serde_json::{Map, Value};

use crate::ModelError;

const CONFIG_FILE: &str = "config.json";
pub const MODEL_TYPE: &str = "muse_glimmer";
pub const TEXT_MODEL_TYPE: &str = "muse_glimmer_text";
pub const VISION_MODEL_TYPE: &str = "muse_glimmer_vision";
pub const DEFAULT_ARCHITECTURE: &str = "MuseGlimmerForConditionalGeneration";
pub const SUPPORTED_ARCHITECTURES: &[&str] = &[
    "MuseGlimmerForConditionalGeneration",
    "MuseGlimmerForCausalLM",
    "MuseGlimmerModel",
    "MuseGlimmerTextModel",
];

const DEFAULT_VOCAB_SIZE: usize = 202_048;
const DEFAULT_HIDDEN_SIZE: usize = 6_656;
const DEFAULT_INTERMEDIATE_SIZE: usize = 19_968;
const DEFAULT_NUM_HIDDEN_LAYERS: usize = 52;
const DEFAULT_NUM_ATTENTION_HEADS: usize = 32;
const DEFAULT_NUM_KEY_VALUE_HEADS: usize = 2;
const DEFAULT_HEAD_DIM: usize = 128;
const DEFAULT_MAX_POSITION_EMBEDDINGS: usize = 131_072;
const DEFAULT_RMS_NORM_EPS: f64 = 1e-5;
const DEFAULT_POST_NORM_EPS: f64 = 1e-8;
const DEFAULT_SLIDING_WINDOW: usize = 2048;
const DEFAULT_FINAL_LOGIT_SOFTCAPPING: f64 = 20.0;
const DEFAULT_QK_SCALE_FACTOR: f64 = 3.87;
const DEFAULT_OUTPUT_MULTIPLIER: f64 = 0.196_116_135_138_184_04;
const DEFAULT_INITIALIZER_RANGE: f64 = 0.02;
const DEFAULT_ROPE_THETA: f64 = 500_000.0;
const DEFAULT_BOS_TOKEN_ID: u32 = 200_000;
const DEFAULT_EOS_TOKEN_ID: u32 = 200_001;
const DEFAULT_OUT_HIDDEN_SIZE: usize = 6144;
const DEFAULT_PROJECTOR_HIDDEN_SIZE: usize = 4096;
const DEFAULT_ACTIVATION: &str = "silu";
const DEFAULT_PROJECTOR_ACTIVATION: &str = "gelu";
const DEFAULT_ROPE_TYPE: &str = "default";
const NO_PE_LAYER_STRIDE: usize = 4;

mod vision;
pub use vision::{GlimmerVisionConfig, VisionLayerType};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerType {
    SlidingAttention,
    FullAttention,
}

impl LayerType {
    pub fn parse(text: &str) -> Result<Self, ModelError> {
        match text {
            "sliding_attention" => Ok(Self::SlidingAttention),
            "full_attention" => Ok(Self::FullAttention),
            other => Err(ModelError::Config(format!(
                "unsupported text layer_type '{other}' (expected sliding_attention or full_attention)"
            ))),
        }
    }

    pub fn is_sliding(self) -> bool {
        matches!(self, Self::SlidingAttention)
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct GlimmerTextConfig {
    pub model_type: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub hidden_activation: String,
    pub max_position_embeddings: usize,
    pub initializer_range: f32,
    pub rms_norm_eps: f32,
    pub post_norm_eps: f32,
    pub use_cache: bool,
    pub bos_token_id: u32,
    pub eos_token_ids: Vec<u32>,
    pub pad_token_id: Option<u32>,
    pub tie_word_embeddings: bool,
    pub rope_theta: f64,
    pub rope_type: String,
    pub layer_rope_theta: Vec<f64>,
    pub attention_bias: bool,
    pub attention_dropout: f32,
    pub sliding_window: Option<usize>,
    pub layer_types: Vec<LayerType>,
    pub final_logit_softcapping: f32,
    pub qk_scale_factor: f32,
    pub output_multiplier: f32,
}

impl GlimmerTextConfig {
    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
    }

    pub fn unique_rope_thetas(&self) -> Vec<f64> {
        let mut values = Vec::new();
        for &theta in &self.layer_rope_theta {
            if theta > 0.0 && !values.contains(&theta) {
                values.push(theta);
            }
        }
        values
    }

    fn parse(value: &Value, nested: bool) -> Result<Self, ModelError> {
        let map = require_object(value, "text config")?;
        if let Some(model_type) = optional_string(map, "model_type")?
            && model_type != TEXT_MODEL_TYPE
        {
            return Err(ModelError::Config(format!(
                "unsupported text model_type '{model_type}' (expected {TEXT_MODEL_TYPE})"
            )));
        }
        let config_model_type = if nested {
            MODEL_TYPE.to_string()
        } else {
            TEXT_MODEL_TYPE.to_string()
        };
        let vocab_size = optional_usize(map, "vocab_size")?.unwrap_or(DEFAULT_VOCAB_SIZE);
        let hidden_size = optional_usize(map, "hidden_size")?.unwrap_or(DEFAULT_HIDDEN_SIZE);
        let intermediate_size =
            optional_usize(map, "intermediate_size")?.unwrap_or(DEFAULT_INTERMEDIATE_SIZE);
        let num_hidden_layers =
            optional_usize(map, "num_hidden_layers")?.unwrap_or(DEFAULT_NUM_HIDDEN_LAYERS);
        let num_attention_heads =
            optional_usize(map, "num_attention_heads")?.unwrap_or(DEFAULT_NUM_ATTENTION_HEADS);
        let num_key_value_heads =
            optional_usize(map, "num_key_value_heads")?.unwrap_or(DEFAULT_NUM_KEY_VALUE_HEADS);
        let head_dim = optional_usize(map, "head_dim")?.unwrap_or(DEFAULT_HEAD_DIM);
        let max_position_embeddings = optional_usize(map, "max_position_embeddings")?
            .unwrap_or(DEFAULT_MAX_POSITION_EMBEDDINGS);
        let hidden_activation = optional_string(map, "hidden_activation")?
            .unwrap_or_else(|| DEFAULT_ACTIVATION.to_string());
        require_positive("vocab_size", vocab_size)?;
        require_positive("hidden_size", hidden_size)?;
        require_positive("intermediate_size", intermediate_size)?;
        require_positive("num_hidden_layers", num_hidden_layers)?;
        require_positive("num_attention_heads", num_attention_heads)?;
        require_positive("num_key_value_heads", num_key_value_heads)?;
        require_positive("head_dim", head_dim)?;
        require_positive("max_position_embeddings", max_position_embeddings)?;
        Self::validate_attention(
            hidden_size,
            num_attention_heads,
            num_key_value_heads,
            &hidden_activation,
            head_dim,
        )?;
        let rope = parse_text_rope(map)?;
        let layer_types = match map.get("layer_types") {
            None | Some(Value::Null) => default_text_layer_types(num_hidden_layers),
            Some(value) => parse_layer_types(value, num_hidden_layers)?,
        };
        let layer_rope_theta = match map.get("layer_rope_theta") {
            None | Some(Value::Null) => layer_types
                .iter()
                .map(|kind| if kind.is_sliding() { rope.theta } else { 0.0 })
                .collect(),
            Some(value) => parse_layer_rope_theta(value, num_hidden_layers)?,
        };
        validate_nope_pattern(&layer_types, &layer_rope_theta)?;
        let sliding_window = parse_sliding_window(map)?;
        if layer_types.iter().any(|kind| kind.is_sliding()) && sliding_window.is_none() {
            return Err(ModelError::Config(
                "sliding_attention layers require a positive sliding_window".to_string(),
            ));
        }
        let rms_norm_eps = positive_compute_value(map, "rms_norm_eps", DEFAULT_RMS_NORM_EPS)?;
        let post_norm_eps = positive_compute_value(map, "post_norm_eps", DEFAULT_POST_NORM_EPS)?;
        let final_logit_softcapping = positive_compute_value(
            map,
            "final_logit_softcapping",
            DEFAULT_FINAL_LOGIT_SOFTCAPPING,
        )?;
        let qk_scale_factor =
            positive_compute_value(map, "qk_scale_factor", DEFAULT_QK_SCALE_FACTOR)?;
        let output_multiplier =
            positive_compute_value(map, "output_multiplier", DEFAULT_OUTPUT_MULTIPLIER)?;
        let initializer_range =
            optional_f64(map, "initializer_range")?.unwrap_or(DEFAULT_INITIALIZER_RANGE);
        require_non_negative_f64("initializer_range", initializer_range)?;
        let initializer_range = compute_value("initializer_range", initializer_range)?;
        let (attention_dropout, attention_bias, tie_word_embeddings) =
            Self::parse_attention_options(map)?;
        let use_cache = optional_bool(map, "use_cache")?.unwrap_or(true);
        let bos_token_id = optional_token_id(map, "bos_token_id")?.unwrap_or(DEFAULT_BOS_TOKEN_ID);
        let eos_token_ids = parse_eos_token_ids(map)?;
        let pad_token_id = optional_token_id(map, "pad_token_id")?;
        validate_token_id("bos_token_id", bos_token_id, vocab_size)?;
        for &eos in &eos_token_ids {
            validate_token_id("eos_token_id", eos, vocab_size)?;
        }
        if let Some(pad) = pad_token_id {
            validate_token_id("pad_token_id", pad, vocab_size)?;
        }
        Ok(Self {
            model_type: config_model_type,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            hidden_activation,
            max_position_embeddings,
            initializer_range,
            rms_norm_eps,
            post_norm_eps,
            use_cache,
            bos_token_id,
            eos_token_ids,
            pad_token_id,
            tie_word_embeddings,
            rope_theta: rope.theta,
            rope_type: rope.kind,
            layer_rope_theta,
            attention_bias,
            attention_dropout,
            sliding_window,
            layer_types,
            final_logit_softcapping,
            qk_scale_factor,
            output_multiplier,
        })
    }

    fn validate_attention(
        hidden_size: usize,
        num_attention_heads: usize,
        num_key_value_heads: usize,
        hidden_activation: &str,
        head_dim: usize,
    ) -> Result<(), ModelError> {
        if !hidden_size.is_multiple_of(num_attention_heads) {
            return Err(ModelError::Config(format!(
                "hidden_size {hidden_size} is not a multiple of num_attention_heads {num_attention_heads}"
            )));
        }
        if !num_attention_heads.is_multiple_of(num_key_value_heads) {
            return Err(ModelError::Config(format!(
                "num_attention_heads {num_attention_heads} is not a multiple of num_key_value_heads {num_key_value_heads}"
            )));
        }
        if hidden_activation != DEFAULT_ACTIVATION {
            return Err(ModelError::Unsupported(format!(
                "unsupported text hidden_activation '{hidden_activation}' (expected {DEFAULT_ACTIVATION})"
            )));
        }
        if !head_dim.is_multiple_of(2) {
            return Err(ModelError::Config(format!(
                "head_dim {head_dim} must be even for rotary embeddings"
            )));
        }
        Ok(())
    }

    fn parse_attention_options(map: &Map<String, Value>) -> Result<(f32, bool, bool), ModelError> {
        let attention_dropout = optional_f64(map, "attention_dropout")?.unwrap_or(0.0);
        if !attention_dropout.is_finite() || !(0.0..=1.0).contains(&attention_dropout) {
            return Err(ModelError::Config(format!(
                "attention_dropout {attention_dropout} must be within [0, 1]"
            )));
        }
        let attention_bias = optional_bool(map, "attention_bias")?.unwrap_or(false);
        if attention_bias {
            return Err(ModelError::Unsupported(
                "attention_bias=true is not supported for MuseGlimmer text attention".to_string(),
            ));
        }
        let tie_word_embeddings = optional_bool(map, "tie_word_embeddings")?.unwrap_or(false);
        if tie_word_embeddings {
            return Err(ModelError::Unsupported(
                "tie_word_embeddings=true is not supported; lm_head is a separate weight"
                    .to_string(),
            ));
        }
        Ok((
            compute_value("attention_dropout", attention_dropout)?,
            attention_bias,
            tie_word_embeddings,
        ))
    }
}

struct TextRope {
    theta: f64,
    kind: String,
}

fn parse_text_rope(map: &Map<String, Value>) -> Result<TextRope, ModelError> {
    let mut theta = optional_f64(map, "rope_theta")?;
    let mut kind = optional_string(map, "rope_type")?;
    if let Some(value) = map.get("rope_parameters")
        && !value.is_null()
    {
        let params = require_object(value, "rope_parameters")?;
        if let Some(parsed) = optional_f64(params, "rope_theta")? {
            if let Some(top) = theta
                && (top - parsed).abs() > f64::EPSILON
            {
                return Err(ModelError::Config(
                    "rope_parameters.rope_theta conflicts with rope_theta".to_string(),
                ));
            }
            theta = Some(parsed);
        }
        if let Some(parsed) = optional_string(params, "rope_type")? {
            if let Some(top) = &kind
                && top != &parsed
            {
                return Err(ModelError::Config(
                    "rope_parameters.rope_type conflicts with rope_type".to_string(),
                ));
            }
            kind = Some(parsed);
        }
    }
    let theta = theta.unwrap_or(DEFAULT_ROPE_THETA);
    if !theta.is_finite() || theta <= 0.0 {
        return Err(ModelError::Config(format!(
            "rope_theta {theta} must be finite and positive"
        )));
    }
    let kind = kind.unwrap_or_else(|| DEFAULT_ROPE_TYPE.to_string());
    if kind != DEFAULT_ROPE_TYPE {
        return Err(ModelError::Unsupported(format!(
            "unsupported text rope_type '{kind}' (only {DEFAULT_ROPE_TYPE} is supported)"
        )));
    }
    Ok(TextRope { theta, kind })
}

fn default_text_layer_types(num_layers: usize) -> Vec<LayerType> {
    (0..num_layers)
        .map(|index| {
            if (num_layers - 1 - index).is_multiple_of(NO_PE_LAYER_STRIDE) {
                LayerType::FullAttention
            } else {
                LayerType::SlidingAttention
            }
        })
        .collect()
}

fn parse_layer_types(value: &Value, num_layers: usize) -> Result<Vec<LayerType>, ModelError> {
    let array = value
        .as_array()
        .ok_or_else(|| ModelError::Config("layer_types must be an array".to_string()))?;
    if array.len() != num_layers {
        return Err(ModelError::Config(format!(
            "layer_types has {} entries, expected num_hidden_layers {num_layers}",
            array.len()
        )));
    }
    let mut kinds = Vec::with_capacity(num_layers);
    for (index, entry) in array.iter().enumerate() {
        let text = entry
            .as_str()
            .ok_or_else(|| ModelError::Config(format!("layer_types[{index}] must be a string")))?;
        kinds.push(LayerType::parse(text)?);
    }
    Ok(kinds)
}

fn parse_layer_rope_theta(value: &Value, num_layers: usize) -> Result<Vec<f64>, ModelError> {
    let array = value
        .as_array()
        .ok_or_else(|| ModelError::Config("layer_rope_theta must be an array".to_string()))?;
    if array.len() != num_layers {
        return Err(ModelError::Config(format!(
            "layer_rope_theta has {} entries, expected num_hidden_layers {num_layers}",
            array.len()
        )));
    }
    let mut thetas = Vec::with_capacity(num_layers);
    for (index, entry) in array.iter().enumerate() {
        let theta = entry.as_f64().ok_or_else(|| {
            ModelError::Config(format!("layer_rope_theta[{index}] must be a number"))
        })?;
        if !theta.is_finite() || theta < 0.0 {
            return Err(ModelError::Config(format!(
                "layer_rope_theta[{index}] {theta} must be finite and non-negative"
            )));
        }
        thetas.push(theta);
    }
    Ok(thetas)
}

fn validate_nope_pattern(kinds: &[LayerType], thetas: &[f64]) -> Result<(), ModelError> {
    for (index, (&kind, &theta)) in kinds.iter().zip(thetas.iter()).enumerate() {
        match kind {
            LayerType::FullAttention if theta != 0.0 => {
                return Err(ModelError::Config(format!(
                    "layer {index}: full_attention must be NoPE (layer_rope_theta=0), got {theta}"
                )));
            }
            LayerType::SlidingAttention if theta == 0.0 => {
                return Err(ModelError::Config(format!(
                    "layer {index}: sliding_attention requires positive layer_rope_theta, got 0"
                )));
            }
            _ => {}
        }
    }
    Ok(())
}

fn parse_sliding_window(map: &Map<String, Value>) -> Result<Option<usize>, ModelError> {
    match map.get("sliding_window") {
        None => Ok(Some(DEFAULT_SLIDING_WINDOW)),
        Some(Value::Null) => Ok(None),
        Some(value) => {
            let raw = value.as_u64().ok_or_else(|| {
                ModelError::Config("sliding_window must be a positive integer or null".to_string())
            })?;
            let window = usize::try_from(raw).map_err(|_| {
                ModelError::Config(format!("sliding_window {raw} does not fit in usize"))
            })?;
            if window == 0 {
                return Err(ModelError::Config(
                    "sliding_window must be positive".to_string(),
                ));
            }
            if window > i32::MAX as usize {
                return Err(ModelError::Config(format!(
                    "sliding_window {window} exceeds backend i32 limit {}",
                    i32::MAX
                )));
            }
            Ok(Some(window))
        }
    }
}

fn parse_eos_token_ids(map: &Map<String, Value>) -> Result<Vec<u32>, ModelError> {
    match map.get("eos_token_id") {
        None | Some(Value::Null) => Ok(vec![DEFAULT_EOS_TOKEN_ID]),
        Some(value @ Value::Number(_)) => Ok(vec![parse_token_id_value(value, "eos_token_id")?]),
        Some(Value::Array(items)) => {
            if items.is_empty() {
                return Err(ModelError::Config(
                    "eos_token_id array must not be empty".to_string(),
                ));
            }
            let mut ids = Vec::with_capacity(items.len());
            for (index, item) in items.iter().enumerate() {
                ids.push(parse_token_id_value(
                    item,
                    &format!("eos_token_id[{index}]"),
                )?);
            }
            Ok(ids)
        }
        Some(_) => Err(ModelError::Config(
            "eos_token_id must be an integer, an array of integers, or null".to_string(),
        )),
    }
}

fn parse_token_id_value(value: &Value, name: &str) -> Result<u32, ModelError> {
    let raw = value
        .as_u64()
        .ok_or_else(|| ModelError::Config(format!("{name} must be a non-negative integer")))?;
    u32::try_from(raw).map_err(|_| ModelError::Config(format!("{name} {raw} exceeds u32 range")))
}

fn validate_token_id(name: &str, id: u32, vocab_size: usize) -> Result<(), ModelError> {
    if id as usize >= vocab_size {
        return Err(ModelError::Config(format!(
            "{name} {id} is outside vocab_size {vocab_size}"
        )));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq)]
pub struct GlimmerConfig {
    pub model_type: String,
    pub architecture: String,
    pub text: GlimmerTextConfig,
    pub vision: Option<GlimmerVisionConfig>,
    pub image_token_id: Option<u32>,
    pub video_token_id: Option<u32>,
    pub out_hidden_size: usize,
    pub projector_hidden_size: usize,
    pub projector_hidden_act: String,
}

impl GlimmerConfig {
    pub fn from_json_str(json: &str) -> Result<Self, ModelError> {
        let value: Value = serde_json::from_str(json)
            .map_err(|error| ModelError::Config(format!("invalid config JSON: {error}")))?;
        Self::from_value(&value)
    }

    pub fn from_file(path: &Path) -> Result<Self, ModelError> {
        let json = std::fs::read_to_string(path).map_err(|error| {
            ModelError::Config(format!(
                "failed to read config file {}: {error}",
                path.display()
            ))
        })?;
        Self::from_json_str(&json)
    }

    pub fn from_dir(dir: &Path) -> Result<Self, ModelError> {
        let mut config = Self::from_file(&dir.join(CONFIG_FILE))?;
        if let Some(vision) = config.vision.as_mut()
            && let Some(max_image_tokens) = GlimmerVisionConfig::processor_max_image_tokens(dir)
        {
            vision.max_image_tokens = max_image_tokens;
        }
        Ok(config)
    }

    pub fn from_value(value: &Value) -> Result<Self, ModelError> {
        let map = require_object(value, "config")?;
        let root_model_type = optional_string(map, "model_type")?;
        let nested = match root_model_type.as_deref() {
            Some(MODEL_TYPE) => true,
            Some(TEXT_MODEL_TYPE) => false,
            None if map.contains_key("text_config") => true,
            None => false,
            Some(other) => {
                return Err(ModelError::Config(format!(
                    "unsupported model_type '{other}' (expected {MODEL_TYPE} or {TEXT_MODEL_TYPE})"
                )));
            }
        };
        let text = if nested {
            let nested_value = map.get("text_config").ok_or_else(|| {
                ModelError::Config("muse_glimmer config requires text_config".to_string())
            })?;
            GlimmerTextConfig::parse(nested_value, true)?
        } else {
            GlimmerTextConfig::parse(value, false)?
        };
        let architecture = parse_architecture(map)?;
        let image_token_id = optional_token_id(map, "image_token_id")?;
        let video_token_id = optional_token_id(map, "video_token_id")?;
        if let Some(id) = image_token_id {
            validate_token_id("image_token_id", id, text.vocab_size)?;
        }
        if let Some(id) = video_token_id {
            validate_token_id("video_token_id", id, text.vocab_size)?;
        }
        if let (Some(image), Some(video)) = (image_token_id, video_token_id)
            && image == video
        {
            return Err(ModelError::Config(
                "image_token_id and video_token_id must differ".to_string(),
            ));
        }
        let vision = match map.get("vision_config") {
            None | Some(Value::Null) => None,
            Some(value) => Some(GlimmerVisionConfig::parse(value)?),
        };
        let out_hidden_size =
            optional_usize(map, "out_hidden_size")?.unwrap_or(DEFAULT_OUT_HIDDEN_SIZE);
        let projector_hidden_size =
            optional_usize(map, "projector_hidden_size")?.unwrap_or(DEFAULT_PROJECTOR_HIDDEN_SIZE);
        require_positive("out_hidden_size", out_hidden_size)?;
        require_positive("projector_hidden_size", projector_hidden_size)?;
        let projector_hidden_act = optional_string(map, "projector_hidden_act")?
            .unwrap_or_else(|| DEFAULT_PROJECTOR_ACTIVATION.to_string());
        if projector_hidden_act != DEFAULT_PROJECTOR_ACTIVATION {
            return Err(ModelError::Unsupported(format!(
                "unsupported projector_hidden_act '{projector_hidden_act}' (expected {DEFAULT_PROJECTOR_ACTIVATION})"
            )));
        }
        let resolved_model_type = root_model_type.unwrap_or_else(|| {
            if nested {
                MODEL_TYPE.to_string()
            } else {
                TEXT_MODEL_TYPE.to_string()
            }
        });
        Ok(Self {
            model_type: resolved_model_type,
            architecture,
            text,
            vision,
            image_token_id,
            video_token_id,
            out_hidden_size,
            projector_hidden_size,
            projector_hidden_act,
        })
    }
}

fn parse_architecture(map: &Map<String, Value>) -> Result<String, ModelError> {
    let Some(value) = map.get("architectures") else {
        return Ok(DEFAULT_ARCHITECTURE.to_string());
    };
    if value.is_null() {
        return Ok(DEFAULT_ARCHITECTURE.to_string());
    }
    let array = value
        .as_array()
        .ok_or_else(|| ModelError::Config("architectures must be an array".to_string()))?;
    let Some(first) = array.first() else {
        return Err(ModelError::Config(
            "architectures must contain at least one entry".to_string(),
        ));
    };
    let text = first
        .as_str()
        .ok_or_else(|| ModelError::Config("architectures[0] must be a string".to_string()))?;
    if !SUPPORTED_ARCHITECTURES.contains(&text) {
        return Err(ModelError::Config(format!(
            "unsupported architecture '{text}'"
        )));
    }
    Ok(text.to_string())
}

fn require_object<'a>(value: &'a Value, what: &str) -> Result<&'a Map<String, Value>, ModelError> {
    value
        .as_object()
        .ok_or_else(|| ModelError::Config(format!("{what} must be a JSON object")))
}

fn require_positive(name: &str, value: usize) -> Result<(), ModelError> {
    if value == 0 {
        return Err(ModelError::Config(format!("{name} must be positive")));
    }
    Ok(())
}

// The config is decoded as f64, but the backend consumes these fields as f32.
// Reject values that would turn into zero or infinity at the device boundary.
fn compute_value(name: &str, value: f64) -> Result<f32, ModelError> {
    let rounded = value as f32;
    if !rounded.is_finite() || (value.abs() > 0.0 && rounded.abs() <= 0.0) {
        return Err(ModelError::Config(format!(
            "{name} {value} is outside the supported f32 range"
        )));
    }
    Ok(rounded)
}

fn positive_compute_value(
    map: &Map<String, Value>,
    name: &str,
    default: f64,
) -> Result<f32, ModelError> {
    let value = optional_f64(map, name)?.unwrap_or(default);
    require_positive_f64(name, value)?;
    compute_value(name, value)
}

fn require_positive_f64(name: &str, value: f64) -> Result<(), ModelError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(ModelError::Config(format!(
            "{name} {value} must be finite and positive"
        )));
    }
    Ok(())
}

fn require_non_negative_f64(name: &str, value: f64) -> Result<(), ModelError> {
    if !value.is_finite() || value < 0.0 {
        return Err(ModelError::Config(format!(
            "{name} {value} must be finite and non-negative"
        )));
    }
    Ok(())
}

fn optional_usize(map: &Map<String, Value>, key: &str) -> Result<Option<usize>, ModelError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => {
            let raw = value.as_u64().ok_or_else(|| {
                ModelError::Config(format!("{key} must be a non-negative integer"))
            })?;
            let parsed = usize::try_from(raw)
                .map_err(|_| ModelError::Config(format!("{key} {raw} does not fit in usize")))?;
            Ok(Some(parsed))
        }
    }
}

fn optional_u32(map: &Map<String, Value>, key: &str) -> Result<Option<u32>, ModelError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => parse_token_id_value(value, key).map(Some),
    }
}

fn optional_token_id(map: &Map<String, Value>, key: &str) -> Result<Option<u32>, ModelError> {
    optional_u32(map, key)
}

fn optional_f64(map: &Map<String, Value>, key: &str) -> Result<Option<f64>, ModelError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .ok_or_else(|| ModelError::Config(format!("{key} must be a number")))
            .map(Some),
    }
}

fn optional_bool(map: &Map<String, Value>, key: &str) -> Result<Option<bool>, ModelError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_bool()
            .ok_or_else(|| ModelError::Config(format!("{key} must be a boolean")))
            .map(Some),
    }
}

fn optional_string(map: &Map<String, Value>, key: &str) -> Result<Option<String>, ModelError> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .ok_or_else(|| ModelError::Config(format!("{key} must be a string")))
            .map(|text| Some(text.to_string())),
    }
}

#[cfg(test)]
mod tests;
