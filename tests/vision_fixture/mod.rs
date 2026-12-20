// SPDX-License-Identifier: Apache-2.0
#![allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]

//! Synthetic tiny Glimmer vision tower fixture (config, safetensors weights,
//! protocol directory and test images).

use std::collections::BTreeMap;

use kestrel_model_glimmer::{GlimmerConfig, GlimmerVisionConfig};
use kestrel_vision::RgbImage;
use serde_json::{Value, json};

use super::common::{self, TensorData};

pub const TINY_HIDDEN: usize = 16;
pub const TINY_INTERMEDIATE: usize = 24;
pub const TINY_HEADS: usize = 4;
pub const TINY_LAYERS: usize = 2;
pub const TINY_PATCH: usize = 2;
pub const TINY_TEMPORAL: usize = 2;
pub const TINY_MERGE: usize = 2;
pub const TINY_POS_EMBED: usize = 4;
pub const TINY_MAX_IMAGE_TOKENS: usize = 64;

pub fn vision_config_value() -> Value {
    let mut value = common::synthetic_config_value();
    value["vision_config"] = json!({
        "model_type": "muse_glimmer_vision",
        "hidden_act": "gelu",
        "hidden_size": TINY_HIDDEN,
        "intermediate_size": TINY_INTERMEDIATE,
        "layer_norm_eps": 1e-5,
        "layer_types": ["window_attention", "full_attention"],
        "max_position_embeddings": TINY_POS_EMBED * TINY_POS_EMBED,
        "merge_size": TINY_MERGE,
        "num_attention_heads": TINY_HEADS,
        "num_hidden_layers": TINY_LAYERS,
        "patch_size": TINY_PATCH,
        "patch_temporal": TINY_TEMPORAL,
        "pos_emb_height": TINY_POS_EMBED,
        "pos_emb_width": TINY_POS_EMBED,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "use_ij_pos_encoding": true,
        "video_compression_ratio": 4,
        "max_image_tokens": TINY_MAX_IMAGE_TOKENS
    });
    value
}

pub fn vision_config() -> GlimmerConfig {
    GlimmerConfig::from_json_str(&vision_config_value().to_string()).expect("tiny vision config")
}

pub fn vision_config_of(config: &GlimmerConfig) -> &GlimmerVisionConfig {
    config.vision.as_ref().expect("vision config")
}

fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn noise(name: &str, index: usize, seed: u64, amplitude: f32) -> f32 {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for byte in name.bytes() {
        state = state
            .wrapping_mul(0x1000_0000_01B3)
            .wrapping_add(u64::from(byte));
        state ^= state >> 29;
    }
    let raw = mix(state.wrapping_add(index as u64));
    let unit = ((raw >> 11) as f64) / 9_007_199_254_740_992.0;
    (((unit * 2.0) - 1.0) * f64::from(amplitude)) as f32
}

fn push(
    weights: &mut BTreeMap<String, TensorData>,
    name: &str,
    shape: Vec<u64>,
    _seed: u64,
    sample: &dyn Fn(usize) -> f32,
) {
    let count = shape.iter().product::<u64>() as usize;
    let values = (0..count).map(sample).collect();
    weights.insert(name.to_string(), TensorData { shape, values });
}

pub fn synthetic_vision_weights(config: &GlimmerConfig, seed: u64) -> BTreeMap<String, TensorData> {
    let mut weights = common::synthetic_raw_weights(config, seed);
    let vision = vision_config_of(config);
    let hidden = vision.hidden_size;
    let intermediate = vision.intermediate_size;
    let patch_dim = vision.patch_temporal * 3 * vision.patch_size * vision.patch_size;
    let merged_hidden = hidden * vision.merge_size * vision.merge_size;
    let projector = config.projector_hidden_size;
    let text_hidden = config.text.hidden_size;
    let pos_rows = vision.pos_emb_height * vision.pos_emb_width;
    let matrix = |weights: &mut BTreeMap<String, TensorData>,
                  name: &str,
                  shape: Vec<u64>,
                  amplitude: f32| {
        push(weights, name, shape, seed, &|index| {
            noise(name, index, seed, amplitude)
        });
    };
    matrix(
        &mut weights,
        "model.vision_tower.patch_embedder.patch_embedding.weight",
        vec![hidden as u64, patch_dim as u64],
        0.08,
    );
    matrix(
        &mut weights,
        "model.vision_tower.patch_embedder.position_embedding_table.weight",
        vec![pos_rows as u64, hidden as u64],
        0.08,
    );
    for suffix in ["ln_pre.weight", "ln_post.weight"] {
        let name = format!("model.vision_tower.{suffix}");
        push(&mut weights, &name, vec![hidden as u64], seed, &|index| {
            1.0 + noise(&name, index, seed, 0.04)
        });
    }
    for suffix in ["ln_pre.bias", "ln_post.bias"] {
        let name = format!("model.vision_tower.{suffix}");
        push(&mut weights, &name, vec![hidden as u64], seed, &|index| {
            noise(&name, index, seed, 0.02)
        });
    }
    for layer in 0..vision.num_hidden_layers {
        let base = format!("model.vision_tower.layers.{layer}");
        for norm in ["norm1", "norm2"] {
            let weight_name = format!("{base}.{norm}.weight");
            push(
                &mut weights,
                &weight_name,
                vec![hidden as u64],
                seed,
                &|index| 1.0 + noise(&weight_name, index, seed, 0.04),
            );
            let bias_name = format!("{base}.{norm}.bias");
            push(
                &mut weights,
                &bias_name,
                vec![hidden as u64],
                seed,
                &|index| noise(&bias_name, index, seed, 0.02),
            );
        }
        for attn in ["q_proj", "k_proj", "v_proj", "proj"] {
            let weight_name = format!("{base}.attn.{attn}.weight");
            matrix(
                &mut weights,
                &weight_name,
                vec![hidden as u64, hidden as u64],
                0.08,
            );
            let bias_name = format!("{base}.attn.{attn}.bias");
            push(
                &mut weights,
                &bias_name,
                vec![hidden as u64],
                seed,
                &|index| noise(&bias_name, index, seed, 0.02),
            );
        }
        let fc1_weight = format!("{base}.mlp.fc1.weight");
        matrix(
            &mut weights,
            &fc1_weight,
            vec![intermediate as u64, hidden as u64],
            0.08,
        );
        let fc1_bias = format!("{base}.mlp.fc1.bias");
        push(
            &mut weights,
            &fc1_bias,
            vec![intermediate as u64],
            seed,
            &|index| noise(&fc1_bias, index, seed, 0.02),
        );
        let fc2_weight = format!("{base}.mlp.fc2.weight");
        matrix(
            &mut weights,
            &fc2_weight,
            vec![hidden as u64, intermediate as u64],
            0.08,
        );
        let fc2_bias = format!("{base}.mlp.fc2.bias");
        push(
            &mut weights,
            &fc2_bias,
            vec![hidden as u64],
            seed,
            &|index| noise(&fc2_bias, index, seed, 0.02),
        );
    }
    matrix(
        &mut weights,
        "model.vision_adapter.fc1.weight",
        vec![projector as u64, merged_hidden as u64],
        0.08,
    );
    matrix(
        &mut weights,
        "model.vision_adapter.fc2.weight",
        vec![projector as u64, projector as u64],
        0.08,
    );
    matrix(
        &mut weights,
        "model.vision_projection.weight",
        vec![text_hidden as u64, projector as u64],
        0.08,
    );
    weights
}

pub fn write_vision_engine_model_dir(
    dir: &common::TempDir,
    weights: &BTreeMap<String, TensorData>,
) {
    dir.write("config.json", &vision_config_value().to_string());
    common::write_safetensors(&dir.path().join("model.safetensors"), weights);
}

pub fn write_vision_protocol_model_dir(
    dir: &common::TempDir,
    weights: &BTreeMap<String, TensorData>,
) {
    dir.write("config.json", &vision_config_value().to_string());
    dir.write(
        "generation_config.json",
        &common::synthetic_generation_config().to_string(),
    );
    dir.write("tokenizer.json", &common::byte_level_tokenizer_json());
    dir.write(
        "tokenizer_config.json",
        &json!({
            "backend": "tokenizers",
            "bos_token": "<|begin_of_text|>",
            "eos_token": "<|end_of_text|>",
            "pad_token": "<|finetune_right_pad|>"
        })
        .to_string(),
    );
    common::write_safetensors(&dir.path().join("model.safetensors"), weights);
}

/// Deterministic colorful image with non-uniform gradients.
pub fn test_image(width: usize, height: usize, seed: u8) -> RgbImage {
    let mut data = Vec::with_capacity(width * height * 3);
    for y in 0..height {
        for x in 0..width {
            let r = ((x * 17 + y * 5 + usize::from(seed) * 31) % 256) as u8;
            let g = ((y * 23 + x * 7 + usize::from(seed) * 13) % 256) as u8;
            let b = (((x * 3 + y * 11) ^ (usize::from(seed) * 29)) % 256) as u8;
            data.extend_from_slice(&[r, g, b]);
        }
    }
    RgbImage::new(width, height, data).expect("test image")
}
