// SPDX-License-Identifier: Apache-2.0
#![allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use kestrel_model_glimmer::{GlimmerConfig, model_tensor_specs};
use serde_json::{Map, Value, json};

pub mod naive;
pub mod raw;
pub mod vision_naive;

static NEXT_ID: AtomicU64 = AtomicU64::new(0);

pub const SYNTH_VOCAB: usize = 300;
pub const SYNTH_BOS: u32 = 256;
pub const SYNTH_EOS: u32 = 257;
pub const SYNTH_PAD: u32 = 258;
pub const SYNTH_EOM: u32 = 259;
pub const SYNTH_EOT: u32 = 260;
pub const SYNTH_START: u32 = 261;
pub const SYNTH_MESSAGE: u32 = 262;
pub const SYNTH_IMAGE: u32 = 263;
pub const SYNTH_VIDEO: u32 = 264;
pub const SYNTH_IMAGE_START: u32 = 265;
pub const SYNTH_IMAGE_END: u32 = 266;

pub struct TempDir {
    path: PathBuf,
}

impl TempDir {
    pub fn new(prefix: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("{prefix}-{}-{nanos}-{id}", std::process::id()));
        fs::create_dir_all(&path).expect("create temp directory");
        Self { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn write(&self, name: &str, contents: &str) {
        fs::write(self.path.join(name), contents).expect("write temp model file");
    }

    pub fn write_bytes(&self, name: &str, contents: &[u8]) {
        fs::write(self.path.join(name), contents).expect("write temp binary file");
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

pub fn synthetic_config_value() -> Value {
    json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "dtype": "bfloat16",
        "image_token_id": SYNTH_IMAGE,
        "model_type": "muse_glimmer",
        "out_hidden_size": 64,
        "projector_hidden_act": "gelu",
        "projector_hidden_size": 32,
        "text_config": {
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": SYNTH_BOS,
            "eos_token_id": SYNTH_EOS,
            "final_logit_softcapping": 20.0,
            "head_dim": 8,
            "hidden_activation": "silu",
            "hidden_size": 64,
            "initializer_range": 0.02,
            "intermediate_size": 64,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [100.0, 100.0, 0.0],
            "max_position_embeddings": 64,
            "model_type": "muse_glimmer_text",
            "num_attention_heads": 4,
            "num_hidden_layers": 3,
            "num_key_value_heads": 2,
            "output_multiplier": 0.19611613513818404,
            "pad_token_id": SYNTH_PAD,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
            "sliding_window": 2,
            "tie_word_embeddings": false,
            "use_cache": true,
            "vocab_size": SYNTH_VOCAB
        },
        "video_token_id": SYNTH_VIDEO
    })
}

pub fn synthetic_config() -> GlimmerConfig {
    GlimmerConfig::from_json_str(&synthetic_config_value().to_string())
        .expect("synthetic Glimmer config")
}

/// Synthetic config whose head_dim is divisible by 32 (required by quantized
/// KV rows) with GQA (2 q heads per kv head) and mixed sliding/full layers.
pub fn quant_synthetic_config_value() -> Value {
    json!({
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "dtype": "bfloat16",
        "image_token_id": SYNTH_IMAGE,
        "model_type": "muse_glimmer",
        "out_hidden_size": 64,
        "projector_hidden_act": "gelu",
        "projector_hidden_size": 32,
        "text_config": {
            "attention_bias": false,
            "attention_dropout": 0.0,
            "bos_token_id": SYNTH_BOS,
            "eos_token_id": SYNTH_EOS,
            "final_logit_softcapping": 20.0,
            "head_dim": 32,
            "hidden_activation": "silu",
            "hidden_size": 64,
            "initializer_range": 0.02,
            "intermediate_size": 64,
            "layer_types": ["sliding_attention", "sliding_attention", "full_attention"],
            "layer_rope_theta": [100.0, 100.0, 0.0],
            "max_position_embeddings": 64,
            "model_type": "muse_glimmer_text",
            "num_attention_heads": 2,
            "num_hidden_layers": 3,
            "num_key_value_heads": 1,
            "output_multiplier": 0.19611613513818404,
            "pad_token_id": SYNTH_PAD,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
            "sliding_window": 2,
            "tie_word_embeddings": false,
            "use_cache": true,
            "vocab_size": SYNTH_VOCAB
        },
        "video_token_id": SYNTH_VIDEO
    })
}

pub fn quant_synthetic_config() -> GlimmerConfig {
    GlimmerConfig::from_json_str(&quant_synthetic_config_value().to_string())
        .expect("quant synthetic Glimmer config")
}

pub fn synthetic_generation_config() -> Value {
    json!({
        "bos_token_id": SYNTH_BOS,
        "eos_token_id": [SYNTH_EOS, SYNTH_EOT],
        "pad_token_id": SYNTH_PAD,
        "do_sample": true,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64
    })
}

fn byte_level_alphabet() -> [char; 256] {
    let mut direct = [false; 256];
    for range in [0x21..=0x7E, 0xA1..=0xAC, 0xAE..=0xFF] {
        for value in range {
            direct[value] = true;
        }
    }
    let mut table = ['\0'; 256];
    let mut next = 256u32;
    for byte in 0..=255usize {
        table[byte] = if direct[byte] {
            char::from_u32(byte as u32).expect("direct byte char")
        } else {
            let character = char::from_u32(next).expect("shifted byte char");
            next += 1;
            character
        };
    }
    table
}

pub fn byte_level_tokenizer_json() -> String {
    let alphabet = byte_level_alphabet();
    let mut vocab = Map::new();
    for (byte, character) in alphabet.iter().enumerate() {
        vocab.insert(character.to_string(), Value::from(byte as u64));
    }
    let specials = [
        (SYNTH_BOS, "<|begin_of_text|>"),
        (SYNTH_EOS, "<|end_of_text|>"),
        (SYNTH_PAD, "<|finetune_right_pad|>"),
        (SYNTH_EOM, "<|eom|>"),
        (SYNTH_EOT, "<|eot|>"),
        (SYNTH_START, "<|start|>"),
        (SYNTH_MESSAGE, "<|message|>"),
        (SYNTH_IMAGE, "<|image|>"),
        (SYNTH_VIDEO, "<|video|>"),
        (SYNTH_IMAGE_START, "<|image_start|>"),
        (SYNTH_IMAGE_END, "<|image_end|>"),
    ];
    let added: Vec<Value> = specials
        .iter()
        .map(|(id, content)| {
            json!({
                "id": id,
                "content": content,
                "single_word": false,
                "lstrip": false,
                "rstrip": false,
                "normalized": false,
                "special": true
            })
        })
        .collect();
    json!({
        "version": "1.0",
        "truncation": null,
        "padding": null,
        "added_tokens": added,
        "normalizer": null,
        "pre_tokenizer": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "post_processor": null,
        "decoder": {
            "type": "ByteLevel",
            "add_prefix_space": false,
            "trim_offsets": true,
            "use_regex": false
        },
        "model": {
            "type": "BPE",
            "dropout": null,
            "unk_token": null,
            "continuing_subword_prefix": null,
            "end_of_word_suffix": null,
            "fuse_unk": false,
            "byte_fallback": false,
            "vocab": vocab,
            "merges": []
        }
    })
    .to_string()
}

pub fn write_protocol_model_dir(dir: &TempDir) {
    dir.write("config.json", &synthetic_config_value().to_string());
    dir.write(
        "generation_config.json",
        &synthetic_generation_config().to_string(),
    );
    dir.write("tokenizer.json", &byte_level_tokenizer_json());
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
}

#[derive(Debug, Clone)]
pub struct TensorData {
    pub shape: Vec<u64>,
    pub values: Vec<f32>,
}

pub fn synthetic_raw_weights(config: &GlimmerConfig, seed: u64) -> BTreeMap<String, TensorData> {
    let specs = model_tensor_specs(&config.text);
    let mut weights = BTreeMap::new();
    let mut push = |name: &str, shape: Vec<u64>, fill: &dyn Fn(u64) -> f32| {
        let count: usize = shape.iter().map(|&dim| dim as usize).product();
        let state = hash_name(name, seed);
        let mut values = Vec::with_capacity(count);
        for index in 0..count {
            values.push(fill(combine(state, index)));
        }
        weights.insert(name.to_string(), TensorData { shape, values });
    };
    push(&specs.embed.name, specs.embed.shape.clone(), &|state| {
        noise(state, 0.08)
    });
    push(
        &specs.final_norm.name,
        specs.final_norm.shape.clone(),
        &|state| 1.0 + noise(state, 0.08),
    );
    push(&specs.lm_head.name, specs.lm_head.shape.clone(), &|state| {
        noise(state, 0.08)
    });
    for layer in &specs.layers {
        for norm in [
            &layer.input_layernorm,
            &layer.post_attention_layernorm,
            &layer.pre_feedforward_layernorm,
            &layer.post_feedforward_layernorm,
        ] {
            push(&norm.name, norm.shape.clone(), &|state| noise(state, 0.08));
        }
        for matrix in [
            &layer.q_proj,
            &layer.k_proj,
            &layer.v_proj,
            &layer.o_proj,
            &layer.attn_gate_proj,
            &layer.mlp_gate_proj,
            &layer.mlp_up_proj,
            &layer.mlp_down_proj,
        ] {
            push(&matrix.name, matrix.shape.clone(), &|state| {
                noise(state, 0.05)
            });
        }
    }
    weights
}

fn hash_name(name: &str, seed: u64) -> u64 {
    let mut state = seed ^ 0x9E37_79B9_7F4A_7C15;
    for byte in name.bytes() {
        state = state
            .wrapping_mul(0x1000_0000_01B3)
            .wrapping_add(u64::from(byte));
        state ^= state >> 29;
    }
    state
}

fn combine(state: u64, index: usize) -> u64 {
    let mut value = state.wrapping_add((index as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

fn noise(state: u64, amplitude: f32) -> f32 {
    let unit = ((state >> 11) as f64) / 9_007_199_254_740_992.0;
    ((unit * 2.0 - 1.0) * f64::from(amplitude)) as f32
}

pub fn write_safetensors(path: &Path, weights: &BTreeMap<String, TensorData>) {
    let mut header = Map::new();
    let mut data = Vec::new();
    for (name, tensor) in weights {
        let start = data.len() as u64;
        for &value in &tensor.values {
            data.extend_from_slice(&value.to_ne_bytes());
        }
        let end = data.len() as u64;
        header.insert(
            name.clone(),
            json!({
                "dtype": "F32",
                "shape": tensor.shape,
                "data_offsets": [start, end]
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&Value::Object(header)).expect("serialize header");
    let mut file = File::create(path).expect("create safetensors");
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .expect("write header length");
    file.write_all(&header_bytes).expect("write header");
    file.write_all(&data).expect("write tensor data");
}

pub fn write_engine_model_dir(dir: &TempDir, weights: &BTreeMap<String, TensorData>) {
    dir.write("config.json", &synthetic_config_value().to_string());
    write_safetensors(&dir.path().join("model.safetensors"), weights);
}

pub fn write_engine_model_dir_with_config_value(
    dir: &TempDir,
    config_value: &Value,
    weights: &BTreeMap<String, TensorData>,
) {
    dir.write("config.json", &config_value.to_string());
    write_safetensors(&dir.path().join("model.safetensors"), weights);
}

pub fn resolve_plugin_path() -> PathBuf {
    if let Some(path) = std::env::var_os("KESTREL_REF_PLUGIN_PATH") {
        return PathBuf::from(path);
    }
    let debug_dir = match std::env::var_os("CARGO_TARGET_DIR") {
        Some(target_dir) => PathBuf::from(target_dir).join("debug"),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("target")
            .join("debug"),
    };
    let library = if cfg!(target_os = "windows") {
        "kestrel_backend_cpu.dll"
    } else if cfg!(target_os = "macos") {
        "libkestrel_backend_cpu.dylib"
    } else {
        "libkestrel_backend_cpu.so"
    };
    debug_dir.join(library)
}

pub fn require_plugin_path() -> PathBuf {
    let path = resolve_plugin_path();
    assert!(
        path.is_file(),
        "reference backend plugin not found at {}; build it with `cargo build --manifest-path crates/Cargo.toml -p kestrel-backend-cpu`",
        path.display()
    );
    path
}

pub struct PackageFixture {
    pub path: PathBuf,
}

impl PackageFixture {
    pub fn load() -> Option<Self> {
        if let Some(path) =
            std::env::var_os("KESTREL_MODEL_PACKAGE_PATH").filter(|value| !value.is_empty())
        {
            return Some(Self {
                path: PathBuf::from(path),
            });
        }
        let debug_dir = match std::env::var_os("CARGO_TARGET_DIR") {
            Some(target_dir) => PathBuf::from(target_dir).join("debug"),
            None => PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("target")
                .join("debug"),
        };
        let library = if cfg!(target_os = "windows") {
            "kestrel_model_glimmer.dll"
        } else if cfg!(target_os = "macos") {
            "libkestrel_model_glimmer.dylib"
        } else {
            "libkestrel_model_glimmer.so"
        };
        let source = debug_dir.join(library);
        source.is_file().then_some(Self { path: source })
    }
}
