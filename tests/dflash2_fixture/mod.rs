// SPDX-License-Identifier: Apache-2.0
#![allow(
    dead_code,
    reason = "Each integration binary uses a subset of the shared fixture"
)]

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{GenerateOutput, GenerateRequest, SamplingParams};
use kestrel_model_glimmer::{
    GlimmerConfig, GlimmerEngine, GlimmerEngineConfig, GlimmerKvQuant, GlimmerWeightQuant,
    model_tensor_specs,
};
use kestrel_weights::encode_f32_values;
use serde_json::{Map, Value, json};

use super::common::TensorData;

pub const MAX_CONTEXT: usize = 64;
pub const BLOCK_SIZE: usize = 4;
pub const KV_BLOCKS: usize = 64;
pub const WEIGHT_SEED: u64 = 0x51A7;

pub fn draft_config_json(target_config: &Value) -> Value {
    let text = target_config
        .get("text_config")
        .expect("target text_config");
    let hidden = text["hidden_size"].as_u64().expect("hidden_size") as usize;
    let vocab = text["vocab_size"].as_u64().expect("vocab_size") as usize;
    let head_dim = text["head_dim"].as_u64().expect("head_dim") as usize;
    let num_layers = text["num_hidden_layers"].as_u64().expect("layers") as usize;
    assert!(hidden.is_multiple_of(head_dim));
    let num_heads = hidden / head_dim;
    let target_layer_ids: Vec<usize> = if num_layers >= 3 { vec![0, 2] } else { vec![0] };
    json!({
        "architectures": ["DFlash2DraftModel"],
        "hidden_size": hidden,
        "vocab_size": vocab,
        "num_hidden_layers": 1,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_heads.min(2),
        "head_dim": head_dim,
        "intermediate_size": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10_000.0,
        "sliding_window": 16,
        "block_size": BLOCK_SIZE,
        "is_causal": true,
        "use_gemma_norm": false,
        "is_neox_style": true,
        "rope_is_neox_style": true,
        "partial_rotary_factor": 1.0,
        "attention_bias": false,
        "hidden_act": "silu",
        "rope_scaling": {
            "rope_theta": 10_000.0,
            "partial_rotary_factor": 1.0,
            "rope_type": "default",
            "use_fope": false
        },
        "dflash_config": {
            "block_size": BLOCK_SIZE,
            "target_layer_ids": target_layer_ids,
            "num_target_layers": null,
            "mask_token_id": 7,
            "attention_mode": "gqa",
            "conv_kernel_size": 2,
            "conv_group_size": 16,
            "selector_rank": 8,
            "selector_top_k": 4,
            "output_multiplier": 1.0,
            "final_logit_softcapping": null,
            "projector_type": null,
            "attention_sink_bias": false,
            "attention_value_scale": null
        }
    })
}

fn values(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|index| {
            let raw = ((index * 13 + seed * 7) % 17) as f32 / 17.0;
            (raw - 0.4) * 0.08
        })
        .collect()
}

pub fn write_draft_sidecar(dir: &Path, target_config: &Value) {
    let spec = draft_config_json(target_config);
    let hidden = spec["hidden_size"].as_u64().expect("hidden") as usize;
    let vocab = spec["vocab_size"].as_u64().expect("vocab") as usize;
    let num_heads = spec["num_attention_heads"].as_u64().expect("heads") as usize;
    let head_dim = spec["head_dim"].as_u64().expect("head_dim") as usize;
    let kv_heads = spec["num_key_value_heads"].as_u64().expect("kv_heads") as usize;
    let intermediate = spec["intermediate_size"].as_u64().expect("inter") as usize;
    let targets = spec["dflash_config"]["target_layer_ids"]
        .as_array()
        .expect("target layers")
        .len();
    let rank = spec["dflash_config"]["selector_rank"]
        .as_u64()
        .expect("rank") as usize;
    let q_dim = num_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let conv_width = 2 * 2 * (hidden / 16);

    let mut header = Map::new();
    let mut data = Vec::new();
    let mut push = |name: &str, shape: &[u64], tensor: &[f32]| {
        let start = data.len() as u64;
        let encoded = encode_f32_values(tensor, KESTREL_DTYPE_F32).expect("encode f32 tensor");
        data.extend_from_slice(&encoded);
        let end = data.len() as u64;
        header.insert(
            name.to_string(),
            json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    };
    push(
        "fc.weight",
        &[hidden as u64, (targets * hidden) as u64],
        &values(hidden * targets * hidden, 1),
    );
    push("hidden_norm.weight", &[hidden as u64], &vec![1.0; hidden]);
    push("norm.weight", &[hidden as u64], &vec![1.0; hidden]);
    push(
        "candidate_selector.hidden_projection.weight",
        &[rank as u64, hidden as u64],
        &values(rank * hidden, 2),
    );
    push(
        "candidate_selector.predecessor_codebook",
        &[vocab as u64, rank as u64],
        &values(vocab * rank, 3),
    );
    push(
        "candidate_selector.successor_codebook",
        &[vocab as u64, rank as u64],
        &values(vocab * rank, 4),
    );
    let prefix = "layers.0";
    push(
        &format!("{prefix}.input_layernorm.weight"),
        &[hidden as u64],
        &vec![1.0; hidden],
    );
    push(
        &format!("{prefix}.post_attention_layernorm.weight"),
        &[hidden as u64],
        &vec![1.0; hidden],
    );
    push(
        &format!("{prefix}.self_attn.q_proj.weight"),
        &[q_dim as u64, hidden as u64],
        &values(q_dim * hidden, 11),
    );
    push(
        &format!("{prefix}.self_attn.k_proj.weight"),
        &[kv_dim as u64, hidden as u64],
        &values(kv_dim * hidden, 12),
    );
    push(
        &format!("{prefix}.self_attn.v_proj.weight"),
        &[kv_dim as u64, hidden as u64],
        &values(kv_dim * hidden, 13),
    );
    push(
        &format!("{prefix}.self_attn.o_proj.weight"),
        &[hidden as u64, q_dim as u64],
        &values(hidden * q_dim, 14),
    );
    push(
        &format!("{prefix}.self_attn.q_norm.weight"),
        &[head_dim as u64],
        &vec![1.0; head_dim],
    );
    push(
        &format!("{prefix}.self_attn.k_norm.weight"),
        &[head_dim as u64],
        &vec![1.0; head_dim],
    );
    push(
        &format!("{prefix}.attention_conv.kernel_projection.weight"),
        &[conv_width as u64, hidden as u64],
        &values(conv_width * hidden, 15),
    );
    push(
        &format!("{prefix}.attention_conv.base_kernel"),
        &[2, 2, hidden as u64],
        &values(4 * hidden, 16),
    );
    push(
        &format!("{prefix}.mlp.gate_proj.weight"),
        &[intermediate as u64, hidden as u64],
        &values(intermediate * hidden, 17),
    );
    push(
        &format!("{prefix}.mlp.up_proj.weight"),
        &[intermediate as u64, hidden as u64],
        &values(intermediate * hidden, 18),
    );
    push(
        &format!("{prefix}.mlp.down_proj.weight"),
        &[hidden as u64, intermediate as u64],
        &values(hidden * intermediate, 19),
    );
    push(
        &format!("{prefix}.mlp_conv.kernel_projection.weight"),
        &[conv_width as u64, hidden as u64],
        &values(conv_width * hidden, 20),
    );
    push(
        &format!("{prefix}.mlp_conv.base_kernel"),
        &[2, 2, hidden as u64],
        &values(4 * hidden, 21),
    );
    fs::create_dir_all(dir).expect("create draft dir");
    fs::write(dir.join("config.json"), spec.to_string()).expect("write draft config");
    let header_text = Value::Object(header).to_string();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header_text.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header_text.as_bytes());
    bytes.extend_from_slice(&data);
    fs::write(dir.join("model.safetensors"), bytes).expect("write draft weights");
}

/// Chooses a well-conditioned mask token and returns the draft `norm.weight`
/// that makes the draft proposal collapse to `desired_token`.
pub fn crafted_norm_weight(
    weights: &BTreeMap<String, TensorData>,
    desired_token: u32,
) -> (i64, Vec<f32>) {
    let config = GlimmerConfig::from_json_str(&super::common::synthetic_config_value().to_string())
        .expect("synthetic config");
    let specs = model_tensor_specs(&config.text);
    let embed = &weights
        .get(&specs.embed.name)
        .expect("embed weights")
        .values;
    let lm_head = &weights
        .get(&specs.lm_head.name)
        .expect("lm_head weights")
        .values;
    let hidden = config.text.hidden_size;
    let vocab = config.text.vocab_size;
    let desired_row =
        &lm_head[desired_token as usize * hidden..(desired_token as usize + 1) * hidden];

    let mut mask_token = 1usize;
    let mut mask_row = Vec::new();
    let mut best_min_abs = 0.0f32;
    for token in 1..vocab.min(512) {
        let row = &embed[token * hidden..(token + 1) * hidden];
        let min_abs = row
            .iter()
            .map(|value| value.abs())
            .fold(f32::INFINITY, f32::min);
        if min_abs > best_min_abs {
            best_min_abs = min_abs;
            mask_token = token;
            mask_row = row.to_vec();
        }
    }
    assert!(
        best_min_abs > 1e-8,
        "no well-conditioned mask embedding row"
    );
    let mean_square = mask_row.iter().map(|v| v * v).sum::<f32>() / hidden as f32;
    let rms = (mean_square + 1e-6).sqrt();
    let norm_weight: Vec<f32> = desired_row
        .iter()
        .zip(mask_row.iter())
        .map(|(&target, &source)| target * rms / source)
        .collect();
    (mask_token as i64, norm_weight)
}

/// Writes a crafted draft sidecar around `block_size` whose greedy selector
/// always proposes the token encoded by `norm_weight` (used to exercise the
/// full-accept branch deterministically).
pub fn write_crafted_draft_sidecar(
    dir: &Path,
    target_config: &Value,
    block_size: usize,
    mask_token_id: i64,
    norm_weight: &[f32],
) {
    let mut spec = draft_config_json(target_config);
    spec["block_size"] = json!(block_size);
    spec["sliding_window"] = json!(16);
    spec["dflash_config"]["block_size"] = json!(block_size);
    spec["dflash_config"]["selector_top_k"] = json!(1);
    spec["dflash_config"]["mask_token_id"] = json!(mask_token_id);
    let hidden = spec["hidden_size"].as_u64().expect("hidden") as usize;
    let vocab = spec["vocab_size"].as_u64().expect("vocab") as usize;
    let num_heads = spec["num_attention_heads"].as_u64().expect("heads") as usize;
    let head_dim = spec["head_dim"].as_u64().expect("head_dim") as usize;
    let kv_heads = spec["num_key_value_heads"].as_u64().expect("kv_heads") as usize;
    let intermediate = spec["intermediate_size"].as_u64().expect("inter") as usize;
    let targets = spec["dflash_config"]["target_layer_ids"]
        .as_array()
        .expect("target layers")
        .len();
    let rank = spec["dflash_config"]["selector_rank"]
        .as_u64()
        .expect("rank") as usize;
    let q_dim = num_heads * head_dim;
    let kv_dim = kv_heads * head_dim;
    let conv_width = 2 * 2 * (hidden / 16);
    let zeros = |len: usize| vec![0.0f32; len];
    let ones = |len: usize| vec![1.0f32; len];

    let mut header = Map::new();
    let mut data = Vec::new();
    let mut push = |name: &str, shape: &[u64], tensor: &[f32]| {
        let start = data.len() as u64;
        let encoded = encode_f32_values(tensor, KESTREL_DTYPE_F32).expect("encode f32 tensor");
        data.extend_from_slice(&encoded);
        let end = data.len() as u64;
        header.insert(
            name.to_string(),
            json!({
                "dtype": "F32",
                "shape": shape,
                "data_offsets": [start, end],
            }),
        );
    };
    push(
        "fc.weight",
        &[hidden as u64, (targets * hidden) as u64],
        &zeros(hidden * targets * hidden),
    );
    push("hidden_norm.weight", &[hidden as u64], &ones(hidden));
    push("norm.weight", &[hidden as u64], norm_weight);
    push(
        "candidate_selector.hidden_projection.weight",
        &[rank as u64, hidden as u64],
        &zeros(rank * hidden),
    );
    push(
        "candidate_selector.predecessor_codebook",
        &[vocab as u64, rank as u64],
        &zeros(vocab * rank),
    );
    push(
        "candidate_selector.successor_codebook",
        &[vocab as u64, rank as u64],
        &zeros(vocab * rank),
    );
    let prefix = "layers.0";
    push(
        &format!("{prefix}.input_layernorm.weight"),
        &[hidden as u64],
        &ones(hidden),
    );
    push(
        &format!("{prefix}.post_attention_layernorm.weight"),
        &[hidden as u64],
        &ones(hidden),
    );
    push(
        &format!("{prefix}.self_attn.q_proj.weight"),
        &[q_dim as u64, hidden as u64],
        &zeros(q_dim * hidden),
    );
    push(
        &format!("{prefix}.self_attn.k_proj.weight"),
        &[kv_dim as u64, hidden as u64],
        &zeros(kv_dim * hidden),
    );
    push(
        &format!("{prefix}.self_attn.v_proj.weight"),
        &[kv_dim as u64, hidden as u64],
        &zeros(kv_dim * hidden),
    );
    push(
        &format!("{prefix}.self_attn.o_proj.weight"),
        &[hidden as u64, q_dim as u64],
        &zeros(hidden * q_dim),
    );
    push(
        &format!("{prefix}.self_attn.q_norm.weight"),
        &[head_dim as u64],
        &ones(head_dim),
    );
    push(
        &format!("{prefix}.self_attn.k_norm.weight"),
        &[head_dim as u64],
        &ones(head_dim),
    );
    push(
        &format!("{prefix}.attention_conv.kernel_projection.weight"),
        &[conv_width as u64, hidden as u64],
        &zeros(conv_width * hidden),
    );
    push(
        &format!("{prefix}.attention_conv.base_kernel"),
        &[2, 2, hidden as u64],
        &zeros(4 * hidden),
    );
    push(
        &format!("{prefix}.mlp.gate_proj.weight"),
        &[intermediate as u64, hidden as u64],
        &zeros(intermediate * hidden),
    );
    push(
        &format!("{prefix}.mlp.up_proj.weight"),
        &[intermediate as u64, hidden as u64],
        &zeros(intermediate * hidden),
    );
    push(
        &format!("{prefix}.mlp.down_proj.weight"),
        &[hidden as u64, intermediate as u64],
        &zeros(hidden * intermediate),
    );
    push(
        &format!("{prefix}.mlp_conv.kernel_projection.weight"),
        &[conv_width as u64, hidden as u64],
        &zeros(conv_width * hidden),
    );
    push(
        &format!("{prefix}.mlp_conv.base_kernel"),
        &[2, 2, hidden as u64],
        &zeros(4 * hidden),
    );
    fs::create_dir_all(dir).expect("create crafted draft dir");
    fs::write(dir.join("config.json"), spec.to_string()).expect("write crafted config");
    let header_text = Value::Object(header).to_string();
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header_text.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header_text.as_bytes());
    bytes.extend_from_slice(&data);
    fs::write(dir.join("model.safetensors"), bytes).expect("write crafted weights");
}

pub fn engine_config(
    dflash2_model_dir: Option<PathBuf>,
    prefill_chunk_tokens: usize,
    prefix_cache_bytes: Option<u64>,
) -> GlimmerEngineConfig {
    GlimmerEngineConfig {
        max_context: MAX_CONTEXT,
        max_sequences: 2,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS),
        prefill_chunk_tokens,
        post_load_vram_reserve_bytes: 0,
        dense_quant: Some(GlimmerWeightQuant::Dense),
        kv_quant: Some(GlimmerKvQuant::None),
        prefix_cache_bytes,
        dflash2_model_dir,
        disable_dflash2: false,
        dflash2_dense_quant: None,
    }
}

pub fn greedy_request(prompt: &[u32], max_new_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt: prompt.to_vec(),
        max_new_tokens,
        sampling: SamplingParams::greedy(),
        stop_tokens: Vec::new(),
        media: Vec::new(),
    }
}

pub fn sampled_request(prompt: &[u32], max_new_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt: prompt.to_vec(),
        max_new_tokens,
        sampling: SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            top_k: 20,
            min_p: 0.0,
            seed: 42,
        },
        stop_tokens: Vec::new(),
        media: Vec::new(),
    }
}

pub fn per_request_traces(
    engine: &mut GlimmerEngine,
    requests: &[GenerateRequest],
) -> (Vec<GenerateOutput>, Vec<Vec<u32>>) {
    let mut traces = vec![Vec::new(); requests.len()];
    let outputs = engine
        .generate_batch_streaming(requests, |index, token| traces[index].push(token))
        .expect("streaming generate");
    (outputs, traces)
}
