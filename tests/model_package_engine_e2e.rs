// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

mod common;
mod dflash2_fixture;
mod vision_fixture;

use common::naive::NaiveModel;
use common::vision_naive::NaiveVision;
use common::{
    PackageFixture, TempDir, require_plugin_path, synthetic_config, write_engine_model_dir,
};
use kestrel_backend::{
    ModelCreateConfig, ModelFinishReason, ModelGenerateRequest, ModelMediaItem, ModelPackage,
    ModelThinkingBudget,
};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use serde_json::json;

const MAX_CONTEXT: usize = 16;
const MAX_SEQUENCES: usize = 2;
const BLOCK_SIZE: usize = 4;
const KV_BLOCKS: usize = 16;
const PROMPT_A: [u32; 5] = [5, 12, 33, 7, 19];
const PROMPT_B: [u32; 3] = [7, 8, 9];

fn model_create_config(
    model_dir: &std::path::Path,
    plugin_path: &std::path::Path,
    options: serde_json::Map<String, serde_json::Value>,
) -> ModelCreateConfig {
    ModelCreateConfig {
        model_dir: model_dir.to_path_buf(),
        backend_plugin_path: plugin_path.to_path_buf(),
        device_index: 0,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        max_context: MAX_CONTEXT,
        max_sequences: MAX_SEQUENCES,
        block_size: BLOCK_SIZE,
        kv_blocks: Some(KV_BLOCKS),
        options,
    }
}

fn greedy_request(prompt: Vec<u32>, max_new_tokens: usize) -> ModelGenerateRequest {
    ModelGenerateRequest {
        prompt,
        max_new_tokens,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        seed: 0,
        stop_tokens: Vec::new(),
        session_id: 0,
        thinking_budget: None,
        media: Vec::new(),
    }
}

fn request_with_session(
    prompt: Vec<u32>,
    session_id: u64,
    max_new_tokens: usize,
) -> ModelGenerateRequest {
    ModelGenerateRequest {
        session_id,
        ..greedy_request(prompt, max_new_tokens)
    }
}

fn options() -> serde_json::Map<String, serde_json::Value> {
    let value = json!({"denseQuant": "none", "prefillChunkTokens": 2, "vramReserveBytes": 0});
    value.as_object().expect("options object").clone()
}

#[test]
fn glimmer_model_package_engine_generates_through_abi() {
    let Some(fixture) = PackageFixture::load() else {
        eprintln!("skipping Glimmer package engine e2e: package library unavailable");
        return;
    };
    let package = ModelPackage::load(&fixture.path).expect("load Glimmer package");
    let plugin_path = require_plugin_path();
    let config = synthetic_config();
    let weights = common::synthetic_raw_weights(&config, 0x51A7);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let model_dir = TempDir::new("kestrel-glimmer-package-engine");
    write_engine_model_dir(&model_dir, &weights);

    let mut engine = package
        .create_engine(&model_create_config(
            model_dir.path(),
            &plugin_path,
            options(),
        ))
        .expect("create package engine");
    let expected_a = naive.greedy(&PROMPT_A, 4);
    let expected_b = naive.greedy(&PROMPT_B, 3);
    let requests = vec![
        greedy_request(PROMPT_A.to_vec(), 4),
        greedy_request(PROMPT_B.to_vec(), 3),
    ];
    let outputs = engine.generate(&requests).expect("package generate");
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].tokens, expected_a);
    assert_eq!(outputs[1].tokens, expected_b);
    assert!(
        outputs
            .iter()
            .all(|output| output.finish_reason == ModelFinishReason::Length)
    );

    let mut streamed = Vec::new();
    let streamed_outputs = engine
        .generate_streaming(&requests, |index, token| streamed.push((index, token)))
        .expect("package streaming");
    assert_eq!(streamed_outputs, outputs);
    let expected_stream: Vec<(usize, u32)> = outputs
        .iter()
        .enumerate()
        .flat_map(|(index, output)| output.tokens.iter().map(move |&token| (index, token)))
        .collect();
    assert_eq!(streamed, expected_stream);

    let stop_token = expected_a[2];
    let stop_request = ModelGenerateRequest {
        stop_tokens: vec![stop_token],
        ..greedy_request(PROMPT_A.to_vec(), 4)
    };
    let stop_outputs = engine
        .generate(std::slice::from_ref(&stop_request))
        .expect("package stop");
    let stop_index = expected_a
        .iter()
        .position(|&token| token == stop_token)
        .expect("stop token present");
    assert_eq!(stop_outputs[0].tokens, expected_a[..=stop_index]);
    assert_eq!(stop_outputs[0].finish_reason, ModelFinishReason::StopToken);

    let budget_request = ModelGenerateRequest {
        thinking_budget: Some(ModelThinkingBudget {
            max_tokens: 1,
            close_token: 299,
        }),
        ..greedy_request(PROMPT_A.to_vec(), 3)
    };
    let budget_outputs = engine
        .generate(std::slice::from_ref(&budget_request))
        .expect("package thinking budget");
    assert_eq!(budget_outputs[0].tokens.len(), 3);
    assert_eq!(budget_outputs[0].tokens[0], expected_a[0]);
    assert_eq!(budget_outputs[0].tokens[1], 299);
    assert_eq!(budget_outputs[0].finish_reason, ModelFinishReason::Length);

    let stats = engine.stats().expect("engine stats");
    assert!(!stats.prefix_cache_available);
    assert!(!stats.expert_offload_available);
    assert!(!stats.kv_tier_available);
    assert_eq!(stats.draft_rounds, 0);
}

#[test]
fn glimmer_model_package_engine_rejects_invalid_options_and_devices() {
    let Some(fixture) = PackageFixture::load() else {
        return;
    };
    let package = ModelPackage::load(&fixture.path).expect("load Glimmer package");
    let plugin_path = require_plugin_path();
    let config = synthetic_config();
    let weights = common::synthetic_raw_weights(&config, 0x51A7);
    let model_dir = TempDir::new("kestrel-glimmer-package-errors");
    write_engine_model_dir(&model_dir, &weights);

    for options in [
        json!({"denseQuant": "fp8"}),
        json!({"kvQuant": "bf16"}),
        json!({"kvQuant": 4}),
        json!({"unknownKey": 1}),
        json!({"maxContext": 64}),
        json!({"prefillChunkTokens": 0}),
        json!({"prefixCacheMb": -1}),
        json!({"prefixCacheMb": 1.5}),
        json!({"prefixCacheMb": "abc"}),
        json!({"dflash2ModelDir": ""}),
        json!({"disableDflash2": "maybe"}),
        json!({"disableDflash2": true, "dflash2ModelDir": "dir"}),
        json!({"dflash2DenseQuant": "fp8"}),
    ] {
        let error = package
            .create_engine(&model_create_config(
                model_dir.path(),
                &plugin_path,
                options.as_object().expect("options").clone(),
            ))
            .expect_err("invalid options must fail closed");
        assert!(
            error.to_string().contains("INVALID_ARG"),
            "{options}: unexpected error '{error}'"
        );
    }
    let mut bad_device = model_create_config(model_dir.path(), &plugin_path, options());
    bad_device.device_index = 1;
    let error = package
        .create_engine(&bad_device)
        .expect_err("out-of-range device index must fail");
    assert!(
        error.to_string().contains("INVALID_ARG"),
        "unexpected error: {error}"
    );
}

#[test]
fn glimmer_model_package_engine_prefix_cache_hits_through_abi_session_ids() {
    let Some(fixture) = PackageFixture::load() else {
        eprintln!("skipping Glimmer package prefix-cache e2e: package library unavailable");
        return;
    };
    let package = ModelPackage::load(&fixture.path).expect("load Glimmer package");
    let plugin_path = require_plugin_path();
    let config = synthetic_config();
    let weights = common::synthetic_raw_weights(&config, 0x51A7);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let model_dir = TempDir::new("kestrel-glimmer-package-prefix");
    write_engine_model_dir(&model_dir, &weights);
    let mut prefix_options = options();
    prefix_options.insert("prefixCacheMb".to_string(), json!("1"));
    let mut engine = package
        .create_engine(&model_create_config(
            model_dir.path(),
            &plugin_path,
            prefix_options,
        ))
        .expect("create prefix-cache package engine");

    let prompt_a = PROMPT_A.to_vec();
    let expected_a = naive.greedy(&prompt_a, 2);
    let out1 = engine
        .generate(&[request_with_session(prompt_a.clone(), 42, 2)])
        .expect("package turn 1");
    assert_eq!(out1[0].tokens, expected_a);
    let stats_after_turn1 = engine.stats().expect("stats after turn 1");
    assert!(stats_after_turn1.prefix_cache_available);
    assert_eq!(stats_after_turn1.prefix_hits, 0);
    assert_eq!(stats_after_turn1.prefix_misses, 1);
    assert_eq!(stats_after_turn1.prefix_matched_tokens, 0);
    assert_eq!(stats_after_turn1.prefix_cached_blocks, 1);
    assert_eq!(stats_after_turn1.prefix_evictions, 0);

    let mut prompt_b = prompt_a.clone();
    prompt_b.extend_from_slice(&out1[0].tokens);
    prompt_b.extend_from_slice(&[10, 12, 14]);
    let expected_b = naive.greedy(&prompt_b, 2);
    let out2 = engine
        .generate(&[request_with_session(prompt_b.clone(), 42, 2)])
        .expect("package turn 2");
    assert_eq!(out2[0].tokens, expected_b);
    let processed = (prompt_a.len() + out1[0].tokens.len() - 1) as u64;
    let stats = engine.stats().expect("stats after turn 2");
    assert!(stats.prefix_cache_available);
    assert_eq!(stats.prefix_hits, 1);
    assert_eq!(stats.prefix_misses, 1);
    assert_eq!(stats.prefix_matched_tokens, processed);
    assert_eq!(stats.prefix_cached_blocks, 1);
    assert_eq!(stats.prefix_evictions, 0);
}

#[test]
fn glimmer_model_package_engine_dflash2_sidecar_matches_baseline_and_reports_stats() {
    let Some(fixture) = PackageFixture::load() else {
        eprintln!("skipping Glimmer package dflash2 e2e: package library unavailable");
        return;
    };
    let package = ModelPackage::load(&fixture.path).expect("load Glimmer package");
    let plugin_path = require_plugin_path();
    let config = synthetic_config();
    let weights = common::synthetic_raw_weights(&config, 0x51A7);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let model_dir = TempDir::new("kestrel-glimmer-package-dflash2");
    write_engine_model_dir(&model_dir, &weights);
    dflash2_fixture::write_draft_sidecar(
        &model_dir.path().join("dflash2"),
        &common::synthetic_config_value(),
    );
    let mut engine = package
        .create_engine(&model_create_config(
            model_dir.path(),
            &plugin_path,
            options(),
        ))
        .expect("create auto-sidecar package engine");
    let prompt = PROMPT_A.to_vec();
    let expected = naive.greedy(&prompt, 6);
    let outputs = engine
        .generate(&[greedy_request(prompt, 6)])
        .expect("package dflash2 generate");
    assert_eq!(outputs[0].tokens, expected, "package DFlash2 parity");
    assert_eq!(outputs[0].finish_reason, ModelFinishReason::Length);
    let stats = engine.stats().expect("engine stats");
    assert!(stats.draft_rounds > 0, "stats: {stats:?}");
    assert!(stats.draft_proposed > 0, "stats: {stats:?}");
    assert!(
        stats.draft_accepted <= stats.draft_proposed,
        "stats: {stats:?}"
    );
    assert_eq!(
        stats.trimmed_tokens,
        stats.draft_proposed - stats.draft_accepted,
        "stats: {stats:?}"
    );
    assert!(stats.verified_tokens > 0, "stats: {stats:?}");
    assert!(stats.delivered_tokens > 0, "stats: {stats:?}");
    assert!(!stats.prefix_cache_available);
}

#[test]
fn glimmer_model_package_engine_quantized_kv_matches_dense_through_abi() {
    let Some(fixture) = PackageFixture::load() else {
        eprintln!("skipping Glimmer package quantized KV test: package library unavailable");
        return;
    };
    let package = ModelPackage::load(&fixture.path).expect("load Glimmer package");
    let plugin_path = require_plugin_path();
    let config_value = common::quant_synthetic_config_value();
    let config = kestrel_model_glimmer::GlimmerConfig::from_json_str(&config_value.to_string())
        .expect("quant config");
    let weights = common::synthetic_raw_weights(&config, 11);
    let model_dir = TempDir::new("kestrel-glimmer-package-quant-kv");
    common::write_engine_model_dir_with_config_value(&model_dir, &config_value, &weights);
    let requests = vec![
        greedy_request(PROMPT_A.to_vec(), 2),
        greedy_request(PROMPT_B.to_vec(), 3),
    ];
    let mut dense_engine = package
        .create_engine(&model_create_config(
            model_dir.path(),
            &plugin_path,
            options(),
        ))
        .expect("create dense package engine");
    let dense = dense_engine.generate(&requests).expect("dense generate");
    for kv_quant in ["int8", "fp8", "w4"] {
        let mut kv_options = options();
        kv_options.insert("kvQuant".to_string(), json!(kv_quant));
        let mut engine = package
            .create_engine(&model_create_config(
                model_dir.path(),
                &plugin_path,
                kv_options,
            ))
            .expect("create quantized package engine");
        let outputs = engine.generate(&requests).expect("quantized generate");
        assert_eq!(outputs.len(), dense.len(), "{kv_quant}");
        for (output, expected) in outputs.iter().zip(dense.iter()) {
            assert_eq!(
                output.tokens, expected.tokens,
                "{kv_quant} package engine tokens diverged from dense"
            );
            assert_eq!(output.finish_reason, expected.finish_reason);
        }
    }
}

#[test]
fn glimmer_model_package_engine_media_generates_through_abi() {
    let Some(fixture) = PackageFixture::load() else {
        eprintln!("skipping Glimmer package media engine e2e: package library unavailable");
        return;
    };
    let package = ModelPackage::load(&fixture.path).expect("load Glimmer package");
    let plugin_path = require_plugin_path();
    let config = vision_fixture::vision_config();
    let weights = vision_fixture::synthetic_vision_weights(&config, 0x51A7);
    let model_dir = TempDir::new("kestrel-glimmer-package-media-engine");
    vision_fixture::write_vision_engine_model_dir(&model_dir, &weights);
    let naive_vision = NaiveVision::from_raw_weights(&config, &weights);
    let image = vision_fixture::test_image(20, 12, 3);
    let (rows, grid) = naive_vision.encode(&image);
    let visual = grid.num_merged_tokens();
    let mut prompt = vec![5u32, 12, common::SYNTH_IMAGE_START];
    prompt.extend(std::iter::repeat_n(common::SYNTH_IMAGE, visual));
    prompt.push(common::SYNTH_IMAGE_END);
    prompt.extend_from_slice(&[7, 19, 23, 31]);
    let positions: Vec<u32> = (3..3 + visual as u32).collect();
    let expected = NaiveModel::from_raw_weights(&config, &weights)
        .greedy_with_media(&prompt, &positions, &rows, 3);
    let media = ModelMediaItem {
        media_index: 0,
        kind: 0,
        width: 20,
        height: 12,
        frame_count: 1,
        content_hash: kestrel_model_protocol::fnv1a_64_rgb_image(20, 12, &image.data),
        grid_t: 1,
        grid_h: grid.merged_h as u32,
        grid_w: grid.merged_w as u32,
        token_offset: 2,
        token_count: grid.prompt_token_count() as u32,
        pixels: image.data,
        visual_token_positions: positions.clone(),
    };
    let mut options = serde_json::Map::new();
    options.insert("denseQuant".to_string(), json!("none"));
    options.insert("prefillChunkTokens".to_string(), json!(11));
    options.insert("vramReserveBytes".to_string(), json!(0));
    let mut engine = package
        .create_engine(&ModelCreateConfig {
            model_dir: model_dir.path().to_path_buf(),
            backend_plugin_path: plugin_path,
            device_index: 0,
            compute_dtype: Some(KESTREL_DTYPE_F32),
            max_context: 64,
            max_sequences: 2,
            block_size: 4,
            kv_blocks: Some(64),
            options,
        })
        .expect("create package media engine");
    let request = ModelGenerateRequest {
        prompt,
        max_new_tokens: 3,
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        seed: 0,
        stop_tokens: Vec::new(),
        session_id: 0,
        thinking_budget: None,
        media: vec![media],
    };
    let outputs = engine
        .generate(std::slice::from_ref(&request))
        .expect("package media generate");
    assert_eq!(outputs[0].tokens, expected);
    assert_eq!(outputs[0].finish_reason, ModelFinishReason::Length);
}
