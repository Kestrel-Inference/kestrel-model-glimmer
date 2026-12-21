// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Muse-Glimmer vision end-to-end tests: geometry/preprocessing golden, naive
//! ViT tower reference, multi-image equivalence, media chat/engine injection,
//! chunked prefill parity, repeated images, prefix-cache bypass, DFlash2 eager
//! fallback, capability/planning and fail-closed behavior.

mod common;
mod dflash2_fixture;
mod vision_fixture;

use std::collections::BTreeMap;
use std::fs;

use common::naive::NaiveModel;
use common::vision_naive::NaiveVision;
use common::{
    SYNTH_IMAGE, SYNTH_IMAGE_END, SYNTH_IMAGE_START, TempDir, TensorData, require_plugin_path,
    synthetic_config,
};
use dflash2_fixture::write_draft_sidecar;
use kestrel_backend::{Context, Plugin, Stream};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{FinishReason, GenerateRequest, RequestMedia, SamplingParams};
use kestrel_model_glimmer::vision::{VisionImage, plan_vision_grid, vision_weight_bytes_estimate};
use kestrel_model_glimmer::{
    GlimmerConfig, GlimmerEngine, GlimmerEngineConfig, GlimmerKvQuant, GlimmerModel,
    GlimmerWeightQuant,
};
use kestrel_model_protocol::fnv1a_64_rgb_image;
use kestrel_weights::{WeightReader, decode_to_f32};
use vision_fixture::{
    TINY_PATCH, synthetic_vision_weights, test_image, vision_config, vision_config_of,
    vision_config_value, write_vision_engine_model_dir,
};

const MAX_CONTEXT: usize = 64;
const BLOCK_SIZE: usize = 4;
const KV_BLOCKS: usize = 64;
const WEIGHT_SEED: u64 = 0x51A7;

fn vision_fixture() -> (TempDir, GlimmerConfig, BTreeMap<String, TensorData>) {
    let config = vision_config();
    let weights = synthetic_vision_weights(&config, WEIGHT_SEED);
    let dir = TempDir::new("kestrel-glimmer-vision-model");
    write_vision_engine_model_dir(&dir, &weights);
    (dir, config, weights)
}

fn text_only_fixture() -> (TempDir, GlimmerConfig, BTreeMap<String, TensorData>) {
    let config = synthetic_config();
    let weights = common::synthetic_raw_weights(&config, WEIGHT_SEED);
    let dir = TempDir::new("kestrel-glimmer-text-model");
    common::write_engine_model_dir(&dir, &weights);
    (dir, config, weights)
}

fn engine_config(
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
        dflash2_model_dir: None,
        disable_dflash2: false,
        dflash2_dense_quant: None,
    }
}

fn load_model(
    plugin_path: &std::path::Path,
    model_dir: &std::path::Path,
) -> (Plugin, Context, Stream, GlimmerModel) {
    let config = GlimmerConfig::from_dir(model_dir).expect("config");
    let reader = WeightReader::open(model_dir).expect("weights");
    let plugin = Plugin::load(plugin_path).expect("plugin");
    let context = plugin.open_context(0).expect("context");
    let stream = context.create_stream().expect("stream");
    let model = GlimmerModel::load(
        &context,
        &stream,
        config,
        kestrel_model_glimmer::model::WeightSource::Resident(&reader),
        kestrel_model_glimmer::model::GlimmerLoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: KV_BLOCKS,
            max_sequences: 2,
            prefill_chunk_tokens: 16,
            quant: GlimmerWeightQuant::Dense,
            kv_quant: GlimmerKvQuant::None,
        },
    )
    .expect("load model");
    (plugin, context, stream, model)
}

fn encode_with_tower(
    context: &Context,
    stream: &Stream,
    model: &GlimmerModel,
    images: &[VisionImage],
) -> (Vec<f32>, usize) {
    let vision = model.vision_runtime().expect("vision runtime");
    let encoded = vision
        .encode_batch(context, stream, images)
        .expect("encode batch");
    let text_hidden = vision.text_hidden_size();
    let count = encoded.rows * text_hidden;
    let mut bytes = vec![0u8; count * 4];
    context
        .copy_d2h(stream, &encoded.buffer, 0, &mut bytes)
        .expect("copy encoded");
    let values = decode_to_f32(&bytes, KESTREL_DTYPE_F32).expect("decode");
    (values, encoded.rows)
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len(), "comparison length");
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn flatten_rows(rows: &[Vec<f32>]) -> Vec<f32> {
    rows.iter().flatten().copied().collect()
}

#[test]
fn vision_tower_matches_naive_reference_and_multi_image_equivalence() {
    let plugin_path = require_plugin_path();
    let (dir, config, weights) = vision_fixture();
    let (_plugin, context, stream, model) = load_model(&plugin_path, dir.path());
    assert!(model.vision_runtime().is_some());
    let naive = NaiveVision::from_raw_weights(&config, &weights);
    let vision_cfg = vision_config_of(&config);

    let cases = [
        test_image(20, 12, 1),
        test_image(32, 8, 2),
        test_image(8, 8, 3),
    ];
    let mut single_outputs: Vec<(Vec<f32>, usize)> = Vec::new();
    for (index, original) in cases.iter().enumerate() {
        let grid = plan_vision_grid(vision_cfg, original.width, original.height).expect("grid");
        let image = VisionImage::from_original(original, &grid, TINY_PATCH).expect("vi image");
        let (actual, rows) =
            encode_with_tower(&context, &stream, &model, std::slice::from_ref(&image));
        assert_eq!(rows, grid.num_merged_tokens(), "case {index} rows");
        let (expected_rows, expected_grid) = naive.encode(original);
        assert_eq!(expected_grid, grid);
        let expected = flatten_rows(&expected_rows);
        let diff = max_abs_diff(&actual, &expected);
        assert!(
            diff < 1e-4,
            "case {index} tower vs naive max diff {diff} exceeds tolerance"
        );
        single_outputs.push((actual, rows));
    }

    // Multi-image batch equals the concatenation of per-image encodes.
    let images: Vec<VisionImage> = cases
        .iter()
        .map(|original| {
            let grid = plan_vision_grid(vision_cfg, original.width, original.height).expect("grid");
            VisionImage::from_original(original, &grid, TINY_PATCH).expect("vi image")
        })
        .collect();
    let (batch_values, batch_rows) = encode_with_tower(&context, &stream, &model, &images);
    let total_expected_rows: usize = single_outputs.iter().map(|(_, rows)| *rows).sum();
    assert_eq!(batch_rows, total_expected_rows);
    let mut concatenated = Vec::new();
    for (values, _) in &single_outputs {
        concatenated.extend_from_slice(values);
    }
    assert_eq!(batch_values.len(), concatenated.len());
    let diff = max_abs_diff(&batch_values, &concatenated);
    assert!(diff < 1e-5, "multi-image batch diff {diff}");

    // Repeating one image yields repeated projected rows.
    let repeated = vec![images[1].clone(), images[1].clone()];
    let (repeat_values, repeat_rows) = encode_with_tower(&context, &stream, &model, &repeated);
    let single = &single_outputs[1];
    assert_eq!(repeat_rows, single.1 * 2);
    let mut expected_repeat = single.0.clone();
    expected_repeat.extend_from_slice(&single.0);
    assert!(max_abs_diff(&repeat_values, &expected_repeat) < 1e-5);
}

#[test]
fn text_only_logits_unchanged_with_and_without_vision_weights() {
    let plugin_path = require_plugin_path();
    let (vision_dir, config, vision_weights) = vision_fixture();
    let (text_dir, _, text_weights) = text_only_fixture();
    let prompt = [5u32, 12, 33, 7, 19];
    let expected = NaiveModel::from_raw_weights(&config, &vision_weights).logits(&prompt);
    for dir in [vision_dir.path(), text_dir.path()] {
        let (_plugin, context, stream, mut model) = load_model(&plugin_path, dir);
        let positions: Vec<u32> = (0..prompt.len() as u32).collect();
        let slots: Vec<i32> = (0..prompt.len() as i32).collect();
        let block_table = [0i32, 1];
        let seq_lens = [prompt.len() as u32];
        let query_lens = [prompt.len() as u32];
        let input = kestrel_model_glimmer::GlimmerForwardInput {
            token_ids: &prompt,
            positions: &positions,
            slot_mapping: &slots,
            block_table: &block_table,
            max_blocks_per_seq: block_table.len(),
            seq_lens: &seq_lens,
            query_lens: &query_lens,
        };
        model
            .forward_last_logits(&context, &stream, &input)
            .expect("forward");
        let mut bytes = vec![0u8; common::SYNTH_VOCAB * 4];
        context
            .copy_d2h(&stream, model.logits_buffer(), 0, &mut bytes)
            .expect("copy logits");
        let actual = decode_to_f32(&bytes, KESTREL_DTYPE_F32).expect("decode");
        let diff = max_abs_diff(&actual, &expected);
        assert!(diff < 1e-4, "text-only logits diff {diff}");
    }
    assert!(!text_weights.is_empty());
    // Vision weights add device memory to the plan estimate.
    let estimate = vision_weight_bytes_estimate(&config, KESTREL_DTYPE_F32).expect("estimate");
    assert!(estimate > 0);
    let no_vision = synthetic_config();
    assert!(vision_weight_bytes_estimate(&no_vision, KESTREL_DTYPE_F32).is_err());
}

fn prompt_with_media_images(
    images: &[(usize, usize, u8)],
    config: &GlimmerConfig,
) -> (Vec<u32>, Vec<RequestMedia>) {
    let vision = vision_config_of(config);
    let mut tokens = vec![5u32, 12];
    let mut media = Vec::new();
    for (media_index, &(width, height, seed)) in images.iter().enumerate() {
        let offset = tokens.len();
        let grid = plan_vision_grid(vision, width, height).expect("grid");
        let visual = grid.num_merged_tokens();
        tokens.push(SYNTH_IMAGE_START);
        tokens.extend(std::iter::repeat_n(SYNTH_IMAGE, visual));
        tokens.push(SYNTH_IMAGE_END);
        let original = test_image(width, height, seed);
        let pixels = original.data;
        let hash = fnv1a_64_rgb_image(width as u32, height as u32, &pixels);
        let first_visual = (offset + 1) as u32;
        let last_visual = (offset + 1 + visual) as u32;
        media.push(RequestMedia {
            media_index: media_index as u32,
            kind: 0,
            width: width as u32,
            height: height as u32,
            frame_count: 1,
            content_hash: hash,
            grid_t: 1,
            grid_h: grid.merged_h as u32,
            grid_w: grid.merged_w as u32,
            token_offset: offset as u32,
            token_count: grid.prompt_token_count() as u32,
            pixels,
            visual_token_positions: (first_visual..last_visual).collect(),
        });
    }
    tokens.extend_from_slice(&[7, 19, 23, 31]);
    (tokens, media)
}

fn media_request(prompt: Vec<u32>, media: Vec<RequestMedia>, max_new: usize) -> GenerateRequest {
    GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt,
        max_new_tokens: max_new,
        sampling: SamplingParams::greedy(),
        stop_tokens: Vec::new(),
        media,
    }
}

fn naive_media_rows(
    config: &GlimmerConfig,
    weights: &BTreeMap<String, TensorData>,
    images: &[(usize, usize, u8)],
) -> Vec<Vec<f32>> {
    let naive = NaiveVision::from_raw_weights(config, weights);
    let mut rows = Vec::new();
    for &(width, height, seed) in images {
        let image = test_image(width, height, seed);
        let (encoded, _) = naive.encode(&image);
        rows.extend(encoded);
    }
    rows
}

#[test]
fn engine_media_matches_naive_and_chunked_prefill_parity() {
    let plugin_path = require_plugin_path();
    let (dir, config, weights) = vision_fixture();
    let image_specs = [(20usize, 12usize, 7u8)];
    let (prompt, media) = prompt_with_media_images(&image_specs, &config);
    assert!(prompt.len() + 4 <= MAX_CONTEXT);
    let positions = media[0].visual_token_positions.clone();
    let rows = naive_media_rows(&config, &weights, &image_specs);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let expected_greedy = naive.greedy_with_media(&prompt, &positions, &rows, 4);
    let request = media_request(prompt.clone(), media, 4);

    let mut outputs = Vec::new();
    for chunk in [512usize, 7usize, 11usize] {
        let mut engine =
            GlimmerEngine::load(&plugin_path, dir.path(), engine_config(chunk, Some(0)))
                .expect("load engine");
        let output = engine
            .generate_batch(std::slice::from_ref(&request))
            .unwrap_or_else(|error| panic!("chunk {chunk}: media generate failed: {error}"));
        assert_eq!(output[0].finish_reason, FinishReason::Length);
        assert_eq!(
            output[0].tokens, expected_greedy,
            "chunk {chunk}: media greedy diverged from naive reference"
        );
        outputs.push(output[0].tokens.clone());
    }
    for output in &outputs[1..] {
        assert_eq!(
            output, &outputs[0],
            "chunked prefill diverged from single chunk"
        );
    }
}

#[test]
fn engine_media_multi_image_matches_naive_across_chunks() {
    let plugin_path = require_plugin_path();
    let (dir, config, weights) = vision_fixture();
    let image_specs = [(20usize, 12usize, 4u8), (32usize, 8usize, 6u8)];
    let (prompt, media) = prompt_with_media_images(&image_specs, &config);
    assert_eq!(media.len(), 2);
    assert!(prompt.len() + 3 <= MAX_CONTEXT);
    let mut positions = Vec::new();
    for item in &media {
        positions.extend_from_slice(&item.visual_token_positions);
    }
    let rows = naive_media_rows(&config, &weights, &image_specs);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let expected = naive.greedy_with_media(&prompt, &positions, &rows, 3);
    let request = media_request(prompt, media, 3);
    for chunk in [512usize, 11usize] {
        let mut engine =
            GlimmerEngine::load(&plugin_path, dir.path(), engine_config(chunk, Some(0)))
                .expect("load");
        let output = engine
            .generate_batch(std::slice::from_ref(&request))
            .unwrap_or_else(|error| panic!("chunk {chunk}: multi-image failed: {error}"));
        assert_eq!(output[0].tokens, expected, "chunk {chunk}");
    }
}

#[test]
fn engine_media_repeated_image_reuses_projection() {
    let plugin_path = require_plugin_path();
    let (dir, config, weights) = vision_fixture();
    let image_specs = [(32usize, 8usize, 9u8), (32usize, 8usize, 9u8)];
    let (prompt, media) = prompt_with_media_images(&image_specs, &config);
    assert_eq!(media.len(), 2);
    assert!(prompt.len() + 3 <= MAX_CONTEXT);
    let mut positions = Vec::new();
    let mut rows = Vec::new();
    let naive = NaiveVision::from_raw_weights(&config, &weights);
    let single = naive.encode(&test_image(32, 8, 9)).0;
    for item in &media {
        positions.extend_from_slice(&item.visual_token_positions);
        rows.extend(single.clone());
    }
    let naive_text = NaiveModel::from_raw_weights(&config, &weights);
    let expected = naive_text.greedy_with_media(&prompt, &positions, &rows, 3);
    let request = media_request(prompt, media, 3);
    let mut engine =
        GlimmerEngine::load(&plugin_path, dir.path(), engine_config(9, Some(0))).expect("load");
    let output = engine
        .generate_batch(std::slice::from_ref(&request))
        .expect("repeated media generate");
    assert_eq!(output[0].tokens, expected);
}

#[test]
fn engine_media_prefix_cache_bypass_and_vision_capability() {
    let plugin_path = require_plugin_path();
    let (dir, config, _weights) = vision_fixture();
    let (prompt, media) = prompt_with_media_images(&[(32, 8, 3)], &config);
    let mut request = media_request(prompt, media, 2);
    request.session_id = 42;
    let mut engine = GlimmerEngine::load(
        &plugin_path,
        dir.path(),
        engine_config(16, Some(1024 * 1024)),
    )
    .expect("load prefix engine");
    assert!(engine.prefix_cache_enabled());
    let out1 = engine
        .generate_batch(std::slice::from_ref(&request))
        .expect("media turn1");
    let out2 = engine
        .generate_batch(std::slice::from_ref(&request))
        .expect("media turn2");
    assert_eq!(out1, out2);
    let stats = engine.prefix_cache_stats().expect("stats");
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.misses, 0);
    assert_eq!(stats.snapshots, 0);
    assert_eq!(stats.cached_sessions, 0);

    // Protocol capability detection sees vision weights in the checkpoint.
    let protocol_dir = TempDir::new("kestrel-glimmer-vision-protocol-cap");
    let weights = synthetic_vision_weights(&config, WEIGHT_SEED);
    vision_fixture::write_vision_protocol_model_dir(&protocol_dir, &weights);
    let protocol = kestrel_model_glimmer::protocol::GlimmerProtocol::new(protocol_dir.path())
        .expect("protocol");
    let info = kestrel_model_protocol::ModelProtocol::info(&protocol).expect("info");
    assert!(info.capabilities.contains(&"vision".to_string()));
}

#[test]
fn engine_media_dflash2_request_falls_back_to_eager_and_text_spec_still_works() {
    let plugin_path = require_plugin_path();
    let (dir, config, weights) = vision_fixture();
    let draft_dir = TempDir::new("kestrel-glimmer-vision-draft");
    write_draft_sidecar(draft_dir.path(), &vision_config_value());
    let image_specs = [(20usize, 12usize, 5u8)];
    let (prompt, media) = prompt_with_media_images(&image_specs, &config);
    let positions = media[0].visual_token_positions.clone();
    let rows = naive_media_rows(&config, &weights, &image_specs);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let expected = naive.greedy_with_media(&prompt, &positions, &rows, 3);
    let request = media_request(prompt.clone(), media, 3);

    // Non-spec baseline.
    let mut baseline =
        GlimmerEngine::load(&plugin_path, dir.path(), engine_config(8, Some(0))).expect("base");
    let base_out = baseline
        .generate_batch(std::slice::from_ref(&request))
        .expect("baseline media");
    assert_eq!(base_out[0].tokens, expected);

    // Engine with DFlash2 sidecar: media request uses eager run_sequence.
    let mut config_spec = engine_config(8, Some(0));
    config_spec.dflash2_model_dir = Some(draft_dir.path().to_path_buf());
    let mut spec =
        GlimmerEngine::load(&plugin_path, dir.path(), config_spec.clone()).expect("spec engine");
    assert!(spec.dflash2_active());
    let spec_out = spec
        .generate_batch(std::slice::from_ref(&request))
        .expect("spec media");
    assert_eq!(spec_out[0].tokens, expected);
    assert_eq!(spec.spec_stats().draft_rounds, 0);

    // Text-only request after media request still matches baseline.
    let text_prompt: Vec<u32> = (0..10).map(|i| 5 + i as u32).collect();
    let expected_text = naive.greedy(&text_prompt, 4);
    let text_request = media_request(text_prompt, Vec::new(), 4);
    let spec_text = spec
        .generate_batch(std::slice::from_ref(&text_request))
        .expect("spec text");
    assert_eq!(spec_text[0].tokens, expected_text);
    assert!(spec.spec_stats().draft_rounds > 0);
    let _ = fs::metadata(dir.path()).is_ok();
}

#[test]
fn engine_media_fails_closed_without_vision_tower_and_validates_media() {
    let plugin_path = require_plugin_path();
    let (dir, _config, _weights) = text_only_fixture();
    let mut engine =
        GlimmerEngine::load(&plugin_path, dir.path(), engine_config(16, Some(0))).expect("load");
    let mut tokens = vec![5u32, 12, SYNTH_IMAGE_START];
    tokens.extend(std::iter::repeat_n(SYNTH_IMAGE, 4));
    tokens.push(SYNTH_IMAGE_END);
    tokens.extend_from_slice(&[7, 19]);
    let media = RequestMedia {
        media_index: 0,
        kind: 0,
        width: 8,
        height: 8,
        frame_count: 1,
        content_hash: fnv1a_64_rgb_image(8, 8, &test_image(8, 8, 1).data),
        grid_t: 1,
        grid_h: 1,
        grid_w: 1,
        token_offset: 2,
        token_count: 6,
        pixels: test_image(8, 8, 1).data,
        visual_token_positions: vec![3, 4, 5, 6],
    };
    let error = engine
        .generate_batch(std::slice::from_ref(&media_request(
            tokens.clone(),
            vec![media.clone()],
            2,
        )))
        .expect_err("missing tower must fail closed");
    assert!(
        error.to_string().contains("vision"),
        "unexpected error: {error}"
    );

    // Text-only engine rejects raw image tokens without media descriptors.
    let error = engine
        .generate_batch(std::slice::from_ref(&media_request(
            tokens.clone(),
            Vec::new(),
            2,
        )))
        .expect_err("image token without media must fail");
    assert!(error.to_string().contains("vision"));

    // With a real vision tower fixture, malformed media descriptors fail closed.
    let (vision_dir, vision_config, _) = vision_fixture();
    let mut vision_engine =
        GlimmerEngine::load(&plugin_path, vision_dir.path(), engine_config(16, Some(0)))
            .expect("load vision engine");
    let (prompt, valid) = prompt_with_media_images(&[(8, 8, 1)], &vision_config);
    let mut bad_kind = valid[0].clone();
    bad_kind.kind = 1;
    let error = vision_engine
        .generate_batch(&[media_request(prompt.clone(), vec![bad_kind], 2)])
        .expect_err("video kind must fail");
    assert!(error.to_string().contains("kind"), "{error}");
    let mut bad_hash = valid[0].clone();
    bad_hash.content_hash ^= 1;
    let error = vision_engine
        .generate_batch(&[media_request(prompt.clone(), vec![bad_hash], 2)])
        .expect_err("bad hash must fail");
    assert!(error.to_string().contains("content_hash"), "{error}");
    let mut bad_positions = valid[0].clone();
    bad_positions.visual_token_positions.pop();
    let error = vision_engine
        .generate_batch(&[media_request(prompt.clone(), vec![bad_positions], 2)])
        .expect_err("bad visual positions must fail");
    assert!(
        error.to_string().contains("visual_token_positions"),
        "{error}"
    );
    let mut bad_frame = valid[0].clone();
    bad_frame.frame_count = 2;
    let mut doubled_pixels = bad_frame.pixels.clone();
    doubled_pixels.extend_from_slice(&bad_frame.pixels);
    bad_frame.pixels = doubled_pixels;
    let error = vision_engine
        .generate_batch(&[media_request(prompt, vec![bad_frame], 2)])
        .expect_err("multi-frame must fail");
    assert!(error.to_string().contains("single-frame"), "{error}");
}

#[test]
fn vision_weight_loader_validates_shapes_biases_and_rejects_quantized_sources() {
    let plugin_path = require_plugin_path();
    let config_value = vision_config_value();
    let config = vision_config();
    let weights = synthetic_vision_weights(&config, WEIGHT_SEED);

    let load_error = |mut custom: BTreeMap<String, TensorData>| -> String {
        let dir = TempDir::new("kestrel-glimmer-vision-bad-weights");
        dir.write("config.json", &config_value.to_string());
        common::write_safetensors(&dir.path().join("model.safetensors"), &custom);
        let error = GlimmerEngine::load(&plugin_path, dir.path(), engine_config(16, Some(0)))
            .err()
            .expect("invalid vision weights must fail closed");
        let _ = &mut custom;
        error.to_string()
    };

    let mut missing = weights.clone();
    missing.remove("model.vision_tower.layers.0.mlp.fc1.bias");
    let message = load_error(missing);
    assert!(
        message.contains("fc1.bias") || message.contains("missing"),
        "{message}"
    );

    let mut wrong_shape = weights.clone();
    wrong_shape.insert(
        "model.vision_tower.layers.0.attn.q_proj.bias".to_string(),
        TensorData {
            shape: vec![1],
            values: vec![0.0],
        },
    );
    let message = load_error(wrong_shape);
    assert!(message.contains("shape"), "{message}");

    let mut unexpected_bias = weights.clone();
    unexpected_bias.insert(
        "model.vision_adapter.fc1.bias".to_string(),
        TensorData {
            shape: vec![32],
            values: vec![0.0; 32],
        },
    );
    let message = load_error(unexpected_bias);
    assert!(message.contains("unexpected"), "{message}");

    let mut quantized = weights.clone();
    quantized.insert(
        "model.vision_tower.patch_embedder.patch_embedding.weight_scale".to_string(),
        TensorData {
            shape: vec![1],
            values: vec![1.0],
        },
    );
    let message = load_error(quantized);
    assert!(message.contains("quantized"), "{message}");

    // Estimate covers the full tower/adapter/projection and is dtype-scaled.
    let f32_bytes = vision_weight_bytes_estimate(&config, KESTREL_DTYPE_F32).expect("f32");
    let f16_bytes =
        vision_weight_bytes_estimate(&config, kestrel_backend_abi::KESTREL_DTYPE_F16).expect("f16");
    assert_eq!(f32_bytes, f16_bytes * 2);
    assert!(f32_bytes > 0);
}

#[test]
fn mixed_vision_projection_matches_dense_reference() {
    use common::raw::{RawTensor, write_raw_safetensors};
    use kestrel_weights::{
        dequantize_nvfp4_canonical_f32, fp8_e4m3_to_f32, quantize_nvfp4_canonical,
        split_nvfp4_scales_with_global,
    };
    let mut config_json = vision_config_value();
    config_json["vision_config"]["intermediate_size"] = serde_json::json!(64);
    let config = GlimmerConfig::from_value(&config_json).expect("config");
    let mut golden = synthetic_vision_weights(&config, WEIGHT_SEED);
    let mut tensors = Vec::new();
    for (name, tensor) in &mut golden {
        let shape = tensor.shape.clone();
        if name.ends_with("layers.0.mlp.fc1.weight") {
            let (codes, canonical) =
                quantize_nvfp4_canonical(&tensor.values, 64, 16, 0.5, name).unwrap();
            let (scales, global) = split_nvfp4_scales_with_global(&canonical).unwrap();
            tensor.values = dequantize_nvfp4_canonical_f32(&codes, &canonical, 64, 16).unwrap();
            tensors.push(RawTensor {
                name: name.clone(),
                dtype: "U8",
                shape: vec![64, 8],
                bytes: codes,
            });
            tensors.push(RawTensor {
                name: format!("{name}_scale"),
                dtype: "F8_E4M3",
                shape: vec![64, 1],
                bytes: scales.to_vec(),
            });
            tensors.push(RawTensor {
                name: format!("{name}_scale_2"),
                dtype: "F32",
                shape: vec![1],
                bytes: global.to_le_bytes().to_vec(),
            });
        } else if name.ends_with("layers.0.mlp.fc2.weight") {
            let codes: Vec<u8> = (0..1024)
                .map(|i| if i % 3 == 0 { 0xb8 } else { 0x38 })
                .collect();
            let scales: Vec<u8> = (0..32).map(|i| 121 + i % 3).collect();
            tensor.values = codes
                .iter()
                .enumerate()
                .map(|(i, &v)| fp8_e4m3_to_f32(v) * 2.0f32.powi(i32::from(scales[i / 32]) - 127))
                .collect();
            tensors.push(RawTensor {
                name: name.clone(),
                dtype: "F8_E4M3",
                shape,
                bytes: codes,
            });
            tensors.push(RawTensor {
                name: format!("{name}_scale_inv"),
                dtype: "U8",
                shape: vec![16, 2],
                bytes: scales,
            });
        } else {
            tensors.push(RawTensor {
                name: name.clone(),
                dtype: "F32",
                shape,
                bytes: tensor.values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            });
        }
    }
    let dir = TempDir::new("mixed-vision");
    dir.write("config.json", &config_json.to_string());
    write_raw_safetensors(&dir.path().join("model.safetensors"), &tensors);
    let (_plugin, context, stream, model) = load_model(&require_plugin_path(), dir.path());
    let original = test_image(20, 12, 1);
    let naive = NaiveVision::from_raw_weights(&config, &golden);
    let (expected, grid) = naive.encode(&original);
    let image = VisionImage::from_original(&original, &grid, TINY_PATCH).expect("image");
    let (actual, _) = encode_with_tower(&context, &stream, &model, &[image]);
    let diff = max_abs_diff(&actual, &flatten_rows(&expected));
    assert!(diff < 1e-4, "tower error {diff}");
}
