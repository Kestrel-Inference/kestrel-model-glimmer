// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

mod common;

use std::path::Path;

use common::{
    TempDir, quant_synthetic_config_value, require_plugin_path, synthetic_raw_weights,
    write_engine_model_dir_with_config_value,
};
use kestrel_backend::Plugin;
use kestrel_backend_abi::{KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_engine::{FinishReason, GenerateRequest, SamplingParams};
use kestrel_kv::PagedKvPool;
use kestrel_model_glimmer::{
    GlimmerConfig, GlimmerEngine, GlimmerEngineConfig, GlimmerForwardInput, GlimmerKvQuant,
    GlimmerModel, GlimmerWeightQuant,
};
use kestrel_weights::WeightReader;

const MAX_CONTEXT: usize = 32;
const BLOCK_SIZE: usize = 4;
const KV_BLOCKS: usize = 8;
const PROMPT: [u32; 5] = [5, 12, 33, 7, 19];
const NEXT_TOKEN: u32 = 41;
const LONG_PROMPT: [u32; 12] = [5, 12, 33, 7, 19, 41, 8, 17, 26, 3, 44, 9];

fn write_fixture() -> TempDir {
    let config = common::quant_synthetic_config();
    let weights = synthetic_raw_weights(&config, 0x51A7);
    let dir = TempDir::new("kestrel-glimmer-quant-kv");
    write_engine_model_dir_with_config_value(&dir, &quant_synthetic_config_value(), &weights);
    dir
}

fn write_fixture_with_seed(seed: u64) -> TempDir {
    let value = quant_synthetic_config_value();
    let config = GlimmerConfig::from_json_str(&value.to_string()).expect("parse config");
    let weights = synthetic_raw_weights(&config, seed);
    let dir = TempDir::new("kestrel-glimmer-quant-kv-seed");
    write_engine_model_dir_with_config_value(&dir, &value, &weights);
    dir
}

fn read_logits(
    ctx: &kestrel_backend::Context,
    stream: &kestrel_backend::Stream,
    model: &GlimmerModel,
) -> Vec<f32> {
    let elem = if model.compute_dtype() == KESTREL_DTYPE_F32 {
        4
    } else {
        2
    };
    let mut bytes = vec![0u8; common::SYNTH_VOCAB * elem];
    ctx.copy_d2h(stream, model.logits_buffer(), 0, &mut bytes)
        .expect("copy logits");
    kestrel_weights::decode_to_f32(&bytes, model.compute_dtype()).expect("decode logits")
}

#[allow(
    clippy::too_many_arguments,
    reason = "Fixtures specify independent tensor shapes and reference inputs"
)]
fn run_prefill_and_decode(
    plugin_path: &Path,
    model_dir: &Path,
    compute_dtype: u32,
    prefill_chunk_tokens: usize,
    weight_quant: GlimmerWeightQuant,
    kv_quant: GlimmerKvQuant,
    prompt: &[u32],
    decode_token: Option<u32>,
) -> (Plugin, Vec<f32>, Option<Vec<f32>>) {
    let config = GlimmerConfig::from_dir(model_dir).expect("parse config");
    let reader = WeightReader::open(model_dir).expect("open weights");
    let plugin = Plugin::load(plugin_path).expect("load plugin");
    let context = plugin.open_context(0).expect("open context");
    let stream = context.create_stream().expect("create stream");
    let mut model = GlimmerModel::load(
        &context,
        &stream,
        config,
        kestrel_model_glimmer::model::WeightSource::Resident(&reader),
        kestrel_model_glimmer::model::GlimmerLoadConfig {
            compute_dtype,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: KV_BLOCKS,
            max_sequences: 1,
            prefill_chunk_tokens,
            quant: weight_quant,
            kv_quant,
        },
    )
    .expect("load Glimmer model");
    assert_eq!(model.kv_quant(), kv_quant);
    let prompt_i32: Vec<i32> = prompt.iter().map(|&token| token as i32).collect();
    let mut pool = PagedKvPool::new(KV_BLOCKS, BLOCK_SIZE, false);
    pool.register_sequence(1, &prompt_i32, false)
        .expect("register sequence");
    let mut cursor = 0usize;
    while cursor < prompt.len() {
        let chunk_len = prefill_chunk_tokens.min(prompt.len() - cursor);
        let chunk_end = cursor + chunk_len;
        let slots = pool.append_slots(1, chunk_len).expect("append slots");
        let positions: Vec<u32> = (cursor..chunk_end)
            .map(|position| position as u32)
            .collect();
        let block_table = pool.block_table(1).expect("block table").to_vec();
        let max_blocks_per_seq = block_table.len();
        let input = GlimmerForwardInput {
            token_ids: &prompt[cursor..chunk_end],
            positions: &positions,
            slot_mapping: &slots,
            block_table: &block_table,
            max_blocks_per_seq,
            seq_lens: &[chunk_end as u32],
            query_lens: &[chunk_len as u32],
        };
        model
            .forward_last_logits(&context, &stream, &input)
            .expect("prefill chunk");
        cursor = chunk_end;
    }
    let prefill_logits = read_logits(&context, &stream, &model);
    let decode_logits = decode_token.map(|token| {
        let slots = pool.append_slots(1, 1).expect("append decode slot");
        let slot = match slots.as_slice() {
            [slot] => *slot,
            other => panic!("unexpected decode slot count {}", other.len()),
        };
        let position = prompt.len() as u32;
        let seq_len = (prompt.len() + 1) as u32;
        let block_table = pool.block_table(1).expect("block table").to_vec();
        let max_blocks_per_seq = block_table.len();
        let input = GlimmerForwardInput {
            token_ids: &[token],
            positions: &[position],
            slot_mapping: &[slot],
            block_table: &block_table,
            max_blocks_per_seq,
            seq_lens: &[seq_len],
            query_lens: &[1],
        };
        model
            .forward_last_logits(&context, &stream, &input)
            .expect("decode forward");
        read_logits(&context, &stream, &model)
    });
    (plugin, prefill_logits, decode_logits)
}

fn max_abs_diff(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len(), "logits length");
    actual
        .iter()
        .zip(expected.iter())
        .map(|(&a, &b)| {
            assert!(a.is_finite() && b.is_finite(), "non-finite logit");
            (a - b).abs()
        })
        .fold(0.0f32, f32::max)
}

#[test]
fn quantized_kv_forward_matches_dense_reference() {
    let dir = write_fixture();
    let plugin_path = require_plugin_path();
    let (_keep_dense, dense_prefill, dense_decode) = run_prefill_and_decode(
        &plugin_path,
        dir.path(),
        KESTREL_DTYPE_F32,
        512,
        GlimmerWeightQuant::Dense,
        GlimmerKvQuant::None,
        &PROMPT,
        Some(NEXT_TOKEN),
    );
    let dense_decode = dense_decode.expect("dense decode logits");
    for (kv_quant, tolerance) in [
        (GlimmerKvQuant::Int8, 2e-2f32),
        (GlimmerKvQuant::Fp8, 2e-2f32),
        (GlimmerKvQuant::W4, 7e-2f32),
    ] {
        let (_keep, prefill, decode) = run_prefill_and_decode(
            &plugin_path,
            dir.path(),
            KESTREL_DTYPE_F32,
            512,
            GlimmerWeightQuant::Dense,
            kv_quant,
            &PROMPT,
            Some(NEXT_TOKEN),
        );
        let decode = decode.expect("decode logits");
        let prefill_diff = max_abs_diff(&prefill, &dense_prefill);
        let decode_diff = max_abs_diff(&decode, &dense_decode);
        assert!(
            prefill_diff <= tolerance,
            "{kv_quant:?} prefill logits diff {prefill_diff} > {tolerance}"
        );
        assert!(
            decode_diff <= tolerance,
            "{kv_quant:?} decode logits diff {decode_diff} > {tolerance}"
        );
    }
    // Also exercise F16 compute views through the extension ops.
    let (_keep_dense16, dense_prefill16, dense_decode16) = run_prefill_and_decode(
        &plugin_path,
        dir.path(),
        KESTREL_DTYPE_F16,
        512,
        GlimmerWeightQuant::Dense,
        GlimmerKvQuant::None,
        &PROMPT,
        Some(NEXT_TOKEN),
    );
    let dense_decode16 = dense_decode16.expect("dense f16 decode logits");
    for (kv_quant, tolerance) in [
        (GlimmerKvQuant::Int8, 5e-2f32),
        (GlimmerKvQuant::W4, 1e-1f32),
    ] {
        let (_keep, prefill, decode) = run_prefill_and_decode(
            &plugin_path,
            dir.path(),
            KESTREL_DTYPE_F16,
            512,
            GlimmerWeightQuant::Dense,
            kv_quant,
            &PROMPT,
            Some(NEXT_TOKEN),
        );
        let decode = decode.expect("decode logits");
        let prefill_diff = max_abs_diff(&prefill, &dense_prefill16);
        let decode_diff = max_abs_diff(&decode, &dense_decode16);
        assert!(
            prefill_diff <= tolerance,
            "{kv_quant:?} f16 prefill logits diff {prefill_diff} > {tolerance}"
        );
        assert!(
            decode_diff <= tolerance,
            "{kv_quant:?} f16 decode logits diff {decode_diff} > {tolerance}"
        );
    }
}

#[test]
fn w4_chunked_sliding_ring_long_prompt_matches_dense() {
    let dir = write_fixture();
    let plugin_path = require_plugin_path();
    let (_dense_keep, dense_prefill, dense_decode) = run_prefill_and_decode(
        &plugin_path,
        dir.path(),
        KESTREL_DTYPE_F32,
        2,
        GlimmerWeightQuant::Dense,
        GlimmerKvQuant::None,
        &LONG_PROMPT,
        Some(NEXT_TOKEN),
    );
    let dense_decode = dense_decode.expect("dense decode logits");
    for (kv_quant, tolerance) in [
        (GlimmerKvQuant::Int8, 3e-2f32),
        (GlimmerKvQuant::Fp8, 3e-2f32),
        (GlimmerKvQuant::W4, 7e-2f32),
    ] {
        let (_keep, prefill, decode) = run_prefill_and_decode(
            &plugin_path,
            dir.path(),
            KESTREL_DTYPE_F32,
            2,
            GlimmerWeightQuant::Dense,
            kv_quant,
            &LONG_PROMPT,
            Some(NEXT_TOKEN),
        );
        let prefill_diff = max_abs_diff(&prefill, &dense_prefill);
        let decode_diff = max_abs_diff(&decode.expect("decode logits"), &dense_decode);
        assert!(
            prefill_diff <= tolerance,
            "{kv_quant:?} chunked prefill logits diff {prefill_diff} > {tolerance}"
        );
        assert!(
            decode_diff <= tolerance,
            "{kv_quant:?} chunked decode logits diff {decode_diff} > {tolerance}"
        );
    }
}

fn load_model_for_bytes(
    plugin_path: &Path,
    model_dir: &Path,
    compute_dtype: u32,
    kv_quant: GlimmerKvQuant,
) -> (Plugin, GlimmerModel) {
    let config = GlimmerConfig::from_dir(model_dir).expect("parse config");
    let reader = WeightReader::open(model_dir).expect("open weights");
    let plugin = Plugin::load(plugin_path).expect("load plugin");
    let context = plugin.open_context(0).expect("open context");
    let stream = context.create_stream().expect("create stream");
    let model = GlimmerModel::load(
        &context,
        &stream,
        config,
        kestrel_model_glimmer::model::WeightSource::Resident(&reader),
        kestrel_model_glimmer::model::GlimmerLoadConfig {
            compute_dtype,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: KV_BLOCKS,
            max_sequences: 1,
            prefill_chunk_tokens: 2,
            quant: GlimmerWeightQuant::Dense,
            kv_quant,
        },
    )
    .expect("load Glimmer model");
    (plugin, model)
}

#[test]
fn quantized_kv_cache_bytes_match_canonical_row_geometry() {
    let dir = write_fixture();
    let plugin_path = require_plugin_path();
    // Synthetic quant config: 3 layers = 2 sliding + 1 full, 1 kv head,
    // head_dim 32, sliding ring = 1 block of 4 tokens per sequence.
    let f32_dense_expected = 10_240u64;
    let f32_int8_expected = 2_720u64;
    let f32_w4_expected = 1_440u64;
    let (_keep, dense_f32) = load_model_for_bytes(
        &plugin_path,
        dir.path(),
        KESTREL_DTYPE_F32,
        GlimmerKvQuant::None,
    );
    assert_eq!(dense_f32.kv_cache_bytes(), f32_dense_expected);
    let (_keep, int8_f32) = load_model_for_bytes(
        &plugin_path,
        dir.path(),
        KESTREL_DTYPE_F32,
        GlimmerKvQuant::Int8,
    );
    assert_eq!(int8_f32.kv_cache_bytes(), f32_int8_expected);
    let (_keep, fp8_f32) = load_model_for_bytes(
        &plugin_path,
        dir.path(),
        KESTREL_DTYPE_F32,
        GlimmerKvQuant::Fp8,
    );
    assert_eq!(fp8_f32.kv_cache_bytes(), f32_int8_expected);
    let (_keep, w4_f32) = load_model_for_bytes(
        &plugin_path,
        dir.path(),
        KESTREL_DTYPE_F32,
        GlimmerKvQuant::W4,
    );
    assert_eq!(w4_f32.kv_cache_bytes(), f32_w4_expected);
    assert!(w4_f32.kv_cache_bytes() * 5 < dense_f32.kv_cache_bytes());

    // BF16/F16 compute mode: 64 B dense rows vs 18 B W4 rows (3.55x shrink).
    let f16_dense_expected = 5_120u64;
    let (_keep, dense_f16) = load_model_for_bytes(
        &plugin_path,
        dir.path(),
        KESTREL_DTYPE_F16,
        GlimmerKvQuant::None,
    );
    assert_eq!(dense_f16.kv_cache_bytes(), f16_dense_expected);
    let (_keep, w4_f16) = load_model_for_bytes(
        &plugin_path,
        dir.path(),
        KESTREL_DTYPE_F16,
        GlimmerKvQuant::W4,
    );
    assert_eq!(w4_f16.kv_cache_bytes(), f32_w4_expected);
    assert!(w4_f16.kv_cache_bytes() * 3 < dense_f16.kv_cache_bytes());
}

fn engine_config(kv_quant: GlimmerKvQuant) -> GlimmerEngineConfig {
    GlimmerEngineConfig {
        max_context: MAX_CONTEXT,
        max_sequences: 2,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(32),
        prefill_chunk_tokens: 2,
        post_load_vram_reserve_bytes: 0,
        dense_quant: Some(GlimmerWeightQuant::Dense),
        kv_quant: Some(kv_quant),
        prefix_cache_bytes: Some(0),
        dflash2_model_dir: None,
        disable_dflash2: false,
        dflash2_dense_quant: None,
    }
}

fn greedy_request(prompt: Vec<u32>, max_new_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt,
        max_new_tokens,
        sampling: SamplingParams::greedy(),
        stop_tokens: Vec::new(),
        media: Vec::new(),
    }
}

#[test]
fn engine_greedy_generation_quantized_kv_matches_dense() {
    // Seed 11 keeps greedy top-token margins above the KV quantization error
    // for both prompts and all quantized KV modes; logits-level tolerances are
    // covered by quantized_kv_forward_matches_dense_reference.
    let dir = write_fixture_with_seed(11);
    let plugin_path = require_plugin_path();
    let requests = vec![
        greedy_request(LONG_PROMPT.to_vec(), 4),
        greedy_request(vec![7, 8, 9], 3),
    ];
    let mut dense_engine = GlimmerEngine::load(
        &plugin_path,
        dir.path(),
        engine_config(GlimmerKvQuant::None),
    )
    .expect("load dense engine");
    let dense = dense_engine
        .generate_batch(&requests)
        .expect("dense generate");
    assert!(
        dense
            .iter()
            .all(|output| output.finish_reason == FinishReason::Length)
    );
    for kv_quant in [
        GlimmerKvQuant::Int8,
        GlimmerKvQuant::Fp8,
        GlimmerKvQuant::W4,
    ] {
        let mut engine = GlimmerEngine::load(&plugin_path, dir.path(), engine_config(kv_quant))
            .expect("load quantized engine");
        let outputs = engine
            .generate_batch(&requests)
            .expect("quantized generate");
        assert_eq!(outputs.len(), 2);
        for (output, expected) in outputs.iter().zip(dense.iter()) {
            assert_eq!(
                output.tokens, expected.tokens,
                "{kv_quant:?} greedy tokens diverged from dense"
            );
            assert_eq!(output.finish_reason, expected.finish_reason);
        }
    }
}

#[test]
fn quantized_kv_rejects_head_dim_not_divisible_by_32() {
    let value = common::synthetic_config_value(); // head_dim = 8
    let config = common::synthetic_config();
    let weights = synthetic_raw_weights(&config, 0x51A7);
    let dir = TempDir::new("kestrel-glimmer-quant-bad-head-dim");
    write_engine_model_dir_with_config_value(&dir, &value, &weights);
    let reader = WeightReader::open(dir.path()).expect("open weights");
    let plugin_path = require_plugin_path();
    let plugin = Plugin::load(&plugin_path).expect("load plugin");
    let context = plugin.open_context(0).expect("open context");
    let stream = context.create_stream().expect("create stream");
    let error = match GlimmerModel::load(
        &context,
        &stream,
        config,
        kestrel_model_glimmer::model::WeightSource::Resident(&reader),
        kestrel_model_glimmer::model::GlimmerLoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: KV_BLOCKS,
            max_sequences: 1,
            prefill_chunk_tokens: 2,
            quant: GlimmerWeightQuant::Dense,
            kv_quant: GlimmerKvQuant::Int8,
        },
    ) {
        Ok(_) => panic!("head_dim 8 must fail closed for quantized KV"),
        Err(error) => error,
    };
    assert!(
        matches!(error, kestrel_model_glimmer::ModelError::Config(_)),
        "{error}"
    );
    assert!(error.to_string().contains("divisible by 32"), "{error}");
}
