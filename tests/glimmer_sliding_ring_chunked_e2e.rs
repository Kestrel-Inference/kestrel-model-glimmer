// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

mod common;

use common::naive::NaiveModel;
use common::{TempDir, require_plugin_path, synthetic_config, write_engine_model_dir};
use kestrel_backend::Plugin;
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{FinishReason, GenerateRequest, SamplingParams};
use kestrel_kv::PagedKvPool;
use kestrel_model_glimmer::{
    GlimmerConfig, GlimmerEngine, GlimmerEngineConfig, GlimmerForwardInput, GlimmerKvQuant,
    GlimmerModel, GlimmerWeightQuant, ModelError,
};
use kestrel_weights::WeightReader;

const MAX_CONTEXT: usize = 16;
const BLOCK_SIZE: usize = 4;
const KV_BLOCKS: usize = 16;
const CHUNK: usize = 2;
const LONG_PROMPT: [u32; 12] = [5, 12, 33, 7, 19, 41, 8, 17, 26, 3, 44, 9];
const SHORT_PROMPT: [u32; 3] = [7, 8, 9];

fn write_fixture() -> TempDir {
    let config = synthetic_config();
    let weights = common::synthetic_raw_weights(&config, 0x51A7);
    let dir = TempDir::new("kestrel-glimmer-ring");
    write_engine_model_dir(&dir, &weights);
    dir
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

fn engine_config(max_sequences: usize, prefill_chunk_tokens: usize) -> GlimmerEngineConfig {
    GlimmerEngineConfig {
        max_context: MAX_CONTEXT,
        max_sequences,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS),
        prefill_chunk_tokens,
        post_load_vram_reserve_bytes: 0,
        dense_quant: Some(GlimmerWeightQuant::Dense),
        kv_quant: Some(GlimmerKvQuant::None),
        prefix_cache_bytes: Some(0),
        dflash2_model_dir: None,
        disable_dflash2: false,
        dflash2_dense_quant: None,
    }
}

fn assert_logits_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: logits length");
    let mut max_diff = 0.0f32;
    for (index, (&actual, &expected)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(actual.is_finite(), "{label}: logit {index} is not finite");
        let diff = (actual - expected).abs();
        if diff > max_diff {
            max_diff = diff;
        }
    }
    assert!(
        max_diff <= tolerance,
        "{label}: max abs logit diff {max_diff} exceeds tolerance {tolerance}"
    );
}

#[test]
fn chunked_sliding_ring_logits_match_naive_reference() {
    let dir = write_fixture();
    let config = synthetic_config();
    let weights = common::synthetic_raw_weights(&config, 0x51A7);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let plugin_path = require_plugin_path();
    let reader = WeightReader::open(dir.path()).expect("open weights");
    let plugin = Plugin::load(&plugin_path).expect("load plugin");
    let context = plugin.open_context(0).expect("open context");
    let stream = context.create_stream().expect("create stream");
    let model_config = GlimmerConfig::from_dir(dir.path()).expect("parse config");
    let mut model = GlimmerModel::load(
        &context,
        &stream,
        model_config,
        kestrel_model_glimmer::model::WeightSource::Resident(&reader),
        kestrel_model_glimmer::model::GlimmerLoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: KV_BLOCKS,
            max_sequences: 1,
            prefill_chunk_tokens: CHUNK,
            quant: GlimmerWeightQuant::Dense,
            kv_quant: GlimmerKvQuant::None,
        },
    )
    .expect("load Glimmer model");

    let prompt_i32: Vec<i32> = LONG_PROMPT.iter().map(|&token| token as i32).collect();
    let mut pool = PagedKvPool::new(KV_BLOCKS, BLOCK_SIZE, false);
    pool.register_sequence(1, &prompt_i32, false)
        .expect("register sequence");
    let mut cursor = 0usize;
    while cursor < LONG_PROMPT.len() {
        let chunk_len = CHUNK.min(LONG_PROMPT.len() - cursor);
        let chunk_end = cursor + chunk_len;
        let slots = pool.append_slots(1, chunk_len).expect("append slots");
        let positions: Vec<u32> = (cursor..chunk_end)
            .map(|position| position as u32)
            .collect();
        let seq_lens = [chunk_end as u32];
        let query_lens = [chunk_len as u32];
        let block_table = pool.block_table(1).expect("block table").to_vec();
        let max_blocks_per_seq = block_table.len();
        let input = GlimmerForwardInput {
            token_ids: &LONG_PROMPT[cursor..chunk_end],
            positions: &positions,
            slot_mapping: &slots,
            block_table: &block_table,
            max_blocks_per_seq,
            seq_lens: &seq_lens,
            query_lens: &query_lens,
        };
        let output = model
            .forward_last_logits(&context, &stream, &input)
            .expect("forward chunk");
        assert_eq!(output.rows, 1);
        assert_eq!(output.vocab_size, common::SYNTH_VOCAB);
        cursor = chunk_end;
    }
    let mut bytes = vec![0u8; common::SYNTH_VOCAB * 4];
    context
        .copy_d2h(&stream, model.logits_buffer(), 0, &mut bytes)
        .expect("copy logits");
    let actual = kestrel_weights::decode_to_f32(&bytes, KESTREL_DTYPE_F32).expect("decode");
    let expected = naive.logits(&LONG_PROMPT);
    assert_logits_close(&actual, &expected, 1e-4, "chunked sliding ring forward");
}

#[test]
fn engine_chunked_ring_generation_matches_naive_reference() {
    let dir = write_fixture();
    let config = synthetic_config();
    let weights = common::synthetic_raw_weights(&config, 0x51A7);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let plugin_path = require_plugin_path();
    let requests = vec![
        greedy_request(LONG_PROMPT.to_vec(), 4),
        greedy_request(SHORT_PROMPT.to_vec(), 3),
    ];
    let expected: Vec<Vec<u32>> = vec![
        naive.greedy(&LONG_PROMPT, 4),
        naive.greedy(&SHORT_PROMPT, 3),
    ];

    let mut chunked_engine = GlimmerEngine::load(&plugin_path, dir.path(), engine_config(2, CHUNK))
        .expect("load chunked engine");
    let chunked = chunked_engine
        .generate_batch(&requests)
        .expect("chunked generate");
    assert_eq!(chunked.len(), 2);
    for (output, expected_tokens) in chunked.iter().zip(expected.iter()) {
        assert_eq!(&output.tokens, expected_tokens);
        assert_eq!(output.finish_reason, FinishReason::Length);
    }

    let mut single_shot_engine =
        GlimmerEngine::load(&plugin_path, dir.path(), engine_config(2, 512))
            .expect("load single-shot engine");
    let single_shot = single_shot_engine
        .generate_batch(&requests)
        .expect("single-shot generate");
    assert_eq!(single_shot, chunked);
}

#[test]
fn sliding_kv_cache_is_ring_sized_not_full_context() {
    let dir = write_fixture();
    let plugin_path = require_plugin_path();
    let reader = WeightReader::open(dir.path()).expect("open weights");
    let plugin = Plugin::load(&plugin_path).expect("load plugin");
    let context = plugin.open_context(0).expect("open context");
    let stream = context.create_stream().expect("create stream");
    let model_config = GlimmerConfig::from_dir(dir.path()).expect("parse config");
    let model = GlimmerModel::load(
        &context,
        &stream,
        model_config,
        kestrel_model_glimmer::model::WeightSource::Resident(&reader),
        kestrel_model_glimmer::model::GlimmerLoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: KV_BLOCKS,
            max_sequences: 1,
            prefill_chunk_tokens: CHUNK,
            quant: GlimmerWeightQuant::Dense,
            kv_quant: GlimmerKvQuant::None,
        },
    )
    .expect("load Glimmer model");
    // Synthetic config: sliding_window=2, block_size=4, chunk=2 => 3 tokens
    // rounded up to 4 tokens = 1 ring block per sequence; 2 sliding layers and
    // 1 full-attention layer; kv_dim = 2 * 8 = 16.
    assert_eq!(model.sliding_ring_tokens(), Some(4));
    assert_eq!(model.sliding_ring_blocks(), Some(1));
    let elem_size = 4u64;
    let kv_bytes_per_block = (BLOCK_SIZE as u64) * 16 * elem_size;
    let full_bytes = 2 * (KV_BLOCKS as u64) * kv_bytes_per_block;
    let sliding_bytes = 2 * 2 * kv_bytes_per_block;
    assert_eq!(model.kv_cache_bytes(), full_bytes + sliding_bytes);
    let full_context_equivalent = 3 * 2 * (KV_BLOCKS as u64) * kv_bytes_per_block;
    assert!(model.kv_cache_bytes() < full_context_equivalent);
}

#[test]
fn sliding_ring_guards_reject_oversized_chunk_sequence_count_and_positions() {
    let dir = write_fixture();
    let plugin_path = require_plugin_path();
    let reader = WeightReader::open(dir.path()).expect("open weights");
    let plugin = Plugin::load(&plugin_path).expect("load plugin");
    let context = plugin.open_context(0).expect("open context");
    let stream = context.create_stream().expect("create stream");
    let model_config = GlimmerConfig::from_dir(dir.path()).expect("parse config");
    let mut model = GlimmerModel::load(
        &context,
        &stream,
        model_config,
        kestrel_model_glimmer::model::WeightSource::Resident(&reader),
        kestrel_model_glimmer::model::GlimmerLoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: KV_BLOCKS,
            max_sequences: 1,
            prefill_chunk_tokens: CHUNK,
            quant: GlimmerWeightQuant::Dense,
            kv_quant: GlimmerKvQuant::None,
        },
    )
    .expect("load Glimmer model");
    // Ring capacity 4 tokens with sliding_window 2 allows at most 3 query
    // tokens per forward: the boundary succeeds, one more fails closed.
    let boundary_tokens = [5u32, 12, 33];
    let boundary_positions = [0u32, 1, 2];
    let boundary_slots = [0i32, 1, 2];
    let boundary_table = [0i32];
    let boundary = model
        .forward_last_logits(
            &context,
            &stream,
            &GlimmerForwardInput {
                token_ids: &boundary_tokens,
                positions: &boundary_positions,
                slot_mapping: &boundary_slots,
                block_table: &boundary_table,
                max_blocks_per_seq: 1,
                seq_lens: &[3],
                query_lens: &[3],
            },
        )
        .expect("largest ring chunk must succeed");
    assert_eq!(boundary.rows, 1);

    let oversized_tokens = [5u32, 12, 33, 7];
    let oversized_positions = [0u32, 1, 2, 3];
    let oversized_slots = [0i32, 1, 2, 3];
    let error = model
        .forward_last_logits(
            &context,
            &stream,
            &GlimmerForwardInput {
                token_ids: &oversized_tokens,
                positions: &oversized_positions,
                slot_mapping: &oversized_slots,
                block_table: &[0],
                max_blocks_per_seq: 1,
                seq_lens: &[4],
                query_lens: &[4],
            },
        )
        .expect_err("oversized query_len must fail closed");
    assert!(matches!(error, ModelError::InvalidInput(_)), "{error}");
    assert!(
        error.to_string().contains("sliding ring chunk capacity"),
        "unexpected error: {error}"
    );

    let batch_tokens = [5u32, 6];
    let batch_positions = [0u32, 0];
    let batch_slots = [0i32, 1];
    let error = model
        .forward_last_logits(
            &context,
            &stream,
            &GlimmerForwardInput {
                token_ids: &batch_tokens,
                positions: &batch_positions,
                slot_mapping: &batch_slots,
                block_table: &[0, 0],
                max_blocks_per_seq: 1,
                seq_lens: &[1, 1],
                query_lens: &[1, 1],
            },
        )
        .expect_err("sequence count above max_sequences must fail closed");
    assert!(matches!(error, ModelError::InvalidInput(_)), "{error}");
    assert!(
        error.to_string().contains("max_sequences"),
        "unexpected error: {error}"
    );

    let error = model
        .forward_last_logits(
            &context,
            &stream,
            &GlimmerForwardInput {
                token_ids: &[5],
                positions: &[MAX_CONTEXT as u32],
                slot_mapping: &[0],
                block_table: &[0],
                max_blocks_per_seq: 1,
                seq_lens: &[1],
                query_lens: &[1],
            },
        )
        .expect_err("position at max_context must fail closed");
    assert!(matches!(error, ModelError::InvalidInput(_)), "{error}");
    assert!(
        error.to_string().contains("max_context"),
        "unexpected error: {error}"
    );
}
