// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

mod common;

use std::path::Path;

use common::naive::NaiveModel;
use common::{TempDir, require_plugin_path, synthetic_config, write_engine_model_dir};
use kestrel_backend::Plugin;
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{FinishReason, GenerateRequest, SamplingParams, ThinkingBudget};
use kestrel_model_glimmer::{
    DEFAULT_PREFILL_CHUNK_TOKENS, GlimmerConfig, GlimmerEngine, GlimmerEngineConfig,
    GlimmerForwardInput, GlimmerKvQuant, GlimmerModel, GlimmerWeightQuant,
};
use kestrel_weights::WeightReader;

const MAX_CONTEXT: usize = 16;
const BLOCK_SIZE: usize = 4;
const KV_BLOCKS: usize = 16;
const PROMPT: [u32; 5] = [5, 12, 33, 7, 19];

fn write_fixture() -> TempDir {
    let config = synthetic_config();
    let weights = common::synthetic_raw_weights(&config, 0x51A7);
    let dir = TempDir::new("kestrel-glimmer-forward");
    write_engine_model_dir(&dir, &weights);
    dir
}

fn direct_model_logits(
    plugin_path: &Path,
    model_dir: &Path,
    quant: GlimmerWeightQuant,
) -> (Plugin, Vec<f32>, GlimmerModel) {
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
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: MAX_CONTEXT,
            block_size: BLOCK_SIZE,
            num_kv_blocks: KV_BLOCKS,
            max_sequences: 1,
            prefill_chunk_tokens: DEFAULT_PREFILL_CHUNK_TOKENS,
            quant,
            kv_quant: GlimmerKvQuant::None,
        },
    )
    .expect("load Glimmer model");
    let positions: Vec<u32> = (0..PROMPT.len() as u32).collect();
    let slots: Vec<i32> = (0..PROMPT.len() as i32).collect();
    let block_table = [0i32, 1];
    let seq_lens = [PROMPT.len() as u32];
    let query_lens = [PROMPT.len() as u32];
    let output = model
        .forward_last_logits(
            &context,
            &stream,
            &GlimmerForwardInput {
                token_ids: &PROMPT,
                positions: &positions,
                slot_mapping: &slots,
                block_table: &block_table,
                max_blocks_per_seq: block_table.len(),
                seq_lens: &seq_lens,
                query_lens: &query_lens,
            },
        )
        .expect("forward logits");
    assert_eq!(output.rows, 1);
    assert_eq!(output.vocab_size, common::SYNTH_VOCAB);
    assert_eq!(output.logits_dtype, KESTREL_DTYPE_F32);
    let mut bytes = vec![0u8; common::SYNTH_VOCAB * 4];
    context
        .copy_d2h(&stream, model.logits_buffer(), 0, &mut bytes)
        .expect("copy logits");
    let logits = kestrel_weights::decode_to_f32(&bytes, KESTREL_DTYPE_F32).expect("decode");
    (plugin, logits, model)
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
fn forward_matches_naive_reference_for_sliding_nope_gating_and_softcap() {
    let dir = write_fixture();
    let config = synthetic_config();
    let weights = common::synthetic_raw_weights(&config, 0x51A7);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let expected = naive.logits(&PROMPT);
    let plugin_path = require_plugin_path();
    let (_plugin, actual, _model) =
        direct_model_logits(&plugin_path, dir.path(), GlimmerWeightQuant::Dense);
    assert_logits_close(&actual, &expected, 1e-4, "dense forward");
}

fn greedy_requests(prompt: Vec<u32>, max_new_tokens: usize) -> GenerateRequest {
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
fn engine_greedy_batch_streaming_and_stop_tokens_match_reference() {
    let dir = write_fixture();
    let config = synthetic_config();
    let weights = common::synthetic_raw_weights(&config, 0x51A7);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let plugin_path = require_plugin_path();
    let engine_config = GlimmerEngineConfig {
        max_context: MAX_CONTEXT,
        max_sequences: 2,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS),
        prefill_chunk_tokens: DEFAULT_PREFILL_CHUNK_TOKENS,
        post_load_vram_reserve_bytes: 0,
        dense_quant: Some(GlimmerWeightQuant::Dense),
        kv_quant: Some(GlimmerKvQuant::None),
        prefix_cache_bytes: Some(0),
        dflash2_model_dir: None,
        disable_dflash2: false,
        dflash2_dense_quant: None,
    };
    let mut engine =
        GlimmerEngine::load(&plugin_path, dir.path(), engine_config.clone()).expect("load engine");

    let prompt_a: Vec<u32> = PROMPT.to_vec();
    let prompt_b = vec![7u32, 8, 9];
    let expected_a = naive.greedy(&prompt_a, 4);
    let expected_b = naive.greedy(&prompt_b, 3);
    let requests = vec![
        greedy_requests(prompt_a.clone(), 4),
        greedy_requests(prompt_b.clone(), 3),
    ];
    let outputs = engine.generate_batch(&requests).expect("generate batch");
    assert_eq!(outputs.len(), 2);
    assert_eq!(outputs[0].tokens, expected_a);
    assert_eq!(outputs[1].tokens, expected_b);
    assert!(
        outputs
            .iter()
            .all(|output| output.finish_reason == FinishReason::Length)
    );

    let mut streamed = Vec::new();
    let streamed_outputs = engine
        .generate_batch_streaming(&requests, |index, token| streamed.push((index, token)))
        .expect("streaming generate");
    assert_eq!(streamed_outputs, outputs);
    let expected_stream: Vec<(usize, u32)> = outputs
        .iter()
        .enumerate()
        .flat_map(|(index, output)| output.tokens.iter().map(move |&token| (index, token)))
        .collect();
    assert_eq!(streamed, expected_stream);

    let stop_token = expected_a[2];
    let stop_request = GenerateRequest {
        session_id: 0,
        thinking_budget: None,
        prompt: prompt_a.clone(),
        max_new_tokens: 4,
        sampling: SamplingParams::greedy(),
        stop_tokens: vec![stop_token],
        media: Vec::new(),
    };
    let stop_output = engine
        .generate_batch(std::slice::from_ref(&stop_request))
        .expect("stop generation");
    let stop_index = expected_a
        .iter()
        .position(|&token| token == stop_token)
        .expect("stop token present");
    assert_eq!(stop_output[0].tokens, expected_a[..=stop_index]);
    assert_eq!(stop_output[0].finish_reason, FinishReason::StopToken);

    let budget = ThinkingBudget {
        max_tokens: 1,
        close_token: 299,
    };
    let budget_request = GenerateRequest {
        session_id: 0,
        thinking_budget: Some(budget),
        prompt: prompt_a.clone(),
        max_new_tokens: 3,
        sampling: SamplingParams::greedy(),
        stop_tokens: Vec::new(),
        media: Vec::new(),
    };
    let budget_output = engine
        .generate_batch(std::slice::from_ref(&budget_request))
        .expect("budget generation");
    assert_eq!(budget_output[0].tokens.len(), 3);
    assert_eq!(budget_output[0].tokens[0], expected_a[0]);
    assert_eq!(budget_output[0].tokens[1], 299);
    assert_eq!(budget_output[0].finish_reason, FinishReason::Length);
}

#[test]
fn vision_tokens_are_rejected_by_text_engine() {
    let dir = write_fixture();
    let plugin_path = require_plugin_path();
    let engine_config = GlimmerEngineConfig {
        max_context: MAX_CONTEXT,
        max_sequences: 1,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS),
        prefill_chunk_tokens: DEFAULT_PREFILL_CHUNK_TOKENS,
        post_load_vram_reserve_bytes: 0,
        dense_quant: Some(GlimmerWeightQuant::Dense),
        kv_quant: Some(GlimmerKvQuant::None),
        prefix_cache_bytes: Some(0),
        dflash2_model_dir: None,
        disable_dflash2: false,
        dflash2_dense_quant: None,
    };
    let mut engine =
        GlimmerEngine::load(&plugin_path, dir.path(), engine_config).expect("load engine");
    let error = engine
        .generate(&[vec![5, common::SYNTH_IMAGE]], 1, SamplingParams::greedy())
        .expect_err("vision token must fail closed");
    assert!(
        error.to_string().contains("vision"),
        "unexpected error: {error}"
    );
}

#[test]
fn quantized_w8_and_w4_load_and_generate_plausible_logits() {
    let dir = write_fixture();
    let config = synthetic_config();
    let weights = common::synthetic_raw_weights(&config, 0x51A7);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let expected = naive.logits(&PROMPT);
    let plugin_path = require_plugin_path();
    for (quant, tolerance) in [
        (GlimmerWeightQuant::W8PerChannel, 0.5f32),
        (GlimmerWeightQuant::W4Group32, 1.0f32),
    ] {
        let (_plugin, actual, _model) = direct_model_logits(&plugin_path, dir.path(), quant);
        assert_logits_close(&actual, &expected, tolerance, &format!("{quant:?} forward"));
        let engine_config = GlimmerEngineConfig {
            max_context: MAX_CONTEXT,
            max_sequences: 1,
            block_size: BLOCK_SIZE,
            compute_dtype: Some(KESTREL_DTYPE_F32),
            kv_blocks_override: Some(KV_BLOCKS),
            prefill_chunk_tokens: DEFAULT_PREFILL_CHUNK_TOKENS,
            post_load_vram_reserve_bytes: 0,
            dense_quant: Some(quant),
            kv_quant: Some(GlimmerKvQuant::None),
            prefix_cache_bytes: Some(0),
            dflash2_model_dir: None,
            disable_dflash2: false,
            dflash2_dense_quant: None,
        };
        let mut engine =
            GlimmerEngine::load(&plugin_path, dir.path(), engine_config).expect("quant engine");
        let output = engine
            .generate(&[PROMPT.to_vec()], 2, SamplingParams::greedy())
            .expect("quant generate");
        assert_eq!(output[0].tokens.len(), 2);
        assert!(
            output[0]
                .tokens
                .iter()
                .all(|&token| (token as usize) < common::SYNTH_VOCAB)
        );
    }
}
