// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Synthetic Glimmer DFlash2 end-to-end checks: speculative greedy/sampled
//! decoding must match the non-speculative baseline token-for-token, with
//! draft stats populated and decode graph capture/replay left disabled.

mod common;
mod dflash2_fixture;

use std::fs;
use std::path::Path;

use common::naive::NaiveModel;
use common::{
    SYNTH_VOCAB, TempDir, quant_synthetic_config_value, require_plugin_path, synthetic_config,
    synthetic_config_value, synthetic_raw_weights, write_engine_model_dir,
    write_engine_model_dir_with_config_value,
};
use dflash2_fixture::{
    crafted_norm_weight, draft_config_json, engine_config, greedy_request, per_request_traces,
    write_crafted_draft_sidecar, write_draft_sidecar,
};
use kestrel_backend::Plugin;
use kestrel_backend_abi::{KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_engine::{FinishReason, GenerateRequest, ThinkingBudget};
use kestrel_model_glimmer::{
    DEFAULT_PREFILL_CHUNK_TOKENS, DraftDenseQuant, GlimmerConfig, GlimmerEngine,
    GlimmerForwardInput, GlimmerKvQuant, GlimmerModel, GlimmerWeightQuant,
};
use kestrel_weights::{WeightReader, decode_to_f32};

const PROMPT: [u32; 5] = [5, 12, 33, 7, 19];
const LONG_PROMPT: [u32; 10] = [5, 12, 33, 7, 19, 41, 8, 17, 26, 3];
const WEIGHT_SEED: u64 = 0x51A7;

fn model_fixture() -> TempDir {
    let config = synthetic_config();
    let weights = synthetic_raw_weights(&config, WEIGHT_SEED);
    let dir = TempDir::new("kestrel-glimmer-dflash2-model");
    write_engine_model_dir(&dir, &weights);
    dir
}

fn draft_fixture(model_dir: &Path) -> TempDir {
    let dir = TempDir::new("kestrel-glimmer-dflash2-draft");
    let target_value = synthetic_config_value();
    assert!(model_dir.join("config.json").is_file());
    write_draft_sidecar(dir.path(), &target_value);
    dir
}

#[test]
fn streamed_feed_forward_matches_resident_prefill_and_decode() {
    let plugin = require_plugin_path();
    let dir = model_fixture();
    let config = engine_config(None, 2, Some(0));
    let mut resident = GlimmerEngine::load(&plugin, dir.path(), config.clone()).unwrap();
    let stage = kestrel_engine::StageBackend {
        plugin_path: plugin,
        device_index: 0,
    };
    let mut streamed = GlimmerEngine::load_stages_with_placement(
        &[stage],
        dir.path(),
        config,
        kestrel_model_glimmer::engine::MlpPolicy {
            force_stream: true,
            host_bytes: 0,
        },
    )
    .unwrap();
    let requests = [greedy_request(&PROMPT, 10)];
    assert_eq!(
        resident.generate_batch(&requests).unwrap(),
        streamed.generate_batch(&requests).unwrap()
    );
}

#[test]
fn greedy_dflash2_matches_baseline_with_taps_and_stats() {
    let plugin = require_plugin_path();
    let model_dir = model_fixture();
    let draft_dir = draft_fixture(model_dir.path());
    let mut baseline =
        GlimmerEngine::load(&plugin, model_dir.path(), engine_config(None, 2, Some(0)))
            .expect("load baseline");
    let mut spec = GlimmerEngine::load(
        &plugin,
        model_dir.path(),
        engine_config(Some(draft_dir.path().to_path_buf()), 2, Some(0)),
    )
    .expect("load spec");
    assert!(!baseline.dflash2_active());
    assert!(spec.dflash2_active());

    let requests = vec![greedy_request(&PROMPT, 10)];
    let base = baseline.generate_batch(&requests).expect("baseline");
    let spec_out = spec.generate_batch(&requests).expect("spec");
    assert_eq!(spec_out, base, "spec greedy must match baseline");
    let stats = spec.spec_stats();
    println!("stats={stats:?}");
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
    assert!(
        stats.verified_tokens >= stats.draft_proposed,
        "stats: {stats:?}"
    );
    assert!(stats.delivered_tokens > 0, "stats: {stats:?}");
    assert_eq!(spec.decode_graph_captures(), 0);
    assert_eq!(spec.decode_graph_replays(), 0);
    let (base_stream, base_traces) = per_request_traces(&mut baseline, &requests);
    let (spec_stream, spec_traces) = per_request_traces(&mut spec, &requests);
    let before = spec.spec_stats().draft_proposed;
    spec.generate_batch(&[greedy_request(&PROMPT, 2)])
        .expect("single remaining token");
    assert_eq!(spec.spec_stats().draft_proposed - before, 1);
    assert_eq!(spec_stream, base_stream);
    assert_eq!(spec_traces, base_traces);
}

#[test]
fn draft_config_option_validation_and_sidecar_auto_discovery() {
    let plugin = require_plugin_path();
    let model_dir = model_fixture();
    let target_value = synthetic_config_value();
    fs::create_dir_all(model_dir.path().join("dflash2")).expect("create auto sidecar dir");
    write_draft_sidecar(&model_dir.path().join("dflash2"), &target_value);
    let mut config = engine_config(None, 2, Some(0));
    let mut spec = GlimmerEngine::load(&plugin, model_dir.path(), config.clone())
        .expect("auto-discovered sidecar");
    assert!(spec.dflash2_active());
    let _ = spec
        .generate_batch(&[greedy_request(&PROMPT, 3)])
        .expect("auto spec generate");
    // Explicit disable wins over auto-discovery.
    config.disable_dflash2 = true;
    let disabled =
        GlimmerEngine::load(&plugin, model_dir.path(), config.clone()).expect("disabled");
    assert!(!disabled.dflash2_active());
    // Explicit dir + disable conflict fails closed.
    config.dflash2_model_dir = Some(model_dir.path().join("dflash2"));
    let error = match GlimmerEngine::load(&plugin, model_dir.path(), config) {
        Ok(_) => panic!("conflict must fail"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("cannot be combined"), "{error}");
    // Incompatible draft geometry fails closed.
    let bad = TempDir::new("kestrel-glimmer-dflash2-bad");
    let mut bad_value = draft_config_json(&target_value);
    bad_value["hidden_size"] = serde_json::json!(32);
    fs::write(bad.path().join("config.json"), bad_value.to_string()).expect("write bad config");
    fs::copy(
        model_dir.path().join("dflash2/model.safetensors"),
        bad.path().join("model.safetensors"),
    )
    .expect("copy weights");
    let error = match GlimmerEngine::load(
        &plugin,
        model_dir.path(),
        engine_config(Some(bad.path().to_path_buf()), 2, Some(0)),
    ) {
        Ok(_) => panic!("bad draft hidden must fail"),
        Err(error) => error,
    };
    assert!(error.to_string().contains("hidden_size"), "{error}");
}
#[test]
fn accepted_stop_discards_later_candidates_and_resumes_before_stop() {
    let plugin = require_plugin_path();
    let model_dir = model_fixture();
    let config = synthetic_config();
    let weights = synthetic_raw_weights(&config, WEIGHT_SEED);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    // The anchor differs from both matching proposals, so the first proposal stops the block.
    let prompt = [85];
    let expected = naive.greedy(&prompt, 3);
    assert_ne!(expected[0], expected[1]);
    assert_eq!(expected[1], expected[2]);
    let stop = expected[1];
    let (mask_token, norm_weight) = crafted_norm_weight(&weights, stop);
    let draft_dir = TempDir::new("kestrel-glimmer-dflash2-stop");
    write_crafted_draft_sidecar(
        draft_dir.path(),
        &synthetic_config_value(),
        4,
        mask_token,
        &norm_weight,
    );
    let mut spec = GlimmerEngine::load(
        &plugin,
        model_dir.path(),
        engine_config(Some(draft_dir.path().to_path_buf()), 2, Some(1024 * 1024)),
    )
    .expect("load crafted spec");
    let request = GenerateRequest {
        session_id: 42,
        stop_tokens: vec![stop],
        ..greedy_request(&prompt, 5)
    };
    let (out, traces) = per_request_traces(&mut spec, &[request]);
    assert_eq!(out[0].finish_reason, FinishReason::StopToken);
    assert_eq!(out[0].tokens, expected[..2]);
    assert_eq!(traces[0], expected[..2]);
    let stats = spec.spec_stats();
    let next = [prompt[0], expected[0]];
    let replay = GenerateRequest {
        session_id: 42,
        ..greedy_request(&next, 3)
    };
    let actual = spec.generate_batch(&[replay]).expect("resume before stop");
    assert_eq!(actual[0].tokens, naive.greedy(&next, 3));
    assert_eq!(spec.prefix_cache_stats().expect("cache stats").hits, 1);
    assert!(spec.spec_stats().draft_rounds > stats.draft_rounds);
    assert!(stats.draft_proposed >= 2, "{stats:?}");
    assert_eq!(stats.draft_accepted, 1, "{stats:?}");
    assert_eq!(stats.trimmed_tokens, stats.draft_proposed - 1);
    assert_eq!(stats.delivered_tokens, 1);
}

#[test]
fn crafted_all_accept_branch_matches_baseline_and_stops_at_max() {
    let plugin = require_plugin_path();
    let model_dir = model_fixture();
    let config = synthetic_config();
    let weights = synthetic_raw_weights(&config, WEIGHT_SEED);
    let mut baseline =
        GlimmerEngine::load(&plugin, model_dir.path(), engine_config(None, 2, Some(0)))
            .expect("load baseline");
    let base_two = baseline
        .generate_batch(&[greedy_request(&PROMPT, 2)])
        .expect("baseline two");
    let desired_token = base_two[0].tokens[1];
    let (mask_token, norm_weight) = crafted_norm_weight(&weights, desired_token);
    let draft_dir = TempDir::new("kestrel-glimmer-dflash2-crafted");
    write_crafted_draft_sidecar(
        draft_dir.path(),
        &synthetic_config_value(),
        2,
        mask_token,
        &norm_weight,
    );
    let mut spec = GlimmerEngine::load(
        &plugin,
        model_dir.path(),
        engine_config(Some(draft_dir.path().to_path_buf()), 2, Some(0)),
    )
    .expect("load crafted spec");
    let out_two = spec
        .generate_batch(&[greedy_request(&PROMPT, 2)])
        .expect("spec two");
    assert_eq!(out_two, base_two, "all-accept early-stop output");
    let stats = spec.spec_stats();
    println!("all-accept short stats={stats:?}");
    assert_eq!(stats.draft_rounds, 1, "stats: {stats:?}");
    assert_eq!(stats.draft_proposed, 1, "stats: {stats:?}");
    assert_eq!(stats.draft_accepted, 1, "stats: {stats:?}");
    assert_eq!(stats.trimmed_tokens, 0, "stats: {stats:?}");
    assert!(stats.delivered_tokens > 0, "stats: {stats:?}");

    let base_five = baseline
        .generate_batch(&[greedy_request(&PROMPT, 5)])
        .expect("baseline five");
    let out_five = spec
        .generate_batch(&[greedy_request(&PROMPT, 5)])
        .expect("spec five");
    assert_eq!(out_five, base_five, "crafted draft greedy parity");
    let stats = spec.spec_stats();
    println!("all-accept long stats={stats:?}");
    assert!(stats.draft_accepted >= 2, "stats: {stats:?}");
    assert!(stats.draft_rounds >= 2, "stats: {stats:?}");
}

#[test]
fn chunked_prefill_taps_match_unchunked_speculative_baseline() {
    let plugin = require_plugin_path();
    let model_dir = model_fixture();
    let draft_dir = draft_fixture(model_dir.path());
    let mut baseline = GlimmerEngine::load(
        &plugin,
        model_dir.path(),
        engine_config(None, DEFAULT_PREFILL_CHUNK_TOKENS, Some(0)),
    )
    .expect("baseline");
    let mut chunked = GlimmerEngine::load(
        &plugin,
        model_dir.path(),
        engine_config(Some(draft_dir.path().to_path_buf()), 2, Some(0)),
    )
    .expect("chunked spec");
    let requests = vec![greedy_request(&LONG_PROMPT, 7)];
    let expected = baseline.generate_batch(&requests).expect("baseline");
    let actual = chunked.generate_batch(&requests).expect("chunked spec");
    assert_eq!(actual, expected, "chunked prefill spec parity");
    assert!(chunked.spec_stats().draft_rounds > 0);
}

#[test]
fn stop_token_thinking_budget_and_sampled_speculative_outputs_match_baseline() {
    let plugin = require_plugin_path();
    let model_dir = model_fixture();
    let draft_dir = draft_fixture(model_dir.path());
    let mut baseline =
        GlimmerEngine::load(&plugin, model_dir.path(), engine_config(None, 2, Some(0)))
            .expect("baseline");
    let mut spec = GlimmerEngine::load(
        &plugin,
        model_dir.path(),
        engine_config(Some(draft_dir.path().to_path_buf()), 2, Some(0)),
    )
    .expect("spec");

    let base_probe = baseline
        .generate_batch(&[greedy_request(&PROMPT, 6)])
        .expect("baseline probe");
    let stop_token = base_probe[0].tokens[2];
    let stop_request = GenerateRequest {
        stop_tokens: vec![stop_token],
        ..greedy_request(&PROMPT, 6)
    };
    let base_stop = baseline
        .generate_batch(std::slice::from_ref(&stop_request))
        .expect("base stop");
    let spec_stop = spec
        .generate_batch(std::slice::from_ref(&stop_request))
        .expect("spec stop");
    assert_eq!(spec_stop, base_stop, "stop token parity");
    assert_eq!(spec_stop[0].finish_reason, FinishReason::StopToken);

    let budget_request = GenerateRequest {
        thinking_budget: Some(ThinkingBudget {
            max_tokens: 1,
            close_token: 299,
        }),
        ..greedy_request(&PROMPT, 4)
    };
    let base_budget = baseline
        .generate_batch(std::slice::from_ref(&budget_request))
        .expect("base budget");
    let spec_budget = spec
        .generate_batch(std::slice::from_ref(&budget_request))
        .expect("spec budget");
    assert_eq!(spec_budget, base_budget, "thinking budget parity");
    assert_eq!(spec_budget[0].tokens[1], 299);

    let zero_budget = GenerateRequest {
        thinking_budget: Some(ThinkingBudget {
            max_tokens: 0,
            close_token: 299,
        }),
        ..greedy_request(&PROMPT, 2)
    };
    let base_zero = baseline
        .generate_batch(std::slice::from_ref(&zero_budget))
        .expect("base zero budget");
    let spec_zero = spec
        .generate_batch(std::slice::from_ref(&zero_budget))
        .expect("spec zero budget");
    assert_eq!(spec_zero, base_zero, "zero budget parity");
    assert_eq!(spec_zero[0].tokens[0], 299);

    let sampled = dflash2_fixture::sampled_request(&PROMPT, 6);
    let base_sampled = baseline
        .generate_batch(std::slice::from_ref(&sampled))
        .expect("base sampled");
    let spec_sampled = spec
        .generate_batch(std::slice::from_ref(&sampled))
        .expect("spec sampled");
    // Exact Leviathan rejection changes the non-greedy RNG stream, so compare
    // validity and aggregate invariants rather than token-for-token parity.
    assert_eq!(spec_sampled.len(), base_sampled.len());
    assert_eq!(spec_sampled[0].finish_reason, base_sampled[0].finish_reason);
    assert_eq!(spec_sampled[0].tokens.len(), base_sampled[0].tokens.len());
    assert!(
        spec_sampled[0]
            .tokens
            .iter()
            .all(|&token| (token as usize) < SYNTH_VOCAB),
        "sampled tokens must stay in vocab: {:?}",
        spec_sampled[0].tokens
    );
    let stats = spec.spec_stats();
    assert!(stats.draft_rounds > 0, "stats: {stats:?}");
    assert!(
        stats.draft_accepted <= stats.draft_proposed,
        "stats: {stats:?}"
    );
    assert_eq!(
        stats.trimmed_tokens,
        stats.draft_proposed - stats.draft_accepted,
        "stats: {stats:?}"
    );
    assert!(stats.delivered_tokens > 0, "stats: {stats:?}");
}

#[test]
fn sampled_speculative_thinking_budget_forces_close_inside_verify() {
    let plugin = require_plugin_path();
    let model_dir = model_fixture();
    let draft_dir = draft_fixture(model_dir.path());
    let mut baseline =
        GlimmerEngine::load(&plugin, model_dir.path(), engine_config(None, 2, Some(0)))
            .expect("baseline");
    let mut spec = GlimmerEngine::load(
        &plugin,
        model_dir.path(),
        engine_config(Some(draft_dir.path().to_path_buf()), 2, Some(0)),
    )
    .expect("spec");
    let budget = ThinkingBudget {
        max_tokens: 1,
        close_token: 299,
    };
    let mut request = dflash2_fixture::sampled_request(&PROMPT, 6);
    request.thinking_budget = Some(budget);
    let base_sampled = baseline
        .generate_batch(std::slice::from_ref(&request))
        .expect("baseline sampled budget");
    let spec_sampled = spec
        .generate_batch(std::slice::from_ref(&request))
        .expect("spec sampled budget");
    assert_eq!(spec_sampled.len(), 1);
    assert_eq!(spec_sampled[0].finish_reason, FinishReason::Length);
    assert_eq!(spec_sampled[0].tokens.len(), 6);
    assert_eq!(spec_sampled[0].tokens.len(), base_sampled[0].tokens.len());
    assert!(
        spec_sampled[0]
            .tokens
            .iter()
            .all(|&token| (token as usize) < SYNTH_VOCAB),
        "sampled budget tokens must stay in vocab: {:?}",
        spec_sampled[0].tokens
    );
    let mut state = kestrel_engine::thinking::ThinkingState::new(Some(budget));
    for (index, &token) in spec_sampled[0].tokens.iter().enumerate() {
        if state.forced_token(Some(budget)).is_some() {
            assert_eq!(token, budget.close_token, "forced close at index {index}");
        }
        state.observe(Some(budget), token);
    }
    if base_sampled[0].tokens[0] != budget.close_token {
        assert_eq!(
            spec_sampled[0].tokens[1], budget.close_token,
            "budget must force close inside the first speculative verify block"
        );
    }
    let stats = spec.spec_stats();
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
}

#[test]
fn prefix_cache_resumes_only_matching_live_draft_state() {
    let plugin = require_plugin_path();
    let model_dir = model_fixture();
    let draft_dir = draft_fixture(model_dir.path());
    let config = synthetic_config();
    let weights = synthetic_raw_weights(&config, WEIGHT_SEED);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let mut spec = GlimmerEngine::load(
        &plugin,
        model_dir.path(),
        engine_config(Some(draft_dir.path().to_path_buf()), 2, Some(1024 * 1024)),
    )
    .expect("spec prefix engine");
    let prompt1 = PROMPT.to_vec();
    let request1 = GenerateRequest {
        session_id: 42,
        ..greedy_request(&prompt1, 4)
    };
    let out1 = spec
        .generate_batch(std::slice::from_ref(&request1))
        .expect("turn1 spec");
    let expected1 = naive.greedy(&prompt1, 4);
    assert_eq!(out1[0].tokens, expected1, "turn1 speculative output");
    let stats_after_turn1 = spec.spec_stats();
    assert!(stats_after_turn1.draft_rounds > 0, "{stats_after_turn1:?}");
    let prefix_stats1 = spec.prefix_cache_stats().expect("prefix stats");
    assert_eq!(prefix_stats1.snapshots, 1);

    let mut prompt2 = prompt1.clone();
    prompt2.extend_from_slice(&expected1);
    prompt2.extend_from_slice(&[10, 12, 14]);
    let request2 = GenerateRequest {
        session_id: 42,
        ..greedy_request(&prompt2, 3)
    };
    let out2 = spec
        .generate_batch(std::slice::from_ref(&request2))
        .expect("turn2 prefix hit");
    let expected2 = naive.greedy(&prompt2, 3);
    assert_eq!(out2[0].tokens, expected2, "turn2 prefix-hit output");
    let stats_after_turn2 = spec.spec_stats();
    assert!(
        stats_after_turn2.draft_rounds > stats_after_turn1.draft_rounds,
        "matching session should keep drafting"
    );
    let other = GenerateRequest {
        session_id: 99,
        ..greedy_request(&prompt1, 4)
    };
    spec.generate_batch(&[other])
        .expect("replace live ring with another session");
    let before = spec.spec_stats();
    let mut prompt3 = prompt2;
    prompt3.extend_from_slice(&expected2);
    prompt3.push(13);
    let next = GenerateRequest {
        session_id: 42,
        ..greedy_request(&prompt3, 3)
    };
    let out3 = spec
        .generate_batch(&[next])
        .expect("return to older session");
    assert_eq!(out3[0].tokens, naive.greedy(&prompt3, 3));
    assert_eq!(
        spec.spec_stats(),
        before,
        "must not reuse unrelated draft state"
    );
    let prefix_stats2 = spec.prefix_cache_stats().expect("prefix stats");
    assert!(prefix_stats2.hits >= 1, "{prefix_stats2:?}");
    assert_eq!(spec.decode_graph_captures(), 0);
    assert_eq!(spec.decode_graph_replays(), 0);
}

#[test]
fn forward_all_logits_and_taps_match_prefix_reference() {
    let plugin_path = require_plugin_path();
    let model_dir = model_fixture();
    let config = synthetic_config();
    let weights = synthetic_raw_weights(&config, WEIGHT_SEED);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let reader = WeightReader::open(model_dir.path()).expect("open weights");
    let plugin = Plugin::load(&plugin_path).expect("load plugin");
    let context = plugin.open_context(0).expect("open context");
    let stream = context.create_stream().expect("create stream");
    let model_config = GlimmerConfig::from_dir(model_dir.path()).expect("config");
    let mut model = GlimmerModel::load(
        &context,
        &stream,
        model_config,
        kestrel_model_glimmer::model::WeightSource::Resident(&reader),
        kestrel_model_glimmer::model::GlimmerLoadConfig {
            compute_dtype: KESTREL_DTYPE_F32,
            max_context: 64,
            block_size: 4,
            num_kv_blocks: 64,
            max_sequences: 2,
            prefill_chunk_tokens: DEFAULT_PREFILL_CHUNK_TOKENS,
            quant: GlimmerWeightQuant::Dense,
            kv_quant: GlimmerKvQuant::None,
        },
    )
    .expect("load model");
    model
        .enable_draft_support(&context, 4, &[0, 2])
        .expect("enable draft support");
    assert_eq!(model.tap_layers(), Some(&[0usize, 2][..]));
    assert_eq!(model.verify_logit_capacity(), 5);
    let tokens = [5u32, 12, 33, 7, 19];
    let positions: Vec<u32> = (0..tokens.len() as u32).collect();
    let slots: Vec<i32> = (0..tokens.len() as i32).collect();
    let mut block_table = vec![0i32; 16];
    block_table[0] = 0;
    block_table[1] = 1;
    let seq_lens = [tokens.len() as u32];
    let query_lens = [tokens.len() as u32];
    let output = model
        .forward_all_logits(
            &context,
            &stream,
            &GlimmerForwardInput {
                token_ids: &tokens,
                positions: &positions,
                slot_mapping: &slots,
                block_table: &block_table,
                max_blocks_per_seq: block_table.len(),
                seq_lens: &seq_lens,
                query_lens: &query_lens,
            },
        )
        .expect("forward all logits");
    assert_eq!(output.rows, tokens.len());
    assert_eq!(output.vocab_size, common::SYNTH_VOCAB);
    let verify_buffer = model.verify_logits_buffer().expect("verify buffer");
    let mut bytes = vec![0u8; output.rows * common::SYNTH_VOCAB * 4];
    context
        .copy_d2h(&stream, verify_buffer, 0, &mut bytes)
        .expect("copy verify logits");
    let mut last = vec![0u8; output.vocab_size * 4];
    context
        .copy_d2h(&stream, model.logits_buffer(), 0, &mut last)
        .expect("persistent last row");
    assert!(
        last == bytes[bytes.len() - last.len()..],
        "the prefix must retain the entire final vocabulary row"
    );
    let logits = decode_to_f32(&bytes, KESTREL_DTYPE_F32).expect("decode logits");
    let mut max_diff = 0.0f32;
    for row in 0..tokens.len() {
        let expected = naive.logits(&tokens[..=row]);
        let actual = &logits[row * common::SYNTH_VOCAB..(row + 1) * common::SYNTH_VOCAB];
        for (index, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert!(a.is_finite(), "row {row} logit {index} non-finite");
            max_diff = max_diff.max((a - e).abs());
        }
    }
    assert!(max_diff <= 5e-3, "verify all-logits max diff {max_diff}");
    let taps = model.last_taps().expect("taps");
    assert_eq!(taps.num_taps, 2);
    assert_eq!(taps.rows, tokens.len());
    assert_eq!(taps.hidden, 64);
    assert_eq!(taps.dtype, KESTREL_DTYPE_F32);
    assert_eq!(taps.layers, &[0usize, 2][..]);
}

#[test]
fn draft_dense_quant_policies_load_and_generate_matching_baseline() {
    let plugin = require_plugin_path();
    let model_dir = model_fixture();
    let draft_dir = draft_fixture(model_dir.path());
    let mut baseline =
        GlimmerEngine::load(&plugin, model_dir.path(), engine_config(None, 2, Some(0)))
            .expect("baseline");
    let requests = vec![greedy_request(&LONG_PROMPT, 6)];
    let expected = baseline.generate_batch(&requests).expect("baseline greedy");
    for dense in [
        DraftDenseQuant::Native,
        DraftDenseQuant::W8,
        DraftDenseQuant::W4,
    ] {
        let mut config = engine_config(Some(draft_dir.path().to_path_buf()), 2, Some(0));
        config.dflash2_dense_quant = Some(dense);
        let mut engine =
            GlimmerEngine::load(&plugin, model_dir.path(), config).expect("load quant draft");
        assert!(engine.dflash2_active());
        let actual = engine
            .generate_batch(&requests)
            .expect("quant draft generate");
        assert_eq!(actual, expected, "draft dense policy {dense:?}");
        let stats = engine.spec_stats();
        assert!(stats.draft_rounds > 0, "{dense:?} stats: {stats:?}");
        assert!(stats.draft_accepted <= stats.draft_proposed);
    }
}

#[test]
fn batch_zero_token_and_stop_requests_with_draft_match_baseline() {
    let plugin = require_plugin_path();
    let model_dir = model_fixture();
    let draft_dir = draft_fixture(model_dir.path());
    let mut base_config = engine_config(None, 2, Some(0));
    base_config.max_sequences = 3;
    let mut baseline =
        GlimmerEngine::load(&plugin, model_dir.path(), base_config).expect("baseline");
    let mut spec_config = engine_config(Some(draft_dir.path().to_path_buf()), 2, Some(0));
    spec_config.max_sequences = 3;
    let mut spec = GlimmerEngine::load(&plugin, model_dir.path(), spec_config).expect("spec");
    let other_prompt = [7u32, 8, 9];
    let requests = vec![
        greedy_request(&PROMPT, 5),
        greedy_request(&other_prompt, 4),
        greedy_request(&PROMPT, 0),
    ];
    let expected = baseline.generate_batch(&requests).expect("baseline batch");
    let actual = spec.generate_batch(&requests).expect("spec batch");
    assert_eq!(actual, expected, "batch speculative parity");
    assert!(actual[2].tokens.is_empty());
    let stats = spec.spec_stats();
    assert!(stats.draft_rounds > 0);
    assert!(stats.draft_accepted <= stats.draft_proposed);
    assert_eq!(
        stats.trimmed_tokens,
        stats.draft_proposed - stats.draft_accepted
    );
}

#[test]
fn f16_compute_and_quantized_kv_speculative_match_baseline() {
    let plugin = require_plugin_path();
    let model_dir = model_fixture();
    let draft_dir = draft_fixture(model_dir.path());

    let mut base_f16 = engine_config(None, 2, Some(0));
    base_f16.compute_dtype = Some(KESTREL_DTYPE_F16);
    let mut spec_f16 = engine_config(Some(draft_dir.path().to_path_buf()), 2, Some(0));
    spec_f16.compute_dtype = Some(KESTREL_DTYPE_F16);
    let mut baseline = GlimmerEngine::load(&plugin, model_dir.path(), base_f16).expect("base f16");
    let mut spec = GlimmerEngine::load(&plugin, model_dir.path(), spec_f16).expect("spec f16");
    let requests = vec![greedy_request(&PROMPT, 6)];
    let expected = baseline
        .generate_batch(&requests)
        .expect("base f16 generate");
    let actual = spec.generate_batch(&requests).expect("spec f16 generate");
    assert_eq!(actual, expected, "F16 speculative parity");
    assert!(spec.spec_stats().draft_rounds > 0);

    let quant_value = quant_synthetic_config_value();
    let quant_config =
        GlimmerConfig::from_json_str(&quant_value.to_string()).expect("quant config");
    let quant_weights = synthetic_raw_weights(&quant_config, 11);
    let quant_dir = TempDir::new("kestrel-glimmer-dflash2-quant");
    write_engine_model_dir_with_config_value(&quant_dir, &quant_value, &quant_weights);
    let quant_draft = TempDir::new("kestrel-glimmer-dflash2-quant-draft");
    write_draft_sidecar(quant_draft.path(), &quant_value);
    for kv_quant in [GlimmerKvQuant::Int8, GlimmerKvQuant::W4] {
        let mut base_cfg = engine_config(None, 2, Some(0));
        base_cfg.max_context = 32;
        base_cfg.kv_blocks_override = Some(64);
        base_cfg.kv_quant = Some(kv_quant);
        let mut spec_cfg = engine_config(Some(quant_draft.path().to_path_buf()), 2, Some(0));
        spec_cfg.max_context = 32;
        spec_cfg.kv_blocks_override = Some(64);
        spec_cfg.kv_quant = Some(kv_quant);
        let mut base_quant =
            GlimmerEngine::load(&plugin, quant_dir.path(), base_cfg).expect("base quant");
        let mut spec_quant =
            GlimmerEngine::load(&plugin, quant_dir.path(), spec_cfg).expect("spec quant");
        let expected = base_quant
            .generate_batch(&requests)
            .expect("base quant generate");
        let actual = spec_quant
            .generate_batch(&requests)
            .expect("spec quant generate");
        assert_eq!(
            actual, expected,
            "quantized KV {kv_quant:?} speculative parity"
        );
        assert!(spec_quant.spec_stats().draft_rounds > 0);
    }
}

#[test]
fn greedy_lookup_matches_replay_across_rejections_and_stops() {
    let plugin = require_plugin_path();
    let dir = model_fixture();
    let config = engine_config(None, 8, Some(0));
    let mut base = GlimmerEngine::load(&plugin, dir.path(), config.clone()).unwrap();
    let mut lookup = GlimmerEngine::load(&plugin, dir.path(), config).unwrap();
    assert!(lookup.enable_prompt_lookup(8).is_err());
    lookup.enable_prompt_lookup(7).unwrap();
    let first = base.generate_batch(&[greedy_request(&PROMPT, 10)]).unwrap();
    let mut prompt = PROMPT.to_vec();
    prompt.extend_from_slice(&first[0].tokens[..6]);
    prompt.extend_from_slice(&PROMPT);
    let mut req = greedy_request(&prompt, 14);
    for stop in [None, first[0].tokens.first().copied()] {
        req.stop_tokens = stop.into_iter().collect();
        let batch = std::slice::from_ref(&req);
        assert_eq!(
            base.generate_batch(batch).unwrap(),
            lookup.generate_batch(batch).unwrap()
        );
    }
}
