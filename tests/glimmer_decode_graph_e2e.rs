// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! End-to-end decode-graph checks on synthetic Muse-Glimmer fixtures:
//! graph-enabled greedy/sampled/streaming/batch/chunked-prefill decode must
//! match graph-disabled eager decode exactly for dense, int8 and w4 KV, and
//! capture/replay counters must advance only when the backend exposes graph
//! capture (`KESTREL_DECODE_GRAPH_EXPECT=capture|eager` selects the expectation).

mod common;

use std::path::Path;

use common::naive::NaiveModel;
use common::{
    TempDir, quant_synthetic_config_value, require_plugin_path, synthetic_config,
    synthetic_raw_weights, write_engine_model_dir, write_engine_model_dir_with_config_value,
};
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_engine::{GenerateOutput, GenerateRequest, SamplingParams};
use kestrel_model_glimmer::{
    GlimmerConfig, GlimmerEngine, GlimmerEngineConfig, GlimmerKvQuant, GlimmerWeightQuant,
};

const MAX_CONTEXT: usize = 16;
const BLOCK_SIZE: usize = 4;
const KV_BLOCKS: usize = 32;
const PROMPT: [u32; 5] = [5, 12, 33, 7, 19];
const PROMPT_B: [u32; 3] = [7, 8, 9];
const LONG_PROMPT: [u32; 12] = [5, 12, 33, 7, 19, 41, 8, 17, 26, 3, 44, 9];
const WEIGHT_SEED: u64 = 0x51A7;

fn expected_graph_support() -> Option<bool> {
    match std::env::var("KESTREL_DECODE_GRAPH_EXPECT").ok().as_deref() {
        Some("capture") => Some(true),
        Some("eager") => Some(false),
        _ => None,
    }
}

fn dense_fixture(seed: u64) -> (TempDir, NaiveModel) {
    let config = synthetic_config();
    let weights = synthetic_raw_weights(&config, seed);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let dir = TempDir::new("kestrel-glimmer-decode-graph-dense");
    write_engine_model_dir(&dir, &weights);
    (dir, naive)
}

fn quant_fixture(seed: u64) -> TempDir {
    let value = quant_synthetic_config_value();
    let config = GlimmerConfig::from_json_str(&value.to_string()).expect("parse quant config");
    let weights = synthetic_raw_weights(&config, seed);
    let dir = TempDir::new("kestrel-glimmer-decode-graph-quant");
    write_engine_model_dir_with_config_value(&dir, &value, &weights);
    dir
}

fn engine_config(kv_quant: GlimmerKvQuant, prefill_chunk_tokens: usize) -> GlimmerEngineConfig {
    GlimmerEngineConfig {
        max_context: MAX_CONTEXT,
        max_sequences: 2,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(KV_BLOCKS),
        prefill_chunk_tokens,
        post_load_vram_reserve_bytes: 0,
        dense_quant: Some(GlimmerWeightQuant::Dense),
        kv_quant: Some(kv_quant),
        prefix_cache_bytes: Some(0),
        dflash2_model_dir: None,
        disable_dflash2: false,
        dflash2_dense_quant: None,
    }
}

fn load_engine(
    plugin_path: &Path,
    model_dir: &Path,
    kv_quant: GlimmerKvQuant,
    prefill_chunk_tokens: usize,
) -> GlimmerEngine {
    GlimmerEngine::load(
        plugin_path,
        model_dir,
        engine_config(kv_quant, prefill_chunk_tokens),
    )
    .unwrap_or_else(|error| panic!("load Glimmer engine from {}: {error}", model_dir.display()))
}

fn greedy_request(prompt: &[u32], max_new_tokens: usize) -> GenerateRequest {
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

fn sampled_request(prompt: &[u32], max_new_tokens: usize) -> GenerateRequest {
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

struct StreamRun {
    outputs: Vec<GenerateOutput>,
    traces: Vec<Vec<u32>>,
    events: Vec<(usize, u32)>,
}

fn stream_run(engine: &mut GlimmerEngine, requests: &[GenerateRequest]) -> StreamRun {
    let mut events = Vec::new();
    let mut traces = vec![Vec::new(); requests.len()];
    let outputs = engine
        .generate_batch_streaming(requests, |index, token| {
            events.push((index, token));
            traces[index].push(token);
        })
        .expect("streaming generate");
    StreamRun {
        outputs,
        traces,
        events,
    }
}

fn assert_stream_runs_equal(label: &str, graph: &StreamRun, baseline: &StreamRun) {
    assert_eq!(graph.outputs, baseline.outputs, "{label}: outputs");
    assert_eq!(graph.traces, baseline.traces, "{label}: traces");
    assert_eq!(graph.events, baseline.events, "{label}: events");
}

fn counters(engine: &GlimmerEngine) -> (u64, u64) {
    (
        engine.decode_graph_captures(),
        engine.decode_graph_replays(),
    )
}

fn assert_graph_progress(
    label: &str,
    engine: &GlimmerEngine,
    before: (u64, u64),
    expected: Option<bool>,
) {
    let after = counters(engine);
    println!(
        "{label}: captures {} -> {} replays {} -> {}",
        before.0, after.0, before.1, after.1
    );
    match expected {
        Some(true) => {
            assert!(
                after.0 > before.0,
                "{label}: expected capture counter to advance ({before:?} -> {after:?})"
            );
            assert!(
                after.1 > before.1,
                "{label}: expected replay counter to advance ({before:?} -> {after:?})"
            );
        }
        Some(false) => {
            assert_eq!(
                after, before,
                "{label}: backend without graph support must stay eager"
            );
        }
        None => {
            if after != before {
                assert!(after.0 >= before.0 && after.1 >= before.1);
            }
        }
    }
}

fn assert_greedy_matches_naive(
    label: &str,
    actual: &[GenerateOutput],
    naive: &NaiveModel,
    prompts: &[(&[u32], usize)],
) {
    assert_eq!(actual.len(), prompts.len(), "{label}: output count");
    for (output, (prompt, max_new_tokens)) in actual.iter().zip(prompts) {
        let expected = naive.greedy(prompt, *max_new_tokens);
        assert_eq!(
            output.tokens, expected,
            "{label}: greedy tokens for prompt {prompt:?}"
        );
    }
}

#[test]
fn dense_decode_graph_matches_eager_on_decode_paths() {
    let plugin_path = require_plugin_path();
    let (dir, naive) = dense_fixture(WEIGHT_SEED);
    let expected = expected_graph_support();
    println!("plugin={} graph_expect={expected:?}", plugin_path.display());

    let mut engine = load_engine(&plugin_path, dir.path(), GlimmerKvQuant::None, 512);
    assert!(engine.decode_graph_enabled(), "decode graph starts enabled");
    assert_eq!(counters(&engine), (0, 0));

    let raw_request = greedy_request(&PROMPT, 6);
    let graph_greedy = engine
        .generate_batch(std::slice::from_ref(&raw_request))
        .expect("graph-enabled greedy");
    assert_greedy_matches_naive("greedy", &graph_greedy, &naive, &[(&PROMPT, 6)]);
    let greedy_counters = counters(&engine);
    println!(
        "greedy: captures={} replays={}",
        greedy_counters.0, greedy_counters.1
    );
    match expected {
        Some(true) => {
            assert!(greedy_counters.0 >= 1);
            assert!(greedy_counters.1 >= 1);
        }
        Some(false) => assert_eq!(greedy_counters, (0, 0)),
        None => {
            if greedy_counters != (0, 0) {
                assert!(greedy_counters.0 >= 1 && greedy_counters.1 >= 1);
            }
        }
    }

    engine.set_decode_graph_enabled(false);
    assert!(!engine.decode_graph_enabled());
    let disabled_before = counters(&engine);
    let baseline_greedy = engine
        .generate_batch(std::slice::from_ref(&raw_request))
        .expect("disabled greedy");
    assert_eq!(baseline_greedy, graph_greedy);
    assert_eq!(
        counters(&engine),
        disabled_before,
        "disabled graph must not capture or replay"
    );

    let sampled = sampled_request(&PROMPT, 8);
    let baseline_sampled = engine
        .generate_batch(std::slice::from_ref(&sampled))
        .expect("disabled sampled");
    engine.set_decode_graph_enabled(true);
    let sampled_before = counters(&engine);
    let graph_sampled = engine
        .generate_batch(std::slice::from_ref(&sampled))
        .expect("graph-enabled sampled");
    assert_eq!(graph_sampled, baseline_sampled);
    assert_graph_progress("sampled", &engine, sampled_before, expected);

    let batch_requests = [greedy_request(&PROMPT, 5), sampled_request(&PROMPT, 4)];
    engine.set_decode_graph_enabled(false);
    let baseline_batch = stream_run(&mut engine, &batch_requests);
    engine.set_decode_graph_enabled(true);
    let batch_before = counters(&engine);
    let graph_batch = stream_run(&mut engine, &batch_requests);
    assert_stream_runs_equal("streaming batch", &graph_batch, &baseline_batch);
    assert_graph_progress("streaming batch", &engine, batch_before, expected);

    let mut chunked_engine = load_engine(&plugin_path, dir.path(), GlimmerKvQuant::None, 2);
    chunked_engine.set_decode_graph_enabled(false);
    let baseline_chunked = chunked_engine
        .generate_batch(&[greedy_request(&PROMPT, 5)])
        .expect("disabled chunked prefill");
    assert_eq!(counters(&chunked_engine), (0, 0));
    chunked_engine.set_decode_graph_enabled(true);
    let chunked_before = counters(&chunked_engine);
    let graph_chunked = chunked_engine
        .generate_batch(&[greedy_request(&PROMPT, 5)])
        .expect("graph chunked prefill");
    assert_eq!(graph_chunked, baseline_chunked);
    assert_graph_progress("chunked prefill", &chunked_engine, chunked_before, expected);
    println!("dense decode graph parity passed (graph_expect={expected:?})");
}

#[test]
fn quantized_kv_decode_graph_matches_eager() {
    let plugin_path = require_plugin_path();
    let dir = quant_fixture(11);
    let expected = expected_graph_support();
    for kv_quant in [GlimmerKvQuant::Int8, GlimmerKvQuant::W4] {
        let mut engine = load_engine(&plugin_path, dir.path(), kv_quant, 2);
        assert!(engine.decode_graph_enabled());
        engine.set_decode_graph_enabled(false);
        let requests = [
            greedy_request(&LONG_PROMPT, 4),
            greedy_request(&PROMPT_B, 4),
        ];
        let baseline = engine
            .generate_batch(&requests)
            .expect("disabled quantized generate");
        assert_eq!(counters(&engine), (0, 0));

        engine.set_decode_graph_enabled(true);
        let before = counters(&engine);
        let graph = engine
            .generate_batch(&requests)
            .expect("graph quantized generate");
        assert_eq!(
            graph, baseline,
            "{kv_quant:?} graph decode diverged from eager"
        );
        assert_graph_progress(&format!("quant {kv_quant:?}"), &engine, before, expected);
        println!("{kv_quant:?} quantized KV decode graph parity passed");
    }
}

#[test]
fn workspace_growth_invalidates_captured_decode_graphs() {
    let plugin_path = require_plugin_path();
    let (dir, naive) = dense_fixture(WEIGHT_SEED);
    let expected = expected_graph_support();
    let mut engine = load_engine(&plugin_path, dir.path(), GlimmerKvQuant::None, 512);
    assert!(engine.decode_graph_enabled());

    let first = engine
        .generate_batch(&[greedy_request(&PROMPT, 6)])
        .expect("first request");
    assert_greedy_matches_naive("first request", &first, &naive, &[(&PROMPT, 6)]);
    let after_first = counters(&engine);
    println!("after first request: counters={after_first:?}");

    // The longer prompt grows the token workspace capacity (5 -> 12 tokens),
    // bumping the model workspace generation and invalidating ready graphs.
    let second = engine
        .generate_batch(&[greedy_request(&LONG_PROMPT, 4)])
        .expect("second request");
    assert_greedy_matches_naive("second request", &second, &naive, &[(&LONG_PROMPT, 4)]);
    let after_second = counters(&engine);
    println!("after longer prompt: counters={after_second:?}");

    match expected {
        Some(true) => {
            assert!(after_first.0 >= 1 && after_first.1 >= 1);
            assert!(
                after_second.0 > after_first.0,
                "workspace growth must force a fresh graph capture"
            );
            assert!(
                after_second.1 > after_first.1,
                "recaptured graph must replay after the warm-up step"
            );
        }
        Some(false) => assert_eq!(after_first, (0, 0)),
        None => {
            if after_first.0 > 0 {
                assert!(after_second.0 > after_first.0);
                assert!(after_second.1 > after_first.1);
            }
        }
    }
    if expected == Some(false) {
        assert_eq!(after_second, (0, 0));
    }
}

#[test]
fn unmatched_lookup_reuses_single_token_graph() {
    let plugin = require_plugin_path();
    let (dir, naive) = dense_fixture(WEIGHT_SEED);
    let mut engine = load_engine(&plugin, dir.path(), GlimmerKvQuant::None, 512);
    // One candidate is below the minimum suffix continuation length.
    engine.enable_prompt_lookup(1).unwrap();
    let output = engine
        .generate_batch(&[greedy_request(&PROMPT, 6)])
        .unwrap();
    assert_greedy_matches_naive("lookup", &output, &naive, &[(&PROMPT, 6)]);
    assert_graph_progress("lookup", &engine, (0, 0), expected_graph_support());
}
