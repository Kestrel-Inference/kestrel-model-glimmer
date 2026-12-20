// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Synthetic Muse-Glimmer multi-turn prefix-cache tests: cache hits match a
//! no-cache baseline for dense and quantized KV, exact-prefix reuse drives
//! sampling from cached logits, chunked suffix prefill spans chunks, misses,
//! disabled/session-zero behavior, LRU eviction and oversized skip, plus
//! compatibility with the decode-graph path.

mod common;

use std::path::Path;

use common::naive::NaiveModel;
use common::{
    TempDir, quant_synthetic_config_value, require_plugin_path, synthetic_config,
    synthetic_raw_weights, write_engine_model_dir, write_engine_model_dir_with_config_value,
};
use kestrel_backend_abi::{KESTREL_DTYPE_F16, KESTREL_DTYPE_F32};
use kestrel_engine::{FinishReason, GenerateRequest, SamplingParams};
use kestrel_model_glimmer::{
    GlimmerConfig, GlimmerEngine, GlimmerEngineConfig, GlimmerKvQuant, GlimmerWeightQuant,
};

const BLOCK_SIZE: usize = 4;
const CHUNK: usize = 2;
const DENSE_MAX_CONTEXT: usize = 16;
const DENSE_KV_BLOCKS: usize = 16;
const QUANT_MAX_CONTEXT: usize = 32;
const QUANT_KV_BLOCKS: usize = 32;
const WEIGHT_SEED: u64 = 0x51A7;
const QUANT_SEED: u64 = 11;
const PROMPT: [u32; 5] = [5, 12, 33, 7, 19];
const EXTRA: [u32; 2] = [10, 12];
const BUDGET: u64 = 1024 * 1024;

fn dense_fixture() -> (TempDir, NaiveModel) {
    let config = synthetic_config();
    let weights = synthetic_raw_weights(&config, WEIGHT_SEED);
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let dir = TempDir::new("kestrel-glimmer-prefix-dense");
    write_engine_model_dir(&dir, &weights);
    (dir, naive)
}

fn quant_fixture() -> TempDir {
    let value = quant_synthetic_config_value();
    let config = GlimmerConfig::from_json_str(&value.to_string()).expect("parse quant config");
    let weights = synthetic_raw_weights(&config, QUANT_SEED);
    let dir = TempDir::new("kestrel-glimmer-prefix-quant");
    write_engine_model_dir_with_config_value(&dir, &value, &weights);
    dir
}

fn dense_config(
    compute_dtype: u32,
    chunk: usize,
    prefix_cache_bytes: Option<u64>,
) -> GlimmerEngineConfig {
    GlimmerEngineConfig {
        max_context: DENSE_MAX_CONTEXT,
        max_sequences: 2,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(compute_dtype),
        kv_blocks_override: Some(DENSE_KV_BLOCKS),
        prefill_chunk_tokens: chunk,
        post_load_vram_reserve_bytes: 0,
        dense_quant: Some(GlimmerWeightQuant::Dense),
        kv_quant: Some(GlimmerKvQuant::None),
        prefix_cache_bytes,
        dflash2_model_dir: None,
        disable_dflash2: false,
        dflash2_dense_quant: None,
    }
}

fn quant_config(
    kv_quant: GlimmerKvQuant,
    chunk: usize,
    prefix_cache_bytes: Option<u64>,
) -> GlimmerEngineConfig {
    GlimmerEngineConfig {
        max_context: QUANT_MAX_CONTEXT,
        max_sequences: 2,
        block_size: BLOCK_SIZE,
        compute_dtype: Some(KESTREL_DTYPE_F32),
        kv_blocks_override: Some(QUANT_KV_BLOCKS),
        prefill_chunk_tokens: chunk,
        post_load_vram_reserve_bytes: 0,
        dense_quant: Some(GlimmerWeightQuant::Dense),
        kv_quant: Some(kv_quant),
        prefix_cache_bytes,
        dflash2_model_dir: None,
        disable_dflash2: false,
        dflash2_dense_quant: None,
    }
}

fn load_engine(plugin: &Path, model_dir: &Path, config: GlimmerEngineConfig) -> GlimmerEngine {
    GlimmerEngine::load(plugin, model_dir, config)
        .unwrap_or_else(|error| panic!("load Glimmer engine: {error}"))
}

fn request(prompt: Vec<u32>, session_id: u64, max_new_tokens: usize) -> GenerateRequest {
    GenerateRequest {
        session_id,
        thinking_budget: None,
        prompt,
        max_new_tokens,
        sampling: SamplingParams::greedy(),
        stop_tokens: Vec::new(),
        media: Vec::new(),
    }
}

fn generate_one(
    engine: &mut GlimmerEngine,
    prompt: Vec<u32>,
    session_id: u64,
    max_new_tokens: usize,
) -> Vec<u32> {
    engine
        .generate_batch(&[request(prompt, session_id, max_new_tokens)])
        .expect("generate")
        .into_iter()
        .next()
        .expect("one output")
        .tokens
}

fn multi_turn_prompt(prompt1: &[u32], gen1: &[u32], extra: &[u32]) -> Vec<u32> {
    let mut prompt2 = prompt1.to_vec();
    prompt2.extend_from_slice(gen1);
    prompt2.extend_from_slice(extra);
    prompt2
}

#[test]
fn prefix_cache_multi_turn_hit_matches_baseline_dense_and_quantized() {
    let plugin = require_plugin_path();
    let (dense_dir, naive) = dense_fixture();
    let quant_dir = quant_fixture();

    let cases = [
        (
            "dense-f32",
            false,
            GlimmerWeightQuant::Dense,
            GlimmerKvQuant::None,
            KESTREL_DTYPE_F32,
        ),
        (
            "dense-f16",
            false,
            GlimmerWeightQuant::Dense,
            GlimmerKvQuant::None,
            KESTREL_DTYPE_F16,
        ),
        (
            "int8",
            true,
            GlimmerWeightQuant::Dense,
            GlimmerKvQuant::Int8,
            KESTREL_DTYPE_F32,
        ),
        (
            "w4",
            true,
            GlimmerWeightQuant::Dense,
            GlimmerKvQuant::W4,
            KESTREL_DTYPE_F32,
        ),
    ];
    for (label, quantized, _weight_quant, kv_quant, dtype) in cases {
        let dir = if quantized {
            quant_dir.path()
        } else {
            dense_dir.path()
        };
        let cfg = |budget| {
            if quantized {
                quant_config(kv_quant, CHUNK, budget)
            } else {
                dense_config(dtype, CHUNK, budget)
            }
        };
        let mut baseline = load_engine(&plugin, dir, cfg(Some(0)));
        let mut cached = load_engine(&plugin, dir, cfg(Some(BUDGET)));
        assert!(cached.prefix_cache_enabled(), "{label}");
        assert_eq!(cached.prefix_cache_capacity_bytes(), BUDGET, "{label}");
        assert!(!baseline.prefix_cache_enabled(), "{label}");

        let prompt1 = PROMPT.to_vec();
        let baseline1 = generate_one(&mut baseline, prompt1.clone(), 42, 3);
        let cached1 = generate_one(&mut cached, prompt1.clone(), 42, 3);
        assert_eq!(cached1, baseline1, "{label}: turn 1 tokens");
        let prompt2 = multi_turn_prompt(&prompt1, &cached1, &EXTRA);
        let baseline2 = generate_one(&mut baseline, prompt2.clone(), 42, 3);
        let cached2 = generate_one(&mut cached, prompt2, 42, 3);
        assert_eq!(cached2, baseline2, "{label}: turn 2 tokens");
        if label == "dense-f32" {
            assert_eq!(cached1, naive.greedy(&prompt1, 3), "{label}: naive turn 1");
            assert_eq!(
                cached2,
                naive.greedy(&multi_turn_prompt(&prompt1, &baseline1, &EXTRA), 3),
                "{label}: naive turn 2"
            );
        }

        let processed = prompt1.len() + cached1.len() - 1;
        let stats = cached.prefix_cache_stats().expect("prefix stats");
        assert_eq!(stats.hits, 1, "{label}");
        assert_eq!(stats.misses, 1, "{label}");
        assert_eq!(stats.saved_tokens, processed as u64, "{label}");
        assert_eq!(stats.restored_tokens, processed as u64, "{label}");
        assert_eq!(stats.snapshots, 2, "{label}");
        assert_eq!(stats.evictions, 0, "{label}");
        assert_eq!(stats.cached_sessions, 1, "{label}");
        assert!(stats.cached_bytes > 0, "{label}");
    }
}

#[test]
fn prefix_cache_exact_prefix_reuses_logits_and_restores_state_for_decode() {
    let plugin = require_plugin_path();
    let (dir, naive) = dense_fixture();
    let mut engine = load_engine(
        &plugin,
        dir.path(),
        dense_config(KESTREL_DTYPE_F32, CHUNK, Some(BUDGET)),
    );

    let prompt = PROMPT.to_vec();
    let out1 = generate_one(&mut engine, prompt.clone(), 99, 2);
    assert_eq!(out1, naive.greedy(&prompt, 2));
    // Turn 1 forwarded prompt + out1[0]; the cached logits predict out1[1].
    let mut processed = prompt.clone();
    processed.push(out1[0]);
    let expected_two = naive.greedy(&processed, 2);
    assert_eq!(expected_two[0], out1[1]);

    let out2 = engine
        .generate_batch(&[request(processed.clone(), 99, 2)])
        .expect("exact prefix reuse");
    assert_eq!(out2[0].tokens, expected_two);
    assert_eq!(out2[0].finish_reason, FinishReason::Length);
    let stats = engine.prefix_cache_stats().expect("stats");
    assert_eq!(stats.hits, 1);
    assert_eq!(stats.misses, 1);
    assert_eq!(stats.saved_tokens, processed.len() as u64);
    assert_eq!(stats.restored_tokens, processed.len() as u64);
    assert_eq!(stats.evictions, 0);
    assert_eq!(stats.cached_sessions, 1);
    assert_eq!(stats.snapshots, 2);
}

#[test]
fn prefix_cache_misses_for_wrong_prefix_or_session_and_bypasses_when_disabled() {
    let plugin = require_plugin_path();
    let (dir, naive) = dense_fixture();
    let mut engine = load_engine(
        &plugin,
        dir.path(),
        dense_config(KESTREL_DTYPE_F32, CHUNK, Some(BUDGET)),
    );

    let prompt_a = PROMPT.to_vec();
    let prompt_b = vec![6u32, 13, 34, 8, 20];
    let out_a = generate_one(&mut engine, prompt_a.clone(), 3, 2);
    assert_eq!(out_a, naive.greedy(&prompt_a, 2));
    let out_b = generate_one(&mut engine, prompt_b.clone(), 3, 1);
    assert_eq!(out_b, naive.greedy(&prompt_b, 1));
    let out_other_session = generate_one(&mut engine, prompt_a.clone(), 4, 1);
    assert_eq!(out_other_session, naive.greedy(&prompt_a, 1));
    let stats = engine.prefix_cache_stats().expect("stats");
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.misses, 3);
    assert_eq!(stats.evictions, 0);
    assert_eq!(stats.snapshots, 3);
    assert_eq!(stats.cached_sessions, 2);
    assert_eq!(stats.saved_tokens, 0);

    // Explicit zero budget disables the cache entirely.
    let mut disabled = load_engine(
        &plugin,
        dir.path(),
        dense_config(KESTREL_DTYPE_F32, CHUNK, Some(0)),
    );
    assert!(!disabled.prefix_cache_enabled());
    assert!(disabled.prefix_cache_stats().is_none());
    assert_eq!(disabled.prefix_cache_capacity_bytes(), 0);
    assert_eq!(
        generate_one(&mut disabled, prompt_a.clone(), 9, 2),
        naive.greedy(&prompt_a, 2)
    );

    // Enabled cache: session id 0 bypasses lookup and snapshot storage.
    let mut session_zero = load_engine(
        &plugin,
        dir.path(),
        dense_config(KESTREL_DTYPE_F32, CHUNK, Some(BUDGET)),
    );
    let first = generate_one(&mut session_zero, prompt_a.clone(), 0, 2);
    assert_eq!(first, naive.greedy(&prompt_a, 2));
    let second = generate_one(&mut session_zero, prompt_a.clone(), 0, 2);
    assert_eq!(second, naive.greedy(&prompt_a, 2));
    let stats = session_zero.prefix_cache_stats().expect("stats");
    assert_eq!(stats.hits, 0);
    assert_eq!(stats.misses, 0);
    assert_eq!(stats.snapshots, 0);
    assert_eq!(stats.cached_sessions, 0);
    assert_eq!(stats.cached_bytes, 0);

    assert_eq!(
        generate_one(&mut session_zero, prompt_a.clone(), 7, 2),
        naive.greedy(&prompt_a, 2)
    );
    let after_store = session_zero.prefix_cache_stats().expect("stats");
    assert_eq!(after_store.misses, 1);
    assert_eq!(after_store.snapshots, 1);
    assert_eq!(after_store.cached_sessions, 1);
    assert_eq!(
        generate_one(&mut session_zero, prompt_a, 0, 2),
        naive.greedy(&PROMPT, 2)
    );
    let after_bypass = session_zero.prefix_cache_stats().expect("stats");
    assert_eq!(after_bypass.hits, 0);
    assert_eq!(after_bypass.misses, 1);
    assert_eq!(after_bypass.snapshots, 1);
    assert_eq!(after_bypass.cached_sessions, 1);
}

#[test]
fn prefix_cache_oversized_snapshot_skips_without_failing() {
    let plugin = require_plugin_path();
    let (dir, naive) = dense_fixture();
    let expected = naive.greedy(&PROMPT, 1);
    // 64 bytes is below the 300 * 4 B F32 logits row alone.
    let mut engine = load_engine(
        &plugin,
        dir.path(),
        dense_config(KESTREL_DTYPE_F32, CHUNK, Some(64)),
    );
    assert!(engine.prefix_cache_enabled());
    assert_eq!(engine.prefix_cache_capacity_bytes(), 64);
    for attempt in 0..2 {
        let out = engine
            .generate_batch(&[request(PROMPT.to_vec(), 21, 1)])
            .unwrap_or_else(|error| panic!("attempt {attempt} must not fail: {error}"));
        assert_eq!(out[0].tokens, expected);
        let stats = engine.prefix_cache_stats().expect("stats");
        assert_eq!(stats.hits, 0);
        assert_eq!(stats.misses, attempt as u64 + 1);
        assert_eq!(stats.snapshots, 0);
        assert_eq!(stats.skipped_snapshots, attempt as u64 + 1);
        assert_eq!(stats.cached_sessions, 0);
        assert_eq!(stats.cached_bytes, 0);
    }
}

#[test]
fn prefix_cache_lru_evicts_least_recent_session_with_exact_budget() {
    let plugin = require_plugin_path();
    let (dir, naive) = dense_fixture();
    let expected = naive.greedy(&PROMPT, 1);

    let mut probe = load_engine(
        &plugin,
        dir.path(),
        dense_config(KESTREL_DTYPE_F32, CHUNK, Some(BUDGET)),
    );
    let out = probe
        .generate_batch(&[request(PROMPT.to_vec(), 1, 1)])
        .expect("probe generate");
    assert_eq!(out[0].tokens, expected);
    let snapshot_bytes = probe
        .prefix_cache_stats()
        .expect("probe stats")
        .cached_bytes;
    assert!(snapshot_bytes > 64);

    let mut engine = load_engine(
        &plugin,
        dir.path(),
        dense_config(KESTREL_DTYPE_F32, CHUNK, Some(snapshot_bytes)),
    );
    assert_eq!(engine.prefix_cache_capacity_bytes(), snapshot_bytes);
    for session_id in [1u64, 2] {
        assert_eq!(
            generate_one(&mut engine, PROMPT.to_vec(), session_id, 1),
            expected
        );
    }
    let filled = engine.prefix_cache_stats().expect("stats");
    assert_eq!(filled.hits, 0);
    assert_eq!(filled.misses, 2);
    assert_eq!(filled.evictions, 1);
    assert_eq!(filled.cached_sessions, 1);
    assert_eq!(filled.cached_bytes, snapshot_bytes);

    assert_eq!(generate_one(&mut engine, PROMPT.to_vec(), 1, 1), expected);
    let missed = engine.prefix_cache_stats().expect("stats");
    assert_eq!(missed.hits, 0);
    assert_eq!(missed.misses, 3);
    assert_eq!(missed.evictions, 2);
    assert_eq!(missed.cached_sessions, 1);

    assert_eq!(generate_one(&mut engine, PROMPT.to_vec(), 1, 1), expected);
    let hit = engine.prefix_cache_stats().expect("stats");
    assert_eq!(hit.hits, 1);
    assert_eq!(hit.misses, 3);
    assert_eq!(hit.saved_tokens, PROMPT.len() as u64);
    assert_eq!(hit.restored_tokens, PROMPT.len() as u64);
    assert_eq!(hit.evictions, 2);
    assert_eq!(hit.cached_sessions, 1);
}

#[test]
fn prefix_cache_hit_matches_eager_graph_disabled_path() {
    let plugin = require_plugin_path();
    let (dir, naive) = dense_fixture();
    let mut graph_engine = load_engine(
        &plugin,
        dir.path(),
        dense_config(KESTREL_DTYPE_F32, CHUNK, Some(BUDGET)),
    );
    assert!(graph_engine.decode_graph_enabled());
    let mut eager_engine = load_engine(
        &plugin,
        dir.path(),
        dense_config(KESTREL_DTYPE_F32, CHUNK, Some(BUDGET)),
    );
    eager_engine.set_decode_graph_enabled(false);

    let prompt1 = PROMPT.to_vec();
    let expected1 = naive.greedy(&prompt1, 4);
    let graph1 = generate_one(&mut graph_engine, prompt1.clone(), 55, 4);
    let eager1 = generate_one(&mut eager_engine, prompt1.clone(), 55, 4);
    assert_eq!(graph1, expected1);
    assert_eq!(graph1, eager1);
    let prompt2 = multi_turn_prompt(&prompt1, &graph1, &EXTRA);
    let expected2 = naive.greedy(&prompt2, 4);
    let graph2 = generate_one(&mut graph_engine, prompt2.clone(), 55, 4);
    let eager2 = generate_one(&mut eager_engine, prompt2, 55, 4);
    assert_eq!(graph2, expected2);
    assert_eq!(graph2, eager2);
    println!(
        "prefix cache graph counters: captures={} replays={}",
        graph_engine.decode_graph_captures(),
        graph_engine.decode_graph_replays()
    );
    assert_eq!(
        graph_engine.prefix_cache_stats().map(|stats| stats.hits),
        Some(1)
    );
    assert_eq!(
        eager_engine.prefix_cache_stats().map(|stats| stats.hits),
        Some(1)
    );
}
