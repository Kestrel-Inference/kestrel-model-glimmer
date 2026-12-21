// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Synthetic HF NVFP4 / block-FP8 Glimmer checkpoint tests against the CPU
//! reference backend plugin and dense golden models.

mod common;
use common::raw::{RawTensor, write_raw_safetensors};

use std::collections::BTreeMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use common::naive::NaiveModel;
use common::{
    TempDir, TensorData, require_plugin_path, synthetic_config, synthetic_config_value,
    synthetic_raw_weights, write_engine_model_dir_with_config_value,
};
use kestrel_backend::Plugin;
use kestrel_backend_abi::{
    KESTREL_DTYPE_BF16, KESTREL_DTYPE_F16, KESTREL_DTYPE_F32, KESTREL_DTYPE_FP8_E4M3,
};
use kestrel_engine::{GenerateRequest, SamplingParams};
use kestrel_model_glimmer::{
    DEFAULT_PREFILL_CHUNK_TOKENS, GlimmerConfig, GlimmerEngine, GlimmerEngineConfig,
    GlimmerForwardInput, GlimmerKvQuant, GlimmerModel, GlimmerWeightQuant, model_tensor_specs,
};
use kestrel_weights::{
    WeightReader, decode_to_f32, dequantize_nvfp4_canonical_f32, encode_f32_values,
    f32_to_fp8_e4m3, f32_to_fp8_e5m2, fp8_e4m3_to_f32, fp8_e5m2_to_f32, infer_fp8_block_size,
    quantize_nvfp4_canonical, split_nvfp4_scales_with_global,
};
use serde_json::{Map, Value, json};

const MAX_CONTEXT: usize = 16;
const BLOCK_SIZE: usize = 4;
const KV_BLOCKS: usize = 16;
const PROMPT: [u32; 5] = [5, 12, 33, 7, 19];

#[derive(Debug, Clone, Copy)]
enum ScaleDtype {
    F32,
    F16,
    BF16,
    Fp8E4M3,
}

impl ScaleDtype {
    fn dtype_code(self) -> u32 {
        match self {
            Self::F32 => KESTREL_DTYPE_F32,
            Self::F16 => KESTREL_DTYPE_F16,
            Self::BF16 => KESTREL_DTYPE_BF16,
            Self::Fp8E4M3 => KESTREL_DTYPE_FP8_E4M3,
        }
    }

    fn dtype_name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Fp8E4M3 => "F8_E4M3",
        }
    }

    fn encode(self, values: &[f32]) -> Vec<u8> {
        match self {
            Self::Fp8E4M3 => values.iter().map(|&value| f32_to_fp8_e4m3(value)).collect(),
            other => encode_f32_values(values, other.dtype_code()).expect("encode scales"),
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum FixtureQuant {
    Nvfp4Ct {
        with_global: bool,
        gate_up_globals: Option<(f32, f32)>,
    },
    Nvfp4ModelOpt,
    Fp8 {
        e5m2: bool,
        scale_inv: bool,
        scale_dtype: ScaleDtype,
    },
}

fn matrix_specs(config: &GlimmerConfig) -> Vec<(String, Vec<u64>)> {
    let specs = model_tensor_specs(&config.text);
    let mut out = vec![
        (specs.embed.name, specs.embed.shape),
        (specs.lm_head.name, specs.lm_head.shape),
    ];
    for layer in &specs.layers {
        for spec in [
            &layer.q_proj,
            &layer.k_proj,
            &layer.v_proj,
            &layer.o_proj,
            &layer.attn_gate_proj,
            &layer.mlp_gate_proj,
            &layer.mlp_up_proj,
            &layer.mlp_down_proj,
        ] {
            out.push((spec.name.clone(), spec.shape.clone()));
        }
    }
    out
}

fn encode_nvfp4(
    label: &str,
    values: &[f32],
    rows: usize,
    cols: usize,
    global: f32,
) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    let (codes, canonical) =
        quantize_nvfp4_canonical(values, rows, cols, global, label).expect("quantize nvfp4");
    let (scales_e4m3, effective) =
        split_nvfp4_scales_with_global(&canonical).expect("split scales");
    assert!((effective - global).abs() < 1e-6);
    let decoded =
        dequantize_nvfp4_canonical_f32(&codes, &canonical, rows, cols).expect("decode nvfp4");
    (codes, scales_e4m3.to_vec(), decoded)
}

fn encode_fp8(
    label: &str,
    values: &[f32],
    rows: usize,
    cols: usize,
    e5m2: bool,
    scale_dtype: ScaleDtype,
) -> (Vec<u8>, Vec<u8>, usize, usize, Vec<f32>) {
    let s_rows = rows.div_ceil(32).max(1);
    let s_cols = cols.div_ceil(32).max(1);
    let bn = infer_fp8_block_size(rows, s_rows);
    let bk = infer_fp8_block_size(cols, s_cols);
    let mut raw_scales = Vec::with_capacity(s_rows * s_cols);
    for tile_r in 0..s_rows {
        let r0 = (tile_r * bn).min(rows);
        let r1 = ((tile_r + 1) * bn).min(rows);
        for tile_c in 0..s_cols {
            let c0 = (tile_c * bk).min(cols);
            let c1 = ((tile_c + 1) * bk).min(cols);
            let mut max_abs = 0.0f32;
            for row in r0..r1 {
                for col in c0..c1 {
                    max_abs = max_abs.max(values[row * cols + col].abs());
                }
            }
            raw_scales.push((max_abs / 6.0).max(1e-3));
        }
    }
    let scale_bytes = scale_dtype.encode(&raw_scales);
    let stored_scales =
        decode_to_f32(&scale_bytes, scale_dtype.dtype_code()).expect("decode fixture scales");
    let mut codes = Vec::with_capacity(rows * cols);
    let mut decoded = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        let sr = (row / bn).min(s_rows - 1);
        for col in 0..cols {
            let sc = (col / bk).min(s_cols - 1);
            let scale = stored_scales[sr * s_cols + sc];
            let value = values[row * cols + col];
            let code = if e5m2 {
                f32_to_fp8_e5m2(value / scale)
            } else {
                f32_to_fp8_e4m3(value / scale)
            };
            codes.push(code);
            let decoded_value = if e5m2 {
                fp8_e5m2_to_f32(code)
            } else {
                fp8_e4m3_to_f32(code)
            };
            decoded.push(decoded_value * scale);
        }
    }
    let _ = label;
    (codes, scale_bytes, s_rows, s_cols, decoded)
}

fn build_quant_fixture(
    prefix: &str,
    quant: FixtureQuant,
) -> (TempDir, GlimmerConfig, BTreeMap<String, TensorData>) {
    let config = synthetic_config();
    let weights = synthetic_raw_weights(&config, 0x51A7);
    let mut golden = weights.clone();
    let matrix_map: BTreeMap<String, Vec<u64>> = matrix_specs(&config).into_iter().collect();
    let mut tensors = Vec::new();
    for (name, data) in &weights {
        if let Some(shape) = matrix_map.get(name) {
            let rows = shape[0] as usize;
            let cols = shape[1] as usize;
            let base = name.strip_suffix(".weight").expect("matrix suffix");
            match quant {
                FixtureQuant::Nvfp4Ct {
                    with_global,
                    gate_up_globals,
                } => {
                    let mut global = if with_global { 0.5f32 } else { 1.0 };
                    if let Some((gate_global, up_global)) = gate_up_globals {
                        if name.ends_with(".mlp.gate_proj.weight") {
                            global = gate_global;
                        } else if name.ends_with(".mlp.up_proj.weight") {
                            global = up_global;
                        }
                    }
                    let (codes, scales, decoded) =
                        encode_nvfp4(name, &data.values, rows, cols, global);
                    tensors.push(RawTensor {
                        name: format!("{base}.weight_packed"),
                        dtype: "U8",
                        shape: vec![rows as u64, (cols / 2) as u64],
                        bytes: codes,
                    });
                    tensors.push(RawTensor {
                        name: format!("{base}.weight_scale"),
                        dtype: "F8_E4M3",
                        shape: vec![rows as u64, (cols / 16) as u64],
                        bytes: scales,
                    });
                    if with_global {
                        let raw_global = encode_f32_values(&[1.0 / global], KESTREL_DTYPE_F32)
                            .expect("encode global");
                        tensors.push(RawTensor {
                            name: format!("{base}.weight_global_scale"),
                            dtype: "F32",
                            shape: vec![1],
                            bytes: raw_global,
                        });
                    }
                    golden.get_mut(name).expect("golden matrix").values = decoded;
                }
                FixtureQuant::Nvfp4ModelOpt => {
                    let global = 0.5f32;
                    let (codes, scales, decoded) =
                        encode_nvfp4(name, &data.values, rows, cols, global);
                    tensors.push(RawTensor {
                        name: name.clone(),
                        dtype: "U8",
                        shape: vec![rows as u64, (cols / 2) as u64],
                        bytes: codes,
                    });
                    tensors.push(RawTensor {
                        name: format!("{base}.weight_scale"),
                        dtype: "F8_E4M3",
                        shape: vec![rows as u64, (cols / 16) as u64],
                        bytes: scales,
                    });
                    tensors.push(RawTensor {
                        name: format!("{base}.weight_scale_2"),
                        dtype: "F32",
                        shape: vec![1],
                        bytes: encode_f32_values(&[global], KESTREL_DTYPE_F32)
                            .expect("encode scale_2"),
                    });
                    golden.get_mut(name).expect("golden matrix").values = decoded;
                }
                FixtureQuant::Fp8 {
                    e5m2,
                    scale_inv,
                    scale_dtype,
                } => {
                    let (codes, scale_bytes, s_rows, s_cols, decoded) =
                        encode_fp8(name, &data.values, rows, cols, e5m2, scale_dtype);
                    tensors.push(RawTensor {
                        name: name.clone(),
                        dtype: if e5m2 { "F8_E5M2" } else { "F8_E4M3" },
                        shape: vec![rows as u64, cols as u64],
                        bytes: codes,
                    });
                    let scale_name = if scale_inv {
                        format!("{base}.weight_scale_inv")
                    } else {
                        format!("{base}.weight_scale")
                    };
                    tensors.push(RawTensor {
                        name: scale_name,
                        dtype: scale_dtype.dtype_name(),
                        shape: vec![s_rows as u64, s_cols as u64],
                        bytes: scale_bytes,
                    });
                    golden.get_mut(name).expect("golden matrix").values = decoded;
                }
            }
        } else {
            tensors.push(RawTensor {
                name: name.clone(),
                dtype: "F32",
                shape: data.shape.clone(),
                bytes: encode_f32_values(&data.values, KESTREL_DTYPE_F32)
                    .expect("encode dense tensor"),
            });
        }
    }
    let dir = TempDir::new(prefix);
    dir.write("config.json", &synthetic_config_value().to_string());
    write_raw_safetensors(&dir.path().join("model.safetensors"), &tensors);
    (dir, config, golden)
}

fn dense_golden_dir(prefix: &str, golden: &BTreeMap<String, TensorData>) -> TempDir {
    let dir = TempDir::new(prefix);
    write_engine_model_dir_with_config_value(&dir, &synthetic_config_value(), golden);
    dir
}

fn load_direct_logits(plugin_path: &Path, model_dir: &Path, quant: GlimmerWeightQuant) -> Vec<f32> {
    tiered_logits(plugin_path, model_dir, quant, None).0
}

fn tiered_logits(
    plugin_path: &Path,
    model_dir: &Path,
    quant: GlimmerWeightQuant,
    budget: Option<u64>,
) -> (Vec<f32>, u64) {
    use kestrel_model_glimmer::model::WeightSource;
    let config = GlimmerConfig::from_dir(model_dir).expect("parse config");
    let reader = WeightReader::open(model_dir).expect("open weights");
    let plugin = Plugin::load(plugin_path).expect("load plugin");
    let context = plugin.open_context(0).expect("open context");
    let stream = context.create_stream().expect("create stream");
    let mut model = GlimmerModel::load(
        &context,
        &stream,
        config,
        match budget {
            None => WeightSource::Resident(&reader),
            Some(host_bytes) => WeightSource::StreamMlp {
                reader: std::sync::Arc::new(reader),
                resident_layers: 1,
                host_bytes,
            },
        },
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
    let slot_mapping: Vec<i32> = (0..PROMPT.len() as i32).collect();
    let block_table = [0i32, 1];
    let seq_lens = [PROMPT.len() as u32];
    let query_lens = [PROMPT.len() as u32];
    model
        .forward_last_logits(
            &context,
            &stream,
            &GlimmerForwardInput {
                token_ids: &PROMPT,
                positions: &positions,
                slot_mapping: &slot_mapping,
                block_table: &block_table,
                max_blocks_per_seq: block_table.len(),
                seq_lens: &seq_lens,
                query_lens: &query_lens,
            },
        )
        .expect("forward logits");
    let mut bytes = vec![0u8; common::SYNTH_VOCAB * 4];
    context
        .copy_d2h(&stream, model.logits_buffer(), 0, &mut bytes)
        .expect("copy logits");
    (
        decode_to_f32(&bytes, KESTREL_DTYPE_F32).expect("decode logits"),
        model.cached_weight_bytes(),
    )
}

fn assert_logits_close(actual: &[f32], expected: &[f32], tolerance: f32, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length");
    let mut max_diff = 0.0f32;
    let mut max_index = 0usize;
    for (index, (&left, &right)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(left.is_finite(), "{label}: non-finite logit {index}");
        let diff = (left - right).abs();
        if diff > max_diff {
            max_diff = diff;
            max_index = index;
        }
    }
    assert!(
        max_diff <= tolerance,
        "{label}: max diff {max_diff} at {max_index} exceeds {tolerance}"
    );
}

fn engine_config(quant: GlimmerWeightQuant) -> GlimmerEngineConfig {
    GlimmerEngineConfig {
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
    }
}

#[test]
fn nvfp4_ct_and_modelopt_match_dense_golden_and_engine() {
    let plugin_path = require_plugin_path();
    let config = synthetic_config();
    for (quant, label) in [
        (
            FixtureQuant::Nvfp4Ct {
                with_global: true,
                gate_up_globals: None,
            },
            "ct-global",
        ),
        (
            FixtureQuant::Nvfp4Ct {
                with_global: false,
                gate_up_globals: None,
            },
            "ct-no-global",
        ),
        (FixtureQuant::Nvfp4ModelOpt, "modelopt"),
    ] {
        let (quant_dir, _, golden) = build_quant_fixture("kestrel-glimmer-nvfp4", quant);
        let golden_dir = dense_golden_dir("kestrel-glimmer-nvfp4-golden", &golden);
        let naive = NaiveModel::from_raw_weights(&config, &golden);
        let expected = naive.logits(&PROMPT);
        let dense_logits =
            load_direct_logits(&plugin_path, golden_dir.path(), GlimmerWeightQuant::Dense);
        assert_logits_close(&dense_logits, &expected, 1e-4, &format!("{label} dense"));
        for weight_quant in [
            GlimmerWeightQuant::Dense,
            GlimmerWeightQuant::W8PerChannel,
            GlimmerWeightQuant::W4Group32,
        ] {
            let actual = load_direct_logits(&plugin_path, quant_dir.path(), weight_quant);
            assert_logits_close(
                &actual,
                &dense_logits,
                2e-4,
                &format!("{label} {weight_quant:?}"),
            );
        }
        let mut engine = GlimmerEngine::load(
            &plugin_path,
            quant_dir.path(),
            engine_config(GlimmerWeightQuant::W4Group32),
        )
        .expect("load NVFP4 engine");
        let request = GenerateRequest {
            session_id: 0,
            thinking_budget: None,
            prompt: PROMPT.to_vec(),
            max_new_tokens: 3,
            sampling: SamplingParams::greedy(),
            stop_tokens: Vec::new(),
            media: Vec::new(),
        };
        let outputs = engine
            .generate_batch(std::slice::from_ref(&request))
            .expect("NVFP4 generate");
        assert_eq!(outputs[0].tokens, naive.greedy(&PROMPT, 3));
    }
}

#[test]
fn nvfp4_gate_up_global_scale_reconciliation_loads_and_runs() {
    let plugin_path = require_plugin_path();
    let config = synthetic_config();
    let quant = FixtureQuant::Nvfp4Ct {
        with_global: true,
        gate_up_globals: Some((0.5, 0.25)),
    };
    let (quant_dir, _, golden) = build_quant_fixture("kestrel-glimmer-nvfp4-mixed-global", quant);
    let golden_dir = dense_golden_dir("kestrel-glimmer-nvfp4-mixed-global-golden", &golden);
    let naive = NaiveModel::from_raw_weights(&config, &golden);
    let expected = naive.logits(&PROMPT);
    let actual = load_direct_logits(&plugin_path, quant_dir.path(), GlimmerWeightQuant::Dense);
    assert_logits_close(&actual, &expected, 0.25, "reconciled NVFP4 gate/up");
    let dense_logits =
        load_direct_logits(&plugin_path, golden_dir.path(), GlimmerWeightQuant::Dense);
    assert_logits_close(&dense_logits, &expected, 1e-4, "dense golden");
}

#[test]
fn fp8_block_variants_match_dense_golden_and_dense_policies() {
    let plugin_path = require_plugin_path();
    let config = synthetic_config();
    let cases = [
        (
            FixtureQuant::Fp8 {
                e5m2: false,
                scale_inv: true,
                scale_dtype: ScaleDtype::F32,
            },
            "e4m3-inv-f32",
        ),
        (
            FixtureQuant::Fp8 {
                e5m2: false,
                scale_inv: false,
                scale_dtype: ScaleDtype::F32,
            },
            "e4m3-scale-f32",
        ),
        (
            FixtureQuant::Fp8 {
                e5m2: true,
                scale_inv: true,
                scale_dtype: ScaleDtype::F32,
            },
            "e5m2-inv-f32",
        ),
        (
            FixtureQuant::Fp8 {
                e5m2: true,
                scale_inv: false,
                scale_dtype: ScaleDtype::F32,
            },
            "e5m2-scale-f32",
        ),
        (
            FixtureQuant::Fp8 {
                e5m2: false,
                scale_inv: true,
                scale_dtype: ScaleDtype::BF16,
            },
            "e4m3-inv-bf16",
        ),
        (
            FixtureQuant::Fp8 {
                e5m2: false,
                scale_inv: false,
                scale_dtype: ScaleDtype::F16,
            },
            "e4m3-scale-f16",
        ),
        (
            FixtureQuant::Fp8 {
                e5m2: false,
                scale_inv: true,
                scale_dtype: ScaleDtype::Fp8E4M3,
            },
            "e4m3-inv-fp8",
        ),
    ];
    for (quant, label) in cases {
        let (quant_dir, _, golden) = build_quant_fixture("kestrel-glimmer-fp8", quant);
        let golden_dir = dense_golden_dir("kestrel-glimmer-fp8-golden", &golden);
        let naive = NaiveModel::from_raw_weights(&config, &golden);
        let expected = naive.logits(&PROMPT);
        let dense_logits =
            load_direct_logits(&plugin_path, golden_dir.path(), GlimmerWeightQuant::Dense);
        assert_logits_close(&dense_logits, &expected, 1e-4, &format!("{label} golden"));
        let actual = load_direct_logits(&plugin_path, quant_dir.path(), GlimmerWeightQuant::Dense);
        assert_logits_close(&actual, &dense_logits, 2e-4, &format!("{label} dense"));
        if label == "e4m3-inv-f32" {
            for (policy, tolerance) in [
                (GlimmerWeightQuant::W8PerChannel, 0.5f32),
                (GlimmerWeightQuant::W4Group32, 1.5f32),
            ] {
                let quantized = load_direct_logits(&plugin_path, quant_dir.path(), policy);
                assert_logits_close(
                    &quantized,
                    &expected,
                    tolerance,
                    &format!("{label} {policy:?}"),
                );
            }
            let mut engine = GlimmerEngine::load(
                &plugin_path,
                quant_dir.path(),
                engine_config(GlimmerWeightQuant::Dense),
            )
            .expect("load FP8 engine");
            let outputs = engine
                .generate(&[PROMPT.to_vec()], 3, SamplingParams::greedy())
                .expect("FP8 generate");
            assert_eq!(outputs[0].tokens, naive.greedy(&PROMPT, 3));
        }
    }
}

#[test]
fn malformed_quant_sources_fail_closed() {
    let plugin_path = require_plugin_path();
    let (quant_dir, _, _) = build_quant_fixture(
        "kestrel-glimmer-malformed",
        FixtureQuant::Fp8 {
            e5m2: false,
            scale_inv: true,
            scale_dtype: ScaleDtype::F32,
        },
    );
    // Remove a required scale tensor by rebuilding the safetensors without it.
    let header_path = quant_dir.path().join("model.safetensors");
    let bytes = std::fs::read(&header_path).expect("read fixture safetensors");
    let header_len = u64::from_le_bytes(bytes[..8].try_into().expect("header len")) as usize;
    let header: Value =
        serde_json::from_slice(&bytes[8..8 + header_len]).expect("parse fixture header");
    let mut object = header.as_object().expect("header object").clone();
    let scale_name = "model.language_model.layers.0.self_attn.q_proj.weight_scale_inv";
    assert!(object.remove(scale_name).is_some());
    let raw = bytes[8 + header_len..].to_vec();
    // Rebuild with the same data offsets minus the removed tensor bytes and fix offsets.
    let mut new_data = Vec::new();
    let mut kept = Map::new();
    let mut entries: Vec<(String, Value)> = object.into_iter().collect();
    entries.sort_by_key(|(_, value)| value["data_offsets"][0].as_u64().unwrap_or_default());
    for (name, value) in entries {
        let start = value["data_offsets"][0].as_u64().expect("start") as usize;
        let end = value["data_offsets"][1].as_u64().expect("end") as usize;
        let new_start = new_data.len() as u64;
        new_data.extend_from_slice(&raw[start..end]);
        let new_end = new_data.len() as u64;
        kept.insert(
            name,
            json!({
                "dtype": value["dtype"],
                "shape": value["shape"],
                "data_offsets": [new_start, new_end],
            }),
        );
    }
    let header_bytes = serde_json::to_vec(&Value::Object(kept)).expect("serialize header");
    let mut file = File::create(&header_path).expect("rewrite safetensors");
    file.write_all(&(header_bytes.len() as u64).to_le_bytes())
        .expect("write header len");
    file.write_all(&header_bytes).expect("write header");
    file.write_all(&new_data).expect("write data");
    let config = GlimmerConfig::from_dir(quant_dir.path()).expect("parse config");
    let reader = WeightReader::open(quant_dir.path()).expect("open weights");
    let plugin = Plugin::load(&plugin_path).expect("load plugin");
    let context = plugin.open_context(0).expect("open context");
    let stream = context.create_stream().expect("create stream");
    let error = GlimmerModel::load(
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
            quant: GlimmerWeightQuant::Dense,
            kv_quant: GlimmerKvQuant::None,
        },
    )
    .err()
    .expect("missing FP8 scale must fail closed");
    assert!(
        error.to_string().contains("FP8") && error.to_string().contains("scale"),
        "unexpected error: {error}"
    );
}

fn fused_gate_up_fixture(
    prefix: &str,
    nvfp4: bool,
) -> (TempDir, GlimmerConfig, BTreeMap<String, TensorData>) {
    let config = synthetic_config();
    let weights = synthetic_raw_weights(&config, 0x51A7);
    let mut golden = weights.clone();
    let specs = model_tensor_specs(&config.text);
    let mut skipped: BTreeMap<String, ()> = BTreeMap::new();
    let mut tensors = Vec::new();
    for layer in &specs.layers {
        let gate = &layer.mlp_gate_proj;
        let up = &layer.mlp_up_proj;
        let mut values = weights[&gate.name].values.clone();
        values.extend_from_slice(&weights[&up.name].values);
        let rows = gate.shape[0] as usize;
        let cols = gate.shape[1] as usize;
        let fused_base = gate
            .name
            .strip_suffix("gate_proj.weight")
            .expect("fused base");
        if nvfp4 {
            let fused_name = format!("{fused_base}gate_up_proj.weight");
            let (codes, canonical) =
                quantize_nvfp4_canonical(&values, rows * 2, cols, 0.5, &fused_name)
                    .expect("quantize fused nvfp4");
            let (scales, global) =
                split_nvfp4_scales_with_global(&canonical).expect("split fused scales");
            let decoded = dequantize_nvfp4_canonical_f32(&codes, &canonical, rows * 2, cols)
                .expect("decode fused nvfp4");
            golden.get_mut(&gate.name).expect("golden gate").values =
                decoded[..rows * cols].to_vec();
            golden.get_mut(&up.name).expect("golden up").values = decoded[rows * cols..].to_vec();
            tensors.push(RawTensor {
                name: format!("{fused_base}gate_up_proj.weight_packed"),
                dtype: "U8",
                shape: vec![(rows * 2) as u64, (cols / 2) as u64],
                bytes: codes,
            });
            tensors.push(RawTensor {
                name: format!("{fused_base}gate_up_proj.weight_scale"),
                dtype: "F8_E4M3",
                shape: vec![(rows * 2) as u64, (cols / 16) as u64],
                bytes: scales.to_vec(),
            });
            tensors.push(RawTensor {
                name: format!("{fused_base}gate_up_proj.weight_global_scale"),
                dtype: "F32",
                shape: vec![1],
                bytes: encode_f32_values(&[1.0 / global], KESTREL_DTYPE_F32)
                    .expect("encode fused global"),
            });
        } else {
            tensors.push(RawTensor {
                name: format!("{fused_base}gate_up_proj.weight"),
                dtype: "F32",
                shape: vec![(rows * 2) as u64, cols as u64],
                bytes: encode_f32_values(&values, KESTREL_DTYPE_F32).expect("encode fused dense"),
            });
        }
        skipped.insert(gate.name.clone(), ());
        skipped.insert(up.name.clone(), ());
    }
    for (name, data) in &weights {
        if skipped.contains_key(name) {
            continue;
        }
        tensors.push(RawTensor {
            name: name.clone(),
            dtype: "F32",
            shape: data.shape.clone(),
            bytes: encode_f32_values(&data.values, KESTREL_DTYPE_F32).expect("encode tensor"),
        });
    }
    let dir = TempDir::new(prefix);
    dir.write("config.json", &synthetic_config_value().to_string());
    write_raw_safetensors(&dir.path().join("model.safetensors"), &tensors);
    (dir, config, golden)
}

#[test]
fn fused_gate_up_source_matches_separate_golden() {
    let plugin_path = require_plugin_path();
    for nvfp4 in [false, true] {
        let (dir, config, golden) = fused_gate_up_fixture("kestrel-glimmer-fused-gate-up", nvfp4);
        let naive = NaiveModel::from_raw_weights(&config, &golden);
        let expected = naive.logits(&PROMPT);
        let actual = load_direct_logits(&plugin_path, dir.path(), GlimmerWeightQuant::Dense);
        let tolerance = if nvfp4 { 2e-3 } else { 1e-4 };
        assert_logits_close(
            &actual,
            &expected,
            tolerance,
            if nvfp4 { "fused nvfp4" } else { "fused dense" },
        );
    }
}

#[test]
fn tiered_nvfp4_preserves_logits_and_only_caches_whole_layers() {
    let plugin = require_plugin_path();
    let (dir, _, _) = build_quant_fixture(
        "tiered-nvfp4",
        FixtureQuant::Nvfp4Ct {
            with_global: true,
            gate_up_globals: Some((0.5, 0.25)),
        },
    );
    let quant = GlimmerWeightQuant::Dense;
    let reference = load_direct_logits(&plugin, dir.path(), quant);
    let layer = 3 * 64 * 64 * 9 / 16 + 8;
    for (budget, expected) in [
        (0, 0),
        (layer - 1, 0),
        (layer, layer),
        (layer * 3, layer * 2),
        (u64::MAX, layer * 2 + 300 * 64 * 9 / 16 + 4),
    ] {
        let (actual, used) = tiered_logits(&plugin, dir.path(), quant, Some(budget));
        assert_eq!(used, expected);
        assert_eq!(actual, reference);
    }
}
