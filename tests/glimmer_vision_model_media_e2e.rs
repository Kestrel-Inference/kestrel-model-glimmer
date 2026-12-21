// SPDX-License-Identifier: Apache-2.0
#![forbid(unsafe_code)]

//! Direct model-level media injection logits parity: single-chunk vs chunked
//! prefill with vision scatter, compared against the naive host reference.

mod common;
mod vision_fixture;

use common::naive::NaiveModel;
use common::vision_naive::NaiveVision;
use common::{SYNTH_IMAGE, SYNTH_IMAGE_END, SYNTH_IMAGE_START, TempDir, require_plugin_path};
use kestrel_backend::Plugin;
use kestrel_backend_abi::KESTREL_DTYPE_F32;
use kestrel_model_glimmer::vision::{VisionGrid, plan_vision_grid};
use kestrel_model_glimmer::{
    GlimmerConfig, GlimmerForwardInput, GlimmerKvQuant, GlimmerMediaScatter, GlimmerModel,
    GlimmerWeightQuant,
};
use kestrel_weights::{WeightReader, decode_to_f32};
use vision_fixture::{
    TINY_PATCH, synthetic_vision_weights, test_image, vision_config, vision_config_of,
    write_vision_engine_model_dir,
};

const MAX_CONTEXT: usize = 64;
const BLOCK_SIZE: usize = 4;
const KV_BLOCKS: usize = 64;
const WEIGHT_SEED: u64 = 0x51A7;

#[allow(
    clippy::type_complexity,
    reason = "Preserve the typed tensor tuple at this boundary"
)]
fn build_fixture() -> (
    TempDir,
    GlimmerConfig,
    std::collections::BTreeMap<String, common::TensorData>,
    Vec<u32>,
    Vec<u32>,
    VisionGrid,
    Vec<Vec<f32>>,
) {
    let config = vision_config();
    let weights = synthetic_vision_weights(&config, WEIGHT_SEED);
    let dir = TempDir::new("kestrel-glimmer-visual-model-media");
    write_vision_engine_model_dir(&dir, &weights);
    let vision = vision_config_of(&config);
    let grid = plan_vision_grid(vision, 8, 8).expect("grid");
    let visual = grid.num_merged_tokens();
    assert_eq!(visual, 4);
    let mut prompt = vec![5u32, 12, SYNTH_IMAGE_START];
    prompt.extend(std::iter::repeat_n(SYNTH_IMAGE, visual));
    prompt.push(SYNTH_IMAGE_END);
    prompt.extend_from_slice(&[7, 19, 23, 31]);
    let positions: Vec<u32> = (3..3 + visual as u32).collect();
    let naive = NaiveVision::from_raw_weights(&config, &weights);
    let (rows, naive_grid) = naive.encode(&test_image(8, 8, 5));
    assert_eq!(naive_grid, grid);
    (dir, config, weights, prompt, positions, grid, rows)
}

fn run_model_prefill(
    plugin_path: &std::path::Path,
    model_dir: &std::path::Path,
    prompt: &[u32],
    positions_abs: &[u32],
    prefill_chunk_tokens: usize,
) -> Vec<f32> {
    let config = GlimmerConfig::from_dir(model_dir).expect("config");
    let reader = WeightReader::open(model_dir).expect("weights");
    let plugin = Plugin::load(plugin_path).expect("plugin");
    let context = plugin.open_context(0).expect("context");
    let stream = context.create_stream().expect("stream");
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
            prefill_chunk_tokens,
            quant: GlimmerWeightQuant::Dense,
            kv_quant: GlimmerKvQuant::None,
        },
    )
    .expect("load model");
    let vision = model.vision_runtime().expect("vision runtime");
    let grid = plan_vision_grid(model.config().vision.as_ref().expect("vision config"), 8, 8)
        .expect("grid");
    let image = test_image(8, 8, 5);
    let encoded_input =
        kestrel_model_glimmer::vision::VisionImage::from_original(&image, &grid, TINY_PATCH)
            .expect("vision image");
    let encoded = vision
        .encode_batch(&context, &stream, &[encoded_input])
        .expect("encode");
    assert_eq!(encoded.rows, positions_abs.len());
    let max_blocks = MAX_CONTEXT.div_ceil(BLOCK_SIZE);
    let mut block_table = vec![0i32; max_blocks];
    for (block, slot) in block_table.iter_mut().enumerate() {
        *slot = block as i32;
    }
    let mut kv_start = 0usize;
    while kv_start < prompt.len() {
        let end = (kv_start + prefill_chunk_tokens).min(prompt.len());
        let chunk_len = end - kv_start;
        let positions: Vec<u32> = (kv_start as u32..end as u32).collect();
        let slots: Vec<i32> = (kv_start as i32..end as i32).collect();
        let seq_len = [end as u32];
        let query_len = [chunk_len as u32];
        let input = GlimmerForwardInput {
            token_ids: &prompt[kv_start..end],
            positions: &positions,
            slot_mapping: &slots,
            block_table: &block_table,
            max_blocks_per_seq: max_blocks,
            seq_lens: &seq_len,
            query_lens: &query_len,
        };
        let relative: Vec<i32> = positions_abs
            .iter()
            .map(|&position| {
                let position = position as usize;
                if position >= kv_start && position < end {
                    (position - kv_start) as i32
                } else {
                    -1
                }
            })
            .collect();
        let has_visual = relative.iter().any(|&position| position >= 0);
        let media = has_visual.then_some(GlimmerMediaScatter {
            source: &encoded.buffer,
            rows: encoded.rows,
            positions: &relative,
            text_hidden: model.config().text.hidden_size,
        });
        model
            .forward_last_logits_with_media(&context, &stream, &input, media.as_ref())
            .unwrap_or_else(|error| panic!("prefill chunk {kv_start}..{end} failed: {error}"));
        kv_start = end;
    }
    let vocab = model.config().text.vocab_size;
    let mut bytes = vec![0u8; vocab * 4];
    context
        .copy_d2h(&stream, model.logits_buffer(), 0, &mut bytes)
        .expect("copy logits");
    decode_to_f32(&bytes, KESTREL_DTYPE_F32).expect("decode logits")
}

fn max_abs_diff(left: &[f32], right: &[f32]) -> f32 {
    assert_eq!(left.len(), right.len());
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn media_scatter_chunked_prefill_logits_match_single_chunk_and_naive() {
    let plugin_path = require_plugin_path();
    let (dir, config, weights, prompt, positions, _grid, rows) = build_fixture();
    let naive = NaiveModel::from_raw_weights(&config, &weights);
    let expected = naive.logits_with_media(&prompt, &positions, &rows);
    let single_logits =
        run_model_prefill(&plugin_path, dir.path(), &prompt, &positions, MAX_CONTEXT);
    let chunked_logits = run_model_prefill(&plugin_path, dir.path(), &prompt, &positions, 5);
    assert!(max_abs_diff(&single_logits, &expected) < 1e-4);
    assert!(
        max_abs_diff(&chunked_logits, &single_logits) < 1e-4,
        "chunked prefill logits diverged from single-chunk prefill"
    );
}
