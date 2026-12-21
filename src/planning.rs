// SPDX-License-Identifier: Apache-2.0

//! Backend-neutral planned device-memory estimates for Muse-Glimmer.
//!
//! Sliding-attention layers allocate fixed per-sequence KV rings
//! (`max_sequences * R_blocks` blocks) instead of full-context KV pools, so
//! their bytes are charged as fixed overhead while the planner only derives
//! full-context KV blocks for full-attention layers. Forward scratch is charged for the
//! largest scheduled text batch. Draft tap buffers are accounted separately.

use kestrel_models::ModelError;
use kestrel_weights::{LinearQuantFormat, W4_GROUP_SIZE, WeightReader};

use crate::config::{GlimmerConfig, GlimmerTextConfig};
use crate::kv_layout::{sliding_kv_layout, sliding_layer_count};
use crate::kv_quant::GlimmerKvQuant;
use crate::vision::{checkpoint_has_vision_weights, vision_weight_bytes_estimate};
use crate::weights::GlimmerWeightQuant;

/// Both v1 backends expand dense prepared matrices to f32. Budget the
/// entire tower at that width, including small vectors and the position table
/// as a conservative upper bound. The source dtype controls uploads only.
pub(crate) fn planned_vision_weights(
    config: &GlimmerConfig,
    reader: &WeightReader,
) -> Result<u64, ModelError> {
    if checkpoint_has_vision_weights(reader) {
        vision_weight_bytes_estimate(config, kestrel_backend_abi::KESTREL_DTYPE_F32)
    } else {
        Ok(0)
    }
}

fn policy_matrix_bytes(
    rows: usize,
    cols: usize,
    quant: GlimmerWeightQuant,
    elem_size: u64,
) -> Result<u64, ModelError> {
    let rows = rows as u64;
    let cols = cols as u64;
    match quant {
        GlimmerWeightQuant::Dense => rows
            .checked_mul(cols)
            .and_then(|count| count.checked_mul(elem_size.max(4))),
        GlimmerWeightQuant::W8PerChannel => rows
            .checked_mul(cols)
            .and_then(|count| count.checked_add(rows.checked_mul(2)?)),
        GlimmerWeightQuant::W4Group32 => {
            if !cols.is_multiple_of(W4_GROUP_SIZE) {
                return Err(ModelError::Unsupported(format!(
                    "matrix [{rows}, {cols}] columns are not divisible by {W4_GROUP_SIZE} for INT4 quantization"
                )));
            }
            rows.checked_mul(cols / 2).and_then(|count| {
                count.checked_add(rows.checked_mul((cols / W4_GROUP_SIZE) * 2)?)
            })
        }
    }
    .ok_or_else(|| ModelError::Config("planned weight bytes overflow".to_string()))
}

/// Prepared NVFP4 bytes for one `[rows, cols]` matrix: 4-bit codes
/// (`rows*cols/2`), E4M3 group scales (`rows*(cols/16)`) and the trailing
/// 4-byte effective global scale (`9/16` byte/weight plus exact global tail).
pub(crate) fn nvfp4_matrix_bytes(rows: usize, cols: usize) -> Result<u64, ModelError> {
    if rows == 0 || cols == 0 || !cols.is_multiple_of(16) {
        return Err(ModelError::Weights(format!(
            "NVFP4 matrix [{rows}, {cols}] requires positive rows and cols divisible by 16"
        )));
    }
    let rows_u64 = rows as u64;
    let cols_u64 = cols as u64;
    rows_u64
        .checked_mul(cols_u64 / 2)
        .and_then(|data| {
            let scales = rows_u64.checked_mul(cols_u64 / 16)?;
            data.checked_add(scales)?.checked_add(4)
        })
        .ok_or_else(|| ModelError::Config("planned NVFP4 weight bytes overflow".to_string()))
}

fn source_format(
    reader: &WeightReader,
    name: &str,
) -> Result<Option<LinearQuantFormat>, ModelError> {
    Ok(crate::weights::detect_source(reader, name)?.map(|keys| keys.format))
}

pub(crate) struct WeightBudget {
    pub(crate) total: u64,
    pub(crate) mlp_bytes: Vec<u64>,
}

/// Matrix storage bytes estimate used by the execution planner.
#[cfg(test)]
pub(crate) fn planned_weight_bytes(
    config: &GlimmerTextConfig,
    quant: GlimmerWeightQuant,
    elem_size: u64,
) -> Result<u64, ModelError> {
    planned_weight_bytes_with(config, quant, elem_size, |_| Ok(None))
}

/// Source-aware planning estimate used at engine load. NVFP4 sources are
/// charged as native prepared NVFP4 (regardless of the dense W4/W8 policy
/// because the loader keeps them native); FP8-block sources and dense
/// matrices are charged according to the configured dense policy.
pub(crate) fn planned_weights(
    config: &GlimmerTextConfig,
    reader: &WeightReader,
    quant: GlimmerWeightQuant,
    elem_size: u64,
) -> Result<WeightBudget, ModelError> {
    weight_totals(config, quant, elem_size, |name| source_format(reader, name))
}

fn is_nvfp4_format(format: Option<LinearQuantFormat>) -> bool {
    matches!(
        format,
        Some(LinearQuantFormat::Nvfp4Ct | LinearQuantFormat::Nvfp4ModelOpt)
    )
}

fn planned_matrix_bytes<F>(
    detect: &mut F,
    name: &str,
    rows: usize,
    cols: usize,
    quant: GlimmerWeightQuant,
    elem_size: u64,
) -> Result<u64, ModelError>
where
    F: FnMut(&str) -> Result<Option<LinearQuantFormat>, ModelError>,
{
    if is_nvfp4_format(detect(name)?) {
        nvfp4_matrix_bytes(rows, cols)
    } else {
        policy_matrix_bytes(rows, cols, quant, elem_size)
    }
}

fn add_planned_bytes(total: &mut u64, bytes: u64) -> Result<(), ModelError> {
    *total = total
        .checked_add(bytes)
        .ok_or_else(|| ModelError::Config("planned weight total overflows".to_string()))?;
    Ok(())
}

#[cfg(test)]
fn planned_weight_bytes_with<F>(
    config: &GlimmerTextConfig,
    quant: GlimmerWeightQuant,
    elem_size: u64,
    detect: F,
) -> Result<u64, ModelError>
where
    F: FnMut(&str) -> Result<Option<LinearQuantFormat>, ModelError>,
{
    weight_totals(config, quant, elem_size, detect).map(|budget| budget.total)
}

fn weight_totals<F>(
    config: &GlimmerTextConfig,
    quant: GlimmerWeightQuant,
    elem_size: u64,
    mut detect: F,
) -> Result<WeightBudget, ModelError>
where
    F: FnMut(&str) -> Result<Option<LinearQuantFormat>, ModelError>,
{
    let mut total = 0u64;
    let mut mlp_bytes = Vec::new();
    let hidden = config.hidden_size;
    let intermediate = config.intermediate_size;
    let vocab = config.vocab_size;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    add_planned_bytes(
        &mut total,
        planned_matrix_bytes(
            &mut detect,
            "model.language_model.embed_tokens.weight",
            vocab,
            hidden,
            quant,
            elem_size,
        )?,
    )?;
    add_planned_bytes(
        &mut total,
        planned_matrix_bytes(
            &mut detect,
            "lm_head.weight",
            vocab,
            hidden,
            quant,
            elem_size,
        )?,
    )?;
    for index in 0..config.num_hidden_layers {
        let base = format!("model.language_model.layers.{index}");
        for (suffix, rows, cols) in [
            ("self_attn.q_proj.weight", q_dim, hidden),
            ("self_attn.k_proj.weight", kv_dim, hidden),
            ("self_attn.v_proj.weight", kv_dim, hidden),
            ("self_attn.o_proj.weight", hidden, q_dim),
            ("self_attn.gate_proj.weight", q_dim, hidden),
        ] {
            let name = format!("{base}.{suffix}");
            add_planned_bytes(
                &mut total,
                planned_matrix_bytes(&mut detect, &name, rows, cols, quant, elem_size)?,
            )?;
        }
        let before_mlp = total;
        add_planned_bytes(
            &mut total,
            planned_matrix_bytes(
                &mut detect,
                &format!("{base}.mlp.down_proj.weight"),
                hidden,
                intermediate,
                quant,
                elem_size,
            )?,
        )?;
        let gate_name = format!("{base}.mlp.gate_proj.weight");
        let up_name = format!("{base}.mlp.up_proj.weight");
        let gate = detect(&gate_name)?;
        let up = detect(&up_name)?;
        let native = match (gate, up) {
            (None, None) => is_nvfp4_format(detect(&format!("{base}.mlp.gate_up_proj.weight"))?),
            _ => is_nvfp4_format(gate) && is_nvfp4_format(up),
        };
        let fused_rows = intermediate
            .checked_mul(2)
            .ok_or_else(|| ModelError::Config("fused MLP rows overflow".into()))?;
        let fused_bytes = if native {
            // The two NVFP4 parts are concatenated into one prepared matrix
            // with a single reconciled global-scale tail.
            nvfp4_matrix_bytes(fused_rows, hidden)?
        } else {
            policy_matrix_bytes(fused_rows, hidden, quant, elem_size)?
        };
        add_planned_bytes(&mut total, fused_bytes)?;
        mlp_bytes.push(total - before_mlp);
    }
    Ok(WeightBudget { total, mlp_bytes })
}

/// Bytes of all per-sequence sliding KV rings across sliding layers.
///
/// Ring capacity is `round_up(block_size, sliding_window +
/// prefill_chunk_tokens - 1)` tokens per sequence per sliding layer, with
/// separate K and V buffers; full-attention layers are accounted by the
/// execution planner's KV block capacity instead. Row bytes follow `kv_quant`
/// (dense compute dtype or canonical quantized row layout).
pub(crate) fn planned_sliding_kv_bytes(
    config: &GlimmerTextConfig,
    block_size: usize,
    max_sequences: usize,
    prefill_chunk_tokens: usize,
    elem_size: u64,
    kv_quant: GlimmerKvQuant,
) -> Result<u64, ModelError> {
    let Some(layout) = sliding_kv_layout(config, block_size, max_sequences, prefill_chunk_tokens)?
    else {
        return Ok(0);
    };
    let layers = u64::try_from(sliding_layer_count(config))
        .map_err(|_| ModelError::Config("sliding layer count exceeds u64".to_string()))?;
    let total_blocks = u64::try_from(layout.total_ring_blocks)
        .map_err(|_| ModelError::Config("sliding ring block count exceeds u64".to_string()))?;
    let block_tokens = u64::try_from(layout.block_size)
        .map_err(|_| ModelError::Config("block size exceeds u64".to_string()))?;
    let heads = u64::try_from(config.num_key_value_heads)
        .map_err(|_| ModelError::Config("num_key_value_heads exceeds u64".to_string()))?;
    let row_bytes = kv_quant.row_bytes(config.head_dim, elem_size)?;
    layers
        .checked_mul(2)
        .and_then(|value| value.checked_mul(total_blocks))
        .and_then(|value| value.checked_mul(block_tokens))
        .and_then(|value| value.checked_mul(heads))
        .and_then(|value| value.checked_mul(row_bytes))
        .ok_or_else(|| ModelError::Config("planned sliding KV bytes overflow".to_string()))
}

/// Required full-attention KV bytes for the requested capacity (`max_context`
/// rounded up to whole blocks per sequence, `max_sequences` sequences, K+V for
/// every full-attention layer) using `kv_quant` row storage.
pub(crate) fn planned_full_kv_bytes(
    config: &GlimmerTextConfig,
    max_context: usize,
    block_size: usize,
    max_sequences: usize,
    elem_size: u64,
    kv_quant: GlimmerKvQuant,
) -> Result<u64, ModelError> {
    if block_size == 0 || max_context == 0 || max_sequences == 0 {
        return Err(ModelError::Config(
            "full-attention KV capacity dimensions must be positive".to_string(),
        ));
    }
    let layers = u64::try_from(crate::kv_layout::full_attention_layer_count(config))
        .map_err(|_| ModelError::Config("full layer count exceeds u64".to_string()))?;
    let blocks_per_sequence = max_context.div_ceil(block_size);
    let num_blocks = blocks_per_sequence
        .checked_mul(max_sequences)
        .ok_or_else(|| ModelError::Config("full KV block count overflows".to_string()))?;
    let per_tensor = kv_quant.kv_cache_tensor_bytes(
        config.head_dim,
        config.num_key_value_heads,
        num_blocks,
        block_size,
        elem_size,
    )?;
    layers
        .checked_mul(2)
        .and_then(|value| value.checked_mul(per_tensor))
        .ok_or_else(|| ModelError::Config("planned full KV bytes overflow".to_string()))
}

/// Effective `(num_kv_heads, head_dim)` geometry handed to the generic
/// execution planner so its `layers * 2 * heads * head_dim * dtype_bytes` KV
/// formula equals the quantized cache bytes per token.
///
/// The planner has no storage-quantization field, so for quantized KV we pass
/// `num_kv_heads = 1` and `head_dim = ceil(num_kv_heads * row_bytes /
/// elem_size)`. This is exact whenever the row-byte product is divisible by
/// the compute element size (all F16/BF16 compute modes and most F32 cases),
/// and rounds up conservatively otherwise (never under-charges device memory).
pub(crate) fn planner_kv_geometry(
    config: &GlimmerTextConfig,
    kv_quant: GlimmerKvQuant,
    elem_size: u64,
) -> Result<(usize, usize), ModelError> {
    if !kv_quant.is_quantized() {
        return Ok((config.num_key_value_heads, config.head_dim));
    }
    if elem_size == 0 {
        return Err(ModelError::Config(
            "compute element size must be positive".to_string(),
        ));
    }
    let row_bytes = kv_quant.row_bytes(config.head_dim, elem_size)?;
    let target = (config.num_key_value_heads as u64)
        .checked_mul(row_bytes)
        .ok_or_else(|| ModelError::Config("planner KV geometry overflows u64".to_string()))?;
    let plan_head_dim = target.div_ceil(elem_size);
    let plan_head_dim = usize::try_from(plan_head_dim)
        .map_err(|_| ModelError::Config("planner KV geometry exceeds usize".to_string()))?;
    if plan_head_dim == 0 {
        return Err(ModelError::Config(
            "planner KV geometry must be positive".to_string(),
        ));
    }
    Ok((1, plan_head_dim))
}

pub(crate) struct KvLimits {
    pub(crate) max_context: usize,
    pub(crate) block_size: usize,
    pub(crate) max_sequences: usize,
    pub(crate) prefill_chunk_tokens: usize,
}
/// Fixed overhead bytes (norms + rope caches + sliding KV rings) charged
/// against device memory.
pub(crate) fn planned_fixed_overhead(
    config: &GlimmerTextConfig,
    limits: KvLimits,
    elem_size: u64,
    kv_quant: GlimmerKvQuant,
) -> Result<u64, ModelError> {
    let KvLimits {
        max_context,
        block_size,
        max_sequences,
        prefill_chunk_tokens,
    } = limits;
    let layers = config.num_hidden_layers as u64;
    let hidden = config.hidden_size as u64;
    let head_dim = config.head_dim as u64;
    let per_layer_vectors = 4u64
        .checked_mul(hidden)
        .and_then(|count| count.checked_add(2u64.checked_mul(head_dim)?))
        .ok_or_else(|| ModelError::Config("planned norm overhead overflows".to_string()))?;
    let global_vectors = 2u64
        .checked_mul(hidden)
        .ok_or_else(|| ModelError::Config("planned norm overhead overflows".to_string()))?;
    let norm_bytes = layers
        .checked_mul(per_layer_vectors)
        .and_then(|count| count.checked_add(global_vectors))
        .and_then(|count| count.checked_mul(elem_size))
        .ok_or_else(|| ModelError::Config("planned norm overhead overflows".to_string()))?;
    let unique_thetas = config.unique_rope_thetas().len() as u64;
    let cache_bytes = u64::try_from(max_context)
        .ok()
        .and_then(|context| context.checked_mul(head_dim))
        .and_then(|count| count.checked_mul(unique_thetas))
        .and_then(|count| count.checked_mul(4))
        .ok_or_else(|| ModelError::Config("planned rope overhead overflows".to_string()))?;
    let sliding_kv_bytes = planned_sliding_kv_bytes(
        config,
        block_size,
        max_sequences,
        prefill_chunk_tokens,
        elem_size,
        kv_quant,
    )?;
    let tokens = prefill_chunk_tokens.min(max_context).max(max_sequences);
    let workspace = crate::forward::Workspace::planned_bytes(config, tokens, elem_size)?;
    let total = norm_bytes
        .checked_add(cache_bytes)
        .and_then(|value| value.checked_add(sliding_kv_bytes))
        .and_then(|value| value.checked_add(workspace))
        .ok_or_else(|| ModelError::Config("planned fixed overhead overflows".to_string()))?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{
        KvLimits, nvfp4_matrix_bytes, planned_fixed_overhead, planned_full_kv_bytes,
        planned_sliding_kv_bytes, planned_weight_bytes, planned_weight_bytes_with,
        planner_kv_geometry, policy_matrix_bytes,
    };
    use crate::config::GlimmerConfig;
    use crate::kv_quant::GlimmerKvQuant;
    use crate::weights::GlimmerWeightQuant;
    use kestrel_weights::LinearQuantFormat;
    use serde_json::json;

    const OFFICIAL_CONFIG: &str = include_str!("../tests/fixtures/glimmer_official_config.json");

    fn official_text_config() -> crate::config::GlimmerTextConfig {
        GlimmerConfig::from_json_str(OFFICIAL_CONFIG)
            .expect("official config")
            .text
    }

    fn text_config() -> crate::config::GlimmerTextConfig {
        let value = json!({
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 3,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
                "bos_token_id": 1,
                "eos_token_id": 2,
                "pad_token_id": 3,
                "sliding_window": 2,
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 1.0,
                "output_multiplier": 1.0,
                "final_logit_softcapping": 20.0
            }
        });
        GlimmerConfig::from_value(&value).expect("config").text
    }

    #[test]
    fn sliding_kv_bytes_use_ring_blocks_not_full_context() {
        let config = text_config();
        let elem_size = 4u64;
        let ring_bytes =
            planned_sliding_kv_bytes(&config, 4, 1, 2, elem_size, GlimmerKvQuant::None)
                .expect("ring");
        // Window 2 + chunk 2 - 1 = 3 round up to 4 tokens = 1 block per seq;
        // 2 sliding layers * K+V * 1 block * 4 tokens * 2 kv heads * 8 dim * 4 B.
        assert_eq!(ring_bytes, 2 * 2 * 4 * 2 * 8 * 4);
        let full_layers = 1u64;
        let full_context_blocks = 16u64;
        let full_equivalent_sliding_bytes = 2 * full_layers * full_context_blocks * 4 * 2 * 8 * 4;
        assert!(ring_bytes < full_equivalent_sliding_bytes);
        let overhead = planned_fixed_overhead(
            &config,
            KvLimits {
                max_context: 16,
                block_size: 4,
                max_sequences: 1,
                prefill_chunk_tokens: 2,
            },
            elem_size,
            GlimmerKvQuant::None,
        )
        .expect("overhead");
        assert!(overhead >= ring_bytes);
    }

    #[test]
    fn official_1m_quantized_kv_fits_24gb_memory_budget() {
        let config = official_text_config();
        assert_eq!(config.num_hidden_layers, 52);
        assert_eq!(config.num_key_value_heads, 2);
        assert_eq!(config.head_dim, 128);
        let max_context = 1_048_576usize;
        let block_size = 16usize;
        let elem_size = 2u64; // BF16 compute dtype
        let dense = planned_full_kv_bytes(
            &config,
            max_context,
            block_size,
            1,
            elem_size,
            GlimmerKvQuant::None,
        )
        .expect("dense full kv");
        let int8 = planned_full_kv_bytes(
            &config,
            max_context,
            block_size,
            1,
            elem_size,
            GlimmerKvQuant::Int8,
        )
        .expect("int8 full kv");
        let fp8 = planned_full_kv_bytes(
            &config,
            max_context,
            block_size,
            1,
            elem_size,
            GlimmerKvQuant::Fp8,
        )
        .expect("fp8 full kv");
        let w4 = planned_full_kv_bytes(
            &config,
            max_context,
            block_size,
            1,
            elem_size,
            GlimmerKvQuant::W4,
        )
        .expect("w4 full kv");
        // 13 full-attention layers, 2 KV heads, 128 dims:
        // BF16 rows 256 B -> 13 GiB; INT8/FP8 rows 136 B; W4 rows 72 B.
        assert_eq!(dense, 13_958_643_712);
        assert_eq!(dense, 13 * 1024 * 1024 * 1024);
        assert_eq!(int8, 7_415_529_472);
        assert_eq!(fp8, int8);
        assert_eq!(w4, 3_925_868_544);
        assert!(w4 < dense / 3);
        assert!(17 * dense == 32 * int8);
        assert!(int8 < dense);

        // Sliding rings for the official 1M geometry (2048 window + 512 chunk).
        let sliding_w4 =
            planned_sliding_kv_bytes(&config, 16, 1, 512, elem_size, GlimmerKvQuant::W4)
                .expect("sliding w4");
        let sliding_dense =
            planned_sliding_kv_bytes(&config, 16, 1, 512, elem_size, GlimmerKvQuant::None)
                .expect("sliding dense");
        assert_eq!(sliding_w4, 28_753_920);
        assert_eq!(sliding_dense, 102_236_160);
        assert!(sliding_w4 < sliding_dense / 3);

        // Planner geometry: full-attention KV per-token bytes must match the
        // quantized row storage exactly for F16/BF16 compute dtypes.
        let (heads, head_dim) =
            planner_kv_geometry(&config, GlimmerKvQuant::W4, elem_size).expect("planner geom");
        assert_eq!((heads, head_dim), (1, 72));
        let planner_layer_bytes = 2 * heads as u64 * head_dim as u64 * elem_size;
        assert_eq!(planner_layer_bytes, 2 * 2 * 72);
        let (heads, head_dim) =
            planner_kv_geometry(&config, GlimmerKvQuant::Int8, elem_size).expect("planner geom");
        assert_eq!((heads, head_dim), (1, 136));
        assert_eq!(2 * heads as u64 * head_dim as u64 * elem_size, 2 * 2 * 136);
        let (heads, head_dim) =
            planner_kv_geometry(&config, GlimmerKvQuant::None, elem_size).expect("planner geom");
        assert_eq!((heads, head_dim), (2, 128));

        // 24 GiB-class GPU budget: W4 weights + W4 full KV + rope cache +
        // sliding rings stay well below the 21.6 GiB usable 9/10 plan budget.
        let gib = 1024u64 * 1024 * 1024;
        let weight_bytes = crate::planning::planned_weight_bytes(
            &config,
            crate::weights::GlimmerWeightQuant::W4Group32,
            elem_size,
        )
        .expect("w4 weights");
        assert!(weight_bytes > 14 * gib && weight_bytes < 16 * gib);
        let fixed = planned_fixed_overhead(
            &config,
            KvLimits {
                max_context,
                block_size,
                max_sequences: 1,
                prefill_chunk_tokens: 512,
            },
            elem_size,
            GlimmerKvQuant::W4,
        )
        .expect("fixed overhead");
        // Includes 512 MiB rope cache, norms, and sliding rings.
        assert!(fixed >= 512 * 1024 * 1024);
        let usable_24gb = 24 * gib * 9 / 10;
        let total = weight_bytes + fixed + w4;
        assert!(total < usable_24gb, "total {total} >= usable {usable_24gb}");
        let dense_total = weight_bytes + fixed + dense;
        assert!(dense_total > 24 * gib);
    }

    #[test]
    fn planner_geometry_rounds_up_conservatively_for_f32_odd_rows() {
        let value = json!({
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "vocab_size": 64,
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 3,
                "num_attention_heads": 2,
                "num_key_value_heads": 1,
                "head_dim": 32,
                "bos_token_id": 1,
                "eos_token_id": 2,
                "pad_token_id": 3,
                "sliding_window": 2,
                "max_position_embeddings": 64,
                "rms_norm_eps": 1e-5,
                "post_norm_eps": 1e-8,
                "qk_scale_factor": 1.0,
                "output_multiplier": 1.0,
                "final_logit_softcapping": 20.0
            }
        });
        let config = GlimmerConfig::from_value(&value).expect("config").text;
        // row_bytes 34, elem_size 4 -> ceil(34 / 4) = 9 (36 planner bytes >= 34).
        let (heads, head_dim) =
            planner_kv_geometry(&config, GlimmerKvQuant::Int8, 4).expect("planner geom");
        assert_eq!((heads, head_dim), (1, 9));
        assert!(2 * heads as u64 * head_dim as u64 * 4 >= 2 * 34);
        // Quantized KV requires head_dim divisible by 32.
        let mut bad = config;
        bad.head_dim = 16;
        assert!(planner_kv_geometry(&bad, GlimmerKvQuant::W4, 2).is_err());
        assert!(planned_full_kv_bytes(&bad, 64, 4, 1, 2, GlimmerKvQuant::W4).is_err());
    }

    #[test]
    fn nvfp4_and_policy_matrix_estimates_are_exact() {
        let rows = 4096usize;
        let cols = 6656usize;
        let numel = rows as u64 * cols as u64;
        let nvfp4 = nvfp4_matrix_bytes(rows, cols).expect("nvfp4 bytes");
        assert_eq!(nvfp4, numel / 2 + rows as u64 * (cols as u64 / 16) + 4);
        assert_eq!(nvfp4, numel * 9 / 16 + 4);
        assert_eq!(
            nvfp4_matrix_bytes(2, 32).expect("small nvfp4"),
            2 * 16 + 2 * 2 + 4
        );
        assert!(nvfp4_matrix_bytes(4, 24).is_err());
        assert!(nvfp4_matrix_bytes(0, 32).is_err());

        let w8 = policy_matrix_bytes(4, 32, GlimmerWeightQuant::W8PerChannel, 2).expect("w8");
        assert_eq!(w8, 4 * 32 + 4 * 2);
        let w4 = policy_matrix_bytes(4, 32, GlimmerWeightQuant::W4Group32, 2).expect("w4");
        assert_eq!(w4, 4 * 16 + 4 * 2);
        let dense = policy_matrix_bytes(4, 32, GlimmerWeightQuant::Dense, 2).expect("dense");
        assert_eq!(dense, 4 * 32 * 4);
        assert!(policy_matrix_bytes(4, 24, GlimmerWeightQuant::W4Group32, 2).is_err());
    }

    #[test]
    fn planned_weights_detects_nvfp4_and_fp8_sources_with_policy() {
        let config = text_config();
        let elem_size = 2u64;
        let quant = GlimmerWeightQuant::W4Group32;
        let dense_baseline = planned_weight_bytes(&config, quant, elem_size).expect("baseline");
        let hidden = config.hidden_size;
        let intermediate = config.intermediate_size;
        let vocab = config.vocab_size;
        let q_dim = config.q_dim();
        let kv_dim = config.kv_dim();

        let mut overrides = BTreeMap::new();
        overrides.insert(
            "model.language_model.embed_tokens.weight".to_string(),
            LinearQuantFormat::Nvfp4ModelOpt,
        );
        overrides.insert(
            "model.language_model.layers.0.self_attn.q_proj.weight".to_string(),
            LinearQuantFormat::Nvfp4Ct,
        );
        overrides.insert(
            "model.language_model.layers.1.mlp.gate_proj.weight".to_string(),
            LinearQuantFormat::Nvfp4Ct,
        );
        overrides.insert(
            "model.language_model.layers.1.mlp.up_proj.weight".to_string(),
            LinearQuantFormat::Nvfp4ModelOpt,
        );
        overrides.insert(
            "model.language_model.layers.2.mlp.gate_proj.weight".to_string(),
            LinearQuantFormat::Nvfp4Ct,
        );
        overrides.insert(
            "model.language_model.layers.2.self_attn.k_proj.weight".to_string(),
            LinearQuantFormat::Fp8Block,
        );
        let planned = planned_weight_bytes_with(&config, quant, elem_size, |name| {
            Ok(overrides.get(name).copied())
        })
        .expect("planned");

        // Baseline W4 bytes for each converted matrix are replaced by NVFP4
        // bytes; FP8-block sources and mixed gate/up continue using the W4
        // policy (same bytes as the baseline).
        let mut expected = dense_baseline;
        expected -= policy_matrix_bytes(vocab, hidden, quant, elem_size).unwrap();
        expected += nvfp4_matrix_bytes(vocab, hidden).unwrap();
        expected -= policy_matrix_bytes(q_dim, hidden, quant, elem_size).unwrap();
        expected += nvfp4_matrix_bytes(q_dim, hidden).unwrap();
        expected -= policy_matrix_bytes(intermediate * 2, hidden, quant, elem_size).unwrap();
        expected += nvfp4_matrix_bytes(intermediate * 2, hidden).unwrap();
        expected -= policy_matrix_bytes(kv_dim, hidden, quant, elem_size).unwrap();
        expected += policy_matrix_bytes(kv_dim, hidden, quant, elem_size).unwrap();
        assert_eq!(planned, expected);

        // Pure NVFP4 planning on the official geometry is ~9/16 B/weight.
        let official = official_text_config();
        let all_nvfp4 = planned_weight_bytes_with(&official, GlimmerWeightQuant::Dense, 2, |_| {
            Ok(Some(LinearQuantFormat::Nvfp4Ct))
        })
        .expect("official nvfp4");
        let gib = 1024u64 * 1024 * 1024;
        assert!(all_nvfp4 > 14 * gib && all_nvfp4 < 18 * gib, "{all_nvfp4}");
    }

    #[test]
    fn fused_nvfp4_source_and_separate_projections_have_the_same_budget() {
        let config = text_config();
        let plan = |fused: bool| {
            planned_weight_bytes_with(&config, GlimmerWeightQuant::Dense, 2, |name| {
                let native = if fused {
                    name.ends_with(".mlp.gate_up_proj.weight")
                } else {
                    name.ends_with(".mlp.gate_proj.weight") || name.ends_with(".mlp.up_proj.weight")
                };
                Ok(native.then_some(LinearQuantFormat::Nvfp4Ct))
            })
            .unwrap()
        };
        assert_eq!(plan(true), plan(false));
    }

    #[test]
    fn prefill_workspace_is_charged_even_without_sliding_layers() {
        let mut config = text_config();
        let full = *config.layer_types.last().unwrap();
        config.layer_types.fill(full);
        let plan = |chunk| {
            planned_fixed_overhead(
                &config,
                KvLimits {
                    max_context: 16,
                    block_size: 4,
                    max_sequences: 1,
                    prefill_chunk_tokens: chunk,
                },
                2,
                GlimmerKvQuant::None,
            )
            .unwrap()
        };
        let row = 4 * config.hidden_size
            + 5 * config.q_dim()
            + 3 * config.kv_dim()
            + 3 * config.intermediate_size;
        assert_eq!(plan(5) - plan(1), 4 * row as u64 * 2);
        assert_eq!(plan(32), plan(16));
    }

    #[test]
    fn prepared_dense_storage_is_fp32_even_with_bf16_compute() {
        let text = text_config();
        assert_eq!(
            planned_weight_bytes(&text, GlimmerWeightQuant::Dense, 2).unwrap(),
            planned_weight_bytes(&text, GlimmerWeightQuant::Dense, 4).unwrap()
        );
    }
}
