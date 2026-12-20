// SPDX-License-Identifier: Apache-2.0

//! Muse-Glimmer DFlash2 integration: sidecar discovery, draft config
//! validation, load planning, and sliding-ring rollback snapshots.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use kestrel_backend::{Buffer, Context, Stream};
use kestrel_dflash2::{
    DraftConfig, DraftDenseQuant, DraftLoadOptions, DraftRuntime, DraftRuntimeError,
    estimate_state_bytes, estimate_weight_bytes, estimate_workspace_bytes,
};
use kestrel_engine::EngineError;
use kestrel_models::ModelError;
use kestrel_models::error::backend_error;
use kestrel_models::validate::compute_elem_size;
use kestrel_weights::WeightReader;

use crate::config::{GlimmerTextConfig, LayerType};
use crate::model::GlimmerModel;

/// Returns `<model_dir>/dflash2` when it contains both a DFlash2 draft
/// `config.json` and safetensors weights, for automatic sidecar discovery.
pub fn default_dflash2_sidecar_dir(model_dir: &Path) -> Option<PathBuf> {
    let candidate = model_dir.join("dflash2");
    let has_config = candidate.join("config.json").is_file();
    let has_weights = candidate.join("model.safetensors").is_file()
        || candidate.join("model.safetensors.index.json").is_file();
    (has_config && has_weights).then_some(candidate)
}

/// Resolves the effective DFlash2 sidecar directory from the engine config and
/// `<model_dir>/dflash2` auto-discovery. Explicit `disableDflash2` conflicts
/// with an explicit directory.
pub(crate) fn resolve_draft_dir(
    model_dir: &Path,
    explicit: Option<&Path>,
    disable: bool,
) -> Result<Option<PathBuf>, EngineError> {
    if disable && explicit.is_some() {
        return Err(EngineError::InvalidArgument(
            "disableDflash2 cannot be combined with dflash2ModelDir".to_string(),
        ));
    }
    if disable {
        return Ok(None);
    }
    if let Some(dir) = explicit {
        return Ok(Some(dir.to_path_buf()));
    }
    Ok(default_dflash2_sidecar_dir(model_dir))
}

/// Validated DFlash2 sidecar configuration used during planning and load.
#[derive(Debug, Clone)]
pub(crate) struct DraftPlan {
    pub(crate) dir: PathBuf,
    pub(crate) config: DraftConfig,
    pub(crate) tap_layers: Vec<usize>,
    pub(crate) load_options: DraftLoadOptions,
}

pub(crate) fn draft_error_to_model(error: DraftRuntimeError) -> ModelError {
    match error {
        DraftRuntimeError::Config(message) => ModelError::Config(message),
        DraftRuntimeError::Unsupported(message) => ModelError::Unsupported(message),
        DraftRuntimeError::Weights(message) => ModelError::Weights(message),
        DraftRuntimeError::Backend(message) => ModelError::Backend(message),
        DraftRuntimeError::InvalidInput(message) => ModelError::InvalidInput(message),
    }
}

pub(crate) fn map_runtime_error(error: DraftRuntimeError) -> EngineError {
    EngineError::Model(draft_error_to_model(error))
}

/// Loads and validates the DFlash2 sidecar config against the Glimmer target
/// geometry. Explicit `dflash2DenseQuant` wins; otherwise
/// `KESTREL_DFLASH2_DENSE_QUANT` is read once here at load time.
pub(crate) fn load_draft_plan(
    dir: &Path,
    target: &GlimmerTextConfig,
    dense_quant: Option<DraftDenseQuant>,
) -> Result<DraftPlan, EngineError> {
    let config = DraftConfig::from_dir(dir)
        .map_err(|error| map_runtime_error(DraftRuntimeError::from(error)))?;
    if config.conv_kernel_size != 2 {
        return Err(EngineError::Unsupported(format!(
            "dflash2 conv_kernel_size {} is not supported; expected 2",
            config.conv_kernel_size
        )));
    }
    if config.hidden_size != target.hidden_size {
        return Err(EngineError::Unsupported(format!(
            "dflash2 draft hidden_size {} does not match target hidden_size {}",
            config.hidden_size, target.hidden_size
        )));
    }
    if config.vocab_size != target.vocab_size {
        return Err(EngineError::Unsupported(format!(
            "dflash2 draft vocab_size {} does not match target vocab_size {}",
            config.vocab_size, target.vocab_size
        )));
    }
    let mut seen = BTreeSet::new();
    for &layer in &config.target_layer_ids {
        if layer >= target.num_hidden_layers {
            return Err(EngineError::Unsupported(format!(
                "dflash2 target layer {layer} is outside target num_hidden_layers {}",
                target.num_hidden_layers
            )));
        }
        if !seen.insert(layer) {
            return Err(EngineError::Unsupported(format!(
                "dflash2 target layer {layer} is duplicated"
            )));
        }
    }
    if config.target_layer_ids.is_empty() {
        return Err(EngineError::Unsupported(
            "dflash2 requires at least one target layer".to_string(),
        ));
    }
    let load_options = match dense_quant {
        Some(dense) => DraftLoadOptions::new(dense),
        None => DraftLoadOptions::from_env().map_err(map_runtime_error)?,
    };
    Ok(DraftPlan {
        dir: dir.to_path_buf(),
        tap_layers: config.target_layer_ids.clone(),
        config,
        load_options,
    })
}

/// Planned incremental device bytes for the DFlash2 draft runtime.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DraftPlanning {
    pub(crate) weight_bytes: u64,
    pub(crate) fixed_overhead_bytes: u64,
}

fn checked_add(left: u64, right: u64, what: &str) -> Result<u64, EngineError> {
    left.checked_add(right)
        .ok_or_else(|| EngineError::InvalidArgument(format!("{what} overflows u64")))
}

fn checked_mul(left: u64, right: u64, what: &str) -> Result<u64, EngineError> {
    left.checked_mul(right)
        .ok_or_else(|| EngineError::InvalidArgument(format!("{what} overflows u64")))
}

/// Estimates draft prepared weights plus fixed draft overhead (one active
/// ring-KV slot, draft forward workspace, target tap buffer, and verify logits
/// buffers) for the Glimmer execution planner and post-load reserve guard.
pub(crate) fn planned_draft_bytes(
    plan: &DraftPlan,
    compute_dtype: u32,
    max_context: usize,
    prefill_chunk_tokens: usize,
) -> Result<DraftPlanning, EngineError> {
    let elem_size = compute_elem_size(compute_dtype)?;
    let weight_bytes = estimate_weight_bytes(&plan.config, compute_dtype, plan.load_options)
        .map_err(map_runtime_error)?;
    let state_bytes =
        estimate_state_bytes(&plan.config, compute_dtype, 1).map_err(map_runtime_error)?;
    let workspace_bytes = estimate_workspace_bytes(&plan.config, compute_dtype, max_context)
        .map_err(map_runtime_error)?;

    let hidden = u64::try_from(plan.config.hidden_size)
        .map_err(|_| EngineError::InvalidArgument("dflash2 hidden_size exceeds u64".to_string()))?;
    let vocab = u64::try_from(plan.config.vocab_size)
        .map_err(|_| EngineError::InvalidArgument("dflash2 vocab_size exceeds u64".to_string()))?;
    let num_taps = u64::try_from(plan.config.num_taps())
        .map_err(|_| EngineError::InvalidArgument("dflash2 tap count exceeds u64".to_string()))?;
    let block = u64::try_from(plan.config.block_size)
        .map_err(|_| EngineError::InvalidArgument("dflash2 block_size exceeds u64".to_string()))?;
    let chunk = u64::try_from(prefill_chunk_tokens)
        .map_err(|_| EngineError::InvalidArgument("prefill chunk exceeds u64".to_string()))?;
    let tap_capacity = chunk.max(block);
    let tap_elems = checked_mul(
        checked_mul(num_taps, tap_capacity, "draft tap elements")?,
        hidden,
        "draft tap elements",
    )?;
    let tap_bytes = checked_mul(tap_elems, elem_size, "draft tap bytes")?;
    let verify_rows = checked_add(block, 1, "draft verify rows")?;
    let verify_elems = checked_mul(verify_rows, vocab, "draft verify logits elements")?;
    let verify_bytes = checked_mul(
        checked_mul(verify_elems, elem_size, "draft verify logits bytes")?,
        2,
        "draft verify logits buffers",
    )?;
    let mut fixed = checked_add(state_bytes, workspace_bytes, "draft fixed bytes")?;
    fixed = checked_add(fixed, tap_bytes, "draft fixed bytes")?;
    fixed = checked_add(fixed, verify_bytes, "draft fixed bytes")?;
    Ok(DraftPlanning {
        weight_bytes,
        fixed_overhead_bytes: fixed,
    })
}

/// Loads the generic DFlash2 draft runtime for a Glimmer engine (one active
/// slot, no cached draft prefix slots) and validates the `dflash2.ops`
/// extension availability fail-closed.
pub(crate) fn load_draft_runtime(
    ctx: &Context,
    stream: &Stream,
    plan: &DraftPlan,
    compute_dtype: u32,
    max_context: usize,
) -> Result<DraftRuntime, EngineError> {
    let reader = WeightReader::open(&plan.dir)?;
    DraftRuntime::load_with_options(
        ctx,
        stream,
        plan.config.clone(),
        &reader,
        compute_dtype,
        1,
        max_context,
        plan.load_options,
    )
    .map_err(map_runtime_error)
}

/// Per-layer K/V snapshot of sliding sequence-0 ring bytes for speculative
/// verify rollback.
pub(crate) struct SlidingRingSnapshot {
    layers: Vec<SlidingRingLayerSnapshot>,
    ring_bytes: u64,
}

struct SlidingRingLayerSnapshot {
    k: Buffer,
    v: Buffer,
}

impl GlimmerModel {
    /// Allocates reusable sequence-0 sliding-ring snapshot buffers. Returns
    /// `None` when the model has no sliding-attention layers.
    pub(crate) fn create_sliding_ring_snapshot(
        &self,
        ctx: &Context,
    ) -> Result<Option<SlidingRingSnapshot>, ModelError> {
        let Some(layout) = self.sliding else {
            return Ok(None);
        };
        let text = &self.config.text;
        if text.layer_types.len() != self.weights.layers.len() {
            return Err(ModelError::Backend(format!(
                "layer_types has {} entries but model has {} weight layers",
                text.layer_types.len(),
                self.weights.layers.len()
            )));
        }
        let row_bytes = self.kv_quant.row_bytes(text.head_dim, self.elem_size)?;
        let block_tokens = u64::try_from(layout.block_size)
            .map_err(|_| ModelError::Config("sliding block size exceeds u64".to_string()))?;
        let kv_heads = u64::try_from(text.num_key_value_heads)
            .map_err(|_| ModelError::Config("num_key_value_heads exceeds u64".to_string()))?;
        let block_bytes = block_tokens
            .checked_mul(kv_heads)
            .and_then(|count| count.checked_mul(row_bytes))
            .ok_or_else(|| ModelError::Config("sliding block bytes overflow".to_string()))?;
        let ring_blocks = u64::try_from(layout.ring_blocks)
            .map_err(|_| ModelError::Config("sliding ring blocks exceed u64".to_string()))?;
        let ring_bytes = ring_blocks
            .checked_mul(block_bytes)
            .ok_or_else(|| ModelError::Config("sliding ring bytes overflow".to_string()))?;
        if ring_bytes == 0 {
            return Err(ModelError::Config(
                "sliding ring snapshot bytes must be positive".to_string(),
            ));
        }
        let mut layers = Vec::new();
        for (layer_type, layer) in text.layer_types.iter().zip(&self.weights.layers) {
            if !matches!(layer_type, LayerType::SlidingAttention) {
                continue;
            }
            if layer.kv_cache.k_cache.len() < ring_bytes
                || layer.kv_cache.v_cache.len() < ring_bytes
            {
                return Err(ModelError::Backend(
                    "sliding KV ring cache is smaller than sequence-0 snapshot bytes".to_string(),
                ));
            }
            let k = ctx.alloc_buffer(ring_bytes).map_err(backend_error)?;
            let v = ctx.alloc_buffer(ring_bytes).map_err(backend_error)?;
            layers.push(SlidingRingLayerSnapshot { k, v });
        }
        if layers.is_empty() {
            return Ok(None);
        }
        Ok(Some(SlidingRingSnapshot { layers, ring_bytes }))
    }

    /// Copies each sliding-layer sequence-0 ring K/V region into the snapshot.
    /// Ordered on the same stream before the verify forward pass.
    pub(crate) fn snapshot_sliding_rings(
        &self,
        ctx: &Context,
        stream: &Stream,
        snapshot: &SlidingRingSnapshot,
    ) -> Result<(), ModelError> {
        self.copy_sliding_rings(ctx, stream, snapshot, true)
    }

    /// Restores the sequence-0 ring K/V regions from the snapshot for
    /// speculative rejection rollback.
    pub(crate) fn restore_sliding_rings(
        &self,
        ctx: &Context,
        stream: &Stream,
        snapshot: &SlidingRingSnapshot,
    ) -> Result<(), ModelError> {
        self.copy_sliding_rings(ctx, stream, snapshot, false)
    }

    fn copy_sliding_rings(
        &self,
        ctx: &Context,
        stream: &Stream,
        snapshot: &SlidingRingSnapshot,
        to_snapshot: bool,
    ) -> Result<(), ModelError> {
        let mut index = 0usize;
        for (layer_type, layer) in self
            .config
            .text
            .layer_types
            .iter()
            .zip(&self.weights.layers)
        {
            if !matches!(layer_type, LayerType::SlidingAttention) {
                continue;
            }
            let target = snapshot.layers.get(index).ok_or_else(|| {
                ModelError::Backend("sliding ring snapshot layer count mismatch".to_string())
            })?;
            index += 1;
            let (dst_k, dst_v, src_k, src_v) = if to_snapshot {
                (
                    &target.k,
                    &target.v,
                    &layer.kv_cache.k_cache,
                    &layer.kv_cache.v_cache,
                )
            } else {
                (
                    &layer.kv_cache.k_cache,
                    &layer.kv_cache.v_cache,
                    &target.k,
                    &target.v,
                )
            };
            ctx.copy_d2d(stream, dst_k, 0, src_k, 0, snapshot.ring_bytes)
                .map_err(backend_error)?;
            ctx.copy_d2d(stream, dst_v, 0, src_v, 0, snapshot.ring_bytes)
                .map_err(backend_error)?;
        }
        if index != snapshot.layers.len() {
            return Err(ModelError::Backend(
                "sliding ring snapshot layer count mismatch".to_string(),
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use kestrel_backend_abi::KESTREL_DTYPE_F32;
    use kestrel_dflash2::{DraftConfig, DraftDenseQuant, DraftLoadOptions};
    use kestrel_engine::EngineError;

    use super::{
        DraftPlan, default_dflash2_sidecar_dir, load_draft_plan, planned_draft_bytes,
        resolve_draft_dir,
    };
    use crate::config::GlimmerConfig;

    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    const OFFICIAL_CONFIG: &str = include_str!("../tests/fixtures/glimmer_official_config.json");

    fn temp_dir(label: &str) -> PathBuf {
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "kestrel-glimmer-{label}-{}-{id}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    fn official_draft_config() -> serde_json::Value {
        serde_json::json!({
            "hidden_size": 6656,
            "vocab_size": 202048,
            "num_hidden_layers": 1,
            "num_attention_heads": 52,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "intermediate_size": 64,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "sliding_window": 16,
            "block_size": 4,
            "is_causal": true,
            "use_gemma_norm": false,
            "is_neox_style": true,
            "rope_is_neox_style": true,
            "partial_rotary_factor": 1.0,
            "attention_bias": false,
            "hidden_act": "silu",
            "rope_scaling": {
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "rope_type": "default",
                "use_fope": false
            },
            "dflash_config": {
                "block_size": 4,
                "target_layer_ids": [0, 12],
                "num_target_layers": null,
                "mask_token_id": 7,
                "attention_mode": "gqa",
                "conv_kernel_size": 2,
                "conv_group_size": 16,
                "selector_rank": 8,
                "selector_top_k": 4,
                "output_multiplier": 1.0,
                "final_logit_softcapping": null,
                "projector_type": null,
                "attention_sink_bias": false,
                "attention_value_scale": null
            }
        })
    }

    #[test]
    fn auto_discovery_requires_config_and_weights() {
        assert!(default_dflash2_sidecar_dir(std::path::Path::new("missing")).is_none());
        let dir = temp_dir("sidecar");
        let sidecar = dir.join("dflash2");
        fs::create_dir_all(&sidecar).expect("create sidecar");
        fs::write(sidecar.join("config.json"), b"{}").expect("write config");
        assert!(default_dflash2_sidecar_dir(&dir).is_none());
        fs::write(sidecar.join("model.safetensors"), b"").expect("write weights");
        assert_eq!(default_dflash2_sidecar_dir(&dir), Some(sidecar.clone()));

        assert_eq!(resolve_draft_dir(&dir, None, true).expect("disabled"), None);
        assert!(resolve_draft_dir(&dir, Some(&sidecar), true).is_err());
        assert_eq!(
            resolve_draft_dir(&dir, Some(&sidecar), false).expect("explicit"),
            Some(sidecar)
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn load_draft_plan_validates_geometry_taps_and_malformed_config() {
        let target = GlimmerConfig::from_json_str(OFFICIAL_CONFIG)
            .expect("official target config")
            .text;
        let dir = temp_dir("plan");
        let mut value = official_draft_config();
        fs::write(dir.join("config.json"), value.to_string()).expect("write valid config");
        let plan = load_draft_plan(&dir, &target, Some(DraftDenseQuant::Native))
            .expect("valid draft plan");
        assert_eq!(plan.tap_layers, vec![0, 12]);
        assert_eq!(plan.config.hidden_size, target.hidden_size);
        assert_eq!(plan.load_options.dense, DraftDenseQuant::Native);

        value["dflash_config"]["target_layer_ids"] = serde_json::json!([52]);
        fs::write(dir.join("config.json"), value.to_string()).expect("write bad tap");
        let error = load_draft_plan(&dir, &target, Some(DraftDenseQuant::Native))
            .expect_err("out-of-range layer must fail");
        assert!(matches!(error, EngineError::Unsupported(_)));
        assert!(error.to_string().contains("outside target"), "{error}");

        let mut duplicate = official_draft_config();
        duplicate["dflash_config"]["target_layer_ids"] = serde_json::json!([1, 1]);
        fs::write(dir.join("config.json"), duplicate.to_string()).expect("write duplicate");
        let error = load_draft_plan(&dir, &target, Some(DraftDenseQuant::Native))
            .expect_err("duplicate layer must fail");
        assert!(matches!(error, EngineError::Unsupported(_)));

        let mut mismatch = official_draft_config();
        mismatch["hidden_size"] = serde_json::json!(128);
        mismatch["num_attention_heads"] = serde_json::json!(1);
        mismatch["num_key_value_heads"] = serde_json::json!(1);
        mismatch["head_dim"] = serde_json::json!(128);
        fs::write(dir.join("config.json"), mismatch.to_string()).expect("write mismatch");
        let error = load_draft_plan(&dir, &target, Some(DraftDenseQuant::Native))
            .expect_err("hidden mismatch must fail");
        assert!(matches!(error, EngineError::Unsupported(_)));
        assert!(error.to_string().contains("hidden_size"), "{error}");

        fs::write(dir.join("config.json"), b"not json").expect("write malformed");
        let error = load_draft_plan(&dir, &target, Some(DraftDenseQuant::Native))
            .expect_err("malformed config must fail");
        assert!(matches!(error, EngineError::Model(_)));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn planned_draft_bytes_accounts_weights_state_workspace_and_taps() {
        let config = DraftConfig {
            hidden_size: 32,
            vocab_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 8,
            intermediate_size: 64,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            sliding_window: 40,
            block_size: 8,
            target_layer_ids: vec![0, 1],
            mask_token_id: 7,
            conv_kernel_size: 2,
            conv_group_size: 16,
            selector_rank: 8,
            selector_top_k: 4,
            output_multiplier: 1.0,
        };
        let plan = DraftPlan {
            dir: PathBuf::from("unused"),
            tap_layers: vec![0, 1],
            config,
            load_options: DraftLoadOptions::new(DraftDenseQuant::W8),
        };
        let estimate =
            planned_draft_bytes(&plan, KESTREL_DTYPE_F32, 128, 32).expect("draft plan bytes");
        assert!(estimate.weight_bytes > 0);
        assert!(estimate.fixed_overhead_bytes > 0);
        let more_context = planned_draft_bytes(&plan, KESTREL_DTYPE_F32, 256, 32)
            .expect("larger context draft bytes");
        assert_eq!(more_context.weight_bytes, estimate.weight_bytes);
        assert!(more_context.fixed_overhead_bytes > estimate.fixed_overhead_bytes);
        let larger_chunk = planned_draft_bytes(&plan, KESTREL_DTYPE_F32, 128, 64)
            .expect("larger chunk draft bytes");
        assert!(larger_chunk.fixed_overhead_bytes > estimate.fixed_overhead_bytes);
    }
}
