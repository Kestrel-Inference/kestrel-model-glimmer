// SPDX-License-Identifier: Apache-2.0
//! Engine loading and execution-planner integration for Muse-Glimmer.

use std::path::Path;

use crate::config::GlimmerConfig;
use crate::dflash2;
use crate::engine::GlimmerEngine;
use crate::engine::GlimmerEngineConfig;
use crate::engine::decode_graph::DecodeGraphRuntime;
use crate::kv_layout::full_attention_layer_count;
use crate::kv_quant::GlimmerKvQuant;
use crate::model::GlimmerModel;
use crate::planning::{
    planned_fixed_overhead, planned_vision_weights, planned_weights, planner_kv_geometry,
};
use crate::prefix::{self, PrefixCache};
use crate::weights::GlimmerWeightQuant;
use kestrel_backend::Plugin;
use kestrel_engine::types::{EngineError, SpecDecodeStats};
use kestrel_engine::vram::validate_post_load_vram;
use kestrel_engine::{backend_error, validate_stage_plan};
use kestrel_kv::PagedKvPool;
use kestrel_models::validate::compute_elem_size;
use kestrel_plan::{
    DeviceCandidate, PlanModel, PlanRequest, plan_execution_with_fixed_overhead,
    select_compute_dtype,
};
use kestrel_weights::WeightReader;

impl GlimmerEngine {
    pub fn load(
        plugin_path: &Path,
        model_dir: &Path,
        config: GlimmerEngineConfig,
    ) -> Result<Self, EngineError> {
        let backend = kestrel_engine::StageBackend {
            plugin_path: plugin_path.to_path_buf(),
            device_index: 0,
        };
        Self::load_stages(&[backend], model_dir, config)
    }

    pub fn load_stages(
        backends: &[kestrel_engine::StageBackend],
        model_dir: &Path,
        config: GlimmerEngineConfig,
    ) -> Result<Self, EngineError> {
        Self::load_stages_with_streaming(backends, model_dir, config, false)
    }

    pub fn load_stages_with_streaming(
        backends: &[kestrel_engine::StageBackend],
        model_dir: &Path,
        config: GlimmerEngineConfig,
        force_stream: bool,
    ) -> Result<Self, EngineError> {
        config.validate_limits()?;
        let prefix_cache_bytes = prefix::resolve_prefix_cache_bytes(config.prefix_cache_bytes)?;
        let backend = match backends {
            [] => {
                return Err(EngineError::InvalidArgument(
                    "at least one stage backend is required".to_string(),
                ));
            }
            [backend] => backend,
            _ => {
                return Err(EngineError::Unsupported(
                    "multi-stage Muse-Glimmer is not supported".to_string(),
                ));
            }
        };
        let model_config = GlimmerConfig::from_dir(model_dir)?;
        let reader = std::sync::Arc::new(WeightReader::open(model_dir)?);
        let plugin = Plugin::load(&backend.plugin_path).map_err(backend_error)?;
        let device_count = plugin.device_count();
        if device_count == 0 {
            return Err(EngineError::Unsupported(
                "stage 0 backend plugin exposes no devices".to_string(),
            ));
        }
        if backend.device_index >= device_count {
            return Err(EngineError::InvalidArgument(format!(
                "stage 0 device_index {} is out of range for device count {device_count}",
                backend.device_index
            )));
        }
        let caps = plugin
            .device_caps(backend.device_index)
            .map_err(backend_error)?;
        let plugin_name = plugin.metadata().name.clone();
        let candidates = [DeviceCandidate {
            plugin_id: plugin_name.clone(),
            device_index: backend.device_index,
            caps,
        }];
        let dense_quant = match config.dense_quant {
            Some(quant) => quant,
            None => GlimmerWeightQuant::from_env()?.unwrap_or_default(),
        };
        let kv_quant = match config.kv_quant {
            Some(quant) => quant,
            None => GlimmerKvQuant::from_env()?.unwrap_or_default(),
        };
        let compute_dtype = select_compute_dtype(&candidates[0], config.compute_dtype)?;
        let elem_size = compute_elem_size(compute_dtype)?;
        let draft_dir = dflash2::resolve_draft_dir(
            model_dir,
            config.dflash2_model_dir.as_deref(),
            config.disable_dflash2,
        )?;
        let draft_plan = match draft_dir {
            Some(dir) => Some(dflash2::load_draft_plan(
                &dir,
                &model_config.text,
                config.dflash2_dense_quant,
            )?),
            None => None,
        };
        let (mut weight_bytes, mlp_savings) =
            planned_weights(&model_config.text, &reader, dense_quant, elem_size)?;
        weight_bytes = weight_bytes
            .checked_add(planned_vision_weights(
                &model_config,
                &reader,
                compute_dtype,
            )?)
            .ok_or_else(|| {
                EngineError::InvalidArgument(
                    "Muse-Glimmer planned weight bytes overflow".to_string(),
                )
            })?;
        let mut fixed_overhead = planned_fixed_overhead(
            &model_config.text,
            config.max_context,
            config.block_size,
            config.max_sequences,
            config.prefill_chunk_tokens,
            elem_size,
            kv_quant,
        )?;
        if let Some(draft_plan) = draft_plan.as_ref() {
            let draft_bytes = dflash2::planned_draft_bytes(
                draft_plan,
                compute_dtype,
                config.max_context,
                config.prefill_chunk_tokens,
            )?;
            weight_bytes = weight_bytes
                .checked_add(draft_bytes.weight_bytes)
                .ok_or_else(|| {
                    EngineError::InvalidArgument(
                        "Muse-Glimmer planned weight bytes overflow".to_string(),
                    )
                })?;
            fixed_overhead = fixed_overhead
                .checked_add(draft_bytes.fixed_overhead_bytes)
                .ok_or_else(|| {
                    EngineError::InvalidArgument(
                        "Muse-Glimmer planned fixed overhead overflows".to_string(),
                    )
                })?;
        }
        // The generic planner derives KV bytes from num_kv_heads/head_dim and
        // the compute dtype, so hand it an equivalent geometry for quantized
        // KV rows.
        let (planner_kv_heads, planner_head_dim) =
            planner_kv_geometry(&model_config.text, kv_quant, elem_size)?;
        let required_kv_blocks = config
            .max_context
            .div_ceil(config.block_size)
            .checked_mul(config.max_sequences)
            .ok_or_else(|| {
                EngineError::InvalidArgument(
                    "Muse-Glimmer KV block requirement overflows".to_string(),
                )
            })?;
        let vram_reported =
            candidates[0].caps.vram_free_bytes > 0 || candidates[0].caps.vram_total_bytes > 0;
        let kv_blocks_per_stage = match config.kv_blocks_override {
            Some(blocks) => Some(blocks.max(required_kv_blocks)),
            None if vram_reported => None,
            None => Some(required_kv_blocks),
        };
        // Sliding layers use fixed per-sequence rings charged as fixed overhead;
        // only full-attention layers consume the planner's full-context KV
        // block capacity. A config with zero full layers still needs at least
        // one planner KV layer, so charge one layer conservatively.
        let full_kv_layers = full_attention_layer_count(&model_config.text).max(1);
        let plan_request = PlanRequest {
            model: PlanModel {
                num_layers: model_config.text.num_hidden_layers,
                num_kv_layers: full_kv_layers,
                num_kv_heads: planner_kv_heads,
                head_dim: planner_head_dim,
                weight_bytes,
            },
            pipeline_stages: 1,
            block_size: config.block_size,
            max_context: config.max_context,
            max_sequences: config.max_sequences,
            preferred_dtype: config.compute_dtype,
            kv_blocks_per_stage,
            kv_cache_resident: true,
        };
        let fixed = fixed_overhead
            .checked_add(config.post_load_vram_reserve_bytes)
            .ok_or_else(|| EngineError::InvalidArgument("VRAM reserve overflow".into()))?;
        let (plan, stream_mlp) =
            fit_weights(&candidates, plan_request, fixed, mlp_savings, force_stream)?;
        validate_stage_plan(&plan, 1, model_config.text.num_hidden_layers)?;
        let stage = plan
            .stages
            .first()
            .ok_or_else(|| EngineError::Unsupported("execution plan has no stages".to_string()))?;
        if stage.device.plugin_id != plugin_name
            || stage.device.device_index != backend.device_index
        {
            return Err(EngineError::Unsupported(format!(
                "execution plan stage 0 device {}/{} does not match backend {}/{}",
                stage.device.plugin_id,
                stage.device.device_index,
                plugin_name,
                backend.device_index
            )));
        }
        let context = plugin
            .open_context(stage.device.device_index)
            .map_err(backend_error)?;
        let stream = context.create_stream().map_err(backend_error)?;
        let mut model = GlimmerModel::load_planned(
            &context,
            &stream,
            model_config.clone(),
            &reader,
            crate::model::ModelLoad {
                compute_dtype: stage.compute_dtype,
                max_context: plan.max_context,
                block_size: plan.block_size,
                num_kv_blocks: stage.num_kv_blocks,
                max_sequences: plan.max_sequences,
                prefill_chunk_tokens: config.prefill_chunk_tokens,
                kv_quant,
                quant: dense_quant,
                stream_from: stream_mlp.then(|| std::sync::Arc::clone(&reader)),
            },
        )?;
        let (draft, ring_snapshot) = match draft_plan.as_ref() {
            Some(draft_plan) => {
                let draft = dflash2::load_draft_runtime(
                    &context,
                    &stream,
                    draft_plan,
                    stage.compute_dtype,
                    plan.max_context,
                )?;
                if draft.config().block_size != draft_plan.config.block_size
                    || draft.config().target_layer_ids != draft_plan.tap_layers
                {
                    return Err(EngineError::Backend(
                        "dflash2 draft runtime config does not match planned sidecar".to_string(),
                    ));
                }
                model.enable_draft_support(
                    &context,
                    draft_plan.config.block_size,
                    &draft_plan.tap_layers,
                )?;
                let snapshot = model.create_sliding_ring_snapshot(&context)?;
                (Some(draft), snapshot)
            }
            None => (None, None),
        };
        validate_post_load_vram(
            &plugin,
            backend.device_index,
            config.post_load_vram_reserve_bytes,
            "glimmer",
        )?;
        let pool = PagedKvPool::new(stage.num_kv_blocks, plan.block_size, false);
        let vocab_size = model_config.text.vocab_size;
        let max_blocks_per_seq = plan.max_context.div_ceil(plan.block_size).max(1);
        let prefix_cache = (prefix_cache_bytes > 0).then(|| PrefixCache::new(prefix_cache_bytes));
        Ok(Self {
            decode_graph: DecodeGraphRuntime::new(),
            _plugin: plugin,
            context,
            stream,
            model,
            pool,
            plan,
            config: model_config,
            vocab_size,
            prefill_chunk_tokens: config.prefill_chunk_tokens,
            max_blocks_per_seq,
            prefix_cache,
            draft,
            ring_snapshot,
            spec_stats: SpecDecodeStats::default(),
            decode_graph_suppressed: false,
        })
    }
}

fn fit_weights(
    devices: &[DeviceCandidate],
    mut request: PlanRequest,
    fixed: u64,
    savings: u64,
    force: bool,
) -> Result<(kestrel_plan::ExecutionPlan, bool), EngineError> {
    let needed = request
        .max_context
        .div_ceil(request.block_size)
        .checked_mul(request.max_sequences)
        .ok_or_else(|| EngineError::InvalidArgument("KV block count overflow".into()))?;
    let blocks = request.kv_blocks_per_stage.unwrap_or(needed);
    if devices
        .iter()
        .all(|d| d.caps.vram_total_bytes > 0 || d.caps.vram_free_bytes > 0)
    {
        request.kv_blocks_per_stage = None;
    }
    let fit = |req: &PlanRequest| {
        let mut plan = plan_execution_with_fixed_overhead(devices, req, fixed)?;
        for stage in &mut plan.stages {
            if stage.num_kv_blocks < blocks {
                return Err(kestrel_plan::PlanError::InsufficientMemory(
                    "requested KV blocks exceed capacity".into(),
                ));
            }
            stage.num_kv_blocks = blocks;
        }
        Ok(plan)
    };
    if !force {
        match fit(&request) {
            Ok(plan) => return Ok((plan, false)),
            Err(kestrel_plan::PlanError::InsufficientMemory(_)) if savings > 0 => {}
            Err(error) => return Err(error.into()),
        }
    }
    request.model.weight_bytes = request
        .model
        .weight_bytes
        .checked_sub(savings)
        .ok_or_else(|| EngineError::InvalidArgument("invalid MLP weight estimate".into()))?;
    Ok((fit(&request)?, true))
}
