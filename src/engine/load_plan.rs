// SPDX-License-Identifier: Apache-2.0

use super::{
    MlpPolicy,
    startup::{EmbeddingPlacement, StorageReport},
};
use kestrel_dflash2::DraftDenseQuant;
use std::path::Path;

use crate::config::GlimmerConfig;
use crate::dflash2;
use crate::engine::GlimmerEngineConfig;
use crate::kv_layout::full_attention_layer_count;
use crate::kv_quant::GlimmerKvQuant;
use crate::planning::{
    KvLimits, planned_fixed_overhead, planned_vision_weights, planned_weights, planner_kv_geometry,
};
use crate::weights::GlimmerWeightQuant;
use kestrel_engine::{types::EngineError, validate_stage_plan};
use kestrel_models::validate::compute_elem_size;
use kestrel_plan::{
    DeviceCandidate, ExecutionPlan, PlanModel, PlanRequest, plan_execution_with_fixed_overhead,
    select_compute_dtype,
};
use kestrel_weights::WeightReader;

pub(super) struct LoadPlan {
    pub(super) embedding_bytes: u64,
    pub(super) storage: StorageReport,
    pub(super) plan: ExecutionPlan,
    pub(super) resident_mlp_layers: usize,
    pub(super) dense_quant: GlimmerWeightQuant,
    pub(super) kv_quant: GlimmerKvQuant,
    pub(super) draft_plan: Option<dflash2::DraftPlan>,
}

impl LoadPlan {
    pub(super) fn resolve(
        device: &DeviceCandidate,
        config: &mut GlimmerEngineConfig,
        model_config: &GlimmerConfig,
        model_dir: &Path,
        reader: &WeightReader,
        (mlp, startup): (MlpPolicy, super::startup::Startup),
    ) -> Result<Self, EngineError> {
        let dense_quant = match config.dense_quant {
            Some(quant) => quant,
            None => GlimmerWeightQuant::from_env()?.unwrap_or_default(),
        };
        let kv_quant = match config.kv_quant {
            Some(quant) => quant,
            None => GlimmerKvQuant::from_env()?.unwrap_or_default(),
        };
        let compute_dtype = select_compute_dtype(device, config.compute_dtype)?;
        let elem_size = compute_elem_size(compute_dtype)?;
        let draft_dir = dflash2::resolve_draft_dir(
            model_dir,
            config.dflash2_model_dir.as_deref(),
            config.disable_dflash2,
        )?;
        let mut draft_plan = match draft_dir {
            Some(dir) => Some(dflash2::load_draft_plan(
                &dir,
                &model_config.text,
                config.dflash2_dense_quant,
            )?),
            None => None,
        };

        let storage = Storage {
            vision_bytes: if startup.text_only {
                0
            } else {
                planned_vision_weights(model_config, reader)?
            },
            text_only: startup.text_only,
            device,
            compute_dtype,
            dense_quant,
            kv_quant,
        };

        let (
            Budget {
                weight_bytes,
                fixed,
                mlp_bytes,
            },
            embedding_bytes,
            storage,
        ) = loop {
            let result = storage.select(
                config,
                model_config,
                reader,
                draft_plan.as_mut(),
                (mlp, startup.embedding),
            )?;
            let chunk = startup.text_chunk(
                config.prefill_chunk_tokens,
                result.2.text_bytes,
                result.2.free,
            );
            if chunk == config.prefill_chunk_tokens {
                break result;
            }
            config.prefill_chunk_tokens = chunk;
        };
        // The generic planner derives KV bytes from num_kv_heads/head_dim and
        // the compute dtype, so hand it an equivalent geometry for quantized
        // KV rows.
        let (planner_kv_heads, planner_head_dim) =
            planner_kv_geometry(&model_config.text, kv_quant, elem_size)?;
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
            kv_blocks_per_stage: config.kv_blocks_override,
            kv_cache_resident: true,
        };
        let (plan, resident_mlp_layers) = fit_weights(
            std::slice::from_ref(device),
            plan_request,
            fixed,
            &mlp_bytes,
            mlp.force_stream,
        )?;
        // With a text-only checkpoint path we can measure placement from the
        // fixed device footprint, then promote directly from packed host copies.
        let resident_mlp_layers = if startup.text_only
            && embedding_bytes > 0
            && !mlp.force_stream
            && mlp_bytes
                .iter()
                .try_fold(embedding_bytes, |n, b| n.checked_add(*b))
                .is_some_and(|n| n <= mlp.host_bytes)
        {
            0
        } else {
            resident_mlp_layers
        };
        validate_stage_plan(&plan, 1, model_config.text.num_hidden_layers)?;
        check_device(&plan, device)?;
        Ok(Self {
            embedding_bytes,
            storage,
            plan,
            resident_mlp_layers,
            dense_quant,
            kv_quant,
            draft_plan,
        })
    }
}

fn check_device(plan: &ExecutionPlan, device: &DeviceCandidate) -> Result<(), EngineError> {
    let stage = plan
        .stages
        .first()
        .ok_or_else(|| EngineError::Unsupported("execution plan has no stages".to_string()))?;
    if stage.device.plugin_id != device.plugin_id
        || stage.device.device_index != device.device_index
    {
        return Err(EngineError::Unsupported(format!(
            "execution plan stage 0 device {}/{} does not match backend {}/{}",
            stage.device.plugin_id,
            stage.device.device_index,
            device.plugin_id,
            device.device_index
        )));
    }

    Ok(())
}

struct Storage<'a> {
    vision_bytes: u64,
    text_only: bool,
    device: &'a DeviceCandidate,
    compute_dtype: u32,
    dense_quant: GlimmerWeightQuant,
    kv_quant: GlimmerKvQuant,
}
struct Budget {
    weight_bytes: u64,
    fixed: u64,
    mlp_bytes: Vec<u64>,
}

fn choose_storage(
    free: u64,
    ram: u64,
    placement: EmbeddingPlacement,
    table: u64,
    candidates: &[(DraftDenseQuant, u64)],
) -> Result<(DraftDenseQuant, bool), EngineError> {
    let can_stage = table > 0 && ram >= table && placement != EmbeddingPlacement::Device;
    if placement == EmbeddingPlacement::Host && !can_stage {
        return Err(EngineError::InvalidArgument(format!(
            "embeddingPlacement=host requires a supported NVFP4 table and sufficient RAM (table {table}, available {ram})"
        )));
    }
    // Prefer higher precision when the full text path fits. If no candidate fits,
    // minimize bytes before fitting the streamed suffix. Zero means unreported.
    let mut best = None;
    for &(mode, bytes) in candidates {
        let host =
            can_stage && (placement == EmbeddingPlacement::Host || (free > 0 && bytes > free));
        let cost = if host {
            bytes.saturating_sub(table)
        } else {
            bytes
        };
        if free == 0 || cost <= free {
            return Ok((mode, host));
        }
        if best.is_none_or(|(lowest, _)| cost < lowest) {
            best = Some((cost, (mode, host)));
        }
    }
    best.map(|(_, choice)| choice)
        .ok_or_else(|| EngineError::InvalidArgument("missing storage candidates".into()))
}

impl Storage<'_> {
    fn select(
        &self,
        config: &GlimmerEngineConfig,
        model: &GlimmerConfig,
        reader: &WeightReader,
        mut draft: Option<&mut dflash2::DraftPlan>,
        (mlp, placement): (MlpPolicy, EmbeddingPlacement),
    ) -> Result<(Budget, u64, StorageReport), EngineError> {
        let text = &model.text;
        let packed = match draft.as_ref() {
            Some(d) => {
                d.config.vocab_size > 2
                    && WeightReader::open(&d.dir)?.has_tensor("fc.weight_scale_2")
            }
            None => false,
        };
        let table = if (draft.is_none() || packed)
            && crate::weights::detect_source(reader, "model.language_model.embed_tokens.weight")?
                .is_some_and(|keys| keys.is_nvfp4())
        {
            crate::planning::nvfp4_matrix_bytes(text.vocab_size, text.hidden_size)?
        } else {
            0
        };
        let auto_draft = packed && config.dflash2_dense_quant.is_none();
        let modes = if auto_draft {
            let mut modes = vec![DraftDenseQuant::Native, DraftDenseQuant::W8];
            if draft.as_ref().is_some_and(|d| {
                d.config.selector_rank.is_multiple_of(32) && text.hidden_size.is_multiple_of(32)
            }) {
                modes.push(DraftDenseQuant::W4);
            }
            modes
        } else {
            vec![config.dflash2_dense_quant.unwrap_or_default()]
        };
        let vision = self.vision_bytes;
        let context = config
            .kv_blocks_override
            .unwrap_or(0)
            .div_ceil(config.max_sequences)
            .checked_mul(config.block_size)
            .ok_or_else(|| EngineError::InvalidArgument("KV capacity overflow".into()))?
            .max(config.max_context);
        let kv = crate::planning::planned_full_kv_bytes(
            text,
            context,
            config.block_size,
            config.max_sequences,
            compute_elem_size(self.compute_dtype)?,
            self.kv_quant,
        )?;
        let mut budget = self.budget(config, model, reader)?;
        let mut candidates = Vec::new();
        let mut costs = Vec::new();
        for mode in modes {
            if let Some(plan) = draft.as_mut() {
                plan.load_options.dense = mode;
            }
            let mut weights = budget.weight_bytes;
            let mut fixed = budget.fixed;
            if let Some(plan) = draft.as_deref() {
                let cost = dflash2::planned_draft_bytes(
                    plan,
                    self.compute_dtype,
                    config.max_context,
                    config.prefill_chunk_tokens,
                )?;
                weights = weights
                    .checked_add(cost.weight_bytes)
                    .ok_or_else(|| EngineError::InvalidArgument("draft weight overflow".into()))?;
                fixed = fixed
                    .checked_add(cost.fixed_overhead_bytes)
                    .ok_or_else(|| {
                        EngineError::InvalidArgument("draft workspace overflow".into())
                    })?;
            }
            costs.push((mode, weights, fixed));
            let bytes = weights
                .checked_sub(vision)
                .and_then(|n| n.checked_add(fixed))
                .and_then(|n| n.checked_add(kv))
                .ok_or_else(|| EngineError::InvalidArgument("text placement overflows".into()))?;
            candidates.push((mode, bytes));
        }
        let device = self.device;
        let free = device.caps.vram_free_bytes;
        let (mode, host) = choose_storage(free, mlp.host_bytes, placement, table, &candidates)?;
        if let Some(plan) = draft.as_mut() {
            plan.load_options.dense = mode;
        }
        let embedding_bytes = if host { table } else { 0 };
        let (_, weights, fixed) = costs
            .into_iter()
            .find(|(candidate, _, _)| *candidate == mode)
            .ok_or_else(|| EngineError::InvalidArgument("missing draft cost".into()))?;
        budget.weight_bytes = weights;
        budget.fixed = fixed;
        budget.weight_bytes = budget
            .weight_bytes
            .checked_sub(embedding_bytes)
            .ok_or_else(|| EngineError::InvalidArgument("invalid embedding budget".into()))?;
        let report = StorageReport {
            elastic_kv: self.text_only && config.kv_blocks_override.is_none(),
            text_only: self.text_only,
            free,
            total: device.caps.vram_total_bytes,
            reserve: config.post_load_vram_reserve_bytes,
            cache: mlp.host_bytes,
            embedding: placement,
            auto_draft,
            text_bytes: budget.weight_bytes - vision + budget.fixed + kv,
        };
        Ok((budget, embedding_bytes, report))
    }

    fn budget(
        &self,
        config: &GlimmerEngineConfig,
        model_config: &GlimmerConfig,
        reader: &WeightReader,
    ) -> Result<Budget, EngineError> {
        let Self {
            compute_dtype,
            dense_quant,
            kv_quant,
            ..
        } = *self;
        let elem_size = compute_elem_size(compute_dtype)?;
        let crate::planning::WeightBudget {
            total: mut weight_bytes,
            mlp_bytes,
        } = planned_weights(&model_config.text, reader, dense_quant, elem_size)?;
        weight_bytes = weight_bytes.checked_add(self.vision_bytes).ok_or_else(|| {
            EngineError::InvalidArgument("Muse-Glimmer planned weight bytes overflow".to_string())
        })?;

        let fixed_overhead = planned_fixed_overhead(
            &model_config.text,
            KvLimits {
                max_context: config.max_context,
                block_size: config.block_size,
                max_sequences: config.max_sequences,
                prefill_chunk_tokens: config.prefill_chunk_tokens,
            },
            elem_size,
            kv_quant,
        )?;
        let fixed = fixed_overhead
            .checked_add(config.post_load_vram_reserve_bytes)
            .ok_or_else(|| EngineError::InvalidArgument("VRAM reserve overflow".into()))?;

        Ok(Budget {
            weight_bytes,
            fixed,
            mlp_bytes,
        })
    }
}

fn fit_weights(
    devices: &[DeviceCandidate],
    mut request: PlanRequest,
    fixed: u64,
    mlp_bytes: &[u64],
    force: bool,
) -> Result<(kestrel_plan::ExecutionPlan, usize), EngineError> {
    let needed = request
        .max_context
        .div_ceil(request.block_size)
        .checked_mul(request.max_sequences)
        .ok_or_else(|| EngineError::InvalidArgument("KV block count overflow".into()))?;

    let blocks = request.kv_blocks_per_stage.unwrap_or(needed).max(needed);
    // v1.0.0 skips capacity checks when given an explicit block count.
    // Ask for measured capacity first, then restrict allocation to this request.
    let reported = devices
        .iter()
        .all(|d| d.caps.vram_total_bytes > 0 || d.caps.vram_free_bytes > 0);
    request.kv_blocks_per_stage = (!reported).then_some(blocks);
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
    // Stream the shortest suffix that fits. One streamed MLP must still
    // fit beside all resident layers. Its peak size may vary by format.
    let mut peak = 0;
    for (index, &bytes) in mlp_bytes.iter().enumerate().rev() {
        if !force {
            match fit(&request) {
                Ok(plan) => return Ok((plan, index + 1)),
                Err(kestrel_plan::PlanError::InsufficientMemory(_)) => {}
                Err(error) => return Err(error.into()),
            }
        }
        let savings = bytes.min(peak);
        peak = peak.max(bytes);
        request.model.weight_bytes = request
            .model
            .weight_bytes
            .checked_sub(savings)
            .ok_or_else(|| EngineError::InvalidArgument("invalid MLP weight estimate".into()))?;
    }
    Ok((fit(&request)?, 0))
}

#[cfg(test)]
mod tests;
