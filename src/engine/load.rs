// SPDX-License-Identifier: Apache-2.0
//! Engine loading and execution-planner integration for Muse-Glimmer.

use std::path::Path;

use super::{GlimmerEngine, GlimmerEngineConfig, load_plan::LoadPlan};
use crate::config::GlimmerConfig;
use crate::dflash2;
use crate::engine::decode_graph::DecodeGraphRuntime;
use crate::model::{GlimmerLoadConfig, GlimmerModel, WeightSource};
use crate::prefix::{self, PrefixCache};
use kestrel_backend::Plugin;
use kestrel_engine::backend_error;
use kestrel_engine::types::{EngineError, SpecDecodeStats};
use kestrel_engine::vram::validate_post_load_vram;
use kestrel_kv::PagedKvPool;
use kestrel_plan::DeviceCandidate;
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
        Self::load_stages_with_placement(backends, model_dir, config, super::MlpPolicy::default())
    }

    pub fn load_stages_with_placement(
        backends: &[kestrel_engine::StageBackend],
        model_dir: &Path,
        config: GlimmerEngineConfig,
        mlp: super::MlpPolicy,
    ) -> Result<Self, EngineError> {
        let mut config = config;
        if config.dflash2_dense_quant.is_none()
            && std::env::var_os("KESTREL_DFLASH2_DENSE_QUANT").is_some()
        {
            let raw = std::env::var("KESTREL_DFLASH2_DENSE_QUANT").map_err(|_| {
                EngineError::InvalidArgument("KESTREL_DFLASH2_DENSE_QUANT must be UTF-8".into())
            })?;
            if !raw.trim().eq_ignore_ascii_case("auto") {
                config.dflash2_dense_quant = Some(
                    kestrel_dflash2::DraftDenseQuant::parse(&raw)
                        .map_err(EngineError::InvalidArgument)?,
                );
            }
        }
        Self::load_startup(
            backends,
            model_dir,
            config,
            mlp,
            super::startup::Startup::default(),
        )
    }

    pub(crate) fn load_startup(
        backends: &[kestrel_engine::StageBackend],
        model_dir: &Path,
        mut config: GlimmerEngineConfig,
        mut mlp: super::MlpPolicy,
        startup: super::startup::Startup,
    ) -> Result<Self, EngineError> {
        config.validate_limits()?;
        let prefix_cache_bytes = prefix::resolve_prefix_cache_bytes(config.prefix_cache_bytes)?;
        let backend = single_stage(backends)?;
        let model_config = GlimmerConfig::from_dir(model_dir)?;
        let reader = std::sync::Arc::new(WeightReader::open(model_dir)?);

        let (plugin, device) = open_backend(backend)?;
        startup.resolve(
            device.caps.vram_free_bytes,
            &mut config,
            &mut mlp,
            prefix_cache_bytes,
        );
        let LoadPlan {
            embedding_bytes,
            storage,
            plan,
            resident_mlp_layers,
            dense_quant,
            kv_quant,
            draft_plan,
        } = LoadPlan::resolve(
            &device,
            &mut config,
            &model_config,
            model_dir,
            &reader,
            (mlp, startup),
        )?;
        let stage = plan
            .stages
            .first()
            .ok_or_else(|| EngineError::Unsupported("execution plan has no stages".to_string()))?;
        let context = plugin
            .open_context(stage.device.device_index)
            .map_err(backend_error)?;
        let stream = context.create_stream().map_err(backend_error)?;
        let mut model = GlimmerModel::load_planned(
            &context,
            &stream,
            model_config.clone(),
            weight_source(
                &reader,
                resident_mlp_layers,
                model_config.text.num_hidden_layers,
                mlp.host_bytes - embedding_bytes,
            ),
            GlimmerLoadConfig {
                compute_dtype: stage.compute_dtype,
                max_context: plan.max_context,
                block_size: plan.block_size,
                num_kv_blocks: stage.num_kv_blocks,
                max_sequences: plan.max_sequences,
                prefill_chunk_tokens: config.prefill_chunk_tokens,
                kv_quant,
                quant: dense_quant,
            },
            (Some(embedding_bytes), startup.text_only),
        )?;
        let draft = match draft_plan.as_ref() {
            Some(draft_plan) => {
                let draft = dflash2::load_draft_runtime(
                    &context,
                    &stream,
                    draft_plan,
                    stage.compute_dtype,
                    plan.max_context,
                )?;
                model.enable_draft_support(
                    &context,
                    draft_plan.config.block_size,
                    &draft_plan.tap_layers,
                )?;
                Some(draft)
            }
            None => None,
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
        let mut engine = Self {
            storage,
            placement: None,
            lookup_tokens: 0,
            numbers: super::lookup::Numbers::default(),
            profile: super::profile::Mode::Off,
            request_number: 0,
            decode_graph: DecodeGraphRuntime::new(),
            plugin,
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

            draft_session: None,
            spec_stats: SpecDecodeStats::default(),
            decode_graph_suppressed: false,
        };
        if !mlp.force_stream && device.caps.vram_free_bytes > 0 {
            engine.enable_vision_swap(
                reader,
                backend.device_index,
                config.post_load_vram_reserve_bytes,
            )?;
        }
        Ok(engine)
    }
}

fn weight_source(
    reader: &std::sync::Arc<WeightReader>,
    resident_mlp_layers: usize,
    layers: usize,
    host_bytes: u64,
) -> WeightSource<'_> {
    if resident_mlp_layers < layers {
        WeightSource::StreamMlp {
            reader: std::sync::Arc::clone(reader),
            resident_layers: resident_mlp_layers,
            host_bytes,
        }
    } else {
        WeightSource::Resident(reader)
    }
}

fn open_backend(
    backend: &kestrel_engine::StageBackend,
) -> Result<(Plugin, DeviceCandidate), EngineError> {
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

    let device = DeviceCandidate {
        plugin_id: plugin.metadata().name.clone(),
        device_index: backend.device_index,
        caps,
    };
    Ok((plugin, device))
}

fn single_stage(
    backends: &[kestrel_engine::StageBackend],
) -> Result<&kestrel_engine::StageBackend, EngineError> {
    match backends {
        [] => Err(EngineError::InvalidArgument(
            "at least one stage backend is required".to_string(),
        )),
        [backend] => Ok(backend),
        _ => Err(EngineError::Unsupported(
            "multi-stage Muse-Glimmer is not supported".to_string(),
        )),
    }
}
