// SPDX-License-Identifier: Apache-2.0
//! Muse-Glimmer text engine: single-stage loading, per-layer KV pools, and a
//! deterministic prefill/decode generation loop (sequential request batching).
mod decode_graph;
mod load;
mod load_plan;
mod lookup;
mod placement;
mod prefill;
pub(crate) mod profile;
mod spec;
pub(crate) mod startup;
mod support;
#[cfg(test)]
mod tests;
use crate::config::GlimmerConfig;

pub use crate::dflash2::default_dflash2_sidecar_dir;
use crate::engine::decode_graph::DecodeGraphRuntime;
use crate::kv_quant::GlimmerKvQuant;
use crate::media::{self, MediaProjection};
use crate::model::{GlimmerForwardInput, GlimmerForwardOutput, GlimmerMediaScatter, GlimmerModel};
use crate::prefix::{self, PrefixCache, PrefixCacheStats};
use crate::weights::GlimmerWeightQuant;
use kestrel_backend::{Context, Plugin, Stream};
use kestrel_dflash2::{DraftDenseQuant, DraftRuntime};
use kestrel_engine::batch::{checked_u32, checked_u64, kv_error, prompt_to_i32, validate_requests};
use kestrel_engine::sampling::SampleScratch;
use kestrel_engine::types::{
    EngineError, FinishReason, GenerateOutput, GenerateRequest, SamplingParams, SpecDecodeStats,
};
use kestrel_engine::validate_runtime_limits;
use kestrel_kv::PagedKvPool;
use kestrel_plan::ExecutionPlan;
use std::ops::ControlFlow;
use std::path::PathBuf;
use support::{TokenStream, build_block_table_into, validate_sampling};
/// Default maximum number of prompt tokens per prefill forward pass.
pub const DEFAULT_PREFILL_CHUNK_TOKENS: usize = 512;

/// Placement constraints for nonresident MLP weights.
#[derive(Clone, Copy, Debug, Default)]
pub struct MlpPolicy {
    pub force_stream: bool,
    pub host_bytes: u64,
}

/// Engine configuration for the Muse-Glimmer model package.
#[derive(Debug, Clone, PartialEq)]
pub struct GlimmerEngineConfig {
    pub max_context: usize,
    pub max_sequences: usize,
    pub block_size: usize,
    pub compute_dtype: Option<u32>,
    pub kv_blocks_override: Option<usize>,
    /// Maximum prompt tokens per prefill forward pass. Must be positive; the
    /// sliding-window KV ring is sized for `sliding_window + this - 1` tokens.
    pub prefill_chunk_tokens: usize,
    /// Minimum free device VRAM required after loading (`0` disables the guard).
    pub post_load_vram_reserve_bytes: u64,
    /// Explicit matrix storage policy; `None` reads `KESTREL_DENSE_QUANT`
    /// during load and defaults to dense storage.
    pub dense_quant: Option<GlimmerWeightQuant>,
    /// Explicit KV-cache storage policy (`none|int8|fp8|w4`); `None` reads
    /// `KESTREL_KV_QUANT` during load and defaults to dense compute-dtype KV.
    pub kv_quant: Option<GlimmerKvQuant>,
    /// Host prefix-cache byte budget (`None` reads `KESTREL_PREFIX_CACHE_MB` at
    /// load; `Some(0)` disables the env fallback).
    pub prefix_cache_bytes: Option<u64>,
    /// Optional DFlash2 draft checkpoint directory. When `None` and
    /// `disable_dflash2` is false, `<model_dir>/dflash2` is auto-discovered
    /// when it contains `config.json` and weights.
    pub dflash2_model_dir: Option<PathBuf>,
    /// Disables DFlash2 drafting and sidecar auto-discovery.
    pub disable_dflash2: bool,
    /// Explicit draft dense matrix storage policy (`none|w8|w4`); `None` reads
    /// `KESTREL_DFLASH2_DENSE_QUANT` once during load.
    pub dflash2_dense_quant: Option<DraftDenseQuant>,
}

impl GlimmerEngineConfig {
    pub fn validate_limits(&self) -> Result<(), EngineError> {
        validate_runtime_limits(
            self.max_context,
            self.max_sequences,
            self.block_size,
            self.kv_blocks_override,
        )?;
        if self.prefill_chunk_tokens == 0 {
            return Err(EngineError::InvalidArgument(
                "prefill_chunk_tokens must be greater than 0".to_string(),
            ));
        }
        if self.disable_dflash2 && self.dflash2_model_dir.is_some() {
            return Err(EngineError::InvalidArgument(
                "disableDflash2 cannot be combined with dflash2ModelDir".to_string(),
            ));
        }
        Ok(())
    }
}

pub struct GlimmerEngine {
    decode_graph: DecodeGraphRuntime,
    plugin: Plugin,
    storage: startup::StorageReport,
    placement: Option<placement::VisionSwap>,
    lookup_tokens: usize,
    numbers: lookup::Numbers,
    profile: profile::Mode,
    request_number: u64,
    context: Context,
    stream: Stream,
    model: GlimmerModel,
    pool: PagedKvPool,
    plan: ExecutionPlan,
    config: GlimmerConfig,
    vocab_size: usize,
    prefill_chunk_tokens: usize,
    /// Fixed block-table width (`max_context.div_ceil(block_size)`) used for
    /// every forward step so decode-graph geometry stays stable as the
    /// sequence's allocated block count grows across block boundaries.
    max_blocks_per_seq: usize,
    prefix_cache: Option<PrefixCache>,
    draft: Option<DraftRuntime>,

    // Slot zero holds only the most recently committed speculative session.
    draft_session: Option<(u64, usize)>,
    spec_stats: SpecDecodeStats,
    decode_graph_suppressed: bool,
}

impl GlimmerEngine {
    pub fn plan(&self) -> &ExecutionPlan {
        &self.plan
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.config
    }

    pub fn dflash2_active(&self) -> bool {
        self.draft.is_some()
    }

    pub fn spec_stats(&self) -> SpecDecodeStats {
        self.spec_stats
    }
    pub fn prefix_cache_enabled(&self) -> bool {
        self.prefix_cache.is_some()
    }
    pub fn prefix_cache_stats(&self) -> Option<PrefixCacheStats> {
        self.prefix_cache.as_ref().map(PrefixCache::stats)
    }
    pub fn prefix_cache_capacity_bytes(&self) -> u64 {
        self.prefix_cache
            .as_ref()
            .map_or(0, PrefixCache::budget_bytes)
    }

    pub fn generate(
        &mut self,
        prompts: &[Vec<u32>],
        max_new_tokens: usize,
        sampling: SamplingParams,
    ) -> Result<Vec<GenerateOutput>, EngineError> {
        let requests: Vec<GenerateRequest> = prompts
            .iter()
            .map(|prompt| GenerateRequest {
                session_id: 0,
                thinking_budget: None,
                prompt: prompt.clone(),
                max_new_tokens,
                sampling: sampling.clone(),
                stop_tokens: Vec::new(),
                media: Vec::new(),
            })
            .collect();
        self.generate_batch(&requests)
    }

    pub fn generate_batch(
        &mut self,
        requests: &[GenerateRequest],
    ) -> Result<Vec<GenerateOutput>, EngineError> {
        self.generate_batch_with_callback(requests, |_, _| {})
    }

    pub fn generate_batch_streaming<F>(
        &mut self,
        requests: &[GenerateRequest],
        on_token: F,
    ) -> Result<Vec<GenerateOutput>, EngineError>
    where
        F: FnMut(usize, u32),
    {
        self.generate_batch_with_callback(requests, on_token)
    }

    fn generate_batch_with_callback<F>(
        &mut self,
        requests: &[GenerateRequest],
        mut on_token: F,
    ) -> Result<Vec<GenerateOutput>, EngineError>
    where
        F: FnMut(usize, u32),
    {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        validate_requests(requests, &self.plan)?;
        let mut outputs = Vec::with_capacity(requests.len());
        for (request_index, request) in requests.iter().enumerate() {
            outputs.push(self.profiled_request(request_index, request, &mut on_token)?);
        }
        Ok(outputs)
    }

    fn generate_one<F>(
        &mut self,
        request_index: usize,
        request: &GenerateRequest,
        on_token: &mut F,
    ) -> Result<GenerateOutput, EngineError>
    where
        F: FnMut(usize, u32),
    {
        validate_sampling(&request.sampling)?;
        let has_media = !request.media.is_empty();
        let validated_grids =
            media::validate_request_media(&self.config, &request.prompt, &request.media)?;
        if !has_media
            && request.prompt.iter().any(|&token| {
                self.config.image_token_id == Some(token)
                    || self.config.video_token_id == Some(token)
            })
        {
            return Err(EngineError::Unsupported(
                "Muse-Glimmer vision/image token input requires media descriptors".to_string(),
            ));
        }
        if has_media {
            let timer = self.media_timer()?;
            self.prepare_vision()?;
            self.record_media(timer, "prepare_vision")?;
            let _ = self.require_vision_runtime()?;
        }
        if request.max_new_tokens == 0 {
            return Ok(GenerateOutput {
                tokens: Vec::new(),
                finish_reason: FinishReason::Length,
            });
        }
        let projection: Option<MediaProjection> = if has_media {
            let timer = self.media_timer()?;
            let vision = self.require_vision_runtime()?;
            let encoded = media::encode_request_media(
                &self.context,
                &self.stream,
                &self.config,
                vision,
                &request.media,
                &validated_grids,
            )?;
            self.record_media(timer, "encode")?;
            encoded
        } else {
            None
        };
        let timer = if has_media { self.media_timer()? } else { None };
        self.fit_text_kv(request)?;
        self.prepare_text()?;
        self.record_media(timer, "prepare_text")?;
        let prompt_i32 = prompt_to_i32(&request.prompt)?;
        let seq_id = checked_u64(request_index + 1, "sequence id")?;
        let session_id = request.session_id;
        let prefix_hit = if !has_media && session_id != 0 {
            self.prefix_cache
                .as_mut()
                .and_then(|cache| cache.lookup(session_id, &request.prompt))
        } else {
            None
        };
        self.pool
            .register_sequence(seq_id, &prompt_i32, false)
            .map_err(kv_error)?;
        let prefix = prefix_hit.map(|prefix_len| (session_id, prefix_len));
        self.decode_graph_suppressed = has_media || self.model.stages.is_some();
        let lookup = self.lookup_tokens > 0
            && request.sampling.temperature == 0.0
            && request.session_id == 0;
        let previous = self.draft_session.take();
        let resume = prefix.is_some_and(|key| {
            previous == Some(key)
                && self.draft.as_ref().and_then(|d| d.context_end(0)) == Some(key.1)
        });
        let result =
            if (self.draft.is_some() || lookup) && (prefix.is_none() || resume) && !has_media {
                self.decode_graph.invalidate();
                self.run_sequence_speculative(
                    request_index,
                    request,
                    seq_id,
                    prefix_hit.unwrap_or(0),
                    on_token,
                )
            } else {
                let output = TokenStream::new(request_index, request, on_token);
                self.run_sequence(seq_id, prefix, projection.as_ref(), output)
            };
        self.decode_graph_suppressed = false;
        self.pool.free_sequence(seq_id);
        result
    }

    fn run_sequence<F: FnMut(usize, u32)>(
        &mut self,
        seq_id: u64,
        prefix: Option<(u64, usize)>,
        media: Option<&MediaProjection>,
        mut output: TokenStream<'_, F>,
    ) -> Result<GenerateOutput, EngineError> {
        let request = output.request;
        let mut block_table = Vec::new();
        self.prefill(seq_id, request, prefix, media, &mut block_table)?;
        let mut kv_len = request.prompt.len();
        let mut sample_scratch = SampleScratch::default();
        let mut forwarded_tokens = request.prompt.clone();
        let finish_reason = loop {
            let seed = request
                .sampling
                .seed
                .wrapping_add(output.tokens.len() as u64);
            let sampled = self.sample_token(&request.sampling, seed, &mut sample_scratch)?;
            let token = match output.accept(sampled) {
                ControlFlow::Break(reason) => break reason,
                ControlFlow::Continue(token) => token,
            };
            self.ensure_text_kv(seq_id, kv_len, 1)?;
            let decode_slots = self.pool.append_slots(seq_id, 1).map_err(kv_error)?;
            let slot = match decode_slots.as_slice() {
                [slot] => *slot,
                other => {
                    return Err(EngineError::Kv(format!(
                        "sequence {seq_id} allocated {} slots for 1 decode token",
                        other.len()
                    )));
                }
            };
            let position = checked_u32(kv_len, "decode position")?;
            kv_len += 1;
            let seq_len = checked_u32(kv_len, "decode sequence length")?;
            let token_ids = [token];
            let positions = [position];
            let slot_mapping = [slot];
            let seq_lens = [seq_len];
            let query_lens = [1u32];
            build_block_table_into(
                &self.pool,
                seq_id,
                self.max_blocks_per_seq,
                &mut block_table,
            )?;
            let decode_input = GlimmerForwardInput {
                token_ids: &token_ids,
                positions: &positions,
                slot_mapping: &slot_mapping,
                block_table: &block_table,
                max_blocks_per_seq: self.max_blocks_per_seq,
                seq_lens: &seq_lens,
                query_lens: &query_lens,
            };
            self.forward_decode(&decode_input)?;
            forwarded_tokens.push(token);
        };
        if media.is_none() {
            self.store_prefix_snapshot(seq_id, request.session_id, &forwarded_tokens)?;
        }

        Ok(GenerateOutput {
            tokens: output.tokens,
            finish_reason,
        })
    }
    fn store_prefix_snapshot(
        &mut self,
        seq_id: u64,
        session_id: u64,
        forwarded_tokens: &[u32],
    ) -> Result<bool, EngineError> {
        if self.prefix_cache.is_none() || session_id == 0 || forwarded_tokens.is_empty() {
            return Ok(false);
        }
        let required = prefix::snapshot_bytes(&self.model, forwarded_tokens.len())?;
        let prepared = self
            .prefix_cache
            .as_mut()
            .is_some_and(|cache| cache.prepare_room(session_id, required));
        if !prepared {
            return Ok(false);
        }
        let block_table = self
            .pool
            .block_table(seq_id)
            .ok_or_else(|| {
                EngineError::Kv(format!("sequence {seq_id} is not registered in KV pool"))
            })?
            .to_vec();
        let snapshot = prefix::capture_snapshot(
            &self.context,
            &self.stream,
            &self.model,
            forwarded_tokens.to_vec(),
            &block_table,
        )?;
        Ok(self
            .prefix_cache
            .as_mut()
            .is_some_and(|cache| cache.commit(session_id, snapshot)))
    }

    fn forward(&mut self, input: &GlimmerForwardInput<'_>) -> Result<(), EngineError> {
        let output = self
            .model
            .forward_last_logits(&self.context, &self.stream, input)?;
        self.validate_single_logits(output)
    }

    fn forward_with_media(
        &mut self,
        input: &GlimmerForwardInput<'_>,
        media: Option<&GlimmerMediaScatter<'_>>,
    ) -> Result<(), EngineError> {
        let output =
            self.model
                .forward_last_logits_with_media(&self.context, &self.stream, input, media)?;
        self.validate_single_logits(output)
    }

    fn require_vision_runtime(&self) -> Result<&crate::vision::VisionRuntime, EngineError> {
        let vision = self.model.vision_runtime().ok_or_else(|| {
            EngineError::Unsupported(
                "Muse-Glimmer request contains image media but this checkpoint has no vision tower weights"
                    .to_string(),
            )
        })?;
        if !vision.extension_available() {
            return Err(EngineError::Unsupported(
                "kestrel.vision.ops extension is unavailable for Muse-Glimmer vision media"
                    .to_string(),
            ));
        }
        Ok(vision)
    }

    fn validate_single_logits(&self, output: GlimmerForwardOutput) -> Result<(), EngineError> {
        if output.rows != 1 {
            return Err(EngineError::Backend(format!(
                "Muse-Glimmer forward returned {} logit rows for 1 sequence",
                output.rows
            )));
        }
        if output.logits_dtype != self.model.compute_dtype() {
            return Err(EngineError::Backend(format!(
                "Muse-Glimmer logits dtype {} does not match compute dtype {}",
                output.logits_dtype,
                self.model.compute_dtype()
            )));
        }
        Ok(())
    }

    fn sample_token(
        &self,
        sampling: &SamplingParams,
        seed: u64,
        scratch: &mut SampleScratch,
    ) -> Result<u32, EngineError> {
        let temperatures = [sampling.temperature];
        let top_p = [sampling.top_p];
        let top_k = [sampling.top_k];
        let timer = self
            .model
            .stages
            .as_ref()
            .map(|_| std::time::Instant::now());
        let tokens = scratch.sample_rows(
            &self.context,
            &self.stream,
            self.model.logits_buffer(),
            self.model.compute_dtype(),
            1,
            self.vocab_size,
            &temperatures,
            &top_p,
            &top_k,
            &[seed],
            &[sampling.min_p],
        )?;
        if let (Some(stages), Some(start)) = (&self.model.stages, timer) {
            stages.add("sampling", "last", 1, start.elapsed());
        }
        tokens
            .first()
            .copied()
            .ok_or_else(|| EngineError::Backend("sample returned no token".to_string()))
    }
}
