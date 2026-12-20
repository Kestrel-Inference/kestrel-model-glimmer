// SPDX-License-Identifier: Apache-2.0

//! Loaded Muse-Glimmer text model, forward input validation and logits API.

use kestrel_backend::{BackendError, Buffer, Context, Stream};
use kestrel_dflash2::DraftTaps;
use kestrel_model_glimmer_ext::GlimmerOps;
use kestrel_models::ModelError;
use kestrel_models::device;
use kestrel_models::validate::compute_elem_size;
use kestrel_weights::WeightReader;

use crate::config::GlimmerConfig;
use crate::forward::{MediaScatterDevice, Workspace, ensure_workspace, run_forward_prepared};
use crate::inputs::{PreparedInputs, copy_prepared_inputs, ensure_inputs, inputs_would_grow};
use crate::kv_layout::{SlidingKvLayout, build_sliding_batch_metadata, sliding_kv_layout};
use crate::kv_quant::GlimmerKvQuant;
use crate::taps::validate_tap_layers;
use crate::vision::{VisionRuntime, load_vision_runtime};
use crate::weights::{GlimmerWeightQuant, GlimmerWeights, LoadSettings, load_weights};

#[path = "model/validate.rs"]
mod validate;
use validate::{validate_forward_input, validate_media_scatter_input};

/// Packed forward input for one Muse-Glimmer text-model call.
///
/// Tokens are packed in sequence order; `query_lens` gives the token count per
/// sequence (summing to `token_ids.len()`), and `seq_lens` gives the total KV
/// length (cached + new) per sequence. `positions` must match the causal
/// positions implied by `seq_lens`/`query_lens` for sliding ring layers.
///
/// `slot_mapping` and `block_table` are the full-attention KV pool allocation
/// (row-major `[num_seqs, max_blocks_per_seq]` block ids). Sliding-attention
/// layers keep their own per-sequence ring buffers indexed from `positions`
/// and sequence index, and the effective ring block table is derived inside
/// the model; the supplied `slot_mapping`/`block_table` still cover
/// full-attention layers and are validated against `num_kv_blocks`.
#[derive(Debug)]
pub struct GlimmerForwardInput<'a> {
    pub token_ids: &'a [u32],
    pub positions: &'a [u32],
    pub slot_mapping: &'a [i32],
    /// Row-major `[num_seqs, max_blocks_per_seq]` block ids.
    pub block_table: &'a [i32],
    pub max_blocks_per_seq: usize,
    pub seq_lens: &'a [u32],
    pub query_lens: &'a [u32],
}

#[derive(Debug, Clone, Copy)]
pub struct GlimmerForwardOutput {
    pub logits_dtype: u32,
    pub rows: usize,
    pub vocab_size: usize,
}

/// One chunk-scoped vision scatter source for a media prefill step:
/// `source` holds `rows` projected visual rows (`[rows, text_hidden]`) in the
/// compute dtype and `positions[r]` is the token offset in this forward input
/// for row `r`, or `-1` when that visual token is outside the current chunk.
pub struct GlimmerMediaScatter<'a> {
    pub source: &'a Buffer,
    pub rows: usize,
    pub positions: &'a [i32],
    pub text_hidden: usize,
}

/// Geometry of one prepared forward step. `compute_forward_last_logits`
/// consumes this recorded geometry and the persistent prepared input buffers
/// so decode-graph capture/replay touches no host metadata or allocations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct GlimmerForwardGeometry {
    pub(crate) tokens: usize,
    pub(crate) num_seqs: usize,
    pub(crate) max_blocks_per_seq: usize,
    pub(crate) is_decode: bool,
    pub(crate) all_logits: bool,
}

pub struct GlimmerModel {
    pub(crate) config: GlimmerConfig,
    pub(crate) compute_dtype: u32,
    pub(crate) elem_size: u64,
    pub(crate) max_context: usize,
    pub(crate) block_size: usize,
    pub(crate) num_kv_blocks: usize,
    pub(crate) max_sequences: usize,
    pub(crate) sliding: Option<SlidingKvLayout>,
    pub(crate) kv_quant: GlimmerKvQuant,
    pub(crate) ops: Option<GlimmerOps>,
    pub(crate) weights: GlimmerWeights,
    pub(crate) vision: Option<VisionRuntime>,
    pub(crate) workspace: Option<Workspace>,
    pub(crate) inputs: Option<PreparedInputs>,
    pub(crate) workspace_generation: u64,
    pub(crate) pending_forward: Option<GlimmerForwardGeometry>,
    pub(crate) logits: Buffer,
    pub(crate) media_positions: Option<Buffer>,
    pub(crate) media_positions_capacity: usize,
    pub(crate) tap_layers: Option<Vec<usize>>,
    pub(crate) verify_logits: Option<Buffer>,
    pub(crate) verify_logit_raw: Option<Buffer>,
    pub(crate) verify_capacity: usize,
}

/// Resolves the optional `glimmer.ops` extension query result at load time.
/// Quantized KV requires the extension; dense KV can fall back to host logit
/// softcapping when the backend does not expose it.
pub(crate) fn resolve_kv_extension(
    kv_quant: GlimmerKvQuant,
    queried: Result<GlimmerOps, BackendError>,
) -> Result<Option<GlimmerOps>, ModelError> {
    match queried {
        Ok(ops) => Ok(Some(ops)),
        Err(error) if kv_quant.is_quantized() => Err(ModelError::Unsupported(format!(
            "glimmer.ops extension unavailable for kvQuant={}: {error}",
            kv_quant.name()
        ))),
        Err(_) => Ok(None),
    }
}

pub(crate) struct ModelLoad {
    pub compute_dtype: u32,
    pub max_context: usize,
    pub block_size: usize,
    pub num_kv_blocks: usize,
    pub max_sequences: usize,
    pub prefill_chunk_tokens: usize,
    pub quant: GlimmerWeightQuant,
    pub kv_quant: GlimmerKvQuant,
    pub stream_from: Option<std::sync::Arc<WeightReader>>,
}

impl GlimmerModel {
    #[allow(
        clippy::too_many_arguments,
        reason = "Tensor inputs and mutable outputs have distinct lifetimes"
    )]
    pub fn load(
        ctx: &Context,
        stream: &Stream,
        config: GlimmerConfig,
        reader: &WeightReader,
        compute_dtype: u32,
        max_context: usize,
        block_size: usize,
        num_kv_blocks: usize,
        max_sequences: usize,
        prefill_chunk_tokens: usize,
        quant: GlimmerWeightQuant,
        kv_quant: GlimmerKvQuant,
    ) -> Result<Self, ModelError> {
        Self::load_planned(
            ctx,
            stream,
            config,
            reader,
            ModelLoad {
                compute_dtype,
                max_context,
                block_size,
                num_kv_blocks,
                max_sequences,
                prefill_chunk_tokens,
                quant,
                kv_quant,
                stream_from: None,
            },
        )
    }

    pub(crate) fn load_planned(
        ctx: &Context,
        stream: &Stream,
        config: GlimmerConfig,
        reader: &WeightReader,
        load: ModelLoad,
    ) -> Result<Self, ModelError> {
        let ModelLoad {
            compute_dtype,
            max_context,
            block_size,
            num_kv_blocks,
            max_sequences,
            prefill_chunk_tokens,
            quant,
            kv_quant,
            stream_from,
        } = load;
        if max_context == 0 {
            return Err(ModelError::InvalidInput(
                "max_context must be positive".to_string(),
            ));
        }
        if block_size == 0 {
            return Err(ModelError::InvalidInput(
                "block_size must be positive".to_string(),
            ));
        }
        if num_kv_blocks == 0 {
            return Err(ModelError::InvalidInput(
                "num_kv_blocks must be positive".to_string(),
            ));
        }
        if max_sequences == 0 {
            return Err(ModelError::InvalidInput(
                "max_sequences must be positive".to_string(),
            ));
        }
        if prefill_chunk_tokens == 0 {
            return Err(ModelError::InvalidInput(
                "prefill_chunk_tokens must be positive".to_string(),
            ));
        }
        if config.text.layer_types.len() != config.text.num_hidden_layers {
            return Err(ModelError::Config(format!(
                "layer_types has {} entries, expected num_hidden_layers {}",
                config.text.layer_types.len(),
                config.text.num_hidden_layers
            )));
        }
        let sliding = sliding_kv_layout(
            &config.text,
            block_size,
            max_sequences,
            prefill_chunk_tokens,
        )?;
        let elem_size = compute_elem_size(compute_dtype)?;
        kv_quant.row_bytes(config.text.head_dim, elem_size)?;
        let ops = resolve_kv_extension(kv_quant, GlimmerOps::from_context(ctx))?;
        let settings = LoadSettings {
            config: &config,
            compute_dtype,
            elem_size,
            max_context,
            block_size,
            num_kv_blocks,
            sliding,
            quant,
            kv_quant,
        };
        let weights = load_weights(ctx, stream, reader, &settings, stream_from.as_ref())?;
        let vision = load_vision_runtime(ctx, stream, reader, &config, compute_dtype, elem_size)?;
        let vocab = config.text.vocab_size as u64;
        let logits = device::alloc_shape(ctx, &[1, vocab], elem_size)?;
        Ok(Self {
            config,
            compute_dtype,
            elem_size,
            max_context,
            block_size,
            num_kv_blocks,
            max_sequences,
            sliding,
            kv_quant,
            ops,
            weights,
            vision,
            workspace: None,
            inputs: None,
            workspace_generation: 0,
            pending_forward: None,
            logits,
            media_positions: None,
            media_positions_capacity: 0,
            tap_layers: None,
            verify_logits: None,
            verify_logit_raw: None,
            verify_capacity: 0,
        })
    }

    pub fn config(&self) -> &GlimmerConfig {
        &self.config
    }

    pub fn compute_dtype(&self) -> u32 {
        self.compute_dtype
    }

    pub fn kv_quant(&self) -> GlimmerKvQuant {
        self.kv_quant
    }

    pub fn logits_buffer(&self) -> &Buffer {
        &self.logits
    }

    pub fn vision_runtime(&self) -> Option<&VisionRuntime> {
        self.vision.as_ref()
    }

    /// Enables DFlash2 draft support: validates and stores target tap layers
    /// (direct 0-based post-FFN residual layers) and allocates the dedicated
    /// all-rows verify logits buffers `[block_size + 1, vocab]`.
    pub fn enable_draft_support(
        &mut self,
        ctx: &Context,
        block_size: usize,
        tap_layers: &[usize],
    ) -> Result<(), ModelError> {
        validate_tap_layers(tap_layers, self.config.text.num_hidden_layers)?;
        if block_size == 0 {
            return Err(ModelError::Config(
                "dflash2 block_size must be positive for draft support".to_string(),
            ));
        }
        let capacity = block_size
            .checked_add(1)
            .ok_or_else(|| ModelError::Config("dflash2 verify capacity overflows".to_string()))?;
        let rows = u64::try_from(capacity)
            .map_err(|_| ModelError::Config("dflash2 verify capacity exceeds u64".to_string()))?;
        let vocab = u64::try_from(self.config.text.vocab_size)
            .map_err(|_| ModelError::Config("vocab_size exceeds u64".to_string()))?;
        let raw = device::alloc_shape(ctx, &[rows, vocab], self.elem_size)?;
        let logits = device::alloc_shape(ctx, &[rows, vocab], self.elem_size)?;
        self.verify_logit_raw = Some(raw);
        self.verify_logits = Some(logits);
        self.verify_capacity = capacity;
        self.tap_layers = Some(tap_layers.to_vec());
        self.workspace_generation = self.workspace_generation.wrapping_add(1);
        self.pending_forward = None;
        self.workspace = None;
        Ok(())
    }

    pub fn tap_layers(&self) -> Option<&[usize]> {
        self.tap_layers.as_deref()
    }

    /// Returns the tap buffer populated by the most recent forward pass.
    /// Valid prefix is `[num_taps, rows, hidden]` in the compute dtype.
    pub fn last_taps(&self) -> Option<DraftTaps<'_>> {
        let tap_layers = self.tap_layers.as_ref()?;
        let workspace = self.workspace.as_ref()?;
        let taps = workspace.taps.as_ref()?;
        if taps.rows == 0 || taps.layers != *tap_layers {
            return None;
        }
        Some(DraftTaps {
            buffer: &taps.buffer,
            dtype: self.compute_dtype,
            num_taps: taps.layers.len(),
            rows: taps.rows,
            hidden: self.config.text.hidden_size,
            layers: &taps.layers,
        })
    }

    /// Dedicated verify all-rows logits buffer, allocated only when draft
    /// support is enabled.
    pub fn verify_logits_buffer(&self) -> Option<&Buffer> {
        self.verify_logits.as_ref()
    }

    pub fn verify_logit_capacity(&self) -> usize {
        self.verify_capacity
    }

    /// Copies the last row of the verify all-rows logits buffer into the
    /// persistent single-row logits buffer (for prefix snapshot reuse).
    pub(crate) fn publish_verify_last_logits(
        &self,
        ctx: &Context,
        stream: &Stream,
        rows: usize,
    ) -> Result<(), ModelError> {
        if rows == 0 || rows > self.verify_capacity {
            return Err(ModelError::InvalidInput(format!(
                "verify logits rows {rows} are outside capacity {}",
                self.verify_capacity
            )));
        }
        let verify = self.verify_logits.as_ref().ok_or_else(|| {
            ModelError::Backend("verify logits buffer is not allocated".to_string())
        })?;
        let row_bytes = device::checked_mul(
            self.config.text.hidden_size as u64,
            self.elem_size,
            "logits row bytes",
        )?;
        let src_offset = device::checked_mul(
            (rows - 1) as u64,
            row_bytes,
            "verify logits last row offset",
        )?;
        ctx.copy_d2d(stream, &self.logits, 0, verify, src_offset, row_bytes)
            .map_err(kestrel_models::error::backend_error)
    }

    /// Total bytes allocated for per-layer KV caches (full-attention pools plus
    /// sliding-attention rings) after loading.
    pub fn kv_cache_bytes(&self) -> u64 {
        self.weights.layers.iter().fold(0u64, |total, layer| {
            total
                .saturating_add(layer.kv_cache.k_cache.len())
                .saturating_add(layer.kv_cache.v_cache.len())
        })
    }

    /// Per-sequence sliding ring capacity in blocks (`None` when the model has
    /// no sliding-attention layers).
    pub fn sliding_ring_blocks(&self) -> Option<usize> {
        self.sliding.as_ref().map(|layout| layout.ring_blocks)
    }

    /// Per-sequence sliding ring capacity in tokens (`None` when the model has
    /// no sliding-attention layers).
    pub fn sliding_ring_tokens(&self) -> Option<usize> {
        self.sliding.as_ref().map(|layout| layout.ring_tokens)
    }

    /// Runs the full text model for all packed tokens and returns capped logits
    /// for the last token of each sequence in `self.logits_buffer()`.
    pub fn forward_last_logits(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        input: &GlimmerForwardInput<'_>,
    ) -> Result<GlimmerForwardOutput, ModelError> {
        self.prepare_forward_step_with_logits(ctx, stream, input, false)?;
        let output = self.compute_forward_last_logits(ctx, stream)?;
        self.finish_forward_step()?;
        Ok(output)
    }

    /// Runs the full text model for all input tokens and writes capped logits
    /// for every row into [`Self::verify_logits_buffer`] (`[tokens, vocab]` in
    /// the compute dtype). Requires draft support to be enabled at load.
    pub fn forward_all_logits(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        input: &GlimmerForwardInput<'_>,
    ) -> Result<GlimmerForwardOutput, ModelError> {
        if self.verify_capacity == 0
            || self.verify_logits.is_none()
            || self.verify_logit_raw.is_none()
        {
            return Err(ModelError::Unsupported(
                "DFlash2 draft support is not enabled for all-rows verify logits".to_string(),
            ));
        }
        self.prepare_forward_step_with_logits(ctx, stream, input, true)?;
        let output = self.compute_forward_last_logits(ctx, stream)?;
        self.finish_forward_step()?;
        Ok(output)
    }

    /// Runs the full text model for one chunk with optional vision embedding
    /// scatter after the centered embedding norm (matching the official
    /// multimodal masked-scatter position). Media scatter requires the vision
    /// tower and `kestrel.vision.ops` extension; `media = None` keeps the
    /// text-only path unchanged.
    pub fn forward_last_logits_with_media(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        input: &GlimmerForwardInput<'_>,
        media: Option<&GlimmerMediaScatter<'_>>,
    ) -> Result<GlimmerForwardOutput, ModelError> {
        if let Some(media) = media {
            validate_media_scatter_input(&self.config, input, media, self.elem_size)?;
            let positions_len = media.positions.len();
            if positions_len > self.media_positions_capacity {
                if self.media_positions.is_some() {
                    stream
                        .sync()
                        .map_err(kestrel_models::error::backend_error)?;
                }
                let bytes = u64::try_from(positions_len)
                    .ok()
                    .and_then(|len| len.checked_mul(4))
                    .ok_or_else(|| {
                        ModelError::InvalidInput("media positions byte size overflows".to_string())
                    })?;
                self.media_positions = Some(ctx.alloc_buffer(bytes).map_err(|error| {
                    ModelError::Backend(format!("failed to allocate media positions: {error}"))
                })?);
                self.media_positions_capacity = positions_len;
            }
            if positions_len > 0 {
                let buffer = self.media_positions.as_ref().ok_or_else(|| {
                    ModelError::Backend("media positions buffer is missing".to_string())
                })?;
                let mut bytes = Vec::with_capacity(positions_len * 4);
                for &position in media.positions {
                    bytes.extend_from_slice(&position.to_ne_bytes());
                }
                ctx.copy_h2d(stream, &bytes, buffer, 0)
                    .map_err(kestrel_models::error::backend_error)?;
            }
        }
        self.prepare_forward_step_with_options(ctx, stream, input, false, media.is_some())?;
        let output = self.compute_forward_last_logits_with_media(ctx, stream, media)?;
        self.finish_forward_step()?;
        Ok(output)
    }

    /// True when the `glimmer.ops` extension is available so decode steps can
    /// run without host softcap fallback or host-side metadata reads. Dense KV
    /// eligibility requires the extension for `logit_softcap`; quantized KV
    /// already fails closed at load without it. Draft tap capture always
    /// disables graph capture/replay.
    pub(crate) fn decode_graph_eligible(&self) -> bool {
        self.tap_layers.is_none()
            && self.ops.is_some()
            && self.weights.layers.iter().all(|l| l.mlp.is_resident())
    }

    pub(crate) fn workspace_generation(&self) -> u64 {
        self.workspace_generation
    }

    /// True when preparing a step with this geometry would allocate a fresh
    /// workspace or persistent input buffer, changing device buffer addresses.
    pub(crate) fn workspace_would_grow(
        &self,
        tokens: usize,
        num_seqs: usize,
        max_blocks_per_seq: usize,
    ) -> bool {
        let workspace_grows = self
            .workspace
            .as_ref()
            .is_none_or(|workspace| workspace.token_capacity < tokens);
        workspace_grows
            || inputs_would_grow(
                self.inputs.as_ref(),
                tokens,
                num_seqs,
                max_blocks_per_seq,
                self.sliding.as_ref(),
            )
    }

    /// Validates host inputs, allocates any required workspace/input buffers,
    /// and uploads metadata into the persistent device input buffers. Safe to
    /// call outside graph capture; performs all host->device copies.
    pub(crate) fn prepare_forward_step(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        input: &GlimmerForwardInput<'_>,
    ) -> Result<(), ModelError> {
        self.prepare_forward_step_with_logits(ctx, stream, input, false)
    }

    fn prepare_forward_step_with_logits(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        input: &GlimmerForwardInput<'_>,
        all_logits: bool,
    ) -> Result<(), ModelError> {
        self.prepare_forward_step_with_options(ctx, stream, input, all_logits, false)
    }

    fn prepare_forward_step_with_options(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        input: &GlimmerForwardInput<'_>,
        all_logits: bool,
        allow_image_tokens: bool,
    ) -> Result<(), ModelError> {
        self.pending_forward = None;
        validate_forward_input(
            &self.config,
            input,
            self.max_context,
            self.block_size,
            self.num_kv_blocks,
            self.max_sequences,
            self.sliding.as_ref(),
            allow_image_tokens,
        )?;
        let tokens = input.token_ids.len();
        let num_seqs = input.seq_lens.len();
        let max_blocks_per_seq = input.max_blocks_per_seq;
        let is_decode = tokens == num_seqs && input.query_lens.iter().all(|&len| len == 1);
        let sliding_metadata = match self.sliding.as_ref() {
            Some(layout) => {
                let metadata = build_sliding_batch_metadata(
                    layout,
                    input.seq_lens,
                    input.query_lens,
                    input.positions,
                )?;
                if metadata.max_blocks_per_seq != layout.max_table_blocks {
                    return Err(ModelError::Backend(
                        "sliding batch metadata width does not match ring layout".to_string(),
                    ));
                }
                Some(metadata)
            }
            None => None,
        };
        let tap_layers = self.tap_layers.clone();
        let workspace_grows = self.workspace.as_ref().is_none_or(|workspace| {
            if workspace.token_capacity < tokens {
                return true;
            }
            match (tap_layers.as_deref(), workspace.taps.as_ref()) {
                (None, None) => false,
                (Some(layers), Some(taps)) => taps.layers != layers,
                _ => true,
            }
        });
        let inputs_grow = inputs_would_grow(
            self.inputs.as_ref(),
            tokens,
            num_seqs,
            max_blocks_per_seq,
            self.sliding.as_ref(),
        );
        let Self {
            config,
            elem_size,
            sliding,
            workspace,
            inputs,
            workspace_generation,
            pending_forward,
            ..
        } = self;
        let workspace = ensure_workspace(
            workspace,
            ctx,
            *elem_size,
            config,
            tokens,
            tap_layers.as_deref(),
        )?;
        if let Some(taps) = workspace.taps.as_mut() {
            taps.rows = 0;
        }
        let (prepared_inputs, _) = ensure_inputs(
            inputs,
            ctx,
            tokens,
            num_seqs,
            max_blocks_per_seq,
            sliding.as_ref(),
        )?;
        if workspace_grows || inputs_grow {
            *workspace_generation = workspace_generation.wrapping_add(1);
        }
        copy_prepared_inputs(
            prepared_inputs,
            ctx,
            stream,
            input,
            sliding_metadata.as_ref(),
        )?;
        *pending_forward = Some(GlimmerForwardGeometry {
            tokens,
            num_seqs,
            max_blocks_per_seq,
            is_decode,
            all_logits,
        });
        Ok(())
    }

    /// Runs the model using only the persistent input buffers and workspace
    /// populated by [`Self::prepare_forward_step`]. Performs no allocations,
    /// host copies, or stream synchronizations so it is safe inside capture.
    pub(crate) fn compute_forward_last_logits(
        &mut self,
        ctx: &Context,
        stream: &Stream,
    ) -> Result<GlimmerForwardOutput, ModelError> {
        self.compute_forward_last_logits_with_media(ctx, stream, None)
    }

    fn compute_forward_last_logits_with_media(
        &mut self,
        ctx: &Context,
        stream: &Stream,
        media: Option<&GlimmerMediaScatter<'_>>,
    ) -> Result<GlimmerForwardOutput, ModelError> {
        let geometry = self.pending_forward.ok_or_else(|| {
            ModelError::Backend("Muse-Glimmer forward step was not prepared".to_string())
        })?;
        let Self {
            config,
            compute_dtype,
            elem_size,
            max_context,
            block_size,
            num_kv_blocks,
            sliding,
            kv_quant,
            ops,
            weights,
            vision,
            workspace,
            inputs,
            logits,
            media_positions,
            verify_logits,
            verify_logit_raw,
            verify_capacity,
            ..
        } = self;
        let workspace = workspace
            .as_mut()
            .ok_or_else(|| ModelError::Backend("Muse-Glimmer workspace is missing".to_string()))?;
        let inputs = inputs
            .as_ref()
            .ok_or_else(|| ModelError::Backend("Muse-Glimmer inputs are missing".to_string()))?;
        let media_device = match media {
            Some(media) if media.rows > 0 => {
                let vision_ops = vision
                    .as_ref()
                    .and_then(|runtime| runtime.ops)
                    .ok_or_else(|| {
                        ModelError::Unsupported(
                            "kestrel.vision.ops extension is unavailable for Muse-Glimmer media scatter"
                                .to_string(),
                        )
                    })?;
                let positions = media_positions.as_ref().ok_or_else(|| {
                    ModelError::Backend(
                        "Muse-Glimmer media positions buffer is missing".to_string(),
                    )
                })?;
                Some(MediaScatterDevice {
                    ops: vision_ops,
                    source: media.source,
                    positions,
                    rows: media.rows,
                    text_hidden: media.text_hidden,
                })
            }
            _ => None,
        };
        run_forward_prepared(
            config,
            *compute_dtype,
            *elem_size,
            *max_context,
            *block_size,
            *num_kv_blocks,
            *sliding,
            *kv_quant,
            ops.as_ref().copied(),
            weights,
            logits,
            verify_logits.as_ref(),
            verify_logit_raw.as_ref(),
            *verify_capacity,
            media_device,
            workspace,
            ctx,
            stream,
            inputs,
            geometry,
        )?;
        Ok(GlimmerForwardOutput {
            logits_dtype: *compute_dtype,
            rows: if geometry.all_logits {
                geometry.tokens
            } else {
                geometry.num_seqs
            },
            vocab_size: config.text.vocab_size,
        })
    }

    pub(crate) fn finish_forward_step(&mut self) -> Result<(), ModelError> {
        let geometry = self.pending_forward.take().ok_or_else(|| {
            ModelError::Backend("Muse-Glimmer forward step was not prepared".to_string())
        })?;
        if let Some(taps) = self
            .workspace
            .as_mut()
            .and_then(|workspace| workspace.taps.as_mut())
        {
            taps.rows = geometry.tokens;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
