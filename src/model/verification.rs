// SPDX-License-Identifier: Apache-2.0

//! Verification logits and DFlash2 hidden-state capture.
use super::{Buffer, Context, GlimmerModel, ModelError, Stream, device};
use crate::taps::validate_tap_layers;
use kestrel_dflash2::DraftTaps;
impl GlimmerModel {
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
        self.allocate_verify_logits(ctx, capacity)?;
        self.tap_layers = Some(tap_layers.to_vec());
        self.workspace_generation = self.workspace_generation.wrapping_add(1);
        self.pending_forward = None;
        self.workspace = None;
        Ok(())
    }

    pub(crate) fn allocate_verify_logits(
        &mut self,
        ctx: &Context,
        capacity: usize,
    ) -> Result<(), ModelError> {
        let rows = u64::try_from(capacity)
            .map_err(|_| ModelError::Config("dflash2 verify capacity exceeds u64".to_string()))?;
        let vocab = u64::try_from(self.config.text.vocab_size)
            .map_err(|_| ModelError::Config("vocab_size exceeds u64".to_string()))?;
        let raw = device::alloc_shape(ctx, &[rows, vocab], self.elem_size)?;
        let logits = device::alloc_shape(ctx, &[rows, vocab], self.elem_size)?;
        self.verify_logit_raw = Some(raw);
        self.verify_logits = Some(logits);
        self.verify_capacity = capacity;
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

    /// Dedicated verify all-rows logits buffer, allocated for DFlash2 and prompt lookup.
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
        // The persistent buffer is exactly one vocabulary row, not a hidden state.
        let row_bytes = self.logits.len();
        let src_offset = device::checked_mul(
            (rows - 1) as u64,
            row_bytes,
            "verify logits last row offset",
        )?;
        ctx.copy_d2d(stream, &self.logits, 0, verify, src_offset, row_bytes)
            .map_err(kestrel_models::error::backend_error)
    }
}
