// SPDX-License-Identifier: Apache-2.0

//! Hidden-state tap capture for Glimmer DFlash2 drafting.
//!
//! Taps capture the post-FFN residual stream (`ws.hidden_a` after each decoder
//! layer's final residual add) for the selected target layers, tightly packed
//! as `[num_taps, tokens, hidden]` in the model compute dtype. Storage is
//! allocated in the forward workspace only when draft support is enabled.

use std::collections::BTreeSet;

use kestrel_backend::{Buffer, Context, Stream};
use kestrel_models::ModelError;
use kestrel_models::device;
use kestrel_models::error::backend_error;

pub(crate) struct TapWorkspace {
    pub(crate) layers: Vec<usize>,
    pub(crate) buffer: Buffer,
    pub(crate) rows: usize,
}

impl TapWorkspace {
    pub(crate) fn slot_for_layer(&self, layer_idx: usize) -> Option<usize> {
        self.layers.iter().position(|&layer| layer == layer_idx)
    }
}

/// Validates that tap layers are non-empty, in range, and unique.
pub(crate) fn validate_tap_layers(
    layers: &[usize],
    num_hidden_layers: usize,
) -> Result<(), ModelError> {
    if layers.is_empty() {
        return Err(ModelError::Config(
            "tap capture requires at least one layer".to_string(),
        ));
    }
    let mut seen = BTreeSet::new();
    for &layer in layers {
        if layer >= num_hidden_layers {
            return Err(ModelError::Config(format!(
                "tap layer {layer} is outside num_hidden_layers {num_hidden_layers}"
            )));
        }
        if !seen.insert(layer) {
            return Err(ModelError::Config(format!(
                "tap layer {layer} is duplicated"
            )));
        }
    }
    Ok(())
}

/// Copies the post-FFN residual for all packed tokens of the current forward
/// pass into tap slot `slot` for `layer_idx`, when that layer is captured.
#[allow(
    clippy::too_many_arguments,
    reason = "Tensor inputs and mutable outputs have distinct lifetimes"
)]
pub(crate) fn capture_layer_tap(
    ctx: &Context,
    stream: &Stream,
    elem_size: u64,
    hidden: u64,
    token_count: u64,
    layer_idx: usize,
    residual: &Buffer,
    taps: &TapWorkspace,
) -> Result<(), ModelError> {
    let Some(slot) = taps.slot_for_layer(layer_idx) else {
        return Ok(());
    };
    let row_bytes = device::checked_mul(hidden, elem_size, "tap row bytes")?;
    let slot_bytes = device::checked_mul(token_count, row_bytes, "tap slot bytes")?;
    if slot_bytes == 0 {
        return Ok(());
    }
    let num_taps = device::to_u64(taps.layers.len(), "num_taps")?;
    let slot_u64 = device::to_u64(slot, "tap slot")?;
    let required = device::checked_mul(num_taps, slot_bytes, "tap buffer bytes")?;
    if required > taps.buffer.len() {
        return Err(ModelError::Backend(format!(
            "tap buffer {} bytes is smaller than required {required}",
            taps.buffer.len()
        )));
    }
    let dst_offset = device::checked_mul(slot_u64, slot_bytes, "tap offset")?;
    ctx.copy_d2d(stream, &taps.buffer, dst_offset, residual, 0, slot_bytes)
        .map_err(backend_error)
}

#[cfg(test)]
mod tests {
    use super::validate_tap_layers;
    use kestrel_models::ModelError;

    #[test]
    fn tap_layer_validation_accepts_direct_layers_and_rejects_bad() {
        assert!(validate_tap_layers(&[0, 2, 5], 6).is_ok());
        assert!(matches!(
            validate_tap_layers(&[], 6),
            Err(ModelError::Config(_))
        ));
        assert!(matches!(
            validate_tap_layers(&[6], 6),
            Err(ModelError::Config(_))
        ));
        assert!(matches!(
            validate_tap_layers(&[1, 1], 6),
            Err(ModelError::Config(_))
        ));
    }
}
