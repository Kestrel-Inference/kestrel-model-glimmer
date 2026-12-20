// SPDX-License-Identifier: Apache-2.0

//! Streaming block-scaled FP8 linear conversion for Glimmer weights.
//!
//! Follows the Qwen4 pattern (`quant_source/fp8.rs`): scale tiles are decoded
//! once, weight rows are streamed in bounded chunks and either encoded to the
//! compute dtype (Dense policy) or re-quantized to canonical W8/W4 storage.

use kestrel_backend::{PreparedWeight, WeightView};
use kestrel_backend_abi::{KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_FP8_E5M2};
use kestrel_models::ModelError;
use kestrel_models::error::{backend_error, weight_error};
use kestrel_weights::{
    LinearQuantKeys, W4_GROUP_SIZE, decode_to_f32, dequantize_fp8_block_chunk_f32,
    encode_f32_values, fp8_scale_dims, quantize_w4_group32, quantize_w8_per_channel,
};

use super::super::{GlimmerWeightQuant, MatrixPreparer, TensorSpec, prepare_or_unsupported};

const STREAM_CHUNK_BYTES: u64 = 4 * 1024 * 1024;

fn quant_error(message: impl Into<String>) -> ModelError {
    ModelError::Weights(message.into())
}

struct Fp8Source {
    scale_values: Vec<f32>,
    s_rows: usize,
    s_cols: usize,
    e5m2: bool,
}

fn read_source(
    preparer: &MatrixPreparer<'_>,
    keys: &LinearQuantKeys,
    shape: &[u64],
) -> Result<Fp8Source, ModelError> {
    let [rows, cols] = shape else {
        return Err(quant_error(format!(
            "FP8 weight '{}' must be rank 2, got {shape:?}",
            keys.codes_key
        )));
    };
    if *rows == 0 || *cols == 0 {
        return Err(quant_error(format!(
            "FP8 weight '{}' shape {shape:?} must be positive",
            keys.codes_key
        )));
    }
    let codes_shape = preparer
        .reader
        .shape(&keys.codes_key)
        .map_err(weight_error)?;
    if codes_shape != shape {
        return Err(quant_error(format!(
            "tensor '{}' has shape {codes_shape:?}, expected {shape:?}",
            keys.codes_key
        )));
    }
    let weight_dtype = preparer
        .reader
        .dtype(&keys.codes_key)
        .map_err(weight_error)?;
    let e5m2 = match weight_dtype {
        KESTREL_DTYPE_FP8_E4M3 => false,
        KESTREL_DTYPE_FP8_E5M2 => true,
        other => {
            return Err(quant_error(format!(
                "FP8 weight '{}' has non-FP8 dtype {other}",
                keys.codes_key
            )));
        }
    };
    let scale_shape = preparer
        .reader
        .shape(&keys.scales_key)
        .map_err(weight_error)?;
    let (s_rows, s_cols) = fp8_scale_dims(scale_shape).ok_or_else(|| {
        quant_error(format!(
            "unsupported FP8 scale shape {scale_shape:?} for '{}'",
            keys.scales_key
        ))
    })?;
    if s_rows == 0 || s_cols == 0 {
        return Err(quant_error(format!(
            "FP8 scale '{}' has zero dimension {scale_shape:?}",
            keys.scales_key
        )));
    }
    let raw = preparer
        .reader
        .read_raw(&keys.scales_key)
        .map_err(weight_error)?;
    let dtype = preparer
        .reader
        .dtype(&keys.scales_key)
        .map_err(weight_error)?;
    let scale_values = decode_to_f32(&raw, dtype)
        .map_err(|error| quant_error(format!("scale '{}': {error}", keys.scales_key)))?;
    if scale_values.len() != s_rows.saturating_mul(s_cols) {
        return Err(quant_error(format!(
            "FP8 scale '{}' has {} values, expected [{s_rows}, {s_cols}]",
            keys.scales_key,
            scale_values.len()
        )));
    }
    Ok(Fp8Source {
        scale_values,
        s_rows,
        s_cols,
        e5m2,
    })
}

struct Fp8Accumulator {
    mode: GlimmerWeightQuant,
    dense: Vec<u8>,
    data: Vec<u8>,
    scales: Vec<u8>,
}

impl Fp8Accumulator {
    fn new(mode: GlimmerWeightQuant) -> Self {
        Self {
            mode,
            dense: Vec::new(),
            data: Vec::new(),
            scales: Vec::new(),
        }
    }

    fn push(
        &mut self,
        preparer: &MatrixPreparer<'_>,
        label: &str,
        shape: &[u64],
        keys: &LinearQuantKeys,
        source: &Fp8Source,
    ) -> Result<(), ModelError> {
        let [rows_u64, cols_u64] = shape else {
            return Err(quant_error(format!(
                "FP8 weight '{label}' must be rank 2, got {shape:?}"
            )));
        };
        let rows = usize::try_from(*rows_u64)
            .map_err(|_| quant_error(format!("'{label}' rows overflow")))?;
        let cols = usize::try_from(*cols_u64)
            .map_err(|_| quant_error(format!("'{label}' columns overflow")))?;
        if rows == 0 || cols == 0 {
            return Err(quant_error(format!(
                "FP8 weight '{label}' shape {shape:?} must be positive"
            )));
        }
        if self.mode == GlimmerWeightQuant::W4Group32 && !cols_u64.is_multiple_of(W4_GROUP_SIZE) {
            return Err(ModelError::Unsupported(format!(
                "weight '{label}' columns {cols} are not divisible by {W4_GROUP_SIZE} for INT4 quantization"
            )));
        }
        let chunk_rows =
            ((usize::try_from(STREAM_CHUNK_BYTES).unwrap_or(usize::MAX) / cols).max(1)).min(rows);
        let cols_u64_local = *cols_u64;
        let mut row = 0usize;
        while row < rows {
            let n = chunk_rows.min(rows - row);
            let start = (row as u64)
                .checked_mul(cols_u64_local)
                .ok_or_else(|| quant_error("FP8 chunk offset overflows"))?;
            let len = u64::try_from(n)
                .map_err(|_| quant_error("FP8 chunk rows overflow"))?
                .checked_mul(cols_u64_local)
                .ok_or_else(|| quant_error("FP8 chunk length overflows"))?;
            let raw = preparer
                .reader
                .read_stored_range(&keys.codes_key, start, len)
                .map_err(weight_error)?;
            let values = dequantize_fp8_block_chunk_f32(
                &raw,
                &source.scale_values,
                rows,
                cols,
                source.s_rows,
                source.s_cols,
                row,
                source.e5m2,
            )
            .map_err(|error| ModelError::Weights(format!("{label}: {error}")))?;
            match self.mode {
                GlimmerWeightQuant::Dense => {
                    let bytes =
                        encode_f32_values(&values, preparer.compute_dtype).map_err(weight_error)?;
                    self.dense.extend_from_slice(&bytes);
                }
                GlimmerWeightQuant::W8PerChannel => {
                    let (data, scales) =
                        quantize_w8_per_channel(&values, n as u64, cols_u64_local, label)
                            .map_err(weight_error)?;
                    self.data.extend_from_slice(&data);
                    self.scales.extend_from_slice(&scales);
                }
                GlimmerWeightQuant::W4Group32 => {
                    let (data, scales) =
                        quantize_w4_group32(&values, n as u64, cols_u64_local, label)
                            .map_err(weight_error)?;
                    self.data.extend_from_slice(&data);
                    self.scales.extend_from_slice(&scales);
                }
            }
            row += n;
        }
        Ok(())
    }

    fn finalize(
        self,
        preparer: &MatrixPreparer<'_>,
        label: &str,
        shape: &[u64],
    ) -> Result<PreparedWeight, ModelError> {
        match self.mode {
            GlimmerWeightQuant::Dense => {
                let view = WeightView::host(preparer.compute_dtype, shape, &self.dense)
                    .map_err(|error| ModelError::Weights(format!("weight '{label}': {error}")))?;
                preparer.ctx.prepare_weight(&view).map_err(backend_error)
            }
            GlimmerWeightQuant::W8PerChannel => {
                let view = WeightView::host_per_channel_int8(shape, &self.data, &self.scales)
                    .map_err(|error| ModelError::Weights(format!("weight '{label}': {error}")))?;
                prepare_or_unsupported(preparer.ctx, &view, label)
            }
            GlimmerWeightQuant::W4Group32 => {
                let view = WeightView::host_block_scaled_int4(shape, &self.data, &self.scales, 32)
                    .map_err(|error| ModelError::Weights(format!("weight '{label}': {error}")))?;
                prepare_or_unsupported(preparer.ctx, &view, label)
            }
        }
    }
}

/// Streams one FP8-block source into the configured dense/W8/W4 layout.
pub(super) fn prepare_matrix(
    preparer: &MatrixPreparer<'_>,
    spec: &TensorSpec,
    keys: &LinearQuantKeys,
) -> Result<PreparedWeight, ModelError> {
    let source = read_source(preparer, keys, &spec.shape)?;
    let mut accumulator = Fp8Accumulator::new(preparer.quant);
    accumulator.push(preparer, &spec.name, &spec.shape, keys, &source)?;
    accumulator.finalize(preparer, &spec.name, &spec.shape)
}

/// Streams two FP8-block gate/up sources into one fused `[2*rows, cols]` layout.
pub(super) fn prepare_gate_up(
    preparer: &MatrixPreparer<'_>,
    gate: &TensorSpec,
    gate_keys: &LinearQuantKeys,
    up: &TensorSpec,
    up_keys: &LinearQuantKeys,
) -> Result<PreparedWeight, ModelError> {
    let gate_source = read_source(preparer, gate_keys, &gate.shape)?;
    let up_source = read_source(preparer, up_keys, &up.shape)?;
    let mut accumulator = Fp8Accumulator::new(preparer.quant);
    accumulator.push(preparer, &gate.name, &gate.shape, gate_keys, &gate_source)?;
    accumulator.push(preparer, &up.name, &up.shape, up_keys, &up_source)?;
    let shape = vec![gate.shape[0] * 2, gate.shape[1]];
    let label = format!("{}+{}", gate.name, up.name);
    accumulator.finalize(preparer, &label, &shape)
}

/// Decodes a whole FP8-block matrix to row-major f32 (mixed gate/up fallback).
pub(super) fn load_values_f32(
    preparer: &MatrixPreparer<'_>,
    label: &str,
    shape: &[u64],
    keys: &LinearQuantKeys,
) -> Result<Vec<f32>, ModelError> {
    let source = read_source(preparer, keys, shape)?;
    let [rows_u64, cols_u64] = shape else {
        return Err(quant_error(format!(
            "FP8 weight '{label}' must be rank 2, got {shape:?}"
        )));
    };
    let rows =
        usize::try_from(*rows_u64).map_err(|_| quant_error(format!("'{label}' rows overflow")))?;
    let cols = usize::try_from(*cols_u64)
        .map_err(|_| quant_error(format!("'{label}' columns overflow")))?;
    let chunk_rows =
        ((usize::try_from(STREAM_CHUNK_BYTES).unwrap_or(usize::MAX) / cols).max(1)).min(rows);
    let mut values = Vec::new();
    values
        .try_reserve_exact(rows.saturating_mul(cols))
        .map_err(|_| ModelError::Backend(format!("failed to allocate '{label}' values")))?;
    let mut row = 0usize;
    while row < rows {
        let n = chunk_rows.min(rows - row);
        let start = (row as u64)
            .checked_mul(*cols_u64)
            .ok_or_else(|| quant_error("FP8 chunk offset overflows"))?;
        let len = (n as u64)
            .checked_mul(*cols_u64)
            .ok_or_else(|| quant_error("FP8 chunk length overflows"))?;
        let raw = preparer
            .reader
            .read_stored_range(&keys.codes_key, start, len)
            .map_err(weight_error)?;
        let chunk = dequantize_fp8_block_chunk_f32(
            &raw,
            &source.scale_values,
            rows,
            cols,
            source.s_rows,
            source.s_cols,
            row,
            source.e5m2,
        )
        .map_err(|error| ModelError::Weights(format!("{label}: {error}")))?;
        values.extend_from_slice(&chunk);
        row += n;
    }
    Ok(values)
}
