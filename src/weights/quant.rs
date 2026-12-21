// SPDX-License-Identifier: Apache-2.0

//! NVFP4 and FP8-block source loading for Glimmer linear weights.

use kestrel_backend::{PreparedWeight, WeightView};
use kestrel_backend_abi::{KESTREL_DTYPE_FP8_E4M3, KESTREL_DTYPE_UINT8, KESTREL_ERR_UNSUPPORTED};
use kestrel_weights::{
    LinearQuantFormat, LinearQuantKeys, dequantize_nvfp4_canonical_f32, detect_linear_quant,
    linear_effective_global_scale, nvfp4_scales_with_global,
};

use super::{MatrixPreparer, TensorSpec};
use crate::ModelError;
use kestrel_models::error::{backend_error, weight_error};

mod fp8;
mod packed;
pub(super) use packed::PackedMatrix;
mod mxfp8;

/// Decode to the same dense geometry used by vision_weight_bytes_estimate.
pub(crate) fn read_vision_quant(
    ctx: &kestrel_backend::Context,
    reader: &kestrel_weights::WeightReader,
    compute_dtype: u32,
    name: &str,
    shape: &[u64],
) -> Result<Option<Vec<f32>>, ModelError> {
    let preparer = MatrixPreparer {
        ctx,
        reader,
        compute_dtype,
        quant: super::GlimmerWeightQuant::Dense,
    };
    let Some(keys) = detect_source(reader, name)? else {
        return Ok(None);
    };
    if keys.format == LinearQuantFormat::Dense {
        return Ok(None);
    }
    let prefix = name.strip_suffix(".weight").unwrap_or(name);
    for suffix in [
        ".weight_packed",
        ".weight_scale",
        ".weight_scale_2",
        ".weight_global_scale",
        ".qscale_weight",
        ".weight_scale_inv",
    ] {
        let key = format!("{prefix}{suffix}");
        if key != keys.codes_key
            && key != keys.scales_key
            && Some(&key) != keys.global_key.as_ref()
            && reader.has_tensor(&key)
        {
            return Err(quant_error(format!(
                "unexpected quantized vision companion '{key}'"
            )));
        }
    }
    if keys.format == LinearQuantFormat::Fp8Block
        && reader.dtype(&keys.scales_key).map_err(weight_error)? == KESTREL_DTYPE_UINT8
    {
        return mxfp8::read(reader, &keys, shape).map(Some);
    }
    load_quant_values_f32(&preparer, name, shape, &keys).map(Some)
}

fn quant_error(message: impl Into<String>) -> ModelError {
    ModelError::Weights(message.into())
}

pub(crate) fn detect_source(
    reader: &kestrel_weights::WeightReader,
    name: &str,
) -> Result<Option<LinearQuantKeys>, ModelError> {
    if reader.is_gguf() {
        return Ok(None);
    }
    let prefix = name.strip_suffix(".weight").unwrap_or(name);
    detect_linear_quant(
        prefix,
        |key| reader.has_tensor(key),
        |key| reader.dtype(key).ok(),
    )
    .map_err(|error| quant_error(format!("quant detection for '{name}': {error}")))
}

fn require_shape(
    preparer: &MatrixPreparer<'_>,
    name: &str,
    expected: &[u64],
) -> Result<(), ModelError> {
    let shape = preparer.reader.shape(name).map_err(weight_error)?;
    if shape != expected {
        return Err(quant_error(format!(
            "tensor '{name}' has shape {shape:?}, expected {expected:?}"
        )));
    }
    Ok(())
}

fn read_nvfp4_parts(
    preparer: &MatrixPreparer<'_>,
    name: &str,
    shape: &[u64],
    keys: &LinearQuantKeys,
) -> Result<(Vec<u8>, Vec<u8>, f32), ModelError> {
    let [rows, cols] = shape else {
        return Err(quant_error(format!(
            "NVFP4 weight '{name}' must be rank 2, got {shape:?}"
        )));
    };
    if *rows == 0 || *cols == 0 || !cols.is_multiple_of(16) {
        return Err(quant_error(format!(
            "NVFP4 weight '{name}' shape {shape:?} requires positive rows and cols divisible by 16"
        )));
    }
    require_shape(preparer, &keys.codes_key, &[*rows, cols / 2])?;
    require_shape(preparer, &keys.scales_key, &[*rows, cols / 16])?;
    if preparer
        .reader
        .dtype(&keys.codes_key)
        .map_err(weight_error)?
        != KESTREL_DTYPE_UINT8
    {
        return Err(quant_error(format!(
            "NVFP4 codes '{}' must be UINT8",
            keys.codes_key
        )));
    }
    let scales_dtype = preparer
        .reader
        .dtype(&keys.scales_key)
        .map_err(weight_error)?;
    if scales_dtype != KESTREL_DTYPE_UINT8 && scales_dtype != KESTREL_DTYPE_FP8_E4M3 {
        return Err(quant_error(format!(
            "NVFP4 scales '{}' must be UINT8/F8_E4M3, got dtype {scales_dtype}",
            keys.scales_key
        )));
    }
    let global = match keys.global_key.as_deref() {
        Some(key) => {
            let raw = preparer.reader.read_raw(key).map_err(weight_error)?;
            let dtype = preparer.reader.dtype(key).map_err(weight_error)?;
            linear_effective_global_scale(&raw, dtype, keys.format)
                .map_err(|error| quant_error(format!("scale '{key}': {error}")))?
        }
        None => match keys.format {
            LinearQuantFormat::Nvfp4Ct => 1.0,
            _ => {
                return Err(quant_error(format!(
                    "NVFP4 ModelOpt weight '{name}' is missing its global scale tensor"
                )));
            }
        },
    };
    let codes = preparer
        .reader
        .read_raw(&keys.codes_key)
        .map_err(weight_error)?;
    let scales = preparer
        .reader
        .read_raw(&keys.scales_key)
        .map_err(weight_error)?;
    Ok((codes, scales, global))
}

fn prepare_nvfp4(
    ctx: &kestrel_backend::Context,
    label: &str,
    shape: &[u64],
    codes: &[u8],
    scales_with_global: &[u8],
) -> Result<PreparedWeight, ModelError> {
    let view = WeightView::host_nvfp4(shape, codes, scales_with_global)
        .map_err(|error| ModelError::Weights(format!("invalid NVFP4 weight '{label}': {error}")))?;
    match ctx.prepare_weight(&view) {
        Ok(weight) => Ok(weight),
        Err(kestrel_backend::BackendError::Status { code, .. })
            if code == KESTREL_ERR_UNSUPPORTED =>
        {
            Err(ModelError::Unsupported(format!(
                "backend does not support NVFP4 prepared weight '{label}'"
            )))
        }
        Err(error) => Err(backend_error(error)),
    }
}

fn load_quant_values_f32(
    preparer: &MatrixPreparer<'_>,
    name: &str,
    shape: &[u64],
    keys: &LinearQuantKeys,
) -> Result<Vec<f32>, ModelError> {
    match keys.format {
        LinearQuantFormat::Nvfp4Ct | LinearQuantFormat::Nvfp4ModelOpt => {
            let [rows, cols] = shape else {
                return Err(quant_error(format!(
                    "quantized weight '{name}' must be rank 2, got {shape:?}"
                )));
            };
            let rows = usize::try_from(*rows)
                .map_err(|_| quant_error(format!("weight '{name}' rows exceed usize")))?;
            let cols = usize::try_from(*cols)
                .map_err(|_| quant_error(format!("weight '{name}' columns exceed usize")))?;
            let (codes, scales_e4m3, global) = read_nvfp4_parts(preparer, name, shape, keys)?;
            let scales = nvfp4_scales_with_global(&scales_e4m3, global)
                .map_err(|error| ModelError::Weights(format!("{name}: {error}")))?;
            dequantize_nvfp4_canonical_f32(&codes, &scales, rows, cols)
                .map_err(|error| ModelError::Weights(format!("{name}: {error}")))
        }
        LinearQuantFormat::Fp8Block => fp8::load_values_f32(preparer, name, shape, keys),
        LinearQuantFormat::Dense => Err(quant_error(format!("weight '{name}' is not quantized"))),
    }
}

fn fused_gate_up_spec(
    preparer: &MatrixPreparer<'_>,
    gate: &TensorSpec,
    up: &TensorSpec,
) -> Result<Option<TensorSpec>, ModelError> {
    let Some(prefix) = gate.name.strip_suffix("gate_proj.weight") else {
        return Ok(None);
    };
    let name = format!("{prefix}gate_up_proj.weight");
    if detect_source(preparer.reader, &name)?.is_none() {
        return Ok(None);
    }
    if gate.shape.len() != 2 || gate.shape != up.shape {
        return Err(ModelError::Weights(format!(
            "MLP gate/up shape mismatch: {:?} vs {:?}",
            gate.shape, up.shape
        )));
    }
    Ok(Some(TensorSpec {
        name,
        shape: vec![gate.shape[0] * 2, gate.shape[1]],
    }))
}

impl MatrixPreparer<'_> {
    /// Prepares a quantized HF linear matrix (NVFP4 direct or FP8-block via
    /// the configured dense/W4/W8 policy). Returns `None` for plain dense
    /// tensors so the caller keeps the dense read path.
    pub(super) fn prepare_quant_matrix(
        &self,
        spec: &TensorSpec,
    ) -> Result<Option<PreparedWeight>, ModelError> {
        let Some(keys) = detect_source(self.reader, &spec.name)? else {
            return Ok(None);
        };
        match keys.format {
            LinearQuantFormat::Dense => Ok(None),
            LinearQuantFormat::Nvfp4Ct | LinearQuantFormat::Nvfp4ModelOpt => {
                PackedMatrix::read(self, spec, &keys)?
                    .upload(self.ctx)
                    .map(Some)
            }
            LinearQuantFormat::Fp8Block => fp8::prepare_matrix(self, spec, &keys).map(Some),
        }
    }

    /// Fuses MLP gate/up projections. NVFP4 sources stay NVFP4 with global
    /// scale reconciliation; pure FP8 sources stream into the configured
    /// dense/W4/W8 policy; mixed sources fall back to decoded f32.
    pub(super) fn prepare_quant_gate_up(
        &self,
        gate: &TensorSpec,
        up: &TensorSpec,
    ) -> Result<Option<PreparedWeight>, ModelError> {
        let gate_keys = detect_source(self.reader, &gate.name)?;
        let up_keys = detect_source(self.reader, &up.name)?;
        if gate_keys.is_none()
            && up_keys.is_none()
            && let Some(fused) = fused_gate_up_spec(self, gate, up)?
        {
            if let Some(prepared) = self.prepare_quant_matrix(&fused)? {
                return Ok(Some(prepared));
            }
            let values = super::read_matrix_values(self.reader, &fused)?;
            return self
                .prepare_f32_matrix(&fused.name, &fused.shape, &values)
                .map(Some);
        }
        if let Some((gate_keys, up_keys)) = gate_keys
            .as_ref()
            .zip(up_keys.as_ref())
            .filter(|(gate, up)| gate.is_nvfp4() && up.is_nvfp4())
        {
            PackedMatrix::fuse(self, gate, gate_keys, up, up_keys)?
                .upload(self.ctx)
                .map(Some)
        } else if let (Some(gate_quant), Some(up_quant)) = (&gate_keys, &up_keys)
            && gate_quant.format == LinearQuantFormat::Fp8Block
            && up_quant.format == LinearQuantFormat::Fp8Block
        {
            fp8::prepare_gate_up(self, gate, gate_quant, up, up_quant).map(Some)
        } else {
            let gate_dense = matches!(
                &gate_keys,
                None | Some(LinearQuantKeys {
                    format: LinearQuantFormat::Dense,
                    ..
                })
            );
            let up_dense = matches!(
                &up_keys,
                None | Some(LinearQuantKeys {
                    format: LinearQuantFormat::Dense,
                    ..
                })
            );
            if gate_dense && up_dense {
                return Ok(None);
            }
            let gate_values = match &gate_keys {
                None
                | Some(LinearQuantKeys {
                    format: LinearQuantFormat::Dense,
                    ..
                }) => super::read_matrix_values(self.reader, gate)?,
                Some(keys) => load_quant_values_f32(self, &gate.name, &gate.shape, keys)?,
            };
            let up_values = match &up_keys {
                None
                | Some(LinearQuantKeys {
                    format: LinearQuantFormat::Dense,
                    ..
                }) => super::read_matrix_values(self.reader, up)?,
                Some(keys) => load_quant_values_f32(self, &up.name, &up.shape, keys)?,
            };
            let mut values = Vec::new();
            values
                .try_reserve_exact(gate_values.len() + up_values.len())
                .map_err(|_| {
                    ModelError::Weights("failed to allocate fused MLP weights".to_string())
                })?;
            values.extend_from_slice(&gate_values);
            values.extend_from_slice(&up_values);
            let shape = vec![gate.shape[0] * 2, gate.shape[1]];
            let label = format!("{}+{}", gate.name, up.name);
            self.prepare_f32_matrix(&label, &shape, &values).map(Some)
        }
    }
}
