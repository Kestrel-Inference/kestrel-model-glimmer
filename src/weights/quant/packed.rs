// SPDX-License-Identifier: Apache-2.0

//! Canonical host NVFP4 payloads shared by resident and tiered loading.
use super::{
    MatrixPreparer, ModelError, TensorSpec, detect_source, fused_gate_up_spec, prepare_nvfp4,
    read_nvfp4_parts,
};
use crate::planning::nvfp4_matrix_bytes;
use kestrel_backend::{Context, PreparedWeight};
use kestrel_weights::{LinearQuantKeys, Nvfp4Part, nvfp4_concat_rows, nvfp4_scales_with_global};

pub(crate) struct PackedMatrix {
    spec: TensorSpec,
    codes: Vec<u8>,
    scales: Vec<u8>,
}

impl PackedMatrix {
    pub(in crate::weights) fn width(&self) -> u64 {
        self.spec.shape[1]
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.codes.len() as u64 + self.scales.len() as u64
    }

    pub(crate) fn upload(&self, ctx: &Context) -> Result<PreparedWeight, ModelError> {
        prepare_nvfp4(
            ctx,
            &self.spec.name,
            &self.spec.shape,
            &self.codes,
            &self.scales,
        )
    }

    pub(in crate::weights) fn rows(&self, ids: &[u32], dtype: u32) -> Result<Vec<u8>, ModelError> {
        use kestrel_models::error::weight_error;
        use kestrel_weights::{
            dequantize_nvfp4_canonical_f32, encode_f32_values, nvfp4_select_rows,
            split_nvfp4_scales_with_global,
        };
        let (scales, global) =
            split_nvfp4_scales_with_global(&self.scales).map_err(weight_error)?;
        let rows = usize::try_from(self.spec.shape[0])
            .map_err(|_| ModelError::Weights("embedding rows exceed usize".into()))?;
        let cols = usize::try_from(self.spec.shape[1])
            .map_err(|_| ModelError::Weights("embedding width exceeds usize".into()))?;
        let indices: Vec<_> = ids.iter().copied().map(u64::from).collect();
        let (codes, selected) =
            nvfp4_select_rows(&self.codes, scales, rows, cols, &indices, global)
                .map_err(weight_error)?;
        let values = dequantize_nvfp4_canonical_f32(&codes, &selected, indices.len(), cols)
            .map_err(weight_error)?;
        encode_f32_values(&values, dtype).map_err(weight_error)
    }

    pub(in crate::weights) fn read(
        preparer: &MatrixPreparer<'_>,
        spec: &TensorSpec,
        keys: &LinearQuantKeys,
    ) -> Result<Self, ModelError> {
        let (codes, raw, global) = read_nvfp4_parts(preparer, &spec.name, &spec.shape, keys)?;
        let scales = nvfp4_scales_with_global(&raw, global)
            .map_err(|e| ModelError::Weights(format!("{}: {e}", spec.name)))?;
        Ok(Self {
            spec: spec.clone(),
            codes,
            scales,
        })
    }

    pub(super) fn fuse(
        preparer: &MatrixPreparer<'_>,
        gate: &TensorSpec,
        gate_keys: &LinearQuantKeys,
        up: &TensorSpec,
        up_keys: &LinearQuantKeys,
    ) -> Result<Self, ModelError> {
        let (g_codes, g_scales, g_global) =
            read_nvfp4_parts(preparer, &gate.name, &gate.shape, gate_keys)?;
        let (u_codes, u_scales, u_global) =
            read_nvfp4_parts(preparer, &up.name, &up.shape, up_keys)?;
        let parts = [
            Nvfp4Part {
                codes: &g_codes,
                scales_e4m3: &g_scales,
                effective_global_scale: g_global,
            },
            Nvfp4Part {
                codes: &u_codes,
                scales_e4m3: &u_scales,
                effective_global_scale: u_global,
            },
        ];
        let (codes, scales) = nvfp4_concat_rows(
            &parts,
            usize::try_from(gate.shape[0])
                .map_err(|_| ModelError::Weights("tensor dimension exceeds usize".into()))?,
            usize::try_from(gate.shape[1])
                .map_err(|_| ModelError::Weights("tensor dimension exceeds usize".into()))?,
        )
        .map_err(|error| ModelError::Weights(format!("{}+{}: {error}", gate.name, up.name)))?;
        let shape = vec![gate.shape[0] * 2, gate.shape[1]];
        let label = format!("{}+{}", gate.name, up.name);

        Ok(Self {
            spec: TensorSpec { name: label, shape },
            codes,
            scales,
        })
    }

    fn fused_source(
        preparer: &MatrixPreparer<'_>,
        gate: &TensorSpec,
        up: &TensorSpec,
    ) -> Result<Option<(TensorSpec, LinearQuantKeys)>, ModelError> {
        let Some(spec) = fused_gate_up_spec(preparer, gate, up)? else {
            return Ok(None);
        };
        let Some(keys) =
            detect_source(preparer.reader, &spec.name)?.filter(LinearQuantKeys::is_nvfp4)
        else {
            return Ok(None);
        };
        Ok(Some((spec, keys)))
    }

    fn mlp_bytes(gate: &TensorSpec) -> Result<u64, ModelError> {
        let rows = usize::try_from(gate.shape[0])
            .map_err(|_| ModelError::Weights("gate rows exceed usize".into()))?;
        let cols = usize::try_from(gate.shape[1])
            .map_err(|_| ModelError::Weights("gate columns exceed usize".into()))?;
        let doubled = rows
            .checked_mul(2)
            .ok_or_else(|| ModelError::Weights("gate rows overflow".into()))?;
        let bytes = nvfp4_matrix_bytes(doubled, cols)?
            .checked_add(nvfp4_matrix_bytes(cols, rows)?)
            .ok_or_else(|| ModelError::Weights("MLP bytes overflow".into()))?;
        Ok(bytes)
    }

    /// Check the full set before touching any weight bytes. Leave a partial
    /// layer on the checkpoint so the host quota cannot be overcommitted.
    pub(in crate::weights) fn read_mlp(
        preparer: &MatrixPreparer<'_>,
        [gate, up, down]: &[TensorSpec; 3],
        limit: u64,
    ) -> Result<Option<[Self; 2]>, ModelError> {
        let Some(down_keys) =
            detect_source(preparer.reader, &down.name)?.filter(LinearQuantKeys::is_nvfp4)
        else {
            return Ok(None);
        };
        let gate_keys = detect_source(preparer.reader, &gate.name)?;
        let up_keys = detect_source(preparer.reader, &up.name)?;
        let fused = match (&gate_keys, &up_keys) {
            (Some(g), Some(u)) if g.is_nvfp4() && u.is_nvfp4() => None,
            (None, None) => {
                let Some(pair) = Self::fused_source(preparer, gate, up)? else {
                    return Ok(None);
                };
                Some(pair)
            }
            _ => return Ok(None),
        };
        if Self::mlp_bytes(gate)? > limit {
            return Ok(None);
        }
        let gate_up = match (fused, gate_keys, up_keys) {
            (Some((spec, keys)), _, _) => Self::read(preparer, &spec, &keys)?,
            (_, Some(g), Some(u)) => Self::fuse(preparer, gate, &g, up, &u)?,
            _ => return Err(ModelError::Weights("missing NVFP4 gate or up".into())),
        };
        let down = Self::read(preparer, down, &down_keys)?;
        Ok(Some([gate_up, down]))
    }
}
