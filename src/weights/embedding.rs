// SPDX-License-Identifier: Apache-2.0

//! Staging a few token rows can free a full vocabulary matrix for decoding.
//! Host work runs during input preparation, outside graph capture.
use super::{
    Buffer, Context, MatrixPreparer, ModelError, PreparedWeight, Stream, TensorSpec, backend_error,
    detect_source, quant::PackedMatrix,
};

pub(crate) enum Embedding {
    Device(PreparedWeight),
    Host(PackedMatrix),
}

impl Embedding {
    pub(super) fn load(
        preparer: &MatrixPreparer<'_>,
        spec: &TensorSpec,
        remaining: u64,
    ) -> Result<Self, ModelError> {
        if remaining > 0
            && let Some(keys) = detect_source(preparer.reader, &spec.name)?
                .filter(kestrel_weights::LinearQuantKeys::is_nvfp4)
        {
            let rows = usize::try_from(spec.shape[0])
                .map_err(|_| ModelError::Weights("embedding rows exceed usize".into()))?;
            let cols = usize::try_from(spec.shape[1])
                .map_err(|_| ModelError::Weights("embedding columns exceed usize".into()))?;
            if crate::planning::nvfp4_matrix_bytes(rows, cols)? <= remaining {
                let matrix = PackedMatrix::read(preparer, spec, &keys)?;
                if matrix.bytes() > remaining {
                    return Err(ModelError::Weights("embedding exceeds host budget".into()));
                }
                return Ok(Self::Host(matrix));
            }
        }
        preparer.prepare_matrix(spec).map(Self::Device)
    }

    pub(crate) fn draft_pair(
        &self,
        ctx: &Context,
        anchor: u32,
        mask: u32,
        dtype: u32,
    ) -> Result<Option<PreparedWeight>, ModelError> {
        let Self::Host(table) = self else {
            return Ok(None);
        };
        let bytes = table.rows(&[anchor, mask], dtype)?;
        let width = table.width();
        let view =
            kestrel_backend::WeightView::host(dtype, &[2, width], &bytes).map_err(backend_error)?;
        ctx.prepare_weight(&view).map(Some).map_err(backend_error)
    }

    pub(crate) fn cached_bytes(&self) -> u64 {
        match self {
            Self::Device(_) => 0,
            Self::Host(table) => table.bytes(),
        }
    }

    pub(crate) fn stage(
        &self,
        ctx: &Context,
        stream: &Stream,
        dtype: u32,
        ids: &[u32],
        out: &Buffer,
    ) -> Result<(), ModelError> {
        if let Self::Host(table) = self {
            let bytes = table.rows(ids, dtype)?;
            ctx.copy_h2d(stream, &bytes, out, 0)
                .map_err(backend_error)?;
        }
        Ok(())
    }
}
